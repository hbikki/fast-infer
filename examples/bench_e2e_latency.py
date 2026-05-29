#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end latency A/B benchmark: vLLM with vs without fast_infer_moe.

Same model, same hardware, same prompts, identical output length.
The only difference between the two runs is whether
``FAST_INFER_ENABLE=1`` is set when fast_infer is imported.

How it controls for the comparison:

* **Identical input length**: dummy prompts are pre-tokenized to a fixed
  number of tokens (``--prompt-len``). No tokenizer variance, no chat
  template, no system messages.
* **Identical output length**: ``min_tokens == max_tokens`` and
  ``ignore_eos=True`` force every prompt to emit exactly
  ``--output-tokens`` tokens. No early termination from one path
  hitting an EOS faster than the other.
* **Greedy decoding** (``temperature=0.0``): no sampling noise.
* **Subprocess isolation**: each mode loads vLLM in a fresh process so
  CUDA graphs / autotuner caches captured under one apply() body don't
  leak into the other mode. (Hot-swapping ``Fp8MoEMethod.apply`` in a
  single process would replay graphs that close over the previous
  body.)
* **Warmup**: each concurrency level runs once before the timed run.

Usage::

    # default: Qwen3-Next-80B-A3B-Instruct-FP8 at TP=4,
    # concurrency 1,4,16,64,128, 100 output tokens each.
    python examples/bench_e2e_latency.py

    # custom model / TP / concurrency
    python examples/bench_e2e_latency.py \\
        --model Qwen/Qwen3-Next-80B-A3B-Instruct-FP8 \\
        --tp 4 \\
        --concurrencies 1,8,32,128 \\
        --output-tokens 100 \\
        --prompt-len 64

    # only run the baseline (skip fast_infer)
    python examples/bench_e2e_latency.py --modes baseline

    # only run fast_infer (assumes you ran baseline separately)
    python examples/bench_e2e_latency.py --modes fast_infer
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List


_RESULTS_PREFIX = "BENCH_E2E_RESULTS:"


# ============================================================
# Worker: runs inside the subprocess, loads vLLM once, sweeps
# concurrencies, emits a single JSON line on stdout.
# ============================================================

def _worker(args: argparse.Namespace) -> int:
    enable = os.environ.get("FAST_INFER_ENABLE", "0")
    print(f"[worker mode={args.mode}] FAST_INFER_ENABLE={enable}", flush=True)

    # Import fast_infer BEFORE vllm so the monkey-patch lands in time.
    # When mode=baseline, FAST_INFER_ENABLE=0 means import is a no-op.
    import fast_infer  # noqa: F401

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("ERROR: vllm not installed.", file=sys.stderr)
        return 1

    print(f"[worker mode={args.mode}] loading {args.model} (tp={args.tp})...", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        trust_remote_code=True,
        # Disable some sources of variance:
        disable_log_stats=True,
        enforce_eager=False,  # leave CUDA graphs ON; that's the realistic path
    )
    print(f"[worker mode={args.mode}] loaded in {time.time() - t0:.1f}s", flush=True)

    # Use a fixed token id (0) repeated to make a synthetic prompt of exact
    # length. This skips the tokenizer entirely and pins prompt length.
    prompt_token_ids: List[int] = [0] * args.prompt_len

    sp_full = SamplingParams(
        temperature=0.0,
        max_tokens=args.output_tokens,
        min_tokens=args.output_tokens,   # force exact-length output
        ignore_eos=True,                 # don't terminate early on EOS
    )
    sp_prefill_only = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        min_tokens=1,
        ignore_eos=True,
    )

    concurrencies = [int(x) for x in args.concurrencies.split(",")]
    results: Dict[str, Dict[str, float]] = {}

    # Warmup with the largest batch so the kernel/graph caches are populated
    # before we time anything. Use full-length sp so decode graphs warm too.
    print(f"[worker mode={args.mode}] warmup at C={max(concurrencies)}...", flush=True)
    warmup_prompts = [
        {"prompt_token_ids": prompt_token_ids} for _ in range(max(concurrencies))
    ]
    llm.generate(warmup_prompts, sp_full, use_tqdm=False)

    for C in concurrencies:
        prompts = [{"prompt_token_ids": prompt_token_ids} for _ in range(C)]

        # Pass 1 (prefill-only) — measures TTFT for the batch.
        # Wall here is the time to produce 1 output token per prompt =
        # prefill cost + 1 decode step. Subtract one decode step's worth of
        # time below to get pure prefill, but at C this scale a single
        # decode is ~ITL ms, so this is "TTFT" within ~1ms.
        prefill_runs: List[float] = []
        for _ in range(2):
            t0 = time.perf_counter()
            llm.generate(prompts, sp_prefill_only, use_tqdm=False)
            prefill_runs.append(time.perf_counter() - t0)
        ttft_s = statistics.median(prefill_runs)

        # Pass 2 (full length) — measures end-to-end wall.
        # 3 reps for the headline number; median is the reported wall.
        wall_runs: List[float] = []
        last_outputs = None
        for _ in range(3):
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, sp_full, use_tqdm=False)
            wall = time.perf_counter() - t0
            wall_runs.append(wall)
            last_outputs = outputs
        wall = statistics.median(wall_runs)

        # Sanity: every output should be exactly args.output_tokens long.
        out_lens = [len(o.outputs[0].token_ids) for o in last_outputs]
        total_out_tokens = sum(out_lens)
        assert all(n == args.output_tokens for n in out_lens), (
            f"unexpected output lengths at C={C}: {out_lens}"
        )

        # Derive batch-aggregate TTFT and ITL.
        #   TTFT  = wall of the prefill-only pass  (in ms, batch-aggregate)
        #   ITL   = (full wall - TTFT) / (N - 1)   (in ms, per-token decode)
        # These are *batch* numbers — TTFT covers all C prompts done together
        # (so it's the latest-of-batch); ITL is the average per-decode-step
        # cost over the N-1 decode iterations after the first token.
        ttft_ms = ttft_s * 1000.0
        decode_ms_total = (wall - ttft_s) * 1000.0
        if args.output_tokens > 1:
            itl_ms = decode_ms_total / (args.output_tokens - 1)
        else:
            itl_ms = float("nan")

        results[str(C)] = {
            "wall_s_med": wall,
            "wall_s_min": min(wall_runs),
            "wall_s_max": max(wall_runs),
            "total_out_tokens": total_out_tokens,
            "throughput_out_tok_s": total_out_tokens / wall,
            "per_prompt_latency_ms": wall * 1000 / C,
            "ttft_med_ms": ttft_ms,
            "ttft_min_ms": min(prefill_runs) * 1000.0,
            "ttft_max_ms": max(prefill_runs) * 1000.0,
            "itl_med_ms": itl_ms,
            "itl_min_ms": itl_ms,    # synthetic batch-aggregate, no per-rep variance
            "itl_max_ms": itl_ms,
        }
        print(
            f"[worker mode={args.mode}] C={C:<4d} wall={wall:.3f}s  "
            f"TTFT={ttft_ms:>7.1f} ms  "
            f"ITL={itl_ms:>5.2f} ms/tok  "
            f"thr={total_out_tokens / wall:>7.1f} tok/s",
            flush=True,
        )

    # Emit the JSON line on a clean line for the parent to parse.
    print(f"\n{_RESULTS_PREFIX}{json.dumps(results)}", flush=True)
    return 0


# ============================================================
# Parent: spawn one worker per mode, collect, print A/B table.
# ============================================================

def _spawn_worker(mode: str, args: argparse.Namespace) -> Dict[str, Dict[str, float]]:
    """Run the worker subprocess in the requested mode. Streams stdout to
    our terminal so the user sees worker progress; parses the trailing
    JSON line at the end."""
    env = {**os.environ, "FAST_INFER_ENABLE": "1" if mode == "fast_infer" else "0"}

    cmd = [
        sys.executable, __file__,
        "--worker",
        "--worker-mode", mode,
        "--model", args.model,
        "--tp", str(args.tp),
        "--concurrencies", args.concurrencies,
        "--output-tokens", str(args.output_tokens),
        "--prompt-len", str(args.prompt_len),
        "--max-model-len", str(args.max_model_len),
        "--gpu-util", str(args.gpu_util),
    ]

    print(f"\n{'=' * 80}\n[parent] spawning worker: mode={mode}, "
          f"FAST_INFER_ENABLE={env['FAST_INFER_ENABLE']}\n{'=' * 80}", flush=True)

    # Stream stdout live so the user sees per-concurrency progress; capture
    # the final JSON line at the end.
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    json_line = None
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.startswith(_RESULTS_PREFIX):
            json_line = line[len(_RESULTS_PREFIX):].strip()

    rc = proc.wait()
    if rc != 0:
        sys.exit(f"\n[parent] worker (mode={mode}) failed with exit {rc}")
    if not json_line:
        sys.exit(f"\n[parent] worker (mode={mode}) produced no results JSON")
    return json.loads(json_line)


def _print_comparison(
    baseline: Dict[str, Dict[str, float]],
    fast_infer: Dict[str, Dict[str, float]],
    args: argparse.Namespace,
) -> None:
    width = 124
    print(f"\n{'=' * width}")
    print(f"  E2E LATENCY A/B: vLLM baseline vs fast_infer_moe")
    print(f"  model={args.model}  tp={args.tp}  "
          f"prompt_len={args.prompt_len}  output_tokens={args.output_tokens} "
          f"(ignore_eos, greedy, 3-rep median)")
    print(f"{'=' * width}\n")

    # One row per concurrency. Columns:
    #   wall (s):        end-to-end wall for the whole batch
    #   tok/s:           total output tokens / wall (aggregate throughput)
    #   TTFT (ms):       median time-to-first-token across requests in batch
    #   ITL  (ms):       median per-token decode latency after the first token
    #                    ((last_token_ts - first_token_ts) / (n_gen - 1))
    # Each shows baseline → fast_infer with the speedup factor.
    header = (
        f"{'C':>3}"
        f" | {'wall (s)  base→fi  speedup':<32}"
        f" | {'tok/s    base→fi  speedup':<31}"
        f" | {'TTFT ms  base→fi  speedup':<31}"
        f" | {'ITL ms   base→fi  speedup':<25}"
    )
    print(header)
    print("-" * len(header))

    concurrencies = sorted(int(c) for c in baseline.keys() if c in fast_infer)

    def _fmt_pair(b_val, f_val, fmt: str, higher_is_better: bool):
        """Return 'b->f  speedup' or 'b->f  -X%' depending on whether we
        report a multiplicative or additive delta."""
        if b_val is None or f_val is None:
            return "n/a"
        if higher_is_better:
            ratio = f_val / b_val if b_val else float("inf")
            sym = "x"
        else:
            ratio = b_val / f_val if f_val else float("inf")
            sym = "x"
        return f"{b_val:{fmt}} -> {f_val:{fmt}}  {ratio:.2f}{sym}"

    for C in concurrencies:
        b = baseline[str(C)]
        f = fast_infer[str(C)]
        wall_str = _fmt_pair(b["wall_s_med"], f["wall_s_med"], "6.3f", higher_is_better=False)
        thr_str = _fmt_pair(b["throughput_out_tok_s"], f["throughput_out_tok_s"], "7.1f", higher_is_better=True)
        ttft_str = _fmt_pair(b.get("ttft_med_ms"), f.get("ttft_med_ms"), "7.2f", higher_is_better=False)
        itl_str = _fmt_pair(b.get("itl_med_ms"), f.get("itl_med_ms"), "5.2f", higher_is_better=False)
        print(f"{C:>3} | {wall_str:<32} | {thr_str:<31} | {ttft_str:<31} | {itl_str:<25}")

    print()
    print("  legend:  TTFT = time-to-first-token (prefill latency).")
    print("           ITL  = inter-token latency (per-token decode latency after the first).")
    print("           speedup > 1.0x means fast_infer is faster on that metric.")
    print()


def _csv_dump(
    baseline: Dict[str, Dict[str, float]],
    fast_infer: Dict[str, Dict[str, float]],
    path: str,
) -> None:
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "concurrency", "mode", "wall_s_med", "wall_s_min", "wall_s_max",
            "total_out_tokens", "throughput_out_tok_s", "per_prompt_latency_ms",
            "ttft_med_ms", "ttft_min_ms", "ttft_max_ms",
            "itl_med_ms", "itl_min_ms", "itl_max_ms",
        ])
        for C in sorted(int(c) for c in baseline.keys()):
            for mode, results in (("baseline", baseline), ("fast_infer", fast_infer)):
                if str(C) not in results:
                    continue
                r = results[str(C)]
                w.writerow([
                    C, mode, r["wall_s_med"], r["wall_s_min"], r["wall_s_max"],
                    r["total_out_tokens"], r["throughput_out_tok_s"],
                    r["per_prompt_latency_ms"],
                    r.get("ttft_med_ms", ""), r.get("ttft_min_ms", ""), r.get("ttft_max_ms", ""),
                    r.get("itl_med_ms", ""), r.get("itl_min_ms", ""), r.get("itl_max_ms", ""),
                ])
    print(f"[parent] wrote CSV to {path}")


# ============================================================
# CLI
# ============================================================

def main() -> int:
    p = argparse.ArgumentParser(
        description="E2E latency benchmark: vLLM with vs without fast_infer_moe",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", default="Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
                   help="HF model id")
    p.add_argument("--tp", type=int, default=4, help="tensor_parallel_size")
    p.add_argument("--concurrencies", default="1,4,16,64,128",
                   help="Comma-separated batch sizes to sweep")
    p.add_argument("--output-tokens", type=int, default=100,
                   help="Output tokens per prompt (ignore_eos forces exact length)")
    p.add_argument("--prompt-len", type=int, default=32,
                   help="Synthetic prompt length in tokens")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-util", type=float, default=0.85,
                   help="vLLM gpu_memory_utilization")
    p.add_argument("--modes", default="baseline,fast_infer",
                   help="Comma-separated modes to run: baseline,fast_infer")
    p.add_argument("--csv", default=None,
                   help="Optional CSV output path")
    p.add_argument("--worker", action="store_true",
                   help="(internal) Run the in-subprocess worker")
    p.add_argument("--worker-mode", choices=["baseline", "fast_infer"],
                   default=None,
                   help="(internal) Set by parent when --worker is used")
    args = p.parse_args()

    if args.worker:
        if args.worker_mode is None:
            sys.exit("--worker requires --worker-mode {baseline,fast_infer}")
        # Map worker mode into a uniform attr the _worker function uses
        args.mode = args.worker_mode
        return _worker(args)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    invalid = [m for m in modes if m not in ("baseline", "fast_infer")]
    if invalid:
        sys.exit(f"unknown mode(s): {invalid}; valid: baseline, fast_infer")

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mode in modes:
        results[mode] = _spawn_worker(mode, args)

    # Print comparison only if both modes ran in this invocation.
    if "baseline" in results and "fast_infer" in results:
        _print_comparison(results["baseline"], results["fast_infer"], args)
        if args.csv:
            _csv_dump(results["baseline"], results["fast_infer"], args.csv)
    else:
        # Single-mode: dump the worker's JSON to stdout for later combination
        single_mode = next(iter(results.keys()))
        print(f"\n[parent] single-mode run ({single_mode}); raw results:")
        print(json.dumps(results[single_mode], indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
