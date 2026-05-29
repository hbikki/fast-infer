# SPDX-License-Identifier: Apache-2.0
"""Apples-to-apples MoE-kernel comparison benchmark for any shape.

Each candidate runs its own complete fused-MoE pipeline (route → quant →
matmul → activation → matmul → reduce) via its native API. No cross-
candidate weight reformatting; each gets the canonical inputs and uses
its own internal layout. CUDA-graph capture amortizes framework
overhead so we measure kernel work, not Python/dispatch cost.

Candidates (block-FP8 128×128, SiLU/swiglu):
  * fast_infer_moe (this package)             — registered torch op
                                                  ``torch.ops.fast_infer_moe.fast_infer_moe_forward``
                                                  picks tile config, sitl_max_pairs,
                                                  and overlap_min_m from the JSON
                                                  sidecar at ``tuned_configs/h200/``.
  * vllm.fused_experts (Triton)               — vLLM's own fused MoE
  * vllm + DeepGEMM (lean)                    — vLLM's pipeline with
                                                DeepGEMM as the FP8 GEMM
                                                backend (DeepGEMM ships
                                                only primitives, this is
                                                the canonical way to use
                                                it for MoE)
  * flashinfer.cutlass_fused_moe              — block-FP8 path, sm_90 only
  * (skipped) flashinfer.trtllm_fp8_block_*   — Blackwell-only on flashinfer 0.6.x

Usage::

    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \\
        --model qwen3_next_80b_tp4 --num-gpus 4 \\
        --m-list 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \\
        --output /tmp/moe_competitors_qwen3_next_80b_tp4.csv

    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \\
        --model deepseek_v3_tp8 --num-gpus 8 \\
        --m-list 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \\
        --output /tmp/moe_competitors_deepseek_v3_tp8.csv

Output: Markdown table on stdout + CSV at ``--output`` (default
        ``/tmp/moe_competitors_<tag>.csv``).
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
import warnings
from typing import Callable

warnings.filterwarnings("ignore")

import torch  # noqa: E402

DEV = "cuda"
torch.manual_seed(0)


# =========================================================================
# CUDA-graph timer (replaces the deleted fast_infer.tuning.graph_bench)
# =========================================================================
def cuda_graph_median_us(
    fn: Callable[[], object],
    *,
    warmup: int = 8,
    capture_runs: int = 8,
    replays: int = 15,
) -> float:
    """Time a no-arg callable with CUDA graphs and return the median µs.

    Mirrors the article-vintage harness:
      * ``warmup`` eager calls to populate caches and trigger Triton
        autotune / kernel JIT.
      * Capture the function as a CUDA graph.
      * Replay ``capture_runs * replays`` times, return the median wall
        time per replay.

    The replay timing uses ``time.perf_counter`` after a per-replay
    ``torch.cuda.synchronize()`` so the per-replay wall time reflects
    only the captured kernel work (no Python/launch overhead, no event
    queuing).
    """
    # ── Warmup ──
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # ── Capture ──
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="relaxed"):
        fn()

    # ── Replay ──
    times_us: list[float] = []
    for _ in range(capture_runs * replays):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times_us.append((time.perf_counter() - t0) * 1e6)
    times_us.sort()
    return times_us[len(times_us) // 2]


# =========================================================================
# Model registry: re-uses test_utils.MODELS as the single source of truth.
# Block-FP8 schemes only — per_tensor models like mixtral are not supported
# by this benchmark.
# =========================================================================
from test.test_utils import MODELS, add_model_args, get_model  # noqa: E402


def _block_shape_from_scheme(scheme: str) -> tuple[int, int]:
    """Translate test_utils' scheme string into a (bn, bk) tile."""
    if scheme == "block128x128":
        return (128, 128)
    raise ValueError(
        f"bench_latency only supports block-FP8 (block128x128) schemes, "
        f"got scheme={scheme!r}. Use test/kernel/fast_infer_moe/bench_quality.py "
        f"for per-tensor parity instead."
    )


def shape_from_model(model_key: str) -> tuple[dict, str]:
    """Build the internal shape dict (H, N, E, topk, block_shape, activation)
    from a test_utils MODELS key.

    Returns (shape_dict, tag). The tag matches the model key, so output
    CSVs land at ``moe_competitors_<model_key>.csv`` (e.g.
    ``moe_competitors_deepseek_v3_tp8.csv``).
    """
    m = get_model(model_key)
    shape = {
        "H": m["K"],            # MODELS uses K for hidden; bench_latency uses H
        "N": m["N"],            # already per-rank intermediate
        "E": m["E"],
        "topk": m["top_k"],
        "block_shape": _block_shape_from_scheme(m["scheme"]),
        "activation": m["activation"],
    }
    return shape, model_key


# =========================================================================
# Block-FP8 weight construction (matches the article-vintage script so
# the new CSVs are directly comparable to the ones in HEAD)
# =========================================================================
def make_block_fp8_weight(shape_e_o_i, bn=128, bk=128):
    Eax, O, I = shape_e_o_i
    w = torch.randn(Eax, O, I, dtype=torch.bfloat16, device=DEV) * 0.05
    nbo, nbi = O // bn, I // bk
    v = w.view(Eax, nbo, bn, nbi, bk).permute(0, 1, 3, 2, 4).contiguous()
    amax = v.abs().amax(dim=(-1, -2)).clamp(min=1e-8)
    s = (amax / 448.0).to(torch.float32)
    q = (v / s.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.permute(0, 1, 3, 2, 4).contiguous().view(Eax, O, I), s


def make_inputs(M, shape):
    H, N, E, topk = shape["H"], shape["N"], shape["E"], shape["topk"]
    bn, bk = shape["block_shape"]
    hidden = torch.randn(M, H, dtype=torch.bfloat16, device=DEV) * 0.1
    w13, w13_scale = make_block_fp8_weight((E, 2 * N, H), bn, bk)
    w2, w2_scale = make_block_fp8_weight((E, H, N), bn, bk)
    topk_weights = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=DEV)
    topk_ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device=DEV)
    return hidden, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids


# =========================================================================
# Kernel 1: fast_infer_moe via the registered torch op
# (torch op resolves config + sitl_max_pairs + overlap_min_m from the
# tuned_configs/h200 JSON sidecars automatically)
# =========================================================================
def make_fast_infer_call(inputs, shape):
    hidden, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids = inputs
    # Importing op.py registers the torch op as a side effect.
    import fast_infer.ops.fast_fp8_moe  # noqa: F401  -- registers torch op

    H, N, E = shape["H"], shape["N"], shape["E"]
    bn, bk = shape["block_shape"]
    act = shape["activation"]
    # Block-FP8 in production uses per-token activation quant
    # (matches DeepSeek-V3 / Qwen3-FP8 / vLLM's runtime scheme).
    pat = bool(bn > 0 and bk > 0)

    def call():
        return torch.ops.fast_infer_moe.fast_infer_moe_forward(
            hidden, w13, w2, topk_weights, topk_ids,
            w13_scale, w2_scale,
            E, N, H,
            -1,        # global_num_experts (no EP)
            act,
            bn, bk,
            pat,
        )

    return call


# =========================================================================
# Kernel 2: vLLM Triton fused_experts (native vLLM pipeline)
# =========================================================================
def make_vllm_triton_call(inputs, shape):
    hidden, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids = inputs
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    H, N, E = shape["H"], shape["N"], shape["E"]
    bn, bk = shape["block_shape"]
    quant_cfg = fp8_w8a8_moe_quant_config(
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        block_shape=[bn, bk],
        per_act_token_quant=False,
    )
    act_map = {
        "silu": MoEActivation.SILU,
        "gelu": (MoEActivation.GELU if hasattr(MoEActivation, "GELU") else MoEActivation.SILU),
    }
    activation = act_map.get(shape["activation"], MoEActivation.SILU)

    def call():
        return fused_experts(
            hidden_states=hidden,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids.to(torch.int32),
            inplace=False,
            activation=activation,
            global_num_experts=E,
            expert_map=None,
            quant_config=quant_cfg,
        )

    return call


# =========================================================================
# Kernel 3: vLLM + DeepGEMM — LEAN path (no FusedMoEKernel wrapper)
# =========================================================================
# Calls ``DeepGemmExperts.apply()`` directly with pre-allocated workspaces
# and pre-quantized activation. This isolates the DeepGEMM pipeline
# (activation quant + permute + 2× m_grouped_fp8_gemm + activation +
# intermediate quant + unpermute+reduce) from the modular kernel
# scaffolding, the same way fast_infer / vLLM-Triton / FlashInfer each
# run their own complete pipeline directly.
def make_vllm_deepgemm_lean_call(inputs, shape):
    hidden, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids = inputs
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
        fp8_w8a8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.deep_gemm_moe import DeepGemmExperts
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    H, N, E, topk = shape["H"], shape["N"], shape["E"], shape["topk"]
    bn, bk = shape["block_shape"]

    quant_cfg = fp8_w8a8_moe_quant_config(
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        block_shape=[bn, bk],
        per_act_token_quant=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=topk,
        hidden_dim=H,
        intermediate_size_per_partition=N,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.TopK,
        device="cuda",
    )
    experts = DeepGemmExperts(moe_cfg, quant_cfg)

    M = hidden.shape[0]
    output_buf = torch.empty(M, H, dtype=torch.bfloat16, device=DEV)
    ws1_shape, ws2_shape, _out_shape = experts.workspace_shapes(
        M, N, H, topk, E, E, None, MoEActivation.SILU,
    )
    workspace13 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=DEV)
    workspace2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=DEV)

    tids32 = topk_ids.to(torch.int32)

    def call():
        # Per-token-per-bk-group activation quant, output [M, H/bk] scales.
        a1q, a1q_scale = per_token_group_quant_fp8(hidden, group_size=bk)
        experts.apply(
            output=output_buf,
            hidden_states=a1q,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=tids32,
            activation=MoEActivation.SILU,
            global_num_experts=E,
            expert_map=None,
            a1q_scale=a1q_scale,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return output_buf

    return call


# =========================================================================
# Kernel 4: flashinfer.cutlass_fused_moe (FP8 block-scale path on sm_90)
# =========================================================================
def make_flashinfer_cutlass_call(inputs, shape):
    hidden, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids = inputs
    import flashinfer
    from flashinfer.fused_moe import ActivationType

    H = shape["H"]
    M = hidden.shape[0]
    out_buf = torch.empty(M, H, dtype=torch.bfloat16, device=DEV)

    def call():
        flashinfer.cutlass_fused_moe(
            input=hidden,
            token_selected_experts=topk_ids.to(torch.int32),
            token_final_scales=topk_weights,
            fc1_expert_weights=w13,
            fc2_expert_weights=w2,
            output=out_buf,
            output_dtype=torch.bfloat16,
            quant_scales=[w13_scale, w2_scale],
            input_sf=None,
            use_deepseek_fp8_block_scale=True,
            activation_type=ActivationType.Swiglu,
            tune_max_num_tokens=8192,
        )
        return out_buf

    return call


KERNELS: list[tuple[str, Callable]] = [
    ("fast_infer.fast_infer_moe", make_fast_infer_call),
    ("vllm.fused_experts (Triton)", make_vllm_triton_call),
    ("DeepGEMM (lean)", make_vllm_deepgemm_lean_call),
    ("flashinfer.cutlass_fused_moe", make_flashinfer_cutlass_call),
]


# =========================================================================
# CLI / main
# =========================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=[k for k in MODELS.keys()
                                       if MODELS[k]["scheme"] == "block128x128"],
                   default=None,
                   help="Model key from test_utils.MODELS. Block-FP8 schemes "
                        "only; per_tensor models (e.g. mixtral_8x7b_tp8) are "
                        "not supported by this benchmark.")
    p.add_argument("--shape", default=None,
                   help="Explicit shape: H=<int>,N=<int>,E=<int>,topk=<int>"
                        "[,bn=<int>,bk=<int>][,activation=<silu|gelu|relu>]")
    p.add_argument("--num-gpus", type=int, default=1,
                   help="Number of GPUs for parallel worker dispatch (one M per "
                        "worker). Does NOT change shape — TP is encoded in the "
                        "model key (e.g. deepseek_v3_tp8 means TP=8).")
    p.add_argument("--m-list", default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192",
                   help="Comma-sep list of M values to sweep.")
    p.add_argument("--output", default=None,
                   help="CSV output path. Default: /tmp/moe_competitors_<tag>.csv")
    p.add_argument("--worker", type=int, default=None,
                   help="(internal) Worker mode: time all kernels at this M, exit.")
    p.add_argument("--worker-shape", default=None,
                   help="(internal) Shape JSON for worker.")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--capture-runs", type=int, default=8)
    p.add_argument("--replays", type=int, default=15)
    p.add_argument(
        "--skip-candidates",
        default="",
        help="Comma-separated substrings; any candidate whose name contains one of "
             "these is skipped. Example: 'DeepGEMM,flashinfer' to keep only "
             "fast_infer + vLLM Triton.",
    )
    args = p.parse_args()
    if args.worker is None and (bool(args.model) == bool(args.shape)):
        p.error("specify exactly one of --model or --shape")
    return args


def resolve_shape(args) -> tuple[dict, str]:
    """Return (shape_dict, tag)."""
    if args.model:
        return shape_from_model(args.model)
    parts = dict(p.split("=") for p in args.shape.split(","))
    shape = dict(
        H=int(parts["H"]), N=int(parts["N"]),
        E=int(parts["E"]), topk=int(parts["topk"]),
        block_shape=(int(parts.get("bn", 128)), int(parts.get("bk", 128))),
        activation=parts.get("activation", "silu"),
    )
    tag = (f"H{shape['H']}_N{shape['N']}_E{shape['E']}_"
           f"topk{shape['topk']}_b{shape['block_shape'][0]}x{shape['block_shape'][1]}")
    return shape, tag


def worker_main(M, shape, warmup, capture_runs, replays, skip_substrings):
    """One M, all kernels, write CSV rows on stdout."""
    print(f"[worker M={M}] starting", flush=True)

    # vLLM's DeepGEMM path can need workspace manager init (normally set
    # up by GPUModelRunner during full-model load). Best-effort.
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
        init_workspace_manager(torch.device("cuda"))
    except Exception as e:
        print(f"  (workspace init failed: {type(e).__name__}: {e})")

    inputs = make_inputs(M, shape)
    out_lines = []
    for name, factory in KERNELS:
        if any(s and s in name for s in skip_substrings):
            print(f"  {name:36s}  SKIPPED  (matches --skip-candidates)")
            continue
        try:
            kcall = factory(inputs, shape)
        except Exception as e:
            print(f"  {name:36s}  SETUP-FAIL  {type(e).__name__}: {str(e)[:100]}")
            out_lines.append((M, name, float("nan")))
            continue
        try:
            t = cuda_graph_median_us(
                kcall, warmup=warmup, capture_runs=capture_runs, replays=replays,
            )
        except Exception as e:
            print(f"  {name:36s}  ERR  {type(e).__name__}: {str(e)[:100]}")
            t = float("nan")
        out_lines.append((M, name, t))
        disp = f"{t:7.2f} µs" if t == t else "    n/a"
        print(f"  {name:36s}  {disp}")

    for row in out_lines:
        print(f"##ROW {row[0]},{row[1]},{row[2]}", flush=True)


def parent_main(args):
    shape, tag = resolve_shape(args)
    out_csv = args.output or f"/tmp/moe_competitors_{tag}.csv"
    M_list = [int(x) for x in args.m_list.split(",")]

    print(f"Device: {torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    print(f"Tag:   {tag}")
    print(f"Shape: H={shape['H']} N={shape['N']} E={shape['E']} topk={shape['topk']}  "
          f"block={shape['block_shape']} activation={shape['activation']}")
    print(f"M_list: {M_list}")

    # Subprocess per M for crash isolation (FlashInfer can corrupt CUDA
    # context at large M on H200 deepseek block-FP8 path).
    rows: list[tuple[int, str, float]] = []
    import json
    for M in M_list:
        print(f"\n=== M = {M} (subprocess-isolated) ===")
        cmd = [
            sys.executable, "-W", "ignore", "-u", "-m",
            "test.kernel.fast_infer_moe.bench_latency",
            "--worker", str(M),
            "--worker-shape", json.dumps(shape),
            "--warmup", str(args.warmup),
            "--capture-runs", str(args.capture_runs),
            "--replays", str(args.replays),
            "--skip-candidates", args.skip_candidates,
        ]
        env = {**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "src")}
        try:
            r = subprocess.run(cmd, env=env, capture_output=True,
                               timeout=600, text=True)
        except subprocess.TimeoutExpired:
            print(f"  worker for M={M} timed out")
            continue
        for line in r.stdout.splitlines():
            if line.startswith("##ROW "):
                _, payload = line.split(" ", 1)
                m_s, name, t_s = payload.split(",", 2)
                rows.append((int(m_s), name, float(t_s)))
            else:
                print(line)
        if r.returncode != 0 and r.stderr:
            print(f"  (worker stderr): {r.stderr[:300]}")

    # ---- Markdown table ----
    print()
    print("=" * 110)
    print(f"SUMMARY — {tag}  block-FP8 {shape['block_shape']} {shape['activation']}")
    print("           latency µs/call (CUDA-graph replay, lower is better)")
    print("=" * 110)
    kernel_names = [k for k, _ in KERNELS]
    header = f"{'M':>6} | " + " | ".join(f"{n[:30]:>30}" for n in kernel_names)
    print(header)
    print("-" * len(header))
    by_M: dict[int, dict[str, float]] = {}
    for M, name, t in rows:
        by_M.setdefault(M, {})[name] = t
    for M in M_list:
        cells = []
        for n in kernel_names:
            t = by_M.get(M, {}).get(n, float("nan"))
            cells.append("    n/a" if t != t else f"{t:7.2f}")
        print(f"{M:>6} | " + " | ".join(f"{c:>30}" for c in cells))

    # ---- CSV ----
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M", "kernel", "latency_us"])
        for row in rows:
            w.writerow(row)
    print(f"\nCSV written: {out_csv}")


def main():
    args = parse_args()
    skip = [s.strip() for s in args.skip_candidates.split(",") if s.strip()]
    if args.worker is not None:
        import json
        shape = json.loads(args.worker_shape)
        shape["block_shape"] = tuple(shape["block_shape"])
        worker_main(args.worker, shape, args.warmup, args.capture_runs,
                    args.replays, skip)
        return
    parent_main(args)


if __name__ == "__main__":
    main()
