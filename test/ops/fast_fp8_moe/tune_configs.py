# SPDX-License-Identifier: Apache-2.0
"""Find optimal fast_infer_moe tile configs per (M, model).

Sweeps the kernel's tile-config parameter space, benchmarks each
candidate under CUDA-graph timing, and writes the per-bucket winners
to a JSON sidecar that the runtime path picks up automatically.

Output path::

    src/fast_infer/ops/fast_fp8_moe/tuned_configs/<hw>/<filename>.json

The filename encodes the shape (E, N, K, top_k, scheme) so different
shapes don't collide. The kernel reads these via the
``register_tuned_dir(...)`` API; see ``kernel_configs.py`` for the
loader.

Usage::

    # Tune all M buckets for one model (recommended). Uses all visible GPUs.
    python -m test.ops.fast_fp8_moe.tune_configs \
        --model qwen3_next_80b_tp4 --num-gpus 8

    # Tune only a few M values (faster smoke):
    python -m test.ops.fast_fp8_moe.tune_configs \
        --model deepseek_v3_tp8 --m-values 1,16,128,1024

    # Custom shape via --E/--N/--K/--top-k:
    python -m test.ops.fast_fp8_moe.tune_configs \
        --E 256 --N 256 --K 7168 --top-k 8 --scheme block128x128

    # Skip the per-M sweep, only tune SITL + overlap thresholds:
    python -m test.ops.fast_fp8_moe.tune_configs \
        --model qwen3_next_80b_tp4 --thresholds-only

The tuner uses one process per GPU and shards M values across them.
A fatal CUDA error in one worker (illegal memory access from a bad
config) kills only that worker's pending M values; other GPUs keep
going.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from test.test_utils import (
    add_model_args,
    block_shape_for_scheme,
    make_test_data,
    resolve_model_args,
)


DEFAULT_M = "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"


# ============================================================
# Candidate generation
# ============================================================

def generate_candidates(N: int, K: int) -> List[Dict[str, Any]]:
    """Enumerate valid tile configs for a given (N, K)."""
    block_ms  = [8, 16, 32, 64, 128]
    block_ns  = [bn for bn in [32, 64, 128] if N % bn == 0]
    block_ks  = [bk for bk in [64, 128, 256] if K % bk == 0]
    group_ms  = [1, 4, 8]
    warps     = [4, 8]
    stages    = [3, 4, 5]
    split_k2s = [1, 2, 4]
    ws_opts   = [False, True]
    modes = [
        {"use_dynamic_tma": True,  "use_block_ptr": False},
        {"use_dynamic_tma": False, "use_block_ptr": True},
        {"use_dynamic_tma": False, "use_block_ptr": False},
    ]

    out = []
    for bm, bn, bk, gm, nw, ns, mode, ws, sk2 in itertools.product(
        block_ms, block_ns, block_ks, group_ms, warps, stages, modes, ws_opts, split_k2s,
    ):
        if sk2 > 1 and (K // bk) % sk2 != 0:
            continue
        out.append({
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm,
            "num_warps": nw, "num_stages": ns,
            "split_k2": sk2, "use_ws": ws,
            **mode,
        })
    return out


def _fmt_cfg(cfg: Dict[str, Any]) -> str:
    mode = "dtma" if cfg["use_dynamic_tma"] else ("bp" if cfg["use_block_ptr"] else "ptr")
    ws = "+ws" if cfg.get("use_ws") else ""
    sk = f"+sk{cfg['split_k2']}" if cfg.get("split_k2", 1) > 1 else ""
    return (f"BM={cfg['BLOCK_M']:>3} BN={cfg['BLOCK_N']:>3} BK={cfg['BLOCK_K']:>3} "
            f"GM={cfg['GROUP_M']:>2} nw={cfg['num_warps']} ns={cfg['num_stages']} {mode}{ws}{sk}")


# ============================================================
# Per-config benchmark
# ============================================================

def _check_cuda_health() -> bool:
    """Return True if the CUDA context is still healthy."""
    try:
        torch.cuda.synchronize()
        return True
    except torch.cuda.CudaError:
        return False


def benchmark_config(
    hidden, w13, w2, tw, tids, w13s, w2s,
    E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str,
    cfg: Dict[str, Any],
    *, warmup: int = 3, iters: int = 10,
) -> Optional[float]:
    """Run one (cfg) under CUDA graph timing. Returns median µs, or None on error."""
    from fast_infer.kernels.fast_infer_moe import launch
    from fast_infer.ops.fast_fp8_moe.kernel_configs import _complete, _validate

    block_shape = block_shape_for_scheme(scheme)
    cfg = _validate(_complete(cfg), N, K)
    per_act_token = block_shape is not None

    kw = dict(
        config=cfg,
        sitl_max_pairs=24,        # use defaults for benchmarking
        overlap_min_m=8192,
        activation=activation,
        block_shape=block_shape,
        per_act_token=per_act_token,
    )

    def fn():
        return launch(hidden, w13, w2, tw, tids, w13s, w2s, E, N, K, **kw)

    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="relaxed"):
            fn()
        torch.cuda.synchronize()
    except Exception:
        if not _check_cuda_health():
            raise   # fatal context corruption; bubble to worker
        torch.cuda.empty_cache()
        return None

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return sorted(times)[len(times) // 2]


# ============================================================
# Per-M search
# ============================================================

def find_best_for_M(
    M: int, E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str,
    candidates: List[Dict[str, Any]],
    device: torch.device,
    routing: str = "uniform",
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Sweep all candidates, return (best_cfg, best_us)."""
    hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
        M, E, N, K, top_k, device, routing=routing, scheme=scheme,
    )
    best: Tuple[Optional[Dict[str, Any]], float] = (None, float("inf"))
    for i, cfg in enumerate(candidates):
        us = benchmark_config(
            hidden, w13, w2, tw, tids, w13s, w2s,
            E, N, K, top_k, scheme, activation, cfg,
        )
        if us is not None and us < best[1]:
            best = (cfg, us)
        if (i + 1) % 100 == 0:
            print(f"    M={M}: {i+1}/{len(candidates)} tested", flush=True)
    return best


# ============================================================
# Multi-GPU worker
# ============================================================

def _worker(
    gpu_id: int, m_values: List[int],
    E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str,
    candidates: List[Dict[str, Any]],
    routing: str,
) -> Dict[int, Tuple[Optional[Dict[str, Any]], float]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda")
    out: Dict[int, Tuple[Optional[Dict[str, Any]], float]] = {}
    for M in m_values:
        try:
            cfg, us = find_best_for_M(
                M, E, N, K, top_k, scheme, activation,
                candidates, device, routing,
            )
        except Exception as exc:
            print(f"GPU{gpu_id} M={M}: FATAL CUDA ({exc}). "
                  f"Returning {len(out)} M-bucket results.", flush=True)
            break
        out[M] = (cfg, us)
        if cfg:
            print(f"GPU{gpu_id} M={M:>5}: {us:>7.0f} µs   {_fmt_cfg(cfg)}", flush=True)
    return out


# ============================================================
# Threshold tuning (SITL + overlap)
# ============================================================

def _bench_launch(
    M: int, E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str,
    device: torch.device, routing: str,
    *, sitl_max_pairs: int, overlap_min_m: int,
    cuda_graphs: bool = True,
    warmup: int = 3, iters: int = 20,
) -> float:
    from fast_infer.kernels.fast_infer_moe import launch
    from fast_infer.ops.fast_fp8_moe.kernel_configs import get_config

    block_shape = block_shape_for_scheme(scheme)
    cfg = get_config(M, E, N, K, top_k, block_shape=block_shape)

    hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
        M, E, N, K, top_k, device, routing=routing, scheme=scheme,
    )

    kw = dict(
        config=cfg,
        sitl_max_pairs=sitl_max_pairs,
        overlap_min_m=overlap_min_m,
        activation=activation,
        block_shape=block_shape,
        per_act_token=block_shape is not None,
    )

    def fn():
        return launch(hidden, w13, w2, tw, tids, w13s, w2s, E, N, K, **kw)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if cuda_graphs:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="relaxed"):
            fn()
        torch.cuda.synchronize()
        runner = g.replay
    else:
        runner = fn

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return sorted(times)[len(times) // 2]


def tune_sitl_max_pairs(
    E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str, device: torch.device,
    routing: str = "uniform",
) -> int:
    """Find the largest M*top_k pair count where SITL beats moe_align_block_size.

    Decode is always graph-captured in production, so we time under CUDA graphs.
    """
    print(f"\n[SITL tuning under CUDA graphs] routing={routing}")
    print(f"  {'M':>4} {'pairs':>6} {'SITL µs':>10} {'moe_align µs':>14} {'SITL win':>10}")

    best_pairs = 0
    for M in [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]:
        pairs = M * top_k
        sitl_us = _bench_launch(
            M, E, N, K, top_k, scheme, activation, device, routing,
            sitl_max_pairs=pairs + 1, overlap_min_m=10**9, cuda_graphs=True,
        )
        fallback_us = _bench_launch(
            M, E, N, K, top_k, scheme, activation, device, routing,
            sitl_max_pairs=0, overlap_min_m=10**9, cuda_graphs=True,
        )
        win = sitl_us < fallback_us
        if win:
            best_pairs = pairs
        print(f"  {M:>4} {pairs:>6} {sitl_us:>10.1f} {fallback_us:>14.1f} "
              f"{'yes' if win else 'no':>10}", flush=True)
        if not win and M >= 16:
            break
    return best_pairs


def tune_overlap_min_m(
    E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str, device: torch.device,
    routing: str = "uniform",
) -> int:
    """Find the smallest prefill M where stream-overlap beats sequential.

    Prefill is typically NOT graph-captured (variable shapes), so we
    benchmark in eager mode here.
    """
    print(f"\n[Overlap tuning under eager mode] routing={routing}")
    print(f"  {'M':>5} {'overlap µs':>12} {'seq µs':>10} {'overlap win':>12}")

    best_m: Optional[int] = None
    for M in [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 10240]:
        overlap_us = _bench_launch(
            M, E, N, K, top_k, scheme, activation, device, routing,
            sitl_max_pairs=0, overlap_min_m=0, cuda_graphs=False,
        )
        seq_us = _bench_launch(
            M, E, N, K, top_k, scheme, activation, device, routing,
            sitl_max_pairs=0, overlap_min_m=10**9, cuda_graphs=False,
        )
        win = overlap_us < seq_us
        if win and best_m is None:
            best_m = M
        print(f"  {M:>5} {overlap_us:>12.1f} {seq_us:>10.1f} "
              f"{'yes' if win else 'no':>12}", flush=True)
    return best_m if best_m is not None else 10**9


# ============================================================
# JSON sidecar emission
# ============================================================

def filename_for_shape(E: int, N: int, K: int, top_k: int, scheme: str) -> str:
    """``E=...,N=...,K=...,topk=...[,qs=...]`` matching the loader's regex."""
    base = f"E={E},N={N},K={K},topk={top_k}"
    if scheme == "per_tensor":
        return base + ".json"
    if scheme == "block128x128":
        return base + ",qs=block128x128.json"
    return base + f",qs={scheme}.json"


def detect_hw_key() -> str:
    """Detect the hardware key the kernel-configs loader uses."""
    override = os.environ.get("FAST_INFER_HW")
    if override:
        return override
    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0).lower()
    if "h200" in name:
        return "h200"
    if "h100" in name:
        return "h100"
    return "h200"  # safe default for Hopper


def repo_tuned_configs_dir(hw: str) -> Path:
    """Path to the in-tree ``ops/fast_fp8_moe/tuned_configs/<hw>/`` dir."""
    here = Path(__file__).resolve()
    repo = here.parents[3]   # test/ops/fast_fp8_moe/ -> repo
    return repo / "src" / "fast_infer" / "ops" / "fast_fp8_moe" / "tuned_configs" / hw


def write_sidecar(
    results: Dict[int, Tuple[Optional[Dict[str, Any]], float]],
    E: int, N: int, K: int, top_k: int,
    scheme: str, activation: str,
    out_path: Path,
    sitl_max_pairs: Optional[int] = None,
    overlap_min_m: Optional[int] = None,
    *,
    merge: bool = False,
) -> None:
    """Write the tuned-config JSON sidecar.

    ``merge=False`` (default): build the payload from scratch. Used when
    the per-M tile sweep produced fresh ``results`` and we want them to
    replace whatever was on disk.

    ``merge=True``: read the existing sidecar (if any), preserve its
    ``buckets`` dict and any other fields, and patch only the keys that
    were provided in this call (i.e. just ``sitl_max_pairs`` and
    ``overlap_min_m`` when called from the ``--thresholds-only`` path).
    """
    if merge and out_path.exists():
        try:
            payload: Dict[str, Any] = json.loads(out_path.read_text())
            if not isinstance(payload, dict):
                payload = {}
        except (json.JSONDecodeError, OSError):
            payload = {}
    else:
        payload = {}

    # Always refresh the header. Cheap, and protects against a stale
    # sidecar that was generated for a different shape/scheme.
    payload["shape"] = {"E": E, "N": N, "K": K, "topk": top_k}
    payload["activation"] = activation
    payload["scheme"] = scheme
    if scheme == "block128x128":
        payload["block_shape"] = [128, 128]
        payload["per_act_token"] = True

    # Buckets: replace if we have fresh results, else keep what's on disk
    # (or initialize empty if creating a new sidecar).
    if results:
        new_buckets: Dict[str, Dict[str, Any]] = {}
        for M in sorted(results.keys()):
            cfg, _us = results[M]
            if cfg is None:
                continue
            new_buckets[str(M)] = cfg
        if merge:
            existing = payload.get("buckets", {}) or {}
            existing.update(new_buckets)
            payload["buckets"] = existing
        else:
            payload["buckets"] = new_buckets
    else:
        payload.setdefault("buckets", {})

    if sitl_max_pairs is not None:
        payload["sitl_max_pairs"] = sitl_max_pairs
    if overlap_min_m is not None and overlap_min_m < 10**9:
        payload["overlap_min_m"] = overlap_min_m

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


# ============================================================
# CLI
# ============================================================

def build_parser():
    p = argparse.ArgumentParser(
        description="Find optimal fast_infer_moe tile configs per (M, model).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_model_args(p)
    p.add_argument("--m-values", default=DEFAULT_M, help="Comma-separated M values to tune")
    p.add_argument("--num-gpus", type=int, default=1,
                   help="GPUs for parallel sweep (default: 1)")
    p.add_argument("--routing", default="uniform",
                   help="Routing distribution to optimize for")
    p.add_argument("--tune-thresholds", action="store_true",
                   help="Also tune sitl_max_pairs and overlap_min_m for this model")
    p.add_argument("--thresholds-only", action="store_true",
                   help="Skip tile-config sweep, only tune the two thresholds")
    p.add_argument("--no-write", action="store_true",
                   help="Print results, do not write the JSON sidecar")
    p.add_argument("--output-path", type=str, default=None,
                   help="Override sidecar output path (default: in-tree tuned_configs/<hw>/<filename>)")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        print("ERROR: no CUDA device.", file=sys.stderr)
        return 1

    E, N, K, top_k, scheme, activation = resolve_model_args(args)
    m_values = [int(x) for x in args.m_values.split(",")]
    candidates = generate_candidates(N, K)

    print(f"E={E} N={N} K={K} top_k={top_k} scheme={scheme} activation={activation}")
    print(f"M: {m_values}")
    print(f"candidates per M: {len(candidates)}")
    print(f"GPUs: {args.num_gpus}")
    print()

    # ── Per-M tile-config sweep ──────────────────────────────
    results: Dict[int, Tuple[Optional[Dict[str, Any]], float]] = {}
    if not args.thresholds_only:
        if args.num_gpus <= 1:
            results = _worker(
                0, m_values, E, N, K, top_k, scheme, activation,
                candidates, args.routing,
            )
        else:
            import multiprocessing as mp
            chunks: List[List[int]] = [[] for _ in range(args.num_gpus)]
            for i, m in enumerate(m_values):
                chunks[i % args.num_gpus].append(m)
            # Use 'spawn' so workers don't inherit a CUDA-initialized parent.
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.num_gpus) as pool:
                worker_results = pool.starmap(
                    _worker,
                    [(g, chunks[g], E, N, K, top_k, scheme, activation,
                      candidates, args.routing)
                     for g in range(args.num_gpus)],
                )
            for partial in worker_results:
                results.update(partial)

    # ── Threshold tuning ─────────────────────────────────────
    sitl_max_pairs: Optional[int] = None
    overlap_min_m: Optional[int] = None
    if args.tune_thresholds or args.thresholds_only:
        device = torch.device("cuda")
        sitl_max_pairs = tune_sitl_max_pairs(
            E, N, K, top_k, scheme, activation, device, args.routing,
        )
        overlap_min_m = tune_overlap_min_m(
            E, N, K, top_k, scheme, activation, device, args.routing,
        )
        print(f"\nfinal: sitl_max_pairs={sitl_max_pairs} overlap_min_m={overlap_min_m}")

    # ── Persist ──────────────────────────────────────────────
    if args.no_write:
        print("\n--no-write: skipping sidecar write")
        return 0

    hw = detect_hw_key()
    fname = filename_for_shape(E, N, K, top_k, scheme)
    if args.output_path:
        out_path = Path(args.output_path)
    else:
        out_path = repo_tuned_configs_dir(hw) / fname

    write_sidecar(
        results, E, N, K, top_k, scheme, activation, out_path,
        sitl_max_pairs=sitl_max_pairs, overlap_min_m=overlap_min_m,
        merge=args.thresholds_only,
    )
    if args.thresholds_only:
        print(f"\npatched thresholds in {out_path} (existing buckets preserved)")
    else:
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
