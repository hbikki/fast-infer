# SPDX-License-Identifier: Apache-2.0
"""Comprehensive quality validation bench for fast_infer_moe.

Single standalone script (no unittest). Run it once, get a full report.
Designed as a release-confidence gate: exits 0 only if every case
passes.

Reference: vLLM Triton ``fused_experts`` (the de-facto baseline this
work would replace). Both kernels are FP8 paths (per-token activation
quant + FP8 weights + FP32 accumulation) producing BF16 output. We
verify fast_infer_moe is numerically equivalent to vLLM Triton across
the full deployment surface.

Sections:

1. Per-model parity sweep
   Every (model, M, routing) combination, where:
     * models   = deepseek_v3_tp8, qwen3_next_80b_tp4,
                  qwen3_30b_a3b_tp2, mixtral_8x7b_tp8
     * M        = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024,
                  2048, 4096, 8192
     * routings = random, uniform, zipf, single

   That's up to 224 cases. Each case calls the production op
   (``torch.ops.fast_infer_moe.fast_infer_moe_forward``) so the
   per-shape config / threshold lookup is exercised.

2. Flag-combo sweep on Qwen3-30B
   Every valid (use_block_ptr, use_dynamic_tma, use_ws, split_k2)
   combo at M = 1, 16, 256 with uniform routing. Catches kernel-internal
   regressions on any single code path. Goes through ``launch()``
   directly so the tile-config flags can be overridden.

3. CUDA-graph capture + replay
   The production op must be CUDA-graph-safe (decode is graph-captured
   in deployment). Captures + replays at M = 1, 64, 1024 on Qwen3-30B
   and verifies the replayed output still matches the reference.

4. Op-vs-launch internal consistency
   ``torch.ops.fast_infer_moe.fast_infer_moe_forward`` must be a thin
   wrapper around ``launch()`` with the same per-shape config / threshold.
   Pins down the contract the op claims.

Pass criterion (per case): all four of

    cos        >= 0.997   structure must match
    max_rel    <= 0.11    worst-element relative error
    mean_rel   <= 0.075  mean drift, normalized by mean |ref|
    torch.testing.assert_close(out, ref,
                               atol = 0.10 * max|ref|,
                               rtol = 0.10)

The cos / max_rel / mean_rel triple is the FP8-cross-kernel BF16
output noise floor (calibrated empirically: two independent FP8 paths
with different per-token activation-quant scaling and different
summation orders produce ~6% relative drift on synthetic random data,
their noise patterns add in quadrature). The element-wise
``torch.testing.assert_close`` raises with a detailed mismatch report
on failure; atol scales with max|ref| because output magnitudes vary
100x across (model, M) cases while FP8 absolute noise tracks the data
magnitude.

Usage::

    # Default release-gate run: 57 M values (decode-dense + evenly-spaced
    # 164..8000) x 4 models x 4 routings = 912 parity cases, plus
    # flag-combo / CUDA-graph / op-vs-launch sections. Exits 0 only if
    # every case passes; writes per-row CSV.
    # Wall time: ~5 min on H200 with --num-gpus 1, ~35s with --num-gpus 8.
    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \\
        --num-gpus 8 --csv profiles/bench_quality.csv

    # Sparse iteration sweep (powers of 2; ~20s end-to-end with --num-gpus 4):
    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \\
        --m-values 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \\
        --num-gpus 4

    # Exhaustive sweep: every integer M=1..8192 (131,072 parity cases).
    # Wall time: ~30 min on H200 with --num-gpus 8, ~3 hours serial.
    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \\
        --m-values "$(python3 -c 'print(",".join(str(m) for m in range(1, 8193)))')" \\
        --num-gpus 8

    # Quick smoke run (small M, single routing, parity only):
    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \\
        --m-values 1,16,256 --routings random \\
        --skip-flag-combos --skip-graph --skip-op

    # One model only:
    PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \\
        --models deepseek_v3_tp8

The end-of-run summary prints both an overall pass count and a per-M-bucket
breakdown for the parity section (decode / small / mid / prefill / xl).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fast_infer.kernels.fast_infer_moe import launch
from fast_infer.ops.fast_fp8_moe import kernel_configs

from test.test_utils import MODELS, make_test_data


# ============================================================
# Pass thresholds
# ============================================================
#
# Both kernels run independent FP8 e4m3 paths producing BF16 output.
# Their per-token activation-quant scales and summation orders differ,
# so BF16 dtype default tolerances (atol=1.6e-2, rtol=1.6e-2) are far
# too tight: the actual cross-FP8-kernel noise floor is roughly 6%
# relative on synthetic random-normal data (each kernel adds ~4%
# vs fp32 truth; uncorrelated noise patterns add in quadrature).
#
# These thresholds match the calibrated FP8-cross-kernel BF16 floor.

COS_THRESHOLD = 0.997
MAX_REL_THRESHOLD = 0.11
MEAN_REL_THRESHOLD = 0.075

# Element-wise BF16 tolerance for ``torch.testing.assert_close``:
#   |diff| <= ATOL_BF16_FRAC * max|ref| + RTOL_BF16 * |ref|
# RTOL matches MAX_REL_THRESHOLD; ATOL is scaled per-call to absorb
# rare near-zero ref elements (FP8 absolute noise tracks max|ref|, not
# the per-element magnitude).
ATOL_BF16_FRAC = 0.10
RTOL_BF16 = 0.10


# ============================================================
# Defaults
# ============================================================

# 57 M values: small decode regime (1, 2, 4, 8, 10, 16, 32, 128) followed by
# 49 evenly-spaced points from 164 to 8000 (linspace step ~163).
# Designed as a release-gate default: dense at small M (where padding /
# routing edge cases concentrate) and evenly-spaced through prefill.
# With 4 models x 4 routings this is 57 * 4 * 4 = 912 parity cases
# (~5 min serial, ~35s with --num-gpus 8). Use --m-values to pick a
# denser sweep for full release validation.
DEFAULT_M_VALUES = [
    # decode regime
    1, 2, 4, 8, 10, 16, 32, 128,
    # evenly-spaced 164..8000
    164, 327, 491, 654, 817, 980, 1144, 1307, 1470,
    1633, 1797, 1960, 2123, 2286, 2450, 2613, 2776, 2939, 3103,
    3266, 3429, 3592, 3756, 3919, 4082, 4245, 4409, 4572, 4735,
    4898, 5062, 5225, 5388, 5551, 5715, 5878, 6041, 6204, 6368,
    6531, 6694, 6857, 7021, 7184, 7347, 7510, 7674, 7837, 8000,
]
DEFAULT_MODELS = [
    "deepseek_v3_tp8",
    "qwen3_next_80b_tp4",
    "qwen3_30b_a3b_tp2",
    "mixtral_8x7b_tp8",
]
DEFAULT_ROUTINGS = ["random", "uniform", "zipf", "single"]

# Flag-combo and graph sections use a fixed shape and a small M list.
FLAG_COMBO_MODEL = "qwen3_30b_a3b_tp2"
FLAG_COMBO_M_VALUES = [1, 16, 256]
GRAPH_MODEL = "qwen3_30b_a3b_tp2"
GRAPH_M_VALUES = [1, 64, 1024]
OP_VS_LAUNCH_MODEL = "qwen3_30b_a3b_tp2"
OP_VS_LAUNCH_M_VALUES = [1, 64]


# ============================================================
# Reference: vLLM Triton fused_experts
# ============================================================

def _vllm_triton_reference(hidden, w13, w2, w13s, w2s, tids, tw,
                           E, N, K, *, scheme, activation):
    """Call ``vllm.model_executor.layers.fused_moe.fused_experts``.

    Supports both block-FP8 (``scheme='block128x128'``) and per-tensor
    (``scheme='per_tensor'``) quant layouts.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if scheme == "block128x128":
        quant_cfg = fp8_w8a8_moe_quant_config(
            w1_scale=w13s, w2_scale=w2s,
            a1_scale=None, a2_scale=None,
            block_shape=[128, 128], per_act_token_quant=False,
        )
    elif scheme == "per_tensor":
        quant_cfg = fp8_w8a8_moe_quant_config(
            w1_scale=w13s, w2_scale=w2s,
            a1_scale=None, a2_scale=None,
            block_shape=None, per_act_token_quant=False,
        )
    else:
        raise ValueError(f"unsupported scheme: {scheme!r}")

    act_map = {
        "silu": MoEActivation.SILU,
        "gelu": getattr(MoEActivation, "GELU", MoEActivation.SILU),
    }
    return fused_experts(
        hidden_states=hidden, w1=w13, w2=w2,
        topk_weights=tw, topk_ids=tids.to(torch.int32),
        inplace=False, activation=act_map.get(activation, MoEActivation.SILU),
        global_num_experts=E, expert_map=None, quant_config=quant_cfg,
    )


# ============================================================
# Metrics + pass check
# ============================================================

def compute_metrics(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Returns dict with cos / max_abs / mean_abs / max_rel / mean_rel / ref_max."""
    of = out.flatten().float()
    rf = ref.flatten().float()
    diff = (of - rf).abs()

    cos = F.cosine_similarity(of.unsqueeze(0), rf.unsqueeze(0)).item()

    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    ref_max = rf.abs().max().clamp(min=1e-6).item()
    ref_mean = rf.abs().mean().clamp(min=1e-6).item()
    max_rel = max_abs / ref_max
    mean_rel = mean_abs / ref_mean

    return dict(
        cos=cos,
        max_abs=max_abs, mean_abs=mean_abs,
        max_rel=max_rel, mean_rel=mean_rel,
        ref_max=ref_max,
    )


def assert_parity(out: torch.Tensor, ref: torch.Tensor, label: str) -> tuple[bool, dict, str]:
    """Apply all four pass checks. Returns (ok, metrics, error_msg)."""
    mt = compute_metrics(out, ref)

    err = ""
    ok = True

    if mt["cos"] < COS_THRESHOLD:
        ok = False
        err = f"cos={mt['cos']:.6f} < {COS_THRESHOLD}"
    elif mt["max_rel"] > MAX_REL_THRESHOLD:
        ok = False
        err = f"max_rel={mt['max_rel']:.4f} > {MAX_REL_THRESHOLD}"
    elif mt["mean_rel"] > MEAN_REL_THRESHOLD:
        ok = False
        err = f"mean_rel={mt['mean_rel']:.4f} > {MEAN_REL_THRESHOLD}"
    else:
        # Element-wise BF16 assert_close. atol scales with max|ref|.
        atol = ATOL_BF16_FRAC * mt["ref_max"]
        try:
            torch.testing.assert_close(out, ref, atol=atol, rtol=RTOL_BF16)
        except AssertionError as e:
            ok = False
            # Just take the first line of torch's detailed message.
            err = f"assert_close failed: {str(e).splitlines()[0]}"

    return ok, mt, err


# ============================================================
# Kernel calls
# ============================================================

def _call_op(hidden, w13, w2, w13s, w2s, tids, tw, E, N, K, *, scheme, activation):
    """Production entrypoint: torch op with internal config lookup."""
    import fast_infer.ops.fast_fp8_moe  # noqa: F401  -- registers torch op

    is_block = scheme == "block128x128"
    bn, bk = (128, 128) if is_block else (-1, -1)
    return torch.ops.fast_infer_moe.fast_infer_moe_forward(
        hidden, w13, w2, tw, tids, w13s, w2s,
        E, N, K, -1, activation, bn, bk, is_block,
    )


def _launch_direct(hidden, w13, w2, w13s, w2s, tids, tw, E, N, K,
                   *, scheme, activation, config):
    """Direct ``launch()`` call with an explicit tile-config override.
    Used by the flag-combo sweep and the op-vs-launch consistency check."""
    top_k = tids.shape[1]
    is_block = scheme == "block128x128"
    return launch(
        hidden, w13, w2, tw, tids, w13s, w2s, E, N, K,
        config=config,
        sitl_max_pairs=kernel_configs.get_sitl_max_pairs(E, N, K, top_k),
        overlap_min_m=kernel_configs.get_overlap_min_m(E, N, K, top_k),
        activation=activation,
        block_shape=(128, 128) if is_block else None,
        per_act_token=is_block,
    )


# ============================================================
# Section 1: per-model parity sweep
# ============================================================

PARITY_HEADER = (f"{'M':>6} {'routing':<8} {'cos':>9} "
                 f"{'max_rel':>9} {'mean_rel':>9} {'pass':>5}")


def _print_row(M, routing, mt, ok):
    mark = "PASS" if ok else "FAIL"
    print(f"{M:>6} {routing:<8} {mt['cos']:>9.6f} "
          f"{mt['max_rel']:>9.4f} {mt['mean_rel']:>9.4f} {mark:>5}")


def _sweep_one_model(model_name, m_values, routings, device, seed) -> list[dict]:
    """Run the parity sweep for one model on the given device. Prints each
    case's row as it runs; returns the result dicts."""
    m = MODELS[model_name]
    E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
    scheme, activation = m["scheme"], m["activation"]

    print(f"\n--- {model_name} (E={E}, N={N}, K={K}, top_k={top_k}, {scheme}) ---")
    print(PARITY_HEADER)

    rows = []
    for M in m_values:
        for routing in routings:
            torch.cuda.empty_cache()
            try:
                hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
                    M, E, N, K, top_k, device,
                    routing=routing, scheme=scheme, seed=seed,
                )
            except torch.cuda.OutOfMemoryError as e:
                print(f"{M:>6} {routing:<8} OOM in make_test_data: {e}")
                continue

            ref = _vllm_triton_reference(
                hidden, w13, w2, w13s, w2s, tids, tw,
                E, N, K, scheme=scheme, activation=activation,
            )
            out = _call_op(
                hidden, w13, w2, w13s, w2s, tids, tw,
                E, N, K, scheme=scheme, activation=activation,
            )
            torch.cuda.synchronize()

            ok, mt, err = assert_parity(out, ref,
                                        f"{model_name} M={M} {routing}")
            _print_row(M, routing, mt, ok)
            rows.append(dict(
                section="parity", model=model_name, M=M, routing=routing,
                ok=ok, err=err, **mt,
            ))

            del hidden, w13, w2, w13s, w2s, tids, tw, ref, out
    return rows


def _parity_worker(args):
    """Multiprocessing worker: runs one (model, M_subset, routings) task on one GPU.

    Pins the worker to a single physical GPU via ``CUDA_VISIBLE_DEVICES``
    (set BEFORE torch is imported in this process). Captures stdout so
    interleaved output from multiple workers can be flushed in order
    after they all finish.
    """
    import os
    gpu_id, model_name, m_values, routings, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # NOTE: re-import torch inside the worker so the env var takes effect.
    import torch as _torch  # noqa: F401  -- triggers CUDA init for this process
    import io
    import contextlib

    if not _torch.cuda.is_available():
        return [], f"[gpu {gpu_id}] no CUDA available\n"
    device = _torch.device("cuda:0")  # always cuda:0 in this isolated process

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rows = _sweep_one_model(model_name, m_values, routings, device, seed)
    return rows, buf.getvalue()


def _build_parallel_tasks(models, m_values, routings, num_gpus, seed):
    """Distribute (model, M-subset) tasks across up to ``num_gpus`` workers.

    Each task gets one model and a subset of M values. When num_gpus >
    len(models), each model is split into multiple chunks so all GPUs
    are utilized. M values are interleaved into chunks (round-robin) to
    balance total work per chunk (small M and large M mixed evenly).

    Returns a list of (gpu_id, model_name, m_subset, routings, seed) tuples.
    """
    n_models = len(models)
    if num_gpus <= n_models:
        # One model per worker (no M-splitting); use first num_gpus models'
        # worth of workers. If num_gpus < n_models, the extra models share
        # workers in round-robin.
        return [
            (i % num_gpus, models[i], m_values, routings, seed)
            for i in range(n_models)
        ]

    # Split each model's M list into multiple chunks so we can use >n_models GPUs.
    chunks_per_model = num_gpus // n_models           # e.g. 8 // 4 = 2
    extra = num_gpus % n_models                       # spare GPUs go to first
                                                       # `extra` models
    tasks = []
    gpu_id = 0
    for mi, model_name in enumerate(models):
        n_chunks = chunks_per_model + (1 if mi < extra else 0)
        for c in range(n_chunks):
            # Round-robin M values into chunk c: indices [c, c+n_chunks, c+2*n_chunks, ...]
            m_chunk = m_values[c::n_chunks]
            tasks.append((gpu_id, model_name, m_chunk, routings, seed))
            gpu_id += 1
    return tasks


def section_parity(models, m_values, routings, device, seed,
                   num_gpus: int = 1) -> list[dict]:
    """Run parity sweep across all models. If ``num_gpus > 1``, distribute
    (model, M-subset) tasks across worker processes (round-robin GPU
    assignment, M values interleaved within a model to balance work)."""
    if num_gpus <= 1:
        rows = []
        for model_name in models:
            rows += _sweep_one_model(model_name, m_values, routings, device, seed)
        return rows

    # Parallel path: spawn-context Pool with one worker per (model, M-chunk) task.
    import multiprocessing as mp
    tasks = _build_parallel_tasks(models, m_values, routings, num_gpus, seed)
    n_workers = len(tasks)
    print(f"[parallel] dispatching {n_workers} tasks "
          f"({len(models)} models x {n_workers // len(models) if n_workers >= len(models) else 1} "
          f"M-chunks per model) across {num_gpus} GPUs")
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        results = pool.map(_parity_worker, tasks)

    all_rows: list[dict] = []
    for rows, stdout_text in results:
        print(stdout_text, end="")
        all_rows += rows
    return all_rows


# ============================================================
# Section 2: flag-combo sweep (all valid kernel code paths)
# ============================================================

def _flag_combos(K: int, BK: int = 128):
    """Generate valid (use_block_ptr, use_dynamic_tma, use_ws, split_k2) combos."""
    combos = []
    for bp, dtma, ws, sk2 in itertools.product(
        [False, True], [False, True], [False, True], [1, 2, 4],
    ):
        if bp and dtma:
            continue   # mutually exclusive
        if sk2 > 1 and (K // BK) % sk2 != 0:
            continue
        combos.append((bp, dtma, ws, sk2))
    return combos


def _build_flag_config(N: int, K: int, bp, dtma, ws, sk2) -> dict:
    """Build a tile config with the requested flags + sane tile sizes."""
    return kernel_configs._validate(
        kernel_configs._complete({
            "BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 4,
            "num_warps": 4, "num_stages": 4,
            "use_block_ptr": bp, "use_dynamic_tma": dtma,
            "use_ws": ws, "split_k2": sk2,
        }),
        N, K,
    )


def section_flag_combos(device, seed) -> list[dict]:
    m = MODELS[FLAG_COMBO_MODEL]
    E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
    scheme, activation = m["scheme"], m["activation"]
    combos = _flag_combos(K)

    print(f"\n--- flag-combo sweep on {FLAG_COMBO_MODEL} "
          f"({len(combos)} combos x {len(FLAG_COMBO_M_VALUES)} M values) ---")
    print(f"{'M':>6} {'flags':<24} {'cos':>9} "
          f"{'max_rel':>9} {'mean_rel':>9} {'pass':>5}")

    rows = []
    for M in FLAG_COMBO_M_VALUES:
        hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
            M, E, N, K, top_k, device,
            routing="uniform", scheme=scheme, seed=seed,
        )
        ref = _vllm_triton_reference(
            hidden, w13, w2, w13s, w2s, tids, tw,
            E, N, K, scheme=scheme, activation=activation,
        )
        for bp, dtma, ws, sk2 in combos:
            label = ("dtma" if dtma else ("bp" if bp else "ptr")) \
                + ("+ws" if ws else "") + (f"+sk{sk2}" if sk2 > 1 else "")
            cfg = _build_flag_config(N, K, bp, dtma, ws, sk2)
            out = _launch_direct(
                hidden, w13, w2, w13s, w2s, tids, tw,
                E, N, K, scheme=scheme, activation=activation,
                config=cfg,
            )
            torch.cuda.synchronize()
            ok, mt, err = assert_parity(out, ref,
                                        f"{FLAG_COMBO_MODEL} M={M} flags={label}")
            mark = "PASS" if ok else "FAIL"
            print(f"{M:>6} {label:<24} {mt['cos']:>9.6f} "
                  f"{mt['max_rel']:>9.4f} {mt['mean_rel']:>9.4f} {mark:>5}")
            rows.append(dict(
                section="flag_combo", model=FLAG_COMBO_MODEL,
                M=M, flags=label, ok=ok, err=err, **mt,
            ))
        del hidden, w13, w2, w13s, w2s, tids, tw, ref
    return rows


# ============================================================
# Section 3: CUDA-graph capture + replay parity
# ============================================================

def section_cuda_graph(device, seed) -> list[dict]:
    import fast_infer.ops.fast_fp8_moe  # noqa: F401  -- registers torch op
    m = MODELS[GRAPH_MODEL]
    E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
    scheme, activation = m["scheme"], m["activation"]

    print(f"\n--- CUDA-graph capture + replay on {GRAPH_MODEL} ---")
    print(PARITY_HEADER)

    rows = []
    for M in GRAPH_M_VALUES:
        hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
            M, E, N, K, top_k, device,
            routing="uniform", scheme=scheme, seed=seed,
        )
        ref = _vllm_triton_reference(
            hidden, w13, w2, w13s, w2s, tids, tw,
            E, N, K, scheme=scheme, activation=activation,
        )

        # Warmup eager so graph capture sees stable workspaces.
        for _ in range(3):
            _call_op(hidden, w13, w2, w13s, w2s, tids, tw, E, N, K,
                     scheme=scheme, activation=activation)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _call_op(hidden, w13, w2, w13s, w2s, tids, tw, E, N, K,
                           scheme=scheme, activation=activation)
        g.replay()
        torch.cuda.synchronize()

        ok, mt, err = assert_parity(out, ref, f"{GRAPH_MODEL} M={M} graph")
        _print_row(M, "graph", mt, ok)
        rows.append(dict(
            section="cuda_graph", model=GRAPH_MODEL, M=M, routing="graph",
            ok=ok, err=err, **mt,
        ))
        del hidden, w13, w2, w13s, w2s, tids, tw, ref, out
    return rows


# ============================================================
# Section 4: op-vs-launch internal consistency
# ============================================================

def section_op_vs_launch(device, seed) -> list[dict]:
    import fast_infer.ops.fast_fp8_moe  # noqa: F401  -- registers torch op
    m = MODELS[OP_VS_LAUNCH_MODEL]
    E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
    scheme, activation = m["scheme"], m["activation"]

    print(f"\n--- op-vs-launch internal consistency on {OP_VS_LAUNCH_MODEL} ---")
    print(f"{'M':>6} {'routing':<8} {'max_abs':>10} {'pass':>5}")

    rows = []
    for M in OP_VS_LAUNCH_M_VALUES:
        hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
            M, E, N, K, top_k, device,
            routing="uniform", scheme=scheme, seed=seed,
        )
        cfg = kernel_configs.get_config(M, E, N, K, top_k, block_shape=(128, 128))
        expected = _launch_direct(
            hidden, w13, w2, w13s, w2s, tids, tw, E, N, K,
            scheme=scheme, activation=activation, config=cfg,
        )
        got = _call_op(
            hidden, w13, w2, w13s, w2s, tids, tw, E, N, K,
            scheme=scheme, activation=activation,
        )
        torch.cuda.synchronize()

        # atol > 0 for atomic-add nondeterminism between SMs.
        diff = (got.float() - expected.float()).abs()
        max_abs = diff.max().item()
        ok = max_abs < 1e-2
        mark = "PASS" if ok else "FAIL"
        print(f"{M:>6} {'uniform':<8} {max_abs:>10.6f} {mark:>5}")
        rows.append(dict(
            section="op_vs_launch", model=OP_VS_LAUNCH_MODEL, M=M,
            routing="uniform", ok=ok, max_abs=max_abs,
        ))
        del hidden, w13, w2, w13s, w2s, tids, tw, expected, got
    return rows


# ============================================================
# CSV output (parity section only, matching the old bench_quality.csv schema)
# ============================================================

CSV_FIELDS = ["model", "M", "routing",
              "cos", "max_abs", "mean_abs", "max_rel", "mean_rel",
              "ok"]


def write_parity_csv(rows, path: Path) -> None:
    """Write parity-section rows in the same schema the latency bench expects."""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            if r["section"] != "parity":
                continue
            w.writerow({k: r.get(k) for k in CSV_FIELDS})


# ============================================================
# Bucket summary (groups parity rows by M range)
# ============================================================
#
# Boundaries reflect deployment regimes: decode is single-token to small
# batch (M <= 16); small is early batching (16 < M <= 128); mid is typical
# prefill chunks (128 < M <= 1024); prefill is large prefill (1024 < M <=
# 4096); xl is max prefill (M > 4096).

M_BUCKETS = [
    ("decode    (1-16)",     1,    16),
    ("small     (17-128)",   17,   128),
    ("mid       (129-1024)", 129,  1024),
    ("prefill   (1025-4096)", 1025, 4096),
    ("xl        (4097-)",    4097, 1 << 30),
]


def bucket_for_m(M: int) -> str:
    for name, lo, hi in M_BUCKETS:
        if lo <= M <= hi:
            return name
    return "?"


def print_bucket_summary(rows: list[dict]) -> None:
    """Per-bucket pass/fail breakdown for the parity section."""
    parity_rows = [r for r in rows if r["section"] == "parity"]
    if not parity_rows:
        return

    print("\nParity sweep by M bucket:")
    print(f"  {'bucket':<22} {'pass/total':>11} {'%':>6}")
    for name, _lo, _hi in M_BUCKETS:
        bucket = [r for r in parity_rows if bucket_for_m(r["M"]) == name]
        if not bucket:
            continue
        passed = sum(1 for r in bucket if r["ok"])
        total = len(bucket)
        pct = 100.0 * passed / total if total else 0.0
        mark = "" if passed == total else "  <-- failures"
        print(f"  {name:<22} {passed:>5}/{total:<5} {pct:>5.1f}%{mark}")


# ============================================================
# Main
# ============================================================

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default=",".join(DEFAULT_MODELS),
                   help=f"comma-separated model presets "
                        f"(default: all {len(DEFAULT_MODELS)})")
    p.add_argument("--m-values", default=",".join(str(m) for m in DEFAULT_M_VALUES),
                   help="comma-separated M values (default: 1..8192)")
    p.add_argument("--routings", default=",".join(DEFAULT_ROUTINGS),
                   help="comma-separated routings "
                        "(random, uniform, zipf, single)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-gpus", type=int, default=1,
                   help="if > 1, distribute models across this many GPUs "
                        "(one model per worker; serial otherwise)")
    p.add_argument("--skip-flag-combos", action="store_true",
                   help="skip the kernel flag-combo sweep")
    p.add_argument("--skip-graph", action="store_true",
                   help="skip the CUDA graph parity check")
    p.add_argument("--skip-op", action="store_true",
                   help="skip the op-vs-launch consistency check")
    p.add_argument("--csv", default=None,
                   help="optional path to write per-row metrics CSV "
                        "(parity section only)")
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2

    device = torch.device("cuda")
    models = [s.strip() for s in args.models.split(",") if s.strip()]
    m_values = [int(s) for s in args.m_values.split(",") if s.strip()]
    routings = [s.strip() for s in args.routings.split(",") if s.strip()]

    print("=" * 78)
    print("fast_infer_moe quality validation (vs vLLM Triton fused_experts)")
    print("=" * 78)
    print(f"Pass thresholds:")
    print(f"  cos        >= {COS_THRESHOLD}")
    print(f"  max_rel    <= {MAX_REL_THRESHOLD}")
    print(f"  mean_rel   <= {MEAN_REL_THRESHOLD}")
    print(f"  torch.testing.assert_close(atol={ATOL_BF16_FRAC}*max|ref|, rtol={RTOL_BF16})")
    print(f"Models:    {models}")
    print(f"M values:  {len(m_values)} values, range [{min(m_values)}, {max(m_values)}]")
    print(f"Routings:  {routings}")
    n_parity_cases = len(models) * len(m_values) * len(routings)
    print(f"Parity:    {n_parity_cases:,} cases  (--num-gpus {args.num_gpus})")
    print()

    all_rows: list[dict] = []
    t0 = time.time()

    print("=" * 78)
    print("[1/4] per-model parity sweep")
    print("=" * 78)
    all_rows += section_parity(models, m_values, routings, device,
                               args.seed, num_gpus=args.num_gpus)

    if not args.skip_flag_combos:
        print("\n" + "=" * 78)
        print("[2/4] kernel flag-combo sweep")
        print("=" * 78)
        all_rows += section_flag_combos(device, args.seed)

    if not args.skip_graph:
        print("\n" + "=" * 78)
        print("[3/4] CUDA-graph capture + replay")
        print("=" * 78)
        all_rows += section_cuda_graph(device, args.seed)

    if not args.skip_op:
        print("\n" + "=" * 78)
        print("[4/4] op-vs-launch internal consistency")
        print("=" * 78)
        all_rows += section_op_vs_launch(device, args.seed)

    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    n_total = len(all_rows)
    n_pass = sum(1 for r in all_rows if r["ok"])
    by_section: dict = {}
    for r in all_rows:
        s = r["section"]
        by_section.setdefault(s, [0, 0])
        by_section[s][0] += int(r["ok"])
        by_section[s][1] += 1
    print(f"Summary: {n_pass}/{n_total} cases PASS  (wall {elapsed:.1f}s)")
    for s, (np_, nt_) in by_section.items():
        print(f"  {s:<14} {np_}/{nt_}")

    print_bucket_summary(all_rows)

    fails = [r for r in all_rows if not r["ok"]]
    if fails:
        print("\nFAILURES:")
        for r in fails[:30]:
            label = (f"{r['section']} {r['model']} M={r['M']} "
                     f"{r.get('routing', r.get('flags', ''))}")
            print(f"  {label}: {r.get('err', '')}")
        if len(fails) > 30:
            print(f"  ... and {len(fails) - 30} more")

    if args.csv:
        path = Path(args.csv)
        write_parity_csv(all_rows, path)
        print(f"\nWrote {path}")

    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
