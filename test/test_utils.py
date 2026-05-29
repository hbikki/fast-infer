# SPDX-License-Identifier: Apache-2.0
"""Shared utilities for fast_infer_moe kernel tests.

MODELS:        dict of public model presets (E, N, K, top_k, scheme, activation)
make_test_data: deterministic FP8 weights + activations + routing for parity
make_routing:   token-expert routing in 4 distributions (random/uniform/zipf/single)
add_model_args: argparse helpers shared across test scripts
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch


# ============================================================
# Model registry
# ============================================================
#
# Shapes are post-tensor-parallel: ``N`` is the intermediate dim *per rank*
# and ``K`` is the model hidden dim. The ``scheme`` field selects which
# weight-scale layout the kernel expects, and ``activation`` is what gets
# fused inside the kernel between GEMM1 and GEMM2.
#
# All listed models match a JSON sidecar shipped under
# ``src/fast_infer/ops/fast_fp8_moe/tuned_configs/h200/``.

MODELS: Dict[str, Dict[str, Any]] = {
    "qwen3_30b_a3b_tp2": {
        "E": 128, "N": 384, "K": 2048, "top_k": 8,
        "scheme": "block128x128", "activation": "silu",
        "desc": "Qwen3-30B-A3B-Instruct-FP8 at TP=2 (H200/H100)",
    },
    "qwen3_next_80b_tp4": {
        "E": 512, "N": 128, "K": 2048, "top_k": 10,
        "scheme": "block128x128", "activation": "silu",
        "desc": "Qwen3-Next-80B-A3B-Instruct-FP8 at TP=4",
    },
    "deepseek_v3_tp8": {
        "E": 256, "N": 256, "K": 7168, "top_k": 8,
        "scheme": "block128x128", "activation": "silu",
        "desc": "DeepSeek-V3 at TP=8",
    },
    "mixtral_8x7b_tp8": {
        "E": 8, "N": 1792, "K": 4096, "top_k": 2,
        "scheme": "per_tensor", "activation": "silu",
        "desc": "Mixtral-8x7B (per-tensor FP8) at TP=8",
    },
}


def get_model(name: str) -> Dict[str, Any]:
    """Look up a model by key. Raises KeyError with the available list on miss."""
    if name not in MODELS:
        avail = "\n  ".join(f"{k:<22} {v['desc']}" for k, v in MODELS.items())
        raise KeyError(f"Unknown model {name!r}. Available:\n  {avail}")
    return MODELS[name]


def add_model_args(parser) -> None:
    """Add ``--model`` (preset) and ``--E/--N/--K/--top-k`` (custom) to argparse."""
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--model", choices=list(MODELS.keys()),
                   help=f"Preset shape: {', '.join(MODELS.keys())}")
    parser.add_argument("--E", type=int, default=None, help="Number of experts")
    parser.add_argument("--N", type=int, default=None, help="Intermediate per rank")
    parser.add_argument("--K", type=int, default=None, help="Hidden dim")
    parser.add_argument("--top-k", type=int, default=None, help="Experts per token")
    parser.add_argument("--scheme", choices=["per_tensor", "block128x128"],
                        default=None, help="Quant scheme (default: from model)")
    parser.add_argument("--activation", choices=["silu", "gelu", "gelu_tanh", "relu"],
                        default=None, help="Activation (default: from model)")


def resolve_model_args(args) -> Tuple[int, int, int, int, str, str]:
    """Resolve --model or --E/--N/--K/--top-k into (E, N, K, top_k, scheme, activation)."""
    if args.model:
        m = get_model(args.model)
        return (
            m["E"], m["N"], m["K"], m["top_k"],
            args.scheme or m["scheme"],
            args.activation or m["activation"],
        )
    if args.E and args.N and args.K and args.top_k:
        return (
            args.E, args.N, args.K, args.top_k,
            args.scheme or "block128x128",
            args.activation or "silu",
        )
    raise ValueError("Pass --model, or all of --E --N --K --top-k.")


# ============================================================
# Routing distributions
# ============================================================

ROUTING_TYPES = ["random", "uniform", "zipf", "single"]


def make_routing(
    E: int, top_k: int, M: int,
    device: torch.device,
    routing: str = "random",
    gen: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate ``(topk_ids, topk_weights)`` with the requested distribution.

    ``random``  : uniform random expert selection (baseline).
    ``uniform`` : round-robin, every expert sees equal traffic.
    ``zipf``    : skewed, few experts get most tokens (realistic).
    ``single``  : all tokens routed to experts ``0..top_k-1``.
    """
    if routing == "uniform":
        topk_ids = torch.stack([
            torch.tensor([(i * top_k + j) % E for j in range(top_k)], device=device)
            for i in range(M)
        ]).to(torch.int32)
    elif routing == "zipf":
        probs = 1.0 / torch.arange(1, E + 1, dtype=torch.float32, device=device)
        probs = probs / probs.sum()
        topk_ids = torch.stack([
            torch.multinomial(probs, top_k, replacement=False, generator=gen)
            for _ in range(M)
        ]).to(torch.int32)
    elif routing == "single":
        topk_ids = (
            torch.arange(top_k, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(M, -1)
            .contiguous()
        )
    else:  # random
        topk_ids = torch.stack([
            torch.randperm(E, device=device, generator=gen)[:top_k] for _ in range(M)
        ]).to(torch.int32)

    raw = torch.randn(M, top_k, device=device, generator=gen, dtype=torch.float32).abs()
    topk_weights = raw / raw.sum(dim=1, keepdim=True)
    return topk_ids, topk_weights


# ============================================================
# Test-data generation
# ============================================================

FP8_E4M3_MAX = 448.0


def _quantize_per_tensor_per_expert(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-expert max-abs FP8 quantization. Returns ``(fp8_weight, [E] fp32 scale)``.

    Explicitly clamps the scaled result to ``[-FP8_E4M3_MAX, FP8_E4M3_MAX]``
    before the FP8 cast, so any element where division rounding nudges the
    value above 448 doesn't trigger ``torch.float8_e4m3fn`` saturation.
    """
    scale = (w_bf16.abs().amax(dim=(1, 2)) / FP8_E4M3_MAX).clamp(min=1e-12).float()
    scaled = (w_bf16 / scale[:, None, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return scaled.to(torch.float8_e4m3fn), scale


def _quantize_block_128(w_bf16: torch.Tensor, bn: int = 128, bk: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-128x128 FP8 quant. Returns ``(fp8_weight, [E, n_bn, n_bk] fp32 scale)``.

    ``w_bf16`` is ``[E, dim_n, dim_k]``; the result has the same shape
    plus a per-block scale tensor that the kernel reads with stride
    matching its tile.

    Explicitly clamps the scaled result to ``[-FP8_E4M3_MAX, FP8_E4M3_MAX]``
    before the FP8 cast (defensive against rounding-into-saturation).
    """
    E, dim_n, dim_k = w_bf16.shape
    assert dim_n % bn == 0 and dim_k % bk == 0, (
        f"block_shape=({bn},{bk}) must divide ({dim_n},{dim_k})"
    )
    n_bn, n_bk = dim_n // bn, dim_k // bk
    blocks = w_bf16.reshape(E, n_bn, bn, n_bk, bk).permute(0, 1, 3, 2, 4)  # [E, n_bn, n_bk, bn, bk]
    scale = (blocks.abs().amax(dim=(-1, -2)) / FP8_E4M3_MAX).clamp(min=1e-12).float()  # [E, n_bn, n_bk]
    expanded = scale[:, :, :, None, None]
    scaled = (blocks / expanded).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8_blocks = scaled.to(torch.float8_e4m3fn)
    fp8 = fp8_blocks.permute(0, 1, 3, 2, 4).reshape(E, dim_n, dim_k).contiguous()
    return fp8, scale


def make_test_data(
    M: int, E: int, N: int, K: int, top_k: int,
    device: torch.device,
    routing: str = "random",
    scheme: str = "block128x128",
    seed: int = 42,
):
    """Generate deterministic FP8 weights + activations + routing.

    Returns: ``(hidden, w13, w2, w13_scale, w2_scale, topk_ids, topk_weights)``.

    ``scheme="per_tensor"``  -> ``w*_scale`` has shape ``[E]``.
    ``scheme="block128x128"`` -> ``w13_scale`` has shape ``[E, 2N/128, K/128]``,
        ``w2_scale`` has shape ``[E, K/128, N/128]``.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    hidden = torch.randn(M, K, device=device, generator=gen, dtype=torch.bfloat16)
    w13_bf16 = torch.randn(E, 2 * N, K, device=device, generator=gen, dtype=torch.bfloat16)
    w2_bf16 = torch.randn(E, K, N, device=device, generator=gen, dtype=torch.bfloat16)

    if scheme == "block128x128":
        w13, w13_scale = _quantize_block_128(w13_bf16, bn=128, bk=128)
        w2, w2_scale = _quantize_block_128(w2_bf16, bn=128, bk=128)
    elif scheme == "per_tensor":
        w13, w13_scale = _quantize_per_tensor_per_expert(w13_bf16)
        w2, w2_scale = _quantize_per_tensor_per_expert(w2_bf16)
    else:
        raise ValueError(f"unknown scheme: {scheme!r}")

    topk_ids, topk_weights = make_routing(E, top_k, M, device, routing, gen)
    return hidden, w13, w2, w13_scale, w2_scale, topk_ids, topk_weights


def block_shape_for_scheme(scheme: str) -> Optional[Tuple[int, int]]:
    """Map scheme key to the ``block_shape`` arg expected by the op."""
    if scheme == "block128x128":
        return (128, 128)
    return None
