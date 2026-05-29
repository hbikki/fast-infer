# SPDX-License-Identifier: Apache-2.0
"""fast-infer MoE: custom fused FP8 Mixture-of-Experts Triton kernel.

Hopper-only (sm_90 / sm_90a). Persistent one-CTA-per-SM kernel with
fused GEMM1(gate+up) → activation → FP8 requant → GEMM2 pipeline and
no intermediate HBM writes. The kernel implementation is in
``fast_infer_moe.py`` next to this file.

This package is **pure kernel code**: no per-shape config tables, no
JSON loaders, no fallback heuristics. Everything that decides what
tile sizes / num_warps / num_stages to use for a given shape lives in
the op layer at ``fast_infer.ops.fast_fp8_moe``.

Public Python API::

    from fast_infer.kernels.fast_infer_moe import launch
    output = launch(
        hidden, w1, w2, topk_weights, topk_ids,
        w1_scale, w2_scale, E, N, K,
        config={"BLOCK_M": 8, "BLOCK_N": 128, "BLOCK_K": 256, ...},
    )

Most users should not call ``launch`` directly. Use the op-layer entry
point ``fast_infer.fast_fp8_moe(...)`` (or the registered torch op
``torch.ops.fast_infer_moe.fast_infer_moe_forward``) which handles
shape derivation and config lookup automatically.
"""

try:
    from .fast_infer_moe import (
        fast_infer_moe_unified_kernel,
        launch,
        reset_caches,
        route,
    )

    _FAST_INFER_MOE_AVAILABLE = True
except ImportError:
    _FAST_INFER_MOE_AVAILABLE = False


__all__ = []
if _FAST_INFER_MOE_AVAILABLE:
    __all__ += [
        "launch",
        "reset_caches",
        "route",
        "fast_infer_moe_unified_kernel",
    ]
