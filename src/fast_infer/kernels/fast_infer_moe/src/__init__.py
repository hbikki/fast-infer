# SPDX-License-Identifier: Apache-2.0
"""Internal kernel module for fast_infer_moe.

Re-exports the public Python entry points from the kernel implementation:

* ``launch``: single entry point for routing + quant + main kernel + reduce.
  Takes the tile config in via the ``config`` kwarg; the op layer is
  responsible for the per-shape lookup.
* ``route``: routing helper used by integration tests.
* ``fast_infer_moe_unified_kernel``: the underlying Triton kernel.

The kernel package ships no per-shape data and no config-selection
policy. Both live in the op layer at
``fast_infer.ops.fast_fp8_moe.kernel_configs``.

The ``torch.library`` custom op binding that exposes this kernel as
``torch.ops.fast_infer_moe.fast_infer_moe_forward`` lives at
``fast_infer.ops.fast_fp8_moe.torch_op``.
"""

from __future__ import annotations

from .fast_infer_moe import (
    fast_infer_moe_unified_kernel,
    launch,
    reset_caches,
    route,
)


__all__ = [
    "launch",
    "reset_caches",
    "route",
    "fast_infer_moe_unified_kernel",
]
