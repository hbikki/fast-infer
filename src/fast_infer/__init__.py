# SPDX-License-Identifier: Apache-2.0
"""fast-infer: a custom FP8 fused MoE kernel for Hopper, served as a
torch op and (optionally) wired into vLLM.

Public API::

    import torch
    from fast_infer import fast_fp8_moe

    out = fast_fp8_moe(
        hidden_states,         # [num_tokens, hidden]              BF16
        w13,                   # [num_experts, 2*intermediate, hidden]  FP8 e4m3
        w2,                    # [num_experts, hidden, intermediate]    FP8 e4m3
        topk_ids,              # [num_tokens, top_k]               int32/int64
        topk_weights,          # [num_tokens, top_k]               float32
        w13_scale=w13_s,
        w2_scale=w2_s,
        activation="silu",
        block_shape=(128, 128),  # for block-FP8, else None
        per_act_token=False,
    )

vLLM integration: set ``FAST_INFER_ENABLE=1`` and import ``fast_infer``
BEFORE ``vllm``. That installs a monkey-patch on
``Fp8MoEMethod.apply`` so vLLM's FP8 MoE forward routes through our op.

Environment flags:

* ``FAST_INFER_ENABLE``: ``1`` activates the vLLM monkey-patch on import.
* ``FAST_INFER_HW``: override the hardware key (default: auto-detect).
"""

from fast_infer.ops.fast_fp8_moe import fast_fp8_moe

__version__ = "0.1.0"
__all__ = ["fast_fp8_moe", "__version__"]


# Opt-in vLLM integration. Activated by FAST_INFER_ENABLE=1 at import.
# Failures to install never crash the process: we only emit a warning
# so callers that didn't intend to use vLLM aren't blocked by its absence.
import os as _os

if _os.environ.get("FAST_INFER_ENABLE", "0") in ("1", "true", "True", "yes"):
    try:
        from fast_infer.ops.fast_fp8_moe import install_vllm_hook as _install

        _install()
    except Exception as _e:  # noqa: BLE001
        import warnings as _warnings

        _warnings.warn(f"fast-infer vllm hook install failed: {_e}")


def register() -> None:
    """vLLM plugin entry-point.

    Registered under ``vllm.general_plugins`` in ``pyproject.toml`` so
    every vLLM process (parent, engine-core, every TP/PP worker) calls
    this function at startup. The hook is only installed when
    ``FAST_INFER_ENABLE=1`` is set in the env that the worker inherits;
    otherwise this is a no-op.

    This is what makes the patch apply inside vLLM's spawned worker
    processes -- our top-level env-gated install only runs in processes
    that explicitly ``import fast_infer``, which doesn't include the
    workers vLLM spawns from its own entry-point.
    """
    enable = _os.environ.get("FAST_INFER_ENABLE", "0")
    if enable not in ("1", "true", "True", "yes"):
        return
    try:
        from fast_infer.ops.fast_fp8_moe import install_vllm_hook
        install_vllm_hook()
    except Exception as e:  # noqa: BLE001
        import warnings
        warnings.warn(f"fast-infer vllm plugin register failed: {e}")
