# SPDX-License-Identifier: Apache-2.0
"""fast_fp8_moe: FP8 fused MoE op served by our custom Hopper kernel.

Public surface (all exported from this module):

* ``fast_fp8_moe(...)`` — the human-facing Python wrapper. Derives
  ``E / N / K`` from tensor shapes, normalizes per-tensor scale
  layouts to per-expert vectors, then dispatches into the torch op.
  Most users should call this.

* ``torch.ops.fast_infer_moe.fast_infer_moe_forward(...)`` — the
  ``torch.library`` custom op registered when this module is imported.
  Opaque to ``torch.compile`` / Dynamo / AOTAutograd, which keeps the
  Python-side pool / stream / Triton launch logic in the kernel out
  of compile graphs. Users targeting ``torch.export`` or hand-written
  CUDA-graph capture should call this directly.

* ``install_vllm_hook()`` / ``uninstall_vllm_hook()`` — opt-in
  monkey-patch of ``vllm.model_executor.layers.quantization.fp8.Fp8MoEMethod.apply``
  so vLLM's forward pass for FP8 MoE layers routes through our op.
  Gated by ``FAST_INFER_ENABLE=1`` at import time; see
  ``fast_infer/__init__.py``.

The torch op is responsible for the per-shape tile-config lookup
(``kernel_configs.get_config``); the kernel itself takes ``config`` as
a plain dict argument so the kernel package stays free of any per-shape
data or policy.

There is no candidate selection or fallback chain in this op. fast-infer
ships exactly one kernel: ``fast_infer_moe``. If the kernel's shape
constraints don't match your model the op will raise at the kernel
boundary, not silently fall back.

Layout:

* this file (``__init__.py``): everything user-facing — the ``fast_fp8_moe``
  wrapper, the ``torch.library`` op registration, and the vLLM hook.
* ``kernel_configs.py``: per-shape kernel config selection (schema +
  fallback heuristic + JSON loader).
* ``tuned_configs/<hw>/``: per-shape kernel-tuning sidecars
  (block sizes, num_warps, num_stages, ...).

The custom Hopper Triton kernel itself (``fast_infer_moe``) lives at
``src/fast_infer/kernels/fast_infer_moe/`` and is pure kernel code:
no config tables, no JSON loaders, no fallback heuristics.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
from typing import Any, Optional, Tuple

import torch

from fast_infer.kernels.fast_infer_moe import launch
from fast_infer.ops.fast_fp8_moe.kernel_configs import (
    get_config as _get_config,
    get_overlap_min_m as _get_overlap_min_m,
    get_sitl_max_pairs as _get_sitl_max_pairs,
    register_tuned_dir as _register_tuned_dir,
)


# Tell the kernel-config loader where our tuned-config sidecars live.
# Done before any ``get_config`` call.
_register_tuned_dir(_Path(__file__).parent / "tuned_configs")


__all__ = [
    "fast_fp8_moe",
    "fast_infer_moe_forward",
    "install_vllm_hook",
    "uninstall_vllm_hook",
]


# ============================================================
# torch.library custom op registration
# ============================================================
#
# Idempotent: re-imports / test reloads detect an existing registration
# and re-bind ``fast_infer_moe_forward`` to the cached op handle instead
# of raising "already registered".


def _already_registered() -> bool:
    try:
        ns = getattr(torch.ops, "fast_infer_moe", None)
        return ns is not None and hasattr(ns, "fast_infer_moe_forward")
    except (AttributeError, RuntimeError):
        return False


if _already_registered():
    fast_infer_moe_forward = torch.ops.fast_infer_moe.fast_infer_moe_forward
else:

    @torch.library.custom_op(
        "fast_infer_moe::fast_infer_moe_forward",
        mutates_args=(),
        device_types="cuda",
    )
    def fast_infer_moe_forward(
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        E: int,
        N: int,
        K: int,
        global_num_experts: int,
        activation: str = "silu",
        block_n: int = 0,
        block_k: int = 0,
        per_act_token: bool = False,
    ) -> torch.Tensor:
        """CUDA implementation. Resolves the per-shape tile config and
        SITL/overlap thresholds, then calls plain eager ``launch()``.

        CUDA-graph capture happens at the caller (``torch.compile`` or
        an explicit ``torch.cuda.graph(...)`` block). No internal cache.
        """
        block_shape = (block_n, block_k) if (block_n > 0 and block_k > 0) else None
        M = hidden_states.shape[0]
        top_k = topk_ids.shape[1]
        config = _get_config(M, E, N, K, top_k, block_shape=block_shape)
        sitl_max_pairs = _get_sitl_max_pairs(E, N, K, top_k)
        overlap_min_m = _get_overlap_min_m(E, N, K, top_k)
        return launch(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            E,
            N,
            K,
            global_num_experts,
            config=config,
            sitl_max_pairs=sitl_max_pairs,
            overlap_min_m=overlap_min_m,
            activation=activation,
            block_shape=block_shape,
            per_act_token=per_act_token,
        )

    @fast_infer_moe_forward.register_fake
    def _fast_infer_moe_forward_fake(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        E,
        N,
        K,
        global_num_experts,
        activation="silu",
        block_n=0,
        block_k=0,
        per_act_token=False,
    ):
        """Shape inference for ``torch.compile`` / ``torch.export``."""
        M = hidden_states.shape[0]
        return torch.empty(M, K, dtype=torch.bfloat16, device=hidden_states.device)


# ============================================================
# High-level Python API
# ============================================================


def fast_fp8_moe(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    activation: str = "silu",
    block_shape: Optional[Tuple[int, int]] = None,
    per_act_token: bool = False,
    global_num_experts: int = -1,
) -> torch.Tensor:
    """Run the fast_infer_moe FP8 MoE kernel.

    Args:
        hidden_states: ``[M, hidden]`` BF16 input activations.
        w13: ``[E, 2*intermediate, hidden]`` FP8 e4m3 gate+up weights.
        w2: ``[E, hidden, intermediate]`` FP8 e4m3 down-projection weights.
        topk_ids: ``[M, top_k]`` int32/int64 expert indices per token.
        topk_weights: ``[M, top_k]`` float32 routing weights per token.
        w13_scale: weight scale for ``w13``.

            * Per-tensor / per-expert: ``[1]`` or ``[E]`` or ``[E, 1]``.
              ``[1]`` is broadcast to ``[E]``.
            * Block-FP8: ``[E, 2*intermediate / bn, hidden / bk]``.
        w2_scale: weight scale for ``w2``, same layout convention.
        activation: ``"silu"`` (default), ``"gelu"``, ``"gelu_tanh"``, or ``"relu"``.
        block_shape: ``(bn, bk)`` for block-FP8 weights, or ``None`` for
            per-tensor / per-expert weights. Block scheme requires
            ``bn == bk`` (typically 128).
        per_act_token: ``True`` for per-token-dynamic activation quant,
            ``False`` for per-tensor-dynamic. Block scheme always uses
            per-token activation quant; this flag is forced to ``True``
            internally when ``block_shape`` is set.
        global_num_experts: pass ``-1`` (default) for non-EP setups. For
            EP, vLLM passes the global expert count; the kernel uses it
            for sanity checks only.

    Returns:
        ``[M, hidden]`` BF16 output tensor.
    """
    num_experts = w13.shape[0]
    intermediate = w13.shape[1] // 2
    hidden = hidden_states.shape[1]

    if block_shape is not None:
        block_n, block_k = int(block_shape[0]), int(block_shape[1])
        # Block scheme always uses per-token activation quant.
        per_act_token = True
        w13_scale_arg = w13_scale.contiguous()
        w2_scale_arg = w2_scale.contiguous()
    else:
        block_n, block_k = 0, 0
        # Normalize per-tensor / per-expert weight scales to a [E] vector
        # so the kernel can always do a uniform tl.load(W_scale + expert).
        w13_scale_flat = w13_scale.reshape(-1)
        w2_scale_flat = w2_scale.reshape(-1)
        if w13_scale_flat.numel() == 1:
            w13_scale_flat = w13_scale_flat.expand(num_experts).contiguous()
        if w2_scale_flat.numel() == 1:
            w2_scale_flat = w2_scale_flat.expand(num_experts).contiguous()
        w13_scale_arg = w13_scale_flat
        w2_scale_arg = w2_scale_flat

    return torch.ops.fast_infer_moe.fast_infer_moe_forward(
        hidden_states,
        w13,
        w2,
        topk_weights,
        topk_ids,
        w13_scale_arg,
        w2_scale_arg,
        num_experts,
        intermediate,
        hidden,
        global_num_experts,
        activation,
        block_n,
        block_k,
        per_act_token,
    )


# ============================================================
# vLLM hook (opt-in monkey-patch on Fp8MoEMethod.apply)
# ============================================================
#
# Quant-scheme detection mirrors vLLM's own ``Fp8MoEMethod`` internals:
#
# * ``self.quant_config.weight_block_size`` not ``None`` -> block-wise
#   FP8 (DeepSeek-V3 style). Weight scales are stored as
#   ``layer.w{13,2}_weight_scale_inv``. Activation is dynamically
#   quantized per-token-per-``bk``-group inside our op.
# * Otherwise -> per-tensor dynamic. Weight scales are
#   ``layer.w{13,2}_weight_scale``; ``layer.w13_input_scale`` carries
#   the activation scale (None means dynamic).
#
# Activations: SiLU (default), GeLU, GeLU-tanh, ReLU pass through. Any
# other activation falls back to vLLM's original path.

_HOOK_INSTALLED = False

# Activations our kernel handles. Anything else -> defer to vLLM.
_SUPPORTED_ACTIVATIONS = frozenset({"silu", "gelu", "gelu_tanh", "relu"})


def install_vllm_hook() -> bool:
    """Install the vLLM ``Fp8MoEMethod.apply`` monkey-patch.

    Returns True on success, False if vLLM isn't importable.
    """
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    try:
        from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
    except ImportError:
        return False
    _patch_fp8_moe_method(Fp8MoEMethod)
    _HOOK_INSTALLED = True
    # Print to stderr (not the logging module): we install BEFORE vLLM
    # configures its logging handlers, so logger.info(...) gets dropped.
    # vLLM also logs "Using TRITON Fp8 MoE backend" later, which is
    # technically correct (we patched that class's apply method instead
    # of registering a new backend) but reads as "fast_infer not active"
    # to humans -- this banner makes the actual situation explicit.
    print(
        "[fast_infer] vLLM Fp8MoEMethod.apply hook installed. In-scope MoE "
        "calls (block-FP8 / per-tensor FP8, SiLU/GeLU/ReLU, no EPLB, no "
        "expert_map, no shared-experts fusion) will run on the fast_infer_moe "
        "Triton kernel; out-of-scope calls fall through to vLLM's original "
        "path. NOTE: vLLM's later log line 'Using TRITON Fp8 MoE backend' "
        "still appears -- it just reflects the class name, not the actual "
        "apply() body now bound on it.",
        file=sys.stderr, flush=True,
    )
    return True


def uninstall_vllm_hook() -> bool:
    """Revert the vLLM monkey-patch if installed."""
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        return False
    try:
        from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
    except ImportError:
        _HOOK_INSTALLED = False
        return False
    original = getattr(Fp8MoEMethod, "_fast_infer_original_apply", None)
    if original is not None:
        Fp8MoEMethod.apply = original
        del Fp8MoEMethod._fast_infer_original_apply
    _HOOK_INSTALLED = False
    return True


def _detect_quant_layout(
    self, layer
) -> tuple[Any, Any, Any, tuple[int, int] | None]:
    """Return ``(w13_scale, w2_scale, a_scale, block_shape)`` from an
    ``Fp8MoEMethod`` instance + its layer, following vLLM's storage
    conventions.
    """
    quant_config = getattr(self, "quant_config", None)
    weight_block_size = (
        getattr(quant_config, "weight_block_size", None) if quant_config else None
    )

    if weight_block_size is not None:
        # Block-wise scales live in *_weight_scale_inv. Activation is
        # dynamically quantized per-token-per-bk-group inside our op.
        w13_scale = getattr(layer, "w13_weight_scale_inv", None)
        w2_scale = getattr(layer, "w2_weight_scale_inv", None)
        a_scale = None
        block_shape = (int(weight_block_size[0]), int(weight_block_size[1]))
        return w13_scale, w2_scale, a_scale, block_shape

    # Per-tensor.
    w13_scale = getattr(layer, "w13_weight_scale", None)
    w2_scale = getattr(layer, "w2_weight_scale", None)
    # input_scale is None for dynamic activation quant.
    a_scale = getattr(layer, "w13_input_scale", None)
    return w13_scale, w2_scale, a_scale, None


def _patch_fp8_moe_method(Fp8MoEMethod: Any) -> None:
    """Replace ``Fp8MoEMethod.apply`` with a wrapper that calls
    ``fast_fp8_moe``.

    Matches the vLLM 0.19+ ``Fp8MoEMethod.apply`` signature:

        apply(self, layer, x, topk_weights, topk_ids, shared_experts_input)

    where ``topk_weights`` and ``topk_ids`` have already been computed by
    ``MoERunner.router.select_experts(...)`` upstream. Per-MoE config
    (activation, expert_map, EPLB flags, etc.) is read from ``layer``
    directly because vLLM no longer threads it through ``apply()``.
    """
    original_apply = Fp8MoEMethod.apply

    def _fast_infer_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts_input=None,
    ):
        # Read per-layer config that used to be apply() kwargs in earlier vLLM
        # versions. activation is a MoEActivation enum -> .value is the
        # canonical lowercase string ("silu", "gelu", ...).
        try:
            activation_value = getattr(layer.activation, "value", None) or str(layer.activation)
        except Exception:
            activation_value = "silu"
        act_key = activation_value.lower()
        expert_map = getattr(layer, "expert_map", None)
        enable_eplb = bool(getattr(layer, "enable_eplb", False))
        apply_router_weight_on_input = bool(
            getattr(layer, "apply_router_weight_on_input", False)
        )
        global_num_experts = int(getattr(layer, "global_num_experts", -1))

        # Configurations our kernel doesn't cover -> defer to vLLM.
        #
        # We DO NOT defer when ``shared_experts_input is not None``: vLLM's
        # runner contract is that ``apply()`` may either return ``(shared,
        # routed)`` (apply did both) or just ``routed`` (runner runs shared
        # experts as a separate stage with the same ``shared_input``). We
        # take the second option -- ignore ``shared_experts_input`` and
        # return just the routed-experts tensor. This costs the shared+
        # routed fusion opportunity but keeps the routed path on our kernel
        # for models like Qwen3-Next-80B that always set this argument.
        if (
            act_key not in _SUPPORTED_ACTIVATIONS
            or apply_router_weight_on_input
            or enable_eplb
            or expert_map is not None
        ):
            if not getattr(_fast_infer_apply, "_logged_defer", False):
                print(
                    f"[fast_infer] DEFERRING to vLLM original_apply: "
                    f"act={act_key} (supported: {act_key in _SUPPORTED_ACTIVATIONS}), "
                    f"apply_router_weight_on_input={apply_router_weight_on_input}, "
                    f"enable_eplb={enable_eplb}, "
                    f"expert_map={'set' if expert_map is not None else 'None'}",
                    file=sys.stderr, flush=True,
                )
                _fast_infer_apply._logged_defer = True
            return original_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts_input,
            )

        # Detect the quant layout (per-tensor vs block-wise) from the layer.
        w13_scale, w2_scale, _a_scale, block_shape = _detect_quant_layout(self, layer)
        if w13_scale is None or w2_scale is None:
            # Layer layout we don't recognize. Don't produce garbage.
            if not getattr(_fast_infer_apply, "_logged_layout_unknown", False):
                print(
                    f"[fast_infer] DEFERRING to vLLM original_apply: "
                    f"unrecognized quant layout (w13_scale={w13_scale!r}, "
                    f"w2_scale={w2_scale!r})",
                    file=sys.stderr, flush=True,
                )
                _fast_infer_apply._logged_layout_unknown = True
            return original_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts_input,
            )

        # vLLM's Fp8MoEMethod always dynamic-quantizes the activations
        # at this entry point (it does not expose a per_act_token flag),
        # so we leave per_act_token off here. Block-FP8 schemes force it
        # on inside fast_fp8_moe(...).
        if not getattr(_fast_infer_apply, "_logged_first_call", False):
            E = layer.w13_weight.shape[0]
            inter = layer.w13_weight.shape[1] // 2
            hidden = x.shape[-1]
            print(
                f"[fast_infer] dispatching MoE call to fast_infer_moe Triton "
                f"kernel (E={E}, intermediate={inter}, hidden={hidden}, "
                f"top_k={topk_ids.shape[-1]}, "
                f"scheme={'block_fp8' if block_shape is not None else 'per_tensor'}, "
                f"activation={act_key}). Subsequent in-scope calls use the "
                f"same path silently.",
                file=sys.stderr, flush=True,
            )
            _fast_infer_apply._logged_first_call = True

        return fast_fp8_moe(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_ids,
            topk_weights,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            activation=act_key,
            block_shape=block_shape,
            per_act_token=False,
            global_num_experts=global_num_experts,
        )

    Fp8MoEMethod._fast_infer_original_apply = original_apply
    Fp8MoEMethod.apply = _fast_infer_apply
