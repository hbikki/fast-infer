# SPDX-License-Identifier: Apache-2.0
"""Sanity tests for the fast_fp8_moe op.

These tests exercise the op-level public surface, not the kernel
internals (those are covered by ``test/kernel/fast_infer_moe/``).

What's checked:

* ``import fast_infer`` succeeds and exposes ``fast_fp8_moe``.
* ``fast_infer.fast_fp8_moe(...)`` runs end-to-end on each public
  model preset and produces a tensor of the expected shape and dtype.
* ``torch.ops.fast_infer_moe.fast_infer_moe_forward(...)`` is
  registered by importing the package.
* The ``install_vllm_hook / uninstall_vllm_hook`` functions are callable
  and idempotent (they no-op cleanly if vLLM is not installed).
* Block-FP8 (DeepSeek-V3 style) and per-tensor (Mixtral style) both work.

Pass criterion: each call returns a finite-valued ``[M, K]`` BF16
tensor. Numerical correctness is the kernel-level test's job.

Usage::

    python -m unittest test.ops.fast_fp8_moe.test_ops -v
"""
from __future__ import annotations

import unittest

import torch

from test.test_utils import MODELS, block_shape_for_scheme, make_test_data


class TestImports(unittest.TestCase):
    """Top-level import surface."""

    def test_fast_infer_imports(self):
        import fast_infer
        self.assertTrue(hasattr(fast_infer, "fast_fp8_moe"))
        self.assertTrue(hasattr(fast_infer, "__version__"))

    def test_torch_op_registered(self):
        # Importing the package registers the torch op as a side effect.
        import fast_infer.ops.fast_fp8_moe  # noqa: F401
        self.assertTrue(hasattr(torch.ops, "fast_infer_moe"))
        self.assertTrue(hasattr(torch.ops.fast_infer_moe, "fast_infer_moe_forward"))

    def test_vllm_hook_installable(self):
        from fast_infer.ops.fast_fp8_moe import install_vllm_hook, uninstall_vllm_hook
        # install() returns False when vllm isn't importable; that's fine.
        ok = install_vllm_hook()
        self.assertIsInstance(ok, bool)
        if ok:
            self.assertTrue(uninstall_vllm_hook())


class TestSmokeRun(unittest.TestCase):
    """End-to-end smoke test: ``fast_fp8_moe(...)`` runs on each preset shape."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        cls.device = torch.device("cuda")

    def _run_one(self, model_name: str, M: int):
        from fast_infer import fast_fp8_moe

        m = MODELS[model_name]
        E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
        scheme = m["scheme"]
        activation = m["activation"]

        hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
            M, E, N, K, top_k, self.device,
            routing="uniform", scheme=scheme, seed=0,
        )

        out = fast_fp8_moe(
            hidden, w13, w2, tids, tw,
            w13_scale=w13s, w2_scale=w2s,
            activation=activation,
            block_shape=block_shape_for_scheme(scheme),
        )
        self.assertEqual(tuple(out.shape), (M, K))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all().item(),
                        f"{model_name} M={M}: output has NaN/Inf")

    def test_qwen3_30b_decode(self):
        self._run_one("qwen3_30b_a3b_tp2", M=1)

    def test_qwen3_30b_prefill(self):
        self._run_one("qwen3_30b_a3b_tp2", M=64)

    def test_qwen3_next_80b_decode(self):
        self._run_one("qwen3_next_80b_tp4", M=1)

    def test_qwen3_next_80b_prefill(self):
        self._run_one("qwen3_next_80b_tp4", M=128)

    def test_deepseek_v3_decode(self):
        self._run_one("deepseek_v3_tp8", M=1)

    def test_deepseek_v3_prefill(self):
        self._run_one("deepseek_v3_tp8", M=64)

    def test_mixtral_per_tensor(self):
        # Mixtral exercises the per-tensor scheme (block_shape=None).
        self._run_one("mixtral_8x7b_tp8", M=16)


class TestTorchOpRoundTrip(unittest.TestCase):
    """The registered torch op should produce the same output as the
    Python ``fast_fp8_moe`` wrapper (the wrapper just calls the op)."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        cls.device = torch.device("cuda")

    def test_torch_op_matches_wrapper(self):
        import fast_infer.ops.fast_fp8_moe  # noqa: F401  (registers op)
        from fast_infer import fast_fp8_moe

        m = MODELS["qwen3_30b_a3b_tp2"]
        E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
        scheme = m["scheme"]
        block_shape = block_shape_for_scheme(scheme)

        hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
            M=64, E=E, N=N, K=K, top_k=top_k,
            device=self.device, routing="uniform", scheme=scheme, seed=0,
        )

        out_wrapper = fast_fp8_moe(
            hidden, w13, w2, tids, tw,
            w13_scale=w13s, w2_scale=w2s,
            activation=m["activation"],
            block_shape=block_shape,
        )
        out_op = torch.ops.fast_infer_moe.fast_infer_moe_forward(
            hidden, w13, w2, tw, tids, w13s, w2s,
            E, N, K, -1, m["activation"],
            block_shape[0] if block_shape else 0,
            block_shape[1] if block_shape else 0,
            block_shape is not None,
        )
        # atol > 0 because two independent kernel calls have non-deterministic
        # atomic-add reductions across SMs.
        torch.testing.assert_close(out_wrapper, out_op, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
