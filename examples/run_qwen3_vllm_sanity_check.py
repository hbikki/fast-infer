#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end vLLM inference with fast-infer's FP8 MoE dispatcher
on Qwen3-Next-80B-A3B-Instruct-FP8 at TP=4.

This example shows the canonical wiring for fast_infer + vLLM:

  1. Set ``FAST_INFER_ENABLE=1`` before importing ``fast_infer``.
  2. Import ``fast_infer`` BEFORE ``vllm`` so the runtime monkey-patch
     on ``Fp8MoEMethod.apply`` lands before vLLM resolves its FP8 MoE
     method class.
  3. Construct ``LLM(...)`` and generate as usual. Each MoE call now
     routes through fast_infer's per-bucket dispatcher and falls back
     to the best available kernel on the host when no per-shape
     tuning JSON matches.

Hardware: 4× Hopper (H100 / H200) for TP=4. Qwen3-Next-80B-FP8
weights are ~80 GB total, so each rank holds ~20 GB.

Why TP=4: vLLM at TP=8 fails to engine-init on this model. Qwen3's
intermediate dim 512 doesn't divide ``block_k=128`` into 8 ranks.
TP=4 is the supported configuration. See §4.a of the article for
the parallelism case study.

Usage::

    # default: FAST_INFER_ENABLE=1 (dispatcher active)
    python examples/run_qwen3_vllm.py

    # baseline: vanilla vLLM, no fast-infer hook
    FAST_INFER_ENABLE=0 python examples/run_qwen3_vllm.py

    # custom config
    TP=4 MAX_MODEL_LEN=8192 python examples/run_qwen3_vllm.py
"""

from __future__ import annotations

import os
import sys
import time

# Activate the dispatcher BEFORE importing fast_infer (the env-flag-gated
# vllm_plugin.install() runs at fast_infer import time).
os.environ.setdefault("FAST_INFER_ENABLE", "1")

# Import fast_infer BEFORE vllm so the Fp8MoEMethod monkey-patch lands
# before vLLM resolves the FP8 method class for the model.
import fast_infer  # noqa: F401  (side-effect import; required ordering)


MODEL_PATH = os.environ.get(
    "MODEL_PATH", "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8"
)
TP = int(os.environ.get("TP", "4"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))
GPU_UTIL = float(os.environ.get("GPU_UTIL", "0.9"))


PROMPTS = [
    "Explain quantum entanglement in one short paragraph.",
    "Write a haiku about GPU kernels.",
    "What are the tradeoffs between CUTLASS and Triton for FP8 matmul?",
    "Summarize the key idea of shape-aware kernel dispatch.",
]


def main() -> int:
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("ERROR: vllm not installed. `pip install vllm>=0.19`.",
              file=sys.stderr)
        return 1

    enabled = os.environ.get("FAST_INFER_ENABLE", "0") in {"1", "true", "True", "yes"}
    print(f"fast-infer dispatcher: {'enabled' if enabled else 'disabled'}")
    print(f"loading {MODEL_PATH} (tp={TP}, max_model_len={MAX_MODEL_LEN})...")

    t0 = time.time()
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TP,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_UTIL,
        trust_remote_code=True,
    )
    print(f"loaded in {time.time() - t0:.1f}s")

    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256)

    # Warmup so the first timed prompt isn't biased by lazy kernel compiles.
    llm.generate([PROMPTS[0]],
                 SamplingParams(temperature=0.0, max_tokens=8))

    t0 = time.time()
    outputs = llm.generate(PROMPTS, sp)
    elapsed = time.time() - t0

    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    print(f"\ngenerated {out_tokens} tokens in {elapsed:.2f}s "
          f"({out_tokens / elapsed:.1f} tok/s)\n")
    print("-" * 70)
    for prompt, output in zip(PROMPTS, outputs):
        text = output.outputs[0].text.strip()
        print(f"\nPrompt: {prompt}")
        print(f"Response ({len(output.outputs[0].token_ids)} tok):")
        print(text[:400] + ("..." if len(text) > 400 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
