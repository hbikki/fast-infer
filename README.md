# fast-infer

Custom FP8 fused Mixture-of-Experts kernel for Hopper GPUs, exposed as
a torch op and a vLLM plugin.

## What it is

One thing: a custom Triton kernel (`fast_infer_moe`) that performs
the full MoE forward pass (routing, FP8 activation quant, GEMM1
with SwiGLU, per-row FP8 requant, GEMM2) in a single
persistent launch with no intermediate HBM buffers. Designed and
tuned for H200.

The package wraps the kernel two ways:

1. **Direct call**: `fast_infer.fast_fp8_moe(...)`.
2. **vLLM plugin**: `FAST_INFER_ENABLE=1` monkey-patches
   `Fp8MoEMethod.apply` so vLLM's FP8 MoE forward routes through our
   kernel.

## What it isn't

This is **not** a multi-candidate dispatcher. There is no fallback chain,
no cross-candidate competition, and no model-name coupling. If your
shape is in scope, the kernel runs. If not, the kernel raises and the
vLLM plugin defers to vLLM's original FP8 MoE path.

## Scope (v0.1)

* **One op**: `fast_fp8_moe(...)`.
* **One hardware**: NVIDIA H200 (sm_90a). H100 should also work; only
  H200 has shipped tile configs in this release.
* **FP8 e4m3 weights**, with 4 quant-layout combinations supported
  natively:

  | Activation scale | Weight scale | Use case |
  |:---|:---|:---|
  | per-tensor dynamic | per-expert scalar | older FP8 checkpoints |
  | per-tensor dynamic | block 128×128 | block-FP8 with static activations |
  | per-token dynamic | per-expert scalar | per-token activation tuning |
  | per-token dynamic | block 128×128 | DeepSeek-V3 / Qwen3-FP8 (default for block weights) |

* **Activations**: SiLU/SwiGLU (default), GeLU, GeLU-tanh, ReLU.

The op is **model-agnostic at runtime**: it derives its shape tuple
`(E, intermediate, hidden, top_k, scheme, activation)` from the input
tensor shapes. Per-shape tile configs (block sizes, num_warps,
num_stages, ...) are picked up from JSON sidecars under
`src/fast_infer/ops/fast_fp8_moe/tuned_configs/<hw>/`.

## Install

```bash
# Assumes torch, triton, and vllm >= 0.19 are already in the env.
pip install -e .
```

fast-infer doesn't pin torch / triton / vllm. They come from your
existing inference stack.

`pip install` (or `pip install -e`) is required for the vLLM
integration: it registers `fast_infer:register` under the
`vllm.general_plugins` entry-point group, which is how vLLM's spawned
worker processes auto-load the hook. A `PYTHONPATH=src` shim only
makes `import fast_infer` work in the parent process; it would not
patch the worker processes, so MoE forward would silently fall back
to vLLM's default backend.

### Build a wheel

To produce a redistributable wheel and source distribution:

```bash
pip install build
python -m build              # writes dist/fast_infer-X.Y.Z-py3-none-any.whl + .tar.gz
```

The resulting `dist/*.whl` is a pure-Python wheel (no compiled
extensions — kernels are JIT-compiled by Triton at first call). It's
~60 KB and includes the per-shape tile-config JSONs as package data.
Install it elsewhere with:

```bash
pip install ./dist/fast_infer-X.Y.Z-py3-none-any.whl
```

Wheels can be attached to a GitHub Release for easy sharing without
publishing to PyPI.

## Use

### Direct call

```python
import torch
from fast_infer import fast_fp8_moe

out = fast_fp8_moe(
    hidden_states,        # [num_tokens, hidden]                    BF16
    w13,                  # [num_experts, 2*intermediate, hidden]   FP8 e4m3
    w2,                   # [num_experts, hidden, intermediate]     FP8 e4m3
    topk_ids,             # [num_tokens, top_k]                     int32/int64
    topk_weights,         # [num_tokens, top_k]                     float32
    w13_scale=w13_s,
    w2_scale=w2_s,
    activation="silu",
    block_shape=(128, 128),  # for block-FP8 weights, else None
    per_act_token=False,     # ignored when block_shape is set (forced True)
)
```

The op derives `(E, intermediate, hidden)` from `w13.shape` and
`hidden_states.shape`. No model arg, no hardware arg.

### vLLM (Python API)

```python
import os
os.environ["FAST_INFER_ENABLE"] = "1"   # arms the plugin

# Import fast_infer FIRST so the Fp8MoEMethod monkey-patch lands BEFORE
# vLLM resolves its FP8 method class for the model.
import fast_infer  # noqa: F401

from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
    tensor_parallel_size=4,
    max_model_len=4096,
    gpu_memory_utilization=0.9,
    trust_remote_code=True,
)

outputs = llm.generate(
    ["Explain quantum entanglement in one paragraph."],
    SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256),
)
print(outputs[0].outputs[0].text)
```

Two end-to-end runnable examples:

```bash
# Qwen3-Next-80B-A3B-Instruct-FP8 at TP=4 (4× H100/H200):
FAST_INFER_ENABLE=1 python examples/run_qwen3_vllm_sanity_check.py

# DeepSeek-V3 at TP=8 (8× H100 80GB / H200):
FAST_INFER_ENABLE=1 python examples/run_deepseek_v3_vllm_sanity_check.py

# Baselines (no plugin, vanilla vLLM):
FAST_INFER_ENABLE=0 python examples/run_qwen3_vllm_sanity_check.py
FAST_INFER_ENABLE=0 python examples/run_deepseek_v3_vllm_sanity_check.py
```

### End-to-end A/B latency benchmark

`examples/bench_e2e_latency.py` runs a controlled A/B sweep:
spawns one vLLM subprocess with `FAST_INFER_ENABLE=0`, one with
`FAST_INFER_ENABLE=1`, sweeps concurrency, forces an exact-length
output (`min_tokens == max_tokens` + `ignore_eos`), and prints a
side-by-side speedup table. Subprocess isolation prevents CUDA-graph
caches from one mode poisoning the other.

```bash
# Default: Qwen3-Next-80B-FP8 TP=4, concurrency [1,4,16,64,128],
# 100 output tokens each (~10 min wall on H200).
python examples/bench_e2e_latency.py

# Faster smoke (~3 min on cached weights):
python examples/bench_e2e_latency.py --concurrencies 1,8 --output-tokens 100

# Different model + write CSV:
python examples/bench_e2e_latency.py \
    --model deepseek-ai/DeepSeek-V3 --tp 8 \
    --concurrencies 1,8,32,128 \
    --csv profiles/bench_e2e_latency.csv
```

Sample output (Qwen3-Next-80B-FP8 TP=4 on H200, prompt_len=32, 100 tok out):

| C | baseline (s) | fast_infer (s) | speedup | baseline tok/s | fast_infer tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.520 | 0.443 | **1.17×** | 192 | 226 |
| 8 | 0.568 | 0.556 | 1.02× | 1409 | 1439 |

### vLLM (OpenAI server)

```bash
export FAST_INFER_ENABLE=1
python -c "import fast_infer"   # preload so the monkey-patch lands
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct-FP8 \
    --tensor-parallel-size 4 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code
```

When the activation, quant layout, or routing flags fall outside our
kernel's supported set (e.g. EPLB, INT4, custom activation), the hook
defers to vLLM's original `Fp8MoEMethod.apply`.

## How it picks tile configs

Each shape needs tile parameters: `BLOCK_M`, `BLOCK_N`, `BLOCK_K`,
`GROUP_M`, `num_warps`, `num_stages`, plus a few flags
(`use_block_ptr`, `use_dynamic_tma`, `use_ws`, `split_k2`).

These ship as JSON sidecars under
`src/fast_infer/ops/fast_fp8_moe/tuned_configs/<hw>/`, one file per
shape:

```
E=512,N=128,K=2048,topk=10,qs=block128x128.json
^   ^     ^       ^       ^
|   |     |       |       └── quant scheme
|   |     |       └── routing top-k
|   |     └── hidden dim
|   └── intermediate per rank
└── num experts
```

If your shape doesn't match a shipped sidecar, the kernel falls back
to a heuristic based on `M` (tile sizes scale with token count). The
fallback is correct but suboptimal; for production you'd tune your
shape.

The shipped configs were tuned on H200 with vLLM 0.19 / Triton 3.6 /
torch 2.10. They should be a sensible starting point for H100; results
may shift slightly with stack version changes.

## Hardware

* Hopper (sm_90, sm_90a): H100, H200. Tested on H200.
* Triton 3.5+ required (the kernel uses `tl.make_tensor_descriptor` for
  Dynamic TMA).
* Blackwell (B200) is a planned follow-up.

## Development

Local dev / test:

```bash
# Quality validation (release-gate): 57 M values (decode-dense +
# evenly-spaced through 8000) x all 4 models x all 4 routings, plus
# flag-combo + CUDA-graph + op-vs-launch. 912 parity cases total.
# Wall time: ~35s on H200 with --num-gpus 8, ~5 min with --num-gpus 1.
# Exits 0 only if every case passes; bucketed pass/fail summary at end:
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --num-gpus 8 --csv profiles/bench_quality.csv

# Faster iteration sweep (powers of 2 only; ~20s end-to-end):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --m-values 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \
    --num-gpus 4

# Op-level smoke tests (~13s):
PYTHONPATH=src python -m unittest test.ops.fast_fp8_moe.test_ops

# Latency sweep across 4 candidates (fast_infer / vLLM Triton / DeepGEMM / FlashInfer):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \
    --model qwen3_30b_a3b_tp2 --m-list 1,8,64,256

# Nsys + ncu capture for one shape:
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_profile \
    --model qwen3_30b_a3b_tp2 --m-values 1,64,1024 --cuda-graphs \
    --output-dir profile_out

# Tune tile configs for a new shape:
PYTHONPATH=src python -m test.ops.fast_fp8_moe.tune_configs \
    --model qwen3_next_80b_tp4 --num-gpus 8 --tune-thresholds
```

For a reproducible env (CUDA 12.8 + torch 2.10 + triton 3.6 + vLLM +
Nsight Systems / Compute), use the shipped Dockerfile:

```bash
docker build -t fast-infer:dev .
docker run --rm -it --gpus all --cap-add=SYS_ADMIN \
    -v $(pwd):/workspace fast-infer:dev bash
```

`--cap-add=SYS_ADMIN` is required for ncu's hardware performance
counters; without it, profiling falls back to nsys-only.

## Project layout

```
fast-infer/
├── LICENSE                                    Apache 2.0
├── NOTICE                                     copyright + upstream attributions
├── NOAI.md                                    no-AI-training notice + crawler directives
├── README.md                                  (this file)
├── pyproject.toml
├── Dockerfile                                 reproducible CUDA + torch + triton + vLLM env
├── .dockerignore
│
├── src/fast_infer/
│   ├── __init__.py                            exports fast_fp8_moe; arms vLLM hook on FAST_INFER_ENABLE
│   ├── kernels/
│   │   └── fast_infer_moe/                    pure kernel code, no shipped data
│   │       ├── docs/fast_infer_moe.md         design + GPU-resource walkthrough
│   │       └── src/
│   │           ├── __init__.py
│   │           └── fast_infer_moe.py          the Triton kernel + launch() + reset_caches()
│   └── ops/
│       └── fast_fp8_moe/                      consumer-facing plumbing
│           ├── __init__.py                    fast_fp8_moe(...) Python entry,
│           │                                  torch.library binding, and the
│           │                                  Fp8MoEMethod monkey-patch hook
│           ├── kernel_configs.py              schema + JSON loader + per-shape lookup
│           └── tuned_configs/h200/*.json      per-shape tile configs (block sizes, num_warps, ...)
│
├── examples/
│   ├── run_qwen3_vllm_sanity_check.py         Qwen3-Next-80B-A3B-Instruct-FP8 + vLLM e2e
│   ├── run_deepseek_v3_vllm_sanity_check.py   DeepSeek-V3 + vLLM e2e
│   └── bench_e2e_latency.py                   A/B end-to-end latency: with vs without fast_infer
│
└── test/
    ├── test_utils.py                          shared MODELS / make_test_data / make_routing
    ├── kernel/fast_infer_moe/
    │   ├── bench_quality.py                   release-confidence quality validation
    │   │                                      (full M sweep + flag combos + CUDA graph + op-vs-launch)
    │   ├── bench_latency.py                   4-candidate latency sweep (fast_infer / vLLM Triton / DeepGEMM / FlashInfer)
    │   └── bench_profile.py                   nsys + ncu capture + tabulated summary
    └── ops/fast_fp8_moe/
        ├── test_ops.py                     import + smoke test on each preset
        └── tune_configs.py                    tile-config sweep, write JSON sidecar
```

## Architectural cut

* **Kernel** (`kernels/fast_infer_moe/`): pure Triton + a `launch()`
  Python wrapper. No config tables, no JSON loaders, no fallback
  heuristics, no per-shape lookup. The kernel takes its tile config
  in via a plain `config: dict` argument.
* **Op** (`ops/fast_fp8_moe/`): everything that decides what tile
  config to use, where to load it from, how to surface it as a torch
  op, and how to monkey-patch vLLM. The kernel is consumed here.

The op layer registers its `tuned_configs/h200/` directory with the
kernel's config loader at import time. The kernel never imports from
the op layer.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The Apache 2.0 License governs use, modification, and redistribution
of this software, and includes a patent grant from contributors. The
NOTICE file contains the copyright and attributions for upstream
components (most notably vLLM, whose MoE routing protocol this kernel
plugs into).

Separately, the contents of this repository are not licensed for use
as training data for machine learning models. See [NOAI.md](NOAI.md)
for the full notice and crawler directives.
