# test/

Tests and benchmarks for fast-infer. The layout mirrors the package
itself: kernel-level tests live under `kernel/`, op-level tests under
`ops/`. Shared utilities are at the top of `test/`.

```
test/
├── test_utils.py                  # MODELS dict, make_test_data, make_routing
│
├── kernel/
│   └── fast_infer_moe/
│       ├── bench_quality.py       # release-gate quality validation
│       │                          #   (full M sweep + flag combos +
│       │                          #    CUDA graph + op-vs-launch)
│       ├── bench_latency.py       # 4-candidate latency sweep
│       │                          #   (fast_infer_moe vs vLLM Triton vs
│       │                          #    DeepGEMM vs FlashInfer)
│       └── bench_profile.py       # nsys + ncu capture + summary table
│
└── ops/
    └── fast_fp8_moe/
        ├── test_ops.py            # import + smoke test on each preset
        └── tune_configs.py        # tile-config sweep, write JSON sidecar
```

All tests assume Hopper. They skip on hosts without a CUDA device or
when the required kernel can't import (no triton, no GPU, etc.).

## Kernel tests (`test/kernel/fast_infer_moe/`)

### Quality (`bench_quality.py`)

Release-gate quality validation: for each of the 4 model presets x 4
routing distributions x N M values, runs `fast_infer_moe` and vLLM's
Triton `fused_experts` on identical inputs and checks parity against
the FP8-cross-kernel noise floor. Also covers all flag combinations
(workspace / split_k2 / use_block_ptr / use_dynamic_tma / use_ws),
CUDA-graph replay parity, and the op-vs-launch internal-consistency
check.

Pass thresholds calibrated to the FP8 noise floor:
* `cos >= 0.997`
* `max_rel <= 0.11`
* `mean_rel <= 0.075`
* `torch.testing.assert_close(atol=0.10*max|ref|, rtol=0.10)`

```bash
# Default release-gate run: 57 M values (decode-dense + spaced 164..8000)
# x 4 models x 4 routings = 912 parity cases, plus flag-combo / CUDA-graph
# / op-vs-launch sections. ~35s on H200 with --num-gpus 8.
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --num-gpus 8 --csv profiles/bench_quality.csv

# Sparse iteration sweep (powers of 2; ~20s end-to-end with --num-gpus 4):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --m-values 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \
    --num-gpus 4

# One model only:
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --models deepseek_v3_tp8

# Quick smoke (few M, parity only):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_quality \
    --m-values 1,16,256 --routings random \
    --skip-flag-combos --skip-graph --skip-op
```

### Latency (`bench_latency.py`)

Apples-to-apples MoE-kernel comparison sweep across 4 candidates,
each running its own complete fused-MoE pipeline (route -> quant ->
matmul -> activation -> matmul -> reduce) via its native API. CUDA-graph
capture+replay amortizes Python/dispatch cost so we measure kernel work
only.

Candidates (block-FP8 128x128, SiLU/swiglu):
* `fast_infer_moe` (this package)
* `vllm.fused_experts` (Triton)
* `vllm + DeepGEMM` (vLLM's pipeline w/ DeepGEMM as the FP8 GEMM backend)
* `flashinfer.cutlass_fused_moe` (block-FP8 path, sm_90)

```bash
# Full sweep on Qwen3-Next-80B TP=4 (4 GPUs in parallel; one M per worker):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \
    --model qwen3_next_80b_tp4 --num-gpus 4 \
    --m-list 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \
    --output profiles/moe_competitors_qwen3_next_80b_tp4.csv

# Full sweep on DeepSeek-V3 TP=8:
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \
    --model deepseek_v3_tp8 --num-gpus 8 \
    --m-list 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \
    --output profiles/moe_competitors_deepseek_v3_tp8.csv

# Skip a candidate (e.g. flashinfer not installed):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \
    --model deepseek_v3_tp8 --num-gpus 8 --skip-candidates flashinfer

# Single shape, single GPU (smoke):
PYTHONPATH=src python -m test.kernel.fast_infer_moe.bench_latency \
    --model deepseek_v3_tp8 --m-list 1,64,1024
```

Output: Markdown table on stdout + CSV at `--output`.

### Profiling (`bench_profile.py`)

One command -> one nsys timeline + one ncu kernel report + a tabulated
summary. Each `(M, routing)` case is wrapped in NVTX ranges so the
reports attribute kernels back to the input shape.

```bash
# Collect both + summarize (requires `nsys` and `ncu` on PATH):
python -m test.kernel.fast_infer_moe.bench_profile \
    --model qwen3_next_80b_tp4 --m-values 1,64,1024 --cuda-graphs \
    --output-dir ./profile_out

# Skip ncu on hosts without GPU profiling permission:
python -m test.kernel.fast_infer_moe.bench_profile \
    --model deepseek_v3_tp8 --m-values 1,64,1024 --cuda-graphs \
    --output-dir ./profile_out --skip-ncu

# Just re-summarize an existing run:
python -m test.kernel.fast_infer_moe.bench_profile \
    --summarize ./profile_out/fast_infer_moe.nsys-rep \
    --ncu-rep   ./profile_out/fast_infer_moe.ncu-rep
```

## Op tests (`test/ops/fast_fp8_moe/`)

### Sanity (`test_ops.py`)

Smoke tests for the public op surface: imports work, the torch op is
registered, the vLLM hook installs / uninstalls cleanly, and
`fast_fp8_moe(...)` runs end-to-end on each model preset.

```bash
python -m unittest test.ops.fast_fp8_moe.test_ops -v
```

### Tuning (`tune_configs.py`)

Sweeps the kernel's tile-config space, benchmarks each candidate under
CUDA-graph timing, and writes the per-bucket winners as a JSON sidecar
that the runtime path picks up automatically.

```bash
# Tune one model end-to-end (uses all visible GPUs):
python -m test.ops.fast_fp8_moe.tune_configs \
    --model qwen3_next_80b_tp4 --num-gpus 8

# Faster smoke (just a few M values, single GPU):
python -m test.ops.fast_fp8_moe.tune_configs \
    --model deepseek_v3_tp8 --m-values 1,16,128,1024

# Custom shape:
python -m test.ops.fast_fp8_moe.tune_configs \
    --E 256 --N 256 --K 7168 --top-k 8 --scheme block128x128

# Tune SITL + stream-overlap thresholds only:
python -m test.ops.fast_fp8_moe.tune_configs \
    --model qwen3_next_80b_tp4 --thresholds-only
```

The output sidecar lands at
`src/fast_infer/ops/fast_fp8_moe/tuned_configs/<hw>/<shape>.json`.
The next time the kernel runs (or
`fast_infer.ops.fast_fp8_moe.kernel_configs.reload_tuned_configs()`
is called), the new tile config is picked up automatically.

#### Re-tune all shipped thresholds in one pass

For a release-prep run that re-tunes only the SITL / stream-overlap
thresholds for every shipped sidecar (leaves the per-M tile configs
untouched), loop over the model presets plus the four custom shapes
that ship without an alias:

```bash
for spec in \
    "--model qwen3_30b_a3b_tp2" \
    "--model qwen3_next_80b_tp4" \
    "--model deepseek_v3_tp8" \
    "--model mixtral_8x7b_tp8" \
    "--E 128 --N 384 --K 4096 --top-k 8" \
    "--E 160 --N 640 --K 6144 --top-k 8" \
    "--E 256 --N 256 --K 6144 --top-k 8" \
    "--E 512 --N 128 --K 4096 --top-k 10"; do
    echo "=== threshold tune: $spec ==="
    PYTHONPATH=src python -m test.ops.fast_fp8_moe.tune_configs \
        $spec --thresholds-only
done

# Verify what changed and commit:
git -C . status src/fast_infer/ops/fast_fp8_moe/tuned_configs/h200/
git -C . diff   src/fast_infer/ops/fast_fp8_moe/tuned_configs/h200/
```

Each invocation patches `sitl_max_pairs` and `overlap_min_m` in place
in the matching JSON sidecar and leaves the existing `buckets` (per-M
tile configs) untouched. This is the workflow you want when picking up
a new triton / driver / vLLM version: the per-M winners usually remain
valid, only the cross-cutting thresholds drift.
