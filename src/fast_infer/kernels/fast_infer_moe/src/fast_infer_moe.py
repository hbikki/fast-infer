# SPDX-License-Identifier: Apache-2.0
"""fast-infer MoE — Unified MoE kernel for FP8 Mixture-of-Experts.

Single file containing all kernel code, routing, and the launch entry point.
All optimizations are controlled via constexpr flags — Triton compiles
separate specialized variants for each flag combination which can be leveraged with CUDA graphs.

Architecture:
    Persistent kernel: one CTA per SM, loops over tiles via stride.
    Fused pipeline: GEMM1(gate+up) → activation → requant → GEMM2 in one kernel.
    No intermediate HBM writes — gate/up/inter stay in registers.

Supported activation functions (via ``ACTIVATION`` constexpr):
    SiLU / SwiGLU (default, ``activation="silu"``)
    GELU / GeGLU (tanh approximation, ``activation="gelu"``)
    ReLU / ReGLU (``activation="relu"``)

Supported FP8 quantization schemes — ``PER_ACT_TOKEN`` and ``BLOCK_FP8``
are independent constexpr flags, giving 4 combinations:
    PER_ACT_TOKEN=False, BLOCK_FP8=False (default):
       per-tensor X scale + per-expert-scalar W scales.
       This is the path the fused route+quant+zero kernel is optimized for.
    PER_ACT_TOKEN=True,  BLOCK_FP8=False:
       per-token X scale ``[M]`` + per-expert-scalar W scales.
    PER_ACT_TOKEN=False, BLOCK_FP8=True:
       per-tensor X scale + per-``(bn, bk)`` W scales.
    PER_ACT_TOKEN=True,  BLOCK_FP8=True:
       per-token X scale ``[M]`` + per-``(bn, bk)`` W scales.
Per-token-per-group X scale (DeepSeek-V3 style) is not currently exposed.

Kernel flags (constexpr, compiled away):
    USE_BLOCK_PTR:   W1/W2 loads via tl.make_block_ptr (cp.async pipelining).
                     Best for mid-range M (128-1024).
    USE_DYNAMIC_TMA: W1/W2 loads via tl.make_tensor_descriptor (hardware TMA).
                     Best for decode (M≤64) — offloads address calc to TMA unit.
    USE_WORKSPACE:   GEMM2 writes FP32 partials to workspace, reduced after.
                     Alternative to BF16 atomic_add for output accumulation.
    SPLIT_K2:        Splits GEMM2 output K across N tiles for more parallelism.
                     Duplicates GEMM1 per split. Helps when SMs are underutilized.
    USE_PDL:         Programmatic Dependent Launch — kernel waits (gdc_wait) for
                     the prior fused route+quant kernel, enabling preamble overlap.
                     Enabled for decode/small M; disabled for prefill.
    ACTIVATION:      0=silu (default), 1=gelu_tanh, 2=relu.
    PER_ACT_TOKEN:   False=per-tensor X scale (default); True=per-token X scale.
    BLOCK_FP8:       False=per-expert-scalar W scales (default); True=block W scales.
    (no bp, no dtma) = pointer arithmetic. Tightest codegen for large M (≥2048).

Tile decomposition:
    total_tiles = num_m_blocks × NUM_N_BLOCKS [× SPLIT_K2]
    GROUP_M swizzle reorders tiles so adjacent SMs hit same expert → L2 reuse.

Components:
    fast_infer_moe_unified_kernel   — main Triton kernel (GEMM1 + activation + requant + GEMM2)
    _reduce_kernel             — sum workspace across N-blocks → BF16 output
    _sitl_kernel               — single-thread-in-line router (public `route()` API)
    _fused_route_quant_kernel  — 3-CTA kernel: SITL route + FP8 quant + output zero (parallel)
    route()                    — SITL for small M, moe_align_block_size for large M
    launch()                   — single entry point: config → route → quant → kernel → reduce
"""

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait


@triton.jit
def fast_infer_moe_unified_kernel(
    # ── Tensor pointers ──
    X_ptr,  # [M, K] FP8 quantized input activations
    W1_ptr,  # [E, 2N, K] FP8 weights, gate stacked on up along dim 1 (gate = W1[:, :N, :], up = W1[:, N:, :])
    W2_ptr,  # [E, K, N] FP8 down-projection weights
    Out_ptr,  # [M, K] BF16 output (or workspace if USE_WORKSPACE)
    X_scale_ptr,  # Activation scale. Layout depends ONLY on PER_ACT_TOKEN:
    #   PER_ACT_TOKEN=False: [1] FP32 scalar (per-tensor)
    #   PER_ACT_TOKEN=True:  [M] FP32 per-row
    W1_scale_ptr,  # W1 scales — [E] per-expert scalar when BLOCK_FP8=False,
    #   or [E, 2N/block_n, K/block_k] when BLOCK_FP8=True.
    W2_scale_ptr,  # W2 scales — [E] per-expert scalar when BLOCK_FP8=False,
    #   or [E, K/block_n, N/block_k] when BLOCK_FP8=True.
    TopK_W_ptr,  # [M*top_k] FP32 flattened routing weights
    Sorted_Ids_ptr,  # [num_tokens_pp] int32 sorted token-expert pair indices
    Expert_Ids_ptr,  # [num_m_blocks] int32 expert id per m-block
    Num_Tokens_PP_ptr,  # [1] int32 total padded token count from router
    # ── Dimensions ──
    M,  # number of input tokens (runtime)
    K_in: tl.constexpr,  # hidden size (constexpr for TMA descriptor)
    N: tl.constexpr,  # intermediate size per gate/up (constexpr for TMA)
    # ── Strides ──
    stride_xm,
    stride_xk,  # X strides
    stride_w1e,
    stride_w1n: tl.constexpr,
    stride_w1k: tl.constexpr,  # W1 strides (constexpr for TMA)
    stride_w2e,
    stride_w2k: tl.constexpr,
    stride_w2n: tl.constexpr,  # W2 strides (constexpr for TMA)
    stride_om,
    stride_ok,  # output strides (unused if workspace)
    ws_stride_block,  # workspace stride per N-block (unused if atomic)
    # ── Grid/tile constants ──
    NUM_SMS: tl.constexpr,  # number of SMs (grid size, one CTA per SM)
    BLOCK_M: tl.constexpr,  # tile height (tokens per tile)
    BLOCK_N: tl.constexpr,  # tile width (intermediate dim per tile)
    BLOCK_K: tl.constexpr,  # K-loop chunk size
    GROUP_M: tl.constexpr,  # L2 swizzle group size (adjacent SMs share expert)
    TopK: tl.constexpr,  # experts per token
    NUM_N_BLOCKS: tl.constexpr,  # N // BLOCK_N
    NUM_K_IN_BLOCKS: tl.constexpr,  # K // BLOCK_K (GEMM1 iterations)
    NUM_K_OUT_BLOCKS: tl.constexpr,  # K // BLOCK_K (GEMM2 iterations)
    # ── Optimization flags (compiled away) ──
    USE_BLOCK_PTR: tl.constexpr = False,  # W loads via block_ptr (cp.async)
    USE_DYNAMIC_TMA: tl.constexpr = False,  # W loads via tensor_descriptor (HW TMA)
    USE_WORKSPACE: tl.constexpr = False,  # GEMM2 output to FP32 workspace
    SPLIT_K2: tl.constexpr = 1,  # split GEMM2 K-out across tiles
    USE_PDL: tl.constexpr = False,  # PDL: gdc_wait before reading data
    # ── Extended quantization / activation controls ──
    ACTIVATION: tl.constexpr = 0,  # 0=silu (default), 1=gelu_tanh, 2=relu
    PER_ACT_TOKEN: tl.constexpr = False,  # True → X_scale is [M], loaded per row
    BLOCK_FP8: tl.constexpr = False,  # True → DeepSeek-style block FP8 weights
    # Scale-tensor strides. Ignored (and should be 0) when not used.
    stride_xs_m: tl.constexpr = 0,
    stride_xs_k: tl.constexpr = 0,
    stride_w1s_e: tl.constexpr = 0,
    stride_w1s_n: tl.constexpr = 0,
    stride_w1s_k: tl.constexpr = 0,
    stride_w2s_e: tl.constexpr = 0,
    stride_w2s_k: tl.constexpr = 0,
    stride_w2s_n: tl.constexpr = 0,
    N_GROUPS: tl.constexpr = 0,  # N // W_BLOCK_N — in W-scale-block units (used to offset to up-scale half of W1).
    # Weight-scale block size on N axis (block-FP8 mode). When 0 or equal
    # to BLOCK_N, the per-compute-tile pid_n indexes scales directly.
    # When W_BLOCK_N > BLOCK_N (must be a multiple), each W-scale block
    # is shared across (W_BLOCK_N // BLOCK_N) adjacent compute tiles —
    # this is the "sub-blocked compute, same per-block scale" path that
    # increases N-dim parallelism at small M without changing the weight
    # scale layout. Numerically equivalent to BLOCK_N == W_BLOCK_N.
    W_BLOCK_N: tl.constexpr = 0,
    # Same for K axis: weight-scale block size on K. When W_BLOCK_K >
    # BLOCK_K (must be a multiple), each W-scale block is shared across
    # (W_BLOCK_K // BLOCK_K) adjacent K-loop iterations. Sub-blocking
    # K shifts the pipeline depth and can improve scheduling at the
    # cost of more loop iterations.
    W_BLOCK_K: tl.constexpr = 0,
):
    FP8_MAX: tl.constexpr = 448.0  # max representable value in FP8 e4m3
    TWO_N: tl.constexpr = N * 2  # gate + up width combined
    K_OUT_PER_SPLIT: tl.constexpr = NUM_K_OUT_BLOCKS // SPLIT_K2  # GEMM2 K-iters per split

    pid = tl.program_id(0)  # SM index (persistent: one CTA per SM)

    if USE_PDL:
        gdc_wait()  # wait for prior kernel (fused route+quant) to flush data

    num_tokens_pp = tl.load(Num_Tokens_PP_ptr)  # total padded tokens from router
    num_m = tl.cdiv(num_tokens_pp, BLOCK_M)  # number of m-blocks

    if SPLIT_K2 > 1:
        total_tiles = num_m * NUM_N_BLOCKS * SPLIT_K2
    else:
        total_tiles = num_m * NUM_N_BLOCKS

    # Per-tensor activation scale is a single scalar — hoist the load out
    # of the tile loop. Per-token modes (PER_ACT_TOKEN=True) load per-row
    # inside the tile body below, regardless of whether weights are block
    # or per-expert-scalar.
    if not PER_ACT_TOKEN:
        x_s = tl.load(X_scale_ptr)

    offs_bm = tl.arange(0, BLOCK_M)
    offs_bk = tl.arange(0, BLOCK_K)

    tile_id = pid
    while tile_id < total_tiles:
        # ── Tile decomposition with GROUP_M swizzle ──
        if SPLIT_K2 > 1:
            # 3D: (num_m × NUM_N_BLOCKS × SPLIT_K2)
            pid_sk = tile_id % SPLIT_K2
            mn_id = tile_id // SPLIT_K2
        else:
            pid_sk = 0
            mn_id = tile_id

        if GROUP_M == 1:
            pid_m = mn_id // NUM_N_BLOCKS
            pid_n = mn_id % NUM_N_BLOCKS
        else:
            tiles_per_group = GROUP_M * NUM_N_BLOCKS
            group_id = mn_id // tiles_per_group
            first_m = group_id * GROUP_M
            group_sz = tl.minimum(num_m - first_m, GROUP_M)
            local_id = mn_id % tiles_per_group
            m_in_group = local_id % group_sz
            pid_n = local_id // group_sz
            pid_m = first_m + m_in_group

        if pid_m < num_m:
            # ── Routing metadata ──
            offs_m = pid_m * BLOCK_M + offs_bm
            tok_ids = tl.load(Sorted_Ids_ptr + offs_m)
            tok_row = tok_ids // TopK
            valid = tok_row < M
            safe_row = tl.where(valid, tok_row, 0).to(tl.int64)
            safe_flat = tl.where(valid, tok_ids, 0)
            expert = tl.load(Expert_Ids_ptr + pid_m).to(tl.int64)
            # Cast expert offset to int64 to prevent overflow for large E
            # (E ≥ ~512 with large hidden dims pushes expert*stride_w1e
            # past INT32_MAX, producing silent address truncation).
            w1e_off = expert * tl.cast(stride_w1e, tl.int64)
            w2e_off = expert * tl.cast(stride_w2e, tl.int64)

            # Per-expert scalar weight scales only apply in the per-tensor /
            # per-token modes. Block mode uses per-(e, n, k) scales loaded
            # inside the K-loops.
            if not BLOCK_FP8:
                w1_s = tl.load(W1_scale_ptr + expert)
                w2_s = tl.load(W2_scale_ptr + expert)
            else:
                # Dummy values; never read in BLOCK_FP8 branches below.
                w1_s = 0.0
                w2_s = 0.0
            topk_w = tl.load(TopK_W_ptr + safe_flat, mask=valid, other=0.0)
            # Per-token activation scale is loaded once per tile and reused
            # across all K iterations — for BOTH BLOCK_FP8 and non-block
            # modes when PER_ACT_TOKEN is set.
            if PER_ACT_TOKEN:
                x_s_row = tl.load(
                    X_scale_ptr + safe_row * stride_xs_m,
                    mask=valid, other=0.0,
                ).to(tl.float32)  # [BLOCK_M]
            else:
                x_s_row = tl.zeros((BLOCK_M,), dtype=tl.float32)  # unused dummy
            # dq1 / dq1_vec are "scale applied after the K-loop" values for
            # the non-block modes. Block mode applies scales per-block inside
            # the K-loop, so these are dummies there.
            if BLOCK_FP8:
                dq1 = 0.0
                dq1_vec = tl.zeros((BLOCK_M,), dtype=tl.float32)
            elif PER_ACT_TOKEN:
                dq1_vec = x_s_row * w1_s  # [BM]
                dq1 = 0.0
            else:
                dq1 = x_s * w1_s  # scalar
                dq1_vec = tl.zeros((BLOCK_M,), dtype=tl.float32)

            # ── GEMM1 setup per load strategy ──
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            x_base = X_ptr + safe_row[:, None] * stride_xm

            if USE_DYNAMIC_TMA:
                w1_desc = tl.make_tensor_descriptor(
                    W1_ptr + w1e_off,
                    shape=[TWO_N, K_in],
                    strides=[stride_w1n, 1],
                    block_shape=[BLOCK_N, BLOCK_K],
                )
            elif USE_BLOCK_PTR:
                w1_gate_bp = tl.make_block_ptr(
                    base=W1_ptr + w1e_off,
                    shape=(K_in, TWO_N),
                    strides=(stride_w1k, stride_w1n),
                    offsets=(0, pid_n * BLOCK_N),
                    block_shape=(BLOCK_K, BLOCK_N),
                    order=(1, 0),
                )
                w1_up_bp = tl.make_block_ptr(
                    base=W1_ptr + w1e_off,
                    shape=(K_in, TWO_N),
                    strides=(stride_w1k, stride_w1n),
                    offsets=(0, pid_n * BLOCK_N + N),
                    block_shape=(BLOCK_K, BLOCK_N),
                    order=(1, 0),
                )
            else:
                w1_base = W1_ptr + w1e_off
                gate_col = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
                up_col = gate_col + N

            # ── GEMM1 K-loop ──
            for k_in_idx in range(NUM_K_IN_BLOCKS):
                k_off = k_in_idx * BLOCK_K
                offs_k = (k_off + tl.arange(0, BLOCK_K)).to(tl.int64)
                x_tile = tl.load(
                    x_base + offs_k[None, :] * stride_xk,
                    mask=valid[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )

                if USE_DYNAMIC_TMA:
                    w1g = tl.trans(tl.load_tensor_descriptor(w1_desc, [pid_n * BLOCK_N, k_off]))
                    w1u = tl.trans(tl.load_tensor_descriptor(w1_desc, [pid_n * BLOCK_N + N, k_off]))
                elif USE_BLOCK_PTR:
                    w1g = tl.load(w1_gate_bp, eviction_policy="evict_first")
                    w1u = tl.load(w1_up_bp, eviction_policy="evict_first")
                    w1_gate_bp = tl.advance(w1_gate_bp, (BLOCK_K, 0))
                    w1_up_bp = tl.advance(w1_up_bp, (BLOCK_K, 0))
                else:
                    w1g = tl.load(
                        w1_base + offs_k[:, None] * stride_w1k + gate_col[None, :] * stride_w1n,
                        eviction_policy="evict_first",
                    )
                    w1u = tl.load(
                        w1_base + offs_k[:, None] * stride_w1k + up_col[None, :] * stride_w1n,
                        eviction_policy="evict_first",
                    )

                if BLOCK_FP8:
                    # Block-wise FP8 weights: each K-iter covers exactly one
                    # (block_n × block_k) W scale tile. Dot the block, scale
                    # by the matching W scale and the activation scale, then
                    # accumulate. The activation-scale source is independent
                    # of the W-scale layout — it's picked via PER_ACT_TOKEN.
                    blk_g = tl.dot(x_tile, w1g, out_dtype=tl.float32)
                    blk_u = tl.dot(x_tile, w1u, out_dtype=tl.float32)
                    # Map compute tile pid_n → weight-scale-block index.
                    # When W_BLOCK_N > BLOCK_N, multiple adjacent compute
                    # tiles share the same per-(BLOCK_N=W_BLOCK_N) scale.
                    if W_BLOCK_N > BLOCK_N:
                        SCALE_RATIO_N: tl.constexpr = W_BLOCK_N // BLOCK_N
                        n_scale_idx = pid_n // SCALE_RATIO_N
                    else:
                        n_scale_idx = pid_n
                    # Same for K-axis sub-blocking.
                    if W_BLOCK_K > BLOCK_K:
                        SCALE_RATIO_K: tl.constexpr = W_BLOCK_K // BLOCK_K
                        k_scale_idx = k_in_idx // SCALE_RATIO_K
                    else:
                        k_scale_idx = k_in_idx
                    w1g_s_blk = tl.load(
                        W1_scale_ptr
                        + expert * stride_w1s_e
                        + n_scale_idx * stride_w1s_n
                        + k_scale_idx * stride_w1s_k
                    )
                    w1u_s_blk = tl.load(
                        W1_scale_ptr
                        + expert * stride_w1s_e
                        + (n_scale_idx + N_GROUPS) * stride_w1s_n
                        + k_scale_idx * stride_w1s_k
                    )
                    if PER_ACT_TOKEN:
                        # Per-row x scale — constant across K-blocks.
                        acc_g += blk_g * (x_s_row[:, None] * w1g_s_blk)
                        acc_u += blk_u * (x_s_row[:, None] * w1u_s_blk)
                    else:
                        # Per-tensor x scale — hoisted scalar above tile loop.
                        acc_g += blk_g * (x_s * w1g_s_blk)
                        acc_u += blk_u * (x_s * w1u_s_blk)
                else:
                    acc_g = tl.dot(x_tile, w1g, acc=acc_g, out_dtype=tl.float32)
                    acc_u = tl.dot(x_tile, w1u, acc=acc_u, out_dtype=tl.float32)

            # ── Dequant → activation → per-row FP8 requant ──
            # GEMM1 dequant depends on quant scheme. Block mode already
            # applied scales per-iteration so acc_{g,u} are in dequant space.
            if BLOCK_FP8:
                gate = acc_g
                up = acc_u
            elif PER_ACT_TOKEN:
                gate = acc_g * dq1_vec[:, None]
                up = acc_u * dq1_vec[:, None]
            else:
                gate = acc_g * dq1
                up = acc_u * dq1

            # Activation (gated / GLU family). Branches are compile-time —
            # Triton specializes the kernel per ACTIVATION value.
            if ACTIVATION == 0:  # SiLU / SwiGLU
                inter = gate * tl.sigmoid(gate) * up
            elif ACTIVATION == 1:  # GELU (tanh approximation, as in vLLM)
                # GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                # Express via sigmoid to dodge the tl.tanh-availability dance
                # across Triton versions: tanh(z) == 2*sigmoid(2z) - 1.
                _gelu_k0: tl.constexpr = 0.7978845608028654  # sqrt(2/pi)
                _gelu_k1: tl.constexpr = 0.044715
                _g3 = gate * gate * gate
                _gt = _gelu_k0 * (gate + _gelu_k1 * _g3)
                _tanh_gt = 2.0 * tl.sigmoid(2.0 * _gt) - 1.0
                inter = 0.5 * gate * (1.0 + _tanh_gt) * up
            elif ACTIVATION == 2:  # ReLU / ReGLU
                inter = tl.maximum(gate, 0.0) * up
            else:  # fallback: SiLU (matches the previous hard-coded behavior)
                inter = gate * tl.sigmoid(gate) * up

            # NOTE: This mask MUST stay before row_amax.
            # To prevent masked load X loads for padded rows reading as 0,
            # This zeroing is what prevents garbage from reaching GEMM2 output.
            inter = tl.where(valid[:, None], inter, 0.0)
            row_amax = tl.max(tl.abs(inter), axis=1)
            iscale = tl.where(row_amax > 0.0, row_amax / FP8_MAX, 1.0)
            inter_fp8 = (inter / iscale[:, None]).to(tl.float8e4nv)
            # GEMM2 dequant factor. In block mode W2 is loaded per-iteration,
            # so we only pre-compute the iscale * topk_w part here and fold
            # w2_s_blk in inside the GEMM2 K-loop.
            if BLOCK_FP8:
                iw = iscale * topk_w  # [BM] — w2 scale added per iter
                dq2 = tl.zeros((BLOCK_M,), dtype=tl.float32)  # unused dummy
            else:
                dq2 = iscale * w2_s * topk_w  # [BM]
                iw = tl.zeros((BLOCK_M,), dtype=tl.float32)  # unused dummy

            # ── GEMM2 setup ──
            if SPLIT_K2 > 1:
                k_out_start = pid_sk * K_OUT_PER_SPLIT
                k_out_count = K_OUT_PER_SPLIT
            else:
                k_out_start = 0
                k_out_count = NUM_K_OUT_BLOCKS

            if USE_DYNAMIC_TMA:
                w2_desc = tl.make_tensor_descriptor(
                    W2_ptr + w2e_off,
                    shape=[K_in, N],
                    strides=[stride_w2k, 1],
                    block_shape=[BLOCK_K, BLOCK_N],
                )
            elif USE_BLOCK_PTR:
                w2_bp = tl.make_block_ptr(
                    base=W2_ptr + w2e_off,
                    shape=(N, K_in),
                    strides=(stride_w2n, stride_w2k),
                    offsets=(pid_n * BLOCK_N, k_out_start * BLOCK_K),
                    block_shape=(BLOCK_N, BLOCK_K),
                    order=(1, 0),
                )
            else:
                w2_base = W2_ptr + w2e_off
                offs_n_w2 = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

            # ── GEMM2 K-loop ──
            for k_idx in range(k_out_count):
                actual_k = k_out_start + k_idx
                ok = actual_k * BLOCK_K + offs_bk
                ok64 = ok.to(tl.int64)

                if USE_DYNAMIC_TMA:
                    w2_tile = tl.trans(
                        tl.load_tensor_descriptor(w2_desc, [actual_k * BLOCK_K, pid_n * BLOCK_N])
                    )
                elif USE_BLOCK_PTR:
                    w2_tile = tl.load(w2_bp, eviction_policy="evict_first")
                    w2_bp = tl.advance(w2_bp, (0, BLOCK_K))
                else:
                    w2_tile = tl.load(
                        w2_base + offs_n_w2[:, None] * stride_w2n + ok64[None, :] * stride_w2k,
                        eviction_policy="evict_first",
                    )

                partial = tl.dot(inter_fp8, w2_tile, out_dtype=tl.float32)
                if BLOCK_FP8:
                    # Per-block W2 scale — one scalar per (expert, k_out_group,
                    # n_group). Scale-block index along N follows the same
                    # sub-blocked rule as GEMM1: when compute BLOCK_N is
                    # smaller than the weight-scale block, multiple adjacent
                    # compute tiles share one scale.
                    if W_BLOCK_N > BLOCK_N:
                        SCALE_RATIO_N2: tl.constexpr = W_BLOCK_N // BLOCK_N
                        n2_scale_idx = pid_n // SCALE_RATIO_N2
                    else:
                        n2_scale_idx = pid_n
                    if W_BLOCK_K > BLOCK_K:
                        SCALE_RATIO_K2: tl.constexpr = W_BLOCK_K // BLOCK_K
                        k2_scale_idx = actual_k // SCALE_RATIO_K2
                    else:
                        k2_scale_idx = actual_k
                    w2_s_blk = tl.load(
                        W2_scale_ptr
                        + expert * stride_w2s_e
                        + k2_scale_idx * stride_w2s_k
                        + n2_scale_idx * stride_w2s_n
                    )
                    dq2_blk = iw * w2_s_blk  # [BM]
                    result = (partial * dq2_blk[:, None]).to(tl.bfloat16)
                else:
                    result = (partial * dq2[:, None]).to(tl.bfloat16)

                if USE_WORKSPACE:
                    ws_base = Out_ptr + pid_n * ws_stride_block
                    tl.atomic_add(
                        ws_base + safe_row[:, None] * K_in + ok64[None, :],
                        result.to(tl.float32),
                        mask=valid[:, None],
                        sem="relaxed",
                    )
                else:
                    tl.atomic_add(
                        Out_ptr + safe_row[:, None] * stride_om + ok64[None, :] * stride_ok,
                        result,
                        mask=valid[:, None],
                        sem="relaxed",
                    )

        tile_id += NUM_SMS


# ============================================================
# Reduce kernel (workspace path)
# ============================================================


@triton.jit
def _reduce_kernel(
    ws_ptr,
    out_ptr,
    M,
    K,
    ws_stride,
    TOTAL_BLOCKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Reduce workspace across N-blocks into BF16 output.

    Grid: (M, ceil(K/BLOCK_K)). Each thread block sums one (row, K-chunk)
    across all N-blocks in the workspace.
    Only launched when USE_WORKSPACE=True.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = k_offs < K
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    base = pid_m * K
    for i in range(TOTAL_BLOCKS):
        acc += tl.load(ws_ptr + i * ws_stride + base + k_offs, mask=mask, other=0.0)
    tl.store(out_ptr + pid_m * K + k_offs, acc.to(tl.bfloat16), mask=mask)


# ============================================================
# SITL router (decode) + fallback (prefill)
# ============================================================


@triton.jit
def _sitl_kernel(
    topk_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    expert_map_ptr,
    block_offsets_ptr,
    num_tokens_pp_ptr,
    N_pairs,
    BLOCK_M: tl.constexpr,
):
    """Single-thread-in-line (SITL) router kernel.

    Groups token-expert pairs by expert, pads each group to BLOCK_M.
    Runs on a single CTA with a single thread — fast for decode (few pairs).
    Self-cleaning: resets expert_map and block_offsets before returning.
    """
    if tl.program_id(0) == 0:
        num_blocks = 0
        for i in range(N_pairs):
            exp = tl.load(topk_ids_ptr + i).to(tl.int32)
            blk = tl.load(expert_map_ptr + exp)
            if blk == 0:
                num_blocks += 1
                blk = num_blocks
                tl.store(expert_map_ptr + exp, blk)
                tl.store(expert_ids_ptr + (blk - 1), exp)
                for p in range(BLOCK_M):
                    tl.store(sorted_ids_ptr + (blk - 1) * BLOCK_M + p, N_pairs)
            blk_idx = blk - 1
            off = tl.load(block_offsets_ptr + blk_idx)
            tl.store(block_offsets_ptr + blk_idx, off + 1)
            tl.store(sorted_ids_ptr + blk_idx * BLOCK_M + off, i)
        tl.store(num_tokens_pp_ptr, num_blocks * BLOCK_M)
        for i in range(N_pairs):
            exp = tl.load(topk_ids_ptr + i).to(tl.int32)
            tl.store(expert_map_ptr + exp, 0)
        for b in range(num_blocks):
            tl.store(block_offsets_ptr + b, 0)


class _SITLRouter:
    """Reusable SITL router with pre-allocated workspace.

    Allocates buffers once and reuses across calls to avoid
    ~15-20µs allocation overhead per MoE layer at decode.
    The SITL kernel self-cleans expert_map and block_offsets.
    """

    __slots__ = (
        "expert_map",
        "block_offsets",
        "sorted_ids",
        "expert_ids",
        "num_tokens_pp",
        "_device",
        "_max_n",
        "_E",
    )

    def __init__(self):
        self._device = None
        self._max_n = 0
        self._E = 0

    def _ensure(self, max_n, E, block_m, device):
        # Re-alloc if any of the four invariants is stale. The previous
        # version only checked ``_max_n``, which let an earlier call with
        # smaller E (e.g. Qwen3-30B with E=128) keep its short
        # ``expert_map`` even when a later call needed E=256
        # (DeepSeek-V3). The SITL kernel would then write past the end
        # of expert_map and silently corrupt adjacent pool buffers.
        if (
            self._device == device
            and self._max_n >= max_n
            and self._E >= E
        ):
            return
        self._max_n = max(max_n, self._max_n, 512)
        self._E = max(E, self._E)
        self._device = device
        self.expert_map = torch.zeros(self._E, dtype=torch.int32, device=device)
        self.block_offsets = torch.zeros(self._max_n, dtype=torch.int32, device=device)
        self.sorted_ids = torch.empty(self._max_n * block_m, dtype=torch.int32, device=device)
        self.expert_ids = torch.empty(self._max_n, dtype=torch.int32, device=device)
        self.num_tokens_pp = torch.empty(1, dtype=torch.int32, device=device)

    def __call__(self, topk_ids, block_m, E):
        M, top_k = topk_ids.shape
        N_pairs = M * top_k
        self._ensure(N_pairs, E, block_m, topk_ids.device)
        _sitl_kernel[(1,)](
            topk_ids.flatten(),
            self.sorted_ids,
            self.expert_ids,
            self.expert_map,
            self.block_offsets,
            self.num_tokens_pp,
            N_pairs,
            BLOCK_M=block_m,
        )
        return self.sorted_ids, self.expert_ids, self.num_tokens_pp


_sitl_router = _SITLRouter()


def route(topk_ids, block_m, E, sitl_max_pairs=24):
    """Route token-expert pairs into BLOCK_M-padded blocks.

    Uses SITL (single-thread, ~5µs) for decode where M*top_k ≤ sitl_max_pairs.
    SITL is faster than moe_align_block_size for small pair counts because
    it's a single-CTA kernel with no grid launch overhead. The crossover
    varies with top_k and is the caller's responsibility: this function
    consumes ``sitl_max_pairs`` directly. The op-layer wrapper picks it
    up from the per-shape JSON sidecar; see ``kernel_configs`` in
    ``fast_infer.ops.fast_fp8_moe`` for the Python override dict.
    Falls back to vLLM's moe_align_block_size (parallel C++/Triton) for prefill.

    Returns: (sorted_ids, expert_ids, num_tokens_pp) — all int32 on CUDA.
    """
    M, top_k = topk_ids.shape
    if M <= block_m and M * top_k <= sitl_max_pairs:
        return _sitl_router(topk_ids, block_m, E)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    return moe_align_block_size(topk_ids, block_m, E)


@functools.lru_cache(maxsize=1)
def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


class _WorkspacePool:
    """Reusable FP32 workspace buffer for the USE_WORKSPACE path.

    When USE_WORKSPACE=True, the kernel writes GEMM2 partial results as FP32
    to a workspace of shape [NUM_N_BLOCKS, M, K] instead of doing BF16
    atomic_add directly to the output. A separate _reduce_kernel then sums
    across NUM_N_BLOCKS to produce the final BF16 output.

    The pool avoids reallocating this large buffer every call:
      - Allocates 2x needed size on first use (or when size grows)
      - Returns a zeroed view of the required shape
      - Reuses the same allocation across calls if it fits

    Memory: NUM_N_BLOCKS × M × K × 4 bytes (FP32).
    Example: 6 × 1024 × 2048 × 4 = 48 MB for Qwen3-30B at M=1024.
    """

    __slots__ = ("_buf", "_device", "_max_elems")

    def __init__(self):
        self._buf = None
        self._device = None
        self._max_elems = 0

    def get(self, total_blocks, M, K, device):
        needed = total_blocks * M * K
        if self._device != device or self._max_elems < needed:
            self._buf = torch.empty(max(needed * 2, 1 << 20), dtype=torch.float32, device=device)
            self._device = device
            self._max_elems = max(needed * 2, 1 << 20)
        ws = self._buf[:needed].view(total_blocks, M, K)  # type: ignore[index]
        ws.zero_()  # must be zeroed — kernel uses atomic_add on workspace
        return ws


class _OutputPool:
    """Reusable BF16 output buffer.

    Avoids allocating a new [M, K] BF16 tensor every forward pass.
    Pre-allocates 2x the needed M (min 2048 rows) and returns a slice.

    The output is either:
      - Zeroed and used directly by the kernel (atomic path), or
      - Written by _reduce_kernel after workspace accumulation.

    Memory: max(M*2, 2048) × K × 2 bytes (BF16).
    Example: 2048 × 2048 × 2 = 8 MB for Qwen3-30B.
    """

    __slots__ = ("_buf", "_device", "_K", "_max_M")

    def __init__(self):
        self._buf = None
        self._device = None
        self._K = 0
        self._max_M = 0

    def get(self, M, K, device):
        if self._device != device or self._K != K or self._max_M < M:
            self._buf = torch.empty(max(M * 2, 2048), K, device=device, dtype=torch.bfloat16)
            self._device = device
            self._K = K
            self._max_M = max(M * 2, 2048)
        return self._buf[:M]  # type: ignore[index]


_ws_pool = _WorkspacePool()  # singleton — shared across all MoE layers
_out_pool = _OutputPool()  # singleton — shared across all MoE layers


class _QuantPool:
    """Reusable FP8 activation buffer + scale buffers for dynamic quant.

    Pre-allocates the FP8 output tensor and **both** scale buffers
    (per-tensor ``[1]`` and per-token ``[max_M]``), so any of the four
    quant combos supported by ``launch()`` can run during CUDA-graph
    capture without allocating memory.

    The scale buffers are tiny (4 bytes for per-tensor, 4×max_M for
    per-token) — keeping both around costs <16 KB even for very large M.
    """

    __slots__ = (
        "_buf", "_scale_pt", "_scale_tok", "_device", "_max_M", "_K",
    )

    def __init__(self):
        self._buf = None
        self._scale_pt = None
        self._scale_tok = None
        self._device = None
        self._max_M = 0
        self._K = 0

    def get(self, M, K, device, per_token: bool = False):
        """Return ``(x_fp8[M, K], scale)``.

        ``scale`` is ``[M]`` when ``per_token=True``, else ``[1]``.
        """
        if self._device != device or self._K != K or self._max_M < M:
            alloc_M = max(M * 2, 128)
            self._buf = torch.empty(alloc_M, K, device=device, dtype=torch.float8_e4m3fn)
            self._scale_pt = torch.empty(1, device=device, dtype=torch.float32)
            self._scale_tok = torch.empty(alloc_M, device=device, dtype=torch.float32)
            self._device = device
            self._K = K
            self._max_M = alloc_M
        buf = self._buf
        assert buf is not None
        scale = self._scale_tok[:M] if per_token else self._scale_pt
        return buf[:M], scale


_quant_pool = _QuantPool()  # singleton — pre-allocated FP8 quant buffers


class _RoutePool:
    """Reusable buffers for moe_align_block_size (prefill path).

    moe_align_block_size internally allocates sorted_ids, expert_ids, and
    num_tokens_post_pad every call. Those allocations on _s_route serialize
    with the allocations/launches on _s_quant via PyTorch's stream-aware
    caching allocator, preventing route/quant overlap in prefill.

    We call the underlying op (ops.moe_align_block_size) directly with
    pre-allocated buffers so the stream section is pure kernel launches.
    """

    __slots__ = (
        "sorted_ids",
        "expert_ids",
        "num_tokens_pp",
        "_device",
        "_max_pairs",
        "_max_blocks",
        "_E",
    )

    def __init__(self):
        self._device = None
        self._max_pairs = 0
        self._max_blocks = 0
        self._E = 0

    def get(self, max_pairs, max_blocks, E, device):
        if (
            self._device != device
            or self._max_pairs < max_pairs
            or self._max_blocks < max_blocks
            or self._E != E
        ):
            self._max_pairs = max(max_pairs * 2, 1024)
            self._max_blocks = max(max_blocks * 2, 64)
            self._device = device
            self._E = E
            self.sorted_ids = torch.empty(self._max_pairs, dtype=torch.int32, device=device)
            self.expert_ids = torch.empty(self._max_blocks, dtype=torch.int32, device=device)
            self.num_tokens_pp = torch.empty(1, dtype=torch.int32, device=device)
        return self.sorted_ids[:max_pairs], self.expert_ids[:max_blocks], self.num_tokens_pp


_route_pool = _RoutePool()  # singleton — pre-allocated moe_align buffers
_s_route = None  # lazy-init CUDA stream for parallel routing
_s_quant = None  # lazy-init CUDA stream for parallel quantization


def reset_caches() -> None:
    """Drop all kernel-internal pool buffers and lazy CUDA streams.

    The kernel keeps three singletons of pre-allocated CUDA memory:
    one BF16 output pool, one FP32 workspace pool (for the
    ``USE_WORKSPACE`` accumulation path), and one int32 router pool
    (``_SITLRouter``). They grow lazily on first call and stay alive
    for the lifetime of the process so the forward pass can do
    zero ``torch.empty(...)`` allocations after warmup.

    Call this when:

    * A long-running process has been swapping between many
      shapes / scaler-layouts and you want to release the
      now-oversized pool memory back to the CUDA caching allocator.
    * You're about to capture a new CUDA graph and want to make sure
      the captured pointers reflect a fresh allocation pattern.

    The next ``launch()`` will lazily reallocate. No-op on hosts
    without CUDA.
    """
    global _s_route, _s_quant
    # Re-initialize each pool to its just-constructed state by replacing it.
    # The singletons are module-level globals so reassigning here is enough;
    # any caller who's already imported ``_out_pool`` from this module will
    # still see the new instance because they look it up through ``fm._out_pool``
    # at call time (the kernel's launch() does ``_out_pool.get(...)`` inside
    # the function body, not via a closed-over reference).
    global _ws_pool, _out_pool, _quant_pool, _route_pool, _sitl_router
    _ws_pool = _WorkspacePool()
    _out_pool = _OutputPool()
    _quant_pool = _QuantPool()
    _route_pool = _RoutePool()
    _sitl_router = _SITLRouter()
    _s_route = None
    _s_quant = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@triton.jit
def _fused_route_quant_kernel(
    topk_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    expert_map_ptr,
    block_offsets_ptr,
    num_tokens_pp_ptr,
    N_pairs,
    x_ptr,
    fp8_out_ptr,
    scale_ptr,
    N_elems,
    out_ptr,  # [M, K] BF16 output buffer to zero (nullable — pass 0 to skip)
    N_out,  # total elements in output = M*K
    M,  # rows (used for per-token grid layout)
    K_in,  # cols (per-row stride into x_ptr / fp8_out_ptr)
    BLOCK_M: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    PER_ACT_TOKEN_QUANT: tl.constexpr = False,
):
    """Fused route + dynamic FP8 quant + output zero.

    Two grid layouts, picked at the call site:

    * ``PER_ACT_TOKEN_QUANT=False``  →  grid = ``(3,)``
        pid=0  SITL router (single-thread, BLOCK_M-aligned)
        pid=1  Tensor-wide 2-pass amax + quantize (single CTA)
        pid=2  BF16 output zeroing
    * ``PER_ACT_TOKEN_QUANT=True``   →  grid = ``(M + 2,)``
        pid=0          SITL router
        pid=1..M       Per-row 2-pass amax + quantize (one CTA per row,
                       running in parallel across SMs)
        pid=M+1        BF16 output zeroing

    All CTAs run in parallel; ``gdc_launch_dependents()`` signals the
    next PDL-launched kernel that the FP8 input + zeroed output buffer
    are ready.
    """
    pid = tl.program_id(0)
    if pid == 0:
        # ── SITL router (identical for both grid layouts) ──
        num_blocks = 0
        for i in range(N_pairs):
            exp = tl.load(topk_ids_ptr + i).to(tl.int32)
            blk = tl.load(expert_map_ptr + exp)
            if blk == 0:
                num_blocks += 1
                blk = num_blocks
                tl.store(expert_map_ptr + exp, blk)
                tl.store(expert_ids_ptr + (blk - 1), exp)
                for p in range(BLOCK_M):
                    tl.store(sorted_ids_ptr + (blk - 1) * BLOCK_M + p, N_pairs)
            blk_idx = blk - 1
            off = tl.load(block_offsets_ptr + blk_idx)
            tl.store(block_offsets_ptr + blk_idx, off + 1)
            tl.store(sorted_ids_ptr + blk_idx * BLOCK_M + off, i)
        tl.store(num_tokens_pp_ptr, num_blocks * BLOCK_M)
        for i in range(N_pairs):
            exp = tl.load(topk_ids_ptr + i).to(tl.int32)
            tl.store(expert_map_ptr + exp, 0)
        for b in range(num_blocks):
            tl.store(block_offsets_ptr + b, 0)
    elif PER_ACT_TOKEN_QUANT:
        # Per-token grid: pid=1..M each handle one row; pid=M+1 zeroes output.
        if pid <= M:
            # ── Per-row 2-pass amax + quantize ──
            FP8_MAX: tl.constexpr = 448.0
            row = pid - 1
            row_off = row * K_in
            amax = 0.0
            for off in range(0, K_in, QUANT_BLOCK):
                idx = off + tl.arange(0, QUANT_BLOCK)
                mask = idx < K_in
                x = tl.load(
                    x_ptr + row_off + idx, mask=mask, other=0.0,
                ).to(tl.float32)
                tile_max = tl.max(tl.abs(x), axis=0)
                amax = tl.maximum(amax, tile_max)
            scale = amax / FP8_MAX
            scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_ptr + row, scale)
            inv_scale = 1.0 / scale
            for off in range(0, K_in, QUANT_BLOCK):
                idx = off + tl.arange(0, QUANT_BLOCK)
                mask = idx < K_in
                x = tl.load(
                    x_ptr + row_off + idx, mask=mask, other=0.0,
                ).to(tl.float32)
                x_fp8 = (x * inv_scale).to(tl.float8e4nv)
                tl.store(fp8_out_ptr + row_off + idx, x_fp8, mask=mask)
        else:
            # pid == M + 1: zero the BF16 output buffer.
            zero = tl.zeros((ZERO_BLOCK,), dtype=tl.bfloat16)
            for off in range(0, N_out, ZERO_BLOCK):
                idx = off + tl.arange(0, ZERO_BLOCK)
                mask = idx < N_out
                tl.store(out_ptr + idx, zero, mask=mask)
    else:
        # Per-tensor grid (3,): pid=1 quant, pid=2 zero.
        if pid == 1:
            FP8_MAX: tl.constexpr = 448.0
            amax = 0.0
            for off in range(0, N_elems, QUANT_BLOCK):
                idx = off + tl.arange(0, QUANT_BLOCK)
                mask = idx < N_elems
                x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                tile_max = tl.max(tl.abs(x), axis=0)
                amax = tl.maximum(amax, tile_max)
            scale = amax / FP8_MAX
            scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_ptr, scale)
            inv_scale = 1.0 / scale
            for off in range(0, N_elems, QUANT_BLOCK):
                idx = off + tl.arange(0, QUANT_BLOCK)
                mask = idx < N_elems
                x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                x_fp8 = (x * inv_scale).to(tl.float8e4nv)
                tl.store(fp8_out_ptr + idx, x_fp8, mask=mask)
        else:
            # pid == 2 — zero the BF16 output buffer.
            zero = tl.zeros((ZERO_BLOCK,), dtype=tl.bfloat16)
            for off in range(0, N_out, ZERO_BLOCK):
                idx = off + tl.arange(0, ZERO_BLOCK)
                mask = idx < N_out
                tl.store(out_ptr + idx, zero, mask=mask)
    gdc_launch_dependents()


_triton_allocator_set = False


def _ensure_triton_allocator():
    """Set Triton's memory allocator once (needed for dynamic TMA in Triton 3.5+)."""
    global _triton_allocator_set
    if not _triton_allocator_set:
        from triton.runtime._allocation import Allocator

        class _TorchAllocator(Allocator):
            def __call__(self, size, align, stream):
                return torch.empty(size, dtype=torch.int8, device="cuda").data_ptr()

        triton.set_allocator(_TorchAllocator())
        _triton_allocator_set = True


# ============================================================
# Single launch entry point
# ============================================================


# --- Activation string → constexpr id --------------------------------------
# Keep the mapping small and explicit. Extending it later is additive (add
# a case here + a new branch in the kernel's ACTIVATION if/elif/else).
_ACTIVATION_IDS = {
    "silu": 0,
    "swiglu": 0,
    "silu_and_mul": 0,
    "gelu": 1,
    "gelu_tanh": 1,
    "gelu_and_mul": 1,
    "relu": 2,
    "relu_and_mul": 2,
}


def _resolve_activation(name) -> int:
    """Map an activation-name string to the kernel's ``ACTIVATION`` constexpr.

    Returns 0 (silu) for ``None`` so existing callers that don't pass the
    argument see exactly the pre-existing hard-coded SiLU behavior.
    """
    if name is None:
        return 0
    key = str(name).lower()
    if key not in _ACTIVATION_IDS:
        raise ValueError(
            f"unsupported activation '{name}'. choose one of: "
            f"{sorted(set(_ACTIVATION_IDS))}"
        )
    return _ACTIVATION_IDS[key]


# --- FP8 dynamic quant constants ----------------------------------------

_FP8_E4M3_MAX = 448.0  # max representable in FP8 E4M3


# --- Stream-safe in-place dynamic FP8 quant -------------------------------
# These wrap vLLM's C ops when present so the quant runs without any torch
# allocation (a precondition for stream overlap with the route kernel and
# for CUDA-graph capture). On hosts without vLLM the pure-torch fallback
# is used — correct, but allocates and so doesn't compose with overlap.


def _has_vllm_per_tensor_quant_op() -> bool:
    return hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "dynamic_scaled_fp8_quant"
    )


def _has_vllm_per_token_quant_op() -> bool:
    return hasattr(torch.ops, "_C") and hasattr(
        torch.ops._C, "dynamic_per_token_scaled_fp8_quant"
    )


def _quant_inplace(x_bf16, x_fp8_out, x_scale_out, per_act_token: bool):
    """In-place dynamic FP8 quantization.

    Writes into ``x_fp8_out`` (``[M, K]`` FP8) and ``x_scale_out``
    (``[1]`` for per-tensor, ``[M]`` for per-token). Both buffers must
    be pre-allocated by the caller — typically from ``_QuantPool``.
    """
    if per_act_token:
        if _has_vllm_per_token_quant_op():
            # vLLM's per-token quant expects the scale tensor as [M, 1].
            scale_2d = x_scale_out.view(-1, 1)
            torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                x_fp8_out, x_bf16, scale_2d, None,
            )
        else:
            amax = x_bf16.float().abs().amax(dim=-1).clamp(min=1e-12)
            x_scale_out.copy_(amax / _FP8_E4M3_MAX)
            x_fp8_out.copy_(
                (x_bf16.float() / x_scale_out.view(-1, 1))
                .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )
    else:
        if _has_vllm_per_tensor_quant_op():
            torch.ops._C.dynamic_scaled_fp8_quant(x_fp8_out, x_bf16, x_scale_out)
        else:
            amax = x_bf16.float().abs().max().clamp(min=1e-12)
            x_scale_out.copy_((amax / _FP8_E4M3_MAX).reshape(1))
            x_fp8_out.copy_(
                (x_bf16.float() / x_scale_out)
                .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )


# ============================================================
# Unified launch entry point
# ============================================================


def launch(
    hidden_states: torch.Tensor,  # [M, K] BF16 input activations
    w1: torch.Tensor,  # [E, 2N, K] FP8 gate+up weights
    w2: torch.Tensor,  # [E, K, N] FP8 down-projection weights
    topk_weights: torch.Tensor,  # [M, top_k] FP32 routing weights
    topk_ids: torch.Tensor,  # [M, top_k] int32 expert indices
    w1_scale: torch.Tensor,  # [E]/[E,1] for non-block; [E, 2N/bn, K/bk] for block
    w2_scale: torch.Tensor,  # [E]/[E,1] for non-block; [E, K/bn, N/bk] for block
    E: int,
    N: int,
    K: int,
    global_num_experts: int = -1,
    *,
    config: dict,
    sitl_max_pairs: int = 24,
    overlap_min_m: int = 8192,
    activation: str = "silu",
    block_shape=None,
    per_act_token: bool = False,
) -> torch.Tensor:
    """Unified entry point for fast-infer MoE forward pass.

    Performs the complete fused MoE pipeline:
        1. Token-expert routing (SITL for decode, moe_align for prefill)
        2. Activation quantization (dynamic FP8: per-tensor or per-token)
        3. Fused kernel (GEMM1 + activation + requant + GEMM2)
        4. Workspace reduce (only if use_ws=True in config)

    The caller passes the tile configuration in via ``config`` and the
    SITL / overlap thresholds via ``sitl_max_pairs`` / ``overlap_min_m``.
    The kernel does no per-shape lookup itself: that's the op layer's
    job. See ``fast_infer.ops.fast_fp8_moe.kernel_configs``.


    Internally dispatches to one of two paths, both using the same
    pools (``_quant_pool``, ``_route_pool``, ``_out_pool``, ``_ws_pool``,
    ``_sitl_router``) so per-call torch allocations are zero after warmup:

      A. SITL decode (any quant combo): one fused kernel parallelizes
         routing, dynamic FP8 quant, and output zeroing across CTAs.
         Per-tensor activation uses a 3-CTA grid (1 router + 1 tensor-wide
         quant + 1 zero); per-token activation uses an ``(M + 2)``-CTA
         grid (1 router + M per-row quants + 1 zero). PDL handoff to the
         main kernel.
      B. Prefill (M > BLOCK_M, any quant combo): moe_align + dynamic FP8
         quant with optional stream overlap (gated by ``OVERLAP_MIN_M``).
         Per-token quant uses vLLM's ``dynamic_per_token_scaled_fp8_quant``
         when available, otherwise a torch fallback.

    Block-vs-non-block weights is independent of these branches — the W
    scale tensor and the kernel's ``BLOCK_FP8`` flag are plumbed through
    both paths identically.

    Supported quant combos (independent axes):
      * ``per_act_token=False, block_shape=None`` — per-tensor X, per-expert-scalar W
      * ``per_act_token=True,  block_shape=None`` — per-token  X, per-expert-scalar W
      * ``per_act_token=False, block_shape=(bn, bk)`` — per-tensor X, per-block W
      * ``per_act_token=True,  block_shape=(bn, bk)`` — per-token  X, per-block W

    Block scheme requires ``bn == bk`` (typically 128); the kernel tile is
    forced to ``BLOCK_N == BLOCK_K == bn`` so one tile maps 1:1 to one
    weight-scale block.

    Activations (``activation=``): ``"silu"`` / ``"gelu"`` / ``"relu"``.

    Returns: [M, K] BF16 output tensor.
    """
    act_id = _resolve_activation(activation)

    # ── Shape validation ──
    assert hidden_states.dim() == 2, f"hidden_states must be [M, K], got {hidden_states.shape}"
    assert w1.dim() == 3, f"w1 must be [E, 2N, K], got {w1.shape}"
    assert w2.dim() == 3, f"w2 must be [E, K, N], got {w2.shape}"
    assert w1.dtype == torch.float8_e4m3fn, f"w1 must be FP8, got {w1.dtype}"
    assert w2.dtype == torch.float8_e4m3fn, f"w2 must be FP8, got {w2.dtype}"
    assert hidden_states.shape[1] == K, f"hidden_states K={hidden_states.shape[1]} != {K}"
    assert w1.shape[0] == E, f"w1 experts={w1.shape[0]} != E={E}"
    assert w2.shape[0] == E, f"w2 experts={w2.shape[0]} != E={E}"
    assert w1.shape[1] == 2 * N, f"w1 dim1={w1.shape[1]} != 2N={2*N}"
    assert w1.shape[2] == K, f"w1 dim2={w1.shape[2]} != K={K}"
    assert w2.shape[1] == K, f"w2 dim1={w2.shape[1]} != K={K}"
    assert w2.shape[2] == N, f"w2 dim2={w2.shape[2]} != N={N}"
    assert topk_ids.shape[0] == hidden_states.shape[0], "topk_ids M mismatch"
    assert topk_weights.shape == topk_ids.shape, "topk_weights shape != topk_ids shape"
    assert hidden_states.shape[0] >= 1, "M (number of tokens) must be ≥ 1"

    # ── Dtype + device validation ──
    assert hidden_states.dtype == torch.bfloat16, (
        f"hidden_states must be bfloat16, got {hidden_states.dtype}"
    )
    assert topk_ids.dtype in (torch.int32, torch.int64), (
        f"topk_ids must be int32 or int64, got {topk_ids.dtype}"
    )
    # All compute tensors must live on the same CUDA device. (We don't check
    # topk_weights — it's small and we accept any FP type, copying to FP32.)
    dev = hidden_states.device
    assert dev.type == "cuda", f"hidden_states must be on CUDA, got device={dev}"
    for t_name, t in (("w1", w1), ("w2", w2), ("topk_ids", topk_ids),
                      ("topk_weights", topk_weights),
                      ("w1_scale", w1_scale), ("w2_scale", w2_scale)):
        assert t.device == dev, (
            f"{t_name} on device {t.device}, but hidden_states is on {dev}"
        )
    # Scale dtype — kernel does raw tl.load, so wrong dtype = garbage.
    assert w1_scale.dtype == torch.float32, f"w1_scale must be float32, got {w1_scale.dtype}"
    assert w2_scale.dtype == torch.float32, f"w2_scale must be float32, got {w2_scale.dtype}"

    # ── Weight-scale layout validation (non-block path) ──
    # The kernel does ``tl.load(W{1,2}_scale_ptr + expert)`` with
    # ``expert`` in ``[0, E)``. Anything smaller than [E] silently
    # reads OOB. Allow ([E,] / [E, 1]) and reject scalar-broadcasts.
    if block_shape is None:
        assert w1_scale.numel() == E, (
            f"non-block mode: w1_scale must have {E} elements "
            f"(per-expert scalar). Got numel={w1_scale.numel()}, "
            f"shape={tuple(w1_scale.shape)}. If you have a single "
            f"per-tensor scale, expand it to [E] before calling launch()."
        )
        assert w2_scale.numel() == E, (
            f"non-block mode: w2_scale must have {E} elements "
            f"(per-expert scalar). Got numel={w2_scale.numel()}, "
            f"shape={tuple(w2_scale.shape)}."
        )

    M = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    device = hidden_states.device
    gne = E if global_num_experts < 0 else global_num_experts

    _ensure_triton_allocator()

    cfg = config

    # ── Block-mode validation + tile override ──
    bs_for_kernel = None
    if block_shape is not None:
        bn, bk = int(block_shape[0]), int(block_shape[1])
        if bn <= 0 or bk <= 0:
            raise ValueError(f"block_shape entries must be positive; got ({bn}, {bk})")
        if bn != bk:
            raise ValueError(
                f"block_shape must be square (bn == bk); got ({bn}, {bk})"
            )
        if (2 * N) % bn != 0 or K % bk != 0:
            raise ValueError(
                f"block_shape {block_shape} does not divide w1 (2N={2 * N}, K={K})"
            )
        if K % bn != 0 or N % bk != 0:
            raise ValueError(
                f"block_shape {block_shape} does not divide w2 (K={K}, N={N})"
            )
        expected_w1 = (E, (2 * N) // bn, K // bk)
        expected_w2 = (E, K // bn, N // bk)
        if tuple(w1_scale.shape) != expected_w1:
            raise ValueError(
                f"block-FP8 w1_scale must be {expected_w1}, got {tuple(w1_scale.shape)}"
            )
        if tuple(w2_scale.shape) != expected_w2:
            raise ValueError(
                f"block-FP8 w2_scale must be {expected_w2}, got {tuple(w2_scale.shape)}"
            )
        # The kernel uses one ``(BLOCK_N, BLOCK_K)`` tile shape for BOTH
        # GEMMs, but the two GEMMs map block_shape's two axes opposite
        # ways:
        #   GEMM1 (X[M,K] @ W1[2N,K]):  BLOCK_N = bn, BLOCK_K = bk
        #   GEMM2 (inter[M,N] @ W2[K,N]): BLOCK_N = bk, BLOCK_K = bn
        # That's only consistent when bn == bk (enforced above), so we
        # set both to the same value here. Spelled with both names for
        # readability — they're numerically identical post-check.
        cfg = dict(cfg)
        # BLOCK_N can be ≤ bn, as long as bn is divisible by BLOCK_N.
        # Sub-blocked compute (BLOCK_N < bn) shares the per-bn weight scale
        # across (bn // BLOCK_N) adjacent compute tiles. Increases N-dim
        # parallelism at small M without changing weight scale layout.
        # (Unchanged numerics — same scale applied to every element.)
        wanted_bn = int(cfg.get("BLOCK_N", bn))
        if wanted_bn > bn or bn % wanted_bn != 0 or N % wanted_bn != 0:
            raise ValueError(
                f"BLOCK_N={wanted_bn} invalid for block_shape={block_shape}, "
                f"N={N}: must satisfy 0 < BLOCK_N <= bn AND bn % BLOCK_N == 0 "
                f"AND N % BLOCK_N == 0."
            )
        cfg["BLOCK_N"] = wanted_bn
        # Same for BLOCK_K: ≤ bk, bk divisible by BLOCK_K, K divisible by BLOCK_K.
        wanted_bk = int(cfg.get("BLOCK_K", bk))
        if wanted_bk > bk or bk % wanted_bk != 0 or K % wanted_bk != 0:
            raise ValueError(
                f"BLOCK_K={wanted_bk} invalid for block_shape={block_shape}, "
                f"K={K}: must satisfy 0 < BLOCK_K <= bk AND bk % BLOCK_K == 0 "
                f"AND K % BLOCK_K == 0."
            )
        cfg["BLOCK_K"] = wanted_bk
        # split_k2 must divide NUM_K_OUT_BLOCKS = K // BLOCK_K.
        sk2 = int(cfg.get("split_k2", 1))
        if sk2 > 1 and (K // wanted_bk) % sk2 != 0:
            raise ValueError(
                f"split_k2={sk2} does not divide K // BLOCK_K = {K // wanted_bk}."
            )
        bs_for_kernel = (bn, bk)

    # ── Path selection ──
    use_sitl = M <= cfg["BLOCK_M"] and M * top_k <= sitl_max_pairs
    # The fused route+quant+zero kernel handles BOTH per-tensor (3-CTA grid)
    # and per-token (M+2-CTA grid) activation quant. Block-vs-non-block W
    # is independent — the fused kernel doesn't touch W scales.
    use_fused_rqz = use_sitl

    # ── Stream init ──
    global _s_route, _s_quant
    if _s_route is None:
        _s_route = torch.cuda.Stream()
        _s_quant = torch.cuda.Stream()

    NUM_N = N // cfg["BLOCK_N"]
    nsms = _num_sms()

    # ── Buffer allocation ──
    x_fp8, x_scale_buf = _quant_pool.get(M, K, device, per_token=per_act_token)
    # Always allocate the output buffer up-front (pool-managed, no per-call
    # alloc). The atomic path uses it as the kernel target; the workspace
    # path uses it only as the reduce target later. Pre-allocating in both
    # cases also gives the fused route+quant+zero kernel a typed (BF16)
    # output pointer even when its zero-loop is disabled (n_out_arg=0).
    output = _out_pool.get(M, K, device)
    # Tracks whether the output is already zeroed by the time we launch the
    # main kernel (so the post-route bookkeeping below knows to skip it).
    output_zeroed = False

    # ── Branch A: Fused route + quant + zero (SITL, any quant combo) ──
    if use_fused_rqz:
        if not cfg["use_ws"]:
            n_out_arg = M * K
            output_zeroed = True
        else:
            # Workspace path: kernel target is `ws`, not `output`. Skip
            # the fused kernel's zero loop by setting N_out=0 (the loop
            # body never executes). We still pass the (already-allocated)
            # BF16 output pointer so the kernel's pointer typing is right.
            n_out_arg = 0
        out_ptr_arg = output

        # Grid: per-tensor → 3 CTAs, per-token → M+2 CTAs (1 router + M row-quant + 1 zero).
        grid_size = (M + 2) if per_act_token else 3

        _sitl_router._ensure(M * top_k, gne, cfg["BLOCK_M"], device)
        _fused_route_quant_kernel[(grid_size,)](
            topk_ids.flatten(),
            _sitl_router.sorted_ids,
            _sitl_router.expert_ids,
            _sitl_router.expert_map,
            _sitl_router.block_offsets,
            _sitl_router.num_tokens_pp,
            M * top_k,
            hidden_states,
            x_fp8,
            x_scale_buf,
            M * K,
            out_ptr_arg,
            n_out_arg,
            M,
            K,
            BLOCK_M=cfg["BLOCK_M"],
            QUANT_BLOCK=4096,
            ZERO_BLOCK=2048,
            PER_ACT_TOKEN_QUANT=per_act_token,
            num_warps=1,
        )
        sid = _sitl_router.sorted_ids
        eid = _sitl_router.expert_ids
        ntp = _sitl_router.num_tokens_pp
        use_pdl = True  # main kernel preamble overlaps fused-kernel tail

    # ── Branch C: Prefill (moe_align + any quant), optional stream overlap ──
    else:
        from vllm import _custom_ops as _ops

        max_pairs = M * top_k + gne * (cfg["BLOCK_M"] - 1)
        max_blocks = (max_pairs + cfg["BLOCK_M"] - 1) // cfg["BLOCK_M"]
        sid, eid, ntp = _route_pool.get(max_pairs, max_blocks, gne, device)

        use_overlap = M >= overlap_min_m
        if use_overlap:
            _s_route.wait_stream(torch.cuda.current_stream())
            _s_quant.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(_s_route):
                _ops.moe_align_block_size(
                    topk_ids, gne, cfg["BLOCK_M"], sid, eid, ntp,
                )
                if not cfg["use_ws"]:
                    output.zero_()  # piggy-back on _s_route
                    output_zeroed = True

            with torch.cuda.stream(_s_quant):
                _quant_inplace(
                    hidden_states, x_fp8, x_scale_buf,
                    per_act_token=per_act_token,
                )

            torch.cuda.current_stream().wait_stream(_s_route)
            torch.cuda.current_stream().wait_stream(_s_quant)
        else:
            _ops.moe_align_block_size(topk_ids, gne, cfg["BLOCK_M"], sid, eid, ntp)
            _quant_inplace(
                hidden_states, x_fp8, x_scale_buf,
                per_act_token=per_act_token,
            )
            if not cfg["use_ws"]:
                # Existing prefill convention: zero output on _s_route after
                # route+quant so the GPU scheduler can overlap with the main
                # kernel preamble (no synchronous pause).
                _s_route.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(_s_route):
                    output.zero_()
                torch.cuda.current_stream().wait_stream(_s_route)
                output_zeroed = True

        use_pdl = False

    # ── Coerce ntp to a [1] CUDA tensor ──
    ntp = ntp if ntp.is_cuda else ntp.to(device)
    if ntp.dim() == 0:
        ntp = ntp.unsqueeze(0)
    tw = topk_weights.flatten().float()

    # ── Workspace reduce target / final output ──
    if cfg["use_ws"]:
        ws = _ws_pool.get(NUM_N, M, K, device)  # auto-zeroed
        target, t_om, t_ok, t_ws = ws, 0, 0, M * K
    else:
        if not output_zeroed:
            output.zero_()
        target, t_om, t_ok, t_ws = (
            output,
            output.stride(0),
            output.stride(1),
            0,
        )

    # ── Scale strides for the kernel ──
    if per_act_token:
        # x_scale_buf is the [M] slice from _quant_pool's per-token buffer.
        stride_xs_m = x_scale_buf.stride(0)
    else:
        stride_xs_m = 0

    if bs_for_kernel is not None:
        stride_w1s_e = w1_scale.stride(0)
        stride_w1s_n = w1_scale.stride(1)
        stride_w1s_k = w1_scale.stride(2)
        stride_w2s_e = w2_scale.stride(0)
        stride_w2s_k = w2_scale.stride(1)
        stride_w2s_n = w2_scale.stride(2)
        # N_GROUPS is in WEIGHT-SCALE-block units (= N // bn), which is
        # the offset to the up-half of W1's scale tensor. When compute
        # BLOCK_N < bn, multiple compute tiles index the same scale
        # block; the kernel's `n_scale_idx = pid_n // (bn // BLOCK_N)`
        # maps compute-tile pid_n to the right scale-block.
        n_groups = N // bs_for_kernel[0]  # bs_for_kernel = (bn, bk)
        w_block_n = bs_for_kernel[0]
        w_block_k = bs_for_kernel[1]
        w1_scale_arg = w1_scale
        w2_scale_arg = w2_scale
    else:
        stride_w1s_e = 0
        stride_w1s_n = 0
        stride_w1s_k = 0
        stride_w2s_e = 0
        stride_w2s_k = 0
        stride_w2s_n = 0
        n_groups = 0
        w_block_n = 0
        w_block_k = 0
        w1_scale_arg = w1_scale.flatten() if w1_scale.dim() > 1 else w1_scale
        w2_scale_arg = w2_scale.flatten() if w2_scale.dim() > 1 else w2_scale

    # ── Main kernel ──
    fast_infer_moe_unified_kernel[(nsms,)](
        x_fp8,
        w1,
        w2,
        target,
        x_scale_buf,
        w1_scale_arg,
        w2_scale_arg,
        tw,
        sid,
        eid,
        ntp,
        M,
        K,
        N,
        x_fp8.stride(0),
        x_fp8.stride(1),
        w1.stride(0),
        w1.stride(1),
        w1.stride(2),
        w2.stride(0),
        w2.stride(1),
        w2.stride(2),
        t_om,
        t_ok,
        t_ws,
        NUM_SMS=nsms,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"],
        GROUP_M=cfg["GROUP_M"],
        TopK=top_k,
        NUM_N_BLOCKS=NUM_N,
        NUM_K_IN_BLOCKS=K // cfg["BLOCK_K"],
        NUM_K_OUT_BLOCKS=K // cfg["BLOCK_K"],
        USE_BLOCK_PTR=cfg["use_block_ptr"],
        USE_DYNAMIC_TMA=cfg["use_dynamic_tma"],
        USE_WORKSPACE=cfg["use_ws"],
        SPLIT_K2=cfg["split_k2"],
        USE_PDL=use_pdl,
        ACTIVATION=act_id,
        PER_ACT_TOKEN=per_act_token,
        BLOCK_FP8=(bs_for_kernel is not None),
        stride_xs_m=stride_xs_m,
        stride_xs_k=0,
        stride_w1s_e=stride_w1s_e,
        stride_w1s_n=stride_w1s_n,
        stride_w1s_k=stride_w1s_k,
        stride_w2s_e=stride_w2s_e,
        stride_w2s_k=stride_w2s_k,
        stride_w2s_n=stride_w2s_n,
        N_GROUPS=n_groups,
        W_BLOCK_N=w_block_n,
        W_BLOCK_K=w_block_k,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        launch_pdl=use_pdl,
    )

    # ── Reduce if workspace ──
    if cfg["use_ws"]:
        _reduce_kernel[(M, triton.cdiv(K, 256))](
            ws,
            output,
            M,
            K,
            M * K,
            TOTAL_BLOCKS=NUM_N,
            BLOCK_K=256,
        )

    return output
