// include/xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp - the prompt path's QSA attention on tensor cores.
//
// `qsa_decode_attn_batch` serves a prompt one query at a time with the decode kernel: FP32 dot products with a warp
// reduction per head and cell, 64-cell chunks whose partial sums go through global scratch to a second (merge)
// kernel. At long context that is a large share of the prompt, and it is limited by
// instruction issue, not memory.
//
// This kernel keeps the same per-query selection (no masking, no union) and reads the same pools, but:
//   * one block per (query, KV head) walks all its selected cells in chunks of 32 with an online softmax: no
//     split-K scratch and no merge kernel;
//   * q.k and p.v are m16n8k16 FP16 MMAs with FP32 accumulation over the 12 query heads of the KV head (+4 pad rows);
//   * the stored values enter exactly: int8 codes are exact in FP16 and their per-64 scales are applied in FP32
//     (to the q.k partial of each 64-dim group, and folded into p for p.v); FP16 KV is used as is;
//   * K8V4 and NVFP4: q and p are split into FP16 hi + lo parts (two MMAs each), so they keep ~22 bits: the
//     result differs from the FP32 kernel by summation order and the exp2 rounding, not by an FP16 cast.
//   * int8 and fp16 KV: one FP16 MMA with FP32 accumulation (q and p rounded to FP16; int8's V scale folded into the
//     FP16 B operand, fp16 K and V used as stored). Each warp owns whole 16-cell tiles with its own online softmax and
//     the four are merged once at the end, so there are no block syncs in the cell loop.
// Not bitwise equal to `qsa_decode_attn_batch`; `qsa_prompt_attn_parity` bounds the difference and the prompt
// quality gate (needles, teacher-forced top-1) checks it end to end. K8V4 values use Q4_0 blocks;
// NVFP4 uses its own E2M1 codes and E4M3 scales in the packed block layout.
#pragma once

#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace xolotl::kernels {

/// Same arguments and output as `qsa_decode_attn_batch` minus the scratch. Returns false (nothing launched) when the
/// geometry is not 24 heads / 2 KV heads / 256: the caller then uses the old kernel.
bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);

/// `qsa_prompt_attn_batch` followed by the prompt path's output gate in one kernel: out16 = FP16 bits of
/// attn * sigmoid(gate), the gate being the second half of each head's 2 x head_dim row in q_full (the same
/// expression as the separate gate, so the same bits). INT8 and FP16 KV, and NVFP4: for NVFP4 `q` is UNROTATED and
/// the kernel rotates q in its prologue and the output back in its epilogue right before the gate - the same
/// FWHT-256 the caller would run, so the bits match the unfused rotate / attention / rotate / gate sequence.
/// Returns false (nothing launched) for the other KV forms or shapes, and the caller then runs the steps itself.
bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream);

/// Query-tile block-union attention (16 query heads over 2 KV heads, INT8 or FP16 KV; adapted from NInfer's
/// block_union, qsa_prompt_union.cu): eight adjacent queries of the call share one CTA per KV head that walks the union
/// of their selections once. `q_full` non-null: the gated FP16 output into out16 (as qsa_prompt_attn_gated);
/// null: FP32 rows into attn. `scratch` holds the unions (qsa_prompt_union_scratch_bytes). A query's bits depend on
/// the other queries of its tile (call index / 8). A tile whose union is too wide takes split-D per query.
/// `q_codes` non-null (gated only): the epilogue also writes the rows' int8 image for an i8_gemm product
/// (prefill/i8_rows.cuh: codes [n_q][n_head * 256], scales [n_q]), the bits of i8::quantize over out16.
/// False (nothing usable launched) for another geometry or KV form.
uint64_t qsa_prompt_union_scratch_bytes(int64_t n_q);
bool qsa_prompt_attn_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const float* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes = nullptr,
                           float* q_scales = nullptr);

/// The same with BF16 query rows and q_full (the gate halves), gated: out16 and the int8 rows as above; the union scratch
/// holds the tiles (qsa_prompt_union_scratch_bytes).
bool qsa_prompt_attn_union_bf16(const uint16_t* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, const uint16_t* q_full, uint16_t* out16, int64_t n_q,
                                void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes = nullptr,
                                float* q_scales = nullptr);

/// Whether the direct-decode NVFP4 BF16 gated union kernel can launch on the active CUDA device.
bool qsa_prompt_union_nvfp4_ready();

/// Loads this file's kernels now (their first launch otherwise loads them, milliseconds, inside the first prompt).
void qsa_prompt_union_warm();
}  // namespace xolotl::kernels
