// include/xolotl/models/qwen4exp/kernels/qsa_dec_attn.hpp - decode attention over the selected cells for the rows of a verify or
// batch window.
//
// FP16 and NVFP4 pools, and INT8 pools of a 12-head KV group, keep the arithmetic of qsa_decode_attn_batch bit for
// bit: one block per (64-cell chunk, KV head, query) stages K and V in shared memory with asynchronous copies and
// reads the query heads into registers.
//
// INT8 pools of an 8-head KV group run on tensor cores (fp16 operands, fp32 accumulation, not qsa_decode_attn_batch's
// bits): a row's selection splits into 128-entry spans, each one chunk of the merge, and a block takes the rows of one
// sequence that select their whole prefix together, sharing the staged tiles. A row's result depends only on the
// row, so it is the same bits at any window width and beside any other rows.
//
// The merge walks only the chunks the query's width reaches and can apply the sigmoid gate with
// native_qsa_gate_apply's arithmetic.
#pragma once

#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace xolotl::kernels {

/// Supports FP16, INT8 and NVFP4 pools. Use qsa_decode_attn_batch for hybrid pools.
bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s);

/// qsa_decode_attn_batch's contract and scratch (qsa_decode_attn_scratch_floats(cap, s) floats per query).
/// K and V pool bases must be 16-byte aligned for the asynchronous row copies.
/// q_full / attn_gated non-null: also attn_gated = attn * sigmoid(gate half of q_full) per head.
/// xq non-null (with the gated rows): the merge also writes the gated rows' q8_1 blocks (native_quantize_q8_1's).
/// merge_after non-null: a cudaEvent_t the merge also waits for (the gate half of q_full written on another stream).
/// rotate_out: the pools hold rotated K/V (nvfp4), so the merge turns each head's output back by the
/// normalized 256-point Hadamard before the gate (the gate is a function of the un-rotated value).
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                  const float* q_full = nullptr, float* attn_gated = nullptr, void* xq = nullptr,
                  void* merge_after = nullptr, bool rotate_out = false);

}  // namespace xolotl::kernels
