// include/xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp - the per-token work of a QSA decode layer between its projections, for
// the T rows of a window in one launch each, with the arithmetic of the separate kernels bit for bit:
//
//   qsa_dec_kv_post   K: RMS norm + RoPE (native_qsa_rms_norm_weighted, native_rope_apply); K and V of every row into
//                     the INT8 cache and its host copy (kv_append_q8_step); the indexer tail snapshot, then the rows'
//                     indexer keys in order (native_qsa_indexer_append)
//   qsa_dec_q_post    the query heads out of q_full with norm + RoPE, the indexer query heads with norm + RoPE
//   qsa_dec_idx_post  the indexer query heads and the indexer snapshot + appends (both posts' part 2) in one launch
//
// INT8 K/V without rotation, or resident FP16 K/V in a batch window. Resident NVFP4 K/V
// also runs in a batch window: the 4-bit pools come from each row's slot in the segment table, not the launch args.
#pragma once

#include "xolotl/models/qwen4exp/kernels/kv_stream.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cstdint>

namespace xolotl::kernels {

struct QsaDecKvPost {
    float* kcur = nullptr;              ///< [n][n_head_kv][head_dim], normed and rotated in place
    const float* vcur = nullptr;        ///< [n][n_head_kv][head_dim]
    const int32_t* pos_k = nullptr;     ///< [n][pos_stride] rotary positions of the K rows
    int pos_stride = 0;                 ///< 0: n_head_kv
    const float* k_norm = nullptr;      ///< [head_dim]
    const int32_t* steps = nullptr;     ///< [n][kStepCount]: each row's cell at kStepPos
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    /// NVFP4 K/V: non-null switches the append from INT8 to packed NVFP4 after the rotation, in the
    /// same launch. Mode 0 only (the streaming copy keeps the per-token path).
    uint8_t *k_q4 = nullptr, *v_q4 = nullptr;
    bool kv_fp4 = false;                ///< when k_q4/v_q4 are non-null: NVFP4 (E2M1 + E4M3/16)
    uint8_t *k_q80 = nullptr, *v_q51 = nullptr;     ///< K8V5 (`--kv k8v5`): rotated Q8_0 K + rotated Q5_1 V
    uint16_t *k_pool = nullptr, *v_pool = nullptr;  ///< FP16 pools when k_q is null (a resident FP16 batch window)
    const int32_t* page_table = nullptr;
    KvHostPools host;                   ///< the host copy, when the cache streams
    const float* idx_raw = nullptr;     ///< [n][idx_dim] raw indexer keys; null: no indexer (a dense layer)
    const float* idx_k_norm = nullptr;  ///< [idx_dim]
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    float* tail_snap = nullptr;         ///< non-null: the tail ((idx_block - 1) * idx_dim) copied here first
    int max_cells = 0;
    int pooled_stride = 0;              ///< floats from a pooled row to the next
    float eps = 1e-6f;
    int part = 0;                       ///< 0: K/V rows and indexer; 1: K/V rows only; 2: indexer only
};

struct QsaDecQPost {
    const float* q_full = nullptr;      ///< [n][n_head][2 * head_dim]: query, gate
    float* qcur = nullptr;              ///< [n][n_head][head_dim]
    const int32_t* pos_q = nullptr;     ///< [n][n_head]
    const float* q_norm = nullptr;      ///< [head_dim]
    float* q_idx = nullptr;             ///< [n][idx_n_head][idx_dim], normed and rotated in place; null: none
    const int32_t* pos_i = nullptr;     ///< [n][idx_n_head]
    const float* idx_q_norm = nullptr;  ///< [idx_dim]
    float eps = 1e-6f;
    /// Rotate the attention query after its RoPE, for an NVFP4 cache whose keys are stored rotated
    bool rot = false;
    /// 0: the query and indexer query heads; 1: only the query heads; 2: only the indexer query heads (the same bits)
    int part = 0;
};

bool qsa_dec_fused_supported(const QsaShapes& s);
void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream);
void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream);
/// The indexer halves of both (part 2 of each) in one launch, the same bits: the indexer query heads of q, then the tail
/// snapshot and the indexer appends of k. Launched programmatically inside a PdlScope (pdl.hpp).
void qsa_dec_idx_post(const QsaDecKvPost& k, const QsaDecQPost& q, int n, const QsaShapes& s, const RopeScaling& scaling,
                      void* stream);

}  // namespace xolotl::kernels
