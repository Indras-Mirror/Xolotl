#include "run.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_stream.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_select.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include "xolotl/prefill/i8_gemm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
#include <string>

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::Chunk::qsa(const core::LayerView& v) {
    // ======================= QSA =======================
    const core::QsaState& st = ss.qsa_states[qsa_index];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    // the indexer's products read the int8 copies the first product's plane holds, or are BF16 matrices of their own
    const bool idx_i8 = wiq->i8 != nullptr && wik->i8 != nullptr;
    auto indexer_bf16 = [&]() {
        return bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err) &&
               bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err);
    };
    if (m.qsa_bf16) {
        // q_full, K and V leave the product as BF16 rows; the indexer's two products reuse the plane the first one
        // filled (a native first product fills none: they round the FP16 rows themselves) and stay FP32 (their rows
        // are small)
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_q.weight", wq, m.Qfb}, {"attn_k.weight", wk, m.Kb},
                                                                  {"attn_v.weight", wv, m.Vb}}, err, i8::Epilogue::StoreBF16,
                        m.mixed_bf) ||
            !(idx_i8 ? dense_proj(m.gemm, false, v, g.native_dense ? m.mixed_h : nullptr, T, {{"indexer.q_proj.weight", wiq, m.q_idx},
                                                                 {"indexer.k_proj.weight", wik, m.idx_raw}}, err, i8::Epilogue::Store, nullptr)
                     : indexer_bf16()))
            return false;
        norm_rope(m.Kb, 512, 256, m.Kb, 512, 256, (const float*) wkn->data, T, 2, 256, EPS, p0,
                  xolotl::kernels::rope_scaling(), m.cs);
    } else {
        if (idx_i8 && !g.native_dense) {
            if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                            {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                             {"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                            i8::Epilogue::Store, m.mixed_bf))
                return false;
        } else if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                               {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc}}, err,
                               i8::Epilogue::Store, m.mixed_bf) ||
                   !(idx_i8 ? dense_proj(m.gemm, false, v, m.mixed_h, T, {{"indexer.q_proj.weight", wiq, m.q_idx},
                                                                          {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                                                                        i8::Epilogue::Store, nullptr)
                            : indexer_bf16())) {
            return false;
        }
        norm_rope(m.Kc, 512, 256, m.Kc, 512, 256, (const float*) wkn->data, T, 2, 256, EPS, p0,
                  xolotl::kernels::rope_scaling(), m.cs);
    }
    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
    const bool staged = st.kv_mode == 1;
    if (staged) {
        xolotl::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                            core::qsa_kv_format(st),
                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
    }
    const xolotl::kernels::KvHostPools* host_w = &st.host;
    if (m.qsa_bf16) {   // the default int8 / FP16 KV or NVFP4
        if (st.kv_fp4)
            xolotl::kernels::kv_append_fp4_bf16(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kb, m.Vb, s, m.cs,
                                                host_w, staged ? &m.stage : nullptr);
        else
            kv_append(m.Kb, m.Vb, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &m.stage : nullptr);
    } else if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
        xolotl::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
        const xolotl::kernels::KvHostPools hk = xolotl::kernels::kv_hybrid_k_host(st.host);
        const xolotl::kernels::KvHostPools hv = xolotl::kernels::kv_hybrid_v_host(st.host);
        const xolotl::kernels::KvHostPools sk = staged ? xolotl::kernels::kv_hybrid_k_host(m.stage)
                                                       : xolotl::kernels::KvHostPools{};
        const xolotl::kernels::KvHostPools sv = staged ? xolotl::kernels::kv_hybrid_v_host(m.stage)
                                                       : xolotl::kernels::KvHostPools{};
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, st.host.present() ? &hk : nullptr,
                  staged ? &sk : nullptr);
        xolotl::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                      st.host.present() ? &hv : nullptr, staged ? &sv : nullptr);
    } else {
        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
            xolotl::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
            xolotl::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
        }
        if (st.kv_k8v5)
            xolotl::kernels::kv_append_k8v5(st.k_q80, st.v_q51, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                            st.host.k_q80, st.host.v_q51,
                                            staged ? m.stage.k_q80 : nullptr, staged ? m.stage.v_q51 : nullptr);
        else if (st.kv_q4)
            xolotl::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                          host_w, staged ? &m.stage : nullptr, st.kv_fp4);
        else
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &m.stage : nullptr);
    }
    // NVFP4 (kv_fp4 implies kv_rot) over the pools the gated kernel takes: the gated prompt attention rotates q
    // in its prologue and the output back in its epilogue and runs the gate itself, so q stays UNROTATED here.
    const bool fused = st.kv_fp4 && !st.kv_hybrid;
    // q from q_full's q halves, normed and rotated
    if (m.qsa_bf16)
        norm_rope(m.Qfb, NH * 512, 512, m.qb, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                  xolotl::kernels::rope_scaling(), m.cs);
    else
        norm_rope(m.Qf, NH * 512, 512, m.q, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                  xolotl::kernels::rope_scaling(), m.cs);
    // nothing reads m.q between here and the attention calls below (m.q_idx is a separate buffer)
    if (st.kv_rot && !fused) xolotl::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
    norm_rope(m.q_idx, IDXQ, IDXD, m.q_idx, IDXQ, IDXD, (const float*) wiqn->data, T, 4, IDXD, EPS, p0,
              xolotl::kernels::rope_scaling(), m.cs);
    // the indexer appends, token by token; then scores + selection for many queries at once:
    // a query reads completed blocks (final once completed) and `dead` for its own tail block
    const xolotl::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride, st.idx_block_pos};
    // the chunk's appends in three launches instead of one per token (the same end state:
    // the queries below read it only after the whole chunk is appended).
    try {
        xolotl::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                         EPS, ib, s, st.max_cells,
                                                         xolotl::kernels::rope_scaling(), m.cs);
    } catch (const std::exception& e) {
        // which state this ran on, so a call that names the wrong one says so: the layer, its QSA ordinal, the
        // session's layer range and cells, and the state's own cells.
        err = std::string("prefill indexer: layer ") + std::to_string(v.layer()) + " (state " +
              std::to_string(qsa_index) + " of session [" + std::to_string(ss.layer_lo) + ", " +
              std::to_string(ss.layer_hi) + ") cells " + std::to_string(ss.max_cells) + ", states " +
              std::to_string(ss.qsa_ord0) + " +" + std::to_string(ss.qsa_alloc) + ", state cells " +
              std::to_string(st.max_cells) + "): " + e.what();
        return false;
    }
    // A call whose last query has two_pass::kMinBlocks blocks or more takes the two-pass scores (qsa_two_pass.hpp):
    // qsa_block_topk returns the cells it returns from the 3xTF32 row.  Its scratch is m.attn, which the attention below
    // writes and nothing reads before; the key norms are this layer's and chunk's (the appends above are complete).
    // --exp qsa_select_3x=1 scores every call in 3xTF32; --exp qsa_two_pass_check=1 compares each two-pass call with
    // the 3xTF32 scores and ids of the same queries (the counts are logged at the prompt's end).
    namespace tp = xolotl::kernels::two_pass;
    static const bool tp_off = xolotl::core::exp_flag("qsa_select_3x", 0) != 0;
    static const bool tp_check = !tp_off && xolotl::core::exp_flag("qsa_two_pass_check", 0) != 0;
    const uint64_t tp_bytes = m.attn_bytes;
    const int64_t tp_nbid = (int64_t) m.steps_host[(size_t) ((T - 1) * xolotl::kernels::kStepCount +
                                                             xolotl::kernels::kStepNBid)];
    // the two-pass keys are prepared once, for a card where the BF16 scorer declines
    bool tp_ok = false, tp_tried = false;
    // The BF16 scorer's rows are as wide as the chunk's last query reaches, not as wide as the longest context the start
    // allows: the scores scratch (sel_batch rows of max_blocks) holds proportionally more queries a call, so a short
    // context scores and selects wide windows (full grids, few launches) where a long one keeps its rows.  Every
    // kernel takes the row stride as a parameter and writes only below the query's own block count: the ids do not change.
    int64_t sel_win = m.sel_batch, sel_stride = m.max_blocks;
    if (xolotl::kernels::qsa_block_scores_bf16_ready(s)) {
        const int64_t cols = std::min<int64_t>(m.max_blocks, (tp_nbid + 2 + 63) / 64 * 64);
        // a window's scores stay in the L2 between the scorer and the select (96 MB on the 5090)
        constexpr int64_t kWindowScoreBytes = 24ll << 20;
        const int64_t rows = std::min((m.sel_batch * m.max_blocks) / cols, kWindowScoreBytes / (cols * 4)) / 256 * 256;
        if (rows > m.sel_batch) {
            sel_win = std::min<int64_t>(rows, 4096);
            sel_stride = cols;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += sel_win) {
        const int64_t nb = std::min(sel_win, T - t0);
        const int32_t* steps0 = m.steps_dev + t0 * xolotl::kernels::kStepCount;
        // the grid reaches the batch's last query's n_bid (they rise with the position)
        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * xolotl::kernels::kStepCount +
                                                                xolotl::kernels::kStepNBid)] + 1;
        // the scores in BF16 MMA (NInfer's indexer scorer); a card without tensor cores keeps the FP32 scorers
        const bool bf_call = xolotl::kernels::qsa_block_scores_bf16(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                    steps0, nb, sel_stride, s, m.sel_scores, m.cs,
                                                                    active);
        if (!bf_call && !tp_tried) {
            tp_tried = true;
            tp_ok = !tp_off && IDXD == 128 && tp_nbid + 1 >= tp::kMinBlocks &&
                    xolotl::kernels::qsa_two_pass_keys(st.idx_pooled, st.idx_pooled_stride, tp_nbid, m.sel_batch, sel_stride, m.attn,
                                                       tp_bytes, m.cs);
        }
        const bool tp_call = !bf_call && tp_ok && active >= tp::kMinBlocks &&
                             xolotl::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                        steps0, nb, m.sel_batch, sel_stride, s,
                                                                        m.sel_scores, m.attn, tp_bytes, m.cs, active);
        // the scores on tensor cores (3xTF32: FP32-level, not bitwise)
        if (!bf_call && !tp_call && !xolotl::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                         steps0, nb, sel_stride, s, m.sel_scores,
                                                                         m.cs, active))
            xolotl::kernels::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                              sel_stride, s, m.sel_scores, m.cs, active);
        // the partitioned radix select (NInfer's) where m.attn is free (not the two-pass scores' scratch), at every
        // depth (the layout gives m.attn the room of its candidates); the same ids
        if (!(bf_call && xolotl::kernels::qsa_block_topk_part(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                                              m.sel_ids + t0 * m.cap, m.attn, tp_bytes, m.cs, active)))
            xolotl::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                            m.sel_ids + t0 * m.cap, m.cs, active);
        if (tp_call && tp_check) {
            // this stage's own buffers, on its own card (a layer split runs one Prefill per card), freed with m.owned
            if (m.tp_ref_sc == nullptr) {
                float* sc = nullptr;
                int32_t* ids = nullptr;
                const bool ok =
                    cudaMalloc((void**) &sc, (size_t) m.sel_batch * (size_t) m.max_blocks * sizeof(float)) == cudaSuccess &&
                    cudaMalloc((void**) &ids, (size_t) m.sel_batch * (size_t) m.cap * sizeof(int32_t)) == cudaSuccess;
                if (sc) m.owned.push_back(sc);
                if (ids) m.owned.push_back(ids);
                if (!ok) {
                    err = "qsa_two_pass_check: no room for its buffers";
                    return false;
                }
                m.tp_ref_sc = sc;
                m.tp_ref_ids = ids;
            }
            float* const ref_sc = m.tp_ref_sc;
            int32_t* const ref_ids = m.tp_ref_ids;
            if (!xolotl::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                                      m.max_blocks, s, ref_sc, m.cs, active)) {
                err = "qsa_two_pass_check: the tensor-core scorer did not run";
                return false;
            }
            xolotl::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
            if (!xolotl::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                     m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs)) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    xolotl::log::warn("xolotl prefill", "qsa_two_pass_check: %lld blocks are too many to check",
                                      (long long) m.max_blocks);
            }
        }
    }
    // debugging aid: XOLOTL_QSA_DUMP=path appends each chunk's selection (qsa layer, p0, T, cap, then T x cap ids) for a
    // comparison against another implementation's selected cells
    if (const char* dump = std::getenv("XOLOTL_QSA_DUMP")) {
        std::vector<int32_t> ids((size_t) (T * m.cap));
        cudaStreamSynchronize((cudaStream_t) m.cs);
        if (cudaMemcpy(ids.data(), m.sel_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            if (FILE* f = std::fopen(dump, "ab")) {
                const int64_t head[4] = {(int64_t) qsa_index, p0, (int64_t) T, (int64_t) m.cap};
                std::fwrite(head, sizeof head, 1, f);
                std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
                std::fclose(f);
            }
        }
    }
    xolotl::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                 : core::qsa_attn_pools(st);
    pools.kv_fp4 = st.kv_fp4;
    // the whole chunk on tensor cores, one block per (query, KV head), FP32-level
    // accuracy but not bitwise (qsa_prompt_attn.hpp). For a shape it does not take: the
    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
    // V dequantized from its q4_0 blocks to fp16 at gather)
    // INT8 / FP16 KV without the rotation, and NVFP4 (fused, where q arrives unrotated): the gate runs in the
    // attention kernel's epilogue
    // 16 query heads (Qwen4-35B-A3B, Qwen4-MoE): the block-union kernel, its unions in m.attn (free on the gated path)
    // the union path's epilogue also writes the o-projection's int8 activations into the bound plane
    void* plane = !g.native_dense ? m.gemm.i8_plane() : nullptr;
    if (m.qsa_bf16 && (!xolotl::kernels::qsa_prompt_attn_union_bf16(
                                               m.qb, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qfb, m.attn_h, T, m.attn,
                                               tp_bytes, m.cs, (int8_t*) plane,
                                               plane != nullptr ? i8::plane_scales(plane, T, ZV) : nullptr))) {
        err = "prefill: " + v.name("attn_output.weight") + ": the union attention did not run on the BF16 rows";
        return false;
    }
    const bool rows_i8 = (m.qsa_bf16 && plane != nullptr) || (!m.qsa_bf16 && !st.kv_rot && !st.kv_hybrid && plane != nullptr &&
                         xolotl::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs,
                                                                (int8_t*) plane, i8::plane_scales(plane, T, ZV)));
    const bool gated = m.qsa_bf16 || rows_i8 ||
                       (fused && xolotl::kernels::qsa_prompt_attn_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                        m.Qf, m.attn_h, T, m.cs)) ||
                       (!st.kv_rot && !st.kv_hybrid &&
                        (xolotl::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs) ||
                         xolotl::kernels::qsa_prompt_attn_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                               m.attn_h, T, m.cs)));
    if (!gated) {
        if (fused) xolotl::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);   // the fallback kernels take rotated q
        if (!xolotl::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T, m.cs))
            for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                const int64_t nb = std::min(m.attn_batch, T - t0);
                xolotl::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                       m.steps_dev + t0 * xolotl::kernels::kStepCount, m.cap,
                                                       s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
            }
        if (st.kv_rot || st.kv_hybrid) xolotl::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
        gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
    }
    // the o-projection: from the plane the attention filled (rows_i8), else from its FP16 rows
    if (!dense_proj(m.gemm, g.native_dense, v, rows_i8 ? nullptr : m.attn_h, T, {{"attn_output.weight", wo, m.bo}}, err,
                    i8::Epilogue::StoreBF16, nullptr))
        return false;
    ++qsa_index;
    return true;
}

void log_two_pass_counts(cudaStream_t cs) {
    namespace tp = xolotl::kernels::two_pass;
    unsigned long long c[tp::kStatCount] = {};
    if (!xolotl::kernels::qsa_two_pass_stats(c, true, cs) || c[tp::kStCalls] == 0) return;
    const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
    xolotl::log::info("xolotl prefill", "two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                      "%llu blocks again in 3xTF32 (%.1f a query, max %llu), %llu queries flagged (%llu 16-query tiles "
                      "in full), %llu selecting every cell; candidates %.0f a query (max %llu)",
                      c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand],
                      kept ? (double) c[tp::kStBand] / (double) kept : 0.0, c[tp::kStBandMax], c[tp::kStFull],
                      c[tp::kStFullTiles], c[tp::kStIdentity], kept ? (double) c[tp::kStCand] / (double) kept : 0.0,
                      c[tp::kStCandMax]);
    if (c[tp::kChkQueries] == 0) return;
    const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
    float ratio = 0.0f;
    std::memcpy(&ratio, &rb, 4);
    xolotl::log::info("xolotl prefill", "two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                      "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                      "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g",
                      c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                      c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
}

}  // namespace xolotl::prefill
