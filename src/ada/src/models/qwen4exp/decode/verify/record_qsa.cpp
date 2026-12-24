#include "common.hpp"
#include "xolotl/core/diag.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q8.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/models/qwen4exp/kernels/native_rope.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_mid.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_select.hpp"

namespace xolotl::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::qsa(int64_t l, const LayerView& v, bool read_q8) {
    using namespace xolotl::kernels;
    const int n = T;
    float* xm = v_.mixed_;
    // ======================= QSA =======================
    const int64_t qi = qsa_idx[(size_t) l];
    const QsaState& st = ss.qsa_states[qi];
    const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                    *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                    *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                    *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                    *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    if (!native_of(wq, v.name("attn_q.weight"), err) || !native_or_bf16_of(wk, v.name("attn_k.weight"), err) ||
        !native_or_bf16_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
        return false;
    auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
        native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
        native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, cs);
    };
    float* idx_raw = v_.idx_raw_L_ + (size_t) qi * MT * ID;
    // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the window's rows each
    // - row-wise identical arithmetic
    const bool qb = n > 1 && !st.kv_q4;
    // the K norm + RoPE, the INT8 (or a resident FP16 batch window's) appends, the tail snapshot and the
    // indexer appends of the group's rows in one launch, the same bits
    const bool fp16_batch = v_.batch_rec_ && !st.kv_int8 && !st.kv_k8v5 && st.kv_mode == 0;
    const bool k8v5_batch = v_.batch_rec_ && st.kv_k8v5;
    const bool fused_pre = (((st.kv_int8 || fp16_batch) && !st.kv_rot && !st.kv_hybrid && !st.kv_q4) || k8v5_batch) &&
                           qsa_dec_fused_supported(s);
    // NVFP4 in the same prelude: the rotation and pack live in that launch, so the layer stops paying
    // the per-token norm/rope, two FWHT launches, T appends and T indexer appends. The prelude's append writes the
    // streamed cache's host copy (kp.host) as the per-token append does.
    const bool fused_q4 = !fused_pre && st.kv_q4 && st.kv_rot && qsa_dec_fused_supported(s);
    auto kv_post_args = [&] {
        QsaDecKvPost kp;
        kp.kcur = v_.kcur_; kp.vcur = v_.vcur_; kp.pos_k = pos_k;
        kp.k_norm = (const float*) wkn->data; kp.steps = v_.step_;
        kp.k_q = st.k_q; kp.v_q = st.v_q; kp.k_scale = st.k_scale; kp.v_scale = st.v_scale;
        if (st.kv_q4) { kp.k_q4 = st.k_q4; kp.v_q4 = st.v_q4; kp.kv_fp4 = st.kv_fp4; }
        if (st.kv_k8v5) { kp.k_q80 = st.k_q80; kp.v_q51 = st.v_q51; }
        kp.k_pool = st.k_pool; kp.v_pool = st.v_pool;
        kp.page_table = st.page_table; kp.host = st.host;
        kp.idx_raw = idx_raw; kp.idx_k_norm = (const float*) wikn->data;
        kp.tail = st.idx_tail; kp.dead = st.idx_dead; kp.pooled = st.idx_pooled; kp.pooled_stride = (int) st.idx_pooled_stride; kp.block_pos = st.idx_block_pos;
        kp.tail_snap = v_.batch_rec_ ? v_.tail_snap_b_ : v_.tail_snap_ + (size_t) qi * TS;
        kp.max_cells = (int) st.max_cells; kp.eps = EPS;
        return kp;
    };
    // a batch window's rows are different sequences: the per-slot pointers come from the layer's table
    const QsaSegTable seg_tab{v_.batch_rec_ ? v_.d_qslots_[(size_t) qi] : nullptr, v_.d_qrows_, v_.d_qsegs_, (int) n, (int) n};
    auto kv_post = [&](const QsaDecKvPost& a, cudaStream_t q) {
        if (v_.batch_rec_) qsa_dec_kv_post_seg(a, seg_tab, (int) n, s, rope_scaling(), st.kv_int8, q);
        else qsa_dec_kv_post(a, n, s, rope_scaling(), q);
    };
    auto q_post_args = [&] {
        QsaDecQPost qp;
        qp.q_full = v_.qfull_; qp.qcur = v_.qcur_; qp.pos_q = v_.pos_;
        qp.q_norm = (const float*) wqn->data; qp.q_idx = v_.qidx_; qp.pos_i = pos_i;
        qp.idx_q_norm = (const float*) wiqn->data; qp.eps = EPS;
        qp.rot = fused_q4 || k8v5_batch;   // nvfp4 and k8v5 store rotated keys, so the query rotates with them
        return qp;
    };
    // K, V and the selection each on a branch of their own, beside the query (one row: the multi-row GEMV is the
    // one-row one)
    const bool qsaf_wide = ((fused_pre && (qb || n == 1)) || fused_q4) && v_.qs_[0] != nullptr;
    // the query projection's query rows first; its gate rows, which only the merge reads, beside the selection and the
    // attention chunks
    const bool qhalf = qsaf_wide && !v_.batch_rec_ && N == 2560 &&
                       qsa_qproj_half_supported(wq->native_type, wq->native_data, (int) N, (int) (NH * 2 * HD));
    // The selection on a branch of its own: both indexer projections in one launch (they read the hc read's output),
    // both posts' indexer halves in one, then the scores and the top-k, each launch after its predecessor. A batch
    // window: the indexer query and its post on V's branch before V (which only the attention waits for), the indexer
    // key and its appends on the selection's. The selection needs neither the query projection nor K/V, so it runs
    // beside them (the query projection takes the longest). The K/V appends gate the attention chunks; all join before
    // them.
    if (qsaf_wide) {
        {
            PdlScope ps(pdl);   // after the hc read
            if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        }
        cudaEventRecord(v_.qev_[0], cs);
        for (cudaStream_t q : v_.qs_) cudaStreamWaitEvent(q, v_.qev_[0], 0);
        if (v_.batch_rec_) {
            {
                PdlScope pz(pdl, true);
                bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_,
                                          IQ * ID, N, IQ * ID, n, v_.qs_[1]);
            }
            {
                QsaDecQPost qi2 = q_post_args();
                qi2.part = 2;
                qsa_dec_q_post(qi2, n, s, rope_scaling(), v_.qs_[1]);
            }
            cudaEventRecord(v_.qev_[4], v_.qs_[1]);
            {
                PdlScope pz(pdl, true);
                bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID,
                                          n, v_.qs_[2]);
            }
            {
                QsaDecKvPost ia = kv_post_args();
                ia.part = 2;
                kv_post(ia, v_.qs_[2]);
            }
            cudaStreamWaitEvent(v_.qs_[2], v_.qev_[4], 0);
            qsa_block_scores_seg(seg_tab, v_.qidx_, v_.step_, n, v_.max_blocks_, s, v_.scores_, v_.qs_[2], true);
            qsa_block_topk(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s, v_.sel_, v_.qs_[2]);
        } else {
            PdlScope pz(pdl, true);   // the projections plain after the branch's wait, the rest programmatic
            bf16_gemv_fp32_mmvf_pair(v_.mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, ID,
                                     (const uint16_t*) wiq->data, v_.qidx_, IQ * ID, IQ * ID, N, n, v_.qs_[2]);
            qsa_dec_idx_post(kv_post_args(), q_post_args(), n, s, rope_scaling(), v_.qs_[2]);
            qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, v_.qidx_, v_.step_, n, v_.max_blocks_,
                             s, v_.scores_, v_.qs_[2], -1, true);
            qsa_block_topk(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s, v_.sel_, v_.qs_[2]);
        }
        cudaEventRecord(v_.qev_[2], v_.qs_[2]);
        {
            PdlScope pz(pdl, true);
            if (!dense_proj_weight(32, *wv, v_.xq_, v_.mixed_, v_.vcur_, (int) N, (int) (NKV * HD), n, v_.qs_[1],
                                   v.name("attn_v.weight"), err)) return false;
        }
        cudaEventRecord(v_.qev_[1], v_.qs_[1]);
        {
            PdlScope pz(pdl, true);
            if (!dense_proj_weight(32, *wk, v_.xq_, v_.mixed_, v_.kcur_, (int) N, (int) (NKV * HD), n, v_.qs_[0],
                                   v.name("attn_k.weight"), err)) return false;
        }
        cudaStreamWaitEvent(v_.qs_[0], v_.qev_[1], 0);
        {
            QsaDecKvPost ka = kv_post_args();
            ka.part = 1;
            kv_post(ka, v_.qs_[0]);
        }
        cudaEventRecord(v_.qev_[3], v_.qs_[0]);
        {
            PdlScope pq(pdl);   // after the q8_1 kernel
            if (qhalf)
                qsa_qproj_half(wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, 0,
                               0, cs);
            else
                dense_proj(8, wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, cs);
        }
        for (int i = 7; i <= 9; ++i) stamp(l, i);
        {
            QsaDecQPost qp1 = q_post_args();
            qp1.part = 1;
            qsa_dec_q_post(qp1, n, s, rope_scaling(), cs);
        }
        if (qhalf) {   // the gate rows on the K branch, its appends done; the merge waits for them
            cudaEventRecord(v_.qev_[0], cs);
            cudaStreamWaitEvent(v_.qs_[0], v_.qev_[0], 0);
            {
                PdlScope pg(false);
                qsa_qproj_half(wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N, (int) (NH * 2 * HD), n, 1,
                               0, v_.qs_[0]);
            }
            cudaEventRecord(v_.qev_[1], v_.qs_[0]);
        }
        cudaStreamWaitEvent(cs, v_.qev_[3], 0);
        cudaStreamWaitEvent(cs, v_.qev_[2], 0);
    } else {
    {
        PdlScope ps(pdl);   // after the hc read, up to the K/V norms
        if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        if (qb) bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wik->data, idx_raw, ID, N, ID, n, cs);
        else for (int t = 0; t < T; ++t)
            bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
        stamp(l, 7);
        if (!dense_proj_weight(32, *wk, v_.xq_, v_.mixed_, v_.kcur_, (int) N, (int) (NKV * HD), n, cs,
                               v.name("attn_k.weight"), err)) return false;
        if (!dense_proj_weight(32, *wv, v_.xq_, v_.mixed_, v_.vcur_, (int) N, (int) (NKV * HD), n, cs,
                               v.name("attn_v.weight"), err)) return false;
    }
    if (fused_pre || fused_q4) {
        kv_post(kv_post_args(), cs);
        stamp(l, 8);
        stamp(l, 9);
    } else {
        if (qb) norm_rope(v_.kcur_, wkn, (int) (n * NKV), (int) HD, pos_k);
        else for (int t = 0; t < T; ++t) norm_rope(v_.kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, v_.pos_ + t * NH);
        if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
            fwht256_inplace_cuda(v_.kcur_, (int64_t) n * NKV, cs);
            fwht256_inplace_cuda(v_.vcur_, (int64_t) n * NKV, cs);
        } else if (st.kv_hybrid) {   // K8V4: only V is rotated
            fwht256_inplace_cuda(v_.vcur_, (int64_t) n * NKV, cs);
        }
        stamp(l, 8);
        copy_from_mapped(v_.tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
        for (int t = 0; t < T; ++t) {
                                    const int32_t* step_t = v_.step_ + t * kStepCount;
            if (st.kv_k8v5)   // K8V5: both sides rotated above, Q8_0 K blocks and Q5_1 V blocks
                kv_append_k8v5_step(st.k_q80, st.v_q51, st.page_table, step_t,
                                    v_.kcur_ + t * NKV * HD, v_.vcur_ + t * NKV * HD, s, cs,
                                    st.host.k_q80, st.host.v_q51);
            else if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer_run.cpp)
                const xolotl::kernels::KvHostPools hk = xolotl::kernels::kv_hybrid_k_host(st.host);
                const xolotl::kernels::KvHostPools hv = xolotl::kernels::kv_hybrid_v_host(st.host);
                kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                  v_.kcur_ + t * NKV * HD, v_.kcur_ + t * NKV * HD, s, cs,
                                  st.host.present() ? &hk : nullptr);
                kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, v_.vcur_ + t * NKV * HD,
                                  v_.vcur_ + t * NKV * HD, s, cs, st.host.present() ? &hv : nullptr);
            } else if (st.kv_q4)
                kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, v_.kcur_ + t * NKV * HD,
                                  v_.vcur_ + t * NKV * HD, s, cs, &st.host, st.kv_fp4);
            else if (st.kv_int8)
                kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                  v_.kcur_ + t * NKV * HD, v_.vcur_ + t * NKV * HD, s, cs, &st.host);
            else
                kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, v_.kcur_ + t * NKV * HD,
                               v_.vcur_ + t * NKV * HD, s, cs, &st.host);
        }
        for (int t = 0; t < T; ++t) {
            const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride, st.idx_block_pos};
            native_qsa_indexer_append(idx_raw + t * ID, v_.step_ + t * kStepCount + kStepPos, 0,
                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                      rope_scaling(), cs, pos_k + t * NKV);
        }
    }
    stamp(l, 9);
    {
        PdlScope pq(pdl2 && fused_pre && qb);   // PDL2: after the K/V post kernel
        dense_proj(8, wq->native_type, wq->native_data, v_.xq_, v_.qfull_, (int) N,
                   (int) (NH * 2 * HD), n, cs);
        if ((fused_pre || fused_q4) && (qb || fused_q4))
            bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_,
                                      IQ * ID, N, IQ * ID, n, cs);
    }
    if (fused_pre || fused_q4) {   // the query split, norms, RoPEs (and the rotation, for q4_0) in one launch
        if (qb || fused_q4) {}   // the indexer query projection ran above
        else for (int t = 0; t < T; ++t)
            bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wiq->data, v_.qidx_ + t * IQ * ID, (int) N,
                                (int) (IQ * ID), cs);
        qsa_dec_q_post(q_post_args(), n, s, rope_scaling(), cs);
    } else if (qb) {
        if (cudaMemcpy2DAsync(v_.qcur_, (size_t) HD * 4, v_.qfull_, (size_t) HD * 2 * 4,
                              (size_t) HD * 4, (size_t) (n * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: the q/gate split failed";
            return false;
        }
        norm_rope(v_.qcur_, wqn, (int) (n * NH), (int) HD, v_.pos_);
        if (st.kv_rot) fwht256_inplace_cuda(v_.qcur_, (int64_t) n * NH, cs);   // <Hq, Hk> = <q, k>
        bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) wiq->data, v_.qidx_, IQ * ID,
                                  N, IQ * ID, n, cs);
        norm_rope(v_.qidx_, wiqn, (int) (n * IQ), (int) ID, pos_i);
    } else {
    for (int t = 0; t < T; ++t) {
        float* qc = v_.qcur_ + t * NH * HD;
        if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, v_.qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                              (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: the q/gate split failed";
            return false;
        }
        norm_rope(qc, wqn, (int) NH, (int) HD, v_.pos_ + t * NH);
    }
    if (st.kv_rot) fwht256_inplace_cuda(v_.qcur_, (int64_t) T * NH, cs);   // <Hq, Hk> = <q, k>, one launch for every row
    for (int t = 0; t < T; ++t) {
        float* qx = v_.qidx_ + t * IQ * ID;
        bf16_gemv_fp32_mmvf(v_.mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
        norm_rope(qx, wiqn, (int) IQ, (int) ID, v_.pos_ + t * NH);
    }
    }
    }
    stamp(l, 10);
    bool gated_merge = false;   // the fused chunks and their merge both run, and the merge applies the gate
    bool chunk_attn = false;    // the fused chunks run (the gate, if any, is the caller's)
    bool attn_q8 = false;   // the merge wrote the q8_1 rows
    if (v_.batch_rec_) {   // each row selects and attends over its own slot's K/V, from the layer's table
        if (!qsaf_wide) {   // else on the selection's branch
            qsa_block_scores_seg(seg_tab, v_.qidx_, v_.step_, n, v_.max_blocks_, s, v_.scores_, cs, true);
            qsa_block_topk(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s, v_.sel_, cs);
        }
        stamp(l, 11);
        // KV streaming: each streamed slot's selections resident in its own pool (device-side, in the graph)
        {
            PdlScope pr(pdl, qsaf_wide);   // after the top-k, or (wide) after the join of the selection's branch
            if (v_.batch_stream_) kv_stream_resolve_seg(seg_tab, v_.sel_, v_.step_, v_.cap_, s, cs);
        }
        stamp(l, 12);
        if (st.kv_k8v5) {
            qsa_decode_attn_seg_k8v5(v_.qcur_, seg_tab, v_.sel_, v_.step_, v_.cap_, s, v_.attn_scratch_, v_.attn_, n, cs);
        } else {
            // A rotated cache's merge output is H·o: the merge un-turns each head and gates it, so it can gate and
            // write the q8_1 rows in the same pass as the unrotated pools do.
            gated_merge = !st.kv_hybrid;
            attn_q8 = gated_merge;
            qsa_dec_attn_seg(v_.qcur_, seg_tab, qsa_kv_mode_code(st), v_.sel_, v_.step_, v_.cap_, s, v_.attn_scratch_, v_.attn_, n,
                             cs, gated_merge ? v_.qfull_ : nullptr, gated_merge ? v_.attn32_ : nullptr,
                             gated_merge ? v_.xq_ : nullptr, st.kv_rot);
        }
    } else {
    if (!qsaf_wide) {   // else on the selection's branch
        {
            PdlScope pb(pdl);   // after the query post kernel
            qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, v_.qidx_, v_.step_, n,
                             v_.max_blocks_, s, v_.scores_, cs, -1, true);
        }
        PdlScope pt(pdl);   // after the scores kernel
        qsa_block_topk(v_.scores_, v_.step_, n, v_.max_blocks_, v_.cap_, s,
                       v_.sel_, cs);
    }
    stamp(l, 11);
    // KV streaming: the n selections' blocks resident (device-side, inside the graph)
    {
        PdlScope pr(pdl, qsaf_wide);   // after the top-k, or (wide) after the join of the selection's branch
        qsa_kv_resolve(st, *v_.g_, v_.sel_, v_.step_, n, v_.cap_, cs);
    }
    stamp(l, 12);
    const QsaAttnPools pools = qsa_attn_pools(st);
    // staged chunks and the gate in the merge, the same bits. An NVFP4 cache has rotated keys: the
    // merge turns each head's output back by the same Hadamard before gating, so it takes these pools too.
    gated_merge = !st.kv_hybrid && qsa_dec_attn_supported(pools, s);
    chunk_attn = gated_merge || (fused_q4 && qsa_dec_attn_supported(pools, s));
    attn_q8 = gated_merge;
    PdlScope pa(pdl);   // the chunks after the top-k, the merge after them
    if (chunk_attn)
        qsa_dec_attn(v_.qcur_, pools, v_.sel_, v_.step_, v_.cap_, s,
                     v_.attn_scratch_, v_.attn_, n, cs,
                     gated_merge ? v_.qfull_ : nullptr, gated_merge ? v_.attn32_ : nullptr,
                     attn_q8 ? v_.xq_ : nullptr, qhalf ? (void*) v_.qev_[1] : nullptr, st.kv_rot);
    else
    qsa_decode_attn_batch(v_.qcur_, pools, v_.sel_, v_.step_, v_.cap_,
                          s, v_.attn_scratch_, v_.attn_, n, cs);
    }
    stamp(l, 13);
    if ((st.kv_rot || st.kv_hybrid) && !chunk_attn && !gated_merge) fwht256_inplace_cuda(v_.attn_, (int64_t) n * NH, cs);   // back: H^-1 = H
    if (qhalf && !chunk_attn) cudaStreamWaitEvent(cs, v_.qev_[1], 0);
    if (gated_merge) {}   // the merge wrote attn32_
    else if (qb) native_qsa_gate_apply(v_.attn_, v_.qfull_, v_.attn32_,
                                  (int) (n * NH), (int) HD, cs);
    else
    for (int t = 0; t < T; ++t) {
        native_qsa_gate_apply(v_.attn_ + t * NH * HD, v_.qfull_ + t * NH * 2 * HD, v_.attn32_ + t * NH * HD,
                              (int) NH, (int) HD, cs);
    }
    stamp(l, 14);
    PdlScope ps(pdl);   // after the gate kernel
    if (!attn_q8) native_quantize_q8_1(v_.attn32_, v_.xq_, (int) (NH * HD), n, cs);
    dense_proj(16, wo->native_type, wo->native_data, v_.xq_, v_.bo_, (int) (NH * HD), (int) N, n, cs);
    return true;
}

}  // namespace xolotl::core
