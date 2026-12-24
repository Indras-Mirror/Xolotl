// src/models/deepseek41/dspark_run.cpp - the drafter's body, head and batched stage passes.
#include "models/deepseek41/dspark_internal.hpp"

namespace xolotl::models::deepseek41 {

// The block's stages: its inputs (the metadata and the anchor's row, read from the mapped staging by a kernel: copy
// nodes start a graph late; the mask rows), then every stage over all rows.
void DsparkDrafter::Impl::run_body() {
    dspark_block_inputs(h_meta_dev, kMetaUpload, h_emb_dev, x_mask, kN, kT, dmeta, x, cur, st);
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = kExperts;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    for (int l = 0; l < kStages; ++l) {
        const Stage& s = stage[l];
        after(st, br_st, ev_br[0]);
        hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, kT, hca, hc_ws, coef_a, br_st);
        if (l == 0) {
            rms_norm_rows(cur, s.attn_norm, kT, kN, kEps, normed, st);   // cur holds stream 0 of each input row
        } else {
            hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, kT, kN, kEps, cur, normed, st);
        }
        kernels::native_quantize_q8_1(normed, xq, kN, kT, st);
        after(st, br_st, ev_br[0]);
        kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, kT, br_st);
        dspark_kv_rope(kvraw, s.kv_norm, dpos, kT, kEps, freq, blockkv, nullptr, 0, br_st);
        QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
        q_path(xq, qw, kT, dpos, rope, xq2, qr, q, st);
        after(br_st, st, ev_br[1]);
        MqaArgs a;
        a.n_tokens = kT;
        a.q = q;
        a.win = s.ring;
        a.win_type = LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dstart;
        a.win_n = dn;
        a.comp = blockkv;
        a.comp_type = LatentType::F32;
        a.sel = dsel;
        a.n_sel = kT;
        a.comp_limit = dlim;
        a.sinks = s.sinks;
        a.pos = dpos;
        a.rope = rope;
        a.out = attn;
        sparse_mqa(a, mws, st);
        AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type, main.geo().attn_out_fp8};
        attn_out(attn, ow, kT, xq, oa, attn_o, st);
        hc_post(attn_o, x, coef_a, kHcCoef, kT, kN, x2, st);

        after(st, br_st, ev_br[0]);
        hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, kT, hca, hc_ws, coef_f[l & 1], br_st);
        hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, kT, kN, kEps, cur, normed, st);
        ra.n_expert = s.n_exp;
        router(normed, s.router, s.router_bias, kT, ra, rlogits, ids, rw, st);
        kernels::native_quantize_q8_1(normed, sh_q1, kN, kT, st);   // the routed and the shared experts' input
        after(st, br_st, ev_br[0]);
        // the last stage's routed experts run for the rows the head reads only: its other rows feed nothing
        const int32_t* live = l == kStages - 1 ? dlive : nullptr;
        run_experts(s, kT, live, 0);
        if (s.sh_gate.type == 46 && s.sh_up.type == 46) {
            kernels::native_mxfp8_mmvq_pair(s.sh_gate.p, s.sh_up.p, sh_q1, sh_g, sh_u, kN, kFF, kT, br_st);
        } else {
            kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, kT, br_st);
            kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, kT, br_st);
        }
        kernels::swiglu_clamped(sh_g, sh_u, 10.f, sh_h, 1, kT * kFF, kT * kFF, br_st);
        kernels::native_quantize_q8_1(sh_h, sh_q2, kFF, kT, br_st);
        kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, kT, br_st);
        after(br_st, st, ev_br[1]);
        dspark_moe_combine(moe_d, rw, sh_out, kT, kUsed, kN, ffn_sum, st);
        hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, kT, kN, x, st);
    }
    // collapse with the last FFN's pre-mix (no head mix), norm
    hc_pre(x, coef_f[(kStages - 1) & 1], kHcCoef, kT, kN, hcout, st);
    rms_norm_rows(hcout, out_norm, kT, kN, kEps, normed, st);
}

// The chosen experts' outputs for `rows` rows of `normed` (q8_1 in sh_q1) into moe_d; the rows live_rows leaves out are not read.
void DsparkDrafter::Impl::run_experts(const Stage& s, int rows, const int32_t* live_rows, int live_stride) {
    if (!s.squeezed.p) {
        dspark_moe_gate_up(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, ids, rows, kUsed, 10.f, live_rows, moe_hq, st, live_stride);
        dspark_moe_down(s.down_exps.p, kFF, kN, moe_hq, ids, rows, kUsed, live_rows, moe_d, st, live_stride);
        return;
    }
    // several slots' live rows are no prefix of the pairs: all of them run then
    dspark_squeezed_plan(s.squeezed.p, s.squeezed_bytes, ids, rows, kUsed, live_stride > 0 ? nullptr : live_rows, sq_ptr, sq_start, sq_dst, sq_tok, sq_n, st);
    const kernels::NativeExpertLayout L = kernels::exl3_expert_layout(s.squeezed.type, s.squeezed.type, kN, kFF);
    const int pairs = rows * kUsed;
    kernels::exl3_expert_grouped(L, sq_ptr, sq_start, sq_n, sq_dst, sq_tok, pairs, pairs, normed, sq_ws, moe_d, st, pairs, 10.f);
}

// The main model's output matrix and the Markov chain over the first `n` rows (row i is biased by the token before
// it), their tokens and confidences (and proposal distributions when drawing stochastically) to the host.
void DsparkDrafter::Impl::run_head(int n, bool draw_stochastic) {
    const size_t V = (size_t) main.geo().n_vocab;
    kernels::native_quantize_q8_1(normed, xq, kN, n, st);
    const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
    if (vp && vhead_ws && kernels::q6k_vhead_supported(kN, (int) V, n)) {
        kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, n, vhead_ws, st);
    } else {
        kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, n, st);
    }
    const int32_t* tok0 = dtok;   // [0] = anchor, [i + 1] = the token of row i
    for (int i = 0; i < n; ++i) {
        float* wi = w1p + (size_t) i * kMarkovR;
        dspark_markov_gather(w1, tok0 + i, wi, st);
        after(st, br_st, ev_br[0]);
        dspark_conf(conf_w, hcout + (size_t) i * kN, wi, kN, dconf + i, br_st);
        dspark_markov_bias(w2, wi, logits + (size_t) i * V, (int) V, col, st);
        if (draw_stochastic) {
            dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax,
                              d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
        } else {
            argmax_index(col, (int) V, dtok + i + 1, am_ws, st);
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    cudaMemcpyAsync(h_out, dtok + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf, dconf, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids, d_q_ids, (size_t) n * kDsparkQMax * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p, d_q_p, (size_t) n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

// Batched stage pre-attention over `S * kT` rows (graph-capturable: independent of per-slot ring pointers).
void DsparkDrafter::Impl::run_stage_pre_attn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    after(st, br_st, ev_br[0]);
    hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, rows, hca, hc_ws, coef_a, br_st);
    if (l == 0) {
        rms_norm_rows(cur, s.attn_norm, rows, kN, kEps, normed, st);
    } else {
        hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, rows, kN, kEps, cur, normed, st);
    }
    kernels::native_quantize_q8_1(normed, xq, kN, rows, st);
    after(st, br_st, ev_br[0]);
    kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, rows, br_st);
    dspark_kv_rope(kvraw, s.kv_norm, dpos_b, rows, kEps, freq, blockkv, nullptr, 0, br_st);
    QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
    q_path(xq, qw, rows, dpos_b, rope, xq2, qr, q, st);
    after(br_st, st, ev_br[1]);
}

// Batched stage post-attention + FFN over `S * kT` rows (graph-capturable).
void DsparkDrafter::Impl::run_stage_post_ffn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = s.n_exp;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type, main.geo().attn_out_fp8};
    attn_out(attn, ow, rows, xq, oa, attn_o, st);
    hc_post(attn_o, x, coef_a, kHcCoef, rows, kN, x2, st);

    after(st, br_st, ev_br[0]);
    hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, rows, hca, hc_ws, coef_f[l & 1], br_st);
    hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, rows, kN, kEps, cur, normed, st);
    router(normed, s.router, s.router_bias, rows, ra, rlogits, ids, rw, st);
    kernels::native_quantize_q8_1(normed, sh_q1, kN, rows, st);
    after(st, br_st, ev_br[0]);
    const int32_t* live_ptr = l == kStages - 1 ? dlive_b : nullptr;
    const int live_stride = l == kStages - 1 ? kT : 0;
    run_experts(s, rows, live_ptr, live_stride);
    if (s.sh_gate.type == 46 && s.sh_up.type == 46) {
        kernels::native_mxfp8_mmvq_pair(s.sh_gate.p, s.sh_up.p, sh_q1, sh_g, sh_u, kN, kFF, rows, br_st);
    } else {
        kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, rows, br_st);
        kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, rows, br_st);
    }
    kernels::swiglu_clamped(sh_g, sh_u, 10.f, sh_h, 1, rows * kFF, rows * kFF, br_st);
    kernels::native_quantize_q8_1(sh_h, sh_q2, kFF, rows, br_st);
    kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, rows, br_st);
    after(br_st, st, ev_br[1]);
    dspark_moe_combine(moe_d, rw, sh_out, rows, kUsed, kN, ffn_sum, st);
    hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, rows, kN, x, st);
}

// One of the four graph-captured body segments around the three per-stage ragged sparse_mqa_batch launches.
void DsparkDrafter::Impl::run_body_batch_seg(int S, int seg) {
    const int rows = S * kT;
    if (seg == 0) {
        dspark_block_inputs_batch(h_meta_b_dev, kMetaUpload, S, h_emb_b_dev, x_mask, kN, kT, dmeta_b, dpos_b,
                                  dsel_b, dlive_b, dtok_b, x, cur, st);
        run_stage_pre_attn_batch(S, 0);
    } else if (seg < kStages) {
        run_stage_post_ffn_batch(S, seg - 1);
        run_stage_pre_attn_batch(S, seg);
    } else {
        run_stage_post_ffn_batch(S, kStages - 1);
        hc_pre(x, coef_f[(kStages - 1) & 1], kHcCoef, rows, kN, hcout, st);
        rms_norm_rows(hcout, out_norm, rows, kN, kEps, normed, st);
    }
}

// Ragged multi-window sparse MQA for stage `l` over `S` active windows without moving rings.
void DsparkDrafter::Impl::run_mqa_batch(int S, int l, const DsparkBatchItem* items) {
    MqaBatchArgs a;
    a.n_rows = S * kT;
    a.n_segs = S;
    a.pos_stride = kT;
    a.win_cap = kWindowSlots;
    a.win_type = LatentType::F16;
    a.comp_type = LatentType::F32;
    a.n_sel = kT;
    a.q = q;
    a.sel = dsel_b;
    a.sinks = stage[l].sinks;
    a.qpos = dpos_b;
    a.rope = rope;
    a.out = attn;
    for (int s = 0; s < S; ++s) {
        a.seg[s].win = ring_of(items[s].window, l);
        a.seg[s].comp = blockkv + (size_t) s * kT * kLatent;
        a.seg[s].dpos = dmeta_b + (size_t) s * kMetaUpload;
        for (int t = 0; t < kT; ++t) {
            a.row_seg[s * kT + t] = (uint8_t) s;
            a.row_local[s * kT + t] = (uint8_t) t;
        }
    }
    sparse_mqa_batch(a, mws_rows, mws, st);
}

// Batched LM head + Markov chain + confidence + argmax/sample over `S` slots and `n` draft steps.
void DsparkDrafter::Impl::run_head_batch(int S, int n, bool draw_stochastic) {
    const size_t V = (size_t) main.geo().n_vocab;
    const int total_n = S * n;
    const float* head_in = normed;
    if (n < kT) {
        dspark_compact_rows(normed, S, kT, n, kN, cur, st);
        head_in = cur;
    }
    kernels::native_quantize_q8_1(head_in, xq, kN, total_n, st);
    const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
    if (vp && vhead_ws && kernels::q6k_vhead_supported(kN, (int) V, total_n)) {
        kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, total_n, vhead_ws, st);
    } else {
        kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, total_n, st);
    }
    for (int i = 0; i < n; ++i) {
        float* wi = w1p + (size_t) i * S * kMarkovR;
        dspark_markov_gather_batch(w1, dtok_b, kT + 1, i, S, wi, st);
        after(st, br_st, ev_br[0]);
        dspark_conf_batch(conf_w, hcout, kT, i, wi, kN, S, kT, dconf, br_st);
        dspark_markov_bias_batch(w2, wi, logits, (int) V, S, n, i, col, st);
        if (draw_stochastic) {
            dspark_sample_batch(col, (int) V, d_draw_meta, i, S, dtok_b, kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
        } else {
            dspark_argmax_batch(col, (int) V, S, dtok_b, kT + 1, i + 1, am_ws_batch, st);
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    cudaMemcpyAsync(h_out_b, dtok_b, (size_t) S * (kT + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf_b, dconf, (size_t) S * kT * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids_b, d_q_ids, (size_t) total_n * kDsparkQMax * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p_b, d_q_p, (size_t) total_n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

}  // namespace xolotl::models::deepseek41
