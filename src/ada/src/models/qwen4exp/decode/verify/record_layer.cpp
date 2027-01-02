#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/models/qwen4exp/kernels/native_router.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/models/qwen4exp/kernels/ple_dev.hpp"
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include "xolotl/models/qwen4exp/kernels/mid_chain.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/models/qwen4exp/kernels/cvec.hpp"
#include "xolotl/kernels/gdn_window.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/models/qwen4exp/kernels/gr.hpp"
#include "xolotl/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/ple.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "xolotl/kernels/quantize_act.hpp"
#include "xolotl/models/qwen4exp/kernels/shared_expert.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <exception>
#include <string>

namespace xolotl::core {
using namespace verify_detail;

// --exp hc_pf_next: a read ends by pulling the next read's int8-row w_down and w_up into L2 (the weights are constant data), so
// the next read's dependent hops run against L2 rather than DRAM
static void hc_pf_next(xolotl::kernels::HcFusedArgs& h, const WeightRef* wd, const WeightRef* wu) {
    static const bool on = xolotl::core::exp_flag("hc_pf_next", 0) != 0;
    if (!on || wd == nullptr || wu == nullptr || wd->i8 == nullptr || wu->i8 == nullptr) return;
    const size_t db = (size_t) wd->ne0 * (size_t) wd->ne1, ub = (size_t) wu->ne0 * (size_t) wu->ne1;
    if ((const char*) wd->i8_scales != (const char*) wd->i8 + db || (const char*) wu->i8_scales != (const char*) wu->i8 + ub) return;
    h.pf[1] = wd->i8; h.pf_bytes[1] = db + (size_t) wd->ne1 * 4;
    h.pf[2] = wu->i8; h.pf_bytes[2] = ub + (size_t) wu->ne1 * 4;
}

// pre(l, group): up to the ring
bool Verifier::WindowRecorder::pre(int64_t l) {
    using namespace xolotl::kernels;
    const int n = T;
    stamp(l, 0);
    const LayerView v(wt, l);
    const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
    const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
    for (int h = 0; h < 2; ++h) {
        wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
        wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
        wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
        wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
        if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
    }
    // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
    // already applied it)
    bool pending = l > 0 && !cvec().covers(l - 1);
    if (comb_def && !(dec_hc && pending && !(l == 1 && ple_on))) flush_comb();
    if (l == 1 && ple_on) {
        if (!ple_side && v_.ple_dev_ != nullptr && !v_.batch_rec_) {   // --exp ple_dev: no host rows to wait for
            ple_dev_gather(*v_.ple_dev_, v_.tok_, v_.m_pprev_, (int) T, v_.ple_, cs);
        } else if (!ple_side) {
            if (v_.lb_ == 1) {
                if (!v_.batch_rec_) wait_flag_ge(v_.m_flag_ + 8, 1, cs);
            } else if (v_.ar_on() || dm) {
                wait_flag_ge(v_.m_flag_, 1, cs);
            }
            copy_from_mapped(v_.ple_, v_.m_ple_, (int64_t) T * N, cs);
        }
        // the rows' write, post-ops, history advance and snapshots in two launches, the value projection on the side
        // stream beside the key's
        cudaStream_t pside = v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_;
        const bool ple_fork = !v_.prof_on_ && pside != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr;
        if (ple_side) {
            cudaStreamWaitEvent(cs, v_.ev_ple_join_, 0);
            ple_open = false;
        } else {
            try {
                if (ple_fork) {
                    cudaEventRecord(v_.ev_fork_, cs);
                    cudaStreamWaitEvent(pside, v_.ev_fork_, 0);
                    bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                              v_.z_, N, N, N, n, pside);
                    cudaEventRecord(v_.ev_join_, pside);
                }
                ple_key_rows(v_.ple_, n, ss.ple.w, v_.xn_, v_.ple_q8_, cs);
                if (ple_fork) cudaStreamWaitEvent(cs, v_.ev_join_, 0);
                else bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                               v_.z_, N, N, N, n, cs);
            } catch (const std::exception& e) {
                err = std::string("verify PLE multi: ") + e.what();
                return false;
            }
        }
        PleWindowArgs pa;
        pa.R = Rt(0); pa.block_out = v_.bo_; pa.inject = v_.inj2_;
        pa.key = ple_side ? v_.ple_key_ : v_.xn_;
        pa.value = ple_side ? v_.ple_val_ : v_.z_;
        pa.history = v_.batch_rec_ ? v_.ple_work_ : ss.ple.hist; pa.segs = v_.batch_rec_ ? v_.segb_ : nullptr;
        pa.hist_snap = v_.hist_snap_; pa.scratch = v_.ple_win_; pa.T = n;
        try {
            native_ple_window(pa, ss.ple.w, cs);
        } catch (const std::exception& e) {
            err = std::string("verify PLE window: ") + e.what();
            return false;
        }
        pending = false;
    }
    auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
        std::vector<FusedGrArgs> fa((size_t) std::max(T, 1));   // a window may be wider than one read's tile
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
            a.bo_prev = v_.bo_ + t * N; a.inj_prev = inj_prev + t * HC;
            a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
            a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
            a.eps = EPS; a.lo = v_.lo_ + t * g.hc_lr; a.rs = v_.rs_ + t * HC;
            a.inject_out = inj_out + t * HC; a.mixed = v_.mixed_ + t * N;
        }
        fused_gr_read_multi(fa.data(), n, v_.xn_, cs, v_.prof_on_ ? v_.prof_ : nullptr,
                            (int) (l * kProfPer + (half == 0 ? 27 : 30)));
    };
    auto hc_args = [&](int half, bool apply, float* inj_prev, float* inj_out) {
        HcFusedArgs h;
        h.n_embd = (int) N;
        h.T = n; h.R = Rt(0); h.R_out = Rt(0); h.apply = apply;
        h.bo_prev = v_.bo_; h.inj_prev = inj_prev;
        h.w_norm = (const float*) wn[half]->data; h.w_down = (const uint16_t*) wd[half]->data;
        h.w_up = (const uint16_t*) wu[half]->data; h.w_inject = (const uint16_t*) wi[half]->data;
        h.eps = EPS; h.lo = v_.lo_; h.rs = v_.rs_; h.inject_out = inj_out;
        h.mixed = v_.mixed_; h.xn = v_.xn_;
        // the pack's int8-row copies (dense_i8: scales right after the codes), both or neither
        const auto after = [](const WeightRef* w) {
            return w->i8 != nullptr && (const char*) w->i8_scales == (const char*) w->i8 + (size_t) w->ne0 * (size_t) w->ne1;
        };
        if (after(wd[half]) && after(wu[half])) {
            h.i8_down = (const int8_t*) wd[half]->i8;
            h.i8_up = (const int8_t*) wu[half]->i8;
        }
        return h;
    };
    const bool read_q8 = dec_hc && hc_fused_q8_rows_ok();
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    const bool router_multi = w_router != nullptr && native_router_supported(NE, K);
    const bool router_hc = dec_hc_ffn && router_multi && NE == 512 && K == 10;   // the fused hc read's router is built for 512 experts, 10 picks
    // the GDN mixer split by key head: the layer's q8_1 rows and a doorbell for the peer's key heads; in a batch
    // window CUDA0 runs the whole layer and the doorbell only passes
    const bool gs_ring = dm && v_.gs_nk0_ > 0 && !is_qsa_layer(g, l);
    const bool gs_split = gs_ring && !v_.batch_rec_;
    // a GDN layer's middle as one persistent kernel (mid_chain.hpp) between the layer's two hc reads: the qkv + z pair,
    // the recurrence and the output projection, bitwise the kernels it replaces
    bool mid_ok = false;
    MidChainArgs ma;
    if (dec_hc && read_q8 && !is_qsa_layer(g, l) && !v_.prof_on_ && !v_.batch_rec_ && !gs_split &&
        n <= v_.mid_max_t_ && dec_gdnf_mode() != 0 && (dense_tc_mask() & 4)) {
        const WeightRef *wqkv = v.get("attn_qkv.weight"), *wg = v.get("attn_gate.weight"),
                        *wout = v.get("ssm_out.weight"), *wa = v.get("ssm_alpha.weight"),
                        *wb = v.get("ssm_beta.weight"), *wc = v.get("ssm_conv1d.weight"),
                        *wnm = v.get("ssm_norm.weight"), *wdt = v.get("ssm_dt.bias"), *wsa = v.get("ssm_a");
        if (wqkv && wg && wout && wa && wb && wc && wnm && wdt && wsa && wqkv->native_data && wg->native_data &&
            wout->native_data && dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
            dense_tc_supported(wout->native_type, (int) ZV) &&
            dense_tc_type_on(wout->native_type)) {
            const int64_t gi = gdn_idx[(size_t) l];
            ma.T = n;
            ma.xq = v_.xq_;
            ma.wq = wqkv->native_data; ma.wz = wg->native_data; ma.wo = wout->native_data;
            ma.type_q = wqkv->native_type; ma.type_z = wg->native_type; ma.type_o = wout->native_type;
            DecRecArgs& ra = ma.rec;
            ra.state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
            ra.qkv = v_.qkv_L_ + (size_t) gi * MT * C; ra.conv_w = (const float*) wc->data; ra.x = v_.mixed_;
            ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
            ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
            ra.gamma = (const float*) wnm->data; ra.h = v_.h_L_ + (size_t) gi * MT * C;
            ra.gate = v_.gate_L_ + (size_t) gi * MT * HV; ra.beta = v_.beta_L_ + (size_t) gi * MT * HV; ra.yq = v_.xq_;
            ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
            ra.gate_act = g.gdn_gate_silu ? GdnGate::Silu : GdnGate::Sigmoid;
            ma.bo = v_.bo_;
            ma.out = mid_chain_out_exact(ma.type_o, ma.wo, (int) ZV, (int) N);
            ma.in_place = n == 1 && v_.gdn_in_place_;
            ma.rec_flags = v_.mid_rec_flags_;
            mid_ok = mid_chain_supported(ma);
        }
    }
    if (!v_.batch_rec_ && n == 1 && !is_qsa_layer(g, l)) {   // the commit passes the layers the window wrote in place
        std::vector<uint8_t>& ip = v_.in_place_[v_.ar_off_ ? 1 : 0];
        const size_t gi = (size_t) gdn_idx[(size_t) l];
        if (ip.size() <= gi) ip.resize(gi + 1, 0);
        ip[gi] = mid_ok && ma.in_place ? 1 : 0;
    }
    read_ahead(l, true);
    {
        // the read's first kernel follows a combine, copy or wait: a plain launch, except after the device-planned
        // tail's combine kernel (PDL2) or the tensor-core experts' last kernel (down, or the window's combine)
        const bool after_tiles = l > v_.lb_ && !dm && v_.ar_on() && v_.tile_layer(l - 1) && !cvec().covers(l - 1);
        const bool after_kernel = pdl && (dm || after_tiles) && dec_hc && l > v_.lb_ && !(l == 1 && ple_on);
        PdlScope ps(pdl, !after_kernel);
        if (dec_hc) {
            HcFusedArgs h = hc_args(0, pending, v_.inj2_, v_.inj_);
            if (read_q8) h.xq = v_.xq_;
            if (comb_def) {   // the previous layer's combine, formed where its write is read
                h.c_parts = v_.parts_; h.c_w = v_.w_; h.c_shared = v_.shared_; h.c_k = (int) K;
                comb_def = false;
            }
            // the GDN qkv+z pair kernel follows (dense_tc_pair_mask & 16): its blocks start on the SMs the read leaves
            h.next_early = mid_ok || (read_q8 && (kernels::dense_tc_pair_mask() & 16) &&
                           !is_qsa_layer(g, l) && dec_gdn_rec_supported((int) N) && n <= kVerifySegMaxT &&
                           dec_gdnf_mode() != 0);
            // a QSA layer's query projection follows (qsaf_wide path): its blocks start with the read
            if (read_q8 && is_qsa_layer(g, l) && N == 2560 && n <= kVerifySegMaxT) {
                const QsaState& st0 = ss.qsa_states[qsa_idx[(size_t) l]];
                h.next_early = ((st0.kv_int8 && !st0.kv_rot && !st0.kv_hybrid && !st0.kv_q4) ||
                                (st0.kv_q4 && st0.kv_rot)) &&
                               qsa_dec_fused_supported(s) &&
                               v_.qs_[0] != nullptr;
            }
            h.pf[0] = wn[1]->data; h.pf_bytes[0] = (size_t) HC * N * sizeof(float);
            hc_pf_next(h, wd[1], wu[1]);
            {   // --exp head_pf=MB: the last layer's first read pulls the head's first rows into L2, which the screen reads first
                static const int64_t head_pf_mb = xolotl::core::exp_flag("head_pf", 0);
                if (head_pf_mb > 0 && l == g.n_layers - 1 && v_.head_ != nullptr && v_.head_->weights() != nullptr) {
                    h.pf[3] = v_.head_->weights();
                    h.pf_bytes[3] = (size_t) head_pf_mb << 20;
                }
            }
            hc_fused_read(h, cs);
        } else {
            gr_read_group(0, pending, v_.inj2_, v_.inj_);
        }
    }
    stamp(l, 1);
    // the block drafter's taps of layer l - 1: layer l's block input (the hc read's mixed rows), what the drafter was
    // trained on
    for (size_t k = 0; k < v_.df_layers_.size() && v_.df_taps_ != nullptr; ++k)
        if (v_.df_layers_[k] + 1 == l) {
            if (v_.df_tap_hc_mean_)
                hc_mean_f32_strided(Rt(0), v_.df_taps_ + k * N, v_.df_ld_, N, (int) HC, n, cs);
            else
                copy_2d_to_mapped(v_.df_taps_ + k * N, v_.df_ld_, v_.mixed_, N, n, cs);
        }
    if (gs_ring) {
        if (!read_q8) native_quantize_q8_1(v_.mixed_, v_.xq_, (int) N, n, cs);
        const int64_t r = l - v_.lb_;
        dec_moe_mix_publish(v_.xq_, v_.mixed_, n, (int) N, v_.gs_m_xq_ + (size_t) r * v_.dm_->xq_stride,
                            v_.gs_m_x_ + (size_t) r * v_.dm_->x_stride, v_.dm_->m_w + 48, (uint32_t) (r + 1), gs_split, cs);
    }
    if (lazy_layer(l)) {   // the layer's commit, forked in the previous post
        cudaStreamWaitEvent(cs, v_.lz_join_, 0);
        lz_open = false;
    }
    if (mid_ok && (ple_open || lz_open)) {   // the mid chain needs every SM: no side branch may run beside it
        err = "verify layer " + std::to_string(l) + ": the mid chain was recorded beside an open side branch";
        return false;
    }
    if (mid_ok) {
        // the first read's dependent: its first pair tiles are already issued by the time the read ends (PDL)
        {
            PdlScope ps(pdl, mid_ord == 0);
            ma.ord = mid_ord++;
            mid_chain(ma, cs);
        }
        // where the chain's output projection would not have dense_tc's bits, dense_tc after it (a plain launch:
        // the chain needs every SM until it ends)
        if (!ma.out) {
            PdlScope po(false);
            dense_proj(4, ma.type_o, ma.wo, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        }
    }
    float* xm = v_.mixed_;
    try {
        if (mid_ok) {
            // the middle ran in the mid chain
        } else if (!is_qsa_layer(g, l)) {
            if (!gdn(l, v, read_q8, gs_split)) return false;
        } else {
            if (!qsa(l, v, read_q8)) return false;
        }
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    if (gs_split)   // the peer's key heads added after CUDA0's
        dec_moe_mix_combine(v_.dm_->m_w + 52, (uint32_t) (l - v_.lb_ + 1), v_.gs_m_part_, v_.bo_, n * (int) N, cs);
    else if (gs_ring)
        dec_moe_mix_wait(v_.dm_->m_w + 52, (uint32_t) (l - v_.lb_ + 1), cs);
    if (ple_side && l == 0 && !ple_fork()) return false;   // after layer 0's middle: no mid chain before layer 1's join
    project(l, 0);
    stamp(l, 16);
    bool routed = false;   // the fused read ran the router too
    const bool sh_fork = !v_.prof_on_ && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr &&
                         v_.ev_join_ != nullptr;
    cudaStream_t sh_stream = sh_fork ? (v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_) : cs;
    // the ring on its own stream, forked after the router, joined where the side branch is
    const bool pk_ring = dm && sh_fork && sh_stream == v_.sh_hi_ && v_.ring_hi_ != nullptr;
    ring_fork = pk_ring;
    // the read writes the q8_1 rows, post's gate/up launch plans CUDA0's share
    glue_on = false;
    if (pk_ring && v_.dm_->ptab0 != nullptr && dec_hc && router_hc && hc_fused_q8_rows_ok() && n <= kVerifySegMaxT) {   // (the read's published counts are one tile's)
        const auto& f = xolotl::kernels::cpu::expert_layout().fmt[(size_t) l];
        glue_on = v_.dm_->vram < 0 && v_.tile_type(l) == 0 && dec_moe_glue_ok(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type));
        if (!glue_on && f.gu_act != xolotl::kernels::cpu::kNativeActF32)   // float-row layers have no glue by design
            note_fallback("glue off for the layer's experts", f.gu_type, f.d_type);
    }
    // the read's router items also dot the shared expert's gate input and write its q8_1 rows: its side branch is
    // its three projections (gate and up side by side), and post's combine applies the gate
    const WeightRef* w_gi = v.get("ffn_gate_inp_shexp.weight");
    sh_read = glue_on && w_gi != nullptr && w_gi->bytes == (uint64_t) N * 2 && ((uintptr_t) w_gi->data & 15u) == 0;
    {
        PdlScope ps(pdl);   // after the out projection's kernel
        if (dec_hc) {
            HcFusedArgs h = hc_args(1, true, v_.inj_, v_.inj2_);
            // the router's launch follows (PDL, its blocks wait for the read): its blocks start with the read
            if (pdl && !router_hc && router_multi && !g.dense()) h.next_early = true;
            if (router_hc) {
                h.w_router = (const uint16_t*) w_router->data;
                h.logits = v_.logits_; h.ids = v_.ids_; h.weights = v_.w_;
                if (glue_on) {   // the ring's block starts with the read and follows its counts
                    h.xq = v_.nat_xq_;
                    h.pub_ctr = v_.dm_->pub + 4 * (l - v_.lb_);
                    h.next_early = true;
                }
                if (sh_read) {
                    h.w_gate_sh = (const uint16_t*) w_gi->data;
                    h.gate_sh = v_.sh_g_;
                    h.xq_sh = v_.sh_xq_;
                }
                routed = true;
            }
            const WeightRef* next_norm = nullptr;
            if (l + 1 < g.n_layers) next_norm = LayerView(wt, l + 1).get("hc_attn_norm.weight");
            else next_norm = wt.find("output_hc_norm.weight");
            if (next_norm != nullptr) { h.pf[0] = next_norm->data; h.pf_bytes[0] = (size_t) HC * N * sizeof(float); }
            if (l + 1 < g.n_layers) {
                const LayerView nv(wt, l + 1);
                hc_pf_next(h, nv.get("hc_attn_down.weight"), nv.get("hc_attn_up.weight"));
            }
            hc_fused_read(h, cs);
        } else {
            gr_read_group(1, true, v_.inj_, v_.inj2_);
        }
    }
    if (g.dense()) return dense_ffn(l, v);   // the feed-forward is a gated MLP: no router, experts or side branch
    if (sh_fork) {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(sh_stream, v_.ev_fork_, 0);
        if (sh_read) cudaStreamWaitEvent(v_.sh_hi2_, v_.ev_fork_, 0);
    }
    // the window's rows routed in 2 launches (one router GEMV reading the weight once, one top-10) instead of 2
    // per token; every row's arithmetic is the single-token call's
    // the zero-doorbell graph's plan written by the router's own launch
    const bool route_planned = !routed && router_multi && !dm && v_.ar_on() && n * (int) K <= kRoutePlanMax;
    // the shared expert's gate input as one more row of the router's launch (the same input, each output's own bits);
    // not where the shared expert's fused one-token kernel dots it
    const WeightRef* w_sg = v.get("ffn_gate_shexp.weight");
    const WeightRef* w_su = v.get("ffn_up_shexp.weight");
    const WeightRef* w_sd = v.get("ffn_down_shexp.weight");
    const bool sh_pair = !routed && router_multi && !sh_read && w_gi != nullptr && w_gi->bytes == (uint64_t) N * 2 &&
                         ((uintptr_t) w_gi->data & 3u) == 0 && w_sg && w_su && w_sd &&
                         !(n == 1 && native_shexp_q6k_ok(w_sg->native_type, w_su->native_type, w_sd->native_type,
                                                         (int) N, (int) g.n_ff));
    if (routed) {
    } else if (router_multi) {
        try {
            PdlScope ps(pdl);   // after the hc read's last kernel (the fork adds no node on this stream)
            if (sh_pair) {
                bf16_gemv_fp32_mmvf_pair(v_.mixed_, N, (const uint16_t*) w_router->data, v_.logits_, NE, NE,
                                         (const uint16_t*) w_gi->data, v_.sh_g_, 1, 1, N, n, cs);
                if (sh_fork) cudaEventRecord(v_.ev_rg_, cs);
            } else {
                bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) w_router->data, v_.logits_, NE, N,
                                          NE, n, cs);
            }
            if (route_planned) {
                ResidentPlanArgs pa;
                pa.res = v_.hits_.d_res + l * g.n_expert; pa.n_expert = (int) g.n_expert;
                pa.cache_base = v_.hits_.cache_base; pa.slot_off = v_.slot_off_d_; pa.blob = (long long) v_.hits_.blob;
                pa.plan = v_.plan_; pa.capx = (long long) v_.max_t_ * K; pa.plan_err = v_.m_plan_err_;
                pa.tally = v_.tally_ != nullptr ? v_.tally_ + l * g.n_expert : nullptr;
                native_router_plan(v_.logits_, v_.ids_, v_.w_, n, (int) NE, (int) K, g.norm_topk, pa, cs);
            } else {
                native_router_multi(v_.logits_, v_.ids_, v_.w_, n, (int) NE, (int) K, cs, g.norm_topk);
            }
        } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
    } else
    for (int t = 0; t < T; ++t) {
        MoEBuffers mb = ss.moe;
        mb.logits = v_.logits_ + t * NE; mb.ids = v_.ids_ + t * K; mb.weights = v_.w_ + t * K;
        if (!moe_route(wt, g, l, K, mb, v_.mixed_ + t * N, cs, err, nullptr)) return false;
    }
    if (dm && (v_.route_prior_ > 0.0f || v_.route_tail_skip_ > 0) && n * (int) K <= kDmCap) {   // opt-in routing changes
        ResidentTabs held;
        held.add(v_.dm_->res0 + l * g.n_expert);
        if (v_.dm_->pdev >= 0) held.add(v_.dm_->res1 + l * g.n_expert);
        for (const DecMoe::XPeer& x : v_.dm_->xp) held.add(x.res + l * g.n_expert);
        PdlScope pt(false);
        try {
            if (v_.route_prior_ > 0.0f && NE == 512 && K == 10)   // the selection again, biased toward the held experts
                route_prior_top10(v_.logits_, held, v_.route_prior_, v_.ids_, v_.w_, n, v_.dm_->route_counts, cs);
        } catch (const std::exception& e) { err = "verify route-prior: " + std::string(e.what()); return false; }
        if (v_.route_tail_skip_ > 0)   // then drop the tail experts no GPU holds
            route_tail_skip(v_.ids_, v_.w_, held, n * (int) K, (int) K, v_.route_tail_skip_, (int) g.n_expert,
                            v_.dm_->route_counts, cs);
    }
    if (dm) {   // the tiers, CUDA0's plan, the q8_1 rows and the rings in one launch
        DmRouteArgs ra;
        ra.ids = v_.ids_; ra.x = xm; ra.n_tok = n; ra.k = (int) K; ra.n_embd = (int) N;
        ra.n_expert = (int) g.n_expert; ra.layer = (int) l;
        ra.res0 = v_.dm_->res0 + l * g.n_expert;
        ra.res1 = v_.dm_->pdev >= 0 ? v_.dm_->res1 + l * g.n_expert : nullptr;
        ra.cache_base = v_.hits_.cache_base; ra.slot_off = v_.dm_->slot_off; ra.blob = (long long) v_.hits_.blob;
        ra.plan = v_.dm_->plan; ra.xq = v_.nat_xq_;
        const int64_t r = l - v_.lb_;
        ra.ring_m = v_.dm_->m_ring + r; ra.x_m = v_.dm_->m_x + (size_t) r * v_.dm_->x_stride;
        ra.xq_m = v_.dm_->m_xq + (size_t) r * v_.dm_->xq_stride;
        ra.xh = v_.dm_->ptile;
        if (ra.xh) ra.xh_m = v_.dm_->m_xh + (size_t) r * v_.dm_->xh_stride;
        ra.host_seq_m = v_.m_seq_; ra.peer_seq_m = v_.dm_->m_w;
        ra.n_x = (int) v_.dm_->xp.size();
        for (int q = 0; q < ra.n_x; ++q) {
            const DecMoe::XPeer& x = v_.dm_->xp[(size_t) q];
            ra.xres[q] = x.res + l * g.n_expert;
            ra.xring_m[q] = x.m_ring + r;
            ra.xseq_m[q] = x.m_w;
        }
        ra.ring = (uint32_t) (r + 1); ra.ctr = v_.dm_->ctr;
        ra.stats = v_.dm_->wstat;
        ra.peer_cap = 0;
        ra.rows = v_.dm_->rq != nullptr || v_.dm_->warm != nullptr;
        PdlScope pr(false);   // after the router's kernel: a plain launch
        if (glue_on) {   // the ring's work inside post's gate/up launch, released by the read's counts
            glue_ring = ra;
            glue_ring.mode = 2; glue_ring.kinds = true;
            glue_ring.pub_ctr = v_.dm_->pub + 4 * r; glue_ring.pub_target = hc_fused_pub_arrivals();
            ring_fork = false;
        } else if (pk_ring) {   // the ring beside, CUDA0's plan and rows here
            cudaEventRecord(v_.ev_ring_, cs);
            cudaStreamWaitEvent(v_.ring_hi_, v_.ev_ring_, 0);
            DmRouteArgs rp = ra;
            rp.mode = 2; rp.xq_pub = v_.dm_->xq_pub; rp.kinds = glue_on;
            {
                PdlScope pp(false);
                dec_moe_route(rp, v_.ring_hi_);
            }
            cudaEventRecord(v_.ev_ring_join_, v_.ring_hi_);
            ra.mode = 1;
            if (v_.tile_type(l) != 0) ra.xq = nullptr;   // tile layers read mixed_ directly; skip unused q8_1 rows
        }
        if (!glue_on) dec_moe_route(ra, cs);
    } else if (route_planned) {
    } else if (v_.ar_on()) {
        resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                      v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                      v_.plan_, (long long) v_.max_t_ * K, nullptr, 0, cs,
                      v_.m_plan_err_, v_.tally_ != nullptr ? v_.tally_ + l * g.n_expert : nullptr);
    } else {
        if (v_.device_plan_)   // every routed expert resident: this group's plan without the host
            resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                          v_.plan_, (long long) v_.max_t_ * K, v_.skip_,
                          (uint32_t) (l - v_.lb_ + 1), cs);
        const int32_t* layer_res = v_.hits_.d_res != nullptr ? (v_.hits_.d_res + l * g.n_expert) : nullptr;
        doorbell_publish_res(xm, v_.ids_, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                             v_.m_x_, v_.m_ids_, v_.m_seq_, cs);
    }
    stamp(l, 17);
    {
        const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                        *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
            !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
            return false;
        NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = sh_fork ? v_.sh_xq_ : v_.xq_;
        {
        try {
            PdlScope psh(false);   // the side chain's kernels follow each other
            if (sh_read)
                shared_expert_multi_rows(n, nsw, v_.sh_gate_, v_.sh_up_, v_.shared_, N, g.n_ff, sh_stream, v_.sh_hi2_,
                                         v_.ev_sh2_);
            else
                shared_expert_multi(n, xm, nsw, sh_pair ? nullptr : (const uint16_t*) wgi->data, v_.sh_gate_,
                                    v_.sh_up_, v_.sh_g_, v_.shared_, N, g.n_ff, sh_stream,
                                    sh_pair && sh_fork ? (void*) v_.ev_rg_ : nullptr);
        } catch (const std::exception& e) {
            err = std::string("verify shared expert: ") + e.what();
            return false;
        }
        if (sh_fork) cudaEventRecord(v_.ev_join_, sh_stream);
        }
    }
    // dm: the route kernel wrote nat_xq_ (q8_1 rows); a float-row layer's grouped call and a tile layer's gate/up read
    // mixed_, which stays live until post
    if (dm || v_.tile_type(l) != 0) {}
    else if (xolotl::kernels::cpu::expert_layout().native)
        native_expert_act_rows(xolotl::kernels::cpu::expert_layout().fmt[(size_t) l], xm, n, v_.nat_xq_, cs);
    else
        quantize_q8_0_scaled(xm, v_.hit_xq_, v_.hit_xs_, (int64_t) n * N, cs);
    stamp(l, 18);
    return true;
}

}  // namespace xolotl::core
