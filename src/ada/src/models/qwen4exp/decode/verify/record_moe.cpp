#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "read_ahead.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/models/qwen4exp/kernels/native_moe.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/models/qwen4exp/kernels/cvec.hpp"
#include "xolotl/models/qwen4exp/kernels/gr.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/models/qwen4exp/kernels/shared_expert.hpp"
#include "xolotl/kernels/quantize_act.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include <exception>
#include <string>

namespace xolotl::core {
using namespace verify_detail;

// post(l, group): experts, combine
bool Verifier::WindowRecorder::post(int64_t l) {
    using namespace xolotl::kernels;
    if (g.dense()) return layer_tail(l);   // the feed-forward ran in `pre`
    const int n = T;
    const uint32_t ring = (uint32_t) (l - v_.lb_ + 1);
    const int64_t cap = (int64_t) n * K, capx = (int64_t) v_.max_t_ * K;
    int32_t* pl = v_.plan_;
    const int32_t* p_counts = pl;
    const int32_t* p_start = pl + 4;
    const int32_t* p_dst = p_start + capx + 1;
    const int32_t* p_tok = p_dst + capx;
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
    const unsigned long long* p_ptr2 = p_ptr + capx;
    const int32_t* p_start2 = pl + ptr_off + 4 * capx;
    float* hit_out = v_.hit_out_;
    float* parts_out = v_.parts_;
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    // a layer of per-expert rates, all PAIR1 or all mul1 EXL3 (engine_run.cpp checks it)
    const bool v8_mul1 = xolotl::kernels::cpu::exl3_supported(lay.native ? lay.gu_type(l, 0) : -1);
    const bool v8_stq = lay.native && lay.has_per_expert(l) && v_.v8_descs_ != nullptr &&
                        (v8_mul1 || xolotl::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0)));
    const Exl3ExpertDesc* v8_layer_descs =
        v8_stq ? (const Exl3ExpertDesc*) v_.v8_descs_ + (size_t) l * (size_t) g.n_expert : nullptr;
    // the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
    // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
    auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
        // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down) or v8 per-expert EXL3 / STQ-PAIR1
        const auto& f = lay.fmt[(size_t) l];
        if (v8_layer_descs != nullptr) {
            PdlScope ps(pdl);
            exl3_expert_grouped_v8_dev(f.n_embd, f.n_ff, v8_layer_descs, v_.ids_, gp, gs, gn, p_dst, p_tok, cap, cap,
                                       (const float*) v_.nat_xq_, v_.hit_scratch_, dst_buf, cs, gy, 0.f, v8_mul1);
            return;
        }
        const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
        native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                              v_.nat_xq_, v_.hit_scratch_, dst_buf, cs, gy);
    };
    // the groups on tensor cores (kernels/moe_ffn.hpp; tile_type): every entry's bits are its own at any window size
    // or company (expert_tile.cuh), so the same entry gives the same row on every path below
    const int tty = v_.tile_type(l);
    auto tiles = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, const int32_t* gd,
                     const int32_t* gt, float* dst_buf) {
        const auto& f = lay.fmt[(size_t) l];
        xolotl::kernels::moe::Experts ex;
        ex.n_expert = (int) g.n_expert;
        ex.hidden = (int) f.n_embd;
        ex.ff = (int) f.n_ff;
        ex.type = tty;
        const xolotl::kernels::moe::TilePlan tp{gp, gs, gn, gd, gt, n * (int) K};
        uint16_t* h16 = static_cast<uint16_t*>(v_.hit_scratch_);
        xolotl::kernels::moe::gate_up_tile(ex, tp, v_.mixed_, n, v_.xh16_, h16, cs);
        xolotl::kernels::moe::down_tile(ex, tp, h16, dst_buf, cs);
    };
    // the next GDN layer's commit (and later ones while this layer waits for the CPU), and the next layer's
    // projection weights into L2 while this layer's combine waits
    auto fork_lazy = [&](int lz_blocks) {
        const bool lz_next = lazy && l + 1 < v_.le_ && (lazy_layer(l + 1) || is_qsa_layer(g, l + 1));
        if (!lz_next) return;
        GdnLazyPf pf;
        {
            const LayerView nv(wt, l + 1);
            const char* names_gdn[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"};
            const char* names_qsa[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight",
                                       "indexer.k_proj.weight", "attn_output.weight"};
            const bool qsa = is_qsa_layer(g, l + 1);
            const int nr = qsa ? 6 : 3;
            int r = 0;
            auto add = [&](const void* p, uint64_t b) {
                if (p == nullptr || (b & ~15ull) == 0) return;
                if (r == kLazyPfRanges) { note_fallback("lazy L2 prefetch list full: a range is left out", kLazyPfRanges, qsa ? 1 : 0); return; }
                pf.p[r] = p; pf.n[r++] = b & ~15ull;
            };
            for (int i = 0; i < nr; ++i) {
                const WeightRef* w = nv.get(qsa ? names_qsa[i] : names_gdn[i]);
                if (w == nullptr) continue;
                if (w->native_data != nullptr)
                    add(w->native_data, (uint64_t) iq_row_bytes(w->native_type, w->ne0) * (uint64_t) w->ne1);
                else
                    add(w->data, w->bytes);
            }
            // then the FFN read's matrices: its 8-bit copies (codes and scales are one range), the router and
            // the shared expert's gate row
            for (const char* nm : {"hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_up.weight"}) {
                const WeightRef* w = nv.get(nm);
                xolotl::kernels::Hc8View hv;
                if (w != nullptr && xolotl::kernels::hc8_view(w->data, hv)) add(hv.q, hv.bytes);
            }
            for (const char* nm : {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"}) {
                const WeightRef* w = nv.get(nm);
                if (w != nullptr) add(w->data, w->bytes);
            }
            pf.ids = v_.ids_; pf.n_ids = n * (int) K; pf.n_expert = (int) g.n_expert; pf.ptab = v_.dm_->ptab0 + l * g.n_expert;
        }
        cudaEventRecord(v_.lz_fork_, cs);
        cudaStreamWaitEvent(v_.lz_s_, v_.lz_fork_, 0);
        gdn_commit_lazy(lazy_args, v_.commit_ctl_,
                        lazy_layer(l + 1) ? (int) (gdn_idx[(size_t) (l + 1)] - gdn_first) : 0,
                        v_.dm_->tags ? v_.dm_->cseen : nullptr, ring, v_.lz_s_, lz_blocks, &pf);
        cudaEventRecord(v_.lz_join_, v_.lz_s_);
        lz_open = true;
    };
    if (dm) {   // CUDA0's entries straight into their parts rows; the other tiers are read by the combine
        stamp(l, 19);
        const auto& f = lay.fmt[(size_t) l];
        const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
        // the grouped call's activation: the layer input's float rows (the route kernel's xm) or the q8_1 rows, by the
        // layer's activation kind (as native_expert_act_rows)
        const void* gx = f.gu_act == xolotl::kernels::cpu::kNativeActF32 ? (const void*) v_.mixed_ : (const void*) v_.nat_xq_;
        DmPlan* P = v_.dm_->plan;
#if XOLOTL_CUDA_CC < 90
        fork_lazy(v_.fin_blocks_);
#endif
        if (tty != 0) {   // MXFP8: CUDA0's groups (P->counts[0]) on the tiles, from the layer input's float rows
            v_.landed_glue_ = false;
            PdlScope ps(pdl, true);   // the route's kernel finishes before the first tile launch; the tile kernels chain by PDL (moe_tile.cu)
            tiles(P->ptr, P->start, P->counts, P->dst, P->tok, parts_out);
        } else if (glue_on) {
            DmGlueArgs ga;
            ga.ids = v_.ids_; ga.ptab = v_.dm_->ptab0 + l * g.n_expert;
            ga.n_tok = n; ga.k = (int) K; ga.n_expert = (int) g.n_expert;
            ga.plan = P; ga.xq = v_.nat_xq_;
            { ga.ring_on = true; ga.ring = glue_ring; }
            if (v_.dm_->landed_pin != nullptr) {
                ga.landed = v_.dm_->landed + (l - v_.lb_);
                ga.landed_need = v_.dm_->landed + v_.dm_->rings;
                ga.landed_stop = v_.dm_->m_w + 60;
            }
            dec_moe_glue(L, ga, v_.hit_scratch_, parts_out, (int) cap, cs);
        } else if (v_.dm_->vram >= 0 && f.gu_act != xolotl::kernels::cpu::kNativeActF32) {   // the persistent kernel reads q8_1 rows
            v_.landed_glue_ = false;
            dec_moe_vram(L, P, v_.nat_xq_, v_.dm_->vscr, parts_out, v_.dm_->vsync, cs, v_.dm_->vram,
                         (int) cap);
        } else {
            v_.landed_glue_ = false;
            if (v8_layer_descs != nullptr) {
                PdlScope ps(pdl);
                exl3_expert_grouped_v8_dev(f.n_embd, f.n_ff, v8_layer_descs, v_.ids_, P->ptr, P->start, P->counts,
                                           P->dst, P->tok, cap, cap, (const float*) gx, v_.hit_scratch_, parts_out, cs, 0,
                                           0.f, v8_mul1);
            } else {
                native_expert_grouped(L, P->ptr, P->start, P->counts, P->dst, P->tok, cap, cap,
                                      gx, v_.hit_scratch_, parts_out, cs);
            }
        }
        stamp(l, 20);
        stamp(l, 21);
        stamp(l, 22);
    } else if (v_.ar_on()) {
        stamp(l, 19);
        if (tty != 0) {
            PdlScope ps(pdl);   // after the plan's kernel; the tiles wait for their inputs (moe_tile.cu)
            tiles(p_ptr, p_start, p_counts, p_dst, p_tok, parts_out);
        } else {
            grouped(p_ptr, p_start, p_counts, 0, parts_out);
        }
        stamp(l, 20);
    } else {
        if (v_.device_plan_) {   // skipped when the device planned this group (all its experts resident)
            wait_flag_ge_or(v_.m_flagA_, ring, v_.skip_, cs);
            copy_i32_from_mapped_unless(pl, v_.m_plan_, v_.plan_i32_, v_.skip_, ring, cs);
        } else {
            wait_flag_ge(v_.m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, v_.m_plan_, v_.plan_i32_, cs);
        }
        stamp(l, 19);
        if (tty != 0) tiles(p_ptr, p_start, p_counts, p_dst, p_tok, hit_out);
        else grouped(p_ptr, p_start, p_counts, 0, hit_out);
        stamp(l, 20);
        if (v_.device_plan_) wait_flag_ge_or(v_.m_flagB_, ring, v_.skip_, cs);
        else wait_flag_ge(v_.m_flagB_, ring, cs);                 // the PCIe groups are planned
        {   // stage them with a copy kernel, then point at staging (timed in a batch window: the rate the copies reach beside the pool)
            const int64_t per = kStagingBlobs;
            uint8_t* stage = v_.staging_;
            const bool timed = v_.batch_rec_ && v_.link_st_ != nullptr && !v_.prof_on_;
            if (timed) gpu_stamp(v_.link_st_ + 2 * (l - v_.lb_), 0, cs);
            fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
            if (timed) gpu_stamp(v_.link_st_ + 2 * (l - v_.lb_), 1, cs);
        }
        stamp(l, 21);
        // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (none when the
        // share is 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
        if (tty != 0) tiles(p_ptr2, p_start2, p_counts + 2, p_dst, p_tok, hit_out);
        else grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRowsHost, hit_out);
        stamp(l, 22);
        if (v_.device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
            wait_flag_ge_or(v_.m_flag_, ring, v_.skip_, cs);
            copy_or_zero_from_mapped(parts_out, v_.m_ymiss_, (long long) n * K * N,
                                     v_.skip_, ring, cs);
        } else {
            wait_flag_ge(v_.m_flag_, ring, cs);               // the CPU's share is in the mapped rows
            stamp(l, 23);
            // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
            copy_rows_from_mapped(parts_out, v_.m_ymiss_, (int64_t) n * K, N,
                                  p_dst, p_counts + 1, cs);
        }
        moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
    }
    if (!v_.prof_on_ && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr) {
        cudaStreamWaitEvent(cs, v_.ev_join_, 0);
        if (ring_fork) cudaStreamWaitEvent(cs, v_.ev_ring_join_, 0);   // the ring's launch
    }
    read_ahead(l + 1, false);
    if (dm) {
#if XOLOTL_CUDA_CC >= 90
        // forked after the routed experts and side streams finish on sm_90+ so its blocks do not hold SMs against
        // high-SMEM tile kernels, capped to half the device so the next layer's fused read can still start via PDL
        fork_lazy(std::max(1, v_.fin_blocks_ / 2));
#endif
        // the combine polls the peers' rows themselves (with further peers always: the wait counts one done word);
        // one peer's done word also ends the poll, but with further peers only a release does (word 60).  Without
        // --wait-stats it also waits for the CPU pool's word itself, with no wait launch before it.
        const bool dm_tag = v_.dm_->tags || (v_.dm_->tag && (v_.dm_->wstat == nullptr || !v_.dm_->xp.empty()));
        const volatile uint32_t* tag_done = !dm_tag ? nullptr : v_.dm_->xp.empty() ? v_.dm_->m_w + 16 : v_.dm_->m_w + 60;
        if (!v_.dm_->tags) {
            PdlScope pw(false);
            dec_moe_wait(v_.dm_->plan, v_.dm_->m_w + 16, v_.m_flag_, ring, cs, v_.dm_->wstat, (int) l, true, dm_tag);
        }   // true: the combine is the wait's programmatic dependent
        stamp(l, 23);
        try {
            dec_moe_combine(v_.parts_, v_.dm_->m_rows, v_.m_ymiss_, v_.dm_->plan, v_.w_, v_.shared_, v_.bo_, N, K, n, nullptr, nullptr,
                            ring, cs, !v_.dm_->tags, tag_done, v_.dm_->tags ? v_.m_flag_ : nullptr, v_.dm_->cseen,
                            sh_read ? v_.sh_g_ : nullptr);
        } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
    } else if (n <= comb_columns(l + 1) && l + 1 < v_.le_ && !cvec().covers(l) && !abl_bank_covers(l) && dec_hc && K <= 16) {
        // a narrow window: the next layer's first read forms it (flush_comb when that read does not apply it); a
        // wide window keeps the kernel, whose work the read would repeat per token
        comb_def = true;
    } else if (n > 1) {   // one launch for the window's rows
        try {
            PdlScope pc(pdl);   // after the experts' last kernel
            native_moe_combine_multi(v_.parts_, v_.w_, v_.shared_, v_.bo_, N, K, n, cs);
        } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
    } else
    for (int t = 0; t < T; ++t) {
        MoEBuffers mb = ss.moe;
        mb.weights = v_.w_ + t * K; mb.shared = v_.shared_ + t * N;
        if (!moe_combine_parts(g, l, K, mb, v_.parts_ + (size_t) t * K * N, v_.bo_ + t * N, cs, err)) return false;
    }
    stamp(l, 24);
    return layer_tail(l);
}

bool Verifier::WindowRecorder::fp8_read(int64_t l) const {
    const WeightRef* wd = l < g.n_layers ? LayerView(wt, l).get("hc_attn_down.weight") : nullptr;
    return wd != nullptr && N == 2048 && xolotl::kernels::hc_fp8_mix_has(wd->data);
}

// the widest window whose combine layer l's first read forms once a token: the FP8 read's stream route, else one token
int Verifier::WindowRecorder::comb_columns(int64_t l) const {
    return fp8_read(l) ? xolotl::kernels::kHcFp8StreamColumns : 1;
}

// Without programmatic dependents a kernel's weights start to load only with the kernel, and the memory idles through the
// short dependent kernels before it.  So a side branch reads what a half takes whatever is routed: a mixer's from its
// hyper-connection read on, an FFN's beside its mixer.  Only beside FP8 rows: the int8 rows' read leaves an SM no shared
// memory for l2_read, and the two would wait for each other.
void Verifier::WindowRecorder::read_ahead(int64_t l, bool ffn) {
    if (!v_.read_ahead_on() || cs != v_.cs_ || l >= v_.le_ || !fp8_read(l)) return;
    cudaEventRecord(v_.ra_fork_, cs);
    cudaStreamWaitEvent(v_.ra_s_, v_.ra_fork_, 0);
    xolotl::kernels::l2_read(read_ahead_half(wt, l, is_qsa_layer(g, l), ffn, v_.read_ahead_bytes_), v_.ra_s_);
    cudaEventRecord(v_.ra_join_, v_.ra_s_);
    ra_open = true;
}

void Verifier::WindowRecorder::flush_comb() {
    comb_def = false;
    xolotl::kernels::native_moe_combine_multi(v_.parts_, v_.w_, v_.shared_, v_.bo_, g.n_embd, K, T, cs);
}

// --ablate: the directions out of a half's output (0: the mixer's, 1: the feed-forward's), before the write into the streams
void Verifier::WindowRecorder::project(int64_t l, int half) {
    const xolotl::kernels::Abl a = xolotl::kernels::abl_bank(l);
    if (a.q == nullptr) return;
    xolotl::kernels::PdlScope plain(false);
    xolotl::kernels::abl_project(v_.bo_, nullptr, (int) T, (int) g.n_embd, a.q, a.k, half == 0 ? a.s0 : a.s1, cs);
}

// the layer's output is written (the last layer's, when the head does not fuse it) and a control vector applied
bool Verifier::WindowRecorder::layer_tail(int64_t l) {
    using namespace xolotl::kernels;
    const int n = T;
    project(l, 1);
    if (l == g.n_layers - 1) {
        if (!fuse_head_gr) {
            for (int t = 0; t < T; ++t) gr_write(Rt(t), v_.bo_ + t * N, v_.inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(0), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        }
    } else if (cvec().covers(l)) {
        cvec_apply(Rt(0), l, n, HC * N, v_.bo_, N, v_.inj2_, HC, true, cs);
    }
    return true;
}

// a dense model's feed-forward: gate and up on the ffn read's rows, silu(gate) * up, down, into the layer's output
bool Verifier::WindowRecorder::dense_ffn(int64_t l, const LayerView& v) {
    using namespace xolotl::kernels;
    const int n = T;
    const WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                    *wd = need(v, "ffn_down.weight", err);
    if (!wg || !wu || !wd) return false;
    if (!native_of(wg, v.name("ffn_gate.weight"), err) || !native_of(wu, v.name("ffn_up.weight"), err) ||
        !native_of(wd, v.name("ffn_down.weight"), err))
        return false;
    NativeSharedWeights nsw;
    nsw.gate_type = wg->native_type; nsw.gate_data = wg->native_data;
    nsw.up_type = wu->native_type; nsw.up_data = wu->native_data;
    nsw.down_type = wd->native_type; nsw.down_data = wd->native_data;
    nsw.q8_1 = v_.xq_;
    try {
        PdlScope psh(false);
        native_quantize_q8_1(v_.mixed_, v_.xq_, (int) N, n, cs);
        shared_expert_multi_rows(n, nsw, v_.sh_gate_, v_.sh_up_, v_.bo_, N, g.n_ff, cs);
    } catch (const std::exception& e) {
        err = std::string("verify dense feed-forward: ") + e.what();
        return false;
    }
    stamp(l, 18);
    return true;
}

}  // namespace xolotl::core
