// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "xolotl/core/device.hpp"
#include "xolotl/ggml/ggml.h"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/adapter.hpp"
#include "models/deepseek41/prefill.hpp"

#include "xolotl/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/models/deepseek41/kernels.hpp"
#include "xolotl/models/deepseek41/prefill_index.hpp"
#include "xolotl/prefill/moe_mmq.hpp"
#include "xolotl/prefill/peer_share.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_internal.hpp"
#include "models/deepseek41/prompt_record.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "xolotl/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <type_traits>
#include <utility>

namespace xolotl::models::deepseek41 {
namespace {

constexpr int kTypeBF16 = 30;   // ggml's, which the vendored header lacks

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int kMinSplitShareTokens = 128;
constexpr uint64_t kSplitShareHeadroom = 128ull << 20;

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const ops[2], void* const stream[2], int cap)
        : m_(m), g_(m.geo()), cap_(cap) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        xcut_ = m_.split_at();
        for (int c = 0; c < nc_; ++c) {
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            dev_[c] = m_.card_device(c);
        }
    }
    ~PrefillImpl() override {
        sync_streams();
        close_split_shares();
        finish_reads(ahead_);
        for (int il = 0; il < g_.n_layers && (size_t) il * 3 + 2 < ev_.size(); ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (ev_[(size_t) il * 3 + q]) cudaEventDestroy(ev_[(size_t) il * 3 + q]);
        }
        if (!ev_.empty() && ev_.back()) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_.back());
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].batch_open) op_[c]->close_batch();
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);   // a copy still landing reads rows_all
            for (void* p : cd_[c].allocs) cudaFree(p);
            for (cudaEvent_t e : cd_[c].wait_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : cd_[c].stage_host)
                if (e) cudaEventDestroy(e);
            if (cd_[c].stage_free) cudaEventDestroy(cd_[c].stage_free);
            if (cd_[c].stage_ready) cudaEventDestroy(cd_[c].stage_ready);
            if (cd_[c].stage_raw) cudaFree(cd_[c].stage_raw);
            if (cd_[c].stage_st) cudaStreamDestroy(cd_[c].stage_st);
            cd_[c].ffn.reset();
        }
        if (ev_link_) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_link_);
        }
        if (ev_in_) {
            core::OnDevice here(dev_[1]);
            cudaEventDestroy(ev_in_);
        }
        if (h_x_) cudaFreeHost(h_x_);
        if (h_c_) cudaFreeHost(h_c_);
    }

    bool init(std::string& err) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_[0], dev_[1]);
            peer_ = can != 0;
            if (!peer_ && dev_[0] != dev_[1]) {
                if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                    cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                    err = "out of pinned memory for the split hand-off";
                    return false;
                }
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err);
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            // Alias buffers with strictly disjoint single-stream layer lifetimes (19*C*n -> 11*C*n):
            // - kv_dev [5*C*n] is live only in Engram (before attention); x2 [4*C*n] and attn/moe [C*n] live strictly after it.
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur dies at ffn hc_pre_rms_norm before sh is written by shared FFN.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, C * 5 * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
            if (ok) {
                cd.x2 = cd.kv_dev;
                cd.attn = cd.kv_dev + C * 4 * n;
                cd.moe = cd.attn;
                cd.sh = cd.cur;
                cd.sum = cd.normed;
            }
            if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
                cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
                err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
                return false;
            }
            // the host slots and rows_all start out free
            cudaEventRecord(cd.stage_host[0], cd.stage_st);
            cudaEventRecord(cd.stage_host[1], cd.stage_st);
            cudaEventRecord(cd.stage_free, st_[c]);
            const EngramInfo& en0 = m_.pack().engram;
            if (!en0.layers.empty()) {
                cd.stage_raw_bytes = (size_t) cap_ * (size_t) en0.hash.n_cols() * en0.row_bytes;
                if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                    err = "out of device memory for the Engram rows";
                    return false;
                }
            }
            cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
            for (cudaEvent_t& e : cd.wait_ev)
                if (cudaEventCreate(&e) != cudaSuccess) {
                    err = "cannot create a CUDA event";
                    return false;
                }
        }
        ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
        for (int il = 0; il < g_.n_layers; ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                    err = "deepseek41: cannot create prefill timing events";
                    return false;
                }
        }
        {
            core::OnDevice here(dev_[0]);
            if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
        }
        if (nc_ > 1) {
            {
                core::OnDevice here(dev_[0]);
                if (cudaEventCreate(&ev_link_) != cudaSuccess) ev_link_ = nullptr;
            }
            {
                core::OnDevice here(dev_[1]);
                if (cudaEventCreate(&ev_in_) != cudaSuccess) ev_in_ = nullptr;
            }
            if (!ev_link_ || !ev_in_) {
                err = "cannot create a CUDA event";
                return false;
            }
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const model::PrefillCallbacks& callbacks,
             const int32_t* next_tokens = nullptr, int next_n = 0,
             const model::PrefillImageSpan* images = nullptr, int n_images = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        if (n_images <= 0) return run_rows(tokens, {}, n, pos0, hist, err, callbacks, next_tokens, next_n);
        std::vector<int32_t> ids(tokens, tokens + n);
        std::vector<RowRun> pictures;
        for (int i = 0; i < n_images; ++i) {
            const model::PrefillImageSpan& p = images[i];
            const int64_t at = p.pos - pos0;
            if (!p.rows || p.n_rows <= 0 || at < 0 || at + p.n_rows > n || (!pictures.empty() && at < pictures.back().at + pictures.back().n)) {
                err = "deepseek41: a picture's rows lie outside the text they were sent with";
                return false;
            }
            pictures.push_back({(int) at, p.n_rows, p.rows});
            std::fill_n(ids.begin() + at, p.n_rows, -1);   // a dead id for the n-gram hash
        }
        return run_rows(ids.data(), pictures, n, pos0, hist, err, callbacks, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                        const model::PrefillCallbacks& callbacks) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        const std::vector<int32_t> dead((size_t) std::max(n, 0), -1);
        return run_rows(dead.data(), {{0, n, rows}}, n, pos0, hist, err, callbacks);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens, bool allow_skip = true) override {
        if (nc_ < 2 || dev_[0] == dev_[1] || total_tokens < kMinSplitShareTokens) return;
        if (split_share_[0] || split_share_[1] || split_stq_[0] || split_stq_[1]) {
            if (!split_share_skip_ || allow_skip) return;
            close_split_shares();
        }
        const size_t slot = m_.prompt_host().slot;
        if (slot == 0) return;
        bool all_exl3 = !m_.pack().experts.empty();
        bool any_exl3 = false;
        uint64_t max_stq_blob[2] = {0, 0};
        for (size_t il = 0; il < m_.pack().experts.size(); ++il) {
            const ExpertLayer& e = m_.pack().experts[il];
            bool exl3 = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
            if (!exl3)
                for (int t : e.expert_gu_type)
                    if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { exl3 = true; break; }
            if (exl3) {
                any_exl3 = true;
                const int c = m_.card_of((int) il);
                for (int i = 0; i < g_.n_expert; ++i)
                    max_stq_blob[(size_t) c] = std::max<uint64_t>(max_stq_blob[(size_t) c], e.blob_size(i));
            } else {
                all_exl3 = false;
            }
        }
        const double macs = 3.0 * (double) g_.n_embd * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(dev_[0]), core::device_rates(dev_[1])};
        prefill::ShareRates rates[2]{};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            rates[c].link0 = rm.link_bytes;
            rates[c].link1 = rp.link_bytes;
            rates[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = rm.sm_hz;
        }
        uint64_t floor_c[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
        }
        if (any_exl3) {
            const int max_t = std::min(cap_, total_tokens);
            for (int c = 0; c < 2; ++c) {
                if (max_stq_blob[c] == 0) continue;
                std::string te;
                if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer()) continue;
                const int p = 1 - c;
                StqPeerPrefill::Dims d;
                d.main_device = dev_[c];
                d.peer_device = dev_[p];
                d.n_embd = g_.n_embd;
                d.n_ff = g_.n_ff_exp;
                d.max_tokens = max_t;
                d.max_rows = (int64_t) max_t * g_.n_used;
                d.max_blob_bytes = (size_t) max_stq_blob[c];
                d.peer_reserve_bytes = std::max(kSplitShareHeadroom, floor_c[p]);
                d.enable_reduce = true;
                d.allow_fp16_x = true;
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string ignore;
                if (!sp->open(d, ignore)) continue;
                split_stq_[c] = std::move(sp);
                if (cd_[c].ffn) cd_[c].ffn->set_split_stq(split_stq_[c].get(), rates[c]);
            }
            if (split_stq_[0] || split_stq_[1])
                xolotl::log::info("xolotl deepseek41",
                                  "split prompt StqPeerPrefill: card 0->1 %s%s, card 1->0 %s%s (up to %d tokens)",
                                  split_stq_[0] ? "active" : "off",
                                  (split_stq_[0] && split_stq_[0]->has_reduce()) ? "+reduce" : "",
                                  split_stq_[1] ? "active" : "off",
                                  (split_stq_[1] && split_stq_[1]->has_reduce()) ? "+reduce" : "", max_t);
        }
        if (all_exl3) return;
        const int max_t = std::min(cap_, total_tokens);
        const int yl = allow_skip ? skip_layer() : -1;
        const int64_t past_yl = yl > 0 ? (int64_t) (g_.n_layers - yl) * (kWindow - 1) + kWindow : (int64_t) cap_;
        int max_t_c[2] = {max_t, max_t};
        uint64_t ahead_need[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            if (yl > 0 && m_.tier_lo(c) >= yl)
                max_t_c[c] = std::min<int>(max_t, (int) std::min<int64_t>(cap_, past_yl));
            if ((int64_t) max_t_c[c] * (int64_t) g_.n_used >= prefillp::kAheadPairs)
                ahead_need[c] = prefillp::ahead_bytes(m_.prompt_dims());
        }
        const auto make_dims = [&](int lexp, int lrows, int bufs, int stage_bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_embd;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = lexp;
            d.launch_rows = lrows;
            d.stage_bufs = stage_bufs;
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = xolotl::prefill::mmq::q8_bytes(cap_, g_.n_embd);
            d.max_tokens = cap_;
            d.max_rows = (int64_t) cap_ * g_.n_used;
            d.n_expert = g_.n_expert;
            return d;
        };
        const auto try_open = [&](int c, int lexp, int lrows, int bufs) -> bool {
            const int p = 1 - c;
            const uint64_t base_peer_keep = ahead_need[p] + std::max(kSplitShareHeadroom, floor_c[p]);
            const uint64_t need_main = xolotl::prefill::mmq::q8_bytes(2048, g_.n_embd) + ahead_need[c] +
                                       std::max(kSplitShareHeadroom, floor_c[c]);
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev_[p], free_p, tot, why) || !core::device_memory(dev_[c], free_m, tot, why) ||
                free_m < need_main)
                return false;
            const int min_sb = std::min(bufs, 2);
            const prefill::PeerShare::Dims d0 = make_dims(lexp, lrows, bufs, 0), d1 = make_dims(lexp, lrows, bufs, 1);
            const uint64_t base = prefill::PeerShare::peer_bytes(d0, dev_[p]);
            const uint64_t per_sb = prefill::PeerShare::peer_bytes(d1, dev_[p]) - base;
            const uint64_t acc_keep = (uint64_t) max_t_c[c] * (uint64_t) g_.n_embd * 4 + (32ull << 20);
            const uint64_t fixed_p = base + base_peer_keep;
            int sb = min_sb;
            if (per_sb > 0 && free_p > fixed_p + acc_keep + (uint64_t) min_sb * per_sb) {
                const DevTensor* qb = m_.tensor(m_.tier_lo(c), "attn_q_b.weight");
                const double pre_cyc = (qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8 : prefillp::kPreRouteCycles;
                const double lead_s = rates[c].sm_hz0 > 0 ? (double) max_t_c[c] * pre_cyc / rates[c].sm_hz0 : 0.0;
                const int lead_g = (d1.group_bytes > 0 && rates[c].link1 > 0)
                                       ? (int) std::ceil(lead_s * rates[c].link1 / (double) d1.group_bytes) + 2 : min_sb;
                const int max_sb = std::max(min_sb, std::min(prefill::PeerShare::kMaxStageBufs, (g_.n_expert + lexp - 1) / lexp));
                const int room_g = (int) std::min<uint64_t>((free_p - fixed_p - acc_keep) / per_sb, (uint64_t) max_sb);
                sb = std::clamp(std::min(lead_g, room_g), min_sb, max_sb);
            }
            const prefill::PeerShare::Dims d = make_dims(lexp, lrows, bufs, sb);
            if (free_p < prefill::PeerShare::peer_bytes(d, dev_[p]) + base_peer_keep) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev_[c], dev_[p], d, ignore)) return false;
            split_share_[c] = std::move(sh);
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(split_share_[c].get(), rates[c]);
            return true;
        };
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (!try_open(c, 6, 2048, 3)) (void) try_open(c, 6, 1024, 2);
        }
        split_share_skip_ = allow_skip;
        if (split_share_[0] || split_share_[1])
            xolotl::log::info("xolotl deepseek41", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_);
    }

    void close_split_shares() override {
        if (!split_share_[0] && !split_share_[1] && !split_stq_[0] && !split_stq_[1]) return;
        sync_streams();
        for (int c = 0; c < nc_; ++c) {
            if (cd_[c].ffn) {
                cd_[c].ffn->set_split_share(nullptr, {});
                cd_[c].ffn->set_split_stq(nullptr, {});
            }
        }
        split_share_[0].reset();
        split_share_[1].reset();
        split_stq_[0].reset();
        split_stq_[1].reset();
        split_share_skip_ = false;
    }

    bool left_rows() const override { return left_rows_; }

    // The first ratio-1 layer when it is the last to own compressed rows and no Engram sits past it, else -1.
    int skip_layer() const {
        if (!m_.tiers().prompt_skip || record_ || means_) return -1;
        int yl = -1;
        for (int il = 0; il < g_.n_layers && yl < 0; ++il)
            if (g_.compress_ratio[(size_t) il] == 1) yl = il;
        if (yl <= 0) return -1;
        for (int il = yl; il < g_.n_layers; ++il)
            if (g_.compress_ratio[(size_t) il] != 1) return -1;
        for (int l : m_.pack().engram.layers)
            if (l >= yl) return -1;
        return yl;
    }

    /// Rows [at, at + n) of a read: a picture's embeddings, or text (rows == nullptr).
    struct RowRun {
        int at = 0, n = 0;
        const float* rows = nullptr;
    };

    // `pictures`: the runs that are embeddings, in order; their tokens are -1.
    bool run_rows(const int32_t* tokens, const std::vector<RowRun>& pictures, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const model::PrefillCallbacks& callbacks,
                  const int32_t* next_tokens = nullptr, int next_n = 0) {
        if (pos0 == 0) {
            cancel_ahead();
            hist.clear();
            for (int c = 0; c < nc_; ++c) op_[c]->reset();
        }
        if ((int64_t) hist.size() != pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        for (int off = 0; off < n; off += cap_) {
            const int T = std::min(cap_, n - off);
            err_.clear();
            const int rem = n - off - T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (rem > 0) {
                next_ptr = tokens + off + T;
                next_T = std::min(cap_, rem);
            } else if (next_tokens && next_n > 0) {
                next_ptr = next_tokens;
                next_T = std::min(cap_, next_n);
            }
            // the chunk's rows as runs of text and of picture
            std::vector<RowRun> runs;
            int at = 0;
            for (const RowRun& p : pictures) {
                const int a = std::max(p.at - off, 0), b = std::min(p.at + p.n - off, T);
                if (a >= b) continue;
                if (a > at) runs.push_back({at, a - at, nullptr});
                runs.push_back({a, b - a, p.rows + (size_t) (off + a - p.at) * g_.n_embd});
                at = b;
            }
            if (at < T) runs.push_back({at, T - at, nullptr});
            core::progress_at("deepseek41 prefill: preparing chunk from token", pos0 + off);
            // Queued layer ticks borrow this call's live callback until the streams finish.
            struct DrainOnFailure {
                PrefillImpl* owner;
                ~DrainOnFailure() { if (owner) owner->sync_streams(); }
            } drain{this};
            if (!chunk(tokens + off, runs, T, pos0 + off, off, hist, next_ptr, next_T, callbacks.live)) {
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            drain.owner = nullptr;
            if (callbacks.progress) callbacks.progress(off + T);
            if (callbacks.stop && callbacks.stop()) {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                break;
            }
        }
        return true;
    }

private:
    // The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
    // holds the reader's pointer into it.
    struct EngramReads {
        int64_t pos0 = -1;
        int T = 0;
        uint64_t hash = 0;
        int set = -1;
        std::vector<ngram::PleReader::Ticket> tickets;
        std::vector<uint8_t> open;
    };

    static uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0,
                                       const std::vector<int32_t>& hist) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix((uint64_t) pos0);
        mix((uint64_t) T);
        const int np = n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            const int32_t p = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
            mix((uint32_t) p);
        }
        for (int t = 0; t < T; ++t) mix((uint32_t) tokens[t]);
        return h;
    }

    /// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
    /// wait at the layer that reads the rows.
    struct EngramTiming {
        double io = 0, dequant = 0, host = 0, wait = 0;
    };

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Reads into the set `other` does not hold.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        finish_reads(r);
        r.pos0 = pos0;
        r.T = T;
        r.hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        r.set = other.set == 0 ? 1 : 0;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 1);
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            std::vector<int32_t> ids((size_t) T * n_cols);
            engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
            std::vector<uint32_t> rows(ids.begin(), ids.end());
            r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
        }
    }

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32`)
    // crosses as its own bytes and is dequantized there; any other expands on the CPU into two pinned pieces, a piece's
    // slot refilled only once its own copy is done. The layer's stream waits on stage_ready where it reads the rows;
    // the work waits on stage_free, the previous user of rows_all.
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t) {
        Card& cd = cd_[(size_t) card];
        core::OnDevice here(dev_[(size_t) card]);
        const size_t nr = (size_t) T * (size_t) n_cols;
        const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;   // rows one host piece holds
        float* const base = host_->engram_rows;
        cur.open[k] = 0;
        const auto io0 = std::chrono::steady_clock::now();
        if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
        t.io += ms_since(io0, std::chrono::steady_clock::now());
        const size_t raw_bytes = nr * en.row_bytes;
        DS_CUDA(cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0));
        if (nr > 0 && en.row_values == 256 && en.row_bytes == kernels::iq_row_bytes(en.type, 256) &&
            kernels::embed_type_supported(en.type) && raw_bytes <= cd.stage_raw_bytes) {
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
            const size_t np = std::min(piece, nr - p0);
            float* const rows_f = base + (q & 1) * piece * 256;
            const auto slot0 = std::chrono::steady_clock::now();
            DS_CUDA(cudaEventSynchronize(cd.stage_host[q & 1]));
            auto dequant = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    engram_row_f32(en.type, en.row_values, raw(cur, k) + (p0 + r) * en.row_bytes, rows_f + r * 256);
            };
            const auto dq0 = std::chrono::steady_clock::now();
            {
                std::vector<std::thread> th;
                const size_t step = np / kEngramThreads + 1;
                for (size_t r0 = step; r0 < np; r0 += step) th.emplace_back(dequant, r0, std::min(np, r0 + step));
                dequant(0, std::min(np, step));
                for (std::thread& th0 : th) th0.join();
            }
            const auto dq1 = std::chrono::steady_clock::now();
            t.dequant += ms_since(dq0, dq1);
            DS_CUDA(cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float), cudaMemcpyHostToDevice,
                                    cd.stage_st));
            DS_CUDA(cudaEventRecord(cd.stage_host[q & 1], cd.stage_st));
            t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
        }
        DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
        return true;
    }

    std::vector<prefill_detail::Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    static constexpr size_t kEngramThreads = 8;

    using Card = prefill_detail::Card;

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        cudaStreamSynchronize(st_[0]);
        if (nc_ > 1) cudaStreamSynchronize(st_[1]);
    }

    // The chunk's rows and the last FFN's pre-mix cross to card 1, which runs layer `xcut_` on from here: over the
    // peer link where the cards reach each other's memory, or on one device (--diag-gpu-same) as a plain
    // device-to-device copy behind card 0's stream, or through pinned staging when neither works. Card 0's part is
    // whole before the copy starts; the chunk syncs both streams at its end, so the staging is free again next chunk.
    bool hand_off(int T, float*& pre_prev) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) T * kHcMult * n * sizeof(float), czb = (size_t) T * kHcCoef * sizeof(float);
        Card& a = cd_[0];
        Card& b = cd_[1];
        const int pf = (xcut_ - 1) & 1;   // the parity of the layer whose FFN mix card 0 last wrote
        float* const ca = a.coef_f[pf];
        float* const cb = b.coef_f[pf];
        if (peer_ || dev_[0] == dev_[1]) {
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaEventRecord(ev_link_, st_[0]));   // card 0's part, queued to here
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaStreamWaitEvent(st_[1], ev_link_, 0));
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));   // card 1's part of the chunk starts here
            for (int q = 0; q < 2; ++q) {
                const float* src = q ? ca : a.x;
                float* dst = q ? cb : b.x;
                const size_t bytes = q ? czb : xb;
                if (peer_)
                    DS_CUDA(cudaMemcpyPeerAsync(dst, dev_[1], src, dev_[0], bytes, st_[1]));
                else
                    DS_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_[1]));
            }
        } else {   // no link: out to pinned staging, drained, then in on card 1's stream
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaMemcpyAsync(h_x_, a.x, xb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaMemcpyAsync(h_c_, ca, czb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaStreamSynchronize(st_[0]));   // the staging is whole before card 1 reads it
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));
            DS_CUDA(cudaMemcpyAsync(b.x, h_x_, xb, cudaMemcpyHostToDevice, st_[1]));
            DS_CUDA(cudaMemcpyAsync(cb, h_c_, czb, cudaMemcpyHostToDevice, st_[1]));
        }
        pre_prev = cb;   // card 1 reads its own copy of the mix
        return true;
    }

    // `runs`: the chunk's rows in order, text or a picture's embeddings.
    // `next` and `next_T`: the chunk after this one, whose Engram reads start now.
    bool chunk(const int32_t* tokens, const std::vector<RowRun>& runs, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T, const std::function<void(int)>& live) {
        const size_t n = (size_t) g_.n_embd;
        std::string err;
        bool text = false, pictures = false;
        for (const RowRun& q : runs) (q.rows ? pictures : text) = true;
        const size_t hist_before = hist.size();
        struct HistRollback {
            std::vector<int32_t>& h;
            size_t before;
            bool commit = false;
            ~HistRollback() {
                if (!commit) h.resize(before);
            }
        } rollback{hist, hist_before, false};

        hist.insert(hist.end(), tokens, tokens + T);

        // Engram rows for every Engram layer: this chunk's were requested a chunk ago, so their SSD reads overlapped it
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        EngramReads cur;
        struct Close {
            PrefillImpl* s;
            EngramReads* r;
            ~Close() { s->finish_reads(*r); }
        } close_reads{this, &cur};
        if (!en.layers.empty() && text) {
            const uint64_t cur_hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
            if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
                cur = std::move(ahead_);
                ahead_ = EngramReads{};
            } else {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                issue_reads(cur, ahead_, tokens, T, pos0, hist);
            }
            if (next && next_T > 0) issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
        }

        // embeddings (the first layer is card 0's): the CPU's threads fetch the rows a piece at a time, the card repeats them into its four streams
        {
            core::OnDevice here(dev_[0]);
            const int rows = prefillp::kEmbedRows * kHcMult;
            float* const emb = host_->embed.data();
            for (int t0 = 0; t0 < T; t0 += rows) {
                const int nt = std::min(rows, T - t0);
                const int nth = std::clamp(nt / 64, 1, (int) kEngramThreads);
                std::vector<std::string> errs((size_t) nth);
                const auto fetch = [&](int w) {
                    size_t at = 0;   // the run row t lies in
                    for (int i = (int) ((int64_t) nt * w / nth), end = (int) ((int64_t) nt * (w + 1) / nth); i < end; ++i) {
                        const int t = t0 + i;
                        while (t >= runs[at].at + runs[at].n) ++at;
                        float* const row = emb + (size_t) i * n;
                        if (const float* e = runs[at].rows) std::copy_n(e + (size_t) (t - runs[at].at) * n, n, row);
                        else if (!m_.embedding_row(tokens[t], row, errs[(size_t) w])) return;
                    }
                };
                {
                    std::vector<std::thread> th;
                    for (int w = 1; w < nth; ++w) th.emplace_back(fetch, w);
                    fetch(0);
                    for (std::thread& q : th) q.join();
                }
                for (const std::string& e : errs)
                    if (!e.empty()) return fail(e);
                float* const x = cd_[0].x + (size_t) t0 * kHcMult * n;
                const size_t row = n * sizeof(float), pitch = kHcMult * row;
                DS_CUDA(cudaMemcpy2DAsync(x, pitch, emb, row, row, (size_t) nt, cudaMemcpyHostToDevice, st_[0]));
                for (int q = 1; q < kHcMult; ++q)
                    DS_CUDA(cudaMemcpy2DAsync(x + (size_t) q * n, pitch, x, pitch, row, (size_t) nt, cudaMemcpyDeviceToDevice, st_[0]));
                DS_CUDA(cudaStreamSynchronize(st_[0]));
            }
        }

        // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
        const int yl = skip_layer();
        const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
        const int n_run = cut == T ? yl + 1 : g_.n_layers;
        {
            std::vector<int> layer_tokens((size_t) (cut == T ? yl : g_.n_layers));
            for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
            // the FFNs take their card's layers in its order: card 0's entries are layer 0 up, card 1's the cut up
            const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
            if (cd_[0].ffn && n0 > 0)
                cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin(), layer_tokens.begin() + (ptrdiff_t) n0));
            if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
                cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
        }

        EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
        // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
        // Picture rows get none: a chunk of nothing else stages and times nothing.
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, !text);
        std::vector<uint8_t> staged(en.layers.size(), 0);
        const auto next_unstaged = [&]() {
            for (size_t i : eng_order)
                if (!staged[i]) return i;
            return en.layers.size();
        };
        const auto stage_one = [&](size_t k) -> bool {
            if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing)) return false;
            staged[k] = 1;
            return true;
        };
        // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
        // once the staged one has been used, or its copies would land under the layer still reading them.
        bool held[2] = {false, false};
        const auto stage_ahead = [&](int il) -> bool {
            const size_t nk = next_unstaged();
            if (nk >= en.layers.size() || en.layers[nk] == il) return true;
            const int c = m_.card_of(en.layers[nk]);
            if (held[c] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
            if (!stage_one(nk)) return false;
            held[c] = true;
            return true;
        };
        float* pre_prev = nullptr;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        const int K = g_.n_used;
        // XOLOTL_PROMPT_PRIOR=LAMBDA (changes the output; off): the rows choose their experts as if every one that needs no drive
        // read had LAMBDA more, as --route-prior does for the cards' while writing
        static const float near_prior = [] { const char* e = std::getenv("XOLOTL_PROMPT_PRIOR"); return e ? std::clamp((float) std::atof(e), 0.0f, 16.0f) : 0.0f; }();
        core::ExpertTier* lean = nullptr;
        if (near_prior > 0 && nc_ == 1) {
            std::string ne;
            lean = op_[0]->expert_tier(ne);
            // XOLOTL_PROMPT_PRIOR_CARDS=N: the cards' experts get N times the RAM's lean
            static const int cards = [] { const char* e = std::getenv("XOLOTL_PROMPT_PRIOR_CARDS"); return e ? std::clamp(std::atoi(e), 1, 8) : 1; }();
            if (lean && !lean->publish_near(st_[0], cards)) lean = nullptr;
            static bool told = false;
            if (lean && !told) xolotl::log::warn("xolotl deepseek41", "XOLOTL_PROMPT_PRIOR=%g: prompts lean away from the experts only the drive has; this changes the output", near_prior);
            told = true;
        }

        // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
        // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        PromptRecord* const rec = pictures ? nullptr : record_.get();
        if (rec) rec->begin(tokens, T, pos0);
        StateMeans* const means = !pictures && means_ && means_->begin(tokens, T) ? means_ : nullptr;
        // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
        ticks_.resize((size_t) n_run);
        for (int il = 0; il < n_run; ++il) {
            core::progress_at("deepseek41 prefill: submitting layer", il, pos0);
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            if (nc_ > 1 && il == xcut_ && !hand_off(T, pre_prev)) return false;   // the layers from here run on card 1
            // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
            // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
            if (text && !stage_ahead(il)) return false;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il || !text) continue;
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                cudaEventRecord(cd.wait_ev[2 * k], st);
                DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                const int in = n_cols * 256;
                if (kvw->type == kTypeBF16 && T >= 256 && cd.ffn && cd.ffn->dense_rows_bf16((const uint16_t*) kvw->ptr, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)) {
                } else if (kvw->type == kTypeBF16 && T > 8 && in % 32 == 0)   // one product: eight rows at a time read all of W for each eight
                    gemm_bf16((const uint16_t*) kvw->ptr, cd.rows_all, T, in, (int) (5 * n), cd.kv_dev, st);
                else if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nc = std::min(8, T - t0);
                    dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                             (int) (5 * n), nc, st);
                }
                EngramArgs ea;
                ea.n_embd = (int) n;
                for (const RowRun& q : runs)   // picture rows get no Engram contribution
                    if (!q.rows)
                        engram_apply(cd.kv_dev + (size_t) q.at * 5 * n, (const float*) gw->ptr, nullptr, q.n, ea, cd.x + (size_t) q.at * kHcMult * n, st);
                DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
                held[card] = false;
                if (!stage_ahead(il)) return false;
            }

            // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
            const int r0 = yl > 0 && il > yl ? cut : 0;
            const int r1 = yl > 0 && il >= yl ? cut : 0;
            const int Ta = T - r0, Tf = T - r1;
            if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
            if (const int slot = rec ? PromptRecord::slot(il) : -1; slot >= 0) {   // cur is free until the mixes write it
                dspark_hc_mean(cd.x, T, (int) n, cd.cur, (int) n, st);
                rec->rows(slot, cd.cur, st);
            }
            if (means) {
                dspark_hc_mean(cd.x, T, (int) n, cd.cur, (int) n, st);
                means->rows(il, cd.cur, st);
            }
            // attention sublayer
            hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                            wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                                cd.cur + (size_t) r0 * n, cd.normed + (size_t) r0 * n, st);
            } else {
                hc_pre_first(cd, T, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
            if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n, cd.attn + (size_t) r1 * n, (int) n, st, err))
                return fail(err);
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (Tf > 0) {
                dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
                hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x2 + (size_t) r1 * 4 * n, st);

                // FFN sublayer
                float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
                hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
                hc_pre_rms_norm(cd.x2 + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                                cd.cur + (size_t) r1 * n, cd.normed + (size_t) r1 * n, st);
                const float* nx = cd.normed + (size_t) r1 * n;
                const bool wide = Tf >= 256 && n % 32 == 0;
                if (lean) {
                    ra.prior = near_prior;
                    ra.held = lean->near_tabs(il);
                }
                if (wide) kernels::f32_rows_dot(nx, wf(il, "ffn_gate_inp.weight"), cd.rlogits, Tf, g_.n_expert, (int64_t) n, st);
                for (const RowRun& q : runs) {
                    const int a = std::max(q.at, r1) - r1, nq = q.at + q.n - r1 - a;
                    if (nq <= 0) continue;
                    // picture rows select experts with the image bias
                    const float* bias = q.rows ? wf(il, "exp_probs_b_vl.bias") : nullptr;
                    if (!bias) bias = wf(il, "exp_probs_b.bias");
                    float* const lg = cd.rlogits + (size_t) a * (size_t) g_.n_expert;
                    int32_t* const ids = cd.ids + (size_t) a * (size_t) K;
                    float* const rw = cd.rw + (size_t) a * (size_t) K;
                    if (wide) router_select(lg, bias, nq, ra, ids, rw, st);
                    else router(nx + (size_t) a * n, wf(il, "ffn_gate_inp.weight"), bias, nq, ra, lg, ids, rw, st);
                }
                if (rec) rec->experts(il, cd.ids, st);
                if (cd.ffn) {
                    cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx);
                    if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return fail(err);
                    if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
                } else {
                    if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                    if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
                }
                dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
                dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
                add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
                hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
                dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
            if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
                ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
                DS_CUDA(cudaLaunchHostFunc(st, &prefill_detail::tick, &ticks_[(size_t) il]));
            }
        }
        if (rec) {   // the state the output matrix reads, as the decode path makes it for its one row
            Card& cd = cd_[(size_t) (nc_ - 1)];
            cudaStream_t st = st_[(size_t) (nc_ - 1)];
            core::OnDevice here(dev_[(size_t) (nc_ - 1)]);
            hc_pre(cd.x, pre_prev, kHcCoef, T, (int) n, cd.cur, st);
            rms_norm(cd.cur, (const float*) m_.tensor("output_norm.weight")->ptr, T, (int) n, g_.rms_eps, cd.normed, st);
            rec->rows(3, cd.normed, st);
            rec->end();
        }
        if (means) means->end();
        for (int c = 0; c < nc_; ++c) {
            core::progress_at("deepseek41 prefill: waiting for CUDA device", dev_[c], pos0);
            DS_CUDA(cudaStreamSynchronize(st_[c]));
        }
        core::progress_at("deepseek41 prefill: finishing chunk from token", pos0);
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
            const int c = m_.card_of(en.layers[i]);
            core::OnDevice there(dev_[(size_t) c]);
            timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
        }
        if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
        {
            float attn_ms = 0, ffn_ms = 0, all_ms = 0;
            for (int il = 0; il < n_run; ++il) {
                attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
                ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
            }
            // the whole is each card's span, end to end; events only time across one card's timeline
            const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
            all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
            // the first layer also carries the one-time tier load; the rest scale to a whole pass
            float rest_ms = all_ms;
            if (last0 > 0) rest_ms = elapsed_ms(ev_[2], ev_[(size_t) last0 * 3 + 2]);
            if (nc_ > 1 && n_run > xcut_) {
                const float t = elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
                all_ms += t;
                rest_ms += t;
            }
            const float pass_ms = n_run > 1 ? rest_ms * (float) n_run / (float) (n_run - 1) : all_ms;
            char far_note[48] = "";   // not `far`: a macro on Windows
            if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
            xolotl::log::info("xolotl deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                         "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                         T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                         timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
        }
        rollback.commit = true;
        return true;
    }

    // dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
        if (dump_dir_.empty()) return;
        core::OnDevice here(dev_[card]);
        std::vector<float> h((size_t) T * width);
        cudaStreamSynchronize(st_[card]);
        xolotl::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t) {
            const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." +
                                     std::to_string(pos0 + t) + ".bin";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
                std::fclose(f);
            }
        }
    }

    // First layer: the collapse input is the stream 0 of each token.
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st) {
        cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, 4 * n * sizeof(float), n * sizeof(float), (size_t) T,
                          cudaMemcpyDeviceToDevice, st);
    }

    DsModel& m_;
    const Geometry& g_;
    std::unique_ptr<PromptRecord> record_ = PromptRecord::from_env(g_.n_embd, g_.n_layers, g_.n_used);   ///< null: nothing recorded
    StateMeans* const means_ = StateMeans::from_env(g_.n_embd, g_.n_layers);
    int cap_;
    int nc_ = 1;      // the cards the run divides its layers over
    int xcut_ = 0;    // the first layer card 1 runs
    bool peer_ = false;   // the cards can copy to each other's memory directly
    LayerOps* op_[2] = {nullptr, nullptr};
    cudaStream_t st_[2] = {nullptr, nullptr};
    int dev_[2] = {0, 0};
    Card cd_[2];
    std::unique_ptr<prefill::PeerShare> split_share_[2];   // [0]: card 0->1, [1]: card 1->0 temporary prompt helpers
    bool split_share_skip_ = false;
    std::unique_ptr<StqPeerPrefill> split_stq_[2];         // [0]: card 0->1, [1]: card 1->0 temporary STQ prompt helpers
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_ = nullptr;   // card 0's part, queued to the hand-off (recorded on card 0)
    cudaEvent_t ev_in_ = nullptr;     // card 1's part: its span's start (recorded and timed on card 1)
    float* h_x_ = nullptr;   // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[2] = { &ops, &ops };
    void* st[2] = { stream, stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace xolotl::models::deepseek41
