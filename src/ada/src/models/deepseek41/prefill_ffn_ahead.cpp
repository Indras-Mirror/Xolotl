// src/models/deepseek41/prefill_ffn_ahead.cpp - PrefillFfnImpl peer share, expert read-ahead and the prefetch loop.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "xolotl/ggml/ggml.h"

namespace xolotl::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer or --gpu-mode split, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (!stq_peers_.empty() && tier_) {
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx >= 0 && (size_t) idx < stq_peers_.size() && stq_peers_[(size_t) idx])
            return stq_peers_[(size_t) idx].get();
    }
    return split_stq_;
}

const prefill::ShareRates* PrefillFfnImpl::stq_share_rates_for(int tl) const {
    if (tier_)
        if (const prefill::ShareRates* r = tier_->share_rates_for(tl)) return r;
    return split_stq_ ? &split_stq_rates_ : nullptr;
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = (el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 &&
                    xolotl::prefill::mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                    xolotl::prefill::mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0);
    const int n_ff = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) il];
    sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
        const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
        swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
    };
    return sl;
}

// Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
// fill the layer's rows from `at` on (or reduce into `rows_ + at * n_embd`, setting `peer_acc`). Returns end in `end`.
bool PrefillFfnImpl::start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h,
                                const float*& peer_acc, void* stream, std::string& err, void* input_ready_event) {
    peer_acc = nullptr;
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) {
        err = "deepseek41: missing peer share";
        return false;
    }
    std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
    std::vector<prefill::PeerShare::Expert> ex;
    end = at;
    for (size_t i = 0; i < peer.size(); ++i) {
        const int e = peer[i];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        for (int32_t p : by[(size_t) e]) {
            tok[i].push_back(p / K);
            pair_idx[i].push_back(p);
            map_h[(size_t) p] = (int32_t) end++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        x1.tok = tok[i].data();
        x1.pair = pair_idx[i].data();
        x1.n = (int) tok[i].size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = dst;
    if (!sh->run(share_layer(il), x, T, ex, dst, stream, err, w ? &red : nullptr, input_ready_event)) return false;
    if (red.active) {
        peer_acc = dst;
        for (size_t i = 0; i < peer.size(); ++i)
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
    }
    return true;
}

// Orders layer `tl`'s peer experts identically for `prepare_peer` and `routed_ahead`: up to `stage_capacity()` RAM
// experts lead so `prepare_peer` hides their host-to-device transfer during pre-route attention, and the remaining RAM
// experts interleave evenly among zero-copy peer-resident experts so staging overlaps compute without stalling `s_prod`.
std::vector<int> PrefillFfnImpl::peer_order(int tl) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if (!on_peer_[(size_t) tl][(size_t) e]) continue;
        if (tier_->locate(tl, e).peer) home.push_back(e);
        else ram.push_back(e);
    }
    const prefill::PeerShare* sh = active_share(tl);
    const size_t pre_stage = sh && sh->stage_capacity() > 0 ? (size_t) sh->stage_capacity() : 12u;
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), pre_stage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            // Emit whichever list is further behind its proportional share.
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// The second card's experts of layer `il` in a long chunk start their staging before its routing.
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;   // the tier's and this card's own layer index
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) return;
    const std::vector<int> order = peer_order(tl);
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(order.size());
    for (int e : order) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        ex.push_back(x1);
    }
    if (!ex.empty()) sh->prepare(share_layer(il), ex);
}

// Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
// long chunk (`use_lead` true) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
               int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer))
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles);
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (xolotl::prefill::mmq::q8_bytes(2, g_.n_embd) - xolotl::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) el.blob_bytes;
    const double cap_s =
        split_rates_.link1 > 0 ? (double) split_share_->stage_capacity() * blob / split_rates_.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead,
                              -1.0, act_bytes, out_cap, peer_lead);
}

void prefill_ffn_detail::CpuRows::add(const Geometry& g, const PromptHost& host, const uint8_t* blob,
                                     const std::vector<int32_t>& pairs, std::vector<int32_t>& tok_row) {
    auto& j = jobs.emplace_back();
    j.blob = blob;
    for (int32_t p : pairs) {
        const int32_t token = p / g.n_used;
        int32_t& row = tok_row[(size_t) token];
        if (row < 0) {
            row = (int32_t) act_tokens.size();
            act_tokens.push_back(token);
        }
        j.nact[j.nt] = host.act + (size_t) row * kernels::cpu::kNativeActBytes;
        j.out[j.nt] = host.hrows + pair.size() * (size_t) g.n_embd;
        ++j.nt;
        pair.push_back(p);
    }
}

void prefill_ffn_detail::CpuRows::run(const PromptHost& host, const kernels::cpu::NativeFmt& fmt,
                                     kernels::cpu::ExpertPool& pool) {
    // Quantize all inputs before the first job overwrites hrows with its outputs.
    for (size_t i = 0; i < act_tokens.size(); ++i)
        kernels::cpu::native_quant_act(fmt, host.hrows + i * fmt.n_embd, host.act + i * kernels::cpu::kNativeActBytes);
    pool.run_split_multi_native(fmt, jobs.data(), (int) jobs.size());
}

// Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
bool PrefillFfnImpl::plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err, void* input_ready_event) {
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
    int pinned = 0;
    for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
    if (pinned == 0 && !tier_->peer()) return true;
    const PromptHost& host = m_.prompt_host();
    const size_t n = (size_t) g_.n_embd;
    std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
    CpuRows& cpu = s.cpu;
    // Take the smallest jobs first, keeping at least as many pinned experts on the bus as the CPU has rows.
    // When a split-mode PeerShare helper GPU is already running in parallel on its own PCIe link, skip the slower CPU
    // fallback once T >= 512 so neither GPU stalls waiting on cpu_thread.join().
    const bool skip_cpu = split_share_ != nullptr && T >= 512;
    std::vector<int32_t> tok_row((size_t) T, -1);
    for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
            const int rows = (int) cpu.pair.size();
            if (rows + c > pinned - (int) cpu.jobs.size() - 1 || rows + c > host.share_rows) break;
            cpu.add(g_, host, src.pinned, by[(size_t) e], tok_row);
            stays[(size_t) e] = 1;
        }
    }
    // the second card's: its own experts, and the RAM ones it reads over its own link where that prices lower
    std::vector<int> peer;
    if (active_share(tl)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer) {
                peer.push_back(e);
                peer_rows += c;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the second card takes from the top
        std::vector<int64_t> ram_rows;
        for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
        const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows, T, /*use_lead=*/false);
        peer.insert(peer.end(), ram.begin(), ram.begin() + take);
        for (int e : peer) stays[(size_t) e] = 1;
    }
    if (cpu.pair.empty() && peer.empty()) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();
    if (!peer.empty()) {
        if (!start_peer(il, T, x, w, by, peer, at, at, map_h, s.peer_acc, stream, err, input_ready_event)) return false;
        s.peer = true;
        s.layer = tl;
        s.peer_share = active_share(tl);
        s.peer_stream = stream;
    }
    s.cpu_at = at;
    for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
    if (cpu.pair.empty()) return true;
    if (!host.read_cpu_inputs(x, n, cpu.act_tokens, ids_st_)) {
        err = "deepseek41: reading a short read's activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s, &host] {
        s.cpu.run(host, tier_->fmt(tl), *tier_->pool());
    });
    return true;
}

// The rows of the CPU and the second card join the others'.
bool PrefillFfnImpl::finish_share(Share& s, void* stream, std::string& err) {
    s.join();
    if (s.peer) {
        s.peer = false;
        if (!active_share(s.layer)->join(stream, err)) return false;
    }
    if (s.cpu.pair.empty()) return true;
    const size_t rows = s.cpu.pair.size(), n = (size_t) g_.n_embd;
    if (cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, m_.prompt_host().hrows, rows * n * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "deepseek41: copying CPU expert outputs to the GPU failed";
        return false;
    }
    return true;
}

// Which experts of each layer the second card computes in a long chunk: its own, and the RAM ones it reads over its
// own link where that prices lower, at the layer's tokens with every expert taking an even share of the rows (the
// groups are staged before the routing is known). The card's layers, in its order: l is the tier's index too.
void PrefillFfnImpl::plan_peer() {
    const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
    on_peer_.assign((size_t) nl, std::vector<uint8_t>((size_t) NE, 0));
    if (!has_share()) return;
    for (int l = 0; l < run_layers_; ++l) {
        const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = NE - 1; e >= 0; --e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.peer) {
                on_peer_[(size_t) l][(size_t) e] = 1;
                peer_rows += each;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += each;
                if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
            }
        }
        const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                    layer_tokens_[(size_t) l], /*use_lead=*/true);
        for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = 1;
    }
}

// Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
// the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
// out of it is done. The card's layers, in its order: l is the tier's index too.
bool PrefillFfnImpl::start_ahead() {
    const int nl = run_layers_;
    plan_peer();
    pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
    pf_list_.assign((size_t) nl, {});
    pf_base_.assign((size_t) nl + 1, 0);
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev || src.pinned || src.peer) continue;
            pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
            pf_list_[(size_t) l].push_back(e);
        }
        pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
    }
    pf_on_ = false;
    const PromptHost& host = m_.prompt_host();
    ring_ = host.ring;
    ring_pieces_ = host.ring_pieces;
    if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
    if (!ahead_buffers()) return false;
    cudaStreamSynchronize(copy_);
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = consumed_ = 0;
    if (pf_base_.back() > 0) {
        pf_on_ = true;
        pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
    }
    prepare_peer(tier_lo_);
    return true;
}

// Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
void PrefillFfnImpl::release_done(bool wait_oldest) {
    int64_t upto = -1;
    while (!pf_out_.empty()) {
        const auto [ev, end] = pf_out_.front();
        if (wait_oldest) {
            cudaEventSynchronize(ev);
            wait_oldest = false;
        } else if (cudaEventQuery(ev) != cudaSuccess) {
            break;
        }
        upto = end;
        pf_events_.push_back(ev);
        pf_out_.pop_front();
    }
    if (upto < 0) return;
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_released_ = upto;
    pf_cv_.notify_all();
}

// Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
// be waiting for one.
bool PrefillFfnImpl::wait_ready(int64_t seq, std::string& err) {
    for (;;) {
        release_done(false);
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
            if (pf_failed_) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            if (pf_ready_ > seq) return true;
        }
        release_done(true);
    }
}

bool PrefillFfnImpl::ahead_buffers() {
    if (ahead_ready_) return true;
    const size_t E = (size_t) cap_ * g_.n_used;
    if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
    for (Stage& b : dstage_) {
        if ((!b.blobs && !dev(b.blobs, slot_ * kStageExperts)) ||
            (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
            (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
            (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
            (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
            (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
            (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
            return false;
    }
    ahead_ready_ = true;
    return true;
}

// Starts the copies of the next group of experts (in layer order) into its slot; they depend on no routing. VRAM
// experts execute in place via w_gu/w_dn pointer tables with no D2D copy; the second card's experts stay where they are.
bool PrefillFfnImpl::issue_next(std::string& err) {
    namespace mmq = xolotl::prefill::mmq;
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int l = (int) (issued_ / G), g = (int) (issued_ % G);   // the card's layer, in its order
    Stage& D = dstage_[issued_ % prefillp::kAheadSlots];
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    int64_t last = -1;   // the group's last ring piece
    if (pf_on_)
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
    if (last >= 0 && !wait_ready(last, err)) return false;
    cudaEventSynchronize(D.copied);
    cudaStreamWaitEvent(copy_, D.done, 0);
    int nq = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        nq = q + 1;
        if (on_peer_[(size_t) l][(size_t) e]) {
            D.h_w_gu[q] = nullptr;
            D.h_w_dn[q] = nullptr;
            continue;
        }
        uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
        const core::ExpertTier::Source src = tier_->locate(l, e);
        if (src.dev && zero_copy) {
            D.h_w_gu[q] = src.dev;
            D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
        } else if (src.dev) {
            cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else if (src.pinned) {
            cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else {
            const int64_t seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
            cudaMemcpyAsync(dst, ring_ + (size_t) (seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        }
    }
    if (zero_copy && nq > 0) {
        cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(D.copied, copy_);
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_events_.empty()) {
            ev = pf_events_.back();
            pf_events_.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_out_.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

// The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
// layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
// computes its share beside them.
bool PrefillFfnImpl::routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                  std::string& err) {
    namespace mmq = xolotl::prefill::mmq;
    const int K = g_.n_used, NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    bool has_pre_ev = false;
    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
        has_pre_ev = true;
    } else {
        cudaStreamSynchronize(st);
        xolotl::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
    }
    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    // the main card's rows first, expert by expert (the second card's experts take none here); the second card's block
    // after them
    const std::vector<uint8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
    auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
    int32_t tok_n = 0;
    std::vector<int64_t> start((size_t) NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        if (!away[(size_t) e]) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
        start[(size_t) e + 1] = (int64_t) tok_n;
    }
    const std::vector<int> peer = peer_order(il - tier_lo_);
    int64_t end = 0;
    const float* peer_acc = nullptr;
    if (!peer.empty() &&
        !start_peer(il, T, x, w, by, peer, (int64_t) tok_n, end, map_h, peer_acc, st, err,
                    has_pre_ev ? (void*) ids_ev_in_ : nullptr))
        return false;
    if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

    // Precompute every group's sub-range bounds and upload tok_all_, map_ and bnd_all_ together before the loop so the
    // compute stream never stalls behind copy_'s H2D prefetches mid-layer or right before weighted_sum_tokens.
    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    std::vector<std::vector<Range>> granges((size_t) G);
    size_t bnd_total = 0;
    for (int g = 0; g < G; ++g) {
        const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                rows += here(q1);
                max_rows = std::max<int64_t>(max_rows, here(q1));
                if (here(q1) > 0) last = q1;
                ++q1;
            }
            q1 = last + 1;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_total;
            for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
            granges[(size_t) g].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (bnd_total > 0) cudaMemcpyAsync(bnd_all_, h_bnd_[buf], bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (const Range& rg : granges[(size_t) g]) {
            const int q0 = rg.q0, q1 = rg.q1;
            const int64_t rows = rg.rows, max_rows = rg.max_rows;
            const int32_t* const bnd_d = bnd_all_ + rg.bnd_off;
            const int32_t* tk = tok_all_ + start[(size_t) q0];
            const int32_t* pr = ident_ + start[(size_t) q0];
            uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
            const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
            const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
            mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : blobs;
            p.w_ptrs = w_gu;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = q1 - q0;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (blobs + L.down_off);
            d.w_ptrs = w_dn;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = q1 - q0;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = pr;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
            if (!issue_next(err)) return false;
    }
    if (!peer.empty() && !active_share(il - tier_lo_)->join(st, err)) return false;
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, peer_acc);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
        stop_prefetch();                                       // read of it queued for the other card's turn
        cudaStreamSynchronize(copy_);
    }
    return true;
}

void PrefillFfnImpl::stop_prefetch() {
    if (pf_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        pf_th_.join();
    }
    pf_on_ = false;
}

void PrefillFfnImpl::prefetch_loop(int nl) {
    for (int l = 0; l < nl; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const std::vector<int>& list = pf_list_[(size_t) l];
        for (size_t i0 = 0; i0 < list.size();) {
            const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
            int64_t room = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                if (pf_stop_) return;
                room = pf_released_ + ring_pieces_ - s0;
            }
            const size_t i1 = std::min(list.size(), i0 + (size_t) room);
            auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
            std::atomic<bool> ok{true};
            std::atomic<size_t> next{i0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < i1;) {
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) (i1 - i0)); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (!ok) pf_failed_ = true;
            pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
            pf_cv_.notify_all();
            i0 = i1;
        }
    }
}

}  // namespace xolotl::models::deepseek41
