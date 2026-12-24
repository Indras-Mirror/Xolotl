#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/diag.hpp"
#include "common.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/kernels/wait_abort.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::core {
using namespace verify_detail;

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace xolotl::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t rope_pos = (int32_t) (pos0 + t) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) return false;
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace xolotl::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > solo_max_t()) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (!refresh_ar(err) || !capture(T, err) || !capture_commit(err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = xolotl::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    const bool tail = tail_on();   // the graph launched below runs the device-planned tail
    gs_split_ = tail && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (tail) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    set_head_keep(head_keep());
    if (!hs_launch(T, err)) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    // --exp window_fill=N (a test's): N no-op memsets queued behind the window, as other work can fill the stream's
    // hardware queue; a launch then blocks in the driver until the window moves (window_fill_test.py)
    static const int fill = (int) xolotl::core::exp_flag("window_fill", 0);
    static void* fill_word = nullptr;
    if (fill > 0 && fill_word == nullptr && cudaMalloc(&fill_word, 4) != cudaSuccess) {
        fill_word = nullptr;
        (void) cudaGetLastError();
        err = "verify: the window_fill word could not be allocated";
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    for (int i = 0; le == cudaSuccess && i < fill; ++i) (void) cudaMemsetAsync(fill_word, 0, 4, cs_);
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    // a sampled or penalized request's head sampling is queued behind the window once the host has served its rings
    // (run_end), not here: the window waits for this thread at its first ring, and a launch can block in the driver
    // until the stream moves (its hardware queue full) - the window would wait for the host and the host for the window
    const float phase_t = phase_.active() ? phase_.think_temperature : sampling_.temperature;
    const bool sampled = phase_t > 0.0f && (!sampling_.greedy || phase_.active());
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    if (probe)
        for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
    (void) cudaStreamQuery(cs_);
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        if (df_taps_event() != nullptr) f();   // (set before refresh_ar chose the graph: this one may record no event)
    }
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    if (ar_on()) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ms_host += ms_since(tp);
        }
        ar_handoff();
    } else {
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_[ar_off_ ? 1 : 0] || lb_ == 1) && do_ple;
    if (ple_early) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        xolotl::platform::store_fence();
        *(volatile uint32_t*) (h_flag_ + 8) = 1;
        ms_host += ms_since(tp);
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        xolotl::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace xolotl::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            fl_.wait_t0 = fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
        }
        if (*seq < want) {
            if ((++fl_.spins & 1023u) != 0) return 0;
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(20)) {
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                const bool drained = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            return 0;
        }
        xolotl::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (tail_on()) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const xolotl::kernels::DmRing& R = dm_->h_ring[k];
            sink_.ext_kind = R.kind;
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        xolotl::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            xolotl::platform::store_fence();
            ms_host += ms_since(tp);
        }
        *flag = want;
        if (tail_on() && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) (l + 1);
            w.n_tok = std::min(n, (int) kVerifyMaxT);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.blob = nullptr;
            warm_pool_->idle_start(&warm_job, &w, 2 * warm_pool_->active_workers());
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (tail_on() && dm_->warm != nullptr) warm_pool_->idle_stop();
    return 1;
}

// The window's results are garbage when one of its bounded device waits timed out (wait_abort.hpp).
bool Verifier::window_intact(std::string& err) {
    const unsigned long long code = xolotl::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + xolotl::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    xolotl::platform::store_fence();
    *(volatile uint32_t*) h_flag_ = 1;
    *(volatile uint32_t*) (h_flag_ + 8) = 1;
}

bool Verifier::ar_plan_intact(std::string& err) {
    if (!ar_on() || ar_forced_ || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = "verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)";
    return false;
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace xolotl::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    std::string head_err;   // a failed head pass still waits for the window below, as every other failure does
    if (early_sample) {   // every ring is served: the picks' launches queue behind the window's tail, before the wait
        progress_at("verify window: queueing the head's sampling", (int64_t) T);
        SamplerParams sp = sampling_;
        if (phase_.active()) { sp.temperature = phase_.think_temperature; sp.greedy = false; }
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (!needs_exact_head(sp, (int) n_vocab_, sampled) || exact_head_rows(T, head_err))
            sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_,
                                probe ? m_q_ : nullptr, probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    const cudaError_t se = cudaStreamSynchronize(cs_);
    gm.mark(-1);
    const bool dm_ok = dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (!head_err.empty()) { err = head_err; return false; }
    if (hs_two_ && head_screened_ && xolotl::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (!xolotl::core::cuda_drain_error("the verify window's end")) {
        err = "verify: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        xolotl::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            xolotl::log::warn("xolotl ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (tail_on() && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        xolotl::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        xolotl::log::raw("xolotl verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, xolotl::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) sp.temperature = phase_.think_temperature;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (needs_exact_head(sp, (int) n_vocab_, sampled) && !exact_head_rows(T, err))
            return false;
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (phase_.enabled) phase_.observe(reinterpret_cast<const int32_t*>(out), T);
    gm.mark(3);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.ext_kind = nullptr;   // the host-planned sink carries no device kind table
    sink_.staging_cap = max_t_ <= 8 ? kStagingBlobs : kStagingHost;
}

// Flag B only rises.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    xolotl::platform::store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

}  // namespace xolotl::core
