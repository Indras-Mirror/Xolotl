// src/models/qwen4exp/serve/commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "xolotl/model/batch_check.hpp"
#include "xolotl/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

#include <algorithm>

namespace xolotl::models::qwen4exp::serve {

int64_t Engine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<xolotl::model::ModelSession::CardExperts> Engine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<xolotl::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

xolotl::program::serve::LookupCounts Engine::lookup_counts() {
    const xolotl::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// an expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    xolotl::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    total = m.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    std::vector<uint8_t> pair_home((size_t) total);
    for (int l = 0; l < (int) g.n_layers; ++l)
        for (int e = 0; e < (int) g.n_expert; ++e) {
            const int64_t p = (int64_t) l * g.n_expert + e;
            bool on_gpu = (size_t) p < host_res.size() && host_res[(size_t) p] >= 0;
            for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
            bool on_peer = peer.valid() && peer.has(l, e);
            for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
            pair_home[(size_t) p] = (uint8_t) (on_gpu ? xolotl::core::ExpertHome::Vram : on_peer ? xolotl::core::ExpertHome::Peer
                                               : arena || (ram_ok && src.has_resident(l, e)) ? xolotl::core::ExpertHome::Ram
                                                                                             : xolotl::core::ExpertHome::File);
        }
    std::vector<uint32_t> lookups;
    m.take(lookups);
    // the zero-doorbell windows plan on the device and never show the host their routing: their counts come from the
    // plan kernels' tally, the lookups since the last map added to the host's own
    if (xolotl::core::route_tally_read(total, tally_now_)) {
        if (tally_prev_.size() == tally_now_.size()) {
            for (size_t p = 0; p < tally_now_.size() && p < lookups.size(); ++p)
                lookups[p] += tally_now_[p] - tally_prev_[p];   // wraps as the counts do
        }
        tally_prev_.swap(tally_now_);
    }
    xolotl::core::expert_map_build(pair_home, lookups, homes, routed);
    return true;
}

bool Engine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore), once every card is idle: nothing queued
    // may still read the copy, and an error a card holds fails the SLEEP here instead of the WAKE after it.  WAKE
    // registers the copy again while all caches refill from the ranges already back.  A tier or a registration
    // that cannot come back fails WAKE: the server then starts the engine again.
    if (!finish_loan_return(true, verr)) return false;
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<xolotl::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    bool any_slept = false;
    if (down)
        for (size_t i = 0; i < all_peers.size(); ++i) any_slept = any_slept || peer_ok[i] != 0;
    bool wakes_joined = false;
    std::function<bool(std::string&)> finish_wake;
    if (!down) finish_wake = [&](std::string& err) {
        if (!wakes_joined) {
            for (size_t i = 0; i < all_peers.size(); ++i)
                if (peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
            wakes_joined = true;
        }
        for (size_t i = 0; i < all_peers.size(); ++i)
            if (!peer_ok[i]) {
                if (err.empty()) err = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
                return false;
            }
        return true;
    };
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply, finish_wake);
    // Even if the main refill failed or had no homes to reclaim, join before changing the repin state.
    if (finish_wake) (void) finish_wake(verr);
    // after vram_command: its shrink step clears the error string on a path it does not fail on, so a
    // refusal said before it would be wiped before the gates below see it
    if (down && o.diag_sleep_refuse && verr.empty())
        verr = "diag: the sleep is refused after the peer tiers slept";
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        xolotl::log::info("xolotl serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && cards_idle("SLEEP", verr) && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            xolotl::log::info("xolotl serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            xolotl::log::info("xolotl serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (down)
                xolotl::log::warn("xolotl serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
        }
    }
    if (down && !verr.empty() && any_slept) {
        // the sleep was refused after the peer tiers slept: the server does not suspend the process, so no WAKE
        // command follows, and the tiers would stay asleep with their VRAM given back for the rest of the run
        bool undo_ok = true;
        for (size_t i = 0; i < all_peers.size(); ++i) {
            if (!peer_ok[i]) continue;
            std::string uerr;
            if (all_peers[i]->wake(uerr, nullptr)) (void) all_peers[i]->wake_wait(uerr);
            if (!uerr.empty()) {
                undo_ok = false;
                xolotl::log::error("xolotl serve", "SLEEP: the peer tier on CUDA%d could not come back after the"
                                                   " refusal (%s)", all_peers[i]->device(), uerr.c_str());
            }
        }
        if (undo_ok)
            xolotl::log::warn("xolotl serve", "SLEEP: %s; the peer tier is back", verr.c_str());
    } else if (down && !verr.empty())
        xolotl::log::warn("xolotl serve", "SLEEP: %s", verr.c_str());
    if (!all_peers.empty() && !any_peer_fail && !(down && !verr.empty())) {
        xolotl::log::info("xolotl serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    vram_line_ = reply;
    slots_now = gpu_slots();
    return verr.empty();
}

bool Engine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, &vram_line_);
    slots_now = gpu_slots();
    return ok;
}

Engine::~Engine() {
    if (loan_return_.worker.joinable()) loan_return_.worker.join();
    ba_join();
    {
        const xolotl::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        for (cudaEvent_t event : loan_return_.events) cudaEventDestroy(event);
        if (loan_return_.stream != nullptr) cudaStreamDestroy(loan_return_.stream);
        release_adapt_stage();
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
    }
    for (auto& st : stages) {
        const xolotl::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    if (rows_host_ != nullptr) cudaFreeHost(rows_host_);   // after the streams: the copy into it is synchronous, but no stream may still read it
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const xolotl::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    for (float* dh : df_tap_hosts)
        if (dh != nullptr) cudaFreeHost(dh);
    df_tap_hosts.clear();
    df_pf_tap_dev.clear();
    df_tap_dev[0] = df_tap_dev[1] = nullptr;
    if (d_hist != nullptr) {
        const xolotl::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
        if (d_hist_b != nullptr) cudaFree(d_hist_b);
        d_hist_b = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const xolotl::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void Engine::at_exit() {
    std::string e;
    (void) finish_loan_return(true, e);
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) xolotl::log::info("xolotl serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string Engine::info_words() {
    size_t free_b = 0, total_b = 0;
    xolotl::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1200];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "vram_free_mib=%lld cvec=%s ablate=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec,
                  (long long) (free_b >> 20), cvec_summary.c_str(), ablate_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : xolotl::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : xolotl::kernels::cpu::expert_layout().total) >> 20));
    return line + kv_room_info;
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int Engine::init() {
    (void) home_dev();   // capture CUDA0 here, on the engine's own thread, before a stage's OnDevice can make the first call
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    // Keep staging through tier sizing so the RAM copy cannot use the first image's upload budget.
    if (o.vision_in_engine) vis_enc.release_staging();
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    Engine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace xolotl::models::qwen4exp::serve
