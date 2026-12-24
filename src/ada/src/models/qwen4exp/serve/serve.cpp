// src/models/qwen4exp/serve/serve.cpp - Flash-Next's engine handed to the shared server: the slots' sessions, the model they
// belong to, and the checks that run in place of serving.
#include "xolotl/core/elastic_kv.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/model/batch_check.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/session_engine.hpp"
#include "session.hpp"

namespace xolotl::models::qwen4exp::serve {

namespace {

// The engine's face as a loaded model: what the shared server asks of a model besides its sessions.  The start itself ran
// before (the engine's own placement of every byte), so plan and attach have nothing left to do.
class ServedModel final : public xolotl::model::LoadedModel {
public:
    ServedModel(int64_t n_vocab, int64_t n_embd, int64_t n_layers) {
        desc_.arch = "qwen4exp";
        desc_.n_vocab = n_vocab;
        desc_.n_embd = n_embd;
        desc_.n_layers = n_layers;
    }
    const xolotl::model::ModelDesc& desc() const override { return desc_; }
    xolotl::model::Result plan(const xolotl::model::LoadRequest&, xolotl::core::LoadPlan&,
                               std::vector<std::unique_ptr<xolotl::model::ModelSession>>&) override {
        return {xolotl::model::Status::Error, "qwen4exp starts through its own load"};
    }
    xolotl::model::Result attach(const xolotl::model::LoadRequest&, std::vector<std::unique_ptr<xolotl::model::ModelSession>>&) override {
        return {xolotl::model::Status::Error, "qwen4exp starts through its own load"};
    }

private:
    xolotl::model::ModelDesc desc_;
};

}  // namespace

int Engine::init_slots() {
    rviews = std::vector<xolotl::core::SessionState>((size_t) std::max(o.batch, 1));
    sviews.assign(stages.size(), std::vector<xolotl::core::SessionState>((size_t) std::max(o.batch, 1)));
    // stage_evicted is sized in init_verify; kv_side() hands out pointers into it, so keep it here
    if (stage_evicted.size() != stages.size()) stage_evicted.assign(stages.size(), {});
    vis_slot.assign((size_t) std::max(o.batch, 1), SlotVision{});
    for (Chain& c : chains_) c.commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot)
    batch_spec = ((mtp_on && mtp.main_store() > 0) || df_on) && o.batch > 0;
    solo_cum_ = xolotl::core::DraftCumAdapt(draft_table());
    S_all = S;
    bt_draft = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr
    logit_hash = xolotl::core::exp_flag("concur9_logit_hash", 0) != 0;
    solo_rule_on_ = xolotl::core::exp_flag("mtp_rule", 0) != 0;
    solo_skip_on_ = solo_rule_on_ && xolotl::core::exp_flag("mtp_skip", 0) != 0;
    solo_rule_.use_top1 = solo_rule_on_ && xolotl::core::exp_flag("mtp_top1", 0) != 0;
    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    ba_win = ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_h_l = ba_m_l = ba_noplace = ba_ahead = ba_ahead_l = 0;
    ahead_ready_ = false;
    ba_ms = 0;
    ba_job = false;
    bt_run = bt_commit = bt_wait0 = bt_pool0 = 0;
    bt_miss0 = bt_hits0 = bt_pcie0 = 0;
    bt_windows = bt_rows = bt_tokens = 0;
    bt_start = Clock::now();
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    drive.d.fixed_costs = o.reproducible;
    // (the idle link; the windows measure what the copies reach beside the pool)
    drive.d.bus_gbps = main_link_gbps;   // the probe seeds it; the batch windows' own copies then set it (Engine::measure_link)
    return 0;
}

// A card that keeps experts out of VRAM plans them on the host, so its windows hold at most a slot's draft rows: the
// row counts one decoding slot's rounds take are captured at the start too, not by the first rounds after a prompt.
void Engine::warm_host_planned_graphs() {
    if (solo() || turns || ver.zero_doorbell() || !batch_spec || ver.max_t() < 2 || o.window_graph_bytes <= 0) return;
    const auto t0 = Clock::now();
    std::string err;
    if (!graph_room(kHostPlannedWarmBytes, err)) {
        xolotl::log::warn("xolotl serve", "batch window graphs: no room at the start (%s); they capture on first use", err.c_str());
        return;
    }
    int n = 0;
    for (int R = 1; R <= std::min(S + 1, ver.max_t()); ++R) {
        if (!ver.capture_batch_rows(R, err)) {
            xolotl::log::warn("xolotl serve", "batch window graphs: the %d-row window did not capture (%s); later row counts "
                                 "capture on first use", R, err.c_str());
            break;
        }
        ++n;
    }
    xolotl::log::info("xolotl serve", "batch window graphs: %d row counts of a decoding slot captured at the start in %.1f ms", n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

void Engine::warm_pipe_graphs() {
    // chain B warms whenever chain A's batch graphs warm, on the same path and with the same row counts: host-planned (1..S+1)
    // or zero-doorbell (1..2*S, a job of two chats). ver_b.zero_doorbell() is not the test: it is false when every expert is
    // resident, and then chain B never warmed.
    const bool a_zero = ver.zero_doorbell();
    const bool pipe_ok = !solo() && !turns && ver.max_t() >= 2 && (a_zero || batch_spec);
    if (pipe_batch_on && pipe_ok && ver_b.max_t() >= 2) {
        // chain B: each row count captured on both cards
        const int dev1 = stages[0]->dev;
        auto free_mib = [&](int dev) {
            const xolotl::core::OnDevice on(dev);
            size_t f = 0, t = 0;
            xolotl::core::gpu_mem_info(&f, &t);
            return (double) f / 1048576.0;
        };
        cudaDeviceSynchronize();
        const double a0 = free_mib(0), b0 = free_mib(dev1);
        const int top = std::min(a_zero ? ver.max_t() : S + 1, ver_b.max_t());
        int n = 0;
        std::string err_b;
        for (int R = 1; R <= top; ++R) {
            if (a_zero && R != xolotl::core::Verifier::batch_graph_bucket(R, ver.max_t())) continue;
            if (free_mib(0) < 256 || free_mib(dev1) < 256) {
                xolotl::log::warn("xolotl serve", "pipe batch: stopped warming at %d rows, under 256 MiB free", R);
                break;
            }
            bool ok = true;
            if (a_zero) {   // chain A's card-0 graphs too: the start's loop stops at window_graph_bytes, this one does not
                const xolotl::core::OnDevice on(0);
                ok = ver.capture_batch_rows(R, err_b);
            }
            for (int k = 0; k < 2 && ok; ++k) {
                const xolotl::core::OnDevice on(k == 0 ? 0 : dev1);
                ok = stage_verb(k).capture_batch_rows(R, err_b);
            }
            if (ok) {   // chain A's tail too (the start warms only chain A's card-0 half): no window captures on a worker thread
                const xolotl::core::OnDevice on(dev1);
                ok = stage_ver(1).capture_batch_rows(R, err_b);
            }
            if (!ok) {
                xolotl::log::warn("xolotl serve", "pipe batch: a %d-row graph of the pipe's chains did not capture (%s)", R, err_b.c_str());
                break;
            }
            ++n;
        }
        cudaDeviceSynchronize();
        const double a1 = free_mib(0), b1 = free_mib(dev1);
        xolotl::log::info("xolotl serve", "pipe batch: chain B warmed %d row counts, %.0f MiB cuda0, %.0f MiB cuda1", n,
                          std::max(0.0, a0 - a1), std::max(0.0, b0 - b1));
        // the gate's own test (batch.cpp:158-166): the four verifiers hold every row count up to ver.max_t()
        xolotl::core::Verifier* const vs[4] = {&ver, &stage_ver(1), &ver_b, &stage_verb(1)};
        int lack_v = -1, lack_r = 0;
        for (int k = 0; k < 4 && lack_v < 0; ++k)
            for (int R = 1; R <= ver.max_t() && lack_v < 0; ++R)
                if (!vs[k]->batch_rows_held(R)) { lack_v = k; lack_r = R; }
        if (lack_v < 0)
            xolotl::log::info("xolotl serve", "pipe batch: every row count up to %d is captured", ver.max_t());
        else
            xolotl::log::warn("xolotl serve", "pipe batch: verifier %d of A0 A1 B0 B1 lacks its %d-row graphs: the pipeline "
                              "waits for a window to capture them", lack_v, lack_r);
        // A partial warm-up still needs room for the missing graphs on the first batch.
        if (lack_v < 0 && pipe_reserve_held_) {
            release_pipe_reserve();
            xolotl::log::info("xolotl serve", "pipe batch: released %d MiB startup reserve (vram_reserve_mib=%d)",
                              kPipeReserveMib, o.vram_reserve_mib);
        }
    }
}

void Engine::warm_batch_graphs() {
    warm_host_planned_graphs();
    if (solo() || turns || !ver.zero_doorbell() || ver.max_t() < 2 || o.window_graph_bytes <= 0) {
        warm_pipe_graphs();
        return;
    }
    const auto t0 = Clock::now();
    size_t f0 = 0, f1 = 0, total_b = 0;
    cudaDeviceSynchronize();
    xolotl::core::gpu_mem_info(&f0, &total_b);
    // the graphs take at most the VRAM the start set aside for them (Options::window_graph_bytes), and leave the reserve
    // and the pool's graph headroom free
    const int64_t keep = ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kGraphHeadroom;
    int64_t step = 8ll << 20;   // the next count's graphs: the largest so far
    int n = 0, last = 0;
    std::string err;
    for (int R = 1; R <= ver.max_t(); ++R) {
        if (R != xolotl::core::Verifier::batch_graph_bucket(R, ver.max_t())) continue;
        size_t fr = 0;
        xolotl::core::gpu_mem_info(&fr, &total_b);
        if ((int64_t) fr < keep + step || (int64_t) f0 - (int64_t) fr + step > o.window_graph_bytes) break;
        if (!ver.capture_batch_rows(R, err)) {
            xolotl::log::warn("xolotl serve", "batch window graphs: the %d-row window did not capture (%s); later row counts "
                                 "capture on first use", R, err.c_str());
            break;
        }
        size_t fa = 0;
        xolotl::core::gpu_mem_info(&fa, &total_b);
        step = std::max<int64_t>(step, (int64_t) fr - (int64_t) fa);
        ++n;
        last = R;
    }
    xolotl::core::gpu_mem_info(&f1, &total_b);
    batch_graphs_warm = last == ver.max_t();
    xolotl::log::info("xolotl serve", "batch window graphs: %d row counts up to %d captured at the start in %.1f s, %.0f MiB%s", n,
                      last, std::chrono::duration<double>(Clock::now() - t0).count(),
                      f0 > f1 ? (double) (f0 - f1) / 1048576.0 : 0.0,
                      batch_graphs_warm ? "" : " (not every count: the rest capture on first use)");
    warm_pipe_graphs();
}

void Engine::warm_prompt_path(Session& s) {
    if (solo() || turns || !stages.empty() || o.prefill_chunk <= 0 || kv_floor <= 0) return;
    const auto t0 = Clock::now();
    const std::vector<float> usage = drive.d.usage;   // the warm prompts' routing must not seed the first request's adaptation
    // a pass of `n` tokens: only when its cells fit beside the cache as it is (no expert leaves the cache for them)
    const int64_t cells0 = xolotl::core::session_kv_cells(slot_state(0));
    int64_t read_n[2] = {0, 0};
    int k = 0;
    const auto pass = [&](int64_t n) {
        while (n > 1024 && slot_room_wanted(0, n) > 0) n -= 256;
        read_n[k++ & 1] = n;
        if (slot_room_wanted(0, n) > 0) return false;
        std::vector<int32_t> ids((size_t) n);
        uint32_t x = 12345u;
        for (int32_t& t : ids) {   // a small band of ordinary ids: the PLE rows stay in a few pages
            x = x * 1664525u + 1013904223u;
            t = (int32_t) (1000 + (x >> 8) % 4000);
        }
        xolotl::model::PrefillRequest r;
        r.tokens = ids.data();
        r.n_tokens = (int) (n - 1);
        r.pos = 0;
        r.total_tokens = (int) (n - 1);
        r.rows_after = 0;
        const xolotl::model::Result kb = s.kv_back(n);
        bool ok = kb.ok() && s.prefill_chunk(r).ok();
        s.end_prompt();
        std::string ke;
        return kv_release(slot_state(0), cells0, ke) && ok;   // the slot's cells back to what the start gave it
    };
    const int64_t cap = o.max_context - 2;   // (the slot's cells end there)
    // Keep explicit and ordinary auto chunks warm at their own shapes. Only cap oversized auto warmups before READY.
    constexpr int64_t kWarmChunk = 16384;
    const int64_t chunk = o.prefill_auto ? std::min<int64_t>(o.prefill_chunk, kWarmChunk) : o.prefill_chunk;
    const int64_t n1 = std::min<int64_t>(chunk + 1, cap), n2 = std::min<int64_t>(chunk / 2 + 257, cap);
    const bool a = pass(n1);
    const bool b = pass(n2);
    drive.d.usage = usage;
    cudaDeviceSynchronize();
    (void) cudaGetLastError();
    xolotl::log::info("xolotl serve", "prompt path warmed by two internal prompts of %lld and %lld tokens (%s) in %.1f s",
                      (long long) read_n[0], (long long) read_n[1], a && b ? "both read" : "one or both skipped",
                      std::chrono::duration<double>(Clock::now() - t0).count());
}

// The elastic KV's ceiling with everything loaded, warmed and reserved: the start states it once, as the log line and as
// the word the INFO facts carry at READY (its cells, and the VRAM the sessions' state can still take on the card).  On a
// layer split there is one word per card: the same cells, and the bytes that card's sessions take to hold them.
void Engine::state_kv_ceiling() {
    const xolotl::program::KvCeiling c = kv_ceiling_fit();
    if (c.cells < 0) return;
    const int n = std::max(o.batch, 1);
    int64_t floor = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) floor += cache_floor_slots_side(kv_side(k));
    xolotl::core::log_elastic_kv_ceiling(c.cells, n, (int64_t) n * o.max_context, floor, !stages.empty());
    kv_room_info.clear();
    for (int k = 0; k <= (int) stages.size(); ++k) {
        if (k > 0) kv_room_info += " ";
        const int dev = k == 0 ? 0 : stages[(size_t) k - 1]->dev;
        kv_room_info += xolotl::core::kv_room_word(xolotl::core::LoadProgress::cuda(dev),
                                                   (uint64_t) kv_ceiling_side(kv_side(k), c.cells).grow_bytes, c.cells);
    }
}

// A layer split: each stage's card gets its own plan, sampled on that card as CUDA0's is below.
void Engine::init_repro_stage_budgets() {
    if (!o.reproducible || kv_floor <= 0 || stages.empty() || !stage_repro_kv_budget_.empty()) return;
    stage_repro_prompt_bytes_ = std::make_unique<std::atomic<uint64_t>[]>(stages.size());
    stage_repro_kv_budget_.assign(stages.size(), std::nullopt);
    for (size_t k = 0; k < stages.size(); ++k) {
        auto& st = *stages[k];
        if (!st.cache.segmented()) continue;
        const xolotl::core::OnDevice on(st.dev);
        size_t free_b = 0, total_b = 0;
        if (const cudaError_t status = xolotl::core::gpu_mem_info(&free_b, &total_b); status != cudaSuccess) {
            (void) cudaGetLastError();
            xolotl::log::warn("xolotl serve", "reproducible elastic KV: CUDA%d: startup free VRAM query failed (%s), using live room",
                              st.dev, cudaGetErrorString(status));
            continue;
        }
        const int64_t tracked = tracked_kv_vram((int) k + 1);
        stage_repro_kv_budget_[k] = xolotl::program::kv_startup_budget((int64_t) free_b, tracked);
        xolotl::log::info("xolotl serve", "reproducible elastic KV: CUDA%d: %lld MiB free in the startup budget", st.dev,
                          (long long) ((*stage_repro_kv_budget_[k] - tracked) >> 20));
    }
}

void Engine::init_repro_kv_budget() {
    init_repro_stage_budgets();
    if (!o.reproducible || kv_floor <= 0 || !xcache.segmented()) return;
    const xolotl::core::OnDevice on_main(0);
    size_t free_b = 0, total_b = 0;
    if (const cudaError_t status = xolotl::core::gpu_mem_info(&free_b, &total_b); status != cudaSuccess) {
        (void) cudaGetLastError();
        xolotl::log::warn("xolotl serve", "reproducible elastic KV: startup free VRAM query failed (%s), using live room",
                          cudaGetErrorString(status));
        return;
    }
    const int64_t tracked = tracked_kv_vram();
    repro_kv_budget_ = xolotl::program::kv_startup_budget((int64_t) free_b, tracked);
    xolotl::log::info("xolotl serve", "reproducible elastic KV: %lld MiB free in the startup budget",
                      (long long) ((*repro_kv_budget_ - tracked) >> 20));
}

xolotl::model::Result Session::prepare() {
    // Take the shared snapshot once, after the server has reserved its checkpoint buffers; the ceiling is stated then too,
    // with nothing left to allocate. A KV floor (--kv-pool full|N) is held first: it is part of what both then count.
    if (b_ == 0) {
        if (std::string e; !e_.hold_pool_floor(e)) return {xolotl::model::Status::Error, e};
        e_.init_repro_kv_budget();
        e_.state_kv_ceiling();
    }
    return {};
}

int Engine::serve() {
    const int n = std::max(o.batch, 1);
    slot_shared.set_slots(n);
    xolotl::model::Started started;
    started.model = std::make_unique<ServedModel>(n_vocab, g.n_embd, g.n_layers);
    for (int b = 0; b < n; ++b) started.sessions.push_back(std::make_unique<Session>(*this, b));
    const xolotl::model::ModelAdapter* adapter = xolotl::model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        xolotl::log::error("xolotl serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    if (o.diag_batch_check) {   // the diag drives batch windows over a post-window commit: it never wedges, and it
        warm_dflash2_commit();  // keeps its own memory layout - only the commit kernels' warm runs ahead of it
        return batch_check(started);
    }
    warm_solo_graphs();
    warm_batch_graphs();
    warm_dflash2_commit();
    warm_prompt_path(static_cast<Session&>(*started.sessions[0]));
    if (o.diag_batch_check) {   // after the warm-up serving runs, so the check meets the engine as a request does
        init_repro_kv_budget();
        const int rc = batch_check(started);
        at_exit();
        return rc;
    }
    loan_return_ready_ = true;
    const int code = xolotl::program::serve::run_session(o, model_file, *adapter, started);
    at_exit();
    return code;
}

// --diag-batch-check: the shared batch check over the slots' sessions (model/batch_check.hpp) in place of serving (after the same warm-up)
int Engine::batch_check(xolotl::model::Started& started) {
    if (started.sessions.size() < 2) {
        xolotl::log::error("xolotl batch", "the batch check needs --max-running 2 or more slots");
        return 1;
    }
    std::vector<xolotl::model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());
    const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
    xolotl::model::BatchCheck bc;
    xolotl::model::Result r = xolotl::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4), n_vocab, bc);
    if (std::string ce; r.ok() && !commit_settle(ce)) r = {xolotl::model::Status::Error, ce};
    std::printf("%s", bc.report.c_str());
    std::fflush(stdout);
    xolotl::log::info("xolotl batch", "%s", bc.report.c_str());
    if (!r.ok()) {
        xolotl::log::error("xolotl batch", "%s", r.message.c_str());
        return 1;
    }
    std::printf("%s", bc.summary().c_str());
    return bc.failed() ? 1 : 0;
}

}  // namespace xolotl::models::qwen4exp::serve
