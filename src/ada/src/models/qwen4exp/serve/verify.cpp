// src/models/qwen4exp/serve/verify.cpp - verify operations for the persistent engine.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/platform/vram_backing.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"
#include "pool_floor_room.hpp"
#include "../cli/kv_batch.hpp"
#include "xolotl/core/load_progress.hpp"

namespace xolotl::models::qwen4exp::serve {

xolotl::core::Verifier & Engine::stage_ver(int st) {
    return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
}

int Engine::pcie_num_of(double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); }

// --diag-fixed-experts: a window's residency on `dev` says no expert is in VRAM (the CPU pool computes every row)
bool Engine::fixed_experts(xolotl::core::VerifyHits& h, int dev) {
    if (!o.diag_fixed_experts) return true;
    const size_t le = (size_t) (g.n_layers * g.n_expert);
    if (fixed_res.empty()) fixed_res.assign(le, -1);
    h.h_res = fixed_res.data();
    for (const auto& [d, p] : fixed_res_d)
        if (d == dev) { h.d_res = p; return true; }
    const xolotl::core::OnDevice on(dev);
    int32_t* p = nullptr;
    if (cudaMalloc((void**) &p, le * 4) != cudaSuccess || cudaMemset(p, 0xff, le * 4) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        xolotl::log::error("xolotl serve", "--diag-fixed-experts: the residency table on CUDA%d", dev);
        return false;
    }
    fixed_res_d.emplace_back(dev, p);
    h.d_res = p;
    return true;
}

xolotl::core::Verifier & Engine::stage_verb(int st) { return st == 0 ? ver_b : stages[(size_t) st - 1]->ver_b; }

int Engine::init_verify() {

    d_hist = nullptr;
    hist_stage = std::vector<int32_t>(kHistSlots, -1);
    hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
    if (const xolotl::core::OnDevice on_h(hist_dev); cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
        xolotl::log::error("xolotl serve", "the penalty-history allocation failed");
        return 1;
    }

    vh.d_res = thits.d_res;
    vh.h_res = host_res.empty() ? nullptr : host_res.data();
    vh.cache_base = thits.cache_base;
    vh.blob = thits.blob;
    vh.slot_off = xcache.slot_offsets();   // the device plan's pointers
    vh.n_slots = xcache.slots();
    if (!fixed_experts(vh, 0)) return 1;

    n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
    // two stages, the drafter and one conversation at a time: windows are pipelined over two chains of verifiers
    pipe_batch_on = pipe_batch_want && n_stages == 2;
    pipe_reserve_held_ = pipe_batch_on;
    // serve alternates the chains (job k on chain k%2), and so does the batch check
    stage_alt_ = pipe_batch_on;
    d_hist_b = nullptr;
    if (pipe_batch_on) {
        const xolotl::core::OnDevice on_h(hist_dev);
        if (cudaMalloc(&d_hist_b, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            xolotl::log::error("xolotl serve", "the penalty-history allocation failed");
            return 1;
        }
    }

    if (n_stages > 1) {
        const size_t hb = (size_t) xolotl::kernels::kVerifyMaxT *
                          (size_t) xolotl::core::Verifier::handoff_floats(g) * sizeof(float);
        std::vector<float*> hand((size_t) n_stages - 1, nullptr);
        for (float*& h : hand) {
            float* hh = nullptr;
            if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                xolotl::log::error("xolotl serve", "the layer-split hand-off allocation failed");
                return 1;
            }
            hand_hosts.push_back(hh);
            if (cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                xolotl::log::error("xolotl serve", "the layer-split hand-off allocation failed");
                return 1;
            }
            std::memset(hh, 0, hb);
        }
        split_drive.base = &drive;
        split_drive.n = n_stages;
        for (int st = 0; st < n_stages; ++st) {
            stage_ver(st).set_route_tail_skip(o.route.tail_skip);
            stage_ver(st).set_route_prior(o.route.prior);
            stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                    st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
            split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
            split_drive.cache_base[st] = drive.d.cache_base;
            split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
            split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
        }
        for (int st = 1; st < n_stages; ++st) {
            bool ok_s = false;
            if (split_same) {
                ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, xolotl::models::qwen4exp::window_rows(o), err);
            } else {
                GpuStage& gs = *stages[(size_t) st - 1];
                const xolotl::core::OnDevice on(gs.dev);
                xolotl::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!fixed_experts(vs, gs.dev)) return 1;
                ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, xolotl::models::qwen4exp::window_rows(o), err);
                if (ok_s && gs.window_arena_planned != 0 && gs.ver.arena_held() != gs.window_arena_planned)
                    xolotl::log::warn("xolotl serve", "layer split, CUDA%d verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                                      gs.dev, (double) gs.ver.arena_held() / 1048576.0, (double) gs.window_arena_planned / 1048576.0);
                split_drive.cache_base[st] = gs.cache.device_slot(0);
                split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                split_drive.pcie_num[st] = pcie_num_of(gs.pcie_frac);
            }
            if (!ok_s) {
                xolotl::log::error("xolotl serve", "layer split, stage %d: %s", st + 1, err.c_str());
                return 1;
            }
        }
        for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
        if (pipe_batch_on) {
            GpuStage& gs = *stages[0];
            float* hand_b = nullptr;
            if (cudaHostAlloc((void**) &hb_host, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &hand_b, hb_host, 0) != cudaSuccess) {
                xolotl::log::error("xolotl serve", "the pipelined windows' buffers failed");
                return 1;
            }
            std::memset(hb_host, 0, hb);
            ver_b.set_route_tail_skip(o.route.tail_skip);
            gs.ver_b.set_route_tail_skip(o.route.tail_skip);
            ver_b.set_route_prior(o.route.prior);
            gs.ver_b.set_route_prior(o.route.prior);
            ver_b.set_stage(0, split_at[0], nullptr, hand_b);
            gs.ver_b.set_stage(split_at[0], -1, hand_b, nullptr);
            const xolotl::core::OnDevice on(gs.dev);
            xolotl::core::VerifyHits vs;
            vs.d_res = gs.d_res;
            vs.h_res = host_res.empty() ? nullptr : host_res.data();
            vs.cache_base = gs.cache.device_slot(0);
            vs.blob = thits.blob;
            vs.slot_off = gs.cache.slot_offsets();
            vs.n_slots = gs.cache.slots();
            if (!fixed_experts(vs, gs.dev)) return 1;
            if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, xolotl::models::qwen4exp::window_rows(o), err)) {
                xolotl::log::error("xolotl serve", "pipelined windows, stage 2: %s", err.c_str());
                return 1;
            }
            ver_b.set_next(&gs.ver_b, &split_drive_b);
            split_drive_b = split_drive;
            xolotl::log::info("xolotl serve", "pipelined windows: on");
        }
        std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
        for (int st = 1; st < n_stages; ++st)
            plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                      " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
        xolotl::log::info("xolotl serve", "layer split: layers %s, one hand-off per window", plan_s.c_str());
    }
    ver.set_route_tail_skip(o.route.tail_skip);
    ver.set_route_prior(o.route.prior);
    if (peer.valid()) ver.set_peer(&peer);   // the window drives the peer tier itself
    for (const auto& xpe : xpeers)
        if (xpe->valid()) ver.add_peer(xpe.get());
    ver.set_cpu_warm(drive.d.pool, drive.d.src);
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, xolotl::models::qwen4exp::window_rows(o), err) ||
        (mtp_on && !mtp.bind(wt, multi_gpu ? &mtp_head : &native_head, ver.final_R_all(), err)) ||
        (df_on && !dflash2.bind(multi_gpu ? &mtp_head : &native_head, n_vocab, err)) ||
        (dm_on && !dmtp.bind(&native_head, n_vocab, err))) {
        xolotl::log::error("xolotl serve", "%s", err.c_str());
        return 1;
    }
    if (df_on && ver.max_t() > dflash2.tap_rows(0)) {
        xolotl::log::error("xolotl serve", "dflash2: windows of %d rows, the drafter's taps hold %d", ver.max_t(),
                           dflash2.tap_rows(0));
        return 1;
    }
    if (window_arena_planned != 0 && ver.arena_held() != window_arena_planned)
        xolotl::log::warn("xolotl serve", "verify window arena %.1f MiB, the expert cache was sized for %.1f MiB",
                          (double) ver.arena_held() / 1048576.0, (double) window_arena_planned / 1048576.0);
    const bool tap_hc_mean = df_on && !dflash2.config().causal;
    if (df_on) {   // the windows and the prompt chunks write the block drafter's taps
        if (!multi_gpu) {
            for (int st = 0; st < n_stages; ++st)
                stage_ver(st).set_dflash2_taps(dflash2.taps(0), dflash2.tap_ld(), dflash2.config().targets, tap_hc_mean);
            sp.set_dflash2_taps(dflash2.taps(1), dflash2.tap_ld(), xolotl::core::Dflash2Drafter::kTapRows, dflash2.config().targets, tap_hc_mean);
        } else {
            auto alloc_mapped_taps = [&](size_t bytes, float*& dev_out) -> bool {
                float* host = nullptr;
                if (cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    xolotl::log::error("xolotl serve", "dflash2: layer-split tap allocation failed");
                    return false;
                }
                if (cudaHostGetDevicePointer((void**) &dev_out, host, 0) != cudaSuccess) {
                    cudaFreeHost(host);
                    xolotl::log::error("xolotl serve", "dflash2: layer-split tap mapping failed");
                    return false;
                }
                std::memset(host, 0, bytes);
                df_tap_hosts.push_back(host);
                return true;
            };
            const size_t dec_bytes = (size_t) ver.max_t() * (size_t) dflash2.tap_ld() * sizeof(float);
            if (!alloc_mapped_taps(dec_bytes, df_tap_dev[0])) return 1;
            if (pipe_batch_on && !alloc_mapped_taps(dec_bytes, df_tap_dev[1])) return 1;
            for (int st = 0; st < n_stages; ++st) {
                const xolotl::core::OnDevice on(st == 0 ? 0 : stages[(size_t) st - 1]->dev);
                stage_ver(st).set_dflash2_taps(df_tap_dev[0], dflash2.tap_ld(), dflash2.config().targets, tap_hc_mean);
            }
            const size_t pf_bytes = (size_t) xolotl::core::Dflash2Drafter::kTapRows * (size_t) dflash2.tap_ld() * sizeof(float);
            df_pf_tap_dev.assign((size_t) n_stages, nullptr);
            for (int st = 0; st < n_stages; ++st)
                if (!alloc_mapped_taps(pf_bytes, df_pf_tap_dev[(size_t) st])) return 1;
            sp.set_dflash2_taps_ring(df_pf_tap_dev, dflash2.tap_ld(), xolotl::core::Dflash2Drafter::kTapRows, dflash2.config().targets, tap_hc_mean);
            for (int st = 1; st < n_stages; ++st) {
                const xolotl::core::OnDevice on(stages[(size_t) st - 1]->dev);
                stages[(size_t) st - 1]->sp.set_dflash2_taps(nullptr, dflash2.tap_ld(), xolotl::core::Dflash2Drafter::kTapRows, dflash2.config().targets, tap_hc_mean);
            }
        }
    }
    if (dm_on) {   // the DMTP drafter's taps take the same wiring (the two block drafters never load together)
        ver.set_dmtp_taps(dmtp.taps(0), dmtp.tap_ld(), dmtp.config().targets);
        sp.set_dmtp_taps(dmtp.taps(1), dmtp.tap_ld(), xolotl::core::DmtpDrafter::kTapRows, dmtp.config().targets);
        if (!xolotl::core::diagnostics().exp_case.empty()) dmtp.set_case_dump(xolotl::core::diagnostics().exp_case);
        xolotl::log::info("xolotl serve", "dmtp drafter: MTP first token + DFlash2 block, %d proposals, windows of %d rows",
                          1 + dmtp.drafts(), o.spec);
    }
    if (pipe_batch_on && !ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, xolotl::models::qwen4exp::window_rows(o), err)) {
        xolotl::log::error("xolotl serve", "pipelined windows: %s", err.c_str());
        return 1;
    }
    if (pipe_batch_on && df_on && multi_gpu) {
        ver_b.set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, tap_hc_mean);
        const xolotl::core::OnDevice on(stages[0]->dev);
        stage_verb(1).set_dflash2_taps(df_tap_dev[1], dflash2.tap_ld(), dflash2.config().targets, tap_hc_mean);
    }
    // the window chains: chain A is ver with its stage partner; chain B is ver_b with stages[0]->ver_b (pipe_batch_on only)
    chains_[0] = Chain{&ver, n_stages > 1 ? &stage_ver(1) : nullptr};
    if (pipe_batch_on) chains_[1] = Chain{&ver_b, &stages[0]->ver_b};
    // each stage's verifier gets its stage's slot sessions (a K/V without batch kernels has none: the slots take turns)
    turns = o.batch > 0 && !cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
    if (turns && o.batch >= 2)
        xolotl::log::warn("xolotl serve", "--kv %s with %d slots: the slots take turns (no batch kernels for this K/V)",
                          o.kv.c_str(), o.batch);
    if (o.batch > 0 && !turns) {
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            std::vector<xolotl::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            xolotl::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
            const xolotl::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, err)) {
                xolotl::log::error("xolotl serve", "slots, stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
    }
    if (pipe_batch_on && o.batch > 0 && !turns) {   // chain B's slot windows: the same slot sessions on each stage
        for (size_t k = 0; k < 2; ++k) {
            std::vector<xolotl::core::SessionState*> ptrs;
            for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
            xolotl::core::Verifier& vk = stage_verb((int) k);
            const xolotl::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
            if (!vk.init_slots(ptrs, err)) {
                xolotl::log::error("xolotl serve", "slots, chain B stage %zu: %s", k + 1, err.c_str());
                return 1;
            }
        }
    }
    for (int st = 0; st < n_stages && n_stages > 1; ++st) {
        split_drive.plan[st] = stage_ver(st).plan_sink();
        if (pipe_batch_on) split_drive_b.plan[st] = stage_verb(st).plan_sink();
    }
    // each stage's verifier takes its own side's graph room (side st = stage st, its card's cache); kv_side() hands out
    // pointers into stage_evicted, so it is sized here before the lambdas can call it
    stage_evicted.assign(stages.size(), {});
    for (int st = 1; st < n_stages; ++st) {
        const int side = st;
        stage_ver(st).graph_room = [this, side](uint64_t bytes, std::string& e) { return graph_room_side(kv_side(side), bytes, e); };
        stage_verb(st).graph_room = [this, side](uint64_t bytes, std::string& e) { return graph_room_side(kv_side(side), bytes, e); };
    }
    // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
    win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
    win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
    return 0;
}

int Engine::capture_windows() {

    ver.graph_room = [this](uint64_t bytes, std::string& e) { return graph_room(bytes, e); };
    ver_b.graph_room = [this](uint64_t bytes, std::string& e) { return graph_room(bytes, e); };
    // every solo window width's graph is captured before READY, not by the first request that needs it
    if (o.serve && stages.empty() && !ver.warm_graphs(err)) {
        xolotl::log::error("xolotl serve", "capturing the verify windows failed: %s", err.c_str());
        return 1;
    }
    S = o.spec;
    S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, S) : S;   // the MTP's windows; suffixes go up to S
    if (mtp_on && S_mtp < S) mtp.set_max_drafts(S_mtp - 1);
    if (dm_on) {   // one MTP draft per round, its pre-head hidden captured for the block: in the graphs before prewarm
        mtp.set_max_drafts(1);
        mtp.set_capture_hidden(true);
    }
    if (mtp_on && !mtp.prewarm(err)) {
        xolotl::log::error("xolotl serve", "capturing the draft graphs failed: %s", err.c_str());
        return 1;
    }
    if (dm_on) {   // the block's draft graphs: one per session's rings, the MTP's T1 outputs beside them
        dmtp.set_draft_sources(mtp.draft_tok_dev(), mtp.draft_prob_dev(), mtp.draft_hidden());
        if (!dmtp.prewarm(err)) {
            xolotl::log::error("xolotl serve", "capturing the dmtp draft graphs failed: %s", err.c_str());
            return 1;
        }
    }
    if (o.release_vram_commit && xolotl::platform::vram_backing_supported()) {
        std::string why;
        if (!xolotl::platform::restore_vram_backing_on_suspend(why))
            xolotl::log::warn("xolotl", "%s; a sleep may lose the VRAM", why.c_str());
        const xolotl::platform::BackingSweep sweep = xolotl::platform::release_vram_backing();
        size_t free_b = 0, total_b = 0;
        if (xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) vram_sweep_used = total_b - free_b;
        else (void) cudaGetLastError();
        xolotl::log::info("xolotl serve", "VRAM commit: %.2f GiB of VRAM backing given back to the commit (%llu regions; "
                          "%.2f GiB kept)", (double) sweep.released_bytes / 1073741824.0,
                          (unsigned long long) sweep.released_regions, (double) sweep.kept_bytes / 1073741824.0);
    }
    ple_table.rearm_keepalive();   // a long load must not lapse the SSD keep-alive window before the first request
    std::printf("INFO %s\n", xolotl::program::spill_words(tier_spill).c_str());   // experts only the file holds
    xolotl::core::LoadProgress::complete();   // the weights bar ends before the engine says ready

    rounds = 0;
    // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images and videos.  The
    // file is one or more xolotl-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
    // order, one per picture and one per two-frame video group; each record's rows go to its run of <|image_pad|> or
    // <|video_pad|> tokens, whose M-RoPE positions are Qwen3-VL's (mrope_positions.hpp): t = p, h = p + y,
    // w = p + x, and the text after the run continues at p + max(nx, ny).
    mrope_identity = true;

    // ---- VRAM <reserve_mib>, between requests, only with --vram-elastic.  It shrinks the expert cache until that
    // much VRAM is free for other programs, or grows it back towards its full size when more than that is free.
    // Never on its own: only this command (the server's POST /v1/vram) moves it.  A shrink gives back the cache's
    // last segments: the experts in their slots become CPU misses, as any expert outside the cache is (no output
    // changes beyond what a smaller cache decodes; in the resident RAM mode each is first copied to a RAM home),
    // the prompt path's loan moves down to the end of what is left
    // (a smaller chunk when it no longer fits).  A grow maps them again and puts each slot's expert back (or, when
    // the adaptive tier already brought that one back, the most-routed missing expert of the same layer); the
    // adaptive tier carries on from there.
    chunk_full = o.prefill_chunk;              // the loan's chunk with the whole cache

    // ---- the elastic KV (core::kElasticKvBase): a session's K/V pools back their cells on demand, out of the expert
    // cache's tail.  `kv_fit` backs `cells` of a session before anything writes them: the work in flight lands,
    // the cache gives back its last segments (their experts become CPU misses, read from their RAM copies), and the
    // pools map that VRAM, zeroed.  `kv_release` gives a session's cells past `cells` back and the cache maps its
    // tail again, each returned slot refilled from RAM.  Both run between windows, never inside one.
    // a request's room past its prompt, and each later step (batch slots: a smaller step, as their base)
    kKvGrowCells = kv_grow_cells(o.batch);
    kv_moves = 0;

    kv_short = false;   // the last kv_fit refused: the cells would take the cache below its floor
    kv_keep_routed = false;
    return 0;
}

}  // namespace xolotl::models::qwen4exp::serve
