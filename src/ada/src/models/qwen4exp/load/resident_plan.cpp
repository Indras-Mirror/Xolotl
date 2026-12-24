#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/core/checkpoint_transfer.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "context.hpp"
#include "pin_plan.hpp"
#include "peer_keep.hpp"

namespace xolotl::models::qwen4exp::generate {

int resident_plan(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& ss = *context.ss;
    auto& stages = *context.stages;
    auto& srcp = *context.srcp;
    auto& pool_store = *context.pool_store;
    auto& auto_resident_bytes = *context.auto_resident_bytes;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;
    auto& kv_tail_slots = *context.kv_tail_slots;
    auto& cache_fill_bytes = *context.cache_fill_bytes;
    auto& peer_split_bytes = context.peer_split_bytes;
    auto& peer_expert_room = context.peer_expert_room;
    auto& peer = *context.peer;
    auto& drive = *context.drive;
    auto& d_res = *context.d_res;

    if (g.dense()) {
        // No experts: no RAM copy, pool of expert workers, loans or peers.  What the later stages read is set to its empty value.
        auto no_share = []() {};
        int64_t no_pct = 90;
        int64_t max_chunk = 16384;
        int64_t ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
        bool no_adapt = false;
        xolotl::core::FileCache no_file_cache;
        int64_t no_lend = -1;
        std::vector<std::pair<int32_t, int32_t>> no_held, no_only;
        uint64_t no_only_bytes = 0;
        auto no_peer = []() -> int { return 0; };
        auto& pool = pool_store.emplace(1, xolotl::kernels::cpu::PoolAffinity::All);
        drive.d.pool = &pool;
        context.measure_pinned_share = no_share;
        context.lend_pct_for_share = []() -> int64_t { return kMaxLendPct; };
        context.auto_lend_pct = &no_pct;
        context.kMaxAutoChunk = &max_chunk;
        context.auto_ceiling = &ceiling;
        context.open_peer = no_peer;
        context.adapt_fast_on = &no_adapt;
        context.file_cache = &no_file_cache;
        context.lend_from = &no_lend;
        context.stage_held = &no_held;
        context.pool = &pool;
        context.peer_only = &no_only;
        context.peer_only_bytes = &no_only_bytes;
        return split_plan(context);
    }
    // ================================ THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <drafts accepted>
    //          <drafts offered> <prompt tokens reused> ... <prompt tokens read>   (see the DONE line below)
    //
    // Before that, `RESUME <n>` (n prompt tokens are not read again), `PP <position> <prompt_tokens> <ms> <tok/s>`
    // after every prompt chunk (`PL`, the same fields, inside a chunk: the position is an estimate), and `REUSED <n>` once the prompt is read.  (`ERR <message>` instead when a request
    // cannot run; `STOP` ends the running request at its next step; `QUIT` ends the process.)  A request continues
    // from the live session or the longest conversation checkpoint its prompt starts with (see ConvCheckpoint),
    // otherwise from an empty sequence (`session_zero`); the rest of the prompt goes through the batched prompt path
    // and its last token through the first verify window - the path all three model files share.  Decoding is greedy.
    // The expert-cache slots (from the end of the cache) that hold the prompt path's buffers for a chunk, and the
    // bytes from the first of them to the end.
    // the share of expert bytes the arena could pin (sizes the prompt path's lend cap); measured again once the RAM
    // complement is pinned, since a source pins nothing before that
    auto measure_pinned_share = [&]() {
        if (srcp == nullptr || o.prefill_chunk <= 0) return;
        uint64_t pinned = 0, total = 0;
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_size(l, e);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        xolotl::prefill::Prefill::set_pinned_share(total ? (double) pinned / (double) total : 1.0);
    };
    measure_pinned_share();
    // The share of a cache a lent prompt chunk may take: 90% when the copies are DMA from pinned RAM, 85% when host
    // copies are the limit (lending more only streams more through them).
    auto lend_pct_for_share = [] { return xolotl::prefill::Prefill::pinned_share() >= 0.9 ? kMaxLendPct : (int64_t) 85; };
    int64_t auto_lend_pct = lend_pct_for_share();
    // The largest chunk --prefill auto may pick: the operator's ceiling (--prefill auto:N) and never past the context,
    // but never below 8192.  A bare `auto` is cut back once the RAM complement is built (below) to what the lend can
    // fund, and again to the fewest-equal-chunks cap when a prompt is read; without the resident RAM mode there is no
    // complement to size it from, so it stays at 8192.
    // On one card that holds every expert in VRAM a chunk past 16384 tokens costs more than it saves: the loan it needs
    // refills after the prompt, and the refill is the PCIe link's.  When experts stream from RAM, every chunk streams
    // them again, so fewer, longer chunks read faster and that card keeps the larger cap; so do cards in a mode of their
    // own (gpu-mode peer, layer split).
    // STQ PAIR1 packs dequantize routed experts to FP16 per chunk, so splitting a ~16K-24K prompt into two chunks
    // doubles expert dequant and GEMM launch work; allow up to 32768 tokens per chunk (bounded by lendable cache slots).
    const auto& ex_lay = xolotl::kernels::cpu::expert_layout();
    bool stq_dequant = false;
    if (ex_lay.native) {
        for (const auto& lf : ex_lay.fmt)
            if (xolotl::kernels::cpu::stq_pair_supported(lf.gu_type)) { stq_dequant = true; break; }
    }
    const bool experts_in_vram = cache_fill_bytes >= expert_total_bytes;
    const int64_t kMaxAutoChunk = o.gpus.cards.size() <= 1 && experts_in_vram
                                      ? (stq_dequant ? 32768 : 16384)
                                      : ex_lay.max_blob > (3u << 19) ? 65536 : (stq_dequant ? 32768 : 16384);
    int64_t auto_ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
    if (o.prefill_auto_fit && !o.resident_cpu_experts) auto_ceiling = 8192;
    // The peer tiers' fill (gpu-mode peer, the shared driver over TierPeers): 0, or the start's exit code.  With
    // --peer-exclusive it is done before the RAM complement, which then leaves the peers' experts out, so they are read
    // from the file here and held only on the peers.
    auto open_peer = [&]() -> int {
        // the GDN mixer split loads the first peer's key heads after its tier is filled, beside its prompt buffers
        int d0 = 0;
        cudaGetDevice(&d0);
        // the RAM copy, when it is registered after the start's pass, maps itself on each card then
        const uint64_t pin_map = xolotl::core::pin_mapping_bytes(context.src->pin_pending());
        // the keep each peer holds before its deal (peer_keep.hpp): the free figure is measured after the tier loads, so
        // the tier's term is 0; the first peer's split and prompt rows load after its tier fills
        const engine_local::PeerKeep keep{0, pin_map, (uint64_t) peer_split_bytes(d0), peer_prompt_bytes()};
        TierPeers::Open in;
        in.profile = &profile;
        in.main = &xcache;
        in.src = srcp;
        in.reads = context.reads;
        in.after = context.after;
        in.n_layers = g.n_layers;
        in.n_expert = g.n_expert;
        in.n_embd = g.n_embd;
        in.n_ff = g.n_ff;
        in.reserve = (uint64_t) std::max(o.peer_reserve_mib, 128) << 20;
        if (!o.peer_reserves_mib.empty() && o.gpus.cards.size() > 1) {
            in.reserves.reserve(o.gpus.cards.size() - 1);
            for (size_t p = 0; p + 1 < o.gpus.cards.size(); ++p)
                in.reserves.push_back((uint64_t) std::max(o.peer_reserve_for(p), 128) << 20);
        }
        in.keep = [keep](size_t card) -> uint64_t { return engine_local::peer_keep_bytes(keep, card == 1); };
        // the prompt stages, when the split is still wanted with its stages laid out (prompt_split cuts their layers)
        in.stages = context.split_want != nullptr && *context.split_want && context.pstages != nullptr && !context.pstages->empty();
        // copies need the RAM copy behind them: an exclusive tier's experts have none
        in.copies = !o.peer_exclusive;
        context.peers->set_open(in);
        if (!context.peers->peer_open(o.gpus, err)) {
            xolotl::log::error("xolotl", "%s", err.c_str());
            return err.rfind("gpu-mode peer:", 0) == 0 ? 2 : 1;   // a refusal, or a failure
        }
        return 0;
    };
    // what experts left in the file read through the OS file cache: every expert of the largest layer, and one prompt
    // chunk's reads for the lent slots the copy leaves out (sized below, with the lent slots)
    xolotl::core::FileCache file_cache;
    for (int64_t l = 0; l < g.n_layers; ++l)
        file_cache.layer_bytes = std::max<uint64_t>(file_cache.layer_bytes,
                                                    xolotl::kernels::cpu::expert_layout().layer_total_bytes(l));
    // --serve: free places in the RAM copy take the evicted experts (no exchange buffers)
    const bool adapt_fast_on = o.serve && o.adapt_every > 0 && o.adapt_swaps > 0;
    // ---- the host buffers serving takes at its peak, before the RAM copy reads the free memory: RAM held for the prompt
    // path's two PLE row buffers and a layer split's hand-off buffers at the largest chunk a prompt may be read in, and
    // the solo chain's checkpoints (--prompt-cache, within --checkpoint-pool-mib); the serve start adds the slots'
    // checkpoints to that pool from the RAM the copy leaves
    {
        const int64_t chunk_max = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
        bool ok = true;
        if (o.serve && chunk_max > 0) {
            for (int b = 0; ok && b < 2; ++b) ok = xolotl::core::host_plan((size_t) chunk_max * (size_t) g.n_embd * sizeof(float));
            for (size_t i = 0; ok && i < stages.size(); ++i)   // the main card and every stage but the last hand rows on
                for (int b = 0; ok && b < 2; ++b)
                    ok = xolotl::core::host_plan((size_t) chunk_max * (size_t) (g.hc * g.n_embd) * sizeof(float));
        }
        if (ok && o.serve && o.prompt_cache > 0) {
            uint64_t bytes = 0;   // a checkpoint: every stage's part
            std::vector<uint64_t> parts;
            checkpoint_parts(g, ss, stages, bytes, parts);
            const CheckpointBlocks cb = checkpoint_blocks(bytes, parts, (uint64_t) o.checkpoint_pool_mib << 20,
                                                          o.prompt_cache, 0);
            if (cb.pool == 0)
                return fatal_start_error("--checkpoint-pool-mib " + std::to_string(o.checkpoint_pool_mib) +
                                         " fits fewer than two checkpoints of this model (" +
                                         std::to_string((bytes + (1u << 20) - 1) >> 20) +
                                         " MiB each): raise it, or turn checkpoints off with --prompt-cache 0");
            // each session's part, and the one a save fills before the least recently used leaves
            for (size_t i = 0; ok && i < parts.size(); ++i)
                ok = xolotl::core::CheckpointBytes::allocator_type::reserve(parts[i], cb.keep, &xolotl::core::kCheckpointPin);
        }
        if (!ok) return fatal_start_error("out of host memory for the prompt path's and the checkpoints' buffers");
    }
    // the GPU cache's last slots are lent to the prompt path (and the elastic KV): their experts are kept in RAM too
    int64_t lend_from = -1;
    int64_t lend_chunk = o.prefill_chunk;
    if (o.prefill_chunk > 0 && d_res != nullptr && xcache.slots() > 0) {
        int64_t chunk = o.prefill_chunk;
        const int64_t k = serve_loans::plan_lend(chunk, xcache, g, ss, o.prefill_auto, auto_ceiling,
                                                (int) auto_lend_pct);
        if (k > 0) { lend_from = xcache.slots() - k; lend_chunk = chunk; }
    }
    // a layer split: the stages' caches are GPU tiers the RAM copy leaves out, except each one's last slots, which the
    // prompt path lends for the chunk the first card's loan was sized for
    std::vector<std::pair<int32_t, int32_t>> stage_held;
    uint64_t stage_lent_bytes = 0;
    for (const auto& stp : stages) {
        const int64_t first = lend_from >= 0
            ? stp->cache.slots() - serve_loans::cache_slots_for(stp->cache, xolotl::prefill::Prefill::bytes_needed(g, stp->ss, lend_chunk))
            : stp->cache.slots();
        for (const auto& pr : stp->profile) {
            const int32_t slot = stp->cache.slot_of(pr.first, pr.second);
            if (slot < 0) continue;
            if (slot < first) stage_held.push_back(pr);
            else stage_lent_bytes += xolotl::kernels::cpu::expert_layout().blob_size(pr.first, pr.second);
        }
    }
    // the elastic KV's tail keeps its experts in RAM too (a slot lent to the KV becomes a CPU miss read from RAM),
    // below it the prompt path's lend region as before: the RAM decides how far down that goes, as it does today
    if (kv_tail_slots > 0)
        lend_from = lend_from >= 0 ? std::max<int64_t>(0, lend_from - kv_tail_slots) : xcache.slots() - kv_tail_slots;
    // ---- the start-up picks for the settings the user left out (peer-exclusive, resident RAM, pool affinity and
    // size): one pure rule over what this machine and pack have, so a given setting is never replaced.  The pool is
    // built here, with the picks.
    {
        namespace bp = xolotl::program;
        namespace cpu = xolotl::kernels::cpu;
        const auto topo = xolotl::platform::detect_cpu_topology(true, xolotl::platform::CpuAffinity::All);
        bp::AutoInputs in;
        in.ram_total = xolotl::platform::total_physical_memory();
        // the RAM copy is sized from the total RAM (a container's cap lowers it), not the free reading: the page
        // cache the load drops is not free RAM.  A pinned copy is sized from what may be pinned instead.
        uint64_t base_ram = o.resident_pin ? xolotl::platform::pinnable_memory() : in.ram_total;
        if (base_ram == 0) base_ram = xolotl::platform::available_memory();
        if (xolotl::platform::HostMemory hm; xolotl::platform::host_available_memory(hm))
            if (hm.cgroup_limit < base_ram) base_ram = hm.cgroup_limit;
        in.ram_available = base_ram > 0 ? base_ram : xolotl::platform::available_memory();
        in.peer = o.peer_devices.size() == 1 && o.resident_cpu_experts;   // peer-exclusive: one tier card
        in.serve = o.serve;
        in.worker_cores = (int) topo.worker_cores.size();
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.hybrid = topo.is_hybrid;
        in.cpu_quota = cpu::cgroup_cpu_quota();
        const uint64_t lent_bytes =
            (lend_from >= 0 ? (uint64_t) (xcache.slots() - lend_from) * xolotl::kernels::cpu::expert_layout().max_blob : 0) +
            stage_lent_bytes;
        file_cache.prompt_file_bytes = std::min<uint64_t>(lent_bytes, xolotl::platform::kPromptFileReadBytes);
        in.file_cache = file_cache;
        in.complement_full = expert_total_bytes - std::min(expert_total_bytes, cache_fill_bytes);
        in.complement_peer_excl = in.complement_full - std::min(in.complement_full, peer_expert_room());
        // the RAM copy also holds the free places the adaptive swaps use (see set_spares)
        const uint64_t blob = xolotl::kernels::cpu::expert_layout().max_blob;
        const uint64_t spares_full = adapt_fast_on ? (uint64_t) o.adapt_swaps * kSatBoost * blob : 0;
        const uint64_t spares_excl =
            adapt_fast_on ? (uint64_t) (o.adapt_swaps * kSatBoost + std::max(o.peer_adapt_swaps, o.adapt_swaps)) * blob : 0;
        // the lent slots' copies and the spares are kept as far as RAM allows: they do not decide whether the complement fits
        in.extra_full = lent_bytes + spares_full;
        in.extra_peer_excl = lent_bytes + spares_excl;
        in.floor_bytes = in.ram_available - xolotl::core::ram_tier_room(
            in.ram_available,
            std::max(o.resident_headroom, xolotl::core::plan_reserve(xolotl::platform::ram_reserve())) +
                xolotl::core::pin_tracking_bytes(xolotl::core::host_plan_bytes()),
            o.resident_pin);
        bp::AutoGiven& gv = in.given;
        if (!(in.peer && in.serve) || o.peer_exclusive_given) {   // not applicable, or given
            gv.peer_exclusive = true;
            gv.peer_exclusive_value = o.peer_exclusive;
        }
        if (!o.resident_cpu_experts || o.resident_budget_given) {
            gv.resident = true;
            gv.resident_gb = (double) o.resident_budget / 1073741824.0;
        }
        if (o.pool_affinity_given) {
            gv.pool_affinity = true;
            gv.pool_affinity_value = o.pool_affinity == cpu::PoolAffinity::All    ? bp::AutoAffinity::All
                                     : o.pool_affinity == cpu::PoolAffinity::PCores ? bp::AutoAffinity::PCores
                                                                                    : bp::AutoAffinity::Auto;
        }
        if (o.pool_workers_given && o.pool_workers > 0) {
            gv.pool_workers = true;
            gv.pool_workers_value = o.pool_workers;
        }
        const bp::AutoPlan plan = bp::choose_auto(in);
        auto_resident_bytes = plan.resident_bytes;
        if (plan.peer_exclusive_src == bp::AutoSource::Auto) o.peer_exclusive = plan.peer_exclusive;
        const cpu::PoolAffinity affinity = plan.pool_affinity == bp::AutoAffinity::All    ? cpu::PoolAffinity::All
                                           : plan.pool_affinity == bp::AutoAffinity::PCores ? cpu::PoolAffinity::PCores
                                                                                            : cpu::PoolAffinity::Auto;
        const std::string line = bp::auto_flags_line(plan);
        if (!line.empty()) {
            // the server reads the engine's status lines on stdout
            if (o.serve) { std::printf("%s\n", line.c_str()); std::fflush(stdout); }
            else xolotl::log::info("xolotl generate", "%s", line.c_str());
        }
        auto& pool = pool_store.emplace(cpu::PoolCount{plan.pool_workers, plan.pool_workers_low}, affinity);
        if (pool.is_hybrid() && pool.affinity() != cpu::PoolAffinity::All) {
            const char* aff_str = pool.affinity() == cpu::PoolAffinity::PCores ? "p-cores" : "auto";
            xolotl::log::info("xolotl generate", "hybrid CPU detected (%d P-cores / %d threads, %d E-cores), pool workers: %d, affinity: %s",
                         pool.p_cores(), pool.p_threads(), pool.e_cores(), pool.workers(), aff_str);
        }
        char quota_note[64] = "";
        if (plan.pool_workers_src == bp::AutoSource::Auto && in.cpu_quota > 0 &&
            plan.pool_workers == (std::max)(1, (int) in.cpu_quota - 1))
            std::snprintf(quota_note, sizeof quota_note, " (quota %.2f CPUs)", in.cpu_quota);
        xolotl::log::info("xolotl generate", "%d expert-pool workers%s + the host thread%s", pool.workers(), quota_note,
                     o.no_pool ? " (UNUSED: --no-pool)" : "");
        drive.d.pool = &pool;
    }
    auto& pool = *pool_store;
    std::vector<std::pair<int32_t, int32_t>> peer_only;   // experts only the peer holds (--peer-exclusive)
    uint64_t peer_only_bytes = 0;
    if (o.resident_cpu_experts && o.peer_exclusive && o.peer_device >= 1) {
        if (const int rc = open_peer()) return rc;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (peer.has(l, e)) {
                    peer_only.emplace_back((int32_t) l, (int32_t) e);
                    peer_only_bytes += xolotl::kernels::cpu::expert_layout().blob_size(l, e);
                }
    }

    context.measure_pinned_share = measure_pinned_share;
    context.lend_pct_for_share = lend_pct_for_share;
    context.auto_lend_pct = &auto_lend_pct;
    context.kMaxAutoChunk = &kMaxAutoChunk;
    context.auto_ceiling = &auto_ceiling;
    context.open_peer = open_peer;
    context.adapt_fast_on = &adapt_fast_on;
    context.file_cache = &file_cache;
    context.lend_from = &lend_from;
    context.stage_held = &stage_held;
    context.pool = &pool;
    context.peer_only = &peer_only;
    context.peer_only_bytes = &peer_only_bytes;
    return split_plan(context);
}

}
