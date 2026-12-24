#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/program/image_loan.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "split_budget.hpp"
#include <chrono>
#include <thread>

namespace xolotl::models::qwen4exp::generate {

int cache_fill(Context& context) {
    auto& o = *context.o;
    auto& split_at = *context.split_at;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& model_bytes = *context.model_bytes;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& cuda0_fixed_bytes = *context.cuda0_fixed_bytes;
    auto& wt = *context.wt;
    auto& stages = *context.stages;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& srcp = *context.srcp;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;

    if (g.dense()) {   // no experts, no tier to fill
        uint64_t no_fill_bytes = 0;
        context.cache_fill_bytes = &no_fill_bytes;
        context.peer_split_bytes = [](int) -> int64_t { return 0; };
        context.peer_expert_room = []() -> uint64_t { return 0; };
        return token_path(context);
    }
    // ---- fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    uint64_t cache_fill_bytes = 0;   // what the GPU cache took from the profile (counted by its load phase)
    // The model's bytes against what the tiers will hold, from the same quantities the loader uses: the primary card
    // keeps its weights and the cache just sized, the peer card its free memory less its buffers and reserve, and the
    // RAM copy the room past the headroom.  With the file-backed modes the rest is read from the SSD (the default
    // arena mode was checked against the RAM above).
    // what the verify window's splits (the head by vocabulary, the GDN mixer by key head) load on the peer after its
    // expert tier is filled, when the GDN mixer split is taken; without it the head's peer rows fit in what the tier
    // leaves free
    auto peer_split_bytes = [&](int dev0) -> int64_t {
        const int64_t gs = xolotl::core::Verifier::gs_peer_bytes(wt, g, dev0, o.peer_device);
        if (gs == 0) return 0;
        const int64_t hs = native_head.weights() != nullptr
            ? xolotl::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd,
                                                    xolotl::models::qwen4exp::window_rows(o), dev0, o.peer_device) : 0;
        return hs + gs;
    };
    // what one peer card can hold of experts: its free memory less its tier's buffers and reserve
    auto card_room = [&](int dev, size_t peer_idx, int cur) -> uint64_t {
        size_t pfree = 0, ptotal = 0;
        if (cudaSetDevice(dev) != cudaSuccess || xolotl::core::gpu_mem_info(&pfree, &ptotal) != cudaSuccess) return 0;
        const uint64_t reserve = ((uint64_t) std::max(o.peer_reserve_for(peer_idx), 128) << 20) +
                                 (dev == o.peer_device ? peer_prompt_bytes() : 0) +
                                 xolotl::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) +
                                 (dev == o.peer_device ? (uint64_t) peer_split_bytes(cur) : 0);
        return (uint64_t) pfree > reserve ? (uint64_t) pfree - reserve : 0;
    };
    auto peer_expert_room = [&]() -> uint64_t {
        uint64_t room = 0;
        if (o.peer_device < 1) return 0;
        int cur = 0, count = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        for (size_t p = 0; p < o.peer_devices.size(); ++p)   // (each card once: gpu names a card once)
            if (o.peer_devices[p] < count) room += card_room(o.peer_devices[p], p, cur);
        (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        return room;
    };
    if (model_bytes > 0 && o.mmap_experts) {
        const auto free_ram = xolotl::core::conversation_available_memory();
        if (free_ram) {
            uint64_t cache_bytes_now = 0;
            if (!profile.empty() && srcp != nullptr) {
                const int64_t n = xcache.per_layer_admission()
                                      ? (int64_t) profile.size()
                                      : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
                for (int64_t i = 0; i < n; ++i)
                    cache_bytes_now += xolotl::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
            }
            cache_bytes_now = std::min(cache_bytes_now, expert_total_bytes);
            const uint64_t vram = cuda0_fixed_bytes + cache_bytes_now;
            uint64_t outside = expert_total_bytes - cache_bytes_now;   // the experts no cache on the primary holds
            uint64_t ram = xolotl::core::ram_tier_room(
                o.resident_pin ? std::min(*free_ram, xolotl::platform::pinnable_memory()) : *free_ram,
                std::max(o.resident_headroom, xolotl::core::plan_reserve(xolotl::platform::ram_reserve())), o.resident_pin);
            if (o.resident_cpu_experts && (o.resident_budget > 0 || o.resident_soft)) {
                const uint64_t margin = 256ull << 20;
                ram = ram > margin ? ram - margin : 0;
                if (o.resident_budget > 0) ram = std::min(ram, o.resident_budget);
            }
            // the peer tier holds experts too: what its card has free beyond its buffers and the reserve it leaves
            uint64_t peer_vram = peer_expert_room();
            peer_vram = std::min(peer_vram, outside);
            outside -= peer_vram;
            if (model_bytes > vram + peer_vram + ram) {
                ram = std::min(ram, outside);
                if (model_bytes > vram + peer_vram + ram)
                    xolotl::log::warn("xolotl", "model %.1f GiB, free VRAM + RAM %.1f GiB: the rest is read from "
                                         "the SSD while generating (slow)",
                                 (double) model_bytes / 1073741824.0,
                                 (double) (vram + peer_vram + ram) / 1073741824.0);
            }
        }
    }
    if (!profile.empty() && srcp != nullptr) {
        // per layer, a full layer skips only its own pairs - each layer takes its hottest experts until its range is
        // full
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        uint64_t fill_bytes = 0;
        uint64_t fill_total = 0;
        for (int64_t i = 0; i < want; ++i)
            fill_total += xolotl::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
        cache_fill_bytes = fill_total;
        // the slots are handed out in profile order, then the blobs are read and copied together
        std::vector<std::pair<int32_t, int32_t>> fill_pairs;
        std::vector<int32_t> fill_slots;
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == xolotl::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            fill_pairs.push_back(profile[(size_t) i]);
            fill_slots.push_back(slot);
            fill_bytes += xolotl::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
        }
        if (!xolotl::core::plan_cache_slots(*context.reads, *srcp, xcache, 0, fill_pairs.data(), fill_slots.data(),
                                            (int64_t) fill_pairs.size(), err)) {
            xolotl::log::error("xolotl generate", "the profile fill failed: %s", err.c_str());
            return 1;
        }
        prefilled += (int64_t) fill_pairs.size();
        // **AND ONE SLOT IS READ BACK AND COMPARED** once the pass has filled it.  A residency table that is right about
        // indices and wrong about bytes produces a plausible token, which is this project's most expensive failure mode;
        // the cache's own `verify_slot` is the check and it costs one blob-sized D2H at startup.
        if (prefilled > 0)
            context.after->push_back([&xcache, &profile, srcp](std::string& e) {
                const xolotl::core::OnDevice on(0);
                return xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                          srcp->blob(profile[0].first, profile[0].second), e,
                                          (int64_t) xolotl::kernels::cpu::expert_layout().blob_size(profile[0].first, profile[0].second));
            });
        xolotl::log::info("xolotl generate", "pre-filled %lld of %lld slots from the profile (%.0f MB, read in the start's "
                             "pass; slot 0 verified after it)",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), (double) fill_bytes / 1e6);
    }

    for (size_t si = 0; si < stages.size(); ++si) {
        GpuStage& st = *stages[si];
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        const xolotl::core::OnDevice on(st.dev);
        // Prepare this stage's cuBLAS handle and verify kernel tables before reading free VRAM, matching CUDA0.
        if (o.serve && o.prefill_chunk > 0 && !xolotl::prefill::Gemm::prepare_handle(err))
            return fatal_start_error("layer split, CUDA" + std::to_string(st.dev) + ": " + err);
        if (o.serve) xolotl::core::Verifier::prepare_device();

        size_t fb = 0, tb = 0;
        if (const cudaError_t e = xolotl::core::gpu_mem_info(&fb, &tb); e != cudaSuccess) {
            (void) cudaGetLastError();
            xolotl::log::error("xolotl generate", "layer split, CUDA%d free memory: %s", st.dev,
                               cudaGetErrorString(e));
            return 1;
        }

        const int rows = xolotl::models::qwen4exp::window_rows(o);
        const size_t bk = si + 1;   // bslot_ss[0] is CUDA0's slots
        const bool slot_windows = !context.bslot_ss->empty() && cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        const int stage_batch_slots = (slot_windows && bk < context.bslot_ss->size())
            ? (int) (*context.bslot_ss)[bk].size() : 0;
        const bool last = si + 1 == stages.size();
        const bool pf_borrow = *context.pf_borrow;
        const int64_t kv_floor = *context.kv_floor;

        std::vector<int64_t> stage_blobs;
        stage_blobs.reserve(st.profile.size());
        for (const auto& pr : st.profile) stage_blobs.push_back((int64_t) lay.blob_size(pr.first, pr.second));

        const int64_t min_chunk = o.prefill_auto ? 256 : explicit_loan_floor(o.prefill_chunk);
        const uint64_t min_pf_bytes = (o.serve && o.prefill_chunk > 0)
            ? xolotl::prefill::Prefill::bytes_needed(g, st.ss, min_chunk) : 0;
        const MinCache mc = (o.serve && pf_borrow && !stage_blobs.empty())
            ? min_working_cache(stage_blobs, min_pf_bytes, o.prefill_auto, kMinLendPct)
            : MinCache{1, stage_blobs.empty() ? 0 : ((uint64_t) stage_blobs[0] + 255ull) / 256ull * 256ull, false};

        auto fill_for = [&](int64_t budget_bytes) {
            std::vector<int64_t> out;
            int64_t used = 0;
            for (const int64_t b0 : stage_blobs) {
                const int64_t b = (b0 + 255) / 256 * 256;
                if (used + b > budget_bytes) break;
                used += b;
                out.push_back(b0);
            }
            return out;
        };
        const xolotl::core::NativeHead::Form st_form = st.head.loaded() ? st.head.form() : xolotl::core::NativeHead::Form{};
        const xolotl::core::WeightRef* st_wo = st.wt.find("output.weight");   // a stage without the head has no windows' logits
        const uint64_t verify_arena = o.serve && st_wo != nullptr ? xolotl::core::Verifier::arena_bytes(
            g, st.head.loaded() ? &st_form : nullptr, st_wo->ne1, st.ss.k, st.ss.qsa_states[st.ss.qsa_primary()].max_cells, rows) : 0;
        st.window_arena_planned = verify_arena;
        // what this stage allocates after its cache, from the sizing functions that allocate it
        auto post_cache_bytes = [&]() -> uint64_t {
            StagePostCache spc;
            if (!o.serve) return 0;
            spc.verify_arena = verify_arena;
            spc.verify_copies = (*context.pipe_batch_want && si == 0) ? 2 : 1;   // chain B's own verifier
            if (stage_batch_slots > 0)
                spc.slots_arena = xolotl::core::Verifier::slots_arena_bytes(g, st.ss.k, stage_batch_slots, rows);
            spc.start_runtime = serve::kStartRuntimeBytes;
            if (o.prefill_chunk > 0) spc.prompt_late = serve::kPromptLateBytes;
            if (o.prefill_chunk > 0 && (!pf_borrow || mc.holds_all))
                spc.prompt_own = xolotl::prefill::Prefill::bytes_needed(
                    g, st.ss, o.prefill_auto ? 1024 : o.prefill_chunk);
            if (!o.no_pool && !profile.empty())
                spc.residency_table = (uint64_t) (g.n_layers * g.n_expert) * sizeof(int32_t);
            if (last) {
                spc.head_hist = serve::kHistSlots * sizeof(int32_t);
                spc.wide_sampler = xolotl::kernels::sampler_wide_bytes((int) n_vocab);
            }
            if (o.batch >= 2 && stage_batch_slots > 0 && kv_floor <= 0)
                spc.batch_graphs = (uint64_t) (xolotl::core::Verifier::batch_graph_count(rows) * kBatchGraphReservePerCount);
            spc.pin_map = context.pin_map_bytes > 0
                ? context.pin_map_bytes
                : (o.resident_cpu_experts && o.resident_pin ? xolotl::core::pin_mapping_bytes(expert_total_bytes) : 0);
            return stage_post_cache_bytes(spc);
        };
        uint64_t post_b = 0;
        int64_t reserve_b = 0, room = 0;
        std::vector<int64_t> sized;
        auto plan_cache = [&]() {
            post_b = post_cache_bytes();
            reserve_b = (int64_t) o.vram_reserve_mib << 20;
            room = std::max<int64_t>((int64_t) fb - reserve_b - (int64_t) post_b, 0);
            sized = fill_for(room);
        };
        plan_cache();
        // chain B needs every expert of this stage's layers to have a slot; without them it goes off and its reserve goes back
        if (*context.pipe_batch_want && sized.size() < (size_t) (st.le - st.lb) * (size_t) g.n_expert) {
            chain_b_off(context, st.dev);
            plan_cache();
        }

        xolotl::log::info("xolotl generate", "layer split, CUDA%d: %.2f GiB free of %.2f, %d MiB reserved "
                             "(+%lld MiB for what loads after) -> %.2f GiB for experts (%zu slots)",
                          st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, o.vram_reserve_mib,
                          (long long) (post_b >> 20), (double) room / 1073741824.0, sized.size());

        // as CUDA0 (cache_size.cpp): the elastic KV's tail of this stage's sessions (--vram-elastic stays off under a split)
        if (kv_floor > 0) {
            int64_t tail = 0;
            auto add = [&](const xolotl::core::SessionState& s) {
                tail += xolotl::core::session_kv_bytes_for(s, s.max_cells) - xolotl::core::session_kv_bytes_for(s, kv_floor);
            };
            add(st.ss);
            if (bk < context.bslot_ss->size())
                for (const auto& u : (*context.bslot_ss)[bk])
                    if (u.get() != &st.ss) add(*u);   // (slot 0 is the stage's own session)
            // as CUDA0's tail (cache_size.cpp): the reserve and the window graphs' headroom come out of it, and the request
            // is rounded up to a granule
            st.cache.set_elastic_tail(xolotl::program::kv_tail_bytes(
                std::max<int64_t>(0, tail), (int64_t) o.vram_reserve_mib << 20, slot_windows ? (int64_t) serve::kGraphHeadroom : 0,
                (int64_t) std::max<uint64_t>(xolotl::core::vmm::granularity(), 1)));
        }

        auto shrink_stage = [&](int64_t keep_bytes) -> bool {
            sized = fill_for(keep_bytes);
            return !sized.empty();
        };
        auto stage_cache_bytes = [&]() -> int64_t {
            int64_t b = 0;
            for (const int64_t s : sized) b += (s + 255) / 256 * 256;
            return b;
        };

        if (sized.empty()) {
            xolotl::log::error("xolotl generate", "layer split, CUDA%d expert cache: no room (%.2f GiB free, %d MiB "
                                 "reserved, %lld MiB for runtime buffers; needs at least %lld slots / %lld MiB). "
                                 "Set --vram-reserve-mib lower, use fewer slots (--max-running), a shorter context "
                                 "(--max-context), a smaller chunk (--prefill) or --kv nvfp4",
                               st.dev, (double) fb / 1073741824.0, o.vram_reserve_mib, (long long) (post_b >> 20),
                               (long long) mc.slots, (long long) (mc.bytes >> 20));
            return 1;
        }

        // Touch the opened cache and verify the reserve plus post-cache workspace remain free, matching CUDA0.
        const int64_t want_free = reserve_b + (int64_t) post_b;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            if (!st.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
                if (failed < 8 && shrink_stage(stage_cache_bytes() / 4 * 3)) {
                    ++failed;
                    xolotl::log::warn("xolotl generate", "layer split, CUDA%d expert cache: %s; trying %zu slots",
                                      st.dev, err.c_str(), sized.size());
                    continue;
                }
                xolotl::log::error("xolotl generate", "layer split, CUDA%d expert cache: %s", st.dev, err.c_str());
                return 1;
            }
            if (attempt - failed >= 6) break;
            cudaMemset(st.cache.device_slot(0), 0, (size_t) st.cache.bytes());
            cudaDeviceSynchronize();
            size_t fb_after = 0, tb_after = 0;
            xolotl::core::gpu_mem_info(&fb_after, &tb_after);
            for (int settle = 0; settle < 3 && (int64_t) fb_after < want_free - (64ll << 20); ++settle) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                size_t fb2 = 0, tb2 = 0;
                xolotl::core::gpu_mem_info(&fb2, &tb2);
                if (fb2 > fb_after) fb_after = fb2;
                else if (settle > 0) break;
            }
            const int64_t keep_bytes = stage_cache_shrink_bytes(st.cache.bytes(), (int64_t) fb_after, want_free, zero_reads);
            if (keep_bytes < 0) break;
            xolotl::log::warn("xolotl generate", "layer split, CUDA%d: only %lld MiB free once the slots are written "
                                 "(need %lld MiB for %d MiB reserve + %lld MiB runtime buffers); shrinking the expert cache",
                              st.dev, (long long) (fb_after >> 20), (long long) (want_free >> 20),
                              o.vram_reserve_mib, (long long) (post_b >> 20));
            st.cache.close();
            cudaDeviceSynchronize();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (!shrink_stage(keep_bytes)) {
                xolotl::log::error("xolotl generate", "layer split, CUDA%d expert cache: no room after settling "
                                     "(%lld MiB free, need %lld MiB for %d MiB reserve + %lld MiB runtime buffers). "
                                     "Set --vram-reserve-mib lower, use fewer slots (--max-running), a shorter context "
                                     "(--max-context), a smaller chunk (--prefill) or --kv nvfp4",
                                   st.dev, (long long) (fb_after >> 20), (long long) (want_free >> 20),
                                   o.vram_reserve_mib, (long long) (post_b >> 20));
                return 1;
            }
        }

        // Fail fast before place_start when this stage's cache is too small to lend a minimum prompt chunk and what is
        // free beside the reserve and the runtime buffers cannot hold the stage's own prompt buffers.
        if (o.serve && o.prefill_chunk > 0 && pf_borrow && !mc.holds_all && st.cache.slots() < mc.slots) {
            size_t fb_now = 0, tb_now = 0;
            if (xolotl::core::gpu_mem_info(&fb_now, &tb_now) == cudaSuccess) {
                const uint64_t own_need = xolotl::prefill::Prefill::bytes_needed(g, st.ss, min_chunk);
                const uint64_t need = (uint64_t) reserve_b + post_b + own_need;
                if ((uint64_t) fb_now < need) {
                    xolotl::log::error("xolotl generate", "layer split, CUDA%d: its %lld expert-cache slots are too few "
                                         "to lend a %lld-token prompt chunk (needs %lld slots / %lld MiB), and its own "
                                         "prompt buffers do not fit: %lld MiB free, %lld MiB needed (%d MiB reserve + "
                                         "%lld MiB runtime buffers + %lld MiB prompt buffers). Set --vram-reserve-mib "
                                         "lower, use fewer slots (--max-running), a shorter context (--max-context) or "
                                         "a smaller chunk (--prefill)",
                                       st.dev, (long long) st.cache.slots(), (long long) min_chunk,
                                       (long long) mc.slots, (long long) (mc.bytes >> 20),
                                       (long long) (fb_now >> 20), (long long) (need >> 20), o.vram_reserve_mib,
                                       (long long) (post_b >> 20), (long long) (own_need >> 20));
                    return 1;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        int64_t filled = 0;
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        std::vector<int32_t> stage_slots;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == xolotl::core::kNotResident) break;
            stage_pairs.push_back(pr);
            stage_slots.push_back(slot);
            ++filled;
        }
        if (!xolotl::core::plan_cache_slots(*context.reads, *srcp, st.cache, st.dev, stage_pairs.data(), stage_slots.data(),
                                            (int64_t) stage_pairs.size(), err)) {
            xolotl::log::error("xolotl generate", "layer split, CUDA%d profile fill failed: %s", st.dev, err.c_str());
            return 1;
        }
        if (filled == 0) {
            xolotl::log::error("xolotl generate", "layer split, CUDA%d expert cache: nothing filled", st.dev);
            return 1;
        }
        context.after->push_back([&st, srcp](std::string& e) {
            const xolotl::core::OnDevice on(st.dev);
            if (st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                     srcp->blob(st.profile[0].first, st.profile[0].second), e,
                                     (int64_t) xolotl::kernels::cpu::expert_layout().blob_size(st.profile[0].first, st.profile[0].second)))
                return true;
            e = "layer split, CUDA" + std::to_string(st.dev) + " expert cache: " + e;
            return false;
        });
        xolotl::log::info("xolotl generate", "layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        xolotl::log::info("xolotl generate", "layer split: CUDA0 runs layers 0-%lld", (long long) (split_at[0] - 1));
    // the experts the stages' caches hold are on a GPU, so the RAM copy leaves them out
    for (const auto& stp : stages)
        for (const auto& pr : stp->profile)
            if (stp->cache.slot_of(pr.first, pr.second) >= 0)
                cache_fill_bytes += xolotl::kernels::cpu::expert_layout().blob_size(pr.first, pr.second);

    context.cache_fill_bytes = &cache_fill_bytes;
    context.peer_split_bytes = peer_split_bytes;
    context.peer_expert_room = peer_expert_room;
    return token_path(context);
}

}
