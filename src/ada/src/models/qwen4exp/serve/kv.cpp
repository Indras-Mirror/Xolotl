// src/models/qwen4exp/serve/kv.cpp - kv operations.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../load/split_budget.hpp"
#include "admission.hpp"
#include "engine.hpp"
#include "regrow_refill.hpp"

#include <optional>
#include <thread>

namespace xolotl::models::qwen4exp::serve {

std::optional<int64_t> Engine::repro_budget(int side) const {
    if (side <= 0) return repro_kv_budget_;
    return (size_t) side <= stage_repro_kv_budget_.size() ? stage_repro_kv_budget_[(size_t) side - 1] : std::nullopt;
}

// a prompt part's own scratch, counted in the plan of the card whose cache the part reads beside
void Engine::repro_prompt_note(const xolotl::core::ExpertCache* cache, uint64_t bytes) {
    if (cache == &xcache) {
        if (repro_kv_budget_) repro_prompt_bytes_.store(bytes);
        return;
    }
    for (size_t k = 0; k < stage_repro_kv_budget_.size(); ++k)
        if (cache == &stages[k]->cache && stage_repro_kv_budget_[k]) stage_repro_prompt_bytes_[k].store(bytes);
}

int64_t Engine::tracked_kv_vram(int side) const {
    if (side > 0) {   // a layer split's stage: what its own card maps after the start (no solo sets or drafter rings there)
        const size_t k = (size_t) side;
        const auto& st = *stages[k - 1];
        uint64_t bytes = (uint64_t) st.cache.mapped_bytes() + xolotl::core::session_kv_mapped_bytes(st.ss);
        if (k < bslot_ss.size())
            for (const auto& slot : bslot_ss[k])
                if (slot.get() != &st.ss) bytes += xolotl::core::session_kv_mapped_bytes(*slot);
        bytes += st.ver.batch_graph_charge() + st.ver_b.batch_graph_charge();
        if (stage_repro_prompt_bytes_) bytes += stage_repro_prompt_bytes_[k - 1].load();
        return (int64_t) bytes + pool_floor_free(side);   // (a held floor's free pages are device memory too)
    }
    uint64_t bytes = (uint64_t) xcache.mapped_bytes() + xolotl::core::session_kv_mapped_bytes(ss);
    if (!bslot_ss.empty())
        for (const auto& slot : bslot_ss[0])
            if (slot.get() != &ss) bytes += xolotl::core::session_kv_mapped_bytes(*slot);
    bytes += (uint64_t) ver.solo_set_count() * kSoloGraphBytes + ver.batch_graph_charge();
    bytes += repro_prompt_bytes_.load();
    if (df_on) {
        const uint64_t gran = std::max<uint64_t>(xolotl::core::vmm::granularity(), 1);
        const uint64_t ring_charge = (dflash2.ring_set_bytes() + gran - 1) / gran * gran;
        for (int b = 0; b < std::max(o.batch, 1); ++b)
            if (dflash2.has_rings(b)) bytes += ring_charge;
    }
    return (int64_t) bytes + pool_floor_free(0);
}

int64_t Engine::kv_vram_room(int side, int64_t live_free, int64_t reserve) const {
    if (!o.reproducible) return live_free - reserve;
    const std::optional<int64_t> budget = repro_budget(side);
    const int64_t tracked = budget ? tracked_kv_vram(side) : 0;
    const auto room = xolotl::program::kv_budget_room(budget, tracked, reserve, live_free);
    if (room.usable < room.planned && !repro_kv_pressure_noted_.exchange(true, std::memory_order_relaxed)) {
        xolotl::log::warn("xolotl serve", "reproducible elastic KV: live room %lld bytes below plan (usable %lld bytes after reserve)",
                          (long long) (room.planned - room.usable), (long long) room.usable);
    }
    return room.usable;
}

int64_t Engine::read_kv_vram_room(int side, int64_t reserve) const {
    // a stage's side reads its own card; side 0 reads CUDA0 even when the caller is on a stage's device
    // (kv_ceiling_note runs inside a stage's kv_fit_side / kv_release_side). One card: -1, no switch.
    const xolotl::core::OnDevice on(side > 0 ? stages[(size_t) side - 1]->dev : (stages.empty() ? -1 : 0));
    const size_t base_res = o.vram_reserve_mib > 0 ? ((size_t) o.vram_reserve_mib << 20) : 0;
    size_t avail_b = 0, free_b = 0, total_b = 0;
    if (xolotl::core::gpu_mem_info_after_reserve(base_res, &avail_b, &total_b) == cudaSuccess) {
        if (avail_b > 0) free_b = avail_b + base_res;
        else (void) xolotl::core::gpu_mem_info(&free_b, &total_b);
    } else if (repro_budget(side)) {
        (void) cudaGetLastError();
        free_b = 0;
    }
    return kv_vram_room(side, (int64_t) free_b, reserve);
}

// the smallest chunk a prompt loan is planned for: 256 tokens, or an explicit --prefill below that
int64_t Engine::min_loan_chunk() const {
    return o.prefill_auto ? 256 : generate::explicit_loan_floor(chunk_full > 0 ? chunk_full : o.prefill_chunk);
}

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a chunk of min_loan_chunk(),
// and the 128 slots a loan leaves), so the next prompt can always be read
int64_t Engine::cache_floor_slots() {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    return lend_floor_slots(pf_parts[0], min_loan_chunk(), xcache);
}

// the slots `cache` keeps for a prompt part `p` lending for a chunk of `chunk` tokens: the slots the chunk's buffers
// need and the 128 a loan leaves (with --prefill auto, also few enough for the lend's own share)
int64_t Engine::lend_floor_slots(const PfPart& p, int64_t chunk, const xolotl::core::ExpertCache& cache) {
    const int64_t k = part_slots(p, chunk);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, cache.full_slots());
}

// What a read admitted beside other slots' cells needs of the cache to keep the layer split: the slots of the smallest
// chunk the split reads across (a read the cache leaves only the 256-token floor reads on CUDA0 alone, in floor chunks,
// while the other slots starve behind it).  0 without a split.
int64_t Engine::split_floor_slots() {
    if (!split_ready || pf_parts.empty() || pf_parts[0].first < 0) return 0;
    return lend_floor_slots(pf_parts[0], serve_loans::kSplitMinChunk, xcache);
}

// The same floor for side sd's own cache: its prompt part is the one whose cache is sd.cache (pf_parts[k] is side k
// in the order prompt.cpp fills it, but the match is by cache so a different order cannot mix the cards up).
int64_t Engine::cache_floor_slots_side(const KvSide& sd) {
    const PfPart* part = nullptr;
    for (const PfPart& p : pf_parts)
        if (p.cache == sd.cache) part = &p;
    int64_t floor = 0;
    if (!part) floor = cache_floor_slots();
    else if (part->first >= 0) {
        const xolotl::core::OnDevice on(part->dev);
        floor = lend_floor_slots(*part, min_loan_chunk(), *sd.cache);
    }
    // The victim quota's reserved slots (CUDA0's cache only) must survive reclaim: regrow restores only
    // RAM-backed experts, so shrinking past them would lose the reserve the quota exists to keep.
    if (sd.cache == &xcache && src.complement_ready()) floor = std::max(floor, src.quota_floor_slots());
    return floor;
}

// The elastic KV's sides.  Side 0 is CUDA0's cache over the layers before the first stage (no device switch: the callers
// run on CUDA0 as they always did); side k >= 1 is stages[k - 1]'s cache on its device, over its layers.  Without a split
// there are no stages and side 0 is the whole model.
Engine::KvSide Engine::kv_side(int k) {
    if (k == 0) return (void) home_dev(), KvSide{&xcache, -1, 0, stages.empty() ? g.n_layers : stages[0]->lb, &vram_evicted, 0};
    if (k < 0 || (size_t) k > stages.size()) return KvSide{};
    GpuStage& st = *stages[(size_t) (k - 1)];
    if ((size_t) (k - 1) >= stage_evicted.size()) {   // init_verify sizes it; a caller before that is a bug, so say so and repair
        xolotl::log::error("xolotl serve", "elastic KV: stage %d's eviction list was not sized", k);
        stage_evicted.resize(stages.size());
    }
    return KvSide{&st.cache, st.dev, st.lb, st.le, &stage_evicted[(size_t) (k - 1)], k};
}

// The elastic KV's ceiling: the cells all sessions can back together before the expert cache would go below its
// floor - what they back now, plus what the free VRAM above the reserve and the window graphs' headroom and the
// cache's tail down to the floor pay for (kv_fit's test; past it a request is refused) - and the VRAM backing them
// adds.  -1 cells without an elastic KV.  On a layer split each side has its own figure and the ceiling is the least:
// a conversation holds the same cells on every card.
xolotl::program::KvCeiling Engine::kv_ceiling_side(const KvSide& sd, int64_t cap) {
    if (kv_floor <= 0) return {-1, 0};
    const xolotl::core::OnDevice on(sd.dev);
    // signed, as kv_fit reads it: VRAM short of the reserve and the headroom comes back out of the cache's tail before
    // the tail pays for any cell
    int64_t spare = read_kv_vram_room(sd.idx, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom());
    if (sd.cache->segmented()) {
        const int64_t gran = (int64_t) std::max<uint64_t>(xolotl::core::vmm::granularity(), 1);
        spare += gran * xolotl::program::kv_cache_spare_granules(
                            sd.cache->mapped_bytes(), gran, std::min<int64_t>(cache_floor_slots_side(sd), sd.cache->full_slots()),
                            [&](int64_t keep) { return sd.cache->slots_after_shrink(keep); });
    }
    spare = std::max<int64_t>(0, spare) + pool_floor_free(sd.idx);   // (a held KV floor's free pages back cells too)
    // the side's sessions: its solo state, and in a pool every slot's state on that side
    xolotl::core::SessionState* solo = sd.idx == 0 ? &ss : &stages[(size_t) (sd.idx - 1)]->ss;
    std::vector<xolotl::core::SessionState*> sess = {solo};
    const size_t sk = (size_t) sd.idx;
    for (size_t b = 0; sk < bslot_ss.size() && b < bslot_ss[sk].size(); ++b)
        if (bslot_ss[sk][b].get() != solo) sess.push_back(bslot_ss[sk][b].get());
    std::vector<int64_t> backed, max_cells;
    for (const xolotl::core::SessionState* s : sess) {
        backed.push_back(xolotl::core::session_kv_cells(*s));
        max_cells.push_back(s->max_cells);
    }
    return xolotl::program::kv_ceiling(backed, max_cells, spare, [&](size_t i, int64_t cells) {
        return (int64_t) xolotl::core::session_kv_grow_bytes(*sess[i], cells);
    }, cap);
}

// cells: the least over the sides; grow_bytes: side 0's (the whole figure without a split)
xolotl::program::KvCeiling Engine::kv_ceiling_fit() {
    if (kv_floor <= 0) return {-1, 0};
    int64_t c = -1;
    xolotl::program::KvCeiling side0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const xolotl::program::KvCeiling ck = kv_ceiling_side(kv_side(k));
        if (k == 0) side0 = ck;
        if (ck.cells >= 0) c = c < 0 ? ck.cells : std::min(c, ck.cells);
    }
    if (c < 0) return {-1, 0};
    return {c, side0.grow_bytes};
}

int64_t Engine::kv_ceiling() { return kv_ceiling_fit().cells; }

// the server's copy of the ceiling, sent again whenever it moves
void Engine::kv_ceiling_note() {
    const int64_t n = kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent) return;
    kv_ceiling_sent = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

// The experts the decoding slots routed lately leave CUDA0's slots from `first` on, which a prompt's loan or the
// KV is about to take: each trades places with a less-routed expert of its layer below `first` that has a RAM
// copy (a slot keeps its layer's size; the experts from `first` on come back from RAM).  One blob copy per
// trade; the table is uploaded by the caller.  `why` names the taker for the log.  `lent_out`: entries whose
// slots a loan still out holds (the prompt path's buffers, no expert), so their experts are copied from RAM.
bool Engine::move_routed_below(int64_t first, const char* why, std::string& e,
                                const std::vector<serve_loans::LentEntry>* lent_out) {

    if (drive.d.usage.empty() || srcp != &src || !src.complement_ready() || multi_gpu || first <= 0 ||
        first >= xcache.slots())
        return true;
    const auto t0 = Clock::now();
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    int64_t moved = 0, routed = 0, from_ram = 0;
    std::vector<uint8_t> out_of;
    if (lent_out != nullptr && !lent_out->empty()) {
        out_of.assign(host_res.size(), 0);
        for (const auto& [i, slot] : *lent_out) out_of[(size_t) i] = 1;
    }
    std::vector<uint8_t> in_ram((size_t) g.n_expert);
    std::vector<serve_loans::RoutedTrade> trades;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (lay.has_per_expert(l)) continue;   // v8 per-expert slots have distinct byte sizes; skip tail trades
        const float* u = drive.d.usage.data() + (size_t) (l * g.n_expert);
        int32_t* r = host_res.data() + (size_t) (l * g.n_expert);
        for (int64_t ex = 0; ex < g.n_expert; ++ex) in_ram[(size_t) ex] = src.has_resident(l, ex) ? 1 : 0;
        trades.clear();
        routed += serve_loans::plan_routed_trades(u, r, in_ram.data(),
                                                  out_of.empty() ? nullptr : out_of.data() + (size_t) (l * g.n_expert),
                                                  (int32_t) g.n_expert, first, trades);
        for (const serve_loans::RoutedTrade& t : trades) {
            const void* from = xcache.device_slot(t.from);
            cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
            if (t.from_ram) {
                if ((from = srcp->blob(l, t.hot)) == nullptr) {
                    e = "moving an expert out of the cache's tail: its RAM copy is gone";
                    return false;
                }
                kind = cudaMemcpyHostToDevice;
                ++from_ram;
            }
            if (cudaMemcpyAsync(xcache.device_slot(t.to), from, (size_t) lay.blob_size(l, t.hot), kind, adapt_stream) !=
                cudaSuccess) {
                e = std::string("moving an expert out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            r[t.hot] = t.to;
            r[t.cold] = t.from;
            ++moved;
        }
    }
    if (moved > 0 && cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
        e = std::string("moving experts out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!xolotl::core::cuda_checkpoint("moving experts out of the cache's tail")) {
        e = "moving experts out of the cache's tail: the device reported an error";
        return false;
    }
    const std::string ram_note = from_ram > 0 ? std::to_string(from_ram) + " from RAM, " : std::string();
    xolotl::log::info("xolotl batch", "%s: %lld of the %lld routed experts in the cache's last %lld slots moved "
                         "below them (%s%.1f ms)", why, (long long) moved, (long long) routed,
                 (long long) (xcache.slots() - first), ram_note.c_str(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool Engine::pipe_land(std::string& e) {
    if (!pipe_batch_on || o.diag_batch_check) return true;
    if (pipe_gate_.entered_here()) {   // a staged window's own stage 1 cannot land: it gives up a batch graph instead
        xolotl::log::warn("xolotl serve", "pipe batch: a staged window asked for room");
        e = "elastic KV: a staged window asked for room";
        return false;
    }
    pipe_ok_ = false;   // a KV move: round_begin must look again (stage 1 never writes it)
    if (pipe_gate_.land(std::chrono::milliseconds(kPipeLandMs))) return true;
    e = "elastic KV: a staged window did not finish";
    return false;
}

bool Engine::kv_drain(std::string& e) {
    const xolotl::core::OnDevice on0(home_dev());   // (the callers may be on a stage's device: this drain is CUDA0's)
    // the last window's batch commit lands before the cells move (its later stages launch at the settle)
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !finish_loan_return(true, e))
        return false;
    apply_pending(true);
    if (!xq_drain()) { e = "elastic KV: an adaptive swap failed"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "elastic KV: a prompt's loan is still out"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // the stages' work in flight (their cache's tail and sessions) lands before the KV moves
    for (auto& st : stages) {
        const xolotl::core::OnDevice on(st->dev);
        if (!st->ver.wait_commit(e)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

void Engine::release_pipe_reserve() {
    if (!pipe_reserve_held_) return;
    o.vram_reserve_mib = std::max(0, o.vram_reserve_mib - kPipeReserveMib);
    pipe_reserve_held_ = false;
}

// the pipelined batch's second chain gives its device memory and any remaining startup reserve to the KV.
// The pipeline stays off until a restart.
bool Engine::pipe_give_back(std::string& e) {
    if (!pipe_batch_on || o.diag_batch_check || pipe_gate_.entered_here()) return false;
    if (chains_[1].unkept) { give_back_due_ = true; return false; }   // round_begin gives back, with nothing in flight
    if (!kv_drain(e)) return false;
    // the free MiB of a card, read on that card (0 when the query fails)
    auto free_mib = [](int dev) {
        const xolotl::core::OnDevice on(dev);
        size_t free_b = 0, total_b = 0;
        if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0.0;
        }
        return (double) free_b / 1048576.0;
    };
    const int dev1 = stages[0]->dev;
    const double before0 = free_mib(home_dev()), before1 = free_mib(dev1);
    ver_b.give_back();
    stages[0]->ver_b.give_back();
    cudaDeviceSynchronize();
    const double after0 = free_mib(home_dev()), after1 = free_mib(dev1);
    pipe_batch_on = stage_alt_ = pipe_ok_ = false;
    chains_[1] = Chain{};
    const int released_reserve = pipe_reserve_held_ ? kPipeReserveMib : 0;
    release_pipe_reserve();
    regrow_due_ = true;
    xolotl::log::info("xolotl batch", "pipe batch: off: chain B gave its VRAM to the KV (%.0f MiB cuda0, %.0f MiB cuda1, %d MiB of reserve), until a restart",
                      after0 - before0, after1 - before1, released_reserve);
    return true;
}

// maps the cache's tail again as far as the free VRAM above the reserve allows, and refills the slots it gets
// back: each with the expert it held, or (when that one is resident again, or has no RAM copy any more) the
// layer's most-routed expert that no GPU holds and RAM does
bool Engine::cache_regrow(std::string& e) { return cache_regrow_side(kv_side(0), e); }

bool Engine::cache_regrow_side(const KvSide& sd, std::string& e) {
    xolotl::core::ExpertCache& xc = *sd.cache;
    if (!xc.segmented()) return true;
    // a full-size cache may still owe slots their experts: an earlier refill whose copies failed left its entries listed
    const bool owed = regrow_refill_due(*sd.evicted, xc.slots());
    if (xc.mapped_bytes() >= xc.full_bytes() && !owed) return true;
    std::optional<xolotl::core::OnDevice> dev_on;   // the side's own card (side 0 is CUDA0, sd.dev < 0)
    if (sd.dev >= 0) dev_on.emplace(sd.dev);
    // Wait briefly if session_kv_map just ran on a paged driver so free-VRAM telemetry includes those new KV mappings.
    if (xolotl::platform::gpu_memory_pages() && kv_mapped_at != decltype(kv_mapped_at){} &&
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - kv_mapped_at).count() < 15.0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const int64_t cushion = xolotl::platform::gpu_memory_pages() ? (64LL << 20) : 0;   // absorb paged-driver jitter without thrashing
    const int64_t room = xc.mapped_bytes() >= xc.full_bytes() ? 0 :
        read_kv_vram_room(sd.idx, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom() + cushion);
    if (room <= 0 && !owed) return true;
    if (!pipe_land(e)) return false;
    const int64_t before = xc.slots();
    std::string gerr;
    if (room > 0 && !xc.grow(xc.mapped_bytes() + room, gerr) && repro_budget(sd.idx)) {
        static std::atomic<bool> noted{false};
        if (!noted.exchange(true, std::memory_order_relaxed))
            xolotl::log::warn("xolotl serve", "reproducible elastic KV: expert-cache regrow limited by driver: %s", gerr.c_str());
    }
    const int64_t live = xc.slots();
    // an expert a peer also holds is as good a refill as any: the main card beats a peer's hop, and the peer's copy
    // becomes the first thing its adaptive rounds replace
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    const uint64_t* soff = xc.slot_offsets();
    auto fits_slot = [&](int32_t sl, int64_t l, int64_t ex) {
        if (soff == nullptr) return true;
        const uint64_t end = sl + 1 < xc.full_slots() ? soff[sl + 1] : (uint64_t) xc.full_bytes();
        return lay.blob_size(l, ex) <= end - soff[sl];
    };
    // what a slot of the main card gains from an expert: its routing, less where a peer already serves it
    auto gain = [&](int64_t j) {
        const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) j];
        return peer.valid() && peer.has(j / g.n_expert, j % g.n_expert) ? u * kPeerHeldWeight : u;
    };
    auto choose = [&](int32_t i, int32_t slot, const std::vector<char>& queued) -> int64_t {
        // no GPU holds it, no refill of this pass takes it already, and RAM has it
        auto usable = [&](int64_t j) {
            const int64_t l = j / g.n_expert, ex = j % g.n_expert;
            return host_res[(size_t) j] < 0 && !queued[(size_t) j] && (!src.complement_ready() || src.has_resident(l, ex));
        };
        const int64_t layer = i / g.n_expert;
        // A slot's own evicted expert may refill its slot from RAM or the mapped pack (matching memory.cpp).
        const bool self_ok = host_res[(size_t) i] < 0 && !queued[(size_t) i];
        if (self_ok && fits_slot(slot, layer, i % g.n_expert)) return i;
        // Below the victim quota's floor, only the slot's own expert may refill it: a backed
        // substitute would spend the reserve, and the reserved (unbacked) occupants cannot regrow.
        if (slot < src.quota_floor_slots()) return kRefillKeep;
        int64_t pick = kRefillDrop;
        float best = -1.0f;
        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
            const int64_t j = layer * g.n_expert + ex;
            if (!usable(j) || !fits_slot(slot, layer, ex)) continue;
            const float u = gain(j);
            if (u > best) { best = u; pick = j; }
        }
        if (pick == kRefillDrop && src.complement_ready()) {
            // No RAM-backed substitute exists in this layer (e.g. every expert started in VRAM): refill from the pack.
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const int64_t j = layer * g.n_expert + ex;
                if (host_res[(size_t) j] >= 0 || queued[(size_t) j] || !fits_slot(slot, layer, ex)) continue;
                const float u = gain(j);
                if (u > best) { best = u; pick = j; }
            }
        }
        return pick;
    };
    auto queue = [&](int64_t pick, int32_t slot, std::string& ferr) {
        const int64_t layer = pick / g.n_expert, ex = pick % g.n_expert;
        const uint8_t* b = srcp->blob(layer, ex);
        if (b == nullptr) { ferr = "an expert has no host copy"; return false; }
        return xc.fill_slot_queued(slot, b, ferr, (int64_t) lay.blob_size(layer, ex));
    };
    auto sync = [&](std::string& ferr) { return xc.sync_queued(ferr); };
    std::vector<RegrowFill> refilled;
    // a failure publishes nothing: host_res and the eviction list stay as they were, and the next regrow (the cache is
    // grown by then, `owed` above) refills the same slots
    if (!regrow_refill(*sd.evicted, host_res, live, choose, queue, sync, refilled, e)) return false;
    if (live == before && refilled.empty()) return true;   // nothing mapped, nothing refilled: no table moved
    // the copies are in: the cache's own table names the refilled experts again (the shrink retired their entries)
    for (const RegrowFill& f : refilled) xc.restore(f.pick / g.n_expert, f.pick % g.n_expert, f.slot);
    {   // res_upload() and relend() work on CUDA0
        const xolotl::core::OnDevice on0(home_dev());
        res_upload();
        relend();
    }
    return true;
}

// The experts the KV just took CUDA0's slots from stay on a GPU: the peer already holds the ones it has copies of, and
// the rest take the peer's slots of less-routed experts (by the routing counts, then the profile's rank; a peer expert
// CUDA0 also holds counts as the least routed, so a copy goes first).  Between windows: the copies come from the RAM
// copy and land before it returns.
bool Engine::peer_take(const std::vector<int32_t>& off, std::string& e) {
    if (off.empty() || !peer.valid() || peer.exclusive() || peer.asleep() || !xpeers.empty()) return true;
    // host_res is CUDA0's residency here, with no pending overlay: kv_fit_side drained CUDA0's adaptive swaps
    // (kv_drain -> apply_pending) before it took the cache's tail, and a swap's victim leaves host_res when the
    // swap is issued, its arrival joins it when the copy lands. adapt_peers overlays the pending arrivals on
    // host_res because it runs while swaps are in flight; nothing is in flight here.
    if (!pending.empty()) {
        e = "elastic KV: the peer would take CUDA0's experts with CUDA0's adaptive swaps still in flight";
        return false;
    }
    const auto t0 = Clock::now();
    auto used = [&](int32_t i) { return drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i]; };
    auto rank = [&](int32_t i) { return prof_rank.empty() ? 0 : prof_rank[(size_t) i]; };
    auto better = [&](int32_t a, int32_t b) {
        const float ua = used(a), ub = used(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    // the same with an expert CUDA0 holds as unrouted: its peer copy is the first to give way
    auto worth = [&](int32_t i) { return (size_t) i < host_res.size() && host_res[(size_t) i] >= 0 ? -1.0f : used(i); };
    auto outranks = [&](int32_t a, int32_t b) {
        const float ua = worth(a), ub = worth(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    peer.apply_pending(true);
    const std::vector<int32_t>& pres = peer.residency();
    // one pool when every layer's blobs are one size (a slot takes any layer's expert), else one per layer
    const int64_t pools = xq_across ? 1 : g.n_layers;
    auto pool_of = [&](size_t i) { return xq_across ? (size_t) 0 : i / (size_t) g.n_expert; };
    std::vector<std::vector<int32_t>> in((size_t) pools), on((size_t) pools);
    int64_t held = 0;   // the evicted experts the peer already holds
    for (const int32_t i : off) {
        if (pres[(size_t) i] >= 0) ++held;
        else in[pool_of((size_t) i)].push_back(i);
    }
    for (size_t i = 0; i < pres.size(); ++i)
        if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
    std::vector<std::array<int32_t, 3>> due;   // (peer slot, its expert, the expert it takes)
    for (int64_t p = 0; p < pools; ++p) {
        std::vector<int32_t>& a = in[(size_t) p];
        std::vector<int32_t>& b = on[(size_t) p];
        const size_t n = std::min(a.size(), b.size());
        if (n == 0) continue;
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        // a peer copy of an expert CUDA0 still holds serves no route: it gives its slot first, whatever its routing
        std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                          [&](int32_t x, int32_t y) { return outranks(y, x) || (!outranks(x, y) && x > y); });
        for (size_t k = 0; k < n && outranks(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
    }
    if (due.empty()) {
        xolotl::log::info("xolotl serve", "elastic KV: the peer holds %lld of the %zu experts the KV moved off CUDA0",
                          (long long) held, off.size());
        return true;
    }
    if (peer_defer) {   // the prompt read that follows lends the peer's coldest slots and refills them: no copy here
        peer_due.insert(peer_due.end(), due.begin(), due.end());
        peer_due_off += (int64_t) off.size();
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;
    for (const auto& d : due) want.emplace_back(d[0], d[2]);
    int64_t moved = 0;
    if (!peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    xolotl::log::info("xolotl serve", "elastic KV: the peer held %lld and took %lld of the %zu experts the KV moved off CUDA0 (%.1f ms)",
                      (long long) held, (long long) moved, off.size(),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// The prompt split lent the peer's slots `lent` (expert, slot): a due handoff into one of them gives the slot its new
// expert, so the loan's refill copies that one instead of the old
void Engine::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent) {
    if (peer_due.empty()) return;
    std::vector<int32_t> at((size_t) peer.cache().slots(), -1);   // slot -> its entry in `lent`
    for (size_t j = 0; j < lent.size(); ++j)
        if (lent[j].second >= 0 && lent[j].second < (int32_t) at.size()) at[(size_t) lent[j].second] = (int32_t) j;
    size_t kept = 0;
    for (const auto& d : peer_due) {
        const int32_t j = d[0] >= 0 && d[0] < (int32_t) at.size() ? at[(size_t) d[0]] : -1;
        if (j >= 0 && lent[(size_t) j].first == d[1] && host_res[(size_t) d[2]] < 0) {
            lent[(size_t) j].first = d[2];
            ++peer_due_lent_n;
        } else {
            peer_due[kept++] = d;
        }
    }
    peer_due.resize(kept);
}

// before the first window: the due handoffs no loan took are copied now
bool Engine::peer_due_apply(std::string& e) {
    peer_defer = false;
    if (peer_due.empty() && peer_due_lent_n == 0) return true;
    const auto t0 = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> want;
    const std::vector<int32_t>& pres = peer.residency();
    for (const auto& d : peer_due)
        if (pres[(size_t) d[1]] == d[0] && pres[(size_t) d[2]] < 0 && host_res[(size_t) d[2]] < 0) want.emplace_back(d[0], d[2]);
    peer_due.clear();
    int64_t moved = 0;
    if (!want.empty() && !peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    xolotl::log::info("xolotl serve", "elastic KV: the peer took %lld of the %lld experts the KV moved off CUDA0 (%lld "
                      "with the prompt's loan, the rest in %.1f ms)", (long long) (moved + peer_due_lent_n), (long long) peer_due_off,
                      (long long) peer_due_lent_n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    peer_due_lent_n = 0;
    peer_due_off = 0;
    return true;
}

// `shrink` false: only VRAM that is free now (a prompt read is running beside the windows, its loan in the
// cache's last slots) - false with `e` empty when that is not enough
// `min_cells`: when `cells` would take the cache below its floor, as many as leave it, down to these
bool Engine::kv_fit(xolotl::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells) {
    return kv_fit_side(kv_side(0), s, cells, e, shrink, min_cells);
}

bool Engine::kv_fit_side(const KvSide& sd, xolotl::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells) {
    xolotl::core::ExpertCache& xc = *sd.cache;
    kv_short = false;
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(o.batch > 0 ? cells : std::max<int64_t>(cells, kv_floor), s.max_cells);   // (a pool slot: what it asks)
    if (xolotl::core::session_kv_grow_bytes(s, cells) == 0) return true;
    // `add` is the device memory a grow takes: with a KV floor held (--kv-pool full|N) its free pages back the cells
    // first and need none, so a grow inside the floor fits whatever the card has free
    const auto fresh = [&](int64_t c) { return kv_fresh_bytes(sd, s, c); };
    int64_t add = fresh(cells);
    std::optional<xolotl::core::OnDevice> dev_on;   // the side's own card (side 0 is CUDA0, sd.dev < 0)
    if (sd.dev >= 0) dev_on.emplace(sd.dev);
    const auto t0 = Clock::now();
    const int64_t had = xolotl::core::session_kv_cells(s);
    const int64_t before = xc.slots();
    const uint64_t kv_before = xolotl::core::session_kv_mapped_bytes(s);
    // a pool of slots needs window graphs (up to a few row counts at once) beyond the reserve: a slot is admitted only with
    // room left for them, so the requests past what memory admits wait instead of starving the windows
    const int64_t headroom = pool_headroom();
    int64_t reserve_b = ((int64_t) o.vram_reserve_mib << 20) + headroom;
    // Signed: the shrink frees any shortfall below the reserve and headroom as well as the grow.
    int64_t room = read_kv_vram_room(sd.idx, reserve_b);
    // a grow fits the room when its new device memory does; one the floor's free pages cover takes none
    const auto in_room = [&](int64_t a) { return a <= room || (a == 0 && pool_floor_free(sd.idx) > 0); };
    if (!shrink && !in_room(add)) { e.clear(); return false; }
    // Slots running together prefer to keep every expert resident: one expert out of VRAM puts the
    // zero-doorbell windows back on host-planned rows. A grow past the free room first takes the
    // most cells that fit without evicting; if even `min_cells` does not fit beside other slots'
    // cells, clamp to `min_cells` and fall through to the shrink loop rather than refusing while
    // the cache still has slots above its floor.
    if (!in_room(add) && o.batch > 1 && side_all_resident(sd)) {
        // a pool slot's grow asks for as many cells again as it holds: where the room is short, the most cells on the 256-cell
        // grid that fit it, down to the `min_cells` the slot needs now
        if (min_cells > 0 && min_cells < cells && in_room(fresh(min_cells))) {
            int64_t best = min_cells;
            for (int64_t lo = min_cells / 256 + 1, hi = (cells - 1) / 256; lo <= hi;) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (in_room(fresh(mid * 256))) { best = mid * 256; lo = mid + 1; }
                else hi = mid - 1;
            }
            cells = best;
            add = fresh(cells);
        }
        if (const int others = !in_room(add) ? resident_peers_side(sd, s) : 0; others > 0) {
            // Back only what the slot needs now, so one step evicts the least it can.
            if (min_cells > 0 && min_cells < cells) {
                cells = min_cells;
                add = fresh(cells);
            }
            int who = -1;
            for (int b = 0; b < o.batch; ++b)
                if (&stage_state((size_t) sd.idx, b) == &s) { who = b; break; }
            const std::string who_s = who >= 0 ? "slot " + std::to_string(who) : std::string("a session");
            xolotl::log::info("xolotl serve",
                              "elastic KV: %s grows +%lld MiB past %lld MiB free beside %d other slots' cells; "
                              "taking the cache's tail toward its %lld-slot floor",
                              who_s.c_str(), (long long) (add >> 20), (long long) std::max<int64_t>(0, room) >> 20,
                              others, (long long) cache_floor_slots());
        }
    }

    bool drained = false;
    bool driver_oom = false;
    // A read admitted beside slots that hold cells keeps the layer split: it needs a long prompt's cells at once (a window's
    // grow needs a few more than its slot holds), and the cache goes down only as far as the smallest chunk the split reads
    // across needs, not to the floor of a 256-token chunk, which reads on CUDA0 alone in chunks of that size while the other
    // slots starve behind it.  Short of that it waits for room as for any refused fit (the slots beside it end and give their
    // cells back); with no slot beside it, or no split, the cache goes down to its floor so any prompt can be read.
    const int64_t split_floor = sd.idx == 0 && o.batch > 1 ? split_floor_slots() : 0;
    const int64_t read_new = (min_cells > 0 ? min_cells : cells) - had;
    const int peers = sd.idx == 0 && o.batch > 1 ? peers_with_cells(sd, s) : 0;
    for (int shrink_pass = 0;; ++shrink_pass) {
        if (xolotl::core::session_kv_grow_bytes(s, cells) == 0) break;
        add = fresh(cells);
        const std::string card = !stages.empty() ? " on CUDA" + std::to_string(sd.idx > 0 ? sd.dev : home_dev()) : std::string();   // a split names the card
        auto fail_room = [&] {
            const int64_t left_now = std::max<int64_t>(0, room);
            kv_short = true;
            e = "elastic KV: +" + std::to_string(add >> 20) + " MiB of KV and state would pass the VRAM the pool may use" + card + " (" +
                std::to_string(left_now >> 20) + " MiB left above the reserve and the window graphs' room)";
            return false;
        };
        if (add <= std::max<int64_t>(0, room) && !driver_oom) {
            if (xolotl::core::session_kv_map(s, cells, e)) {
                kv_mapped_at = std::chrono::steady_clock::now();
                break;
            }
            if (!shrink || !xc.segmented() || e.rfind(xolotl::core::kKvNoVram, 0) != 0) {
                kv_short = e.rfind(xolotl::core::kKvNoVram, 0) == 0;   // no VRAM beyond the prediction: the request waits for room, as a refused fit
                e = "elastic KV: " + e;
                return false;
            }
            if (xolotl::core::session_kv_grow_bytes(s, cells) == 0) break;
            add = fresh(cells);
            // telemetry on a paged driver can overestimate usable VRAM: force a shrink from xcache
            if (repro_budget(sd.idx))
                xolotl::log::warn("xolotl serve", "reproducible elastic KV: driver refused a planned grow, reclaiming more cache");
            driver_oom = true;
            room = std::min<int64_t>(room, 0);
        }
        if (!shrink || !xc.segmented() || shrink_pass >= 16) return fail_room();
        // new cells map beside the work in flight; only a cache that gives its tail waits for it (the exchanges write the tail)
        if (!drained) {
            if (!kv_drain(e)) return false;
            drained = true;
        }
        const int64_t gran = (int64_t) std::max<uint64_t>(xolotl::core::vmm::granularity(), 1);
        auto keep_for = [&](int64_t a) {
            return std::max<int64_t>(0, (xc.mapped_bytes() - (a - room)) / gran * gran);
        };
        const int64_t floor = admission_floor_slots(cache_floor_slots_side(sd), split_floor, read_new, kReadCells, peers);
        auto leaves_floor = [&](int64_t c) {
            const int64_t a = fresh(c);
            return in_room(a) && !driver_oom ? true : xc.slots_after_shrink(keep_for(a)) >= floor;
        };
        if (!leaves_floor(cells)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < cells && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells / 256 + 1, hi = cells / 256; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (mid * 256 > min_cells && leaves_floor(mid * 256)) { best = mid * 256; lo = mid + 1; }
                    else hi = mid - 1;
                }
            }
            if (best < 0) {
                std::string ge;
                if (pipe_give_back(ge)) {   // last resort: chain B's memory is the KV's now
                    driver_oom = false;
                    reserve_b = ((int64_t) o.vram_reserve_mib << 20) + headroom;
                    room = read_kv_vram_room(sd.idx, reserve_b);
                    continue;
                }
                kv_short = true;
                const int64_t want = min_cells > 0 && min_cells < cells ? min_cells : cells;
                e = "elastic KV: " + std::to_string(want) + " cells of KV (+" +
                    std::to_string(fresh(want) >> 20) +
                    " MiB) would take the expert cache below the " + std::to_string(floor) +
                    (floor > cache_floor_slots_side(sd) ? " slots a read needs beside the other slots to keep the layer split ("
                                                        : " slots the next prompt chunk needs (") + std::to_string(xc.slots()) + " now, " +
                    std::to_string(room >> 20) + " MiB free above the reserve)";
                return false;
            }
            cells = best;
            add = fresh(cells);
        }
        // whole tail segments: everything from the first one at or past `keep` goes
        int64_t keep = keep_for(add);
        // When mapping hit driver OOM despite telemetry, reclaim an extra slack if the floor allows it.
        const int64_t slack = std::max<int64_t>(gran, 16LL << 20);
        if (driver_oom && keep >= slack) {
            const int64_t keep_slack = std::max<int64_t>(0, (keep - slack) / gran * gran);
            if (xc.slots_after_shrink(keep_slack) >= floor) keep = keep_slack;
        }
        const int64_t cache_before = xc.mapped_bytes();
        // The shortfall keep can stop just past a whole segment's start: `shrink` unmaps from the first
        // segment at or past `keep`, so a keep past the last mapped segment's own start retains it whole
        // and this pass gives the grow nothing.  One shrink at the nearest segment start below the mapped
        // end - a boundary `shrink` selects exactly, so it always unmaps at least the last mapped segment -
        // when the cache's floor allows it.  A refused shrink stays refused: the recheck decides, as before.
        const int64_t cand = xc.seg_start_below(cache_before);
        if (cand >= 0 && keep > cand && xc.slots_after_shrink(cand) >= floor) keep = cand;
        if (keep >= cache_before) return fail_room();
        if (sd.idx == 0 && kv_keep_routed && !move_routed_below(xc.slots_after_shrink(keep), "elastic KV", e)) return false;
        if (!xc.shrink(keep, e)) return false;
        if (xc.mapped_bytes() >= cache_before) return fail_room();
        const int64_t live = xc.slots();
        std::vector<int32_t> off;
        for (size_t i = (size_t) (sd.lb * g.n_expert), hi = std::min<size_t>((size_t) (sd.le * g.n_expert), host_res.size()); i < hi; ++i)
            if (host_res[i] >= live) {
                sd.evicted->emplace_back((int32_t) i, host_res[i]);
                host_res[i] = xolotl::core::kNotResident;
                off.push_back((int32_t) i);
            }
        {   // res_upload() and relend() work on CUDA0
            const xolotl::core::OnDevice on0(home_dev());
            res_upload();
            relend();
        }
        // the experts the cells took from CUDA0's cache stay on the peer: the copies already there cost nothing, the rest
        // swap in for less-routed ones
        if (sd.idx == 0 && !peer_take(off, e)) return false;
        driver_oom = false;
        room = read_kv_vram_room(sd.idx, reserve_b);
        // On paged drivers, allow a brief settle read if telemetry still appears short right after unmapping.
        if (add > std::max<int64_t>(0, room) && xolotl::platform::gpu_memory_pages()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            room = read_kv_vram_room(sd.idx, reserve_b);
        }
    }
    const int64_t mapped_delta = (int64_t) (xolotl::core::session_kv_mapped_bytes(s) - kv_before);
    ++kv_moves;
    xolotl::log::info("xolotl serve", "elastic KV: %lld cells backed (+%.0f MiB), the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) xolotl::core::session_kv_cells(s),
                 (double) mapped_delta / 1048576.0, (long long) before, (long long) xc.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    kv_ceiling_note();
    return true;
}

// every expert of the side's layers has a slot in the side's cache, and the side's verifier runs the zero-doorbell windows
bool Engine::side_all_resident(const KvSide& sd) {
    xolotl::core::Verifier& v = sd.idx == 0 ? ver : stages[(size_t) (sd.idx - 1)]->ver;
    return v.zero_doorbell() && sd.cache->segmented() && sd.cache->slots() >= (sd.le - sd.lb) * g.n_expert;
}

// every expert of every side's layers has a slot: the pipeline's gate waits for the sides to hold their experts again
bool Engine::pipe_experts_home() {
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        if (!experts_home(host_res, sd.lb * g.n_expert, sd.le * g.n_expert)) return false;
    }
    return true;
}

int Engine::peers_with_cells(const KvSide& sd, const xolotl::core::SessionState& self) {
    int others = 0;
    for (int b = 0; b < o.batch; ++b) {
        const xolotl::core::SessionState& u = stage_state((size_t) sd.idx, b);
        if (&u != &self && xolotl::core::session_kv_cells(u) > 0) ++others;
    }
    return others;
}

int Engine::resident_peers_side(const KvSide& sd, const xolotl::core::SessionState& self) {
    if (o.batch <= 1 || !side_all_resident(sd)) return 0;
    return peers_with_cells(sd, self);
}

int Engine::resident_peers(const xolotl::core::SessionState& self) { return resident_peers_side(kv_side(0), self); }

// A batch window's graphs take `bytes` of device memory: with less than that above the reserve the cache's tail segments go,
// as for a KV grow, so the graphs are counted in the same budget
bool Engine::graph_room(uint64_t bytes, std::string& e, const char* what, const xolotl::core::SessionState* self) {
    return graph_room_side(kv_side(0), bytes, e, what, self);
}

bool Engine::graph_room_side(const KvSide& sd, uint64_t bytes, std::string& e, const char* what,
                                const xolotl::core::SessionState* self, int64_t keep_free, int64_t cut) {
    xolotl::core::ExpertCache& xc = *sd.cache;
    kv_short = false;
    if (kv_floor <= 0) return true;
    // the side's own card, so the free memory read is that card's (side 0 is CUDA0)
    std::optional<xolotl::core::OnDevice> dev_on;
    if (sd.dev >= 0) dev_on.emplace(sd.dev);
    int64_t reserve = ((int64_t) o.vram_reserve_mib << 20) + keep_free;
    const auto read_live_free = [&](size_t& out) -> cudaError_t {
        const size_t base_res = o.vram_reserve_mib > 0 ? ((size_t) o.vram_reserve_mib << 20) : 0;
        size_t avail = 0, tb = 0;
        const cudaError_t me = xolotl::core::gpu_mem_info_after_reserve(base_res, &avail, &tb);
        if (me != cudaSuccess) return me;
        if (avail > 0) { out = avail + base_res; return cudaSuccess; }
        return xolotl::core::gpu_mem_info(&out, &tb);
    };
    size_t free_b = 0;
    // a failed query is an error, not a measurement of no room
    if (const cudaError_t me = read_live_free(free_b); me != cudaSuccess) {
        (void) cudaGetLastError();
        e = std::string(what) + ": the free VRAM query failed (" + cudaGetErrorString(me) + ")";
        return false;
    }
    const bool planned = repro_budget(sd.idx).has_value();   // the side's card has a reproducible plan
    int64_t budget_room = kv_vram_room(sd.idx, (int64_t) free_b, reserve);
    int64_t room = planned ? budget_room : std::max<int64_t>(0, budget_room);
    const int64_t add = (int64_t) bytes;
    if (add <= room || !xc.segmented()) return true;
    // a slot's own allocation waits beside slots that keep every expert resident, as its KV grow does (kv_fit)
    const std::string card = !stages.empty() ? " on CUDA" + std::to_string(sd.idx > 0 ? sd.dev : home_dev()) : std::string();   // a split names the card
    if (const int others = self != nullptr ? resident_peers_side(sd, *self) : 0; others > 0) {
        kv_short = true;
        e = std::string(what) + ": +" + std::to_string(add >> 20) + " MiB would take experts out of VRAM" + card + " beside " +
            std::to_string(others) + " other slots (" + std::to_string(room >> 20) + " MiB free above the reserve)";
        return false;
    }
    if (!kv_drain(e)) return false;
    std::string ge;
    if (pipe_give_back(ge)) {   // chain B's memory is free now: the room is read again
        reserve = ((int64_t) o.vram_reserve_mib << 20) + keep_free;
        if (const cudaError_t me = read_live_free(free_b); me != cudaSuccess) {
            (void) cudaGetLastError();
            e = std::string(what) + ": the free VRAM recheck failed (" + cudaGetErrorString(me) + ")";
            return false;
        }
        budget_room = kv_vram_room(sd.idx, (int64_t) free_b, reserve);
        room = planned ? budget_room : std::max<int64_t>(0, budget_room);
        if (add <= room) return true;
    }
    const auto t0 = Clock::now();
    const int64_t before = xc.slots();
    const int64_t gran = (int64_t) std::max<uint64_t>(xolotl::core::vmm::granularity(), 1);
    const int64_t keep = cut >= 0 ? cut : std::max<int64_t>(0, (xc.mapped_bytes() - (add - room)) / gran * gran);
    if (xc.slots_after_shrink(keep) < cache_floor_slots_side(sd)) {
        e = std::string(what) + " would take the expert cache" + card + " below the slots the next prompt chunk needs";
        kv_short = true;
        return false;
    }
    // the routed experts live on CUDA0 only: a stage's side has none to move
    if (sd.idx == 0 && kv_keep_routed && !move_routed_below(xc.slots_after_shrink(keep), what, e)) return false;
    if (!xc.shrink(keep, e)) return false;
    const int64_t live = xc.slots();
    std::vector<int32_t> off;
    for (size_t i = (size_t) (sd.lb * g.n_expert), hi = std::min<size_t>((size_t) (sd.le * g.n_expert), host_res.size()); i < hi; ++i)
        if (host_res[i] >= live) {
            sd.evicted->emplace_back((int32_t) i, host_res[i]);
            host_res[i] = xolotl::core::kNotResident;
            off.push_back((int32_t) i);
        }
    {   // res_upload() and relend() work on CUDA0
        const xolotl::core::OnDevice on0(home_dev());
        res_upload();
        relend();
    }
    if (sd.idx == 0 && !peer_take(off, e)) return false;
    xolotl::log::info("xolotl serve", "%s: +%.0f MiB, the expert cache %lld -> %lld slots, in %.1f ms", what,
                      (double) add / 1048576.0, (long long) before, (long long) xc.slots(),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    if (planned) {
        if (const cudaError_t me = read_live_free(free_b); me != cudaSuccess) {
            (void) cudaGetLastError();
            e = std::string(what) + ": the free VRAM recheck failed (" + cudaGetErrorString(me) + ")";
            return false;
        }
        if (add > kv_vram_room(sd.idx, (int64_t) free_b, reserve)) {
            e = std::string(what) + ": the cache cut did not leave enough VRAM above the reserve";
            kv_short = true;
            return false;
        }
    }
    return true;
}

bool Engine::df_rings(int b, std::string& e) {
    kv_short = false;
    if (!df_on || dflash2.has_rings(b)) return true;
    const uint64_t gran = std::max<uint64_t>(xolotl::core::vmm::granularity(), 1);
    const uint64_t charge = (dflash2.ring_set_bytes() + gran - 1) / gran * gran;
    if (graph_room(charge, e, "a slot's drafter rings", &slot_state(b)) && dflash2.rings_for(b, e)) return true;
    // the KV pool's answer to the request (wait or refusal) does not carry this reason
    if (kv_short) xolotl::log::info("xolotl serve", "slot %d's request: %s", b, e.c_str());
    return false;
}

bool Engine::kv_release(xolotl::core::SessionState& s, int64_t cells, std::string& e, bool regrow, bool to_zero) {
    return kv_release_side(kv_side(0), s, cells, e, regrow, to_zero);
}

bool Engine::kv_release_side(const KvSide& sd, xolotl::core::SessionState& s, int64_t cells, std::string& e, bool regrow, bool to_zero) {
    xolotl::core::ExpertCache& xc = *sd.cache;
    if (kv_floor <= 0) return true;
    // a slot past the first gives everything back, its state too, when its conversation leaves; a pool slot keeps what it
    // holds, the solo session at least its base
    cells = to_zero ? 0 : std::min<int64_t>(o.batch > 0 ? cells : std::max<int64_t>(cells, kv_floor), s.max_cells);
    if (xolotl::core::session_kv_bytes_for(s, xolotl::core::session_kv_cells(s)) <=
        xolotl::core::session_kv_bytes_for(s, cells)) return true;
    // a release that unmaps nothing (and no regrow) changes nothing: no wait on the pipeline
    if (!regrow && xolotl::core::session_kv_unmap_bytes(s, cells) == 0) return true;
    std::optional<xolotl::core::OnDevice> dev_on;   // the side's own card (side 0 is CUDA0, sd.dev < 0)
    if (sd.dev >= 0) dev_on.emplace(sd.dev);
    const auto t0 = Clock::now();
    if (!kv_drain(e)) return false;
    const int64_t before = xc.slots(), had = xolotl::core::session_kv_cells(s);
    if (!xolotl::core::session_kv_unmap(s, cells, e)) { e = "elastic KV: " + e; return false; }
    if (regrow && !cache_regrow_side(sd, e)) return false;
    ++kv_moves;
    // a pool slot's turn often gives back nothing a page holds: said only when something moved
    if (had != xolotl::core::session_kv_cells(s) || before != xc.slots())
    xolotl::log::info("xolotl serve", "elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) had, (long long) xolotl::core::session_kv_cells(s),
                 (long long) before, (long long) xc.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    kv_ceiling_note();
    return true;
}

}  // namespace xolotl::models::qwen4exp::serve
