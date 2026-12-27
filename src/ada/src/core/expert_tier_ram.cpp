// src/core/expert_tier_ram.cpp - the routed-expert tiers' RAM copies and route tables, the slot classes of a layer and
// the seeding of the base slots.
#include "xolotl/core/expert_tier.hpp"

#include "xolotl/core/device.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::core {

bool ExpertTier::load_ram(core::LoadPlan& plan, std::string& err) {
    uint64_t max_blob = 0;
    for (const ExpertTierSpec::Layer& e : s_.layers) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    cover_ = homes_.ram;
    ram_.assign((size_t) n_layers_, nullptr);
    ram_idx_.assign((size_t) n_layers_ * n_expert_, -1);
    spare_.assign((size_t) n_layers_, -1);
    last_miss_.assign((size_t) n_layers_ * n_expert_, 0);
    std::vector<int32_t> device_home;   // [layer * n_expert + e] the slot of a home on either card, or -1
    if (homes_.main > 0 || homes_.peer > 0) device_home.assign((size_t) n_layers_ * n_expert_, -1);
    if (!peers_.empty()) {   // peer_owner_ keeps the global slot l * homes_.peer + n; each card numbers its own from 0
        peer_owner_.assign((size_t) n_layers_ * homes_.peer, -1);
        for (size_t c = 0; c < peers_.size(); ++c) {
            std::vector<int64_t> sizes;
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                const int lead = homes_.main > 0 ? homes_.main : std::min((int) base_n(l), homes_.ram);
                for (int s = 0; s < homes_.peer; ++s) {
                    const int64_t sz = (peer_compact_ && has_per_expert(l))
                                           ? (int64_t) blob_bytes_at(l, ranked(l, lead + s))
                                           : (int64_t) s_.layers[(size_t) l].blob_bytes;
                    sizes.push_back(sz);
                }
            }
            if (!peers_[c]->open_slots(sizes, err)) return false;
            // scratch slots for the misses the card fetches over its own link, in what its homes leave above its reserve
            const uint64_t prefill_keep = c < peer_init_room_.size() ? peer_prefill_keep(peer_init_room_[c]) : 0;
            const uint64_t keep = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + prefill_keep, room = peers_[c]->room();
            const uint64_t slot = (max_blob + 255) / 256 * 256;
            const int n = room > keep ? (int) std::min<uint64_t>(core::policy::kPeerFetchSlots, (room - keep) / slot) : 0;
            std::string se;
            if (n > 0 && !peers_[c]->open_scratch(n, max_blob, se))
                xolotl::log::warn(s_.area.c_str(), "second card GPU %d fetches no misses over its link: %s",
                                  peers_[c]->device(), se.c_str());
        }
    }
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> held;
        int n_main = 0, n_peer = 0;
        for (int r = 0; r < n_expert_; ++r) {
            const int e = ranked(l, r);
            const size_t idx = (size_t) l * n_expert_ + e;
            switch (core::policy::place_of_rank(homes_, homes_.main > 0 ? 0 : (int) base_n(l), r)) {
                case core::policy::Place::Main: {
                    int32_t slot = -1;
                    if (base_cap_.empty()) {
                        slot = (int32_t) (base_lo_[(size_t) l] + n_main++);
                    } else {
                        const uint64_t need = blob_bytes_at(l, e);
                        uint64_t best_cap = ~0ull;
                        const int64_t lo = base_lo_[(size_t) l], hi = lo + base_n(l);
                        for (int64_t s = lo; s < hi; ++s) {
                            if (owner_[(size_t) s] >= 0) continue;
                            const uint64_t cap = slot_cap(l, (int32_t) s);
                            if (cap >= need && cap < best_cap) {
                                best_cap = cap;
                                slot = (int32_t) s;
                            }
                        }
                        if (slot < 0) {
                            err = s_.name + ": no main-card slot fits expert " + std::to_string(e) + " in layer " +
                                  std::to_string(l);
                            return false;
                        }
                        ++n_main;
                    }
                    res_[idx] = slot;
                    owner_[(size_t) slot] = e;
                    device_home[idx] = slot;
                    break;
                }
                case core::policy::Place::Peer: {
                    const int32_t slot = (int32_t) ((int64_t) l * homes_.peer + n_peer);   // global
                    const int32_t local = core::policy::local_slot(blocks_, homes_.peer, l, n_peer++);
                    peer_for(l)->admit(l, e, local);
                    peer_owner_[(size_t) slot] = e;
                    device_home[idx] = local;   // the load sink finds the card from the layer
                    break;
                }
                case core::policy::Place::Ram: held.push_back(e); break;
                case core::policy::Place::File: break;
            }
        }
        std::sort(held.begin(), held.end());
        for (size_t i = 0; i < held.size(); ++i) ram_idx_[(size_t) l * n_expert_ + held[i]] = (int32_t) i;
    }
    if (cover_ <= 0 && device_home.empty()) return true;
    ram_compact_.assign((size_t) n_layers_, 0);
    ram_compact_span_.assign((size_t) n_layers_, 0);
    ram_compact_off_.assign((size_t) n_layers_ * n_expert_, 0);
    if (cover_ > 0) {
        for (int l = 0; l < n_layers_; ++l) {
            // When all RAM-homed experts of a v8 layer stay pinned in RAM with zero file spill,
            // pack them contiguously at their exact sizes (0 spare needed, saving ~35-45% RAM).
            // With homes_.main > 0, spare_[l] = -1 keeps GPU homes pinned while ext_ copies remain dynamic LRU.
            if (has_per_expert(l) && homes_.file == 0) {
                ram_compact_[(size_t) l] = 1;
                spare_[(size_t) l] = -1;
                uint64_t off = 0;
                for (int e = 0; e < n_expert_; ++e) {
                    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
                    if (ram_idx_[idx] >= 0) {
                        ram_compact_off_[idx] = off;
                        off += blob_bytes_at(l, e);
                    }
                }
                ram_compact_span_[(size_t) l] = off;
            } else {
                spare_[(size_t) l] = cover_;   // one more RAM place per layer takes the experts on the move
            }
        }
        if (homes_.file > 0 && any_per_expert()) {   // each place its first expert's size, the spare the layer's largest
            const size_t n = (size_t) cover_ + 1;
            place_off_.assign((size_t) n_layers_ * n, 0);
            place_cap_.assign((size_t) n_layers_ * n, 0);
            for (int l = 0; l < n_layers_; ++l) {
                uint64_t* cap = &place_cap_[(size_t) l * n];
                cap[cover_] = core::policy::ram_place_bytes(s_.layers[(size_t) l].blob_bytes);
                for (int e = 0; e < n_expert_; ++e)
                    if (const int32_t p = ram_idx_[(size_t) l * n_expert_ + e]; p >= 0) cap[p] = core::policy::ram_place_bytes(blob_bytes_at(l, e));
                for (size_t p = 1; p < n; ++p) place_off_[(size_t) l * n + p] = place_off_[(size_t) l * n + p - 1] + cap[p - 1];
            }
        }
    }
    ram_t0_ = std::chrono::steady_clock::now();
    ram_queued_ = true;
    // the layout: one span per layer, each with its swap spare (or exact compact bytes when ram_compact_[l])
    ram_allocations_.resize((size_t) n_layers_);
    uint64_t ram_total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        ram_total += core::ram_padded(ram_span(l));
    }
    const bool huge = !core::pin_reaches_cma(ram_total);   // (see pin_reaches_cma)
    const bool all_devices = !peers_.empty();
    for (int l = 0; l < n_layers_; ++l) {
        if (cover_ <= 0) continue;
        const uint64_t span = ram_span(l);
        if (!ram_allocations_[(size_t) l].allocate(span, true, huge, all_devices)) {
            err = s_.name + ": cannot allocate the RAM expert tier";
            return false;
        }
        ram_[(size_t) l] = ram_allocations_[(size_t) l].data();
    }
    // Making and pinning the pages of 84 GiB takes 10 to 30 s and needs none of the bytes, so it runs beside the reads. The
    // pin holds the driver's lock and the copies to the cards wait for it, but the drive reads into RAM meanwhile: starting
    // it once the cards are filled took 37 s in all against 34. A pinned span cannot be swapped out while the rest loads. XOLOTL_PIN_AHEAD=0: after the reads.
    const char* ahead = std::getenv("XOLOTL_PIN_AHEAD");
    if (!platform::kBoundHostRegistration && cover_ > 0 && !(ahead && std::string(ahead) == "0")) {
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) device = 0;
        pin_ahead_ = std::thread([this, device] {
            (void) cudaSetDevice(device);
            const auto t0 = std::chrono::steady_clock::now();
            // the pages are made by threads that run in front of the pin: that is half of its time
            std::thread pages([this] { core::populate_ram_spans(ram_allocations_, 4); });
            pin_got_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
            pages.join();
            xolotl::log::info(s_.area.c_str(), "RAM expert tier: pinned in %.1f s beside the reads",
                              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        });
    }
    // every expert's blob: into its RAM place, and onto the card that is its home, in the start's pass (the file's
    // share is not read)
    const int experts_file = plan.file_fd(s_.fd);
    int main_device = 0;
    if (cudaGetDevice(&main_device) != cudaSuccess) main_device = 0;
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * n_expert_ + (size_t) e;
            core::LoadItem it;
            it.file = experts_file;
            it.off = blob_off_at(l, e);
            it.bytes = blob_bytes_at(l, e);
            if (ram_idx_[idx] >= 0) {
                it.host = ram_ptr(l, e);
                plan.add(it);
                it.host = nullptr;
            }
            if (!device_home.empty() && device_home[idx] >= 0) {
                const int32_t home = device_home[idx];
                if (res_[idx] >= 0) {
                    it.dev = const_cast<uint8_t*>(slot_ptr(home));
                    it.device = main_device;
                } else {
                    it.dev = peer_for(l)->slot_ptr(home);
                    it.device = peer_for(l)->device();
                }
                plan.add(it);
            }
        }
    }
    return true;
}

bool ExpertTier::attach(std::string& err) {
    if (!land_ram(err)) return false;
    if (homes_.main == 0 && !seed_copies(0, /*base_shares=*/true)) {
        err = s_.name + ": failed to seed the VRAM expert tier";
        return false;
    }
    promoted_ = 0;
    if (!plan_ext(err) || !open_route(err)) return false;   // after the RAM tier is pinned: its registration takes VRAM too
    open_fetch_scratch();
    return true;
}

// Non-evicting flat byte-packed PCIe fetch scratch, allocated only from headroom left free AFTER base/ext VRAM slots
// are placed so it never evicts a permanent slot per layer. Before the first prompt loads prefill/cuBLAS modules,
// keeps free_floor_ + 192 MiB untouched; after reclaim() (modules already resident), keeps free_floor_ + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank can hold at least 4 max-size blobs; falls back to 1 bank (or off)
// rather than activating a tiny bank that would starve wide-window fetches.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr) return;
    open_ahead();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep) return;
    const uint64_t avail = free_b - keep;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (avail >= 2 * want_bank) {
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

// The places of the copies made ahead, for a tier whose misses may go either way (--expert-cache's copies need the slots).
bool ExpertTier::guesses() const {
    static const bool on = [] { const char* e = std::getenv("XOLOTL_AHEAD"); return e == nullptr || *e != '0'; }();
    return on && s_.guessed && !s_.diag_tier_frozen;
}

void ExpertTier::open_ahead() {
    if (!guesses() || ahead_buf_ || fetch_scratch_max_blob_ == 0) return;
    const size_t bytes = (size_t) 2 * kMaxAhead * (size_t) fetch_scratch_max_blob_;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    const bool room = core::device_memory(-1, free_b, total_b, why) && free_b >= free_floor_ + bytes + (64ull << 20);
    if (!room) {
        if (!ahead_told_) xolotl::log::info(s_.area.c_str(), "no room for copies a layer ahead: %llu MiB free on the card, %llu wanted beside the reserve",
                                            (unsigned long long) (free_b >> 20), (unsigned long long) (bytes >> 20));
        ahead_told_ = true;
        return;
    }
    for (Ahead& a : ahead_)
        if (!a.ev && cudaEventCreateWithFlags(&a.ev, cudaEventDisableTiming) != cudaSuccess) return;
    if (cudaMalloc(&ahead_buf_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        ahead_buf_ = nullptr;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    if (ahead_buf_) cudaFree(ahead_buf_);
    ahead_buf_ = nullptr;
    for (Ahead& a : ahead_) {
        if (a.ev) cudaEventDestroy(a.ev);
        a.ev = nullptr;
        a.layer = -1;
        a.n = 0;
    }
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e) != nullptr);
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) xolotl::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) xolotl::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (cudaMalloc((void**) &held_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    const size_t ne = (size_t) n_expert_;
    for (int l = 0; l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                const int32_t v = held(layer, e) ? 0 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    cudaEventRecord(held_ev_, stream);
}

bool ExpertTier::publish_near(cudaStream_t stream, int cards) {
    if (homes_.file <= 0) return false;
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (!near_ev_) {
        if (cudaMalloc((void**) &near_dev_, n * 4) != cudaSuccess || cudaHostAlloc((void**) &near_pin_, n * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaEventCreateWithFlags(&near_ev_, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            near_ev_ = nullptr;
            return false;
        }
    }
    cudaEventSynchronize(near_ev_);
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) near_pin_[(size_t) l * n_expert_ + e] = held(l, e) ? cards : pinned(l, e) ? 1 : -1;
    return cudaMemcpyAsync(near_dev_, near_pin_, n * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess && cudaEventRecord(near_ev_, stream) == cudaSuccess;
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    return t;
}

// The RAM tier's experts have landed (the pass's pinned staging is freed by then): its spans are pinned.
bool ExpertTier::land_ram(std::string& err) {
    if (!ram_queued_) return true;
    if (cover_ > 0) {
        uint64_t host_pinned = 0;
        for (const auto& a : ram_allocations_)
            if (a.allocation_pinned()) host_pinned += a.capacity();
        if (pin_ahead_.joinable()) {
            pin_ahead_.join();
            ram_pins_ = std::move(pin_got_);
        } else ram_pins_ = core::pin_ram_spans(ram_allocations_, /*mapped=*/false);
        if (host_pinned)
            xolotl::log::info(s_.area.c_str(), "RAM expert tier: %.2f GiB CUDA-pinned through host VMM", host_pinned / 1073741824.0);
        int unpinned = 0;
        for (const core::RamPin& p : ram_pins_) unpinned += p.registered_bytes == 0;
        if (unpinned > 0)
            xolotl::log::warn(s_.area.c_str(), "RAM expert tier: %d of %d layers not pinned, locked: %s", unpinned, n_layers_,
                              ram_pins_[(size_t) n_layers_ - 1].lock_note.c_str());
        // Pinned past what the driver backs, the runtime stops answering on every card, and returning the pages does not
        // bring it back: the start ends here rather than at the first request.
        std::vector<int> cards{-1};   // the main card is the current one
        for (const auto& p : peers_) cards.push_back(p->device());
        std::string dead;
        if (!core::devices_allocate(cards, dead)) {
            err = s_.name + ": the device cannot allocate after pinning the RAM tier (" + dead +
                  "); pin less with a smaller --resident-budget-gib";
            return false;
        }
    }
    // what the load left in the page cache goes
    platform::advise_dontneed(s_.fd, s_.range.offset, s_.range.size());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ram_t0_).count();
    uint64_t loaded_bytes = 0;
    for (int l = 0; l < n_layers_; ++l)
        loaded_bytes += ram_span(l);
    xolotl::log::info(s_.area.c_str(), "RAM expert tier %.1f GiB (%d of %d experts per layer) loaded in %.1f s",
                 (double) loaded_bytes / 1073741824.0, cover_, n_expert_, s);
    return true;
}

int ExpertTier::ranked(int layer, int r) const {
    return rank_.empty() ? r : rank_[(size_t) layer * n_expert_ + r];
}

// The routing order from the profile file: per layer, the order its pairs come in.  A tier that owns a SLICE of the
// model's layers (ExpertTierSpec::profile_*, a gpu-mode split card) reads the full profile and keeps the ranking of
// its own layers - the same slice core::build_expert_rank applies in the CPU unit tests.
bool ExpertTier::load_rank(std::string& err) {
    const std::string& path = s_.expert_profile;
    if (path.empty()) return true;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = "cannot read the expert profile " + path;
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    if (!core::read_expert_profile(core::FileRange{path, 0, bytes}, total_layers, n_expert_, pairs, slots, err)) return false;
    return core::build_expert_rank(pairs, total_layers, s_.profile_layer_lo, n_layers_, n_expert_, rank_, err);
}

uint64_t ExpertTier::slot_cap(int layer, int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot >= 0 && slot < nb) {
        if ((size_t) slot < base_cap_.size()) return base_cap_[(size_t) slot];
        return s_.layers[(size_t) layer].blob_bytes;
    }
    if (slot >= nb && (size_t) (slot - nb) < ext_cap_.size()) return ext_cap_[(size_t) (slot - nb)];
    return s_.layers[(size_t) layer].blob_bytes;
}

std::vector<int64_t> ExpertTier::base_counts_for(int64_t per_layer, bool allow_weighted) const {
    const bool weighted = allow_weighted && !s_.layer_weights.empty() && (int) s_.layer_weights.size() == n_layers_;
    return weighted ? core::policy::layer_slots(per_layer, s_.layer_weights, std::min<int64_t>(per_layer, s_.top_k), n_expert_)
                    : std::vector<int64_t>((size_t) n_layers_, per_layer);
}

void ExpertTier::plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    std::vector<uint64_t> szs;
    for (int e = 0; e < n_expert_; ++e) {
        const uint64_t b = (blob_bytes_at(layer, e) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(n_expert_, N);
    const int64_t K2 = std::min<int64_t>(n_expert_, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    // Walk largest-to-smallest capacity classes using cumulative upper tails (> szs[i - 1]) so Hall's condition holds
    // for both the top-N profile prefix and the top-100 density (with +1 slack, floor 2 on the largest class when
    // N < n_expert_ for domain shift).
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < n_expert_) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

bool ExpertTier::any_per_expert() const {
    for (int l = 0; l < n_layers_; ++l)
        if (has_per_expert(l)) return true;
    return false;
}

int64_t ExpertTier::fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                                     bool allow_weighted) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t kVmmHeadroom = 4ull << 20;
    const uint64_t room = free_b - (room_reserve + floor_b);
    const uint64_t avail_b = room > kVmmHeadroom ? room - kVmmHeadroom : 0;
    if (cap >= n_expert_ && tiered_base_bytes(n_expert_, allow_weighted) <= avail_b) return n_expert_;
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - 1);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_base_bytes(mid, allow_weighted) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// The ext_ arena's classes mirror plan_layer_classes, but over the experts beyond the permanently pinned homes_.main:
// ext_ is the dynamic LRU cache for [rank_off, n_expert_), so its Hall condition counts only those ranks.
void ExpertTier::plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const {
    out.clear();
    if (N <= 0) return;
    const uint64_t max_b = (s_.layers[(size_t) layer].blob_bytes + 255) / 256 * 256;
    if (!has_per_expert(layer)) {
        out.push_back({max_b, N});
        return;
    }
    const int64_t rank_off = (homes_.main > 0 && homes_.file == 0) ? homes_.main : 0;
    const int64_t avail = std::max<int64_t>(0, n_expert_ - rank_off);
    std::vector<uint64_t> szs;
    for (int64_t r = rank_off; r < n_expert_; ++r) {
        const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) r)) + 255) / 256 * 256;
        if (b > 0 && std::find(szs.begin(), szs.end(), b) == szs.end()) szs.push_back(b);
    }
    std::sort(szs.begin(), szs.end());
    if (szs.size() <= 1) {
        out.push_back({szs.empty() ? max_b : szs[0], N});
        return;
    }
    const size_t M = szs.size();
    const int64_t K = std::min<int64_t>(avail, N);
    const int64_t K2 = std::min<int64_t>(avail, std::max<int64_t>(N, 100));
    std::vector<int64_t> cnt(M, 0);
    int64_t cum_used = 0;
    for (size_t i = M - 1; i >= 1; --i) {
        const uint64_t prev_cap = szs[i - 1];
        int64_t c_raw = 0, c_dom_cnt = 0;
        for (int64_t r = 0; r < K2; ++r) {
            const uint64_t b = (blob_bytes_at(layer, ranked(layer, (int) (rank_off + r))) + 255) / 256 * 256;
            if (b > prev_cap) {
                ++c_dom_cnt;
                if (r < K) ++c_raw;
            }
        }
        const int64_t c_dom = (c_dom_cnt * N + K2 - 1) / K2;
        int64_t need_cum = std::max(c_raw, c_dom);
        if (i == M - 1 && N < avail) need_cum = std::max<int64_t>(2, need_cum + 1);
        need_cum = std::min<int64_t>(N, need_cum);
        const int64_t take = std::max<int64_t>(0, need_cum - cum_used);
        cnt[i] = take;
        cum_used += take;
    }
    cnt[0] = std::max<int64_t>(0, N - cum_used);
    for (size_t i = 0; i < M; ++i)
        if (cnt[i] > 0) out.push_back({szs[i], cnt[i]});
}

uint64_t ExpertTier::tiered_ext_bytes(int64_t ext_per_layer) const {
    std::vector<SlotClass> cls;
    uint64_t total = core::ExpertCache::kReadPast;
    for (int l = 0; l < n_layers_; ++l) {
        plan_ext_classes(l, ext_per_layer, cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

int64_t ExpertTier::fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const {
    if (cap <= 0 || free_b <= room_reserve + floor_b) return 0;
    const uint64_t avail_b = free_b - (room_reserve + floor_b);
    int64_t lo = 0, hi = std::min<int64_t>(cap, n_expert_ - per_layer_);
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (tiered_ext_bytes(mid) <= avail_b) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ExpertTier::tiered_base_bytes(int64_t per_layer, bool allow_weighted) const {
    const std::vector<int64_t> counts = base_counts_for(per_layer, allow_weighted);
    std::vector<SlotClass> cls;
    uint64_t total = 0;
    for (int l = 0; l < n_layers_; ++l) {
        plan_layer_classes(l, counts[(size_t) l], cls);
        for (const SlotClass& sc : cls) total += (uint64_t) sc.count * sc.cap;
    }
    return total;
}

// The base arena's layout: per_layer slots in every layer, or, for copies with layer weights, the same total spread by them.
void ExpertTier::set_base(int64_t per_layer) {
    const std::vector<int64_t> n = base_counts_for(per_layer, homes_.main == 0);
    base_lo_.assign((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) base_lo_[(size_t) l + 1] = base_lo_[(size_t) l] + n[(size_t) l];
}

// Copies the most routed RAM tier experts the main card does not hold yet into `n` slots of each layer.
void ExpertTier::seed_copies_enqueue(int64_t n_each, bool base_shares) {
    if (!base_ready()) return;
    const bool sized = !base_cap_.empty() || !ext_cap_.empty();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t n = base_shares ? base_n(l) : n_each;
        for (int64_t r = 0, placed = 0; r < n_expert_ && placed < n; ++r) {
            const int e = ranked(l, (int) r);
            if (!pinned(l, e) || res_[(size_t) l * n_expert_ + e] >= 0) continue;
            if (!bulk_place(l, e)) {
                if (sized) continue;
                break;
            }
            ++placed;
        }
    }
}

bool ExpertTier::seed_copies(int64_t n_each, bool base_shares) {
    seed_copies_enqueue(n_each, base_shares);
    return finish_bulk();
}

}  // namespace xolotl::core
