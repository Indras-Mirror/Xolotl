// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, the regrowth, and the report.
#include "xolotl/core/expert_tier.hpp"

#include "xolotl/core/device.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/exact_slots.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/route_report.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::core {

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (int64_t s = lo; s < lo + n; ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
    }
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

bool ExpertTier::bulk_place(int layer, int e) {
    if (bulk_submit_failed_ || !pinned(layer, e)) return false;
    const uint64_t bytes = blob_bytes_at(layer, e);
    ++tick_;
    uint64_t best = ~0ull;
    const int32_t slot = oldest_slot(layer, /*homes_too=*/false, best, bytes);
    if (slot < 0 || owner_[(size_t) slot] >= 0) return false;
    bulk_pending_.push_back({layer, e, slot});
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    if (const cudaError_t ce = cudaMemcpyAsync(dst, blob_of(layer, e), bytes, cudaMemcpyHostToDevice, copy_stream_);
        ce != cudaSuccess) {
        xolotl::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
        bulk_submit_failed_ = true;
        return false;
    }
    return true;
}

bool ExpertTier::base_ready() {
    if (base_zero_pending_) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            xolotl::log::error(s_.area.c_str(), "tier base zero sync: %s", cudaGetErrorString(ce));
            tier_failed_ = true;
        }
        base_zero_pending_ = false;
    }
    return !tier_failed_;
}

bool ExpertTier::finish_bulk() {
    const bool base_ok = base_ready();
    if (bulk_pending_.empty() && !ext_zero_pending_) return base_ok;
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        xolotl::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const BulkPending& b : bulk_pending_) {
            res_[(size_t) b.layer * n_expert_ + b.expert] = b.slot;
            busy_[(size_t) b.slot] = 0;
        }
    } else {
        // A submitted copy need not have landed. Keep the host source and recall entry, and retire the reservation.
        const int64_t nb = base_slots();
        for (const BulkPending& b : bulk_pending_) {
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            // Empty slots within an arena retained after a failed copy must again contain finite zero padding.
            if (!ext_zero_pending_ || b.slot < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(b.slot)), 0,
                        (size_t) slot_cap(b.layer, b.slot), copy_stream_); zero != cudaSuccess) {
                    xolotl::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    tier_failed_ = true;
                }
            }
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            xolotl::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            tier_failed_ = true;
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ext_.close();
            ext_cap_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    bulk_pending_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s) empty += owner_[(size_t) s] < 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            if (!bulk_place(l, e)) return false;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // With multi-class VRAM slots, a larger expert may find no empty fitting slot while smaller empty slots remain:
            // never let restore() evict an already-resident expert; bulk_place only takes empty fitting slots.
            std::vector<int32_t> keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if (empty <= 0 || !place(e)) keep_rem.push_back(e);
            }
            r = std::move(keep_rem);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k) {
                const int e = ranked(l, k);
                if (pinned(l, e) && !held(e)) (void) place(e);
            }
        }
    }
}

bool ExpertTier::restore(bool ranked_too) {
    restore_enqueue(ranked_too);
    return finish_bulk();
}

void ExpertTier::shrink() {
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0) res_[(size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ext_.close();
    ext_cap_.clear();
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        // The arena's tail goes first, so a lend takes the deepest slot of every layer in turn: the layers with the most
        // copies give up the most, down to a common level. The experts off the card then stay as even across the layers
        // as the copies allow, and a prompt's staging (two layers of the most off the card) stays small.
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int64_t ka = k_of[(size_t) a], kb = k_of[(size_t) b];
            return ka != kb ? ka < kb : layer_of[(size_t) a] < layer_of[(size_t) b];
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t s : order)
        slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[(size_t) s] : s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes));
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    cache_.set_shared_tail(seg ? s_.lend_tail : 0, (int64_t) s_.lend_tail_bytes, (int64_t) s_.lend_tail_beyond);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    base_zero_pending_ = true;
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
}

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            std::fill(hot.begin(), hot.end(), 0);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) d] >= 0) res_[base + owner_[(size_t) d]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) d)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) d] = e;
                res_[base + e] = (int32_t) d;
                owner_[(size_t) src] = -1;
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep:
            // Step 1: pick the hottest feasible subset matching [lo, lo + kept)'s capacity multiset (tightest fit).
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = lo; s < lo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::fill(hot.begin(), hot.end(), 0);
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) {
                        pick = c;
                        break;
                    }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < lo || src >= lo + kept) outside_hot.push_back(src);
            }
            // Step 2: place outside hot experts (largest first) via tightest free kept slot or exact BFS augmenting
            // chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            auto move_slot = [&](int32_t src, int32_t dst) {
                const int e = owner_[(size_t) src];
                if (owner_[(size_t) dst] >= 0) res_[base + owner_[(size_t) dst]] = -1;
                cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_);
                owner_[(size_t) dst] = e;
                res_[base + e] = dst;
                owner_[(size_t) src] = -1;
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // the rest past the kept slots leave the card
        recall(l, lo + kept, live_n(l) - kept);
        if (ext_per_layer_) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess)
        xolotl::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
}

bool ExpertTier::lend(uint64_t bytes) {
    if (!partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    follow_others();
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    const int64_t tail = cache_.shared_tail_mapped();   // its owner's while a prompt reads, and no free memory of the card
    if (free_b >= bytes + free_floor_ && tail == 0) return true;
    const uint64_t miss = bytes + free_floor_ > free_b ? bytes + free_floor_ - free_b : 0;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes();
    int64_t keep_b = mapped - tail;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= keep_b || seg <= 0) return false;
        keep_b = (keep_b - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    keep_hottest(keep);
    shrink();
    if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            xolotl::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    xolotl::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - cache_.mapped_bytes())) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    follow_others();
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = std::max<int64_t>(cache_.full_bytes() - mapped - (int64_t) tail_room(), 0);
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            xolotl::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b + tail_room();
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    int64_t n = tiered_copies
        ? fit_tiered_slots(free_b + tail_room(), reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        if (no_room) *no_room = true;
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    // Something else on the card can take memory between the reading above and the open (a desktop, images): a few slots
    // fewer keep the tier open, and planned_per_layer_ still names the size a later reclaim grows back to.
    while (!reopen_base(n, err)) {
        if (n <= 1) return false;
        xolotl::log::warn(s_.area.c_str(), "%s; trying fewer", err.c_str());
        n -= std::max<int64_t>(1, n / 8);
    }
    err.clear();
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
    if (n < want)
        xolotl::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b + tail_room(), reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

void ExpertTier::grow_start() {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    std::vector<int64_t> slot_bytes;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) {
                    slot_bytes.push_back((int64_t) sc.cap);
                    caps.push_back(sc.cap);
                }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::string err;
    if (!ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_)) {
        xolotl::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    xolotl::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (recalled()) {   // what a shrink or lend took off the card goes back first
        restore_enqueue(true);
        return;
    }
    seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return finish_bulk(); }

void ExpertTier::grow() {
    grow_start();
    grow_finish();
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    if (!await_reads(err)) return false;
    const size_t base = (size_t) layer * n_expert_;
    blobs_.clear();
    drive_n_ = 0;
    if (!drive_.ok(err)) return false;
    const int ahead = drive_ahead_layer_ == layer ? drive_ahead_e_ : -1;   // its reads are the batch the drive holds: no other joins it
    drive_ahead_layer_ = -1;
    const bool taken = ahead >= 0 && std::find(ids, ids + k, ahead) != ids + k;
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        drive_at_[i] = nullptr;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_for(layer)->slot_ptr(layer, e))) {
            for (int j = 0; j < i; ++j) reading[i] = reading[i] || (reading[j] && ids[j] == e);
            continue;
        }
        const uint64_t need = blob_bytes_at(layer, e);
        if (e == ahead) {
            drive_at_[i] = drive_ahead_at_;
            ++drive_n_;
            ++drive_ahead_hits_;
            continue;
        }
        if (drive_.is_open() && !taken && !core::policy::repeat_miss(last_miss_[base + e], token_, core::policy::kPromoteWindow) &&
            (drive_at_[i] = drive_.take(blob_off_at(layer, e), need)) != nullptr) {
            ++drive_n_;
            continue;
        }
        const int v = place_cap_.empty() ? core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k)
                                         : core::policy::pick_victim_sized(&ram_idx_[base], &stamp_[base], &place_cap_[(size_t) layer * (cover_ + 1)], need,
                                                                           n_expert_, ids, k);
        if (v < 0) continue;   // every place (it fits) holds one of `ids`: the CPU reads this one from the mapped file
        ram_idx_[base + e] = ram_idx_[base + v];
        ram_idx_[base + v] = -1;
        blobs_.push_back({blob_off_at(layer, e), need, ram_place(layer, ram_idx_[base + e])});
        reading[i] = true;
    }
    if (drive_n_) drive_.start();
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) { return reads_.wait(err); }

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    closed -= std::min(closed, tail_room());
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) {
    free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20;
    floor_set_ = mib >= 0;
}

void ExpertTier::follow_others() {
    constexpr uint64_t kSpare = 512ull << 20;   // the program may still grow a little
    uint64_t now = 0;
    if (!others_known_ || floor_set_ || start_floor_ <= kSpare || !core::nvml_others_bytes(now)) return;
    const uint64_t floor = core::policy::floor_beside_others(start_floor_, others_, now, kSpare);
    if (floor > free_floor_ + (256ull << 20) || floor + (256ull << 20) < free_floor_)
        xolotl::log::info(s_.area.c_str(), "other programs took %llu MiB of the card since the start: %llu of the %llu MiB reserve stay free",
                          (unsigned long long) ((now > others_ ? now - others_ : 0) >> 20), (unsigned long long) (floor >> 20), (unsigned long long) (start_floor_ >> 20));
    free_floor_ = floor;
}

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_ + ahead_hits_;
    if (n == 0) return;
    xolotl::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (drive_ahead_made_ > 0)
        xolotl::log::info(s_.area.c_str(), "TIER %s: %lld experts read from the drive a layer ahead, %.1f%% of them used", tag, (long long) drive_ahead_made_,
                          100.0 * (double) drive_ahead_hits_ / (double) drive_ahead_made_);
    if (ahead_made_ > 0)
        xolotl::log::info(s_.area.c_str(), "TIER %s: %lld experts copied a layer ahead, %.1f%% of them used", tag, (long long) ahead_made_, 100.0 * (double) ahead_hits_ / (double) ahead_made_);
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        xolotl::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
    }
    if (reads_.is_open())
        xolotl::log::info(s_.area.c_str(), "TIER %s: %lld experts read into the RAM tier (%s)", tag, (long long) read_,
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    if (drive_.is_open())
        xolotl::log::info(s_.area.c_str(), "TIER %s: %lld experts (%.1f GiB) written by the drive into the main card", tag,
                          (long long) drive_.experts(), drive_.gib());
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && xolotl::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            xolotl::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace xolotl::core
