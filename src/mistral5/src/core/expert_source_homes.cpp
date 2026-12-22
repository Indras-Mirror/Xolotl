// src/core/expert_source_homes.cpp - the file-backed source: home regions, top-up and the expert exchanges.
#include "xolotl/core/expert_source.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"

#include "xolotl/core/pinned.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/ram_load.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/direct_file.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/system.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "xolotl/log.hpp"

namespace xolotl::core {

// Main thread only, between requests, after wait_commit / apply_pending / xq_drain: no pool, keep-alive or read-ahead
// thread reads blob() or the offsets then.  Regions are appended in the offset space (homes_next_ only grows).
bool FileExpertSource::homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err,
                                  std::vector<uint8_t*>& dst) {
    err.clear();
    dst.clear();
    if (!complement_ready_ || !homes_pending_.empty()) { err = "no resident copy to give homes to"; return false; }
    if (!staged_.empty()) { err = "an exchange is in flight"; return false; }
    uint64_t total = 0;
    for (const auto& [l, e] : experts) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) { err = "an expert outside the model"; return false; }
        total += blob_bytes_at(l, e);
    }
    if (total == 0) return true;
    // the RAM left over keeps the homes reserve free above the reserve (what the guard stops a request at)
    const uint64_t budget = xolotl::platform::ram_budget(nullptr, complement_pinned_ || top_pinned_);
    if (total > budget || homes_reserve_ > budget - total) {
        const uint64_t room = budget > homes_reserve_ ? budget - homes_reserve_ : 0;
        err = "the experts the cache gives back need " + std::to_string((total + (1u << 20) - 1) >> 20) +
              " MiB of RAM, and " + std::to_string(room >> 20) + " MiB are free above the RAM floor";
        return false;
    }
    // regions of a bounded size: one that no expert uses any more can then be returned on its own
    constexpr uint64_t kRegionBytes = 96ull << 20;
    if (homes_next_ < homes_start()) homes_next_ = homes_start();
    size_t k = 0;
    while (k < experts.size()) {
        uint64_t bytes = 0;
        size_t n = 0;
        while (k + n < experts.size() && (n == 0 || bytes < kRegionBytes)) {
            bytes += blob_bytes_at(experts[k + n].first, experts[k + n].second);
            ++n;
        }
        detail::HomeRegion r;
        r.bytes = bytes;
        if (complement_pinned_ || top_pinned_) {
            void* arena = nullptr;
            if (cudaHostAlloc(&arena, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                void* alias = nullptr;
                if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                    r.arena = arena;
                    r.device = (const uint8_t*) alias;
                    r.pinned = true;
                } else {
                    (void) cudaFreeHost(arena);
                }
            }
            (void) cudaGetLastError();
        }
        if (r.arena == nullptr) {
            r.arena = std::malloc((size_t) bytes);
            if (r.arena == nullptr) {
                err = "the RAM for the experts the cache gives back could not be allocated";
                dst.clear();
                homes_abort();
                return false;
            }
            if (complement_locked_ > 0 || top_locked_ > 0)
                r.locked = xolotl::platform::lock_resident(r.arena, bytes).locked_bytes;
        }
        r.base = homes_next_;
        homes_next_ += bytes;
        homes_.push_back(r);
        uint64_t at = 0;
        for (size_t m = 0; m < n; ++m) {
            const auto& [l, e] = experts[k + m];
            homes_pending_.emplace_back((size_t) l * (size_t) n_expert_ + (size_t) e, r.base + at);
            dst.push_back((uint8_t*) r.arena + (size_t) at);
            at += blob_bytes_at(l, e);
        }
        k += n;
    }
    return true;
}

void FileExpertSource::homes_commit() {
    for (const auto& [i, off] : homes_pending_)
        if (i < complement_offsets_.size()) complement_offsets_[i] = off;
    homes_pending_.clear();
}

void FileExpertSource::homes_abort() {
    homes_pending_.clear();
    (void) homes_reclaim();
}

bool FileExpertSource::home_release(int64_t layer, int64_t expert) {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start())
        return false;
    const uint64_t off = complement_offsets_[i];
    uint64_t cap = blob_bytes_at(layer, expert);
    if (auto it = spare_cap_.find(off); it != spare_cap_.end()) {
        cap = it->second;
        spare_cap_.erase(it);
    }
    spare_free_.emplace_back(off, cap);
    complement_offsets_[i] = kNoComplement;
    return true;
}

uint64_t FileExpertSource::homes_reclaim() {
    uint64_t freed = 0;
    for (size_t k = homes_.size(); k-- > 0;) {
        const detail::HomeRegion r = homes_[k];
        if (detail::home_region_used(r, complement_offsets_)) continue;
        bool pending = false;
        for (const auto& p : homes_pending_) pending = pending || (p.second >= r.base && p.second - r.base < r.bytes);
        if (pending) continue;
        spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                         [&](const std::pair<uint64_t, uint64_t>& f) {
                                             return f.first >= r.base && f.first - r.base < r.bytes;
                                         }),
                          spare_free_.end());
        for (auto it = spare_cap_.begin(); it != spare_cap_.end();) {
            if (it->first >= r.base && it->first - r.base < r.bytes) it = spare_cap_.erase(it);
            else ++it;
        }
        if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) xolotl::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
        freed += r.bytes;
        homes_.erase(homes_.begin() + (ptrdiff_t) k);
    }
    return freed;
}

uint64_t FileExpertSource::homes_compact() {
    if (!complement_ready_ || homes_.empty() || !homes_pending_.empty() || !staged_.empty() || exchange_live()) return 0;
    std::vector<std::pair<int32_t, int32_t>> live;
    uint64_t used = 0;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        if (complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start()) continue;
        const int32_t l = (int32_t) (i / (size_t) n_expert_);
        const int32_t e = (int32_t) (i % (size_t) n_expert_);
        live.emplace_back(l, e);
        used += blob_bytes_at(l, e);
    }
    constexpr uint64_t kSlackBytes = 96ull << 20;   // one region of slack is not worth a copy
    const uint64_t held = homes_bytes();
    if (held < used + kSlackBytes) return 0;
    if (live.empty()) return homes_reclaim();
    std::string err;
    std::vector<uint8_t*> dst;
    if (!homes_take(live, err, dst)) return 0;
    // the copies are made from the old places; the offsets move only at the commit
    for (size_t k = 0; k < live.size(); ++k) {
        const size_t i = (size_t) live[k].first * (size_t) n_expert_ + (size_t) live[k].second;
        const uint64_t bytes = blob_bytes_at(live[k].first, live[k].second);
        const uint8_t* from = host_at(complement_offsets_[i], bytes);
        if (from == nullptr) { homes_abort(); return 0; }
        std::memcpy(dst[k], from, (size_t) bytes);
    }
    homes_commit();
    (void) homes_reclaim();
    return held - homes_bytes();
}

bool FileExpertSource::exchange_live() const {
    return std::any_of(override_.begin(), override_.end(), [](const uint8_t* p) { return p != nullptr; });
}

uint64_t FileExpertSource::homes_bytes() const {
    uint64_t n = 0;
    for (const auto& r : homes_) n += r.bytes;
    return n;
}

uint64_t FileExpertSource::top_up(const std::vector<std::pair<int32_t, int32_t>>& rank,
                                  const std::function<bool(int32_t, int32_t)>& skip, bool pin, int64_t& count) {
    count = 0;
    if (!complement_ready_ || top_arena_ != nullptr || !override_.empty() || !staged_.empty()) return 0;
    xolotl::platform::HostMemory hm;
    const uint64_t avail = xolotl::platform::host_available_memory(hm) ? (pin ? hm.pinnable : hm.available) : 0;
    const uint64_t reserve = top_up_reserve(xolotl::platform::ram_reserve());
    if (avail <= reserve) return 0;
    // the experts no tier holds; what of them stays in the file keeps the file cache's floor free beside the reserve
    uint64_t want = 0;
    for (int32_t l = 0; l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e)
            if (complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] == kNoComplement && !skip(l, e))
                want += blob_bytes_at(l, e);
    const uint64_t keep = file_cache_keep(avail, reserve, pin, want, file_cache_);
    uint64_t room =
        ram_tier_room(avail, reserve + (pin ? pinned_cache_keep(keep, hm.available - hm.pinnable) : keep), pin);
    if (pin && (platform::kBoundHostRegistration || platform::gpu_memory_pages()))
        room = detail::pinned_arena_roof(room, platform::total_physical_memory(), complement_bytes_);
    if (!room) return 0;
    // hottest first, as many as fit
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<uint64_t> at;
    std::vector<uint8_t> seen(complement_offsets_.size(), 0);
    uint64_t total = 0;
    auto consider = [&](int32_t l, int32_t e) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return true;
        const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (seen[i]) return true;
        seen[i] = 1;
        if (complement_offsets_[i] != kNoComplement || skip(l, e)) return true;
        const uint64_t b = blob_bytes_at(l, e);
        if (b > room - total) return false;
        pick.emplace_back(l, e);
        at.push_back(total);
        total += b;
        return true;
    };
    bool more = true;
    for (const auto& pr : rank) if (!(more = consider(pr.first, pr.second))) break;
    for (int32_t l = 0; more && l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; more && e < (int32_t) n_expert_; ++e) more = consider(l, e);
    if (total == 0) return 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    uint64_t locked = 0;
    bool try_pin = pin;
    if constexpr (platform::kBoundHostRegistration) {
        uint64_t allowance = 0;
        std::string why;
        try_pin = pin && host_pin_budget(allowance, why) && total <= allowance;
    }
    if (try_pin && cudaHostAlloc(&arena, (size_t) total, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
            device = (const uint8_t*) alias;
            pinned_ok = true;
        } else {
            (void) cudaFreeHost(arena);
            arena = nullptr;
        }
    }
    (void) cudaGetLastError();
    if (arena == nullptr) {
        arena = std::malloc((size_t) total);
        if (arena == nullptr) return 0;
        if (pin && !platform::kBoundHostRegistration)
            locked = xolotl::platform::lock_resident(arena, total).locked_bytes;
    }
    LoadPlan top_plan;
    const int top_file = fd_ >= 0 ? top_plan.file_fd(fd_) : top_plan.file(path_);
    for (size_t k = 0; k < pick.size(); ++k) {
        LoadItem it;
        it.file = top_file;
        it.off = file_off_ + blob_off_at(pick[k].first, pick[k].second);
        it.bytes = blob_bytes_at(pick[k].first, pick[k].second);
        it.host = (uint8_t*) arena + (size_t) at[k];
        it.count = 0;
        top_plan.add(it);
    }
    Loader top_loader;
    std::string read_err;
    if (!top_loader.run(top_plan, read_err)) {
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (locked > 0) xolotl::platform::unlock_resident(arena, locked);
            std::free(arena);
        }
        return 0;
    }
    top_arena_ = arena;
    top_device_ = device;
    top_bytes_ = total;
    top_locked_ = locked;
    top_pinned_ = pinned_ok;
    for (size_t k = 0; k < pick.size(); ++k)
        complement_offsets_[(size_t) pick[k].first * (size_t) n_expert_ + (size_t) pick[k].second] = complement_bytes_ + at[k];
    count = (int64_t) pick.size();
    return total;
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement;
}

bool FileExpertSource::resident_in_top_up(int64_t layer, int64_t expert) const {
    if (!has_resident(layer, expert)) return false;
    const uint64_t off = complement_offsets_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    return off >= complement_bytes_ && off < homes_start();
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    const size_t total = (size_t) n * (size_t) blob;
    if (total > platform::ram_budget(nullptr, false)) {
        err = "the exchange buffers need " + std::to_string(total >> 20) + " MiB of RAM, which is not available";
        return false;
    }
    void* p = nullptr;   // page-locked when the pinnable RAM has room, else ordinary memory
    if (total <= platform::ram_budget() && cudaHostAlloc(&p, total, cudaHostAllocDefault) == cudaSuccess &&
        p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    return true;
}

uint8_t* FileExpertSource::spare_take(int64_t layer, uint64_t& off, int64_t expert) {
    if (!complement_ready_ || layer < 0 || layer >= n_layers_) return nullptr;
    const uint64_t need = (expert >= 0 && expert < n_expert_) ? blob_bytes_at(layer, expert) : layer_blob_bytes_[(size_t) layer];
    size_t pick = spare_free_.size();
    bool pick_non_home = false;
    uint64_t pick_cap = ~uint64_t{0};
    const uint64_t hs = homes_start();
    // Best-fit over places with capacity >= need, preferring places outside homes_ so home regions can be reclaimed.
    for (size_t i = spare_free_.size(); i-- > 0;) {
        const uint64_t cap = spare_free_[i].second;
        if (cap < need) continue;
        const bool non_home = spare_free_[i].first < hs;
        if (pick == spare_free_.size() || (non_home && !pick_non_home) ||
            (non_home == pick_non_home && cap < pick_cap)) {
            pick = i;
            pick_non_home = non_home;
            pick_cap = cap;
            if (non_home && cap == need) break;
        }
    }
    if (pick == spare_free_.size()) return nullptr;
    off = spare_free_[pick].first;
    const uint64_t cap = spare_free_[pick].second;
    uint8_t* dst = (uint8_t*) host_at(off, need);
    if (dst == nullptr) return nullptr;
    spare_free_[pick] = spare_free_.back();
    spare_free_.pop_back();
    spare_cap_[off] = cap;
    return dst;
}

bool FileExpertSource::spare_pinned(int64_t layer, uint64_t off, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || layer >= n_layers_) return false;
    const uint64_t need = (expert >= 0 && expert < n_expert_) ? blob_bytes_at(layer, expert)
                                                             : layer_blob_bytes_[(size_t) layer];
    return offset_pinned(off, need);
}

bool FileExpertSource::spare_land(int64_t layer, int64_t out, uint64_t off) {
    if (!complement_ready_ || layer < 0 || out < 0 || layer >= n_layers_ || out >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    const uint64_t need = blob_bytes_at(layer, out);
    if (auto it = spare_cap_.find(off); it != spare_cap_.end() && it->second < need) return false;
    if (i >= complement_offsets_.size() || complement_offsets_[i] != kNoComplement ||
        host_at(off, need) == nullptr) return false;
    complement_offsets_[i] = off;
    ++exchanges_;
    return true;
}

bool FileExpertSource::spare_release(int64_t layer, int64_t in) {
    if (!complement_ready_ || layer < 0 || in < 0 || layer >= n_layers_ || in >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;
    const uint64_t off = complement_offsets_[i];
    uint64_t cap = blob_bytes_at(layer, in);
    if (auto it = spare_cap_.find(off); it != spare_cap_.end()) {
        cap = it->second;
        spare_cap_.erase(it);
    }
    spare_free_.emplace_back(off, cap);
    complement_offsets_[i] = kNoComplement;
    return true;
}

bool FileExpertSource::equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const {
    if (bytes == nullptr || layer < 0 || layer >= n_layers_) return false;
    std::vector<uint8_t> f((size_t) blob_bytes_at(layer, expert));
    return copy_from_files(layer, expert, f.data()) && std::memcmp(f.data(), bytes, f.size()) == 0;
}

void FileExpertSource::spare_return(int64_t layer, uint64_t off) {
    if (layer < 0 || layer >= n_layers_) return;
    uint64_t cap = layer_blob_bytes_[(size_t) layer];
    if (auto it = spare_cap_.find(off); it != spare_cap_.end()) {
        cap = it->second;
        spare_cap_.erase(it);
    }
    spare_free_.emplace_back(off, cap);
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (!has_resident(layer, in) || has_resident(layer, out) || exchange_buffer(q) == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    const uint64_t out_bytes = blob_bytes_at(layer, out);
    uint64_t in_cap = blob_bytes_at(layer, in);
    if (auto it = spare_cap_.find(complement_offsets_[i_in]); it != spare_cap_.end()) in_cap = it->second;
    if (out_bytes > in_cap) return false;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = exchange_buffer(q);
    staged_.push_back({i_in, i_out, q, out_bytes});
    return true;
}

bool FileExpertSource::copy_exchanges(uint64_t max_bytes) {
    uint64_t base = 0;
    const uint64_t end = xcopy_at_ + max_bytes;
    for (const Exchange& x : staged_) {
        const uint64_t lo = std::max(base, xcopy_at_), hi = std::min(base + x.bytes, end);
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (lo < hi && src != nullptr && dst != nullptr)
            std::memcpy((uint8_t*) dst + (size_t) (lo - base), src + (lo - base), (size_t) (hi - lo));
        base += x.bytes;
    }
    xcopy_at_ = std::min(end, base);
    xcopied_ = xcopy_at_ >= base;
    return xcopied_;
}

int64_t FileExpertSource::commit_exchanges() {
    int64_t n = 0;
    const bool copied = xcopied_;
    xcopied_ = false;
    if (!copied && xcopy_at_ > 0) copy_exchanges(~0ull >> 1);   // the rest of a partial copy (the same bytes)
    const bool done = xcopied_ || copied;
    xcopied_ = false;
    xcopy_at_ = 0;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (src != nullptr && dst != nullptr) {
            if (!done) std::memcpy((uint8_t*) dst, src, (size_t) x.bytes);
            const int64_t in_l = (int64_t) (x.in / (size_t) n_expert_);
            const int64_t in_e = (int64_t) (x.in % (size_t) n_expert_);
            uint64_t in_cap = blob_bytes_at(in_l, in_e);
            if (auto it = spare_cap_.find(at); it != spare_cap_.end()) in_cap = it->second;
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) {
                if (in_cap > x.bytes) spare_cap_[at] = in_cap;
                ++n;
            }
        }
        override_[x.out] = nullptr;
    }
    staged_.clear();
    exchanges_ += n;
    return n;
}

}  // namespace xolotl::core
