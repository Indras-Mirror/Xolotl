// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the header first.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/expert_cache.hpp"

#include <cuda_runtime.h>
#include "xolotl/core/vmm.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <utility>
#include <cstring>

namespace xolotl::core {

bool read_expert_profile(const FileRange& range, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "read_expert_profile: invalid model expert geometry";
        return false;
    }
    const std::string& path = range.path;
    std::vector<uint8_t> raw_file;
    std::string rerr;
    if (!read_range(range, raw_file, rerr)) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    size_t at = 0;
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (raw_file.size() - at < sizeof hdr) {
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    std::memcpy(hdr, raw_file.data() + at, sizeof hdr);
    at += sizeof hdr;
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    const uint64_t max_pairs = (uint64_t) n_layers * (uint64_t) n_expert;
    if ((uint64_t) n_ranked > max_pairs) {
        err = "read_expert_profile: the header claims more ranked pairs than experts";
        return false;
    }
    if (n_ranked > (raw_file.size() - at) / (2 * sizeof(uint16_t))) {
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> parsed(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0) {
        std::memcpy(raw.data(), raw_file.data() + at, raw.size() * 2);
    }
    std::vector<uint8_t> seen((size_t) max_pairs, 0);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (seen[idx]) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: duplicate pair %u (layer %d, expert %d)", i, l, e);
            err = buf;
            return false;
        }
        seen[idx] = 1;
        parsed[(size_t) i] = {l, e};
    }
    ranked = std::move(parsed);
    slots = (int64_t) want;
    (void) version;   // a future format bumps it; the layout check above is what protects this reader today
    return true;
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        const size_t index = (size_t) (l * n_expert + e);
        if (table[index] >= 0) {
            err = "write_expert_profile: duplicate ranked pair";
            return false;
        }
        table[index] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian: so is every machine this engine runs on
    bool ok = std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

ExpertCache::~ExpertCache() { close(); }

ExpertCache::Segments ExpertCache::segments(uint64_t want, int64_t seg_bytes, int64_t tail_bytes, uint64_t g) {
    Segments sg;
    sg.total = (want + g - 1) / g * g;
    // uniform segments (--vram-elastic), or large head segments then granule-sized ones over the elastic tail
    const uint64_t seg = seg_bytes > 0 ? ((uint64_t) seg_bytes + g - 1) / g * g : g;
    const uint64_t tail = std::min<uint64_t>(sg.total, (uint64_t) std::max<int64_t>(tail_bytes, 0) / g * g);
    const uint64_t head_end = seg_bytes > 0 ? 0 : sg.total - tail;
    const uint64_t head_seg = std::max<uint64_t>(g, (1ull << 30) / g * g);
    sg.seg = (int64_t) seg;
    sg.head_end = (int64_t) head_end;
    for (uint64_t at = 0; at < sg.total;) {
        const uint64_t n = at < head_end ? std::min(head_seg, head_end - at) : std::min(seg, sg.total - at);
        sg.off.push_back((int64_t) at);
        sg.size.push_back((int64_t) n);
        at += n;
    }
    return sg;
}

// ---- the segmented arena (--vram-elastic, and the tail the elastic KV pools borrow).  One address range for the
// whole arena, backed by physical segments (vmm.hpp), and the tail's segments unmapped / mapped again later.  Nothing
// here runs unless a segment size or an elastic tail was set.
bool ExpertCache::open_segmented(uint64_t want, std::string& err) {
    if (!vmm::supported()) {
        err = "ExpertCache: a segmented cache needs the driver's virtual memory management, which this GPU or driver "
              "does not offer";
        return false;
    }
    const uint64_t g = vmm::granularity();
    if (g == 0) {
        err = "ExpertCache: cannot read the driver's allocation granularity";
        return false;
    }
    tail_used_ = tail_handle_ != 0 && seg_req_ > 0 && want > (uint64_t) tail_bytes_;
    Segments sg = segments(tail_used_ ? want - (uint64_t) tail_bytes_ : want, seg_req_, tail_req_, g);
    if (tail_used_) {
        sg.off.push_back((int64_t) sg.total);
        sg.size.push_back(tail_bytes_ + tail_beyond_);
        sg.total += (uint64_t) (tail_bytes_ + tail_beyond_);
    }
    seg_ = sg.seg;
    head_end_ = sg.head_end;
    base_ = vmm::reserve(sg.total);
    if (base_ == nullptr) {
        err = "ExpertCache: cannot reserve the address range of the segmented expert cache";
        return false;
    }
    reserved_ = sg.total;
    layout_ = sg;
    segs_.assign(layout_.off.size(), 0);
    for (size_t i = 0; i < segs_.size(); ++i) {
        if (!map_segment(i)) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: segment %zu of %zu (%.2f GiB) of the "
                          "segmented cache could not be allocated", i + 1, segs_.size(),
                          (double) layout_.size[i] / 1073741824.0);
            err = buf;   // "cudaMalloc failed": the auto cache's smaller-retry path reads it as an allocation failure
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) i + 1;
    }
    return true;
}

bool ExpertCache::map_segment(size_t i) {
    uint8_t* const at = base_ + layout_.off[i];
    const uint64_t n = (uint64_t) layout_.size[i];
    if (!is_shared_tail(i)) segs_[i] = vmm::map(at, n);
    // its owner left bytes of its own there, and an empty slot must hold finite values (see open_sized)
    else if (vmm::map_handle(at, n, tail_handle_)) {
        segs_[i] = tail_handle_;
        // cudaMemset returns before the card has cleared the bytes, and the copies that refill the slots run on streams of their
        // own: without the wait it cleared the front of the first expert put back (its owner's prompt over, at every prompt)
        if (cudaMemset(at, 0, (size_t) tail_bytes_) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) unmap_segment(i);
            segs_[i] = 0;
        }
    }
    return segs_[i] != 0;
}

bool ExpertCache::unmap_segment(size_t i) {
    uint8_t* const at = base_ + layout_.off[i];
    const uint64_t n = (uint64_t) layout_.size[i];
    return is_shared_tail(i) ? vmm::unmap_only(at, n) : vmm::unmap(at, n, segs_[i]);
}

void ExpertCache::release_segmented() {
    if (base_ != nullptr) cudaDeviceSynchronize();
    for (size_t i = 0; i < segs_.size(); ++i)
        if (segs_[i] != 0) (void) unmap_segment(i);
    if (base_ != nullptr && reserved_ > 0) vmm::release_range(base_, reserved_);
    segs_.clear();
    layout_ = Segments{};
    mapped_segs_ = 0;
    reserved_ = 0;
    base_ = nullptr;
}

int64_t ExpertCache::mapped_bytes() const {
    if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
    if (mapped_segs_ <= 0) return 0;
    const size_t last = (size_t) mapped_segs_ - 1;
    return layout_.off[last] + layout_.size[last] - (is_shared_tail(last) ? tail_beyond_ : 0);
}

int64_t ExpertCache::slots_within(int64_t bytes) const {
    if (bytes >= full_bytes()) return slots_;
    if (bytes <= 0) return 0;
    if (off_.empty()) return blob_ > 0 ? bytes / blob_ : 0;
    // off_[i + 1] is slot i's end: count the slots whose end is at most `bytes`
    return (int64_t) (std::upper_bound(off_.begin() + 1, off_.end(), (uint64_t) bytes) - (off_.begin() + 1));
}

int64_t ExpertCache::Segments::kept_after_shrink(int64_t keep_bytes, int64_t mapped) const {
    int64_t keep = 0;
    while (keep < (int64_t) off.size() && off[(size_t) keep] < keep_bytes) ++keep;
    if (off.empty() || keep >= mapped) return -1;
    return keep > 0 ? off[(size_t) keep - 1] + size[(size_t) keep - 1] : 0;
}

int64_t ExpertCache::Segments::start_below(int64_t pos, int64_t mapped) const {
    if (off.empty() || pos <= 0) return -1;
    const int64_t n = std::min<int64_t>((int64_t) off.size(), mapped);   // starts at or past the mapped end are no candidates
    int64_t lo = 0, hi = n;   // the count of mapped starts below `pos`; the offsets are ascending (segments() lays them out in order)
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (off[(size_t) mid] < pos) lo = mid + 1;
        else hi = mid;
    }
    return lo > 0 ? off[(size_t) (lo - 1)] : -1;
}

int64_t ExpertCache::slots_after_shrink(int64_t keep_bytes) const {
    const int64_t kept = layout_.kept_after_shrink(keep_bytes, mapped_segs_);
    return kept < 0 ? slots() : slots_within(kept);
}

// The largest segment start below `pos` among the segments mapped now: `shrink` keeps the segments whose
// start is below the keep, so this is the boundary a keep at `pos` would stop at - the last mapped
// segment's own start when `pos` is the mapped end.  -1 when there is none (not segmented, or one segment).
// Read-only; the same `layout_.off[i] < pos` rule `shrink` and `slots_after_shrink` select with.
int64_t ExpertCache::seg_start_below(int64_t pos) const { return layout_.start_below(pos, mapped_segs_); }

bool ExpertCache::shrink(int64_t keep_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
    int64_t keep = 0;   // the segments [0, keep) hold the first keep_bytes
    while (keep < (int64_t) segs_.size() && layout_.off[(size_t) keep] < keep_bytes) ++keep;
    if (keep >= mapped_segs_) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("the device failed before the cache shrank: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // The residency table follows the mapped prefix: a slot the shrink took holds no address any more, so it
    // cannot remain a hit for the token path (its caller also removes it from its own host table).
    auto retire = [&] {
        live_slots_ = slots_within(mapped_bytes());
        for (int32_t& slot : residency_)
            if (slot >= live_slots_) {
                slot = kNotResident;
                if (admitted_ > 0) --admitted_;
            }
    };
    for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
        if (!unmap_segment((size_t) i)) {
            err = "the driver refused to release an expert-cache segment";
            retire();
            return false;
        }
        segs_[(size_t) i] = 0;
        mapped_segs_ = i;
    }
    retire();
    // attribution: what latched since the last checkpoint belongs to the interval ending here
    cuda_checkpoint("the expert cache shrank");
    return true;
}

bool ExpertCache::grow(int64_t want_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
    while (mapped_segs_ < (int64_t) segs_.size() &&
           layout_.off[(size_t) mapped_segs_] + layout_.size[(size_t) mapped_segs_] -
                   (is_shared_tail((size_t) mapped_segs_) ? tail_beyond_ : 0) <= want_bytes) {
        const size_t i = (size_t) mapped_segs_;
        if (!map_segment(i)) {
            (void) cudaGetLastError();
            err = "the driver has no VRAM for another expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        ++mapped_segs_;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
}

int64_t ExpertCache::elastic_bytes() const {
    return segs_.empty() || seg_req_ > 0 ? 0 : (int64_t) reserved_ - head_end_;
}

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes,
                       std::string& err, void* zero_stream) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }

    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;

    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    if (xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
        // a shared tail is on the card already (set_shared_tail): the arena maps it, it takes no free memory
        const uint64_t tail = tail_handle_ != 0 && seg_req_ > 0 && want > (uint64_t) tail_bytes_ ? (uint64_t) tail_bytes_ : 0;
        if ((uint64_t) free_b + tail < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %lld slots x %lld B = %.2f GiB, but only %.2f GiB of VRAM is free "
                          "(%.2f GiB of %.2f GiB total). Lower --expert-cache.",
                          (long long) n_slots, (long long) blob_bytes, (double) want / 1073741824.0,
                          (double) free_b / 1073741824.0, (double) (total_b - free_b) / 1073741824.0,
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }

    if (seg_req_ > 0 || tail_req_ > 0) {   // physical segments behind one address range (zeroed below)
        if (!open_segmented(want, err)) return false;
    } else if (cudaMalloc((void**) &base_, (size_t) want) != cudaSuccess) {
        base_ = nullptr;
        char buf[256];
        std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc(%.2f GiB) failed: %s",
                      (double) want / 1073741824.0, cudaGetErrorString(cudaGetLastError()));
        err = buf;
        return false;
    }
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.
    const cudaError_t me = zero_stream ? cudaMemsetAsync(base_, 0, (size_t) want, (cudaStream_t) zero_stream)
                                       : cudaMemset(base_, 0, (size_t) want);
    if (me != cudaSuccess) {
        err = "ExpertCache: cudaMemset of the slot arena failed";
        close();
        return false;
    }

    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    // Each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
    // stays allocation-free on the token path.
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err, void* zero_stream) {
    if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it
        off[i + 1] = off[i] + ((uint64_t) slot_bytes[i] + 255) / 256 * 256;
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    // one allocation of the summed size and kReadPast more, through the uniform path's checks: n "slots" of 1 byte. open()
    // zeroes all of it: a kernel's last loads read past a blob into the next slot (or past the last one) and multiply what
    // they find by zero activations, so an empty slot must hold finite values
    if (!open((int64_t) (off.back() + kReadPast), n_layers, n_expert, 1, err, zero_stream)) return false;
    slots_ = (int64_t) slot_bytes.size();
    live_slots_ = slots_;
    blob_ = mx;
    off_ = std::move(off);
    // each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on byte-sized "slots",
    // so its seeds are not slot indices
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

void ExpertCache::close() {
    off_.clear();
    if (!segs_.empty()) {
        release_segmented();
    } else if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    layer_next_.clear();
}

/// Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is
/// left over, so the ranges always cover `0..slots_` exactly and no slot is orphaned by the division.
void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
    lo = 0;
    hi = 0;
    if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
    const int64_t q = slots_ / n_layers_;
    lo = layer * q;
    hi = (layer == n_layers_ - 1) ? slots_ : (layer + 1) * q;
}

bool ExpertCache::restore(int64_t layer, int64_t expert, int32_t slot) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ || slot < 0 || slot >= slots()) return false;
    int32_t& at = residency_[(size_t) (layer * n_expert_ + expert)];
    if (at == kNotResident) ++admitted_;   // the shrink's retirement counted it out
    at = slot;
    return true;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) (layer * n_expert_ + expert);
    if (residency_[at] != kNotResident) return residency_[at];
    // THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
    // than one counter shared by all layers, which would confine hits to the first few layers.
    if (per_layer_) {
        if (layer_next_.empty()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        if (hi > slots()) hi = slots();   // a shrunk tail has no address to admit into
        if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
        residency_[at] = layer_next_[(size_t) layer]++;
        ++admitted_;
        return residency_[at];
    }
    if (next_free_ >= slots()) return kNotResident;   // full, or a shrunk tail: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    return (int32_t) next_free_++;
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (slot < 0 || slot >= live_slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (slot < 0 || slot >= live_slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
              std::to_string(slots() - 1);
        return false;
    }
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot: the host blob is null";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice,
                                          (cudaStream_t) stream);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot_blocking: slot outside the arena";
        return false;
    }
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot_blocking: the host blob is null";
        return false;
    }
    const cudaError_t e = xolotl::core::device_copy(dst, host_blob, n, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_blocking: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || host_blob == nullptr) {
        err = dst == nullptr ? "ExpertCache::fill_slot_queued: slot outside the arena"
                             : "ExpertCache::fill_slot_queued: the host blob is null";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice, (cudaStream_t) 0);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(e);
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::sync_queued(std::string& err) {
    const cudaError_t e = cudaStreamSynchronize((cudaStream_t) 0);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::sync_queued: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    const int64_t nb = bytes > 0 && bytes <= blob_ ? bytes : blob_;
    const uint8_t* src = device_slot(slot);
    if (src == nullptr) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.  It also synchronises the fills queued before it, which is what makes the
    // comparison meaningful.
    std::vector<uint8_t> got((size_t) nb);
    const cudaError_t e = xolotl::core::device_copy(got.data(), src, (size_t) nb, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::verify_slot: ") + cudaGetErrorString(e);
        return false;
    }
    if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld)",
                      (int) slot, (unsigned long long) first, (long long) blob_);
        err = buf;
        return false;
    }
    return true;
}

}  // namespace xolotl::core
