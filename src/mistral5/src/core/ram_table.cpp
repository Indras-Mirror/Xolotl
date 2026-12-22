// src/core/ram_table.cpp - see include/xolotl/core/ram_table.hpp.
#include "xolotl/core/ram_table.hpp"

#include "xolotl/core/loader.hpp"
#include "xolotl/core/ram_load.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/shared_memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

namespace xolotl::core {
namespace {

constexpr uint64_t kSharedMagic = 0x425352545441424Cull;  // "BSRTTABL"
constexpr uint32_t kSharedVersion = 1;
constexpr uint32_t kStateLoading = 1;
constexpr uint32_t kStateReady = 2;
constexpr uint32_t kStateFailed = 3;

struct SharedHeader {
    uint64_t magic;
    std::atomic<uint32_t> state;
    uint32_t version;
    uint64_t owner_pid;
    uint64_t file_size;
    uint64_t offset;
    uint64_t bytes;
};

static_assert(sizeof(SharedHeader) <= 4096);

// Backs every page of a fresh region: one write per 4 KiB, on a few threads.  The memory is then taken, whatever
// reads the free RAM next.
void back_pages(uint8_t* p, uint64_t bytes) {
    constexpr uint64_t kPage = 4096, kSlice = 64ull << 20;
    const uint64_t slices = (bytes + kSlice - 1) / kSlice;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n = (unsigned) std::min<uint64_t>({8, slices, hw > 0 ? hw : 1});
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; ++t)
        pool.emplace_back([=] {
            for (uint64_t s = t; s < slices; s += n) {
                const uint64_t end = std::min(bytes, (s + 1) * kSlice);
                for (uint64_t off = s * kSlice; off < end; off += kPage) p[off] = 0;
            }
        });
    for (std::thread& t : pool) t.join();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string canonical_or_raw(const std::string& path) {
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(path, ec);
    return ec ? path : p.string();
}

std::string shared_key(const std::string& group, const std::string& path, uint64_t fsize, uint64_t offset,
                       uint64_t bytes) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    const std::string canon = canonical_or_raw(path);
    mix(group.data(), group.size());
    const uint8_t sep = 0xff;
    mix(&sep, 1);
    mix(canon.data(), canon.size());
    mix(&fsize, sizeof(fsize));
    mix(&offset, sizeof(offset));
    mix(&bytes, sizeof(bytes));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "xolotl_rt_%016llx", (unsigned long long) h);
    return buf;
}

std::string env_share_group() {
    const char* v = std::getenv("XOLOTL_RAM_TABLE_SHARE");
    return (v && *v) ? std::string(v) : std::string();
}

bool wait_for_ready(SharedHeader* hdr, const char* part) {
    const auto t0 = std::chrono::steady_clock::now();
    int checks = 0;
    while (true) {
        const uint32_t s = hdr->state.load(std::memory_order_acquire);
        if (s == kStateReady) return true;
        if (s == kStateFailed) return false;
        if (++checks % 10 == 0) {
            if (!platform::SharedMemoryRegion::pid_alive(hdr->owner_pid)) {
                xolotl::log::warn("xolotl", "%s shared RAM owner (pid %llu) exited before load completed",
                                  part, (unsigned long long) hdr->owner_pid);
                return false;
            }
            if (seconds_since(t0) > 600.0) {
                xolotl::log::warn("xolotl", "%s timed out waiting for shared RAM owner", part);
                return false;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

}  // namespace

struct RamTable::SharedImpl {
    std::unique_ptr<platform::SharedMemoryRegion> region;
    SharedHeader* hdr = nullptr;

    ~SharedImpl() { cleanup(); }

    void cleanup() {
        if (region && region->is_owner() && hdr != nullptr) {
            uint32_t expected = kStateLoading;
            hdr->state.compare_exchange_strong(expected, kStateFailed, std::memory_order_release);
        }
        if (region) region->close();
        region.reset();
        hdr = nullptr;
    }
};

RamTable::RamTable() = default;
RamTable::~RamTable() { close(); }

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                    std::string& err) {
    return open_shared(path, offset, bytes, part, plan, env_share_group(), err);
}

bool RamTable::open_shared(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                           const std::string& share_group, std::string& err) {
    close();
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) {
        err = std::string("the ") + part + ": cannot stat " + path;
        return false;
    }
    if (offset > fsize || bytes > fsize - offset) {
        err = std::string("the ") + part + " extends past the end of " + path;
        return false;
    }
    if (bytes == 0) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const double gib = (double) bytes / (double) (1ull << 30);

    // Try shared RAM backing when a share group is active (e.g. gpu-mode pool replicas).
    if (!share_group.empty()) {
        const uint64_t hdr_bytes = platform::SharedMemoryRegion::header_alignment();
        const std::string key = shared_key(share_group, path, fsize, offset, bytes);
        const uint64_t total_bytes = hdr_bytes + bytes;
        auto sh = std::make_unique<SharedImpl>();
        sh->region = platform::SharedMemoryRegion::open_or_attach(key, total_bytes);
        if (sh->region && sh->region->base() != nullptr)
            sh->hdr = static_cast<SharedHeader*>(sh->region->base());

        if (sh->region && sh->hdr != nullptr && sh->region->is_owner()) {
            sh->hdr->magic = kSharedMagic;
            sh->hdr->version = kSharedVersion;
            sh->hdr->owner_pid = platform::SharedMemoryRegion::current_pid();
            sh->hdr->file_size = fsize;
            sh->hdr->offset = offset;
            sh->hdr->bytes = bytes;
            sh->hdr->state.store(kStateLoading, std::memory_order_release);

            data_ = static_cast<uint8_t*>(sh->region->base()) + hdr_bytes;
            bytes_ = bytes;
            back_pages(data_, bytes);
            platform::advise_hugepages(data_, bytes);
            if (platform::hugepage_hint_withheld()) {
                (void) platform::collapse_hugepages(data_, bytes);
            }
            std::string held_how;
            held_ = hold_ram(data_, bytes, held_how);
            if (held_) hold_bytes_ = bytes;
            else
                xolotl::log::warn("xolotl", "%s not held in RAM (%s); its pages stay resident but can be paged out",
                                  part, held_how.c_str());

            SharedHeader* hdr = sh->hdr;
            shared_ = std::move(sh);
            attached_ = false;

            LoadItem it;
            it.file = plan.file(path);
            it.off = offset;
            it.bytes = bytes;
            it.host = data_;
            it.part = part;
            plan.add(it);
            plan.after_reads([hdr](std::string&) {
                hdr->state.store(kStateReady, std::memory_order_release);
                return true;
            });
            xolotl::log::info("xolotl", "%s %.2f GiB: shared RAM created in %.1f s (%s), read in the start's pass",
                              part, gib, seconds_since(t0), held_ ? held_how.c_str() : "not held");
            return true;
        }

        if (sh->region && sh->hdr != nullptr && !sh->region->is_owner()) {
            const bool hdr_ok = (sh->hdr->magic == kSharedMagic && sh->hdr->version == kSharedVersion &&
                                 sh->hdr->file_size == fsize && sh->hdr->offset == offset && sh->hdr->bytes == bytes);
            if (hdr_ok && wait_for_ready(sh->hdr, part)) {
                data_ = static_cast<uint8_t*>(sh->region->base()) + hdr_bytes;
                bytes_ = bytes;
                std::string held_how;
                held_ = hold_ram(data_, bytes, held_how);
                if (held_) hold_bytes_ = bytes;
                shared_ = std::move(sh);
                attached_ = true;
                xolotl::log::info("xolotl", "%s %.2f GiB: attached to shared RAM in %.1f s (%s), skipping duplicate read",
                                  part, gib, seconds_since(t0), held_ ? held_how.c_str() : "shared resident");
                return true;
            }
            xolotl::log::warn("xolotl", "%s shared RAM attach failed; falling back to private RAM", part);
            sh->cleanup();
        }
    }

    // Default private anonymous RAM path.
    platform::RegionBacking backing = platform::RegionBacking::NormalPages;
    std::string note;
    void* p = platform::alloc_region(bytes, backing, note, "", 0, mapping_base_, mapping_bytes_);
    if (p == nullptr) {
        err = std::string("the ") + part + " needs " + std::to_string((bytes + (1ull << 20) - 1) >> 20) +
              " MiB of RAM, which the system did not give (" + note + ")";
        return false;
    }
    data_ = static_cast<uint8_t*>(p);
    bytes_ = bytes;
    back_pages(data_, bytes);
    std::string held_how = "huge pages the OS never pages out";
    if (backing == platform::RegionBacking::LargePages) {
        held_ = true;
    } else {
        const uint64_t span = mapping_bytes_ ? mapping_bytes_ : bytes;
        // Pages backed as base pages (the kernel's defrag policy would have stalled the faults on compaction) get their
        // huge pages now: every token's row gathers read the table, and held pages do not move.
        if (platform::hugepage_hint_withheld()) {
            const auto c0 = std::chrono::steady_clock::now();
            const platform::Collapse c = platform::collapse_hugepages(data_, span);
            xolotl::log::info("xolotl", "%s %s (%.1f s)", part,
                              c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                              : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                  : "stays on base pages (the kernel refused)",
                              seconds_since(c0));
        }
        held_ = hold_ram(data_, span, held_how);
        if (held_) hold_bytes_ = span;
        else
            xolotl::log::warn("xolotl", "%s not held in RAM (%s); its pages stay resident but can be paged out", part,
                              held_how.c_str());
    }
    LoadItem it;
    it.file = plan.file(path);
    it.off = offset;
    it.bytes = bytes;
    it.host = data_;
    it.part = part;
    plan.add(it);
    xolotl::log::info("xolotl", "%s %.2f GiB: its RAM taken in %.1f s (%s; %s), read in the start's pass", part, gib,
                      seconds_since(t0), note.c_str(), held_ ? held_how.c_str() : "not held");
    return true;
}

void RamTable::close() {
    if (hold_bytes_ > 0) release_ram(data_, hold_bytes_);
    if (shared_) shared_.reset();
    if (mapping_base_ != nullptr) platform::free_region(mapping_base_, mapping_bytes_);
    data_ = nullptr;
    bytes_ = 0;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    hold_bytes_ = 0;
    held_ = false;
    attached_ = false;
}

const uint8_t* RamTable::device() const { return hold_bytes_ > 0 ? held_ram_device(data_) : nullptr; }

}  // namespace xolotl::core
