// src/platform/memory_advise.cpp - see include/basalt/platform/memory.hpp.
// This file: advice to the kernel (read-ahead, huge pages and their budget, dropping a mapped view), aligned
// allocations, the page size.
#include "memory_internal.hpp"

namespace basalt::platform {

#if defined(_WIN32)
namespace {
constexpr uint64_t kPrefetchStep = 128ull << 10;
// Windows of one prefetch ask: bounded so a batch holds at most this much memory ahead of the access.
constexpr size_t kMaxPrefetchEntries = 512;

/// The page size, so a prefetch window starts on a page boundary.
uintptr_t page_bytes() {
    static const uintptr_t ps = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize > 0 ? (uintptr_t) si.dwPageSize : (uintptr_t) 4096;
    }();
    return ps;
}
}  // namespace

bool read_ahead_enabled() { return true; }

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    advise_willneed(&p, &bytes, 1);
}

void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n) {
    if (addrs == nullptr || sizes == nullptr || n == 0 || !read_ahead_enabled()) return;
    // A view of a file mapping takes its pages one fault at a time as they are touched, so asking for the ranges
    // ahead of the access replaces those faults with large background reads. The entries of one PrefetchVirtualMemory
    // call are read side by side; a call per window would serialize them, so the windows of every range gather into
    // one ask, flushed in bounded batches to keep the reads in flight - and the memory they hold - bounded.
    const uintptr_t pg = page_bytes();
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = (const uint8_t*) addrs[i];
        const uint64_t bytes = sizes[i];
        if (p == nullptr || bytes == 0) continue;
        const uintptr_t end = (uintptr_t) p + bytes;
        for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kPrefetchStep) {
            WIN32_MEMORY_RANGE_ENTRY entry{};
            entry.VirtualAddress = (PVOID) a;
            entry.NumberOfBytes = (SIZE_T) std::min<uintptr_t>(kPrefetchStep, end - a);
            entries.push_back(entry);
            if (entries.size() >= kMaxPrefetchEntries) {
                (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG) entries.size(), entries.data(), 0);
                entries.clear();
            }
        }
    }
    if (!entries.empty())
        (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG) entries.size(), entries.data(), 0);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    // No descriptor-range hint on Windows: the cache manager takes no "will need" for an open handle.  Reads through
    // a descriptor are cached reads unless the caller opted out of the cache, and the cache manager already reads
    // ahead around the position a sequential reader is at.  Warming a range by reading it into a scratch buffer
    // would move the bytes twice and cost the file cache the room, so nothing is asked.  A caller holding a mapped
    // view of the same file gets the prefetch from the overload above.
    (void) fd; (void) offset; (void) bytes;
}
#else
namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() { return true; }

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n) {
    if (addrs == nullptr || sizes == nullptr || n == 0 || !read_ahead_enabled()) return;
    for (size_t i = 0; i < n; ++i) advise_willneed(addrs[i], sizes[i]);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
}
#endif

void* alloc_aligned(size_t bytes, size_t alignment) {
    if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return nullptr;
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes) != 0) return nullptr;
    return p;
#endif
}

void free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

std::string thp_defrag_mode(std::string_view line) {
    const auto open = line.find('[');
    if (open == std::string_view::npos) return {};
    const auto end = line.find(']', open + 1);
    if (end == std::string_view::npos) return {};
    return std::string(line.substr(open + 1, end - open - 1));
}

bool thp_defrag_stalls(std::string_view mode) {
    // always reclaims and compacts for every fault that finds no free huge page; madvise and defer+madvise do it
    // for a MADV_HUGEPAGE range's fault. defer and never fail fast and leave the reclaim to kcompactd.
    return mode == "always" || mode == "madvise" || mode == "defer+madvise";
}

bool thp_default_faults_stall(std::string_view enabled, std::string_view defrag) {
    return enabled == "always" && defrag == "always";
}

uint64_t thp_ready_huge_bytes(std::string_view buddyinfo, uint64_t page_size, uint64_t huge_size) {
    if (page_size == 0 || huge_size == 0 || page_size > huge_size) return 0;
    if ((page_size & (page_size - 1)) != 0 || (huge_size & (huge_size - 1)) != 0 || (huge_size % page_size) != 0)
        return 0;
    unsigned h_order = 0;
    for (uint64_t s = page_size; s < huge_size; s <<= 1) ++h_order;

    struct NodePool {
        int id = 0;
        uint64_t normal_free = 0;
        uint64_t normal_ready = 0;
        uint64_t dma32_free = 0;
        uint64_t dma32_ready = 0;
    };
    std::vector<NodePool> nodes;
    auto find_or_add = [&](int id) -> NodePool& {
        for (NodePool& n : nodes)
            if (n.id == id) return n;
        nodes.push_back(NodePool{id, 0, 0, 0, 0});
        return nodes.back();
    };
    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return a > UINT64_MAX - b ? UINT64_MAX : a + b;
    };

    std::istringstream input{std::string(buddyinfo)};
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fs(line);
        std::string node_kw, node_tok, zone_kw, zone_name;
        if (!(fs >> node_kw >> node_tok >> zone_kw >> zone_name)) continue;
        if (node_kw != "Node" || zone_kw != "zone") continue;
        if (!node_tok.empty() && node_tok.back() == ',') node_tok.pop_back();
        if (node_tok.empty()) continue;
        int node_id = 0;
        try {
            size_t pos = 0;
            node_id = std::stoi(node_tok, &pos);
            if (pos != node_tok.size() || node_id < 0) continue;
        } catch (...) { continue; }
        // Legacy DMA (< 16 MiB) is protected by lowmem reserves and unavailable for user THP allocations.
        if (zone_name == "DMA") continue;

        NodePool& np = find_or_add(node_id);
        const bool is_dma32 = (zone_name == "DMA32");
        unsigned order = 0;
        uint64_t cnt = 0;
        while (fs >> cnt) {
            if (order < 63 && page_size <= (UINT64_MAX >> order)) {
                const uint64_t blk = page_size << order;
                const uint64_t bytes = cnt > UINT64_MAX / blk ? UINT64_MAX : cnt * blk;
                if (is_dma32) {
                    np.dma32_free = sat_add(np.dma32_free, bytes);
                    if (order >= h_order) np.dma32_ready = sat_add(np.dma32_ready, bytes);
                } else {
                    np.normal_free = sat_add(np.normal_free, bytes);
                    if (order >= h_order) np.normal_ready = sat_add(np.normal_ready, bytes);
                }
            }
            ++order;
        }
    }

    uint64_t populated = 0;
    uint64_t min_ready = UINT64_MAX;
    for (const NodePool& n : nodes) {
        // On nodes with Normal/Movable/HighMem (> 4 GiB), lowmem_reserve_ratio protects DMA32 from user
        // GFP_HIGHUSER_MOVABLE faults; only fall back to DMA32 on small nodes that have no higher zone.
        uint64_t node_ready = 0;
        if (n.normal_free > 0) node_ready = n.normal_ready;
        else if (n.dma32_free > 0) node_ready = n.dma32_ready;
        else continue;
        ++populated;
        if (node_ready < min_ready) min_ready = node_ready;
    }
    if (populated == 0) return 0;
    return min_ready > UINT64_MAX / populated ? UINT64_MAX : min_ready * populated;
}

uint64_t thp_safe_huge_bytes(const ThpBudgetInput& in) {
    constexpr uint64_t kMinMargin = 256ull << 20;
    constexpr uint64_t kMaxMargin = 4ull << 30;
    constexpr uint64_t kUnknownMargin = 512ull << 20;

    const uint64_t huge = in.huge_size;
    if (huge == 0 || (huge & (huge - 1)) != 0) return 0;
    const uint64_t req = in.request & ~(huge - 1);
    if (req == 0) return 0;
    if (in.enabled == "never") return 0;
    if (!thp_defrag_stalls(in.defrag)) return req;

    uint64_t margin = kUnknownMargin;
    if (in.total_ram > 0) margin = std::clamp(in.total_ram / 32, kMinMargin, kMaxMargin);

    // /proc/buddyinfo counts MIGRATE_CMA free blocks alongside normal ones; subtract CmaFree conservatively.
    uint64_t pool = in.ready_huge > in.cma_free ? in.ready_huge - in.cma_free : 0;
    if (in.mem_free > 0) {
        const uint64_t non_cma_free = in.mem_free > in.cma_free ? in.mem_free - in.cma_free : 0;
        pool = std::min(pool, non_cma_free);
    }
    pool = std::min(pool, in.cgroup_free);
    const uint64_t deduct = margin > UINT64_MAX - in.outstanding ? UINT64_MAX : margin + in.outstanding;
    const uint64_t avail = pool > deduct ? ((pool - deduct) & ~(huge - 1)) : 0;
    return std::min(req, avail);
}

uint64_t ThpBudgetTracker::reserve(ThpBudgetInput in, uint64_t rss_bytes, uint64_t vsize_bytes) {
    const bool have_proc = rss_bytes > 0 || vsize_bytes > 0;
    if (initialized && have_proc) {
        uint64_t settled = 0;
        if (rss_bytes > last_rss) settled = rss_bytes - last_rss;
        if (last_vsize > vsize_bytes) {
            const uint64_t shrunk = last_vsize - vsize_bytes;
            settled = settled > UINT64_MAX - shrunk ? UINT64_MAX : settled + shrunk;
        }
        outstanding = outstanding > settled ? outstanding - settled : 0;
    }
    if (have_proc) {
        last_rss = rss_bytes;
        last_vsize = vsize_bytes;
        initialized = true;
    }
    in.outstanding = outstanding;
    const uint64_t grant = thp_safe_huge_bytes(in);
    if (thp_defrag_stalls(in.defrag)) {
        outstanding = outstanding > UINT64_MAX - grant ? UINT64_MAX : outstanding + grant;
    }
    return grant;
}

void ThpBudgetTracker::release(uint64_t bytes) {
    outstanding = outstanding > bytes ? outstanding - bytes : 0;
}

#if !defined(_WIN32)
namespace {
std::string read_thp_mode_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return {};
    char line[256];
    std::string mode;
    if (std::fgets(line, sizeof line, f) != nullptr) mode = thp_defrag_mode(line);
    std::fclose(f);
    return mode;
}

uint64_t read_thp_pmd_size() {
    constexpr uint64_t kDefaultHuge = 2ull << 20;
    std::ifstream in("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    uint64_t v = 0;
    if ((in >> v) && v >= kDefaultHuge && (v & (v - 1)) == 0) return v;
    return kDefaultHuge;
}
}  // namespace

// Read once per process: the policy decides every huge-page request, and it does not change underneath a load.
const ThpPolicy& memory_detail::thp_policy() {
    static const ThpPolicy policy = [] {
        ThpPolicy p;
        p.enabled = read_thp_mode_file("/sys/kernel/mm/transparent_hugepage/enabled");
        p.defrag = read_thp_mode_file("/sys/kernel/mm/transparent_hugepage/defrag");
        p.stalls = thp_defrag_stalls(p.defrag);
        p.default_stalls = thp_default_faults_stall(p.enabled, p.defrag);
        p.huge_size = read_thp_pmd_size();
        return p;
    }();
    return policy;
}

namespace {
void read_self_statm(uint64_t page_size, uint64_t& rss_bytes, uint64_t& vsize_bytes) {
    rss_bytes = 0;
    vsize_bytes = 0;
    std::ifstream in("/proc/self/statm");
    uint64_t vsize_pages = 0, rss_pages = 0;
    if (in >> vsize_pages >> rss_pages) {
        vsize_bytes = vsize_pages > UINT64_MAX / page_size ? UINT64_MAX : vsize_pages * page_size;
        rss_bytes = rss_pages > UINT64_MAX / page_size ? UINT64_MAX : rss_pages * page_size;
    }
}

uint64_t read_buddyinfo_ready_huge(uint64_t page_size, uint64_t huge_size) {
    std::ifstream in("/proc/buddyinfo");
    if (!in) return 0;
    std::ostringstream ss;
    ss << in.rdbuf();
    return thp_ready_huge_bytes(ss.str(), page_size, huge_size);
}

std::mutex g_thp_budget_mu;
ThpBudgetTracker g_thp_budget;
}  // namespace

ThpAdviceResult memory_detail::apply_thp_advice(void* p, uint64_t bytes) {
    ThpAdviceResult r;
    const ThpPolicy& thp = thp_policy();
    const uint64_t huge = thp.huge_size;
    if (p == nullptr || bytes < huge) return r;
    r.requested = bytes & ~(huge - 1);
    if (thp.enabled == "never") return r;
    if (!thp.stalls) {
        if (madvise(p, (size_t) bytes, MADV_HUGEPAGE) == 0) {
            r.granted = r.requested;
            r.madvise_ok = true;
        }
        return r;
    }

    const long ps = sysconf(_SC_PAGE_SIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    HostMemory hm;
    uint64_t grant = 0;
    if (host_available_memory(hm)) {
        r.ready_huge = read_buddyinfo_ready_huge(page, huge);
        uint64_t rss = 0, vsize = 0;
        read_self_statm(page, rss, vsize);
        ThpBudgetInput in;
        in.enabled = thp.enabled;
        in.defrag = thp.defrag;
        in.request = bytes;
        in.ready_huge = r.ready_huge;
        in.mem_free = hm.free;
        in.cma_free = hm.cma_free;
        in.cgroup_free = hm.cgroup_free;
        in.total_ram = total_physical_memory();
        in.huge_size = huge;
        std::lock_guard<std::mutex> lk(g_thp_budget_mu);
        grant = g_thp_budget.reserve(in, rss, vsize);
    }
    if (grant > 0) {
        if (madvise(p, (size_t) grant, MADV_HUGEPAGE) == 0) {
            r.granted = grant;
            r.madvise_ok = true;
        } else {
            std::lock_guard<std::mutex> lk(g_thp_budget_mu);
            g_thp_budget.release(grant);
        }
    }
    if (r.granted < bytes && thp.default_stalls) {
        (void) madvise((uint8_t*) p + r.granted, (size_t) (bytes - r.granted), MADV_NOHUGEPAGE);
    }
    return r;
}
#endif

bool hugepage_hint_withheld() {
#if defined(_WIN32)
    return false;
#else
    return thp_policy().stalls;
#endif
}

Collapse collapse_hugepages(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p;
    (void) bytes;
    return Collapse::Unavailable;
#else
    constexpr uint64_t kHugePage = 2ull << 20;
    constexpr int kMadvCollapse = 25;   // MADV_COLLAPSE (Linux 6.1), absent from older headers
    if (p == nullptr) return Collapse::Unavailable;
    const uintptr_t lo = ((uintptr_t) p + kHugePage - 1) & ~(uintptr_t) (kHugePage - 1);
    const uintptr_t hi = ((uintptr_t) p + (uintptr_t) bytes) & ~(uintptr_t) (kHugePage - 1);
    if (hi <= lo) return Collapse::Unavailable;
    if (madvise((void*) lo, (size_t) (hi - lo), kMadvCollapse) == 0) return Collapse::Done;
    if (errno == EINVAL) {   // a kernel without MADV_COLLAPSE: khugepaged collapses a hinted range in the background
        if (madvise((void*) lo, (size_t) (hi - lo), MADV_HUGEPAGE) == 0) return Collapse::Deferred;
    }
    return Collapse::Unavailable;
#endif
}

void advise_hugepages(void* p, uint64_t bytes) {
    constexpr uint64_t kHugePage = 2ull << 20;
    if (p == nullptr || bytes < kHugePage) return;
#if defined(_WIN32)
    (void) p;
    (void) bytes;
#else
    (void) apply_thp_advice(p, bytes);
#endif
}

void advise_no_hugepages(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p;
    (void) bytes;
#else
    if (p != nullptr && bytes > 0) (void) madvise(p, (size_t) bytes, MADV_NOHUGEPAGE);
#endif
}

bool drop_mapped_view(const void* base, uint64_t view_bytes, uint64_t off, uint64_t bytes) {
    if (base == nullptr || bytes == 0) return true;
#if defined(_WIN32)
    // Unlocking a range that is not locked takes its pages out of this process's working set, which is the only
    // per-range release a view has: a clean page then waits on the standby list, counted as available, and is read
    // back from the file if touched again. The call reports ERROR_NOT_LOCKED for pages that were never locked even
    // though they were released, so its result carries nothing and a range the OS declines is simply left alone.
    if (off > view_bytes || bytes > view_bytes - off) return false;
    const uintptr_t pg = page_bytes();
    const uintptr_t first = ((uintptr_t) base + (uintptr_t) off) & ~(pg - 1);
    const uintptr_t last = ((uintptr_t) base + (uintptr_t) (off + bytes) + pg - 1) & ~(pg - 1);
    constexpr uintptr_t kStep = (uintptr_t) 1 << 30;
    for (uintptr_t a = first; a < last; a += kStep)
        (void) VirtualUnlock((LPVOID) a, (SIZE_T) std::min<uintptr_t>(kStep, last - a));
    return true;
#else
    // Only whole pages can be given back: a page the range shares with a neighbour still holds bytes the caller may
    // read. So the range is widened to the page boundaries and then clipped to the view.
    if (off > view_bytes || bytes > view_bytes - off) return false;
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) return false;
    const uintptr_t page = (uintptr_t) ps;
    const uintptr_t base_addr = (uintptr_t) base;
    const uintptr_t view_end = base_addr + (uintptr_t) view_bytes;
    uintptr_t aligned_start = (base_addr + (uintptr_t) off) & ~(page - 1);
    if (aligned_start < base_addr) aligned_start = (base_addr + page - 1) & ~(page - 1);
    const uintptr_t req_end = base_addr + (uintptr_t) (off + bytes);
    const uintptr_t rem = req_end % page;
    const uintptr_t extra = rem == 0 ? 0 : page - rem;
    const uintptr_t aligned_end = extra > view_end - req_end ? view_end : req_end + extra;
    if (aligned_end <= aligned_start) return true;
    return madvise((void*) aligned_start, (size_t) (aligned_end - aligned_start), MADV_DONTNEED) == 0;
#endif
}

uint64_t system_page_size() {
#if defined(_WIN32)
    return (uint64_t) page_bytes();
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (uint64_t) page : 0;
#endif
}

}  // namespace basalt::platform
