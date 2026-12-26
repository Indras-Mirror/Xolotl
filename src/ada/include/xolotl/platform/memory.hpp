// include/xolotl/platform/memory.hpp - keep a large host region resident.
//
// An unlocked expert arena is trimmed under memory pressure, which makes the CPU pool's speed vary between
// runs. With the n-gram table out of RAM there is headroom to lock it: mlock on Linux, the process working-set
// minimum plus VirtualLock on Windows.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace xolotl::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;   ///< may be less than requested; the rest stays pageable
    std::string note;            ///< what was done or why it failed, for the startup print
};

/// Called with the bytes locked so far, after each chunk of a lock that was given one.
using LockProgress = std::function<void(uint64_t done)>;

/// Lock [p, p + bytes) into physical memory. Partial success is reported, not hidden. With `progress` the region is
/// locked in chunks (a prefix stays locked when a later chunk is refused) and `progress` hears each one finish.
LockResult lock_resident(void* p, uint64_t bytes, const LockProgress& progress = nullptr);

/// Undo lock_resident for the same region (best effort).
void unlock_resident(void* p, uint64_t bytes);

/// Host memory whose address is a multiple of `alignment`, which has to be a power of two: a range registered with
/// the driver as a whole, or filled by reads that bypass the OS cache, needs its first byte on a boundary.
/// `free_aligned` releases what this returns, and only what this returns. nullptr when the memory is not there.
void* alloc_aligned(size_t bytes, size_t alignment);
/// The matching release for `alloc_aligned`. A null is fine.
void free_aligned(void* p);

/// Hints to the OS to back [p, p + bytes) with transparent huge pages when available (MADV_HUGEPAGE on Linux;
/// no-op on Windows). A hint, never an error; null pointers and ranges smaller than 2 MiB are ignored. On Linux,
/// under a stalling defrag policy (`madvise`, `defer+madvise`, `always`), the hint is budgeted to the kernel's ready
/// contiguous 2 MiB pages (outside CMA, within cgroup non-reclaim headroom, minus a watermark margin and prior
/// unfaulted grants) so faults stay on the fast path instead of triggering synchronous reclaim and compaction. When
/// both `enabled` and `defrag` are `always`, any unbudgeted tail receives MADV_NOHUGEPAGE so default faults do not
/// stall either.
void advise_hugepages(void* p, uint64_t bytes);
/// The opposite hint: base pages for [p, p + bytes) whatever the system default (MADV_NOHUGEPAGE on Linux; no-op on
/// Windows).
void advise_no_hugepages(void* p, uint64_t bytes);

/// Whether the huge-page hint is held back from (all or part of) a region that is about to be filled (the defrag
/// policy would stall the fill): what is not hinted fills on base pages, and `collapse_hugepages` gives it its huge
/// pages afterwards.
bool hugepage_hint_withheld();

/// What `collapse_hugepages` did.
enum class Collapse {
    Done,        ///< the range's 2 MiB parts were collapsed into huge pages (MADV_COLLAPSE)
    Deferred,    ///< MADV_COLLAPSE is not available: the range is marked MADV_HUGEPAGE for khugepaged to collapse
    Unavailable  ///< no transparent huge pages here (not Linux, THP off) or the kernel refused
};

/// Collapses the 2 MiB-aligned part of [p, p + bytes), a filled anonymous region, into transparent huge pages once
/// its fill is done, so the fill itself never waits on compaction. Blocks while the kernel compacts: call it from a
/// thread the load does not wait for. Pages the kernel cannot move (pinned for the GPU) stay as they are.
Collapse collapse_hugepages(void* p, uint64_t bytes);

/// The transparent-hugepage mode named in `line`, one line of /sys/kernel/mm/transparent_hugepage/{defrag,enabled}
/// ("always defer defer+madvise [madvise] never"): the bracketed token is the mode in effect. Empty when the line
/// names none.
std::string thp_defrag_mode(std::string_view line);

/// Whether a huge-page fault that finds no free huge page would reclaim and compact memory synchronously in the
/// faulting thread under the defrag mode `mode`: `always` does it for every fault, `madvise` and
/// `defer+madvise` for MADV_HUGEPAGE ranges. `defer` and `never` fail fast and leave the work to kcompactd, and
/// an unknown mode reads as no stall.
bool thp_defrag_stalls(std::string_view mode);

/// Whether unmarked anonymous faults also reclaim and compact synchronously when no free huge page is ready
/// (`enabled == "always"` and `defrag == "always"`).
bool thp_default_faults_stall(std::string_view enabled, std::string_view defrag);

/// Ready contiguous huge-page bytes of size `huge_size` (default 2 MiB; read from `hpage_pmd_size` on Linux so
/// 4 KiB / 16 KiB / 64 KiB kernels all check their real PMD order) parsed from `/proc/buddyinfo` given base
/// `page_size`. Skips `zone DMA`, and skips `zone DMA32` on nodes that have `Normal`/`Movable`/`HighMem` (where
/// `lowmem_reserve` protects `DMA32` from user THP faults); across multiple populated NUMA nodes, returns the
/// smallest populated node's ready bytes times the populated node count so one fragmented node cannot stall faults.
/// Returns 0 on malformed text or invalid `page_size` / `huge_size`.
uint64_t thp_ready_huge_bytes(std::string_view buddyinfo, uint64_t page_size, uint64_t huge_size = 2ull << 20);

/// Inputs for deciding how many bytes of a huge-page request can safely take MADV_HUGEPAGE without triggering
/// synchronous reclaim or compaction under a stalling defrag policy.
struct ThpBudgetInput {
    std::string_view enabled;
    std::string_view defrag;
    uint64_t request = 0;
    uint64_t ready_huge = 0;
    uint64_t mem_free = 0;
    uint64_t cma_free = 0;
    uint64_t cgroup_free = ~uint64_t{0};
    uint64_t total_ram = 0;
    uint64_t outstanding = 0;
    uint64_t huge_size = 2ull << 20;
};

/// How many bytes (a multiple of `in.huge_size`, at most `in.request`) may safely receive MADV_HUGEPAGE without stalling.
uint64_t thp_safe_huge_bytes(const ThpBudgetInput& in);

/// Tracks unfaulted THP grants across sequential allocations before demand-faulting fills them. Uses this process's
/// resident size (`rss_bytes`) growth and virtual size (`vsize_bytes`) shrinkage to retire materialized or unmapped
/// grants without being skewed by other processes' memory changes.
struct ThpBudgetTracker {
    bool initialized = false;
    uint64_t last_rss = 0;
    uint64_t last_vsize = 0;
    uint64_t outstanding = 0;

    uint64_t reserve(ThpBudgetInput in, uint64_t rss_bytes, uint64_t vsize_bytes);
    void release(uint64_t bytes);
};

/// Asks the OS to give back what it holds for [off, off + bytes) of a mapped file view that starts at `base` and is
/// `view_bytes` long: the range widened to whole pages, because those are what can be given back, and clipped to the
/// view. False when the OS refused or the range leaves the view. Windows takes the pages out of the process's working
/// set (they then wait on the standby list as available memory) and does not report a refusal: it is a hint there.
bool drop_mapped_view(const void* base, uint64_t view_bytes, uint64_t off, uint64_t bytes);

/// What backs a host region from `alloc_region`.
enum class RegionBacking { LargePages, NormalPages };

/// A host region of `bytes` for a large arena, with the best page size the OS gives it: 2 MiB huge pages (hugetlb on
/// Linux, large pages on Windows) first, then ordinary pages the OS is asked to back with huge ones where it can.
/// `got` says which, and `note` says what was done or why the better one was refused, for the startup print. The
/// bytes are zero-filled and committed (Windows) or demand-faulted (Linux). A non-empty `shared_file` instead maps one
/// file whose first 4 KiB identify the pack (`shared_hash`, which must not be 0) and whose remaining bytes are the
/// region - Linux only, meant for tmpfs; elsewhere it fails with a note. `mapping_base` and `mapping_bytes` are what
/// `free_region` releases: the region itself, or the file mapping that its header precedes; both are 0 when nothing
/// was allocated. nullptr on failure.
void* alloc_region(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                   uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes);
/// Releases what `alloc_region` returned through `mapping_base` and `mapping_bytes`. A null is fine.
void free_region(void* mapping_base, uint64_t mapping_bytes);

/// The most host memory the GPU may map page-locked before its shared-memory segment is full, when the OS limits it
/// beneath the driver's own refusal (`why` names where the figure comes from); false when it does not, and the driver's
/// refusal is the limit.
bool pin_budget(uint64_t& limit, std::string& why, const char* luid = nullptr,
                uint32_t node_mask = 0, bool shared_mapping = false);

// Portable registrations consume each WDDM adapter's host-side non-local budget where it has one; an adapter with no
// dedicated video memory has none, and there the driver's own refusal is the limit. Host VMM instead backs the
// CPU tier without registering the same pages on every adapter; other platforms keep their existing allocation path.
#if defined(_WIN32)
inline constexpr bool kBoundHostRegistration = true;
inline constexpr bool kPreferHostVmm = true;
#else
inline constexpr bool kBoundHostRegistration = false;
inline constexpr bool kPreferHostVmm = false;
#endif
uint64_t system_page_size();
inline uint64_t pin_reserve(uint64_t budget) { return budget / 20 > (1ull << 30) ? budget / 20 : (1ull << 30); }

/// The machine's physical RAM in bytes (0 when unknown).
uint64_t total_physical_memory();

/// Required cgroup-v2 usage counters for the conservative cache-reclaim allowance.
struct CgroupMemoryStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    bool valid = false;
    uint64_t file = 0;  // page cache, active + inactive; 0 when memory.stat does not report it
    uint64_t shmem = 0; // the part of `file` that is shared memory (pinned host buffers among it): never reclaimed
};

/// Parse a cgroup-v2 memory.stat text (inactive_file, file_dirty, file_writeback required; file and shmem optional).
/// False on a malformed or incomplete text.
bool parse_cgroup_memory_stat(const std::string& text, uint64_t current, CgroupMemoryStat& stat);

/// Calculate additional bytes under a finite cgroup limit after reclaiming clean file cache.
/// Returns false when the required memory.stat counters were unavailable.
bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes);

/// the RAM this process can get.  `available`: MemAvailable, lowered to the room under the tightest cgroup limit;
/// `cgroup_limit`: that tightest limit itself (v2 memory.max of the group and its ancestors, or v1
/// memory.limit_in_bytes), ~0 when there is none - what a container can never exceed.  `pinnable`: the part of
/// `available` that page-locked memory may take: the CMA pageblocks (the larger of CmaTotal and CmaFree) are left out,
/// since a long-term pin moves its pages out of them and never into them.  `free`, `cma_free` and `cma_total`: the
/// host's free pages (MemFree), the free pages in its CMA pageblocks (CmaFree) and their size (CmaTotal), 0 where the
/// OS gives none of them; they are read even when a cgroup file is malformed.
struct HostMemory {
    uint64_t available = 0;
    uint64_t cgroup_limit = ~uint64_t{0};
    uint64_t pinnable = 0;
    uint64_t free = 0, cma_free = 0, cma_total = 0;
    uint64_t cgroup_free = ~uint64_t{0};
};

/// This reads `meminfo`, `self_cgroup` and the cgroup tree under `cgroup_root` (the parameters are for tests; an
/// empty one is the system's own file, see platform::meminfo_path - and on a system with none, the OS's available-RAM
/// reading is the whole answer and no container limit is tighter than it).  A v1 memory controller line wins over the unified line (the hybrid layout): v1 reads
/// `<root>/memory/<path>` (memory.limit_in_bytes - memory.usage_in_bytes, clean inactive file cache counted as free),
/// v2 reads `<root>/<path>` (memory.max, memory.current, memory.stat).  A group not visible here is read at the mount's
/// root (a container's own namespace); groups without a readable limit add none; no cgroup file or line is MemAvailable
/// alone.  False when MemAvailable is missing or a visible v2 limit or its memory.stat is malformed.
/// Sizes are planned from it, so disk metadata (Buffers and SReclaimable) above 1 GiB is not counted as available: the
/// kernel gives it back slowly.  available_memory(), which the guards poll, counts it.
bool host_available_memory(HostMemory& m, const std::string& meminfo = "", const std::string& self_cgroup = "",
                           const std::string& cgroup_root = "");

/// The RAM this process can get without paging, in bytes (0 when unknown): host_available_memory of the system's own
/// files, so a container's memory limit lowers it as it does the RAM tiers' plan; the OS reading where that fails.
uint64_t available_memory();
/// The same reading for page-locked memory: HostMemory::pinnable, or the OS reading less the CMA pageblocks where that
/// fails.
uint64_t pinnable_memory();
/// What the OS could still commit, as a note for a failed allocation's message: "; <free> of commit charge free out of
/// <limit> (RAM plus page file), <ram> of RAM".  Windows charges GPU allocations and page-locked RAM to that limit, so
/// the note tells a full commit charge from a lack of RAM.  Empty where allocations are not charged to a commit limit.
std::string commit_headroom_note();

/// The RAM left free for the rest of the system (--ram-reserve-mib): the expert tiers leave it, and while serving the
/// RAM guard acts a little below it (ram_guard_line).  0: nothing is kept and the guard is off.
uint64_t ram_reserve();
void set_ram_reserve(uint64_t bytes);
inline constexpr uint64_t kDefaultRamReserveBytes = 2ull << 30;

/// The expert bytes one prompt chunk may read from the expert file for the slots it borrows from the GPU cache (the
/// chunk is sized to stay within it).
inline constexpr uint64_t kPromptFileReadBytes = 3584ull << 20;

/// The RAM a page-locked or fully resident allocation may take now: HostMemory::pinnable (`available` when it is not
/// `pinned`) less ram_reserve().  `known` is false when the OS gives no reading (nothing is refused then).
uint64_t ram_budget(bool* known = nullptr, bool pinned = true);

/// Polls available_memory() until `stop_memory_watchdog`.  Below `floor_bytes` it prints a `xolotl error:` line and
/// hard_exit(1)s, so a load that is exhausting RAM ends before the machine starts to swap.
void start_memory_watchdog(uint64_t floor_bytes);
/// Tells the watchdog the load builds a resident RAM copy of the experts (`resident`) and how big it is so far, so
/// its error names the copy's cap instead of the resident mode.
void watch_resident_ram(bool resident, uint64_t copy_bytes);
/// The line the watchdog prints when RAM runs out: `avail` bytes free, `resident` for the resident-copy mode with a
/// copy of `copy_bytes`, `reserve` the free RAM to keep. A budget flag is named only when it could shrink the copy.
std::string ram_exhausted_message(uint64_t avail, bool resident, uint64_t copy_bytes, uint64_t reserve);
void stop_memory_watchdog();

/// Whether an available-RAM reading of `avail` is below `floor` (a reading of 0, unknown, is not).
inline bool ram_below_floor(uint64_t avail, uint64_t floor) { return avail > 0 && avail < floor; }

/// Whether the guard gives the mapped view back now.  `avail` is the reading, `after` the reading right after the last
/// give-back (0 = none yet) and `since_ms` the time since it.  Within `lead` of `floor`, the first give-back is due at
/// once; later ones need the cooldown over and the reading down by `refill` since `after`, i.e. the view has been
/// read in again.  A reading that stays low with nothing refilling therefore causes no repeated give-backs.
inline bool reclaim_due(uint64_t avail, uint64_t floor, uint64_t lead, uint64_t after, uint64_t since_ms,
                        uint64_t refill = 256ull << 20, uint64_t cooldown_ms = 250) {
    if (!ram_below_floor(avail, floor + lead)) return false;
    if (after == 0) return true;
    return since_ms >= cooldown_ms && avail + refill <= after;
}

/// The guard's judgement of the RAM while serving. `Low`: below its floor, where the engine sheds what it can spare and
/// a request waits a while before it starts. `Critical`: where a running request stops.
enum class RamLevel { Ok, Low, Critical };

/// Below this much available RAM a running request stops whatever the stall reading says: what a request still
/// allocates (its own buffers, a checkpoint) plus room for the OS to compress or drop other programs' idle pages.
inline constexpr uint64_t kRamHardFloor = 1ull << 30;
/// The hard floor paired with a serving guard `floor`: `kRamHardFloor` for reserves of 2 GiB and above, and
/// `floor / 2` below that so an explicit smaller `--ram-reserve-mib` (such as 1024) still keeps a `Low` grace
/// window between the guard and the hard floor.
inline uint64_t ram_hard_floor(uint64_t floor) {
    const uint64_t half = floor / 2;
    return half < kRamHardFloor ? half : kRamHardFloor;
}
/// The shares of time (percent, averaged over ten seconds) in which some task, or every task, waited on memory, above
/// which RAM below the guard's floor is critical: tasks then wait on memory most of the time (thrashing). One program
/// reclaiming into compressed swap stays below them, even when it is the only task running and so stalls `full` too.
inline constexpr double kStallSomePct = 60.0;
inline constexpr double kStallFullPct = 40.0;
/// The guard's line while serving, for a RAM reserve (--ram-reserve-mib). The reserve is what the plan leaves free at the
/// start; other programs move around it, and a machine a little below it is in no trouble. So the guard acts from a
/// quarter of what the reserve has above 2 GiB below it, 4 GiB at most: 16 GiB for a 20 GiB reserve, 12.5 for 16.
/// Reserves up to 2 GiB keep the line they name.
inline uint64_t ram_guard_line(uint64_t reserve) {
    constexpr uint64_t gib = 1ull << 30;
    if (reserve <= 2 * gib) return reserve;
    const uint64_t slack = (reserve - 2 * gib) / 4;
    return reserve - (slack < 4 * gib ? slack : 4 * gib);
}
/// How long a request that arrives below the guard's floor waits for RAM to come back before it starts.
inline constexpr uint64_t kRamAdmitWaitMs = 30000;

/// Prompt tokens past the live conversation up to which a request only continues it (the server's wrap-up after a
/// thinking budget) rather than starting a turn of its own.
inline constexpr int64_t kRamContinueTokens = 256;
/// Whether a request that reads `fresh` tokens past the live conversation (`from_live`: it continues that
/// conversation) skips the admission wait: it adds little RAM and is part of a reply already streaming.
inline bool ram_continues_live(bool from_live, int64_t fresh) {
    return from_live && fresh >= 0 && fresh <= kRamContinueTokens;
}

/// Prompt tokens to read up to which a request adds so little RAM that it waits only when RAM is really short.
inline constexpr int64_t kRamSmallTokens = 4096;
/// Whether a request that reads `fresh` tokens skips the admission wait at `avail` free below `floor`: it is small, and
/// half the floor (and a GiB above the hard floor) is still free.
inline bool ram_small_request(int64_t fresh, uint64_t avail, uint64_t floor) {
    const uint64_t least = ram_hard_floor(floor) + (1ull << 30);
    return fresh >= 0 && fresh <= kRamSmallTokens && avail >= (floor / 2 > least ? floor / 2 : least);
}
/// Whether RAM that stayed low through a whole admission wait has come back for good: clearly above the floor (an
/// eighth of it, a GiB at most), not a reading that crosses it and falls again. An unknown reading (0) counts as back.
inline bool ram_low_over(uint64_t avail, uint64_t floor) {
    const uint64_t eighth = floor / 8;
    return avail == 0 || avail >= floor + (eighth < (1ull << 30) ? eighth : 1ull << 30);
}

/// The OS's memory-stall shares over the last ten seconds, in percent. `known` is false where the OS keeps none.
struct MemoryStalls {
    bool known = false;
    double some = 0.0;   ///< time some task waited on memory
    double full = 0.0;   ///< time every runnable task waited on memory
};
/// The stall reading now (Linux: /proc/pressure/memory; none on Windows).
MemoryStalls memory_stalls();
/// The `some` and `full` lines' avg10 of a pressure file's text; `known` false when either is missing.
MemoryStalls parse_memory_stalls(const std::string& text);

/// How long the reading must stay below the guard's floor, where the OS gives no stall reading, before that counts as
/// critical: the span the stall shares are averaged over, so a brief dip is judged as it is where the OS shows stalls.
inline constexpr uint64_t kRamSustainedMs = 10000;

/// How long the reading has been continuously below the floor, from the guard's samples (`now_ms` on any steady clock).
struct BelowFloorClock {
    int64_t since_ms = -1;   ///< when the current run below the floor began; -1 when not below
    /// Feeds one sample (`below`: the reading is under the floor) and returns the ms the run has lasted (0 when not below).
    uint64_t update(int64_t now_ms, bool below) {
        if (!below) {
            since_ms = -1;
            return 0;
        }
        if (since_ms < 0) since_ms = now_ms;
        return now_ms > since_ms ? (uint64_t) (now_ms - since_ms) : 0;
    }
};

/// A polling sample belongs to the running period in which it was started. Pause transitions are serialized by the
/// judgement lock; polling takes an epoch without holding that lock during OS reads or view reclamation.
class RamGuardEpoch {
    std::atomic<uint64_t> epoch_{0};

public:
    uint64_t sample() const { return epoch_.load(); }
    static bool paused(uint64_t epoch) { return (epoch & 1) != 0; }
    bool accepts(uint64_t epoch) const { return !paused(epoch) && sample() == epoch; }
    void set_paused(bool pause) {
        const uint64_t epoch = sample();
        if (pause != paused(epoch)) epoch_.store(epoch + 1);
    }
};

/// The guard's level for an available-RAM reading `avail` (0 = unknown) against `floor`, the hard floor `hard` and
/// the stall reading. Without a stall reading, below the floor is critical once the reading has stayed there for
/// `below_ms` >= kRamSustainedMs; a shorter dip is low. Under the hard floor it is critical at once.
inline RamLevel ram_level(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                          uint64_t below_ms) {
    if (!ram_below_floor(avail, floor)) return RamLevel::Ok;
    if (avail < (hard < floor ? hard : floor)) return RamLevel::Critical;
    if (!stalls.known) return below_ms >= kRamSustainedMs ? RamLevel::Critical : RamLevel::Low;
    return stalls.some >= kStallSomePct || stalls.full >= kStallFullPct ? RamLevel::Critical : RamLevel::Low;
}

/// Whether a request that has waited `waited_ms` at admission keeps waiting at `level`.
inline bool ram_admit_waits(RamLevel level, uint64_t waited_ms, uint64_t limit_ms = kRamAdmitWaitMs) {
    return level != RamLevel::Ok && waited_ms < limit_ms;
}

/// The error a request stops with at RamLevel::Critical: the free RAM `avail` against the floor it fell under
/// (`hard`, or the guard's `floor` with the stalls that made it critical) and who took the RAM since the engine was
/// ready: `others` bytes by other programs, `own` by the engine. The budget flag is named only when the engine's own
/// growth is the larger part.
std::string ram_stop_message(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                             uint64_t others, uint64_t own);

/// While serving: polls available_memory() against `floor_bytes` (and, below it, memory_stalls()) and keeps the
/// level for ram_guard_level. Nothing is shrunk or exited here; the serve loop acts on the level.
void start_ram_guard(uint64_t floor_bytes);
/// The level of the guard's last reading. Requesting `avail` or `stalls` returns fields from that sample.
/// A floor-only read returns the configured floor.
RamLevel ram_guard_level(uint64_t* avail = nullptr, uint64_t* floor = nullptr, MemoryStalls* stalls = nullptr);
/// How many times the reading has gone below the floor since the guard started: the serve loop sheds once per drop.
uint64_t ram_guard_drops();
/// Pauses the guard (`paused`): its readings are not judged, and the level stays the last one judged; for a sleeping
/// engine, whose GPU state the driver holds in RAM until the wake. Unpausing judges a fresh reading before it returns.
void ram_guard_pause(bool paused);
/// A successful Windows reading is bounded by both free physical RAM and remaining commit.
/// Zero means a failed query to the guard and the RAM planner. Encode exhaustion as one byte,
/// below a single page, so the guard still sees the hard floor and the planner sees a known limit.
inline uint64_t capped_commit_available(uint64_t avail_phys, uint64_t avail_commit) {
    const uint64_t available = avail_phys < avail_commit ? avail_phys : avail_commit;
    return available == 0 ? 1 : available;
}

/// Minimum allocation size backed directly by the OS on platforms whose CRT heap retains freed large blocks.
constexpr size_t kReclaimableAllocThreshold = 256 * 1024;

/// Allocates `bytes` of writable host memory that returns to the OS immediately on `free_reclaimable`.
/// On Windows, blocks at or above `kReclaimableAllocThreshold` use VirtualAlloc/VirtualFree so releasing parked
/// conversation buffers returns commit charge instead of stranding it in the CRT heap. Smaller blocks and POSIX
/// builds (where glibc uses mmap/munmap for large blocks) fall back to `::operator new`.
/// Throws `std::bad_alloc` on failure.
void* alloc_reclaimable(size_t bytes);
void free_reclaimable(void* p, size_t bytes) noexcept;

/// Hands the heap's free pages back to the OS (best effort).
void release_free_heap();
/// Windows: moves the process's unlocked pages out of its working set (locked and page-locked memory stays), so the
/// OS can give them to other programs or page them out. Elsewhere a no-op.
void trim_working_set();
/// How long a request keeps running after a trim at RamLevel::Critical before the guard stops it, as long as the
/// reading stays above the hard floor: the trim's give-backs and the page file get time to bring RAM back.
inline constexpr uint64_t kRamTrimGraceMs = 30000;
/// A mapped file view the guard gives back (drop_mapped_view) when a reading comes within 1 GiB of its floor, then
/// reads again; see reclaim_due for when it gives back again.
/// Windows keeps a view's pages in the process once read and does not count them as available, where Linux counts
/// them in MemAvailable; without this the guard would stop a request over pages the OS can reclaim.
/// A null `base` withdraws the view; once that returns, the guard no longer touches it, so it can be unmapped.
void ram_guard_reclaim_view(const void* base, uint64_t bytes);

/// Gives that view back now, whatever the reading: for an admission that needs more free RAM than the guard's lead
/// covers (a long conversation's image), so that it is not refused over pages the OS can reclaim.
void ram_guard_reclaim_now();

/// Whether the OS file cache could keep the `read_bytes` the expert file is read for, beside
/// `arena_bytes` of RAM held by the engine's own copy of the experts and `margin` for everything else, with `avail`
/// bytes of RAM available.  The file tier passes only the expert bytes it really reads from the file (the experts
/// outside its resident RAM copy) and the RAM that copy really holds.
inline bool file_cache_keeps(uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes,
                             uint64_t margin = 4ull << 30) {
    const uint64_t room = avail > arena_bytes + margin ? avail - arena_bytes - margin : 0;
    return room >= read_bytes;
}

/// Whether `advise_willneed` asks the OS for anything: it does on both platforms.
bool read_ahead_enabled();
/// Asks the OS to start bringing [p, p + bytes) of a mapped file view into memory, without waiting for the access.
/// A hint, never an error: the system skips what it will not prefetch and says nothing about it, and without the
/// hint the pages still arrive - one fault at a time, where they are touched.  The range is asked for in 128 KiB
/// windows, which keeps the reads in flight bounded.  Only a mapped view is reached this way.
void advise_willneed(const void* p, uint64_t bytes);
/// The same for several mapped ranges at once. The entries of one prefetch ask are read side by side, while a
/// separate ask per range serializes them; batching the ranges keeps the storage queue full. A hint, never an
/// error, and only a mapped view is reached this way.
void advise_willneed(const void* const* addrs, const uint64_t* sizes, size_t n);
/// The same for [offset, offset + bytes) of an open descriptor.  Linux asks its page cache.  Windows asks nothing:
/// the cache manager takes no range hint for a handle, and a read through a descriptor is a cached read unless the
/// caller opted out of that cache - which already reads ahead around a sequential reader.  Bytes reached only
/// through a descriptor are therefore warmed as they are read, not ahead of it.
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

}  // namespace xolotl::platform
