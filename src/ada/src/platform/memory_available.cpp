// src/platform/memory_available.cpp - see include/xolotl/platform/memory.hpp.
// This file: the memory the host can give (the cgroup and /proc readers), the RAM budget, the memory watchdog and the
// RAM guard.
#include "memory_internal.hpp"

namespace xolotl::platform {

namespace {
// `avail` less the CMA pageblocks (see HostMemory::pinnable)
uint64_t less_cma(uint64_t avail, uint64_t cma_free, uint64_t cma_total) {
    return avail - std::min(avail, std::max(cma_free, cma_total));
}
}  // namespace

#if defined(_WIN32)
namespace {
/// Available memory after the commit cap and total physical RAM in bytes. A failed query returns two zeros.
void memory_status(uint64_t& avail, uint64_t& total) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) { avail = 0; total = 0; return; }
    avail = capped_commit_available((uint64_t) ms.ullAvailPhys, (uint64_t) ms.ullAvailPageFile);
    total = (uint64_t) ms.ullTotalPhys;
}

// The OS's own reading, before a container limit lowers it (available_memory).
uint64_t os_available_memory() {
    uint64_t avail = 0, total = 0;
    memory_status(avail, total);
    return avail;
}
uint64_t os_pinnable_memory() { return os_available_memory(); }
}  // namespace
#else
namespace {
// One "<key>: <n> kB" line of /proc/meminfo in bytes (0 when absent).
uint64_t meminfo_bytes(const char* key) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    const std::string k = std::string(key) + ":";
    while (std::getline(in, line))
        if (line.compare(0, k.size(), k) == 0) return std::strtoull(line.c_str() + k.size(), nullptr, 10) * 1024;
    return 0;
}

// The OS's own reading, before a container limit lowers it (available_memory).
uint64_t os_available_memory() { return meminfo_bytes("MemAvailable"); }
uint64_t os_pinnable_memory() {
    return less_cma(os_available_memory(), meminfo_bytes("CmaFree"), meminfo_bytes("CmaTotal"));
}
}  // namespace
#endif

namespace {

bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    std::ostringstream text;
    text << input.rdbuf();
    return text.good() && parse_cgroup_memory_stat(text.str(), current, stat);
}

// cgroup v1's memory.stat: the group's hierarchical counters (total_*), the same allowance as v2's.  False when the
// file or total_inactive_file is missing (the usage is then taken as it is).
bool read_cgroup_v1_memory_stat(const std::filesystem::path& path, uint64_t usage, CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;
    bool inactive_file = false;
    std::string key;
    uint64_t value = 0, active_file = 0;
    while (input >> key >> value) {
        if (key == "total_inactive_file") { stat.inactive_file = value; inactive_file = true; }
        else if (key == "total_active_file") active_file = value;
        else if (key == "total_dirty") stat.file_dirty = value;
        else if (key == "total_writeback") stat.file_writeback = value;
    }
    if (!inactive_file) return false;
    stat.file = stat.inactive_file + active_file;
    stat.current = usage;
    stat.valid = true;
    return true;
}

}  // namespace

bool parse_cgroup_memory_stat(const std::string& text, uint64_t current, CgroupMemoryStat& stat) {
    stat = CgroupMemoryStat{};
    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false, shmem = false;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        auto take = [&](bool& seen, uint64_t& out) {
            if (seen) return false;
            seen = true;
            out = value;
            return true;
        };
        if (key == "file") { if (!take(file, stat.file)) return false; }
        else if (key == "shmem") { if (!take(shmem, stat.shmem)) return false; }
        else if (key == "inactive_file") { if (!take(inactive_file, stat.inactive_file)) return false; }
        else if (key == "file_dirty") { if (!take(file_dirty, stat.file_dirty)) return false; }
        else if (key == "file_writeback") { if (!take(file_writeback, stat.file_writeback)) return false; }
    }
    if (!inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // Clean file pages are reclaimable.  The page cache is the active and inactive lists together (`file`; the
    // inactive list alone when the file total is not reported), because the container's own reads move pages to
    // the active list.  The counters can race memory.current, so bound them to charged usage first.
    // `file` counts shared memory too (pinned host buffers, tmpfs), which reclaim never frees: it is left out.
    const uint64_t page_cache = stat.file > stat.shmem ? stat.file - stat.shmem : 0;
    uint64_t reclaimable = std::min(std::max(page_cache, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    // Keep a margin: part of the cache is mapped or locked and does not come back on demand.
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

namespace {
struct LoadMemorySample {
    uint64_t floor;
    uint64_t host_available = 0;
    const char* source = "OS";
    std::filesystem::path group{};

    void limited_by(uint64_t room, uint64_t available, const char* metric, const std::filesystem::path& path) {
        if (room >= available || room >= floor) return;
        source = metric;
        group = path;
    }
};

// The disk metadata (block buffers, inode and dentry caches) a plan counts as free. MemAvailable counts all of it, but
// the kernel gives it back slowly: after a walk over millions of files it held 8 GiB, a tier planned into it, and the
// kernel swapped the tier's own pages out instead.
constexpr uint64_t kPlanMetadataBytes = 1ull << 30;

// `plan`: a size is chosen from the reading, so the metadata above kPlanMetadataBytes is not free. The guards read
// without it: they act on the RAM as it is, and metadata that grows later must not stop a request.
bool read_host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                                const std::string& cgroup_root_arg, bool plan, LoadMemorySample* sample = nullptr) {
    m = HostMemory{};
    const std::string meminfo = meminfo_arg.empty() ? xolotl::platform::meminfo_path() : meminfo_arg;
    const std::string self_cgroup = self_cgroup_arg.empty() ? xolotl::platform::self_cgroup_path() : self_cgroup_arg;
    const std::string cgroup_root = cgroup_root_arg.empty() ? xolotl::platform::cgroup_root() : cgroup_root_arg;
    if (meminfo.empty()) {
        // No memory accounting files and no cgroup hierarchy here: the OS reading is the whole answer, and there is
        // no container limit tighter than it.
        const uint64_t avail = os_available_memory();
        if (avail == 0) return false;
        m.available = m.pinnable = avail;
        m.cgroup_limit = ~0ull;
        if (sample) sample->host_available = avail;
        return true;
    }
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0, cma_free = 0, cma_total = 0, mem_free = 0, metadata = 0;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) {
            if (key == "MemAvailable:") bytes = value * 1024;
            else if (key == "CmaFree:") cma_free = value * 1024;
            else if (key == "CmaTotal:") cma_total = value * 1024;
            else if (key == "MemFree:") mem_free = value * 1024;
            else if (key == "Buffers:" || key == "SReclaimable:") metadata += value * 1024;
        }
    }
    if (bytes == 0) return false;
    // never below MemFree: free pages are free whatever the caches hold
    if (plan && metadata > kPlanMetadataBytes)
        bytes = std::max(std::min(bytes, mem_free), bytes - std::min(bytes, metadata - kPlanMetadataBytes));
    if (sample) {
        sample->source = "MemAvailable";
        sample->host_available = bytes;
    }
    // A long-term pin moves its pages out of CMA pageblocks, so neither their free pages nor the cache MemAvailable
    // counts in them is pinnable: the CMA area is left out, or CmaFree where that is the larger (a CmaTotal of 0
    // beside free CMA pages is reported too).
    m.pinnable = less_cma(bytes, cma_free, cma_total);
    m.free = mem_free;
    m.cma_free = cma_free;
    m.cma_total = cma_total;
    // The tightest cgroup limit of this process's group and its ancestors.  A group whose path is not visible here
    // (a container's own cgroup namespace shows its group as the mount's root) is read at that root; a group without
    // a readable limit has none of its own.  No cgroup file or line: MemAvailable alone.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v2_path, v1_path;   // the unified group; the v1 memory controller's group
    if (std::ifstream groups(self_cgroup); groups) {
        while (std::getline(groups, line)) {
            if (line.rfind("0::/", 0) == 0) {
                v2 = true;
                v2_path = line.substr(4);
                continue;
            }
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
        }
    }
    // the group's directory under `top`, or `top` itself when the group is not visible there
    auto visible_group = [](const std::filesystem::path& top, const std::string& rel) {
        const std::string sub = rel.substr(rel.rfind('/', 0) == 0 ? 1 : 0);
        if (sub.empty()) return top;
        auto path = (top / sub).lexically_normal();
        if (path.string().rfind(top.string(), 0) != 0 || !std::filesystem::is_directory(path)) return top;
        return path;
    };
    if (!v1_path.empty()) {
        // cgroup v1 (also the hybrid layout, where the unified line carries no memory controller): the memory
        // controller's memory.limit_in_bytes - memory.usage_in_bytes, with the clean inactive file cache counted as
        // free as for v2.  An unlimited group says a number near 2^63 (rounded to its page size).
        const std::filesystem::path mroot = root / "memory";
        for (auto path = visible_group(mroot, v1_path); path.string().rfind(mroot.string(), 0) == 0;
             path = path.parent_path()) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                const uint64_t raw_room = usage < cap ? cap - usage : 0;
                uint64_t room = raw_room;
                CgroupMemoryStat stat;
                if (read_cgroup_v1_memory_stat(path, usage, stat) && !cgroup_available_bytes(cap, stat, room)) return false;
                if (sample) sample->limited_by(room, bytes, "cgroup-v1", path);
                bytes = std::min(bytes, room);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
                m.cgroup_free = std::min(m.cgroup_free, raw_room);
            }
            if (path == mroot) break;
        }
    } else if (v2) {
        for (auto path = visible_group(root, v2_path); path.string().rfind(root.string(), 0) == 0;
             path = path.parent_path()) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            // the host's root group, and a group whose parent does not enable the memory controller, have no limit
            if (limit_file >> limit && current_file >> current && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    const uint64_t raw_room = current < cap ? cap - current : 0;
                    if (sample) sample->limited_by(cgroup_available, bytes, "cgroup-v2", path);
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                    m.cgroup_free = std::min(m.cgroup_free, raw_room);
                } catch (...) { return false; }
            }
            if (path == root) break;
        }
    }
    m.available = bytes;
    m.pinnable = std::min(m.pinnable, bytes);
    return true;
}

uint64_t sample_available_memory(LoadMemorySample* sample = nullptr) {
    HostMemory m;
    if (read_host_available_memory(m, "", "", "", false, sample)) return m.available;
    const uint64_t available = os_available_memory();
    if (sample) *sample = {sample->floor, available, "OS fallback", {}};
    return available;
}
}  // namespace

bool host_available_memory(HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg,
                           const std::string& cgroup_root_arg) {
    return read_host_available_memory(m, meminfo_arg, self_cgroup_arg, cgroup_root_arg, true);
}

uint64_t available_memory() { return sample_available_memory(); }

uint64_t pinnable_memory() {
    HostMemory m;
    return host_available_memory(m) ? m.pinnable : os_pinnable_memory();
}

namespace {
std::atomic<uint64_t> g_ram_reserve{kDefaultRamReserveBytes};
}  // namespace

uint64_t ram_reserve() { return g_ram_reserve.load(); }

void set_ram_reserve(uint64_t bytes) { g_ram_reserve = bytes; }

uint64_t ram_budget(bool* known, bool pinned) {
    HostMemory m;
    const bool read = host_available_memory(m);
    const uint64_t avail =
        read ? (pinned ? m.pinnable : m.available) : pinned ? os_pinnable_memory() : os_available_memory();
    const bool reading = read || os_available_memory() > 0;   // a pinnable 0 is a reading
    if (known) *known = reading;
    if (!reading) return UINT64_MAX;
    const uint64_t reserve = ram_reserve();
    return avail > reserve ? avail - reserve : 0;
}

namespace {
std::atomic<bool> g_resident_mode{false};
std::atomic<uint64_t> g_resident_copy{0};

struct MemoryWatchdog {
    std::mutex api_mu;
    std::mutex wait_mu;
    std::condition_variable cv;
    bool stop = false;
    std::thread thread;

    void start(uint64_t floor_bytes) {
        std::lock_guard<std::mutex> api(api_mu);
        if (thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            stop = false;
        }
        thread = std::thread([this, floor_bytes] {
            for (;;) {
                {
                    std::lock_guard<std::mutex> lk(wait_mu);
                    if (stop) return;
                }
                if (crash_in_progress()) return;
                LoadMemorySample sample{floor_bytes};
                const uint64_t avail = sample_available_memory(&sample);
                if (crash_in_progress()) return;
                if (avail > 0 && avail < floor_bytes) {
                    const auto group = sample.group.string();
                    const uint64_t reserve = ram_reserve();
                    xolotl::log::info("xolotl", "RAM load check: %llu MiB available (%s%s%s), %llu MiB on host, "
                                                "%llu MiB required, %llu MiB reserve",
                                      (unsigned long long) (avail >> 20), sample.source, group.empty() ? "" : " at ",
                                      group.c_str(), (unsigned long long) (sample.host_available >> 20),
                                      (unsigned long long) (floor_bytes >> 20), (unsigned long long) (reserve >> 20));
                    xolotl::log::error("xolotl", "%s",
                                       ram_exhausted_message(avail, g_resident_mode.load(), g_resident_copy.load(),
                                                             reserve).c_str());
                    std::fflush(xolotl::log::stream());
                    if (crash_in_progress()) return;
                    hard_exit(1);
                }
                std::unique_lock<std::mutex> lk(wait_mu);
                if (cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return stop; })) return;
            }
        });
    }

    void shutdown() {
        std::lock_guard<std::mutex> api(api_mu);
        if (!thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }

    ~MemoryWatchdog() { shutdown(); }
};

MemoryWatchdog& memory_watchdog() {
    static MemoryWatchdog w;
    return w;
}
}  // namespace

std::string ram_exhausted_message(uint64_t avail, bool resident, uint64_t copy_bytes, uint64_t reserve) {
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    char buf[384];
    if (!resident) {
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); use "
                                       "--resident-experts or --mmap-experts", mib);
    } else if (copy_bytes < (1ull << 30)) {
        // a budget of 1 GiB or more would not shrink a copy this small, so it is not offered
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); the resident copy is only "
                                       "%llu MiB, so something else is holding the memory (other programs, or file "
                                       "pages read while loading)", mib, (unsigned long long) (copy_bytes >> 20));
    } else {
        // the copy shrunk by what the reserve is short of leaves the reserve free again
        const uint64_t keep = copy_bytes - std::min(copy_bytes, reserve > avail ? reserve - avail : 0);
        std::snprintf(buf, sizeof buf, "RAM ran out loading (%llu MiB free); use --resident-budget-gib %llu",
                      mib, (unsigned long long) std::max<uint64_t>(1, keep >> 30));
    }
    return buf;
}

void watch_resident_ram(bool resident, uint64_t copy_bytes) {
    g_resident_mode = resident;
    g_resident_copy = copy_bytes;
}

void start_memory_watchdog(uint64_t floor_bytes) { memory_watchdog().start(floor_bytes); }

void stop_memory_watchdog() { memory_watchdog().shutdown(); }

MemoryStalls parse_memory_stalls(const std::string& text) {
    MemoryStalls m;
    bool some = false, full = false;
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        const size_t k = line.find("avg10=");
        if (k == std::string::npos) continue;
        const double v = std::strtod(line.c_str() + k + 6, nullptr);
        if (line.compare(0, 5, "some ") == 0) { m.some = v; some = true; }
        else if (line.compare(0, 5, "full ") == 0) { m.full = v; full = true; }
    }
    m.known = some && full;
    return m;
}

MemoryStalls memory_stalls() {
#if defined(_WIN32)
    return {};
#else
    std::ifstream in("/proc/pressure/memory");
    if (!in) return {};
    std::string text, line;
    while (std::getline(in, line)) text += line + "\n";
    return parse_memory_stalls(text);
#endif
}

std::string ram_stop_message(uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls,
                             uint64_t others, uint64_t own) {
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    char head[256];
    if (avail < hard)
        std::snprintf(head, sizeof head, "RAM critical (%llu MiB free < %llu MiB hard floor): request stopped", mib,
                      (unsigned long long) (hard >> 20));
    else if (stalls.known)
        std::snprintf(head, sizeof head, "RAM low (%llu MiB free < %llu MiB guard) and the system stalls on memory "
                                         "(some %.0f%%, full %.0f%%): request stopped",
                      mib, (unsigned long long) (floor >> 20), stalls.some, stalls.full);
    else
        std::snprintf(head, sizeof head, "RAM low (%llu MiB free < %llu MiB guard): request stopped", mib,
                      (unsigned long long) (floor >> 20));
    char tail[160] = "";
    if (own > others)
        std::snprintf(tail, sizeof tail, "; lower --resident-budget-gib");
    else if (others >= (1ull << 20))
        std::snprintf(tail, sizeof tail, "; other programs took %llu MiB since the engine was ready",
                      (unsigned long long) (others >> 20));
    return std::string(head) + tail;
}

void release_free_heap() {
#if defined(_WIN32)
    (void) _heapmin();
#elif defined(__GLIBC__)
    (void) malloc_trim(0);
#endif
}

void trim_working_set() {
#if defined(_WIN32)
    // Locked and page-locked pages (the resident experts, the checkpoint pool) stay; the rest goes to the standby or
    // modified lists, where the OS can hand it to others or write it to the page file. Hot pages fault back cheaply.
    (void) K32EmptyWorkingSet(GetCurrentProcess());
#endif
}

namespace {
std::atomic<bool> g_guard_on{false};
std::atomic<RamLevel> g_guard_level{RamLevel::Ok};
std::atomic<uint64_t> g_guard_floor{0};
std::atomic<uint64_t> g_guard_drops{0};
RamGuardEpoch g_guard_epoch;
std::mutex g_guard_mu;   // the reading behind the level
uint64_t g_guard_avail = 0;
uint64_t g_guard_sample_floor = 0;
MemoryStalls g_guard_stalls;
std::mutex g_judge_mu;   // one judgement at a time: the guard's thread, or an unpause
RamLevel g_judged = RamLevel::Ok;   // the level the last judgement left (under g_judge_mu)
BelowFloorClock g_below;            // how long the reading has been below the floor (under g_judge_mu)

// Judges the reading against the floor under g_judge_mu: sets the level, counts drops and logs changes.
void guard_judge(uint64_t avail) {
    const uint64_t floor = g_guard_floor.load();
    const uint64_t hard = ram_hard_floor(floor);
    // the stall reading only matters below the floor
    const MemoryStalls stalls = ram_below_floor(avail, floor) ? memory_stalls() : MemoryStalls{};
    const uint64_t below_ms = g_below.update(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
        ram_below_floor(avail, floor));
    const RamLevel level = ram_level(avail, floor, hard, stalls, below_ms);
    const RamLevel was = g_judged;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        g_guard_avail = avail;
        g_guard_sample_floor = floor;
        g_guard_stalls = stalls;
        if (was == RamLevel::Ok && level != RamLevel::Ok) g_guard_drops.fetch_add(1);
        g_guard_level = level;
    }
    const unsigned long long mib = (unsigned long long) (avail >> 20);
    if (was == RamLevel::Ok && level != RamLevel::Ok)
        xolotl::log::warn("xolotl", "RAM low: %llu MiB free < %llu MiB guard", mib, (unsigned long long) (floor >> 20));
    if (level == RamLevel::Critical && was != RamLevel::Critical && stalls.known)
        xolotl::log::warn("xolotl", "RAM critical: %llu MiB free, hard floor %llu MiB, memory stalls some "
                          "%.0f%% full %.0f%%", mib, (unsigned long long) (hard >> 20), stalls.some, stalls.full);
    if (level == RamLevel::Critical && was != RamLevel::Critical && !stalls.known && avail >= hard)
        xolotl::log::warn("xolotl", "RAM critical: %llu MiB free, below the %llu MiB guard for %llu s", mib,
                          (unsigned long long) (floor >> 20), (unsigned long long) (below_ms / 1000));
    if (level == RamLevel::Low && was == RamLevel::Critical)
        xolotl::log::info("xolotl", "RAM low, no longer critical: %llu MiB free", mib);
    if (level == RamLevel::Ok && was != RamLevel::Ok) xolotl::log::info("xolotl", "RAM back: %llu MiB free", mib);
    g_judged = level;
}
#if defined(_WIN32)
constexpr uint64_t kReclaimLead = 1ull << 30;       // how far above the floor the guard gives the view back
constexpr uint64_t kReclaimChunk = 256ull << 20;    // bytes given back per lock hold
std::mutex g_reclaim_mu;                            // held per chunk, so a withdrawn view is not touched afterwards
const void* g_reclaim_base = nullptr;
uint64_t g_reclaim_bytes = 0;

// Gives the registered view back in chunks, releasing the lock between them so a withdrawal waits for one chunk.
void reclaim_view_now() {
    const void* base;
    uint64_t bytes;
    {
        std::lock_guard<std::mutex> lock(g_reclaim_mu);
        base = g_reclaim_base;
        bytes = g_reclaim_bytes;
    }
    for (uint64_t off = 0; base != nullptr && off < bytes; off += kReclaimChunk) {
        std::lock_guard<std::mutex> lock(g_reclaim_mu);
        if (g_reclaim_base != base) return;
        (void) drop_mapped_view(base, bytes, off, std::min(kReclaimChunk, bytes - off));
    }
}
#endif
}  // namespace

void ram_guard_reclaim_view(const void* base, uint64_t bytes) {
#if defined(_WIN32)
    std::lock_guard<std::mutex> lock(g_reclaim_mu);
    g_reclaim_base = bytes > 0 ? base : nullptr;
    g_reclaim_bytes = g_reclaim_base != nullptr ? bytes : 0;
#else
    (void) base, (void) bytes;   // MemAvailable already counts a view's pages
#endif
}

void ram_guard_reclaim_now() {
#if defined(_WIN32)
    reclaim_view_now();
#endif
}

void start_ram_guard(uint64_t floor_bytes) {
    g_guard_floor = floor_bytes;
    if (g_guard_on.exchange(true)) return;
    std::thread([] {
#if defined(_WIN32)
        bool logged_reclaim = false;
        uint64_t avail_after = 0;   // the reading right after the last give-back
        auto last_reclaim = std::chrono::steady_clock::now();
#endif
        for (;;) {
            const uint64_t epoch = g_guard_epoch.sample();
            if (RamGuardEpoch::paused(epoch)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            uint64_t avail = available_memory();
#if defined(_WIN32)
            const uint64_t floor = g_guard_floor.load();
            // A later give-back waits for the view to be read in again, so a long prompt read keeps it in check.
            const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - last_reclaim).count();
            if (reclaim_due(avail, floor, kReclaimLead, avail_after, (uint64_t) since)) {
                bool have;
                {
                    std::lock_guard<std::mutex> lock(g_reclaim_mu);
                    have = g_reclaim_base != nullptr;
                }
                if (have) {
                    if (!logged_reclaim) {
                        xolotl::log::info("xolotl", "RAM guard: mapped experts view given back at %llu MiB free",
                                     (unsigned long long) (avail >> 20));
                        logged_reclaim = true;
                    }
                    reclaim_view_now();
                    avail = available_memory();
                    avail_after = avail;
                    last_reclaim = std::chrono::steady_clock::now();
                }
            }
#endif
            {
                std::lock_guard<std::mutex> judge(g_judge_mu);
                if (g_guard_epoch.accepts(epoch)) guard_judge(avail);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }).detach();   // runs for the life of the process
}

RamLevel ram_guard_level(uint64_t* avail, uint64_t* floor, MemoryStalls* stalls) {
    if (avail || stalls) {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        if (avail) *avail = g_guard_avail;
        if (floor) *floor = g_guard_sample_floor;
        if (stalls) *stalls = g_guard_stalls;
        return g_guard_level.load(std::memory_order_relaxed);
    }
    if (floor) *floor = g_guard_floor.load();
    return g_guard_level.load(std::memory_order_relaxed);
}

uint64_t ram_guard_drops() { return g_guard_drops.load(); }

void ram_guard_pause(bool paused) {
    std::lock_guard<std::mutex> judge(g_judge_mu);
    if (paused == RamGuardEpoch::paused(g_guard_epoch.sample())) return;
    if (!paused) {
        g_below = BelowFloorClock{};   // a sleep is not time spent below the floor
        // Publish the fresh judgement before a new polling period begins.
        if (g_guard_on.load()) guard_judge(available_memory());
    }
    g_guard_epoch.set_paused(paused);
}

}  // namespace xolotl::platform
