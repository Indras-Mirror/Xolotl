// src/platform/memory.cpp - see include/xolotl/platform/memory.hpp.
// This file: locking memory resident and the host regions.
#include "memory_internal.hpp"
#include <new>
#if defined(_WIN32)
#include <psapi.h>
#endif

namespace xolotl::platform {

#if defined(_WIN32)
namespace {
/// Enables one privilege in this process's token. A privilege can be assigned to the account and still be absent
/// from the token until the process asks for it, which is the normal state for an interactive one.
void enable_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}
}  // namespace
#endif

#if defined(_WIN32)
namespace {
/// This process's hard working-set minimum as the regions locked through lock_resident need it: one ledger for all of
/// them, so a region released gives its room back and the minimum follows the bytes locked now.
struct WorkingSetQuota {
    std::mutex mu;
    bool read = false;       // the process's own minimum and maximum were read
    bool usable = false;     // and the read succeeded
    std::string read_note;
    SIZE_T max0 = 0;
    SIZE_T last_max = 0;
    DWORD flags0 = 0;
    WorkingSetLedger ledger;
};
WorkingSetQuota& working_set_quota() {
    static WorkingSetQuota* q = new WorkingSetQuota;
    return *q;
}

/// Keep the minimum hard while a region is held. Restore the original flags on the last release.
/// Both changes can trim the working set, so size a soft maximum from the live resident bytes
/// on the way down as well as up. Never relax an existing hard maximum. The caller holds q.mu.
std::string apply_working_set(WorkingSetQuota& q, uint64_t previous) {
    const SIZE_T min = (SIZE_T) q.ledger.minimum();
    const bool hard = (q.flags0 & QUOTA_LIMITS_HARDWS_MAX_ENABLE) != 0;
    const DWORD flags = q.ledger.held() == 0 ? q.flags0 : QUOTA_LIMITS_HARDWS_MIN_ENABLE |
                        (hard ? QUOTA_LIMITS_HARDWS_MAX_ENABLE : QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    const HANDLE process = GetCurrentProcess();
    SIZE_T max = q.max0;
    if (hard && min > max) {
        q.ledger.refused(previous);
        return "working-set minimum exceeds the process's hard maximum";
    }
    if (!hard) {
        PROCESS_MEMORY_COUNTERS pm{};
        if (K32GetProcessMemoryInfo(process, &pm, sizeof pm)) {
            max = (SIZE_T) q.ledger.soft_maximum(q.max0, pm.WorkingSetSize);
        } else if (min > previous) {
            const DWORD error = GetLastError();
            q.ledger.refused(previous);
            return "K32GetProcessMemoryInfo failed (error " + std::to_string(error) + ")";
        } else {
            // Still unwind the minimum and flags if the query fails on release.
            max = (std::max)(q.max0, q.last_max);
        }
    }
    if (SetProcessWorkingSetSizeEx(process, min, max, flags)) {
        q.last_max = max;
        return {};
    }
    const DWORD error = GetLastError();
    q.ledger.refused(previous);
    return "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (min >> 20)) + " MiB) failed (error " +
           std::to_string(error) + ")";
}

/// Makes room in the minimum for `bytes` about to be locked. A quota that cannot be raised is reported and the lock
/// tried anyway: whatever the existing quota covers is still worth having.
std::string hold_working_set(uint64_t bytes) {
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.read) {
        q.read = true;
        enable_privilege(L"SeIncreaseWorkingSetPrivilege");   // to raise this process's working set
        enable_privilege(L"SeLockMemoryPrivilege");          // and to lock pages in it
        SIZE_T min = 0;
        q.usable = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min, &q.max0, &q.flags0) != 0;
        if (q.usable) q.ledger = WorkingSetLedger((uint64_t) min);
        else q.read_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
    }
    if (!q.usable) return q.read_note;
    const uint64_t previous = q.ledger.minimum();
    return q.ledger.hold(bytes) ? apply_working_set(q, previous) : std::string();
}

/// Gives back the room of `bytes` that were reserved by hold_working_set or locked since.
void release_working_set(uint64_t bytes) {
    if (bytes == 0) return;
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.usable) return;
    const uint64_t previous = q.ledger.minimum();
    if (q.ledger.release(bytes)) (void) apply_working_set(q, previous);
}
}  // namespace
#endif

LockResult lock_resident(void* p, uint64_t bytes, const LockProgress& progress) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
#if defined(_WIN32)
    // Locked pages count against the minimum working set: VirtualLock can lock no more pages than it holds.
    const std::string quota_note = hold_working_set(bytes);
    // Chunked, because one call over the whole region loses everything past the first page that does not fit.
    const uint64_t chunk = progress ? 256ull << 20 : 1ull << 30;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                     std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            release_working_set(bytes - r.locked_bytes);   // the room of what stayed unlocked
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    const std::string locked = std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
    r.note = quota_note.empty() ? "locked " + locked + " via working-set minimum + VirtualLock"
                                : quota_note + "; locked " + locked + " with the quota already in place";
    return r;
#else
    // Chunked, so a refusal leaves the exact locked size. The soft locked-memory limit is raised to the hard one the
    // first time it stops a chunk, as other servers do; only a hard limit below the region needs the user.
    const uint64_t chunk = 256ull << 20;
    bool raised = false;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        int rc = mlock((uint8_t*) p + off, (size_t) n);
        if (rc != 0 && (errno == ENOMEM || errno == EPERM) && !raised) {
            raised = true;
            struct rlimit rl {};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                if (setrlimit(RLIMIT_MEMLOCK, &rl) == 0) rc = mlock((uint8_t*) p + off, (size_t) n);
            }
        }
        if (rc != 0) {
            const int err = errno;
            r.ok = off > 0;   // what it did lock stays locked; the rest of the region is merely pageable
            std::ostringstream o;
            o << "mlock locked " << (r.locked_bytes >> 20) << " of " << (bytes >> 20) << " MiB: ";
            struct rlimit rl {};
            auto mib = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string((unsigned long long) (v >> 20)) + " MiB"; };
            if ((err == ENOMEM || err == EPERM) && getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
                o << "the locked-memory limit is " << mib(rl.rlim_cur) << " (hard " << mib(rl.rlim_max) << "); set it to at least "
                  << (bytes >> 20) << " MiB plus the engine's other locks: `ulimit -l unlimited`, systemd LimitMEMLOCK=infinity, or memlock in /etc/security/limits.conf";
            else
                o << std::strerror(err);
            r.note = o.str();
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    r.note = raised ? "mlock, soft limit raised to the hard limit" : "mlock";
    return r;
#endif
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
#if defined(_WIN32)
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
    release_working_set(bytes);   // the room the lock took in the minimum goes back with it
#else
    munlock(p, bytes);
#endif
}

uint64_t total_physical_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
#endif
}

// ---------------------------------------------------------------------------------------------------- host regions

#if !defined(_WIN32)
std::string commit_headroom_note() { return {}; }
#endif

#if defined(_WIN32)
namespace {
// A size in GiB, for the notes that have to say how big something was.
std::string gib_size(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) (1ull << 30));
    return buf;
}

}  // namespace

// The commit charge is the sum of RAM and the page file, so its free part is the headroom an allocation has to fit
// into.
std::string commit_headroom_note() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return "; the commit headroom is unknown";
    return "; " + gib_size((uint64_t) ms.ullAvailPageFile) + " of commit charge free out of " +
           gib_size((uint64_t) ms.ullTotalPageFile) + " (RAM plus page file), " +
           gib_size((uint64_t) ms.ullTotalPhys) + " of RAM";
}


static void* alloc_region_raw(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                              uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    (void) shared_hash;
    mapping_base = nullptr;
    mapping_bytes = 0;
    if (bytes == 0) {
        note = "cannot allocate an empty region";
        return nullptr;
    }
    if (!shared_file.empty()) {
        note = "shared arena files are not available on Windows";
        return nullptr;
    }
    // MEM_LARGE_PAGES needs SeLockMemoryPrivilege, and the account having it assigned is not enough: the process
    // enables it in its own token first. An account without the assignment fails here and falls through to the
    // ordinary allocation below, which is the expected outcome rather than an error.
    enable_privilege(L"SeLockMemoryPrivilege");
    const SIZE_T large = GetLargePageMinimum();
    if (large > 0 && bytes <= (uint64_t) SIZE_MAX - (uint64_t) (large - 1)) {
        // The requested size must be an exact multiple of the large-page minimum; the slack is under one page.
        const SIZE_T lbytes = (SIZE_T) (((SIZE_T) bytes + large - 1) / large * large);
        void* p = VirtualAlloc(nullptr, lbytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p != nullptr) {
            got = RegionBacking::LargePages;
            note = "large pages (" + std::to_string((unsigned long long) large) + " B)";
            return p;
        }
        // ERROR_NO_SYSTEM_RESOURCES is the page pool declining, ERROR_PRIVILEGE_NOT_HELD is the token and
        // ERROR_INVALID_PARAMETER a size that is not a multiple of the minimum. They need different fixes, so the
        // note carries the number.
        note = "large pages refused for " + std::to_string((unsigned long long) lbytes) +
               " B (GetLargePageMinimum=" + std::to_string((unsigned long long) large) + ", VirtualAlloc error " +
               std::to_string((unsigned long long) GetLastError()) + "); using 4 KB pages";
    } else {
        note = "this system has no large-page minimum; using 4 KB pages";
    }
    {
        // Reserve first, then commit in chunks.  A single MEM_COMMIT over the whole arena only ever says that the
        // allocation failed, and whether it can succeed depends on RAM plus page file together, which is not known
        // before the commit reaches that far.  Committing a chunk at a time makes the failure name the size it
        // reached, and the region is released before anything is returned, so a half-committed arena is never
        // handed to the caller and nothing is reported as pinned that was not.
        void* p = VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) {
            got = RegionBacking::NormalPages;
            note = "cannot reserve " + gib_size(bytes) + " of arena (VirtualAlloc error " +
                   std::to_string((unsigned long long) GetLastError()) + ")" + commit_headroom_note() +
                   "; the arena needs RAM plus page file; " + note;
            return nullptr;
        }
        constexpr uint64_t kCommitChunk = 1ull << 30;
        for (uint64_t off = 0; off < bytes; off += kCommitChunk) {
            const uint64_t n = bytes - off < kCommitChunk ? bytes - off : kCommitChunk;
            if (VirtualAlloc((uint8_t*) p + off, (SIZE_T) n, MEM_COMMIT, PAGE_READWRITE) == nullptr) {
                const DWORD err = GetLastError();
                VirtualFree(p, 0, MEM_RELEASE);
                got = RegionBacking::NormalPages;
                note = "cannot commit the arena: " + gib_size(off) + " of " + gib_size(bytes) +
                       " committed (VirtualAlloc error " + std::to_string((unsigned long long) err) + ")" +
                       commit_headroom_note() + "; the arena needs RAM plus page file; " + note;
                return nullptr;
            }
        }
        got = RegionBacking::NormalPages;
        return p;
    }
}

void free_region(void* p, uint64_t bytes) {
    if (!p) return;
    (void) bytes;   // one VirtualAlloc owns the whole region
    VirtualFree(p, 0, MEM_RELEASE);
}

bool pin_budget(uint64_t& limit, std::string& why, const char* luid, uint32_t node_mask, bool shared_mapping) {
    limit = 0;
    why.clear();
    if (!luid || !node_mask) return false;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**) &factory))) return false;
    bool found = false;
    for (UINT i = 0; !found; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (factory->EnumAdapters1(i, &adapter) != S_OK) break;
        DXGI_ADAPTER_DESC1 desc{};
        IDXGIAdapter3* budget_adapter = nullptr;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, luid, 8) == 0 &&
            SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &budget_adapter))) {
            for (UINT node = 0; node < 32; ++node) {
                if (!(node_mask & (uint32_t(1) << node))) continue;
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (FAILED(budget_adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) continue;
                // An integrated adapter has no non-local segment: what it maps of the host's memory is local, so this
                // budget bounds nothing and the driver's refusal is the limit.
                if (info.Budget == 0) continue;
                uint64_t budget = info.Budget;
                if (shared_mapping) {
                    // Multiple mapping consumers stay within the OS's reservable working-set allowance.
                    const uint64_t available = std::min<uint64_t>(info.AvailableForReservation, budget);
                    budget = available + std::min<uint64_t>(info.CurrentReservation, budget - available);
                }
                const uint64_t reserve = pin_reserve(budget);
                const uint64_t free = budget > info.CurrentUsage ? budget - info.CurrentUsage : 0;
                const uint64_t allowance = free > reserve ? free - reserve : 0;
                if (!found || allowance < limit) {
                    limit = allowance;
                    char buf[224];
                    constexpr double GiB = 1073741824.0;
                    std::snprintf(buf, sizeof buf,
                                  "DXGI non-local budget %.2f GiB, mapping allowance %.2f GiB, used %.2f GiB, reserve %.2f GiB",
                                  (double) info.Budget / GiB, (double) budget / GiB,
                                  (double) info.CurrentUsage / GiB, (double) reserve / GiB);
                    why = buf;
                }
                found = true;
            }
            budget_adapter->Release();
        }
        adapter->Release();
    }
    factory->Release();
    return found;
}

#else
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)
#endif

namespace {
constexpr uint64_t kSharedArenaHeaderBytes = 4096;
constexpr char kSharedArenaMagic[16] = "XOLOTL-ARENA-V1";

struct SharedArenaHeader {
    char magic[16];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t arena_bytes;
    uint64_t arena_hash;
    uint64_t reserved[4];
};
static_assert(sizeof(SharedArenaHeader) <= kSharedArenaHeaderBytes);

bool pwrite_all(int fd, const void* buf, size_t n, off_t off, int& err_out) {
    const uint8_t* p = (const uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, off + (off_t) done);
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno;
            return false;
        }
        if (w == 0) {
            err_out = EIO;
            return false;
        }
        done += (size_t) w;
    }
    return true;
}

bool pread_exact(int fd, void* buf, size_t n, off_t off) {
    uint8_t* p = (uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, off + (off_t) done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t) r;
    }
    return true;
}
}  // namespace

static void* alloc_region_raw(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                              uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    mapping_base = nullptr;
    mapping_bytes = 0;
    if (bytes == 0) {
        note = "cannot allocate an empty region";
        return nullptr;
    }
    if (!shared_file.empty()) {
        if (shared_hash == 0) {
            note = "shared arena requires a nonzero model hash";
            return nullptr;
        }
        if (bytes > (uint64_t) INT64_MAX - kSharedArenaHeaderBytes) {
            note = "shared arena size overflows its header";
            return nullptr;
        }
        const uint64_t file_bytes = kSharedArenaHeaderBytes + bytes;
        const int fd = open(shared_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            note = "cannot open shared arena " + shared_file + ": " + std::strerror(errno);
            return nullptr;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            const int e = errno;
            close(fd);
            note = "cannot stat shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }

        const bool fresh = st.st_size == 0;
        if (fresh) {
            while (ftruncate(fd, (off_t) file_bytes) != 0) {
                if (errno == EINTR) continue;
                const int e = errno;
                close(fd);
                note = "cannot size shared arena " + shared_file + ": " + std::strerror(e);
                return nullptr;
            }
            SharedArenaHeader hdr{};
            std::memcpy(hdr.magic, kSharedArenaMagic, sizeof hdr.magic);
            hdr.version = 1;
            hdr.header_bytes = (uint32_t) kSharedArenaHeaderBytes;
            hdr.arena_bytes = bytes;
            hdr.arena_hash = shared_hash;
            int we = 0;
            if (!pwrite_all(fd, &hdr, sizeof hdr, 0, we)) {
                if (ftruncate(fd, 0) != 0) {}
                close(fd);
                note = "cannot write shared arena header " + shared_file + ": " + std::strerror(we);
                return nullptr;
            }
        } else {
            if (st.st_size < 0 || (uint64_t) st.st_size != file_bytes) {
                close(fd);
                note = "shared arena " + shared_file + " is " +
                       std::to_string((unsigned long long) st.st_size) + " B, expected " +
                       std::to_string((unsigned long long) file_bytes) + " B including its header";
                return nullptr;
            }
            SharedArenaHeader hdr{};
            if (!pread_exact(fd, &hdr, sizeof hdr, 0) ||
                std::memcmp(hdr.magic, kSharedArenaMagic, sizeof hdr.magic) != 0 ||
                hdr.version != 1 || hdr.header_bytes != kSharedArenaHeaderBytes || hdr.arena_bytes != bytes) {
                close(fd);
                note = "shared arena " + shared_file + " has an incompatible or missing header";
                return nullptr;
            }
            if (hdr.arena_hash != shared_hash) {
                close(fd);
                char b[256];
                std::snprintf(b, sizeof b,
                              "shared arena %s was written for model hash %016llx, expected %016llx",
                              shared_file.c_str(), (unsigned long long) hdr.arena_hash,
                              (unsigned long long) shared_hash);
                note = b;
                return nullptr;
            }
        }

        void* map = mmap(nullptr, (size_t) file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int e = errno;
        close(fd);
        if (map == MAP_FAILED) {
            note = "cannot map shared arena " + shared_file + ": " + std::strerror(e);
            return nullptr;
        }
        mapping_base = map;
        mapping_bytes = file_bytes;
        got = RegionBacking::NormalPages;
        note = "MAP_SHARED file " + shared_file + " (model hash checked)";
        return (uint8_t*) map + kSharedArenaHeaderBytes;
    }

    constexpr uint64_t kAlign = 2ull << 20;
    {
        // Linux munmap() of a MAP_HUGETLB mapping requires the length to be a multiple of the huge page size (2 MiB);
        // round up here and record the rounded length in mapping_bytes so free_region() releases it without EINVAL.
        if (bytes <= UINT64_MAX - (kAlign - 1)) {
            const uint64_t hbytes = (bytes + kAlign - 1) & ~(kAlign - 1);
            void* p = mmap(nullptr, (size_t) hbytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
            if (p != MAP_FAILED) {
                mapping_base = p;
                mapping_bytes = hbytes;
                got = RegionBacking::LargePages;
                note = "hugetlb 2 MB pages";
                return p;
            }
        }
        // MAP_HUGETLB is all-or-nothing: a pool smaller than the mapping fails exactly like an absent
        // one, and the old message guessed "no hugetlb pool configured" either way. Name the shortfall:
        // how many 2 MiB pages the mapping needs against what vm.nr_hugepages actually holds.
        const unsigned long long need = ((unsigned long long) bytes - 1ull) / (1ull << 21) + 1ull;
        unsigned long long pool = 0;
        bool have_pool = false;
        if (std::FILE* f = std::fopen("/proc/sys/vm/nr_hugepages", "r")) {
            have_pool = std::fscanf(f, "%llu", &pool) == 1;
            std::fclose(f);
        }
        note = "MAP_HUGETLB unavailable (needed " + std::to_string(need) + " 2 MiB pages, vm.nr_hugepages=" +
               (have_pool ? std::to_string(pool) : std::string("?")) + "); using 4 KB pages";
    }
    // No hugetlb mapping: a 2 MiB-aligned anonymous mapping with MADV_HUGEPAGE where the kernel's defrag policy
    // gives huge pages without stalling the fault, so transparent huge pages can back the arena. The CPU expert
    // pool streams whole experts out of this arena; with 4 KB pages every 3 MB expert costs ~750 TLB misses.
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    if (bytes > UINT64_MAX - (page - 1)) {
        got = RegionBacking::NormalPages;
        return nullptr;
    }
    const uint64_t map_bytes = (bytes + page - 1) & ~(page - 1);
    if (map_bytes > UINT64_MAX - kAlign) {
        got = RegionBacking::NormalPages;
        return nullptr;
    }
    const uint64_t padded = map_bytes + kAlign;
    void* raw = mmap(nullptr, (size_t) padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    got = RegionBacking::NormalPages;
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = (uintptr_t) raw;
    const uintptr_t aligned = (start + (uintptr_t) kAlign - 1) & ~(uintptr_t) (kAlign - 1);
    if (aligned > start) munmap(raw, (size_t) (aligned - start));
    const uintptr_t end = aligned + (uintptr_t) map_bytes, raw_end = start + (uintptr_t) padded;
    if (raw_end > end) munmap((void*) end, (size_t) (raw_end - end));
    void* p = (void*) aligned;
    mapping_base = p;
    mapping_bytes = map_bytes;
    // The hugetlb-failure note ends in "; using 4 KB pages"; whichever huge-page sentence follows replaces it.
    auto drop_four_k = [&note] {
        const std::string four_k = "; using 4 KB pages";
        if (note.size() >= four_k.size() && note.compare(note.size() - four_k.size(), four_k.size(), four_k) == 0)
            note.resize(note.size() - four_k.size());
    };
    const ThpPolicy& thp = thp_policy();
    const ThpAdviceResult rep = apply_thp_advice(p, map_bytes);
    if (rep.madvise_ok && rep.granted >= rep.requested) {
        drop_four_k();
        note += "; transparent huge pages requested (MADV_HUGEPAGE)";
    } else if (rep.madvise_ok && rep.granted > 0) {
        drop_four_k();
        note += "; transparent huge pages requested for " + std::to_string((unsigned long long) (rep.granted >> 20)) +
                " / " + std::to_string((unsigned long long) (rep.requested >> 20)) + " MiB (kernel defrag=" +
                thp.defrag + ")";
    } else if (thp.enabled == "never") {
        drop_four_k();
        note += "; transparent huge pages not requested (kernel enabled=never)";
    } else if (thp.stalls && rep.requested > 0) {
        drop_four_k();
        note += "; transparent huge pages not requested (kernel defrag=" + thp.defrag + ", " +
                std::to_string((unsigned long long) (rep.ready_huge >> 20)) + " MiB ready)";
    }
    return p;
}

void free_region(void* p, uint64_t bytes) {
    if (!p) return;
    munmap(p, bytes);
}

bool pin_budget(uint64_t&, std::string&, const char*, uint32_t, bool) { return false; }   // no OS-side budget below the driver's own limit
#endif

void* alloc_region(uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file,
                   uint64_t shared_hash, void*& mapping_base, uint64_t& mapping_bytes) {
    void* p = alloc_region_raw(bytes, got, note, shared_file, shared_hash, mapping_base, mapping_bytes);
    if (p != nullptr && mapping_base == nullptr) {   // not a file mapping: the region is what gets released
        mapping_base = p;
        mapping_bytes = bytes;
    }
    return p;
}

void* alloc_reclaimable(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    if (bytes >= kReclaimableAllocThreshold) {
        void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return p;
    }
#endif
    return ::operator new(bytes);
}

void free_reclaimable(void* p, size_t bytes) noexcept {
    if (!p) return;
#if defined(_WIN32)
    if (bytes >= kReclaimableAllocThreshold) {
        (void) VirtualFree(p, 0, MEM_RELEASE);
        return;
    }
#else
    (void) bytes;
#endif
    ::operator delete(p);
}

}  // namespace xolotl::platform
