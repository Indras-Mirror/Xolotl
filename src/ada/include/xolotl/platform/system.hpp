// include/xolotl/platform/system.hpp - what the engine asks the host system, so the engine itself never names one.
//
// Each call is the same question on every platform; where a platform has nothing to answer with, the call says so in
// its return value (an empty path, -1, a zero count) rather than the caller testing which OS it is on.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace xolotl::platform {

/// This process's id.
int64_t process_id();

/// The kind of system the program runs on, for a benchmark row: "Linux", "Windows", or "WSL2" for Linux inside the
/// Windows subsystem.
std::string host_os_name();

/// The Python the server runs under: the virtual environment in `root` (`install_root()`) when it has one, else the interpreter name
/// the platform puts on PATH.
std::string python_interpreter(const std::string& root);

/// Asks that this process be the one ended first if the machine runs out of memory. No effect where the OS has no
/// such knob.
void prefer_oom_victim();

/// Asks that this process keep running at full speed while its window is in the background or minimized. Windows
/// otherwise lowers such a process's quality of service, which on a hybrid CPU keeps its threads on the efficiency
/// cores, where the CPU expert pool's workers wait on each other. False when the OS refused; true where the OS has no
/// such knob.
bool keep_full_speed();

/// Lifts this process out of the priorities Windows' Task Scheduler gives a task's program by default: a below-normal
/// CPU priority class goes to normal, and a memory priority below normal goes to normal. Under memory pressure the low
/// memory priority makes the engine's pages the first ones moved to the page file, and decode then waits on the disk.
/// An idle priority class is left as it is, memory priority included: no task default gives it, so a start that asked
/// for it (`start /low`) keeps it. Returns whether anything was raised; false on every other OS.
bool leave_background_priority();

/// Whether the GPU driver pages device memory out to system memory when a card is full, so that an allocation past
/// the end succeeds and the work using it stalls, instead of failing the allocation.
bool gpu_memory_pages();

/// Holds a host wake request while alive, keeping the system and display awake so display sleep (Modern Standby) does
/// not move an integrated GPU's memory out to system memory and the page file while serving. On platforms without such
/// a request, `acquire` is a no-op returning an inactive guard; on Windows, `acquire` returns an active guard on
/// success and an inactive guard if the OS refused.
class StayAwake {
public:
    StayAwake() = default;
    StayAwake(StayAwake&& o) noexcept : handle_(o.handle_) { o.handle_ = nullptr; }
    StayAwake& operator=(StayAwake&& o) noexcept {
        if (this != &o) {
            release();
            handle_ = o.handle_;
            o.handle_ = nullptr;
        }
        return *this;
    }
    StayAwake(const StayAwake&) = delete;
    StayAwake& operator=(const StayAwake&) = delete;
    ~StayAwake() { release(); }

    /// Whether this platform implements host wake requests.
    static bool supported() noexcept;

    /// Acquires a system and display wake request with a short diagnostic `reason` (null or empty uses a default).
    static StayAwake acquire(const char* reason);

    bool active() const noexcept { return handle_ != nullptr; }
    explicit operator bool() const noexcept { return active(); }

    /// Releases the wake request early; safe when inactive or called more than once.
    void release() noexcept;

private:
    explicit StayAwake(void* handle) noexcept : handle_(handle) {}
    void* handle_ = nullptr;
};

/// Puts the three standard streams in binary mode where the C runtime defaults them to text, which would turn each
/// "\n" the serve protocol writes into "\r\n" and fold a "\r\n" in a request to "\n". For a process whose standard
/// streams are pipes carrying bytes; a console wants its text mode. Nothing to do where text and binary are the same.
void set_stdio_binary();

/// For a program whose stdout carries data while its libraries print there: a descriptor of the original stdout, for pipe_write_all.
/// What is printed to stdout from here on goes to stderr. stdin and the descriptor are in binary mode. -1 on failure.
int take_stdout();

/// Whether standard error is a terminal that takes ANSI line control (a status line rewritten in place); false for a
/// pipe or a file.
bool stderr_is_terminal();

/// Where the OS keeps its memory accounting as text files, for the readers that parse them: the system's
/// `meminfo`, this process's cgroup membership and the cgroup mount. Empty where there is no such file, and the OS
/// call (`available_memory`) is the reading.
std::string meminfo_path();
std::string self_cgroup_path();
std::string cgroup_root();

/// This process's own memory use, for the stall report. Every field is 0 where the OS gives no reading.
struct ProcessMemory {
    unsigned long long faults = 0;       ///< page faults (hard ones on Linux, all of them on Windows)
    unsigned long long rss_mib = 0;      ///< resident set
    unsigned long long avail_mib = 0;    ///< RAM the system can hand out
    unsigned long long commit_mib = 0;   ///< what is swapped out
    unsigned long long footprint_mib = 0; ///< private commit or resident set for tracking own growth
};
ProcessMemory process_memory();

/// Whether the file at `path` is on a rotational disk (1), not (0) or unknown (-1); `dev` names the disk when known.
int disk_rotational(const std::string& path, std::string& dev);

/// The threads of this process in uninterruptible sleep (almost always waiting for the disk), counted by where in the
/// kernel they wait. `threads` is 0 where the OS has no such listing.
struct ThreadWaits {
    int waiting = 0, threads = 0;
    std::map<std::string, int> where;
};
ThreadWaits threads_in_disk_wait();

/// What a program writes to its standard output, run with `argv` (argv[0] found on PATH) and read to the end. With
/// `include_stderr` its standard error is mixed in, otherwise it is thrown away. nullopt when the program cannot be
/// started.
std::optional<std::string> capture_output(const std::vector<std::string>& argv, bool include_stderr);

}  // namespace xolotl::platform
