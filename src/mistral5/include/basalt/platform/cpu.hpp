// include/basalt/platform/cpu.hpp - which processors there are, and putting a thread on one.
//
// A processor is named by one int: its OS number on Linux, `group * 64 + index` on Windows, where a machine with more
// than 64 logical processors has several processor groups.
#pragma once

#include <string>
#include <thread>
#include <vector>

namespace basalt::platform {

/// How worker threads are allocated across physical and logical processors.
enum class CpuAffinity {
    Auto,      ///< Hybrid: prioritize physical P-cores, then SMT, then E-cores (defaults to P-core count)
    PCores,    ///< Restrict workers strictly to Performance cores and their SMT siblings
    All,       ///< The default: one worker per physical core in the OS's order, without hybrid distinction
};

struct CpuTopology {
    bool is_hybrid = false;
    int p_cores = 0;                ///< Physical performance cores
    int p_threads = 0;              ///< Total logical threads on performance cores
    int e_cores = 0;                ///< Efficient cores
    std::vector<int> worker_cores;  ///< Ordered CPU IDs, one per physical core unless the affinity adds siblings
    int host_core = -1;             ///< Logical core reserved for host thread
};

/// The processors this process may run on, one per physical core (SMT siblings share a core's load/store bandwidth),
/// ordered for `affinity`. `skip_first` takes the first one out of `worker_cores` and names it `host_core`.
CpuTopology detect_cpu_topology(bool skip_first, CpuAffinity affinity = CpuAffinity::All);

/// What the machine's processor is called and how many physical cores it has, for a benchmark row. `name` is the
/// vendor string as the OS gives it (empty when it gives none); `physical_cores` counts every core the OS lists,
/// whether or not this process may run on it (0 when unknown).
struct CpuInfo {
    std::string name;
    int physical_cores = 0;
};
CpuInfo cpu_info();

/// An Arm processor's name from /proc/cpuinfo text, which has no "model name" there: each core type's count and name from
/// its implementer and part ids, the most numerous first ("10x Cortex-X925 + 10x Cortex-A725"). A part this table does
/// not know is named by its ids ("Arm 0x41:0xd99"). Empty when the text lists no Arm parts.
std::string arm_cpu_name(const std::string& cpuinfo);

/// The logical processors that share each last-level (L3) cache, one group per cache in the OS's order: an AMD CCD, or an
/// Intel die. On Linux, `respect_affinity` restricts the groups to processors allowed for the calling thread.
/// Empty when the OS does not provide the requested information.
std::vector<std::vector<int>> cpu_l3_groups(bool respect_affinity = false);

namespace detail {

/// What the OS says about one logical CPU: its package and core ids (-1 where it gives none) and the logical CPUs on
/// its physical core (`siblings` empty where it gives no such list).
struct CpuIdentity {
    int cpu = -1;
    long pkg = -1;
    long core = -1;
    std::vector<int> siblings;
};

/// One processor per physical core, in the order they are given: the first processor of each core, so a restricted
/// affinity that leaves out a core's first sibling still gets that core.
/// Two processors are one core when either one's `siblings` names the other. Without a sibling list a processor is
/// matched on its (package, core) pair, against the pairs of the processors matched that way: a kernel that numbers
/// `core` per cluster repeats one pair across distinct cores, which is why a read sibling list outranks the pair.
std::vector<int> core_owners(const std::vector<CpuIdentity>& cpus);

}  // namespace detail

/// Pins `th` to the listed logical processors. False on failure or where the OS does not expose per-set pinning.
bool pin_thread_to_cpus(std::thread& th, const std::vector<int>& cpus);

/// Reduce the calling thread's CPU scheduling priority for optional background work.
bool lower_thread_priority();

/// The logical processor the calling thread is running on, or -1 when unknown.
int current_cpu();

/// Arm64: whether the CPU, as the OS reports it, has the Armv8.2 dot product (sdot / udot), which every NEON kernel
/// of the engine uses. False on x86-64.
bool cpu_has_arm_dotprod();
/// Arm64: whether it also has the int8 matrix multiply extension (I8MM: smmla, usdot). False on x86-64.
bool cpu_has_arm_i8mm();

}  // namespace basalt::platform
