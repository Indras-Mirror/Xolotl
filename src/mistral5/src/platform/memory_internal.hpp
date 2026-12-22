// src/platform/memory_internal.hpp - what the files of xolotl/platform/memory.hpp share: their system headers, and the
// huge-page policy a region asks about.
#pragma once

#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/process.hpp"
#include "xolotl/platform/working_set.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include "xolotl/platform/win.hpp"
#include <dxgi1_4.h>
#include <psapi.h>    // K32EmptyWorkingSet
#include <malloc.h>   // _aligned_malloc, _aligned_free, _heapmin
#else
#include <fcntl.h>
#include <malloc.h>   // malloc_trim
#include <linux/mman.h>   // MAP_HUGE_2MB
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <cstring>
#include "xolotl/log.hpp"
#include "xolotl/platform/system.hpp"

namespace xolotl::platform {

// The memory files' own helpers: their namespace keeps these names apart from the same names in the platform's other files.
namespace memory_detail {

#if !defined(_WIN32)
struct ThpPolicy {
    bool stalls = false;
    bool default_stalls = false;
    uint64_t huge_size = 2ull << 20;
    std::string enabled;   // the kernel's enabled mode, empty when it could not be read
    std::string defrag;    // the kernel's defrag mode, empty when it could not be read
};

// the kernel's transparent-huge-page policy, read once per process (memory_advise.cpp)
const ThpPolicy& thp_policy();

struct ThpAdviceResult {
    uint64_t requested = 0;   // huge-page-aligned request
    uint64_t granted = 0;     // bytes that received MADV_HUGEPAGE (0 when refused or unbudgeted)
    uint64_t ready_huge = 0;  // buddyinfo ready huge bytes observed under stalling defrag
    bool madvise_ok = false;
};

// the huge-page advice on a region, within the budget (memory_advise.cpp)
ThpAdviceResult apply_thp_advice(void* p, uint64_t bytes);
#endif

}  // namespace memory_detail
using namespace memory_detail;

}  // namespace xolotl::platform
