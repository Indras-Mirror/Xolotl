// tests/platform/plan_memory_test.cpp - the free RAM a plan sizes itself against (no GPU): disk metadata the kernel gives
// back slowly is not counted, free pages always are, and a cgroup limit still lowers the result.
#include "xolotl/core/tier_policy.hpp"
#include "xolotl/platform/memory.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace xolotl::platform;

static int failed = 0;
#define CHECK(x) ((x) ? (void) 0 : (++failed, (void) std::printf("FAIL line %d: %s\n", __LINE__, #x)))

int main() {
    namespace fs = std::filesystem;
    constexpr uint64_t mib = 1ull << 20;
    const fs::path dir = fs::temp_directory_path() / ("xolotl-plan-memory-" + std::to_string((unsigned long long) fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directories(dir / "cg" / "unit");
    const std::string info = (dir / "meminfo").string(), self = (dir / "self").string(), root = (dir / "cg").string();
    auto plan = [&](uint64_t free, uint64_t avail, uint64_t buffers, uint64_t slab, bool limited = false) {
        std::ofstream(info) << "MemFree: " << free * 1024 << " kB\nMemAvailable: " << avail * 1024 << " kB\nBuffers: " << buffers * 1024
                            << " kB\nSReclaimable: " << slab * 1024 << " kB\n";
        std::ofstream(self) << (limited ? "0::/unit\n" : "");
        HostMemory m;
        CHECK(host_available_memory(m, info, self, root));
        CHECK(m.pinnable == m.available);   // no CMA pageblocks here
        return m.available / mib;
    };
    CHECK(plan(93400, 102796, 300, 600) == 102796);            // a usual desktop: as MemAvailable says
    CHECK(plan(93400, 102796, 4288, 4042) == 95490);           // after a walk over 2.4 million files: all but 1 GiB of it left out
    CHECK(plan(100000, 102796, 4288, 4042) == 100000);         // never below the free pages
    CHECK(plan(500, 2000, 4000, 4000) == 500);
    std::ofstream(dir / "cg" / "unit" / "memory.max") << (90000 * mib);
    std::ofstream(dir / "cg" / "unit" / "memory.current") << (2000 * mib);
    std::ofstream(dir / "cg" / "unit" / "memory.stat") << "inactive_file 0\nfile_dirty 0\nfile_writeback 0\n";
    CHECK(plan(93400, 102796, 4288, 4042, true) == 88000);     // the cgroup's room is the tighter one
    // room for another program on the card: what it took is not kept free a second time
    using xolotl::core::policy::floor_beside_others;
    CHECK(floor_beside_others(6144, 600, 600, 512) == 6144);
    CHECK(floor_beside_others(6144, 600, 3000, 512) == 3744);
    CHECK(floor_beside_others(6144, 600, 7341, 512) == 512);      // it took more than its room: some spare stays
    CHECK(floor_beside_others(6144, 600, 100, 512) == 6144);      // another one closed
    CHECK(floor_beside_others(300, 600, 3000, 512) == 300 && floor_beside_others(0, 600, 3000, 512) == 0);
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("%s\n", failed ? "plan memory: FAILED" : "plan memory: OK");
    return failed != 0;
}
