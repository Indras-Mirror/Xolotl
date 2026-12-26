// tests/platform/ram_guard_test.cpp - the serving RAM guard's rules (header only, no GPU): where its line stands below
// the reserve, which requests wait for RAM, and when low RAM counts as over. The numbers are issue #250's.
#include "xolotl/platform/memory.hpp"

#include <cstdio>

using namespace xolotl::platform;

static int failed = 0;
#define CHECK(x) ((x) ? (void) 0 : (++failed, (void) std::printf("FAIL line %d: %s\n", __LINE__, #x)))

int main() {
    constexpr uint64_t gib = 1ull << 30, mib = 1ull << 20;
    const MemoryStalls none{};                                   // Windows: no stall reading
    // the line: small reserves keep it, larger ones give a quarter of what is above 2 GiB, 4 GiB at most
    CHECK(ram_guard_line(0) == 0);
    CHECK(ram_guard_line(1 * gib) == 1 * gib);
    CHECK(ram_guard_line(2 * gib) == 2 * gib);
    CHECK(ram_guard_line(12 * gib) == 9 * gib + 512 * mib);
    CHECK(ram_guard_line(16 * gib) == 12 * gib + 512 * mib);
    CHECK(ram_guard_line(20 * gib) == 16 * gib);
    CHECK(ram_guard_line(64 * gib) == 60 * gib);
    for (uint64_t r = 0; r < 64 * gib; r += 256 * mib) CHECK(ram_guard_line(r) <= ram_guard_line(r + 256 * mib));
    // 18.0 GiB free with a 20 GiB reserve, 14.0 with 16: no trouble, however long it lasts
    CHECK(ram_level(18 * gib, ram_guard_line(20 * gib), kRamHardFloor, none, 60000) == RamLevel::Ok);
    CHECK(ram_level(14 * gib, ram_guard_line(16 * gib), kRamHardFloor, none, 60000) == RamLevel::Ok);
    // below the line it is as before: low, critical once it lasts, critical at once under the hard floor
    CHECK(ram_level(10 * gib, ram_guard_line(16 * gib), kRamHardFloor, none, 0) == RamLevel::Low);
    CHECK(ram_level(10 * gib, ram_guard_line(16 * gib), kRamHardFloor, none, kRamSustainedMs) == RamLevel::Critical);
    CHECK(ram_level(512 * mib, ram_guard_line(16 * gib), kRamHardFloor, none, 0) == RamLevel::Critical);
    // a small prompt starts while half the line is free; a long one waits, and so does a small one when RAM is short
    const uint64_t line = ram_guard_line(16 * gib);
    CHECK(ram_small_request(261, 10 * gib, line));
    CHECK(ram_small_request(kRamSmallTokens, 10 * gib, line));
    CHECK(!ram_small_request(kRamSmallTokens + 1, 10 * gib, line));
    CHECK(!ram_small_request(261, 6 * gib, line));
    CHECK(!ram_small_request(261, 1900 * mib, 2 * gib));        // the default reserve: a GiB above the hard floor is not free
    // low RAM is over once it is clearly above the line, not at the first reading that crosses it
    CHECK(!ram_low_over(line + 100 * mib, line));
    CHECK(ram_low_over(line + gib, line));
    CHECK(!ram_low_over(2 * gib + 100 * mib, 2 * gib));
    CHECK(ram_low_over(2 * gib + 256 * mib, 2 * gib));
    CHECK(ram_low_over(0, line));
    std::printf("%s\n", failed ? "ram guard: FAILED" : "ram guard: OK");
    return failed != 0;
}
