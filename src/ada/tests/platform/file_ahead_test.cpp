// tests/platform/file_ahead_test.cpp - a wrong guess whose read is under way keeps its room in the ring: the next blob waits for it.
#include "models/deepseek41/file_ahead.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

using xolotl::models::deepseek41::FileAhead;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

int main() {
    constexpr uint64_t P = FileAhead::kPage;
    alignas(4096) static uint8_t ring[4 * P];
    std::atomic<bool> go{false};
    std::atomic<int> started{0};
    FileAhead f;
    f.open("", -1, ring, sizeof ring, [&](uint64_t, uint64_t, uint8_t*) {
        ++started;
        while (!go) std::this_thread::yield();
        return true;
    });
    check(!f.wait_dropped(), "an empty ring has nothing to wait for");
    for (int i = 0; i < 4; ++i) check(f.request(i, (uint64_t) i * P, P, false), "four guesses fill the ring");
    while (started < 4) std::this_thread::yield();
    check(!f.wait_dropped(), "guesses nobody dropped are not waited for");
    for (int i = 0; i < 4; ++i) f.release(i);
    check(!f.request(9, 9 * P, P, true), "their reads still hold the room");
    std::thread later([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        go = true;
    });
    while (!f.request(9, 9 * P, P, true)) check(f.wait_dropped(), "the room comes back when the reads end");
    check(f.wait(9) != nullptr, "the blob is read");
    later.join();
    std::puts("file_ahead_test: ok");
}
