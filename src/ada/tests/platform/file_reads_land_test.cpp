// tests/platform/file_reads_land_test.cpp - experts read from the file land whole (no GPU): through the file cache and around it, off
// the page boundaries, longer than one read, and up to the file's short last page.
#include "models/deepseek41/file_ahead.hpp"
#include "xolotl/core/file_reads.hpp"
#include "xolotl/platform/mapped_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

using xolotl::core::FileReads;
using xolotl::models::deepseek41::FileAhead;
namespace platform = xolotl::platform;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

int main() {
    namespace fs = std::filesystem;
    constexpr uint64_t mib = 1ull << 20;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path file = fs::temp_directory_path() / ("xolotl-file-reads-" + std::to_string((long long) now) + ".bin");
    std::vector<uint8_t> want((size_t) (40 * mib + 1536));
    uint32_t x = 1;
    for (size_t i = 0; i + 4 <= want.size(); i += 4) {
        x = x * 1664525u + 1013904223u;
        std::memcpy(&want[i], &x, 4);
    }
    std::ofstream(file, std::ios::binary).write((const char*) want.data(), (std::streamsize) want.size());

    struct At { uint64_t off, bytes; };
    std::vector<At> blobs = {{512, 6 * mib + 512}, {6 * mib + 1024, 18 * mib + 1536}, {24 * mib + 2560, 8 * mib}, {33 * mib, 3 * 4096}};
    blobs.push_back({34 * mib + 512, want.size() - (34 * mib + 512)});   // up to the end of the file
    const std::string path = file.string();
    std::string err;
    {
        std::optional<platform::MappedFile> view = platform::MappedFile::open_ro(path, &err);   // the tier maps its pack too
        const int fd = platform::open_fd_utf8(path);
        check(view && fd >= 0, "the file opens");
        for (const bool cached : {true, false}) {
            FileReads reads;
            check(reads.open(path, fd, err, /*mapped_elsewhere=*/cached), "the reader opens");
            for (const size_t lead : {0, 64}) {   // places on a page boundary and off one
                std::vector<uint8_t> got(want.size() + 2 * 4096);
                uint8_t* const at = got.data() + (4096 - (uintptr_t) got.data() % 4096) % 4096 + lead;
                std::vector<FileReads::Blob> to;
                for (const At& b : blobs) to.push_back({b.off, b.bytes, at + b.off});
                reads.start(to);
                check(reads.wait(err), "the experts are read");
                for (const At& b : blobs) check(!std::memcmp(at + b.off, want.data() + b.off, (size_t) b.bytes), "an expert lands whole");
            }
        }
        for (const bool around : {false, true}) {
            std::vector<uint8_t> ring(want.size() + (blobs.size() + 1) * 2 * 4096);
            FileAhead ahead;
            ahead.open(path, fd, ring.data(), ring.size(), nullptr, around);
            for (size_t i = 0; i < blobs.size(); ++i) check(ahead.request((int64_t) i, blobs[i].off, blobs[i].bytes, true), "the ring takes them");
            for (size_t i = 0; i < blobs.size(); ++i) {
                const uint8_t* const at = ahead.wait((int64_t) i);
                check(at && !std::memcmp(at, want.data() + blobs[i].off, (size_t) blobs[i].bytes), "a prompt's expert is read whole");
                ahead.release((int64_t) i);
            }
        }
        platform::close_fd(fd);
    }
    std::error_code ec;
    fs::remove(file, ec);
    std::puts("file_reads_land_test: ok");
}
