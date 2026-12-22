// include/xolotl/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. Linux reads it with O_DIRECT via io_uring when available (falling back to a pread thread
// pool if io_uring is unavailable), so many reads stay in flight in a single submission without holding pages in
// the OS file cache. Windows reads the same file with overlapped reads completed through an I/O completion port,
// with FILE_FLAG_NO_BUFFERING unless `open` is told the file is mapped elsewhere; the queue of reads is the same
// either way.
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstdint>
#include <string>

namespace xolotl::platform {

struct ReadRequest {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

struct Completion {
    uint64_t tag = 0;      ///< the caller's tag from `submit`
    uint32_t bytes = 0;    ///< bytes transferred (short only at end of file)
    bool ok = false;
    uint32_t os_error = 0; ///< why a read failed: a Windows system error code or a POSIX errno; 0 when `ok`
};

/// "error N: the system's text for it", for a `Completion::os_error` (or any code of the same kind).
std::string os_error_text(uint32_t code);

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. On Linux, if the file system rejects
    /// `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs` mounts), `open` falls back to
    /// buffered reads and `bypasses_cache()` returns false.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. Windows then reads it
    /// through the file cache too, because NTFS runs the unbuffered reads of a file that has a mapped view or cached
    /// reads one at a time; Linux still prefers `O_DIRECT` when the file system supports it. The alignment contract
    /// does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false);
    /// One more file under the same queue: a read at kSecond + its offset goes to it (Linux; after `open`).
    static constexpr uint64_t kSecond = 1ull << 62;
    bool open_second(const std::string& path, uint64_t& bytes, std::string& err);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache. False for `mapped_elsewhere` on Windows, or when Linux
    /// fell back to buffered reads after `O_DIRECT` returned `EINVAL`.
    bool bypasses_cache() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue a batch of reads in one submission; returns how many leading requests were accepted (all `count` on
    /// success; on failure sets `err` and leaves the remaining requests unqueued). Every accepted request produces
    /// exactly one completion.
    size_t submit_batch(const ReadRequest* reqs, size_t count, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace xolotl::platform
