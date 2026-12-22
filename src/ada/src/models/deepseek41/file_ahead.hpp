// src/models/deepseek41/file_ahead.hpp - a prompt layer's file experts, read side by side into the pinned ring while the card runs
// the experts that are in memory. One batch at a time: its blobs lie one behind the other in the ring, each at its file offset's
// place in a page, so the reads go around the file cache where the file system allows it.
#pragma once

#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace xolotl::models::deepseek41 {

class FileAhead {
public:
    struct Blob {
        uint64_t off = 0, bytes = 0;
    };
    static constexpr uint64_t kPage = 4096;
    static constexpr int kReaders = 8;

    /// `ring` (pinned, `ring_bytes`) stays the caller's; `fd` reads through the file cache when the direct open or a read fails.
    void open(const std::string& path, int fd, uint8_t* ring, uint64_t ring_bytes) {
        fd_ = fd;
        const uint64_t lead = (kPage - (uint64_t) (uintptr_t) ring % kPage) % kPage;
        ring_ = ring + lead;
        room_ = ring_bytes > lead ? ring_bytes - lead : 0;
#if defined(__linux__)
        direct_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#else
        (void) path;
#endif
        for (int i = 0; i < kReaders; ++i) th_.emplace_back([this] { run(); });
    }
    bool is_open() const { return !th_.empty(); }
    ~FileAhead() {
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
            next_ = batch_.size();
        }
        cv_.notify_all();
        for (std::thread& t : th_) t.join();
#if defined(__linux__)
        if (direct_ >= 0) ::close(direct_);
#endif
    }

    /// Starts the reads of blobs[from..] as far as the ring takes them; the end of the batch (`from`: the ring does not take one).
    /// Nothing may still read the last batch's places.
    size_t start(const std::vector<Blob>& blobs, size_t from) {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return busy_ == 0 && next_ >= batch_.size(); });
        batch_.clear();
        first_ = from;
        uint64_t at = 0;
        size_t i = from;
        for (; i < blobs.size(); ++i) {
            const uint64_t skip = blobs[i].off % kPage, len = (skip + blobs[i].bytes + kPage - 1) / kPage * kPage;
            if (at + len > room_) break;
            batch_.push_back({blobs[i].off, blobs[i].bytes, ring_ + at, 0});
            at += len;
        }
        next_ = 0;
        lk.unlock();
        cv_.notify_all();
        return i;
    }
    /// Blob `i` of the running batch once it is read; null when the read failed.
    const uint8_t* wait(size_t i) {
        std::unique_lock<std::mutex> lk(mu_);
        Read& r = batch_[i - first_];
        done_cv_.wait(lk, [&] { return r.state != 0; });
        return r.state > 0 ? r.page + r.off % kPage : nullptr;
    }

private:
    struct Read {
        uint64_t off, bytes;
        uint8_t* page;   ///< where the page of `off` goes
        int state;       ///< 0 not read, 1 read, -1 failed
    };
    bool read(const Read& r) const {
        const uint64_t skip = r.off % kPage;
#if defined(__linux__)
        if (direct_ >= 0) {
            const uint64_t len = (skip + r.bytes + kPage - 1) / kPage * kPage;
            uint64_t got = 0;
            while (got < skip + r.bytes) {   // the file's last page may be short
                const ssize_t n = ::pread(direct_, r.page + got, (size_t) (len - got), (off_t) (r.off - skip + got));
                if (n <= 0 || (n % (ssize_t) kPage && got + (uint64_t) n < skip + r.bytes)) break;
                got += (uint64_t) n;
            }
            if (got >= skip + r.bytes) return true;
        }
#endif
        return platform::pread_all(fd_, r.page + skip, (size_t) r.bytes, r.off);
    }
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || next_ < batch_.size(); });
            if (quit_) return;
            Read& r = batch_[next_++];
            const Read copy = r;
            ++busy_;
            lk.unlock();
            const bool ok = read(copy);
            lk.lock();
            --busy_;
            r.state = ok ? 1 : -1;
            done_cv_.notify_all();
        }
    }

    int fd_ = -1, direct_ = -1;
    uint8_t* ring_ = nullptr;
    uint64_t room_ = 0;
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<Read> batch_;
    size_t first_ = 0, next_ = 0;
    int busy_ = 0;
    bool quit_ = false;
};

}  // namespace xolotl::models::deepseek41
