// src/models/deepseek41/file_ahead.hpp - the experts of a prompt's layers that only the file has, read by a few threads into a pinned
// ring while the cards work: the experts a layer asked for first, then those the next layer will probably ask for. A blob keeps its
// file offset's place in a page, so the reads go around the file cache where the file system allows it.
#pragma once

#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace xolotl::models::deepseek41 {

class FileAhead {
public:
    static constexpr uint64_t kPage = 4096;
    static constexpr int kReaders = 8;

    /// `ring` (pinned, `ring_bytes`) stays the caller's; `fd` reads through the file cache when the direct open or a read fails.
    /// With `direct` the ring is memory the CPU must not touch (FileWindow) and only it fills the ring: a read that fails stays failed.
    /// `around_cache` is for Windows, where the cache's pages count as used RAM: false reads through it. Linux always goes around it.
    void open(const std::string& path, int fd, uint8_t* ring, uint64_t ring_bytes,
              std::function<bool(uint64_t off, uint64_t len, uint8_t* page)> direct = nullptr, bool around_cache = false) {
        reader_ = std::move(direct);
        fd_ = fd;
        const uint64_t lead = (kPage - (uint64_t) (uintptr_t) ring % kPage) % kPage;
        ring_ = ring + lead;
        room_ = ring_bytes > lead ? (ring_bytes - lead) / kPage * kPage : 0;
#if defined(__linux__)
        (void) around_cache;
        direct_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#else
        if (around_cache && !reader_) direct_ = platform::open_unbuffered(path);
#endif
        for (int i = 0; i < kReaders; ++i) th_.emplace_back([this] { run(); });
    }
    bool is_open() const { return !th_.empty(); }
    /// Bytes read so far, and for how long there was something to read.
    struct Work { uint64_t bytes = 0; double busy_ms = 0; };
    Work work() const {
        std::lock_guard<std::mutex> g(mu_);
        return work_;
    }
    ~FileAhead() {
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : th_) t.join();
        platform::close_fd(direct_);
    }

    /// Queues the read of blob `id`; `asked`: a layer waits for it, so it goes before the guesses. False: the ring has no room yet.
    bool request(int64_t id, uint64_t off, uint64_t bytes, bool asked) {
        const uint64_t len = (off % kPage + bytes + kPage - 1) / kPage * kPage;
        {
            std::lock_guard<std::mutex> g(mu_);
            uint64_t at = head_;
            if (at % room_ + len > room_) at += room_ - at % room_;   // a blob does not wrap
            if (len > room_ || at + len > tail() + room_) return false;
            items_.push_back({id, off, bytes, at, ring_ + at % room_, kQueued, false});
            by_id_[id] = &items_.back();
            head_ = at + len;
            (asked ? asked_ : guessed_).push_back(&items_.back());
        }
        cv_.notify_one();
        return true;
    }
    bool has(int64_t id) const {
        std::lock_guard<std::mutex> g(mu_);
        return by_id_.count(id) != 0;
    }
    /// Where blob `id` lies in the order the ring frees its room: the order to use the blobs in.
    uint64_t place(int64_t id) const {
        std::lock_guard<std::mutex> g(mu_);
        return by_id_.at(id)->at;
    }
    /// A guess came true: its read goes before the other guesses.
    void ask(int64_t id) {
        std::lock_guard<std::mutex> g(mu_);
        Item* const it = by_id_.at(id);
        const auto q = std::find(guessed_.begin(), guessed_.end(), it);
        if (q == guessed_.end()) return;
        guessed_.erase(q);
        asked_.push_back(it);
    }
    /// Blob `id` once it is read; null when the read failed.
    const uint8_t* wait(int64_t id) {
        std::unique_lock<std::mutex> lk(mu_);
        Item* const it = by_id_.at(id);
        done_cv_.wait(lk, [&] { return it->state >= kRead; });
        return it->state == kRead ? it->page + it->off % kPage : nullptr;
    }
    /// Nothing reads blob `id` any more. One that is not read yet is dropped, or its room kept until its read ends.
    void release(int64_t id) {
        std::lock_guard<std::mutex> g(mu_);
        const auto f = by_id_.find(id);
        if (f == by_id_.end()) return;
        drop(f->second);
        by_id_.erase(f);
        trim();
    }
    /// Waits until a dropped blob's read under way ends, which gives its room back. False: there is none.
    bool wait_dropped() {
        std::unique_lock<std::mutex> lk(mu_);
        const auto reading = [&] { return std::count_if(items_.begin(), items_.end(), [](const Item& it) { return it.released && it.state < kRead; }); };
        const auto n = reading();
        if (n == 0) return false;
        done_cv_.wait(lk, [&] { return reading() < n; });
        return true;
    }
    /// Drops everything and waits for the reads under way.
    void clear() {
        std::unique_lock<std::mutex> lk(mu_);
        for (auto& [id, it] : by_id_) drop(it);
        by_id_.clear();
        done_cv_.wait(lk, [&] { return busy_ == 0; });
        trim();
    }

private:
    enum State { kQueued, kReading, kRead, kFailed };
    struct Item {
        int64_t id;
        uint64_t off, bytes;
        uint64_t at;     ///< place in the endless ring
        uint8_t* page;   ///< where the page of `off` goes
        int state;
        bool released;
    };
    uint64_t tail() const { return items_.empty() ? head_ : items_.front().at; }
    static uint64_t pages(const Item& it) { return (it.off % kPage + it.bytes + kPage - 1) / kPage * kPage; }
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void drop(Item* it) {
        it->released = true;
        if (it->state != kQueued) return;
        for (auto* q : {&asked_, &guessed_}) {
            const auto p = std::find(q->begin(), q->end(), it);
            if (p != q->end()) q->erase(p);
        }
        it->state = kFailed;
    }
    void trim() {
        while (!items_.empty() && items_.front().released && items_.front().state >= kRead) items_.pop_front();
    }
    bool read(uint64_t off, uint64_t bytes, uint8_t* page) const {
        const uint64_t skip = off % kPage;
        if (reader_) return reader_(off - skip, (skip + bytes + kPage - 1) / kPage * kPage, page);
        if (direct_ >= 0) {
            const uint64_t len = (skip + bytes + kPage - 1) / kPage * kPage;
            uint64_t got = 0;
            while (got < skip + bytes) {   // the file's last page may be short
                const int64_t n = platform::pread(direct_, page + got, (size_t) (len - got), off - skip + got);
                if (n <= 0 || (n % (int64_t) kPage && got + (uint64_t) n < skip + bytes)) break;
                got += (uint64_t) n;
            }
            if (got >= skip + bytes) return true;
        }
        return platform::pread_all(fd_, page + skip, (size_t) bytes, off);
    }
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || !asked_.empty() || !guessed_.empty(); });
            if (quit_) return;
            std::deque<Item*>& q = asked_.empty() ? guessed_ : asked_;
            Item* const it = q.front();   // a deque's items stay where they are while others come and go at its ends
            q.pop_front();
            it->state = kReading;
            if (busy_++ == 0) since_ = now_ms();
            lk.unlock();
            const bool ok = read(it->off, it->bytes, it->page);
            lk.lock();
            if (--busy_ == 0) work_.busy_ms += now_ms() - since_;
                work_.bytes += pages(*it);
            it->state = ok ? kRead : kFailed;
            if (it->released) trim();
            done_cv_.notify_all();
        }
    }

    Work work_;
    double since_ = 0;
    std::function<bool(uint64_t, uint64_t, uint8_t*)> reader_;
    int fd_ = -1, direct_ = -1;
    uint8_t* ring_ = nullptr;
    uint64_t room_ = 0, head_ = 0;
    std::vector<std::thread> th_;
    mutable std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Item> items_;   // in ring order
    std::unordered_map<int64_t, Item*> by_id_;
    std::deque<Item*> asked_, guessed_;
    int busy_ = 0;
    bool quit_ = false;
};

}  // namespace xolotl::models::deepseek41
