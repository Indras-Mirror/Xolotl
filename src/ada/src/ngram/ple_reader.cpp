// src/ngram/ple_reader.cpp - see include/xolotl/ngram/ple_reader.hpp.
#include "xolotl/ngram/ple_reader.hpp"

#include "xolotl/core/spin_wait.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace xolotl::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
constexpr double COLLECT_SPIN_US = 2000;   // how long `collect` spins before it sleeps on the condition variable

/// Eight-way LRU. Each set keeps the most recent tag first. Slots never move.
struct RowCache {
    struct Entry { uint32_t row = EMPTY, slot = 0; };
    static constexpr size_t block_rows = 4096;
    std::vector<Entry> index;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    size_t width = 0;

    uint64_t sets = 0;
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t rb = ROW_BYTES) {
        sets = rows / WAYS;
        used = 0;
        const size_t capacity = sets * WAYS;
        width = rb;
        index = std::vector<Entry>(capacity);
        blocks = decltype(blocks)((capacity + block_rows - 1) / block_rows);
    }
    uint8_t* address(uint32_t slot) {
        return blocks[slot / block_rows].get() + (slot % block_rows) * width;
    }
    // Only the index is eager. Allocate packed blocks as new slots fill, not one block per hash bucket.
    // A miss already has the bytes in the caller's buffer, so a failed allocation can skip caching.
    // All lookups and insertions hold the reader mutex.
    uint8_t* touch(uint32_t row, const uint8_t* src) {
        if (!sets) return nullptr;
        const uint64_t x = row * 0x9E3779B97F4A7C15ull;
        const size_t set = (x ^ (x >> 29)) % sets;
        Entry* first = index.data() + set * WAYS;
        size_t i = 0;
        while (i < WAYS && first[i].row != row && first[i].row != EMPTY) ++i;
        const bool hit = i < WAYS && first[i].row == row;
        if (i == WAYS) --i;
        uint32_t slot = first[i].slot;
        if (!hit) {
            if (!src) return nullptr;
            if (first[i].row == EMPTY) {
                slot = uint32_t(used);
                const size_t b = slot / block_rows;
                if (!blocks[b]) {
                    const size_t count = std::min(block_rows, index.size() - b * block_rows);
                    blocks[b].reset(new(std::nothrow) uint8_t[count * width]);
                    if (!blocks[b]) return nullptr;
                }
                ++used;
            }
            std::memcpy(address(slot), src, width);
        }
        for (; i; --i) first[i] = first[i - 1];
        first[0] = {row, slot};
        return address(slot);
    }
    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) { touch(row, bytes); }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row's bytes inside the page
    uint8_t* dst;
    uint32_t bytes;        // the whole row, or its part on this page when the row straddles two pages
};

struct UseList {
    Use first{};
    bool has_first = false;
    std::vector<Use> extra;

    bool empty() const { return !has_first; }
    size_t size() const { return (has_first ? 1u : 0u) + extra.size(); }
    void clear() {
        has_first = false;
        extra.clear();
    }
    void reserve(size_t n) {
        if (n > 1) extra.reserve(n - 1);
    }
    void push_back(const Use& u) {
        if (!has_first) {
            first = u;
            has_first = true;
        } else {
            extra.push_back(u);
        }
    }
    const Use& operator[](size_t i) const { return i == 0 ? first : extra[i - 1]; }
};

template <class T, size_t N>
struct SmallPod {
    T fixed[N];
    std::vector<T> heap;
    size_t count = 0;
    bool on_heap = false;

    T* data() { return on_heap ? heap.data() : fixed; }
    const T* data() const { return on_heap ? heap.data() : fixed; }
    size_t size() const { return on_heap ? heap.size() : count; }
    bool empty() const { return size() == 0; }
    T* begin() { return data(); }
    T* end() { return data() + size(); }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size(); }
    T& operator[](size_t i) { return data()[i]; }
    const T& operator[](size_t i) const { return data()[i]; }
    void spill(size_t cap) {
        const size_t n = std::min(count, N);
        heap.reserve(std::max(cap, n));
        for (size_t i = 0; i < n; ++i) heap.push_back(fixed[i]);
        on_heap = true;
    }
    void reserve(size_t cap) {
        if (on_heap) heap.reserve(cap);
        else if (cap > N) spill(cap);
    }
    void resize(size_t n) {
        if (on_heap) {
            heap.resize(n);
        } else if (n <= N) {
            count = n;
        } else {
            spill(n);
            heap.resize(n);
        }
    }
    void push_back(const T& v) {
        if (!on_heap && count < N) {
            fixed[count++] = v;
        } else {
            if (!on_heap) spill(std::max<size_t>(N * 2, count + 1));
            heap.push_back(v);
        }
    }
};

struct Job {
    uint64_t offset = 0;   // aligned file offset of one page
    uint32_t ticket = 0;
    UseList uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    std::vector<std::pair<uint32_t, uint8_t*>> split;  // rows read in two parts: cached from `dst` on collect
};

}  // namespace

// THREADING. One worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (the per-read call
// cost stays off the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe), and `done_gen`. The worker holds `mu` only for bookkeeping: it moves queued
// jobs into slots under it and submits them without it, so an `issue` or `collect` never waits out the submissions.
// A slot taken from `free_slots` belongs to the worker until it returns it there.
struct PleReader::Impl {
    DirectFile file;
    const uint8_t* mapped_data = nullptr;   // RAM mode: the table, which the opener keeps in memory
    bool ram_mode = false;
    uint64_t table_offset = 0;
    uint64_t split_row = UINT64_MAX, table2_offset = 0;   // open_rest: rows from split_row on are in the second file
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of one page
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::atomic<uint64_t> done_gen{0};    // bumped with every cv_done signal, for collectors that spin
    std::thread worker;
    struct Sent {
        uint32_t slot;
        bool ok;
        double submit_us;
    };
    std::vector<Sent> sending;            // the worker's batch of slots being submitted
    std::vector<platform::ReadRequest> batch_reqs;
    std::vector<size_t> batch_idx;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * PAGE; }
    /// Tells collectors that a ticket may have completed or the reader failed (`mu` held or not).
    void signal_done() {
        done_gen.fetch_add(1, std::memory_order_release);
        cv_done.notify_all();
    }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    /// Moves queued jobs into free slots and submits them, holding `lk` (on `mu`) only to take the slots and to
    /// account for the outcome. After a read that cannot go out the reader fails and takes no more work; a
    /// keep-alive read that cannot go out only turns the keep-alive off.
    void submit_queued(std::unique_lock<std::mutex>& lk) {
        sending.clear();
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            sending.push_back(Sent{s, false, 0.0});
        }
        if (sending.empty()) return;
        lk.unlock();
        std::string serr;
        bool row_failed = false;
        batch_reqs.clear();
        batch_idx.clear();
        for (size_t i = 0; i < sending.size(); ++i) {
            const Job& j = inflight[sending[i].slot];
            if (!j.keepalive) {
                batch_reqs.push_back(platform::ReadRequest{j.offset, slot_buf(sending[i].slot), PAGE, sending[i].slot});
                batch_idx.push_back(i);
            }
        }
        if (!batch_reqs.empty()) {
            const double t0 = now_us();
            const size_t ok_n = file.submit_batch(batch_reqs.data(), batch_reqs.size(), serr);
            const double dt = now_us() - t0;
            for (size_t i = 0; i < ok_n; ++i) {
                Sent& x = sending[batch_idx[i]];
                inflight[x.slot].issued_us = t0;
                x.ok = true;
                x.submit_us = (i == 0) ? dt : 0.0;
            }
            if (ok_n < batch_reqs.size()) row_failed = true;
        }
        if (!row_failed) {
            for (Sent& x : sending) {
                Job& j = inflight[x.slot];
                if (!j.keepalive) continue;
                j.issued_us = now_us();
                std::string kerr;
                x.ok = file.submit(j.offset, slot_buf(x.slot), PAGE, x.slot, kerr);
                x.submit_us = now_us() - j.issued_us;
            }
        }
        lk.lock();
        for (const Sent& x : sending) {
            Job& j = inflight[x.slot];
            if (x.ok) {
                last_read_us = std::max(last_read_us, j.issued_us);
                if (!j.keepalive) {                // a keep-alive read counts when it completes (`finish`)
                    stats.submit_us += x.submit_us;
                    ++stats.reads;
                }
                continue;
            }
            if (j.keepalive) {                     // no more of them: the SSD may sleep as before
                keep_us = 0;
                j.keepalive = false;
            } else {
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            }
            free_slots.push_back(x.slot);
        }
        sending.clear();
        if (row_failed) {
            if (error.empty()) error = serr.empty() ? "PleReader: submit failed" : serr;
            cancel_queued();
            signal_done();
        }
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + std::min(n_rows, split_row) * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed at offset " + std::to_string(j.offset) + " (" +
                    platform::os_error_text(c.os_error) + ")";
            cancel_queued();
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (size_t ui = 0; ui < j.uses.size(); ++ui) {
            const Use& u = j.uses[ui];
            if (u.in_page + u.bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                j.uses.clear();
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                return false;
            }
        }
        for (size_t ui = 0; ui < j.uses.size(); ++ui) {
            const Use& u = j.uses[ui];
            std::memcpy(u.dst, buf + u.in_page, u.bytes);
            if (u.bytes == row_bytes) cache.insert(u.row, buf + u.in_page);
        }
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        j.uses.clear();
        free_slots.push_back(s);
        return true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty()) submit_queued(lk);
            if (!delayed.empty()) {
                if (!release_delayed() && error.empty()) error = "PleReader: read failed";
                signal_done();
            }
            if (!error.empty()) {
                signal_done();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { signal_done(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            int timeout = -1;
            double nap_us = 0.0;
            if (!delayed.empty()) {
                const double now = now_us();
                double earliest = delay_us;
                for (const Completion& c : delayed) {
                    const double rem = delay_us - (now - inflight[(uint32_t) c.tag].issued_us);
                    if (rem < earliest) earliest = rem;
                }
                if (earliest <= 0.0) timeout = 0;
                else if (earliest >= 1000.0) timeout = (int) std::min<double>(earliest / 1000.0, 1000.0);
                else { timeout = 0; nap_us = earliest; }
            }
            lk.unlock();
            Completion got[256];
            const int n = file.wait(got, 256, timeout);
            if (n == 0 && nap_us > 0.0)
                std::this_thread::sleep_for(std::chrono::microseconds(std::max<int64_t>(50, (int64_t) nap_us)));
            lk.lock();
            if (n < 0 || (timeout < 0 && n == 0)) {
                if (error.empty()) error = "PleReader: I/O wait ended with reads in flight";
                cancel_queued();
                for (uint32_t s = 0; s < max_inflight; ++s) {
                    Job& j = inflight[s];
                    if (!j.uses.empty()) {
                        auto it = tickets.find(j.ticket);
                        if (it != tickets.end()) it->second.pending = 0;
                        j.uses.clear();
                    }
                    j.keepalive = false;
                }
                delayed.clear();
                free_slots.clear();
                for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
                signal_done();
                continue;
            }
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            signal_done();
        }
    }

};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (cache_rows > UINT32_MAX) { err = "PleReader: too many cache slots"; return false; }
    // the table is a section of the model file, which the expert source maps and the loaders read
    if (!impl_->file.open(path, err, 0, /*mapped_elsewhere=*/true)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    try {
        impl_->cache.init(cache_rows, row_bytes);
    } catch (const std::bad_alloc&) {
        err = "PleReader: cannot allocate row cache index";
        close();
        return false;
    }
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    {
        try {
            impl_->worker = std::thread([this] { impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

bool PleReader::open_rest(const std::string& path, uint64_t table_offset, uint64_t n_rows, std::string& err) {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    uint64_t fsize = 0;
    if (m.ram_mode || !m.file.open_second(path, fsize, err)) return false;
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) m.row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        return false;
    }
    m.split_row = m.n_rows;
    m.table2_offset = table_offset;
    m.n_rows += n_rows;
    return true;
}

bool PleReader::open_ram(const uint8_t* rows, uint64_t n_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (n_rows > UINT64_MAX / (uint64_t) row_bytes) { err = "PleReader: the table's size does not fit 64 bits"; return false; }
    if (rows == nullptr && n_rows > 0) { err = "PleReader: no table in memory"; return false; }
    Impl& m = *impl_;
    m.mapped_data = rows;
    m.n_rows = n_rows;
    m.row_bytes = row_bytes;
    m.ram_mode = true;
    m.error.clear();
    reset_stats();
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    m.split_row = UINT64_MAX;
    m.mapped_data = nullptr;
    m.ram_mode = false;
    m.n_rows = 0;
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.max_inflight = 0;   // a later open that fails before its reads are set up has none to drain
    m.cache.init(0);
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }
uint64_t PleReader::ram_bytes() const { return impl_->ram_mode ? impl_->n_rows * (uint64_t) impl_->row_bytes : 0; }

void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count) {
    if (base == nullptr || rows == nullptr || row_bytes == 0 || count == 0) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= n_rows) continue;
        addrs[m] = base + (uint64_t) rows[i] * row_bytes;
        sizes[m] = row_bytes;
        if (++m == kBatch) {
            platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) platform::advise_willneed(addrs, sizes, m);
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    if (m.ram_mode) {
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            if (rows[i] >= m.n_rows) std::memset(dst, 0, rb);
            else std::memcpy(dst, m.mapped_data + (uint64_t) rows[i] * rb, rb);
        }
        std::lock_guard<std::mutex> lk(m.mu);
        const uint32_t id = m.next_ticket++;
        if (m.next_ticket == 0) m.next_ticket = 1;
        m.stats.requests += n;
        m.tickets[id].pending = 0;
        return Ticket{id};
    }
    // A row the cache misses, by the page it starts on.
    struct Miss {
        uint64_t first;
        uint32_t in_page;
        uint32_t row;
        uint8_t* dst;
    };
    SmallPod<Miss, 256> miss;
    std::unique_lock<std::mutex> lk(m.mu);
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = rows[i] < m.split_row ? m.table_offset + (uint64_t) rows[i] * rb
                                                  : DirectFile::kSecond + m.table2_offset + (rows[i] - m.split_row) * rb;
        const uint64_t first = at / PAGE * PAGE;
        miss.push_back(Miss{first, (uint32_t) (at - first), rows[i], dst});
    }
    if (miss.empty()) {
        m.tickets[id].pending = 0;
        lk.unlock();
        if (rearm) m.cv_work.notify_one();   // the keep-alive had lapsed: start it again
        return Ticket{id};
    }
    // the ticket is known before its reads are planned; it completes once every page it counts is read
    m.tickets[id].pending = 1;
    lk.unlock();
    // Expand every missed row into its 1 (or 2, when straddling a 4 KiB boundary) page slices, then sort and group
    // by page offset so any second page of a straddling row coalesces with rows starting on that same page.
    struct Part {
        uint64_t page;
        Use use;
    };
    SmallPod<Part, 320> parts;
    parts.reserve(miss.size() + miss.size() / 16 + 1);
    std::vector<std::pair<uint32_t, uint8_t*>> split;
    for (const Miss& x : miss) {
        const uint32_t head_bytes = std::min(rb, PAGE - x.in_page);
        parts.push_back(Part{x.first, Use{x.row, x.in_page, x.dst, head_bytes}});
        if (head_bytes < rb) {
            parts.push_back(Part{x.first + PAGE, Use{x.row, 0, x.dst + head_bytes, rb - head_bytes}});
            split.emplace_back(x.row, x.dst);
        }
    }
    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.page < b.page; });
    SmallPod<uint32_t, 321> start;        // the first entry of `parts` for each unique page, then the end
    start.reserve(parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i)
        if (i == 0 || parts[i].page != parts[i - 1].page) start.push_back((uint32_t) i);
    const size_t pages = start.size();
    start.push_back((uint32_t) parts.size());
    // The reads go out in a pseudo-random order over the whole request: a drive serves scattered pages faster
    // than one ascending sweep, and two adjacent pages read together stall each other. The order depends only
    // on the page count (fixed-seed Fisher-Yates); every row still lands at its own `dst`.
    SmallPod<uint32_t, 320> order;
    order.resize(pages);
    for (size_t i = 0; i < pages; ++i) order[i] = (uint32_t) i;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = pages; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(order[i - 1], order[(size_t) (z % i)]);
    }
    // Planned reads go to the worker in batches while the rest are planned, so the drive starts at once.
    constexpr size_t kBatch = 1024;
    bool first_batch = true;
    const uint64_t dedup = parts.size() - pages;
    auto enqueue_range = [&](size_t p0, size_t p1, bool last) {
        const size_t n_batch = p1 - p0;
        lk.lock();
        TicketState& ts = m.tickets[id];
        if (first_batch) {
            ts.pending = (uint32_t) pages;
            ts.split = std::move(split);
            m.stats.dedup_rows += dedup;
        }
        first_batch = false;
        // after a read failed the reader takes no more work: these pages count as done (collect reports it)
        const bool failed = !m.error.empty();
        if (failed) {
            ts.pending -= std::min<uint32_t>(ts.pending, (uint32_t) n_batch);
        } else {
            for (size_t p = p0; p < p1; ++p) {
                const uint32_t a = start[order[p]], b = start[order[p] + 1];
                Job& j = m.queue.emplace_back();
                j.ticket = id;
                j.offset = parts[a].page;
                j.uses.reserve(b - a);
                for (uint32_t i = a; i < b; ++i) j.uses.push_back(parts[i].use);
            }
        }
        const bool any = !failed && n_batch > 0;
        if (failed) m.signal_done();
        lk.unlock();
        if (any) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (last && pages == 0) {
            m.signal_done();
        }
    };
    if (pages == 0) {
        enqueue_range(0, 0, true);
    } else {
        for (size_t p0 = 0; p0 < pages; p0 += kBatch) {
            const size_t p1 = std::min(pages, p0 + kBatch);
            enqueue_range(p0, p1, p1 == pages);
        }
    }
    return Ticket{id};
}

bool PleReader::ready(Ticket t) const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    const auto it = m.tickets.find(t.id);
    return it == m.tickets.end() || it->second.pending == 0 || !m.error.empty();
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    const auto done = [&] {
        const auto current = m.tickets.find(t.id);
        return current == m.tickets.end() || current->second.pending == 0;
    };
    // Spin before sleeping: a decode ticket completes within a few page reads, and a thread woken from the
    // condition variable resumes late and often on another core. The lock is only taken when the worker signals.
    if (!done()) {
        core::SpinWait spin;
        while (!done() && now_us() - start < COLLECT_SPIN_US) {
            const uint64_t gen = m.done_gen.load(std::memory_order_acquire);
            lk.unlock();
            while (m.done_gen.load(std::memory_order_acquire) == gen && now_us() - start < COLLECT_SPIN_US) spin();
            lk.lock();
        }
        m.cv_done.wait(lk, done);
    }
    it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    if (!m.error.empty()) {   // the ticket's reads are done: it goes, as on success
        err = m.error;
        m.tickets.erase(it);
        return false;
    }
    for (const auto& [row, dst] : it->second.split) m.cache.insert(row, dst);
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
        // The window starts now, so the first request after load finds the SSD awake too.
        if (m.keep_us > 0 && m.last_issue_us <= 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::rearm_keepalive() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.keep_us > 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);          // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cache.used;
}

}  // namespace xolotl::ngram
