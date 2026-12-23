// src/platform/direct_file.cpp - see include/xolotl/platform/direct_file.hpp.
#include "xolotl/platform/direct_file.hpp"

#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "xolotl/platform/win.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register) && \
    defined(IO_URING_OP_SUPPORTED)
#define XOLOTL_HAS_IO_URING 1
#endif
#endif
#endif
#endif

namespace xolotl::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    // A fresh VirtualAlloc block starts at an allocation granularity boundary, so it satisfies the unbuffered
    // contract without the cache manager ever having held these pages.
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

std::string os_error_text(uint32_t code) {
    std::string text;
#if defined(_WIN32)
    char buf[512];
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, (DWORD) code,
                                   0, buf, (DWORD) sizeof buf, nullptr);
    text.assign(buf, n);
#else
    text = std::strerror((int) code);
#endif
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '.'))
        text.pop_back();
    return "error " + std::to_string(code) + (text.empty() ? "" : ": " + text);
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it .  One thread
/// issuing every read would limit the n-gram table's prompt reads to the kernel time per read, while an NVMe
/// drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= 256) return true;
    err = "DirectFile: workers must be 0 (default) or 1..256";
    return false;
}

bool valid_request(const ReadRequest& r) {
    return r.length != 0 && (r.offset % DirectFile::alignment()) == 0 && (r.length % DirectFile::alignment()) == 0 &&
           (reinterpret_cast<uintptr_t>(r.buffer) % DirectFile::alignment()) == 0;
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED is the first member so that a completion packet's OVERLAPPED* converts
/// back to the request it belongs to.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
    HANDLE file = INVALID_HANDLE_VALUE;   // the file this read went to
};

/// The completion key of a posted packet that carries no request. A `wake` is turned into a WAKE_TAG completion
/// for the caller; the nudge of an immediate completion only says the internal buffer has something in it, and
/// never reaches the caller, so `wake()` keeps its meaning. The key of a real read is the one the file was
/// associated with (0) and it always carries an OVERLAPPED.
constexpr ULONG_PTR WAKE_KEY = 1;
constexpr ULONG_PTR NUDGE_KEY = 2;
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE file2 = INVALID_HANDLE_VALUE;   // open_second's file, its reads at kSecond + offset
    bool no_buffering = false;          // opened with FILE_FLAG_NO_BUFFERING
    HANDLE port = nullptr;
    uint64_t size = 0;
    std::mutex mu;                      // guards everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // completions ready to hand out: a read that hit end of file or failed
                                        // without a port packet, a wake, and any that did not fit the last wait
    std::deque<Pending> queue;          // submitted, not yet issued
    size_t inflight = 0;                // reads whose completion packet has not been retrieved yet
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
            // Counted before the read starts: a read that finishes at once can have its packet retrieved by a
            // waiter before this thread would get the chance to record it, and a count that goes past zero leaves
            // close() waiting for a packet that has already been taken.
            ++inflight;
        }
        const uint64_t offset = p.offset & ~DirectFile::kSecond;
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (offset >> 32);
        r->tag = p.tag;
        r->file = p.offset & DirectFile::kSecond ? file2 : file;
        if (!ReadFile(r->file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                --inflight;   // a read the kernel never took produces no packet
                // at or past end of file: a zero-byte completion; anything else: a failed one
                const bool eof = e == ERROR_HANDLE_EOF;
                immediate.push_back(Completion{p.tag, 0, eof, eof ? 0u : (uint32_t) e});
                PostQueuedCompletionStatus(port, 0, NUDGE_KEY, nullptr);   // tell a waiter the buffer has work
                return;
            }
        }
    }

    /// Retrieve the packet of every read still in flight and hand its request back to the free list. A packet is
    /// queued only once the kernel has stopped writing the OVERLAPPED and the caller's buffer, so after this no
    /// late completion can land in memory the caller has released. Cancelling keeps a teardown from waiting out
    /// reads nobody wants any more; a cancelled read still produces a packet.
    void drain() {
        if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
        if (file2 != INVALID_HANDLE_VALUE) CancelIoEx(file2, nullptr);
        if (port == nullptr) return;
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (inflight == 0) return;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &ov, INFINITE);
            // A cancelled/failed read still supplies its OVERLAPPED and must be reaped before buffers are freed.
            if (ov == nullptr) {
                if (!ok) return;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            free_reqs.push_back((Req*) ov);
            --inflight;
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere) {
    close();
    if (!valid_workers(workers, err)) return false;
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM. It is left out for
    // a file mapped elsewhere: while a file has a mapped view or cached reads, NTFS completes its unbuffered reads one
    // at a time, and its cached reads still run side by side.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    const DWORD buffering = mapped_elsewhere ? 0 : FILE_FLAG_NO_BUFFERING;
    impl_->no_buffering = buffering != 0;
    impl_->file = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              buffering | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    const int n = workers == 0 ? 16 : workers;
    try {
        impl_->pool.reserve(n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close();
        err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
        return false;
    }
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();   // after this no thread is left that could issue another read
    impl_->drain();       // ... and every read already in flight has finished writing
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    if (impl_->file2 != INVALID_HANDLE_VALUE) CloseHandle(impl_->file2);
    impl_->port = nullptr;
    impl_->file = impl_->file2 = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->immediate.clear();
    impl_->queue.clear();
    impl_->inflight = 0;   // the port is gone, so no packet is left to retrieve
}

bool DirectFile::open_second(const std::string& path, uint64_t& bytes, std::string& err) {
    if (!is_open() || impl_->file2 != INVALID_HANDLE_VALUE) { err = "DirectFile: no first file, or two already"; return false; }
    const DWORD buffering = impl_->no_buffering ? FILE_FLAG_NO_BUFFERING : 0;
    const HANDLE h = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 buffering | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    // the reads of both files complete through the port the first one opened, with its key (0: a read)
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || CreateIoCompletionPort(h, impl_->port, 0, 1) == nullptr) {
        err = "DirectFile: cannot use " + path + " as the second file (" + os_error_text((uint32_t) GetLastError()) + ")";
        CloseHandle(h);
        return false;
    }
    impl_->file2 = h;
    bytes = (uint64_t) sz.QuadPart;
    return true;
}
bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    if (reqs == nullptr) { err = "DirectFile: unaligned request"; return 0; }
    size_t accepted = 0;
    while (accepted < count && valid_request(reqs[accepted])) ++accepted;
    if (accepted < count) err = "DirectFile: unaligned request";
    if (accepted == 0) return 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < accepted; ++i)
            impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
    }
    if (accepted == 1) impl_->cv.notify_one();
    else impl_->cv.notify_all();
    return accepted;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0) return 0;
    using clock = std::chrono::steady_clock;
    const bool timed = timeout_ms >= 0;
    const auto deadline = clock::now() + std::chrono::milliseconds(timed ? timeout_ms : 0);
    int n = 0;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
        }
        if (n > 0 || !is_open()) return n;   // hand out whatever is ready rather than waiting to fill `max`
        DWORD t = INFINITE;
        if (timed) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
            t = (DWORD) (left > 0 ? left : 0);
        }
        // Packets are taken in batches of up to 64 whatever `max` is: a completion that does not fit the caller's
        // array goes into the buffer for the next call, so `out` never holds more than `max` and one call leaves
        // at most one batch behind in the buffer.
        OVERLAPPED_ENTRY entries[64];
        ULONG got = 0;
        if (!GetQueuedCompletionStatusEx(impl_->port, entries, 64, &got, t, FALSE)) return n;
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (ULONG i = 0; i < got; ++i) {
            if (entries[i].lpOverlapped == nullptr) {
                // The nudge of an immediate completion is already represented by the buffered completion, so it
                // is swallowed here; only a real wake is turned into a completion of its own.
                if (entries[i].lpCompletionKey == WAKE_KEY) {
                    Completion w{WAKE_TAG, 0, true};
                    if (n < max) out[n++] = w;
                    else impl_->immediate.push_back(w);
                }
                continue;
            }
            Req* r = (Req*) entries[i].lpOverlapped;
            const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
            Completion c;
            c.tag = r->tag;
            c.bytes = entries[i].dwNumberOfBytesTransferred;
            // STATUS_END_OF_FILE is a legal short read at the table's last page.
            c.ok = status == 0 || status == 0xC0000011u;
            if (!c.ok) {
                // The packet carries an NTSTATUS; asking for the finished request's result turns it into the
                // system error code the message can name.
                DWORD b = 0;
                c.os_error = GetOverlappedResult(r->file, &r->ov, &b, FALSE) ? 0u : (uint32_t) GetLastError();
            }
            if (n < max) out[n++] = c;
            else impl_->immediate.push_back(c);
            impl_->free_reqs.push_back(r);
            --impl_->inflight;
        }
        // A batch of nothing but nudges hands the caller nothing: keep waiting until the deadline instead of
        // reporting a completion-less wait that had time left.
        if (n > 0) return n;
    }
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, WAKE_KEY, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// Linux submits reads through io_uring in batches (no worker threads); other POSIX hosts and restricted Linux
// environments where io_uring_setup is unavailable fall back to a pool of threads issuing blocking preads.
struct DirectFile::Impl {
    int fd = -1, fd2 = -1;   // fd2: open_second's file, its reads at kSecond + offset
    static uint64_t in_file(uint64_t offset) { return offset & ~DirectFile::kSecond; }
    int file_of(uint64_t offset) const { return offset & DirectFile::kSecond ? fd2 : fd; }
    bool no_buffering = false;
    uint64_t size = 0;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

#if defined(XOLOTL_HAS_IO_URING)
    struct Uring {
        struct Req {
            uint64_t offset = 0;
            void* buffer = nullptr;
            uint32_t length = 0;
            uint32_t done = 0;
            uint64_t tag = 0;
        };

        bool active = false;
        int ring_fd = -1;
        int evfd = -1;
        void* sq_ptr = MAP_FAILED;
        void* cq_ptr = MAP_FAILED;
        void* sqe_ptr = MAP_FAILED;
        size_t sq_sz = 0, cq_sz = 0, sqe_sz = 0;
        uint32_t* sq_head = nullptr;
        uint32_t* sq_tail = nullptr;
        uint32_t* sq_mask = nullptr;
        uint32_t* sq_array = nullptr;
        struct io_uring_sqe* sqes = nullptr;
        uint32_t* cq_head = nullptr;
        uint32_t* cq_tail = nullptr;
        uint32_t* cq_mask = nullptr;
        struct io_uring_cqe* cqes = nullptr;
        uint32_t sq_cap = 0;
        uint32_t sq_tail_local = 0;
        uint32_t sq_pending = 0;
        size_t inflight_io = 0;
        int submit_error = 0;
        std::vector<Req> reqs;
        std::vector<uint32_t> free_ids;
        std::deque<uint32_t> overflow;
        std::deque<Completion> ready;
        std::mutex wake_mu;

        bool init(uint32_t entries) {
            cleanup_resources();
            evfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (evfd < 0) return false;
            struct io_uring_params p{};
            ring_fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
            if (ring_fd < 0 || p.sq_entries < 4 || p.cq_entries < p.sq_entries) {
                cleanup_resources();
                return false;
            }
            // Old kernels can create a ring without supporting non-vectored READ. Also check
            // submission access: a sandbox may allow setup but block enter.
            alignas(io_uring_probe) uint8_t storage[sizeof(io_uring_probe) + 255 * sizeof(io_uring_probe_op)]{};
            auto* probe = reinterpret_cast<io_uring_probe*>(storage);
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_PROBE, probe, 255) < 0 ||
                probe->ops_len <= IORING_OP_READ ||
                (probe->ops[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED) == 0 ||
                ::syscall(__NR_io_uring_enter, ring_fd, 0, 0, 0, nullptr, 0) < 0) {
                cleanup_resources();
                return false;
            }
            sq_sz = p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
            cq_sz = p.cq_off.cqes + (size_t) p.cq_entries * sizeof(struct io_uring_cqe);
            const bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if (single_mmap) {
                if (cq_sz > sq_sz) sq_sz = cq_sz;
                cq_sz = sq_sz;
            }
            sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                            IORING_OFF_SQ_RING);
            if (sq_ptr == MAP_FAILED) { cleanup_resources(); return false; }
            if (single_mmap) {
                cq_ptr = sq_ptr;
            } else {
                cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                                IORING_OFF_CQ_RING);
                if (cq_ptr == MAP_FAILED) { cleanup_resources(); return false; }
            }
            sqe_sz = (size_t) p.sq_entries * sizeof(struct io_uring_sqe);
            sqe_ptr = ::mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                             IORING_OFF_SQES);
            if (sqe_ptr == MAP_FAILED) { cleanup_resources(); return false; }

            auto* sb = static_cast<uint8_t*>(sq_ptr);
            auto* cb = static_cast<uint8_t*>(cq_ptr);
            sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
            sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
            sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
            sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
            sqes = static_cast<struct io_uring_sqe*>(sqe_ptr);
            cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
            cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
            cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
            cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
            sq_cap = p.sq_entries;
            sq_tail_local = *sq_tail;
            sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            active = true;
            return true;
        }

        uint32_t sq_space() const {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            return sq_cap - (sq_tail_local - head);
        }

        void push_read_sqe(const Impl& files, uint32_t id) {
            const uint32_t idx = sq_tail_local & *sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof sqe);
            const Req& r = reqs[id];
            sqe.opcode = IORING_OP_READ;
            sqe.fd = files.file_of(r.offset);
            sqe.off = Impl::in_file(r.offset) + r.done;
            sqe.addr = (uint64_t) reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(r.buffer) + r.done);
            sqe.len = r.length - r.done;
            sqe.user_data = (uint64_t) id;
            sq_array[idx] = idx;
            ++sq_tail_local;
            ++sq_pending;
            ++inflight_io;
        }

        void fail(uint32_t id) {
            Req& req = reqs[id];
            ready.push_back(Completion{req.tag, 0, false, (uint32_t) submit_error});
            free_ids.push_back(id);
        }

        // No SQPOLL thread consumes this ring's SQ. When enter returns, we can withdraw
        // the unconsumed tail without cancelling or losing any previously submitted reads.
        void withdraw_pending(bool closing = false) {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            for (uint32_t at = head; at != sq_tail_local; ++at) {
                const uint32_t idx = sq_array[at & *sq_mask];
                if (!closing) fail((uint32_t) sqes[idx].user_data);
                --inflight_io;
            }
            sq_tail_local = head;
            sq_pending = 0;
            __atomic_store_n(sq_tail, head, __ATOMIC_RELEASE);
            if (!closing)
                for (uint32_t id : overflow) fail(id);
            overflow.clear();
        }

        void submit_pending() {
            if (sq_pending == 0) return;
            __atomic_store_n(sq_tail, sq_tail_local, __ATOMIC_RELEASE);
            while (sq_pending > 0) {
                const long r = ::syscall(__NR_io_uring_enter, ring_fd, sq_pending, 0, 0, nullptr, 0);
                const int e = r < 0 ? errno : EAGAIN;
                sq_pending = sq_tail_local - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                if (sq_pending == 0) return;
                if (r > 0 || e == EINTR) continue;
                // Reap already-submitted reads on a busy ring. If there are none, waiting would
                // deadlock, so report the outstanding requests as failures.
                if ((e == EAGAIN || e == EBUSY) && inflight_io > sq_pending) return;
                submit_error = e;
                withdraw_pending();
                return;
            }
        }

        void drain_evfd() {
            if (evfd < 0) return;
            uint64_t cnt = 0;
            ssize_t r;
            do { r = ::read(evfd, &cnt, sizeof cnt); } while (r < 0 && errno == EINTR);
            if (r == (ssize_t) sizeof cnt && cnt > 0) {
                for (uint64_t i = 0; i < cnt; ++i)
                    ready.push_back(Completion{DirectFile::WAKE_TAG, 0, true, 0});
            }
        }

        void pump_overflow(const Impl& files) {
            // Limit outstanding reads to SQ capacity, which is no larger than CQ capacity.
            while (!overflow.empty() && sq_space() > 0 && inflight_io < sq_cap) {
                const uint32_t id = overflow.front();
                overflow.pop_front();
                push_read_sqe(files, id);
            }
        }

        void reap_cqes(bool no_buffering, bool closing) {
            uint32_t head = *cq_head;
            const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t mask = *cq_mask;
            while (head != tail) {
                const struct io_uring_cqe& cqe = cqes[head & mask];
                const uint64_t ud = cqe.user_data;
                const int32_t res = cqe.res;
                ++head;
                const uint32_t id = (uint32_t) ud;
                if (inflight_io > 0) --inflight_io;
                Req& req = reqs[id];
                if (closing) continue;
                if (res < 0) {
                    const int err_no = -res;
                    if (err_no == EINTR && submit_error == 0) {
                        overflow.push_back(id);
                    } else {
                        ready.push_back(Completion{req.tag, 0, false, (uint32_t) err_no});
                        free_ids.push_back(id);
                    }
                } else if (res == 0) {
                    ready.push_back(Completion{req.tag, req.done, true, 0});
                    free_ids.push_back(id);
                } else {
                    req.done += (uint32_t) res;
                    if (req.done >= req.length || (no_buffering && (req.done % DirectFile::alignment()) != 0)) {
                        ready.push_back(Completion{req.tag, req.done, true, 0});
                        free_ids.push_back(id);
                    } else if (submit_error != 0) {
                        fail(id);
                    } else {
                        overflow.push_back(id);
                    }
                }
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }

        void close_ring(bool no_buffering) {
            if (!active) return;
            withdraw_pending(/*closing=*/true);
            while (inflight_io > 0) {
                reap_cqes(no_buffering, /*closing=*/true);
                if (inflight_io > 0) {
                    // Drain every kernel-submitted read, even if a later enter failed, before
                    // returning the buffers to the caller.
                    struct pollfd pfd{ring_fd, POLLIN, 0};
                    (void) ::poll(&pfd, 1, -1);
                }
            }
            cleanup_resources();
        }

        void cleanup_resources() {
            {
                std::lock_guard<std::mutex> lk(wake_mu);
                if (evfd >= 0) { ::close(evfd); evfd = -1; }
            }
            if (sqe_ptr != MAP_FAILED) { ::munmap(sqe_ptr, sqe_sz); sqe_ptr = MAP_FAILED; }
            if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_sz);
            cq_ptr = MAP_FAILED;
            if (sq_ptr != MAP_FAILED) { ::munmap(sq_ptr, sq_sz); sq_ptr = MAP_FAILED; }
            if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
            sq_sz = cq_sz = sqe_sz = 0;
            sq_head = sq_tail = sq_mask = sq_array = nullptr;
            sqes = nullptr;
            cq_head = cq_tail = cq_mask = nullptr;
            cqes = nullptr;
            sq_cap = sq_tail_local = sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            reqs.clear();
            free_ids.clear();
            overflow.clear();
            ready.clear();
            active = false;
        }
    } uring;
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = true;
            uint32_t os_error = 0;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = pread(file_of(p.offset), dst + total, p.length - total, (off_t) (in_file(p.offset) + total));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    os_error = (uint32_t) errno;
                    total = 0;
                    break;
                }
                if (got == 0) break;   // end of file
                total += (uint32_t) got;
                if (no_buffering && (total % DirectFile::alignment()) != 0) break;   // unaligned short O_DIRECT read is EOF
            }
            lk.lock();
            // only a waiter that found the list empty is blocked, so only the first completion needs to wake it
            const bool was_empty = done.empty();
            done.push_back(Completion{p.tag, total, ok, os_error});
            if (was_empty) cv_done.notify_all();
        }
    }

    void stop_pool() {
        if (pool.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err, int workers, bool mapped_elsewhere) {
    close();
    if (!valid_workers(workers, err)) return false;
    (void) mapped_elsewhere;   // a mapping of the file does not hold up O_DIRECT reads of it here
    impl_->no_buffering = true;
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && errno == EINVAL) {
        // File systems without O_DIRECT (such as tmpfs, FUSE, or some ZFS/overlayfs mounts) return EINVAL: fall back
        // to buffered reads and report bypasses_cache() == false.
        impl_->no_buffering = false;
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    return finish_open(path, err, workers);
}

bool DirectFile::finish_open(const std::string& path, std::string& err, int workers) {
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if defined(XOLOTL_HAS_IO_URING)
    if (impl_->uring.init(512)) return true;
#endif
    // one blocking read per thread: a drive serves random pages at its full rate only with a deep queue
    const int n = workers == 0 ? 256 : workers;
    try {
        impl_->pool.reserve(n);
        for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    } catch (const std::exception& e) {
        close();
        err = "DirectFile: cannot start issuing threads: " + std::string(e.what());
        return false;
    }
    return true;
}

void DirectFile::close() {
#if defined(XOLOTL_HAS_IO_URING)
    impl_->uring.close_ring(impl_->no_buffering);
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    if (impl_->fd2 >= 0) ::close(impl_->fd2);
    impl_->fd = impl_->fd2 = -1;
    impl_->no_buffering = false;
    impl_->size = 0;
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::open_second(const std::string& path, uint64_t& bytes, std::string& err) {
    if (!is_open() || impl_->fd2 >= 0) { err = "DirectFile: no first file, or two already"; return false; }
    impl_->fd2 = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (impl_->no_buffering ? O_DIRECT : 0));
    struct stat st;
    if (impl_->fd2 < 0 || fstat(impl_->fd2, &st) != 0) {
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    bytes = (uint64_t) st.st_size;
    return true;
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
bool DirectFile::bypasses_cache() const { return is_open() && impl_->no_buffering; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadRequest req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

size_t DirectFile::submit_batch(const ReadRequest* reqs, size_t count, std::string& err) {
    if (count == 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    if (reqs == nullptr) { err = "DirectFile: unaligned request"; return 0; }
    size_t accepted = 0;
    while (accepted < count && valid_request(reqs[accepted])) ++accepted;
    if (accepted < count) err = "DirectFile: unaligned request";
    if (accepted == 0) return 0;
#if defined(XOLOTL_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        if (u.submit_error != 0) {
            err = "DirectFile: io_uring submission failed (" + os_error_text((uint32_t) u.submit_error) + ")";
            return 0;
        }
        for (size_t i = 0; i < accepted; ++i) {
            uint32_t id = 0;
            if (!u.free_ids.empty()) {
                id = u.free_ids.back();
                u.free_ids.pop_back();
            } else {
                id = (uint32_t) u.reqs.size();
                u.reqs.emplace_back();
            }
            u.reqs[id] = Impl::Uring::Req{reqs[i].offset, reqs[i].buffer, reqs[i].length, 0, reqs[i].tag};
            u.overflow.push_back(id);
        }
        u.pump_overflow(*impl_);
        u.submit_pending();
        return accepted;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (size_t i = 0; i < accepted; ++i)
            impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
    }
    if (accepted == 1) impl_->cv_work.notify_one();
    else impl_->cv_work.notify_all();
    return accepted;
}

void DirectFile::wake() {
#if defined(XOLOTL_HAS_IO_URING)
    {
        std::lock_guard<std::mutex> lk(impl_->uring.wake_mu);
        if (impl_->uring.evfd >= 0) {
            const uint64_t one = 1;
            ssize_t r;
            do { r = ::write(impl_->uring.evfd, &one, sizeof one); } while (r < 0 && errno == EINTR);
            return;
        }
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (max <= 0 || !is_open()) return 0;
#if defined(XOLOTL_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        using clock = std::chrono::steady_clock;
        const auto deadline = clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        for (;;) {
            u.reap_cqes(impl_->no_buffering, false);
            u.pump_overflow(*impl_);
            u.submit_pending();
            if (u.ready.empty()) u.drain_evfd();
            if (!u.ready.empty()) {
                int n = 0;
                while (n < max && !u.ready.empty()) {
                    out[n++] = u.ready.front();
                    u.ready.pop_front();
                }
                return n;
            }
            if (*u.cq_head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) continue;
            if (timeout_ms == 0) return 0;
            int timeout = -1;
            if (timeout_ms > 0) {
                const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - clock::now()).count();
                if (left <= 0) return 0;
                timeout = (int) std::min<int64_t>(left, INT_MAX);
            }
            struct pollfd pfds[2]{{u.ring_fd, POLLIN, 0}, {u.evfd, POLLIN, 0}};
            const int r = ::poll(pfds, 2, timeout);
            if (r < 0 && errno != EINTR && errno != ENOMEM) return 0;
            if (r == 0) return 0;
        }
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace xolotl::platform
