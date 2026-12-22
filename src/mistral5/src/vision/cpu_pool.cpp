// src/vision/cpu_pool.cpp - persistent worker pool for the CPU vision path.
#include "cpu_pool.hpp"

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

namespace basalt::vision {

namespace {

constexpr int kMaxWorkers = 255;
constexpr int kWorkerPauseSpins = 400;
constexpr int kWorkerYieldSpins = 8;
constexpr int kCallerPauseSpins = 256;

std::atomic<bool> g_pool_destroyed{false};

struct Job {
    void (*thunk)(void*, int, int) = nullptr;
    void* ctx = nullptr;
    int units = 0;
    int n_shards = 1;
};

struct WorkerSlot {
    // Hot atomic fields precede the cold mutex and condition variable so adjacent slots do not share a cache line.
    std::atomic<uint64_t> work_epoch{0};
    std::atomic<bool> sleeping{false};
    std::mutex mu;
    std::condition_variable cv;
};

class VisionPool {
public:
    VisionPool() = default;
    VisionPool(const VisionPool&) = delete;
    VisionPool& operator=(const VisionPool&) = delete;

    ~VisionPool() {
        g_pool_destroyed.store(true, std::memory_order_release);
        stop_.store(true, std::memory_order_seq_cst);
        for (int i = 0; i < worker_count_; ++i) {
            WorkerSlot& slot = *slots_[static_cast<size_t>(i)];
            std::lock_guard<std::mutex> lk(slot.mu);
            slot.cv.notify_one();
        }
        for (int i = 0; i < worker_count_; ++i) {
            if (workers_[static_cast<size_t>(i)].joinable()) workers_[static_cast<size_t>(i)].join();
        }
    }

    void run(int units, int threads, void (*thunk)(void*, int, int), void* ctx) {
        const int n = std::min(threads, kMaxWorkers + 1);
        if (n <= 1) {
            thunk(ctx, 0, units);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
            thunk(ctx, 0, units);
            return;
        }

        const int need = n - 1;
        try {
            ensure_workers(need);
        } catch (...) {
            busy_.store(false, std::memory_order_release);
            throw;
        }

        job_.thunk = thunk;
        job_.ctx = ctx;
        job_.units = units;
        job_.n_shards = n;
        exc_ = nullptr;
        remaining_.store(need, std::memory_order_release);

        for (int i = 0; i < need; ++i) {
            WorkerSlot& slot = *slots_[static_cast<size_t>(i)];
            // Dekker pair with the worker's sleeping=true -> load(work_epoch): seq_cst prevents lost wakeups.
            slot.work_epoch.fetch_add(1, std::memory_order_seq_cst);
            if (slot.sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(slot.mu);
                slot.cv.notify_one();
            }
        }

        // Caller runs shard 0 directly, saving a wakeup and context switch.
        const int hi0 = static_cast<int>(static_cast<int64_t>(units) / n);
        try {
            thunk(ctx, 0, hi0);
        } catch (...) {
            std::lock_guard<std::mutex> lk(exc_mu_);
            if (!exc_) exc_ = std::current_exception();
        }

        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) {
            if (spins < kCallerPauseSpins) {
                basalt::platform::cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }

        std::exception_ptr exc = std::move(exc_);
        exc_ = nullptr;
        busy_.store(false, std::memory_order_release);
        if (exc) std::rethrow_exception(exc);
    }

private:
    void ensure_workers(int need) {
        while (worker_count_ < need) {
            const int id = worker_count_;
            auto slot = std::make_unique<WorkerSlot>();
            slots_[static_cast<size_t>(id)] = std::move(slot);
            workers_[static_cast<size_t>(id)] = std::thread([this, id] { worker_loop(id); });
            ++worker_count_;
        }
    }

    void worker_loop(int id) {
        WorkerSlot& slot = *slots_[static_cast<size_t>(id)];
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = slot.work_epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                if (stop_.load(std::memory_order_acquire)) return;
                for (int s = 0; s < kWorkerPauseSpins; ++s) {
                    basalt::platform::cpu_relax();
                    cur = slot.work_epoch.load(std::memory_order_acquire);
                    if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (cur == seen) {
                for (int y = 0; y < kWorkerYieldSpins; ++y) {
                    std::this_thread::yield();
                    cur = slot.work_epoch.load(std::memory_order_acquire);
                    if (cur != seen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (cur == seen) {
                if (stop_.load(std::memory_order_acquire)) return;
                std::unique_lock<std::mutex> lk(slot.mu);
                slot.sleeping.store(true, std::memory_order_seq_cst);
                slot.cv.wait(lk, [&] {
                    cur = slot.work_epoch.load(std::memory_order_seq_cst);
                    return cur != seen || stop_.load(std::memory_order_seq_cst);
                });
                slot.sleeping.store(false, std::memory_order_relaxed);
            }
            if (cur == seen) {
                if (stop_.load(std::memory_order_acquire)) return;
                continue;
            }
            seen = cur;

            const int shard = id + 1;
            const int units = job_.units;
            const int n = job_.n_shards;
            const int lo = static_cast<int>(static_cast<int64_t>(units) * shard / n);
            const int hi = static_cast<int>(static_cast<int64_t>(units) * (shard + 1) / n);
            try {
                job_.thunk(job_.ctx, lo, hi);
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mu_);
                if (!exc_) exc_ = std::current_exception();
            }
            remaining_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::atomic<bool> busy_{false};
    int worker_count_ = 0;
    Job job_;
    // Cold worker handles separate job_ from remaining_ across cache lines.
    std::array<std::thread, kMaxWorkers> workers_{};
    std::atomic<int> remaining_{0};
    std::array<std::unique_ptr<WorkerSlot>, kMaxWorkers> slots_{};
    std::atomic<bool> stop_{false};
    std::mutex exc_mu_;
    std::exception_ptr exc_;
};

VisionPool& get_pool() {
    static VisionPool pool;
    return pool;
}

}  // namespace

void vision_parallel_for_raw(int units, int threads, void (*thunk)(void*, int, int), void* ctx) {
    if (units <= 0) return;
    const int n = std::max(1, std::min(threads, units));
    if (n == 1 || g_pool_destroyed.load(std::memory_order_acquire)) {
        thunk(ctx, 0, units);
        return;
    }
    get_pool().run(units, n, thunk, ctx);
}

}  // namespace basalt::vision
