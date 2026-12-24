// src/core/drive_reads.cpp - see drive_reads.hpp.
#include "xolotl/core/drive_reads.hpp"

#include "xolotl/kernels/elementwise.hpp"

#include <algorithm>
#include <atomic>

namespace xolotl::core {

DriveReads::~DriveReads() {
    {
        std::unique_lock<std::mutex> lk(mu_);
        landed_.wait(lk, [&] { return left_ == 0; });   // a stream may wait for the batch
        quit_ = true;
    }
    cv_.notify_all();
    for (std::thread& t : readers_) t.join();
    if (freed_) {
        cudaEventSynchronize(freed_);
        cudaEventDestroy(freed_);
    }
    if (word_) cudaFreeHost(word_);
}

bool DriveReads::open(const Window& w, int device, uint64_t max_blob, std::string& err) {
    w_ = w;
    device_ = device;
    if (!w.read || w.bytes < max_blob + 2 * kPage) {
        err = "the drive's window does not hold an expert";
        return false;
    }
    const bool good = cudaHostAlloc((void**) &word_, sizeof *word_, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                      cudaHostGetDevicePointer((void**) &word_dev_, word_, 0) == cudaSuccess &&
                      cudaEventCreateWithFlags(&freed_, cudaEventDisableTiming) == cudaSuccess;
    if (!good) {
        (void) cudaGetLastError();
        err = "no pinned word for the drive's reads";
        return false;
    }
    *word_ = 0;
    for (int i = 0; i < kReaders; ++i) readers_.emplace_back([this] { run(); });
    return true;
}

const uint8_t* DriveReads::take(uint64_t off, uint64_t bytes) {
    if (!filling_) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            landed_.wait(lk, [&] { return left_ == 0; });
        }
        if (waits_ && cudaEventSynchronize(freed_) != cudaSuccess) return nullptr;
        waits_ = false;
        used_ = 0;
        batch_.clear();
        filling_ = true;
    }
    const uint64_t skip = off % kPage, len = (skip + bytes + kPage - 1) / kPage * kPage;
    if (used_ + len > w_.bytes) return nullptr;
    const uint64_t at = used_;
    used_ += len;
    for (uint64_t o = 0; o < len; o += kPiece) batch_.push_back({off - skip + o, std::min(kPiece, len - o), w_.dma + at + o});
    ++experts_;
    bytes_ += bytes;
    return w_.dev + at + skip;
}

bool DriveReads::idle() {
    {
        const std::lock_guard<std::mutex> g(mu_);
        if (left_ != 0) return false;
    }
    return !filling_ && (!waits_ || cudaEventQuery(freed_) == cudaSuccess);
}

void DriveReads::start() {
    if (!filling_) return;
    filling_ = false;
    if (batch_.empty()) return;
    {
        const std::lock_guard<std::mutex> g(mu_);
        ++seq_;
        left_ = batch_.size();
        queue_.insert(queue_.end(), batch_.begin(), batch_.end());
    }
    cv_.notify_all();
}

void DriveReads::wait_on(cudaStream_t st) { kernels::wait_word(word_dev_, seq_, st); }

void DriveReads::done_on(cudaStream_t st) { waits_ = cudaEventRecord(freed_, st) == cudaSuccess; }

bool DriveReads::ok(std::string& err) {
    const std::lock_guard<std::mutex> g(mu_);
    if (!failed_) return true;
    failed_ = false;
    err = "the drive could not write an expert into the card";
    return false;
}

void DriveReads::run() {
    cudaSetDevice(device_);   // `flush` acts on the calling thread's card
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
        if (queue_.empty()) return;
        const Piece p = queue_.front();
        queue_.pop_front();
        lk.unlock();
        const bool good = w_.read(p.off, p.len, p.to);
        lk.lock();
        failed_ = failed_ || !good;
        if (left_ > 1) {
            --left_;
            continue;
        }
        const uint32_t batch = seq_;
        lk.unlock();
        const bool seen = w_.flush();
        lk.lock();
        failed_ = failed_ || !seen;
        left_ = 0;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) word_ = batch;   // whatever happened: a stream waits for it
        landed_.notify_all();
    }
}

}  // namespace xolotl::core
