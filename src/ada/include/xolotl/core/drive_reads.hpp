// include/xolotl/core/drive_reads.hpp - experts only the file has, written by the NVMe drive into the main card itself while a token
// runs (Xolotl Direct), so the card computes them and no expert leaves the RAM tier for one that is used once.
//
// A layer's lookup takes places for a batch and starts it; the readers raise a word once all of it is in the card, which the stream
// that computes the experts waits for, so the host does not. The next batch starts once that stream has read this one: a token's
// layers follow one another, so it always has.
#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xolotl::core {

class DriveReads {
public:
    /// The piece of the card the drive reaches. `dma` is the target of `read` alone (every argument a multiple of 4 KiB, any thread);
    /// `dev`: the same bytes as the card addresses them. `flush` makes the reads that returned visible to the card.
    struct Window {
        uint8_t* dma = nullptr;
        uint8_t* dev = nullptr;
        uint64_t bytes = 0;
        std::function<bool(uint64_t off, uint64_t len, uint8_t* dma)> read;
        std::function<bool()> flush;
    };
    static constexpr uint64_t kPage = 4096;
    static constexpr int kReaders = 8;

    DriveReads() = default;
    ~DriveReads();
    DriveReads(const DriveReads&) = delete;
    DriveReads& operator=(const DriveReads&) = delete;

    /// `device`: the card `w` lies on; false when it cannot hold `max_blob` bytes.
    bool open(const Window& w, int device, uint64_t max_blob, std::string& err);
    bool is_open() const { return !readers_.empty(); }
    /// Where the card finds `bytes` of the file at `off` once the batch being put together has landed; null: no room left in it.
    const uint8_t* take(uint64_t off, uint64_t bytes);
    /// Nothing under way and nothing on the card still reads the last batch: `take` starts a new one without a wait.
    bool idle();
    /// Starts the batch's reads.
    void start();
    /// What `st` runs next waits for them.
    void wait_on(cudaStream_t st);
    /// What reads them is queued on `st`.
    void done_on(cudaStream_t st);
    /// False, once, when a read failed: what was computed from it is wrong.
    bool ok(std::string& err);
    int64_t experts() const { return experts_; }
    double gib() const { return (double) bytes_ / 1073741824.0; }

private:
    struct Piece {
        uint64_t off, len;
        uint8_t* to;
    };
    void run();

    static constexpr uint64_t kPiece = 1u << 20;
    Window w_;
    int device_ = 0;
    uint64_t used_ = 0;
    bool filling_ = false;
    cudaEvent_t freed_ = nullptr;         // the stream is past the last batch
    bool waits_ = false;
    uint32_t* word_ = nullptr;            // mapped: the last batch that landed
    uint32_t* word_dev_ = nullptr;
    uint32_t seq_ = 0;
    std::vector<Piece> batch_;
    std::vector<std::thread> readers_;
    std::mutex mu_;
    std::condition_variable cv_, landed_;
    std::deque<Piece> queue_;
    size_t left_ = 0;                     // pieces of the batch not read yet
    bool failed_ = false, quit_ = false;
    int64_t experts_ = 0;
    uint64_t bytes_ = 0;
};

}  // namespace xolotl::core
