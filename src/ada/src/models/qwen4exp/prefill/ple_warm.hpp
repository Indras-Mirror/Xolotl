// src/models/qwen4exp/prefill/ple_warm.hpp - sizing and dedup gating for PLE product warm-ups.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <set>
#include <utility>

namespace xolotl::prefill::detail {

// Prompt-path cuBLAS workspace, per-handle device overhead, and the free VRAM floor kept for concurrent work.
constexpr size_t kPleWarmWorkspaceBytes = size_t{32} << 20;
constexpr size_t kPleWarmHandleBytes = size_t{64} << 20;
constexpr size_t kPleWarmHeadroomBytes = size_t{1} << 30;

struct PleWarmPlan {
    size_t wb = 0;
    size_t xb = 0;
    size_t yb = 0;
    size_t wsb = 0;
    size_t alloc_bytes = 0;
    size_t need_bytes = 0;
};

inline bool mul_size(uint64_t a, uint64_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = static_cast<size_t>(a * b);
    return true;
}

inline bool add_size(size_t a, size_t b, size_t& out) {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

/// Device bytes needed to warm the PLE key and value products for `rows` tokens; false on invalid or overflowing shapes.
inline bool ple_warm_plan(int64_t rows, int64_t embd, int64_t hc_dim, PleWarmPlan& out) {
    out = {};
    if (rows <= 0 || embd <= 0 || hc_dim <= 0) return false;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t e = static_cast<uint64_t>(embd);
    const uint64_t md = static_cast<uint64_t>(std::max(hc_dim, embd));
    size_t w_elems = 0, x_elems = 0, y_elems = 0;
    size_t wb = 0, xb = 0, yb = 0;
    size_t ab = 0, alloc = 0, need = 0;
    if (!mul_size(md, e, w_elems) || !mul_size(w_elems, 2, wb) ||
        !mul_size(r, e, x_elems) || !mul_size(x_elems, 2, xb) ||
        !mul_size(r, md, y_elems) || !mul_size(y_elems, 4, yb) ||
        !add_size(wb, xb, ab) || !add_size(ab, yb, ab) ||
        !add_size(ab, kPleWarmWorkspaceBytes, alloc) ||
        !add_size(alloc, kPleWarmHandleBytes, need)) {
        return false;
    }
    out.wb = wb;
    out.xb = xb;
    out.yb = yb;
    out.wsb = kPleWarmWorkspaceBytes;
    out.alloc_bytes = alloc;
    out.need_bytes = need;
    return true;
}

/// True when `free_bytes` holds `need_bytes` with at least `headroom_bytes` left free.
inline bool ple_warm_fits(size_t free_bytes, size_t need_bytes,
                          size_t headroom_bytes = kPleWarmHeadroomBytes) {
    return need_bytes > 0 && free_bytes > headroom_bytes && need_bytes <= free_bytes - headroom_bytes;
}

/// Runs each shape's warm-up once, on the calling thread, and skips shapes that would oversubscribe VRAM.
class PleWarmGate {
public:
    template <class QueryFree, class Launch>
    bool try_schedule(int dev, int64_t rows, int64_t embd, int64_t hc_dim, QueryFree query_free,
                      Launch launch, size_t headroom_bytes = kPleWarmHeadroomBytes) {
        PleWarmPlan plan{};
        if (!ple_warm_plan(rows, embd, hc_dim, plan)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const std::pair<int, int64_t> key{dev, rows};
        if (done_.find(key) != done_.end()) return false;
        size_t free_b = 0;
        if (!query_free(free_b)) return false;
        if (!ple_warm_fits(free_b, plan.need_bytes, headroom_bytes)) {
            // The prompt path runs this row count in its own buffers and loads the kernel there.
            done_.insert(key);
            return false;
        }
        launch(plan);
        done_.insert(key);
        return true;
    }

private:
    std::mutex mu_;
    std::set<std::pair<int, int64_t>> done_;
};

}  // namespace xolotl::prefill::detail
