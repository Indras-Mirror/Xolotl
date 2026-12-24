#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/models/qwen4exp/decode/kv_arena.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <limits>

namespace xolotl::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = xolotl::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && ((st.kv_mode != 0 && st.kv_mode != 1) || st.kv_q4 || st.kv_int8 || st.kv_k8v5)) {
        error = "conversation snapshot: hybrid K8V4 requires an identity layout and distinct format flags";
        return false;
    }
    if (st.kv_k8v5 && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8 || st.kv_hybrid)) {
        error = "conversation snapshot: K8V5 requires an identity layout and distinct format flags";
        return false;
    }
    const auto s = xolotl::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (st.kv_k8v5 && g.head_dim % 32) ||
        (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_k8v5 ? (size_t) xolotl::kernels::kv_k8v5_key_bytes_per_head(g.head_dim)
                      : st.kv_q4 ? (size_t) xolotl::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                 : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V
    // (KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (NVFP4 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid && !st.kv_k8v5 ? 16 : 0;
    l = {(st.kv_k8v5 ? 5 : st.kv_hybrid ? 3 : st.kv_fp4 ? 4 : qsa_kv_format(st)) + rotated,
         cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) xolotl::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    } else if (st.kv_k8v5) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   xolotl::kernels::kv_k8v5_value_bytes_per_head(g.head_dim)})) {
            error = "conversation snapshot: K8V5 V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                nullptr, st.idx_pooled};
    if (st.kv_k8v5)
        return {host ? st.host.k_q80 : st.k_q80, host ? st.host.v_q51 : st.v_q51, nullptr, nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_k8v5 ? !st.k_q80 || !st.v_q51
                     : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                  : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// An elastic state backs only a prefix of its cells; a copy past it would fault inside the driver.
bool backed(const QsaState& st, const Layout& l, std::string& error) {
    int64_t have = st.kv_arena ? st.kv_arena->cells() : l.cells;
    if (st.kv_group) have = std::min(have, st.kv_group->cells());
    if (have >= l.cells) return true;
    error = "conversation snapshot: " + std::to_string((long long) l.cells) + " cells to copy, " +
            std::to_string((long long) have) + " backed";
    return false;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = xolotl::core::device_copy(dst, src, n, cudaMemcpyDefault);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

// An array of a session's shared range (QsaState::page_mul > 1) has its pages `stride` bytes apart; the image holds them end to
// end. Bytes [at, at + n) of the image side against the array's pages (to_dev: the image is the source).
bool paged_transfer(bool to_dev, void* dev, size_t page, size_t stride, void* image, size_t n, size_t at, std::string& error) {
    if (!n) return true;
    if (stride == page || page == 0) return to_dev ? transfer(static_cast<uint8_t*>(dev) + at, image, n, error)
                                                   : transfer(image, static_cast<const uint8_t*>(dev) + at, n, error);
    if (!dev || !image) { error = "conversation snapshot: missing state buffer"; return false; }
    const auto copy2d = [&](size_t first, size_t offset, size_t width, size_t height, size_t done) {
        uint8_t* d = static_cast<uint8_t*>(dev) + first * stride + offset;
        uint8_t* h = static_cast<uint8_t*>(image) + done;
        const cudaError_t e = to_dev ? cudaMemcpy2D(d, stride, h, page, width, height, cudaMemcpyDefault)
                                     : cudaMemcpy2D(h, page, d, stride, width, height, cudaMemcpyDefault);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    };
    size_t done = 0;
    while (done < n) {
        const size_t pos = at + done, pg = pos / page, off = pos % page;
        if (off != 0 || n - done < page) {   // a partial page
            const size_t w = std::min(page - off, n - done);
            if (!copy2d(pg, off, w, 1, done)) return false;
            done += w;
        } else {                              // whole pages
            const size_t h = (n - done) / page;
            if (!copy2d(pg, 0, page, h, done)) return false;
            done += h * page;
        }
    }
    return true;
}

// The pool array i (K, V, their scales: 0..3; 4 the pooled indexer keys) of `st` holding `bytes` of image: its page bytes
// (a pooled row for 4) and its pages' stride.
void page_span(const QsaState& st, const Layout& l, size_t bytes, size_t i, size_t& page, size_t& stride) {
    if (i == 4) {
        page = l.pooled_rows > 0 && bytes ? bytes / (size_t) l.pooled_rows : 0;
        stride = page != 0 ? (size_t) st.idx_pooled_stride * sizeof(float) : 0;
        return;
    }
    page = l.cells > 0 && bytes ? bytes / (size_t) (l.cells / l.page_size) : 0;
    stride = i < 4 && st.page_mul > 1 && st.kv_group != nullptr ? page * (size_t) st.page_mul : page;
}
} // namespace

static bool capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, size_t& bytes, std::string& error, size_t* full_segments,
                          bool compact_growth = false, std::vector<size_t>* segments = nullptr) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i], compact_growth);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    if (segments)
        for (size_t n : sizes)
            while (n) {
                const size_t take = std::min(n, ConversationBuffer::segment_bytes);
                segments->push_back(take);
                n -= take;
            }
    if (full_segments)
        for (const size_t n : sizes) *full_segments += n / ConversationBuffer::segment_bytes;
    return true;
}

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error, bool compact_growth) {
    return capture_bytes(image, st, g, upto, index, bytes, error, nullptr, compact_growth);
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t* full_segments, std::vector<size_t>* segments) {
    size_t bytes = 0;
    std::string error;
    return capture_bytes({}, st, g, upto, index, bytes, error, full_segments, false, segments) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes, ConversationSegmentPool* pool, bool compact_growth) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    image.held_from = -1;   // a draft store's save sets it
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / xolotl::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize_for_overwrite(sizes[i], pool, compact_growth);   // every new byte is copied in below
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return paged_transfer(false, src[i], page, stride, p, n, at, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    return conversation_kv_validate(image, {image.k.size(), image.v.size(), image.k_scale.size(), image.v_scale.size(),
                                            image.pooled.size()}, st, g, upto, index, error);
}

bool conversation_kv_validate(const ConversationKv& image, const std::array<uint64_t, 5>& payload, const QsaState& st,
                              const ModelGeometry& g, int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < sizes.size(); ++i)
        if (payload[i] != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

bool conversation_kv_source(ConversationKvSource& out, const QsaState& st, const ModelGeometry& g, int64_t upto,
                            bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error) || !backed(st, l, error)) return false;
    out.format = l.format;
    out.cells = l.cells;
    out.heads = g.n_head_kv;
    out.head_dim = g.head_dim;
    out.page_size = l.page_size;
    out.pooled_rows = l.pooled_rows;
    out.idx_dim = g.idx_key_dim;
    out.held_from = -1;   // a draft store's source sets it
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !src[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        void* p = src[i];
        out.parts[i].size = sizes[i];
        out.parts[i].view = nullptr;
        out.parts[i].read = [p, page, stride](uint64_t o, uint8_t* d, uint64_t n) {
            std::string e;   // a reader reports a failed copy alone
            return paged_transfer(false, p, page, stride, d, n, o, e);
        };
    }
    return true;
}

ConversationBytes conversation_bytes_over_ring(ConversationBytes base, const void* ring, uint64_t page_bytes,
                                               uint64_t pitch, int64_t ring_pages, int64_t first, int64_t last) {
    const uint8_t* r = static_cast<const uint8_t*>(ring);
    const uint64_t lo = (uint64_t) std::max<int64_t>(first, 0) * page_bytes;
    const uint64_t hi = std::min<uint64_t>((uint64_t) std::max<int64_t>(last, 0) * page_bytes, base.size);
    if (r == nullptr || page_bytes == 0 || ring_pages <= 0 || lo >= hi) return base;
    ConversationBytes b;
    b.size = base.size;
    b.read = [read = std::move(base.read), r, lo, hi, page_bytes, pitch, ring_pages](uint64_t o, uint8_t* d, uint64_t n) {
        if ((o < lo || o + n > hi) && !read(o, d, n)) return false;   // what the ring does not cover
        for (uint64_t at = std::max(o, lo), end = std::min(o + n, hi); at < end;) {
            const uint64_t page = at / page_bytes, in = at % page_bytes, c = std::min(end - at, page_bytes - in);
            const uint8_t* from = r + (page % (uint64_t) ring_pages) * pitch + in;
            if (device_copy(d + (at - o), from, c, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            at += c;
        }
        return true;
    };
    return b;
}

namespace {
// After the authoritative pools are written: the resident copies refill from them before any attention reads.
bool settle_resident(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    if (st.kv_mode == 1) xolotl::kernels::kv_stream_reset(st.map, nullptr);
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = xolotl::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        xolotl::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !backed(st, l, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i) {
        size_t page = 0, stride = 0;
        page_span(st, l, src[i]->size(), i, page, stride);
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return paged_transfer(true, dst[i], page, stride, const_cast<uint8_t*>(p), n, at, error);
            })) return false;
    }
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_restore(ConversationKvRead& kv, const std::vector<ConversationKvTarget>& targets,
                             const ModelGeometry& g, int64_t upto, std::string& error) {
    const size_t n = targets.size();
    if (kv.layers() != n) { error = "conversation snapshot: invalid K/V layer count"; return false; }
    std::vector<std::array<void*, 5>> dst(n);
    std::vector<std::array<size_t, 5>> sizes(n), page(n), stride(n);
    for (size_t j = 0; j < n; ++j) {
        const QsaState& st = *targets[j].state;
        Layout l{};
        if (!layout(st, g, upto, targets[j].include_index, l, error) || !valid(st, l, upto, error) ||
            !backed(st, l, error))
            return false;
        dst[j] = pools(st);
        sizes[j] = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
        for (size_t i = 0; i < sizes[j].size(); ++i) {
            if (kv.bytes(j, (int) i) != sizes[j][i]) {
                error = "conversation snapshot: invalid K/V payload size";
                return false;
            }
            if (sizes[j][i] && !dst[j][i]) {
                error = "conversation snapshot: missing target state buffer";
                return false;
            }
            page_span(st, l, sizes[j][i], i, page[j][i], stride[j][i]);
        }
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { error = "conversation snapshot: no current device"; return false; }
    const ConversationKvSink sink = [&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
        if (layer >= n || part < 0 || part >= 5) return false;
        const size_t size = sizes[layer][(size_t) part];
        if (offset > size || bytes > size - offset) return false;
        progress_beat();   // the serve watchdog: a long conversation's K/V is still arriving
        // the read's threads copy into this device's buffers
        std::string e;   // the sink reports a failed copy alone
        const size_t p = (size_t) part;
        return cudaSetDevice(device) == cudaSuccess &&
               paged_transfer(true, dst[layer][p], page[layer][p], stride[layer][p], const_cast<uint8_t*>(src), bytes,
                              offset, e);
    };
    if (!kv.read(sink, error)) return false;
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    }
    for (size_t j = 0; j < n; ++j)
        if (!settle_resident(*targets[j].state, g, upto, error)) return false;
    return true;
}

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, bool index,
                          std::string& error) {
    Layout a{}, b{};
    if (!layout(from, g, upto, index, a, error) || !valid(from, a, upto, error) || !backed(from, a, error) ||
        !layout(to, g, upto, index, b, error) || !valid(to, b, upto, error) || !backed(to, b, error))
        return false;
    if (a.format != b.format || a.cells != b.cells || a.pooled_rows != b.pooled_rows || a.page_size != b.page_size ||
        a.data != b.data || a.scales != b.scales || a.pooled != b.pooled || a.value_data != b.value_data ||
        a.value_scales != b.value_scales) {
        error = "conversation snapshot: the two sessions' K/V layouts differ";
        return false;
    }
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
        size_t page = 0, from_stride = 0, to_stride = 0;
        page_span(from, a, sizes[i], i, page, from_stride);
        page_span(to, b, sizes[i], i, page, to_stride);
        if (from_stride == page && to_stride == page) {
            if (!transfer(dst[i], src[i], sizes[i], error)) return false;
        } else if (sizes[i]) {   // pages of the shared ranges are apart: the pages copy as one 2-D copy
            const cudaError_t e = cudaMemcpy2D(dst[i], to_stride, src[i], from_stride, page, sizes[i] / page, cudaMemcpyDefault);
            if (e != cudaSuccess) { error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e); return false; }
        }
    }
    return settle_resident(to, g, upto, error);
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash, size_t page = 0,
                       size_t stride = 0, size_t base = 0) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!paged_transfer(false, const_cast<void*>(device), page, stride, buffer.data(), n, base + offset, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i) {
        size_t page = 0, stride = 0;
        Layout l{};
        if (!layout(st, g, upto, index, l, error)) return false;
        page_span(st, l, saved[i]->size(), i, page, stride);
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(authoritative[i], p, n, true, page, stride, at);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

} // namespace xolotl::core
