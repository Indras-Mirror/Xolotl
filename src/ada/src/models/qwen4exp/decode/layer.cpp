// src/models/qwen4exp/decode/layer.cpp - the QSA layer's state: KV layout and pools, prompt layout, cell copy, attention pools.
#include "xolotl/core/device_copy.hpp"
#include "layer_internal.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/decode/kv_arena.hpp"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/models/qwen4exp/kernels/gdn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q8.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/kernels/quantize_act.hpp"
#include "xolotl/models/qwen4exp/kernels/rope.hpp"
#include "xolotl/models/qwen4exp/kernels/router_top10.hpp"
#include "xolotl/models/qwen4exp/kernels/s2_gemv_q8.hpp"
#include "xolotl/models/qwen4exp/kernels/s_gemv.hpp"
#include "xolotl/models/qwen4exp/kernels/shared_expert.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/native_moe.hpp"
#include "xolotl/models/qwen4exp/kernels/native_gdn.hpp"
#include "xolotl/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
#include "xolotl/models/qwen4exp/kernels/native_router.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/models/qwen4exp/kernels/mrope.hpp"
#include "xolotl/models/qwen4exp/kernels/native_rope.hpp"
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include "xolotl/models/qwen4exp/kernels/cvec.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/fused_gdn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_select.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include "xolotl/log.hpp"
namespace xolotl::core {
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_fp4 = false, g_kv_hybrid = false, g_kv_k8v5 = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_fp4(bool enabled) { g_kv_q4 = g_kv_fp4 = enabled; }
bool qsa_kv_fp4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
void qsa_set_kv_k8v5(bool enabled) { g_kv_k8v5 = enabled; }
bool qsa_kv_k8v5() { return g_kv_k8v5; }
// ================================ the QSA mixer ================================
namespace {
// KV streaming: 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
uint64_t g_kv_host_bytes = 0;
// the elastic KV's floor (0: off)
int64_t g_kv_elastic = 0;
bool g_kv_lazy = false;
bool g_kv_external = false;   // the K/V pool arrays of a whole state are the caller's
QsaKvGroup* g_kv_group = nullptr;

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else if (g_kv_resident > 0) {
        const int64_t r = (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
// A state is elastic when the process asks for it and its K/V is whole in VRAM: the K/V pools, the indexer's pooled
// keys and the rope tables then live in the state's arena, backed by prefix.  The pooled keys are one row per
// idx_block cells, so they page with the K/V only when a page holds a whole number of rows.
bool kv_elastic_layout(const QsaShapes& s, const KvPlan& p) { return p.mode == 0 && s.idx_block > 0 && s.page_size % s.idx_block == 0; }
bool kv_elastic_state(const QsaShapes& s, const KvPlan& p) { return g_kv_elastic > 0 && kv_elastic_layout(s, p); }
/// An elastic state's K/V pool arrays, the row bytes of each a page, in the format its flags say.
std::vector<uint64_t> kv_page_bytes(const QsaShapes& s, bool hybrid, bool k8v5, bool q4, bool int8) {
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / xolotl::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4_row = xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (hybrid) return {code, scale, pr * q4_row};
    if (k8v5) return {pr * xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim), pr * xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim)};
    if (q4) return {pr * q4_row, pr * q4_row};
    if (int8) return {code, code, scale, scale};
    return {code * 2, code * 2};
}

// Under streamed K/V (mode 1), the fixed L1 K/V pools stay at n_slots, while the indexer's pooled keys and the rope
// tables still scale with max_cells and live in the state's elastic arena, mapped by prefix.
bool kv_elastic_index(const QsaShapes& s, const KvPlan& p) {
    return p.mode == 1 && s.idx_block > 0 && s.page_size % s.idx_block == 0;
}
// A whole-in-VRAM state's page table is the identity (logical page p at p * page_mul) and nothing writes it: one table per
// (device, pages, multiplier) serves every such state of the process, so a session's layers and all its slots read one
// table and a long context does not cost a table per layer of every slot.  Null when the device has no memory for it.
int32_t* identity_page_table(int64_t pages, int64_t mul) {
    static std::mutex mu;
    static std::map<std::tuple<int, int64_t, int64_t>, int32_t*> tables;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const std::lock_guard<std::mutex> lock(mu);
    int32_t*& t = tables[{dev, pages, mul}];
    if (t != nullptr) return t;
    std::vector<int32_t> tab((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) (i * mul);
    if (cudaMalloc((void**) &t, std::max<size_t>(tab.size() * 4, 4)) != cudaSuccess) {
        (void) cudaGetLastError();
        t = nullptr;
        return nullptr;
    }
    xolotl::core::device_copy(t, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    return t;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool k8v5, bool hybrid, bool int8) {
    if (k8v5) {   // K8V5: the rotated Q8_0 K blocks plus the rotated Q5_1 V blocks (kv_k8v5.hpp)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * xolotl::kernels::kv_k8v5_bytes_per_head((int) s.head_dim) + 64;
    }
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / xolotl::kernels::KV_Q8_GROUP) * 2 +
               rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * xolotl::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * xolotl::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
int64_t qsa_kv_resident_min() { return 20480; }
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

uint64_t qsa_kv_floor_bytes(const ModelGeometry& g, int64_t max_cells, int64_t states, bool owns_rope, uint64_t gran, int64_t cells,
                            bool draft, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    if (states <= 0 || !kv_elastic_layout(s, p)) return 0;
    // the format as qsa_state_init sets it: the main layers' (ring_cells 0), or the drafter's (MtpDrafter::load: INT8 for
    // K8V4 and K8V5, never grouped)
    const bool hybrid = !draft && g_kv_hybrid, k8v5 = !draft && !hybrid && g_kv_k8v5, q4 = !hybrid && !k8v5 && g_kv_q4,
               int8 = !hybrid && !k8v5 && !g_kv_q4 && (g_kv_int8 || (draft && (g_kv_hybrid || g_kv_k8v5)));
    const std::vector<uint64_t> kv = kv_page_bytes(s, hybrid, k8v5, q4, int8);
    const auto arr = [&](uint64_t pb, uint64_t tail) { return KvArena::array_bytes(pb, tail, p.pages, s.page_size, 0, gran, cells); };
    // the pool arrays share one range when every size of page has the same count (the session's QsaKvGroup)
    std::vector<uint64_t> sizes;
    std::vector<int64_t> per;
    for (uint64_t b : kv) {
        size_t i = 0;
        while (i < sizes.size() && sizes[i] != b) ++i;
        if (i == sizes.size()) { sizes.push_back(b); per.push_back(0); }
        ++per[i];
    }
    bool grouped = !draft;
    for (int64_t n : per) grouped = grouped && n == per[0];
    const uint64_t row = (uint64_t) s.idx_dim * 4, rope_row = (uint64_t) (s.n_rot / 2) * 4;
    const bool pooled_grouped = grouped && s.page_size == s.idx_block;
    uint64_t b = 0;
    if (grouped) {
        for (uint64_t sz : sizes) b += arr(sz * (uint64_t) (states * per[0]), 0);
        if (pooled_grouped) b += arr(row * (uint64_t) states, 2 * row * (uint64_t) states);
    } else {
        for (uint64_t pb : kv) b += (uint64_t) states * arr(pb, 0);
    }
    if (!pooled_grouped) b += (uint64_t) states * arr((uint64_t) (s.page_size / s.idx_block) * row, 2 * row);
    if (owns_rope) b += 2 * arr((uint64_t) s.page_size * rope_row, 0);
    return b;
}

uint64_t qsa_state_host_bytes(const ModelGeometry& g, int64_t max_cells, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    if (p.mode == 0) return 0;
    // the state's format as qsa_state_init sets it (a hybrid K8V4 state never streams)
    const int fmt = g_kv_k8v5 ? xolotl::kernels::kKvK8V5
                  : g_kv_q4   ? xolotl::kernels::kKvQ4
                  : g_kv_int8 ? xolotl::kernels::kKvInt8
                              : xolotl::kernels::kKvF16;
    return (uint64_t) p.pages * xolotl::kernels::kv_block_bytes(s, fmt) + 4 * 256;
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    return qsa_state_bytes(g, max_cells, with_rope, ring_cells, g_kv_elastic > 0);
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells, bool elastic_kv) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    const bool elastic = elastic_kv && kv_elastic_layout(s, p);
    const bool elastic_any = elastic || (elastic_kv && kv_elastic_index(s, p));
    if (!elastic && !(g_kv_external && p.mode == 0))
        n += kv_pool_bytes(s, p.slots, g_kv_k8v5 && ring_cells <= 0, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    if (p.mode != 0) n += (uint64_t) p.pages * 4;                              // page_table (whole: the shared identity)
    if (p.mode == 1) n += xolotl::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                         // tail
    n += (uint64_t) s.idx_dim * 4;                                             // dead
    if (!elastic_any) n += (uint64_t) p.pooled_rows * s.idx_dim * 4;           // pooled
    n += 16;                                                                   // block_pos
    if (with_rope && !elastic_any) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;   // cos + sin tables
    n += xolotl::kernels::qsa_step_bytes();                                    // counts
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // core/mtp/load.cpp).
    if (g_kv_hybrid && ring_cells <= 0) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    // K8V5, main layers only (the drafter's state is created with the global off and INT8 on - mtp/load.cpp).
    if (g_kv_k8v5) {
        if (ring_cells > 0) {
            xolotl::log::error("xolotl", "K8V5 KV does not support a KV ring");
            return 0;
        }
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;   // K8V4 rotates only V (below); K8V5 rotates K, V and Q
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    st.kv_arena = nullptr;
    std::vector<uint8_t> rope_cos_host, rope_sin_host;   // the rope table, kept to fill the arena as it grows
    const bool elastic_kv = kv_elastic_state(s, p);
    const bool elastic_any = elastic_kv || (g_kv_elastic > 0 && kv_elastic_index(s, p));
    if (elastic_any) {
        // the same arrays, each in its own reserved range: per page, the row bytes of each array (K/V only when whole)
        std::vector<uint64_t> page_bytes, kv_pb;
        std::string err;
        std::vector<int> tenant;   // the array's group (index into group->page_bytes), when grouped
        std::vector<int64_t> tenant_at;
        QsaKvGroup* grp = g_kv_group;
        if (elastic_kv) {
            page_bytes = kv_page_bytes(s, st.kv_hybrid, st.kv_k8v5, st.kv_q4, st.kv_int8);
            kv_pb = page_bytes;
            // the pool arrays of a session's states share one range when they interleave evenly: every size of page takes the
            // same number of tenants (the page table's multiplier), array i of the state tenant t of its size's group
            tenant.assign(kv_pb.size(), -1);
            tenant_at.assign(kv_pb.size(), 0);
            if (grp != nullptr && !grp->refused && grp->layers > 0 && p.mode == 0 && ring_cells <= 0) {
                if (grp->arena == nullptr) {
                    std::vector<uint64_t> sizes;
                    std::vector<int64_t> per;
                    for (uint64_t b : kv_pb) {
                        size_t gi = 0;
                        while (gi < sizes.size() && sizes[gi] != b) ++gi;
                        if (gi == sizes.size()) { sizes.push_back(b); per.push_back(0); }
                        ++per[gi];
                    }
                    bool even = true;
                    for (int64_t n : per) even = even && n == per[0];
                    if (!even) grp->refused = true;
                    else {
                        std::vector<uint64_t> stride;
                        for (uint64_t b : sizes) stride.push_back(b * (uint64_t) (grp->layers * per[0]));
                        std::vector<uint64_t> tails(stride.size(), 0);
                        // the layers' pooled indexer keys, a row of each layer every page (two spare rows of each past the last)
                        const bool pooled_rows = s.page_size == s.idx_block;
                        if (pooled_rows) {
                            const uint64_t prow = (uint64_t) s.idx_dim * 4 * (uint64_t) grp->layers;
                            stride.push_back(prow);
                            tails.push_back(2 * prow);
                        }
                        KvArena* ga = new KvArena();
                        if (!ga->open(stride, pages, s.page_size, err, tails)) {
                            xolotl::log::error("xolotl", "elastic KV: %s", err.c_str());
                            delete ga;
                            return 0;
                        }
                        ga->set_extent_cells(g_kv_elastic);
                        grp->arena = ga;
                        grp->mul = grp->layers * per[0];
                        grp->page_bytes = sizes;
                        grp->taken.assign(sizes.size(), 0);
                        grp->pooled = pooled_rows ? (int) sizes.size() : -1;
                        grp->pooled_taken = 0;
                    }
                }
                if (!grp->refused) {
                    std::vector<int64_t> now = grp->taken;
                    bool fits = true;
                    for (size_t i = 0; i < kv_pb.size(); ++i) {
                        size_t gi = 0;
                        while (gi < grp->page_bytes.size() && grp->page_bytes[gi] != kv_pb[i]) ++gi;
                        if (gi == grp->page_bytes.size() || now[gi] >= grp->mul) { fits = false; break; }
                        tenant[i] = (int) gi;
                        tenant_at[i] = now[gi]++;
                    }
                    if (!fits) {
                        xolotl::log::error("xolotl", "elastic KV: a state's pool arrays do not fit the session's shared range");
                        return 0;
                    }
                    grp->taken = now;
                }
            }
        }
        const size_t n_kv = kv_pb.size();
        const bool grouped = elastic_kv && grp != nullptr && !grp->refused && grp->arena != nullptr && !tenant.empty() && tenant[0] >= 0;
        // the indexer's pooled keys (one row per idx_block cells, two spare rows past the last block): a tenant of the
        // group's interleaved range, or this state's own; then, for the state that owns the rope table, its cos and sin rows
        const uint64_t row = (uint64_t) s.idx_dim * 4, rope_row = (uint64_t) (s.n_rot / 2) * 4;
        const bool pooled_grouped = grouped && grp->pooled >= 0;
        if (pooled_grouped && grp->pooled_taken >= grp->layers) {
            xolotl::log::error("xolotl", "elastic KV: a state's pooled keys do not fit the session's shared range");
            return 0;
        }
        const int64_t pooled_tenant = pooled_grouped ? grp->pooled_taken++ : -1;
        if (grouped) page_bytes.clear();   // the pool arrays are the group's; this state's own ranges are the rest
        const size_t n_own = grouped ? 0 : n_kv;
        std::vector<uint64_t> tails(page_bytes.size(), 0);
        if (!pooled_grouped) {
            page_bytes.push_back((uint64_t) (s.page_size / s.idx_block) * row);
            tails.push_back(2 * row);
        }
        const size_t rope_at = page_bytes.size();   // the cos array (sin follows), when this state owns the table
        if (share_rope == nullptr) {
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            tails.resize(page_bytes.size(), 0);
        }
        // the table is built on the host (as below) and kept by the arena, which fills each page it maps from it
        if (share_rope == nullptr) {
            rope_cos_host.resize((size_t) max_cells * rope_row);
            rope_sin_host.resize((size_t) max_cells * rope_row);
            xolotl::kernels::build_rope_table((int) s.n_rot, xolotl::kernels::rope_scaling(), (int) max_cells,
                                              (float*) rope_cos_host.data(), (float*) rope_sin_host.data());
        }
        // a state whose arrays are all the group's has no range of its own
        KvArena* a = page_bytes.empty() ? nullptr : new KvArena();
        if (a != nullptr && !a->open(page_bytes, pages, s.page_size, err, tails)) {
            xolotl::log::error("xolotl", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (share_rope == nullptr) {
            a->set_contents(rope_at, std::move(rope_cos_host));
            a->set_contents(rope_at + 1, std::move(rope_sin_host));
        }
        // mapped on the floor's grid: a deep request's pages go back to a shallower one, or to a streamed slot pool
        if (a != nullptr) a->set_extent_cells(g_kv_elastic);
        if (a != nullptr && !g_kv_lazy && !a->map(std::min(g_kv_elastic, max_cells), err)) {
            xolotl::log::error("xolotl", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (grouped) {
            st.kv_group = grp->arena;
            st.page_mul = grp->mul;
            if (!g_kv_lazy && !grp->arena->map(std::min(g_kv_elastic, max_cells), err)) {
                xolotl::log::error("xolotl", "elastic KV: %s", err.c_str());
                delete a;
                return 0;
            }
        }
        // array i of the pool arrays: this state's own range, or its tenant of the group's
        const auto pool_array = [&](size_t i) -> uint8_t* {
            return grouped ? grp->arena->array((size_t) tenant[i]) + (uint64_t) tenant_at[i] * kv_pb[i] : a->array(i);
        };
        st.kv_arena = a;
        if (pooled_grouped) {
            st.idx_pooled = (float*) (grp->arena->array((size_t) grp->pooled) + (uint64_t) pooled_tenant * row);
            st.idx_pooled_stride = s.idx_dim * grp->layers;
        } else {
            st.idx_pooled = (float*) a->array(n_own);
            st.idx_pooled_stride = s.idx_dim;
        }
        if (share_rope == nullptr) {
            st.cos_tab = (float*) a->array(rope_at);
            st.sin_tab = (float*) a->array(rope_at + 1);
        }
        if (elastic_kv) {
            if (st.kv_hybrid) {
                st.k_q = (int8_t*) pool_array(0); st.k_scale = (uint16_t*) pool_array(1); st.v_q4 = pool_array(2);
            } else if (st.kv_k8v5) {
                st.k_q80 = pool_array(0); st.v_q51 = pool_array(1);
            } else if (st.kv_q4) {
                st.k_q4 = pool_array(0); st.v_q4 = pool_array(1);
            } else if (st.kv_int8) {
                st.k_q = (int8_t*) pool_array(0); st.v_q = (int8_t*) pool_array(1);
                st.k_scale = (uint16_t*) pool_array(2); st.v_scale = (uint16_t*) pool_array(3);
            } else {
                st.k_pool = (uint16_t*) pool_array(0); st.v_pool = (uint16_t*) pool_array(1);
            }
        }
    }
    if (!elastic_kv && !(g_kv_external && p.mode == 0)) {
        if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_k8v5) {
        st.k_q80 = c.take<uint8_t>(rows * k80_row);
        st.v_q51 = c.take<uint8_t>(rows * q51_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
        st.v_scale = c.take<uint16_t>(rows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    }
    st.page_table = p.mode == 0 ? identity_page_table(pages, st.page_mul) : c.take<int32_t>((uint64_t) pages);
    if (st.page_table == nullptr) {
        xolotl::log::error("xolotl", "QSA state: no device memory for the %lld-page table", (long long) pages);
        qsa_state_release(st);
        return 0;
    }
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = xolotl::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) xolotl::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    if (!elastic_any) {
        st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
        st.idx_pooled_stride = s.idx_dim;
    }
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else if (!elastic_any) {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) xolotl::kernels::kStepCount);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (cudaHostAlloc((void**) &st.host_step, xolotl::kernels::qsa_step_bytes(),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        qsa_state_release(st);
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = xolotl::kernels::KvHostPools{};
    if (p.mode != 0) {
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        const uint64_t bytes = qsa_state_host_bytes(g, max_cells, ring_cells);
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if (cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            if (h != nullptr) cudaFreeHost(h);
            qsa_state_release(st);
            // the driver may pin only a small amount of host memory in all, which is less than a long context of
            // 8-bit KV needs
            if (p.mode == 1) xolotl::log::error("xolotl", "KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far) - lower the context, or run without --kv-resident)", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes / 1073741824.0);
            return 0;
        }
        st.host_pinned = h;
        g_kv_host_bytes += bytes;
        Cursor hc{d};
        if (st.kv_hybrid) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_k8v5) {
            st.host.k_q80 = hc.take<uint8_t>(hrows * k80_row);
            st.host.v_q51 = hc.take<uint8_t>(hrows * q51_row);
        } else if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.v_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
            st.host.v_scale = hc.take<uint16_t>(hrows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP));
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr) {
        if (!elastic_any) {   // an elastic state's arena is filled from the table as it maps
            std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
            xolotl::kernels::build_rope_table((int) s.n_rot, xolotl::kernels::rope_scaling(), (int) max_cells,
                                              hc.data(), hs.data());
            xolotl::core::device_copy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
            xolotl::core::device_copy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        }
        st.owns_rope = true;
        if (s.n_rot == 64)   // the native and prompt-path rope kernels read it (mrope.hpp)
            xolotl::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, xolotl::kernels::rope_scaling());
    }
    // a whole state's page table is the shared IDENTITY (identity_page_table), the simplest legal mapping; a streamed
    // state starts with nothing resident, a ring at `block % n_slots`.  A lazy slot's arena is not backed yet;
    // `slot_state_remap` initializes its page tables when the slot is first backed.
    if (!g_kv_lazy) {
        if (p.mode == 1) {
            xolotl::kernels::kv_stream_reset(st.map, nullptr);
        } else if (p.mode == 2) {
            xolotl::kernels::kv_ring_table(st.page_table, pages, p.slots, nullptr);
        }
    }
    cudaDeviceSynchronize();
    return c.used;
}

void qsa_set_kv_elastic(int64_t floor_cells) { g_kv_elastic = floor_cells > 0 ? floor_cells : 0; }
int64_t qsa_kv_elastic() { return g_kv_elastic; }
void qsa_set_kv_lazy(bool lazy) { g_kv_lazy = lazy; }
void qsa_set_kv_external(bool external) { g_kv_external = external; }
bool qsa_kv_external() { return g_kv_external; }
void qsa_set_kv_group(QsaKvGroup* group) { g_kv_group = group; }

void qsa_state_release(QsaState& st) {
    delete st.kv_arena;
    st.kv_arena = nullptr;
    if (st.host_step != nullptr) { cudaFreeHost(st.host_step); st.host_step = nullptr; }
    if (st.host_pos != nullptr) { cudaFreeHost(st.host_pos); st.host_pos = nullptr; }
    if (st.host_pinned != nullptr) {
        cudaFreeHost(st.host_pinned);
        st.host_pinned = nullptr;
        st.host = xolotl::kernels::KvHostPools{};
    }
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // elastic: only the backed pages (the rest has no memory; mapping more zeroes it); streamed K/V always uses n_slots
    const int64_t pages = st.kv_mode != 0 ? st.n_slots
                        : st.kv_group != nullptr ? st.kv_group->cells() / s.page_size
                        : st.kv_arena != nullptr ? st.kv_arena->cells() / s.page_size : st.n_slots;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    // an array of `row` bytes a row: contiguous, or a tenant of the session's range (one page's bytes every page_mul pages')
    const auto clear = [&](void* at, size_t row) {
        if (st.page_mul > 1 && st.kv_group != nullptr)
            cudaMemset2DAsync(at, (size_t) st.page_mul * s.n_head_kv * s.page_size * row, 0, (size_t) s.n_head_kv * s.page_size * row,
                              (size_t) pages, cs);
        else cudaMemsetAsync(at, 0, rows * row, cs);
    };
    if (st.kv_hybrid) {
        clear(st.k_q, s.head_dim);
        clear(st.k_scale, s.head_dim / xolotl::kernels::KV_Q8_GROUP * 2);
        clear(st.v_q4, xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_k8v5) {
        clear(st.k_q80, xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim));
        clear(st.v_q51, xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim));
    } else if (st.kv_q4) {
        clear(st.k_q4, xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim));
        clear(st.v_q4, xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_int8) {
        clear(st.k_q, s.head_dim);
        clear(st.v_q, s.head_dim);
        clear(st.k_scale, s.head_dim / xolotl::kernels::KV_Q8_GROUP * 2);
        clear(st.v_scale, s.head_dim / xolotl::kernels::KV_Q8_GROUP * 2);
    } else {
        clear(st.k_pool, s.head_dim * 2);
        clear(st.v_pool, s.head_dim * 2);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) xolotl::kernels::kv_stream_reset(st.map, stream);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    // elastic: the pooled rows of the backed pages and the spare rows past them (mapping more zeroes the rest)
    const KvArena* pooled_in = st.idx_pooled_stride != s.idx_dim ? st.kv_group : st.kv_arena;   // the range backing them
    const int64_t pooled_rows =
        pooled_in != nullptr ? std::min(st.idx_pooled_rows, pooled_in->cells() / s.idx_block + 2) : st.idx_pooled_rows;
    cudaMemset2DAsync(st.idx_pooled, (size_t) st.idx_pooled_stride * 4, 0, (size_t) s.idx_dim * 4, (size_t) pooled_rows, cs);
}

namespace {
// The prompt-time state's layout, the pool part as qsa_state_init's whole-in-VRAM one
uint64_t qsa_prompt_layout(const ModelGeometry& g, int64_t max_cells, uint8_t* base, QsaState& st) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    Cursor c{base};
    st = QsaState{};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    if (g_kv_hybrid) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    if (g_kv_k8v5) {
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;
    st.kv_mode = 0;
    st.n_slots = pages;
    const uint64_t rows = (uint64_t) pages * s.n_head_kv * s.page_size;
    const uint64_t q4_row = xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    const uint64_t scales = rows * (s.head_dim / xolotl::kernels::KV_Q8_GROUP);
    if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_k8v5) {
        st.k_q80 = c.take<uint8_t>(rows * k80_row);
        st.v_q51 = c.take<uint8_t>(rows * q51_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_scale = c.take<uint16_t>(scales);
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = pages;
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = max_cells / s.idx_block + 2;
    st.idx_pooled = c.take<float>((uint64_t) st.idx_pooled_rows * s.idx_dim);
    st.idx_pooled_stride = s.idx_dim;
    st.idx_block_pos = c.take<int32_t>(1);
    return c.used;
}
}  // namespace

uint64_t qsa_prompt_state_bytes(const ModelGeometry& g, int64_t max_cells) {
    QsaState st;
    return align_up16(qsa_prompt_layout(g, max_cells, reinterpret_cast<uint8_t*>(uint64_t{1} << 20), st)) + 256;
}

uint64_t qsa_prompt_state_carve(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st) {
    return qsa_prompt_layout(g, max_cells, (uint8_t*) base, st);
}

void qsa_prompt_state_clear(const QsaState& st, const ModelGeometry& g, void* stream) {
    qsa_state_zero(st, g, stream);
    xolotl::kernels::kv_ring_table(st.page_table, st.n_pages, st.n_slots, stream);   // n_slots == n_pages: the identity
}

bool qsa_state_copy_cells(QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cell0, int64_t cell1,
                          const DeviceCopy& copy, std::string& err, const DeviceCopy2D& copy_2d) {
    const QsaShapes s = qsa_shapes(g);
    if (dst.kv_mode == 2 || src.kv_mode == 2 || (dst.kv_mode == 1 && !dst.host.present()) ||
        (src.kv_mode == 1 && !src.host.present()) || dst.kv_int8 != src.kv_int8 || dst.kv_q4 != src.kv_q4 ||
        dst.kv_hybrid != src.kv_hybrid || dst.kv_k8v5 != src.kv_k8v5) {
        err = "a QSA state copy needs two states of one format, each whole in VRAM or streamed";
        return false;
    }
    if (cell0 < 0 || cell1 < cell0 || cell1 > dst.max_cells || cell1 > src.max_cells) {
        err = "a QSA state copy past a state's cells";
        return false;
    }
    if (cell1 == cell0) return true;
    // the pools, page by page: each array holds a page's rows (kv heads x page cells) back to back
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / xolotl::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80 = pr * xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51 = pr * xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    // a streamed state's cells are its host copy, which has the identity layout of a whole pool; a non-streamed
    // elastic grouped state (QsaKvGroup, page_mul > 1) stores logical page p at offset p * page_mul * page_bytes
    const bool dh = dst.kv_mode == 1, sh = src.kv_mode == 1;
    const uint64_t dst_mul = (!dh && dst.page_mul > 1 && dst.kv_group != nullptr) ? (uint64_t) dst.page_mul : 1;
    const uint64_t src_mul = (!sh && src.page_mul > 1 && src.kv_group != nullptr) ? (uint64_t) src.page_mul : 1;
    struct Arr { void* d; const void* s; uint64_t page; };
    std::vector<Arr> arrs;
    if (src.kv_hybrid)
        arrs = {{dh ? dst.host.k_q : dst.k_q, sh ? src.host.k_q : src.k_q, code},
                {dh ? dst.host.k_scale : dst.k_scale, sh ? src.host.k_scale : src.k_scale, scale},
                {dh ? dst.host.v_q4 : dst.v_q4, sh ? src.host.v_q4 : src.v_q4, q4}};
    else if (src.kv_k8v5)
        arrs = {{dh ? dst.host.k_q80 : dst.k_q80, sh ? src.host.k_q80 : src.k_q80, k80},
                {dh ? dst.host.v_q51 : dst.v_q51, sh ? src.host.v_q51 : src.v_q51, q51}};
    else if (src.kv_q4)
        arrs = {{dh ? dst.host.k_q4 : dst.k_q4, sh ? src.host.k_q4 : src.k_q4, q4},
                {dh ? dst.host.v_q4 : dst.v_q4, sh ? src.host.v_q4 : src.v_q4, q4}};
    else if (src.kv_int8)
        arrs = {{dh ? dst.host.k_q : dst.k_q, sh ? src.host.k_q : src.k_q, code},
                {dh ? dst.host.v_q : dst.v_q, sh ? src.host.v_q : src.v_q, code},
                {dh ? dst.host.k_scale : dst.k_scale, sh ? src.host.k_scale : src.k_scale, scale},
                {dh ? dst.host.v_scale : dst.v_scale, sh ? src.host.v_scale : src.v_scale, scale}};
    else
        arrs = {{dh ? dst.host.k_pool : dst.k_pool, sh ? src.host.k_pool : src.k_pool, code * 2},
                {dh ? dst.host.v_pool : dst.v_pool, sh ? src.host.v_pool : src.v_pool, code * 2}};
    const int64_t p0 = cell0 / s.page_size, p1 = (cell1 + s.page_size - 1) / s.page_size;
    bool ok = true;
    for (const Arr& a : arrs) {
        const size_t dst_pitch = (size_t) (a.page * dst_mul);
        const size_t src_pitch = (size_t) (a.page * src_mul);
        uint8_t* dp = (uint8_t*) a.d + (size_t) p0 * dst_pitch;
        const uint8_t* sp = (const uint8_t*) a.s + (size_t) p0 * src_pitch;
        if (dst_mul == 1 && src_mul == 1) {
            ok = ok && copy(dp, sp, (uint64_t) (p1 - p0) * a.page);
        } else if (copy_2d) {
            ok = ok && copy_2d(dp, dst_pitch, sp, src_pitch, (size_t) a.page, (size_t) (p1 - p0));
        } else {
            for (int64_t p = 0; ok && p < p1 - p0; ++p)
                ok = copy(dp + (size_t) p * dst_pitch, sp + (size_t) p * src_pitch, a.page);
        }
    }
    // the pooled keys of the blocks the cells reach and the spare row after them, the tail, the spare, the block position
    const uint64_t row = (uint64_t) s.idx_dim * 4;
    const int64_t r0 = cell0 / s.idx_block;
    const int64_t r1 = std::min<int64_t>({cell1 / s.idx_block + 2, dst.idx_pooled_rows, src.idx_pooled_rows});
    if (r1 > r0) {
        float* dp = dst.idx_pooled + (size_t) r0 * dst.idx_pooled_stride;
        const float* sp = src.idx_pooled + (size_t) r0 * src.idx_pooled_stride;
        const size_t dpitch = (size_t) dst.idx_pooled_stride * 4, spitch = (size_t) src.idx_pooled_stride * 4;
        if (dpitch == row && spitch == row) ok = ok && copy(dp, sp, (uint64_t) (r1 - r0) * row);
        else if (copy_2d) ok = ok && copy_2d(dp, dpitch, sp, spitch, (size_t) row, (size_t) (r1 - r0));
        else
            for (int64_t r = 0; ok && r < r1 - r0; ++r)
                ok = copy((uint8_t*) dp + (size_t) r * dpitch, (const uint8_t*) sp + (size_t) r * spitch, row);
    }
    ok = ok && copy(dst.idx_tail, src.idx_tail, (uint64_t) (s.idx_block - 1) * row) &&
         copy(dst.idx_dead, src.idx_dead, row) && copy(dst.idx_block_pos, src.idx_block_pos, 4);
    if (!ok) err = "a QSA state copy could not be queued";
    return ok;
}

xolotl::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    xolotl::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_k8v5) { pools.k_q80 = st.k_q80; pools.v_q51 = st.v_q51; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; pools.kv_fp4 = st.kv_fp4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    xolotl::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = xolotl::kernels::qsa_selection_width(xolotl::kernels::kTopkMaxCells, s);    uint64_t n = 0;    n += (uint64_t) q8k_bytes(g.n_embd);    n += (uint64_t) (g.n_embd / 32) * 34;
// block_q8_0
n += (uint64_t) g.n_embd * 2;    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;    n += (uint64_t) g.n_head * g.head_dim * 4;    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;    n += (uint64_t) g.idx_key_dim * 4;    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;    n += (uint64_t) max_cells * 4;    n += (uint64_t) cap * 4;    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;    n += (uint64_t) g.n_head * g.head_dim * 4;
// attn
n += (uint64_t) g.n_head * g.head_dim * 2;
// attn16
n += (uint64_t) g.n_head * g.head_dim * 4;
// attn32
n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);
// attn_q8k
n += xolotl::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;
// attn_scratch
return align_up16(n) + 256;}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = xolotl::kernels::qsa_selection_width(xolotl::kernels::kTopkMaxCells, s);    Cursor c{(uint8_t*) base};    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);    b.cell_scores = c.take<float>((uint64_t) max_cells);    b.ids = c.take<int32_t>((uint64_t) cap);    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));    b.attn_scratch = c.take<float>(xolotl::kernels::qsa_decode_attn_scratch_floats(cap, s));    return c.used;}

}  // namespace xolotl::core
