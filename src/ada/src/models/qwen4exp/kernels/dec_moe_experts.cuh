// src/models/qwen4exp/kernels/dec_moe_experts.cuh - the grouped experts of a window: the shared tile state, the
// waits, the gate/up and down phases and the dispatch over the built formats (DM_GU_FMTS, DM_D_FMTS, DM_PAIRS, DM_MIX).
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "dec_moe_rows.cuh"

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

constexpr int kDmTileEnt = 12;            // entries of one group the down phase holds at a time (a group has at most one per token; more run as tiles)
constexpr int kDmSpan = 64;               // down rows per work item

constexpr int kDmTileEnt8 = 8;   // entries of one expert an item of the tensor-core experts takes (dm_tile_experts)

struct DmShared {
    alignas(16) uint32_t grid[2048];                       // the format's codebook grid (stage_iq_grid)
    alignas(16) block_q8_1 hq[kDmTileEnt * 20];             // one group's SwiGLU rows (20 q8_1 blocks: n_ff 640; n_ff 512 uses 16)
    alignas(16) float out[kDmTileEnt * kDmSpan];            // one item's rows per entry
    int32_t ids[kDmCap], kind[kDmCap], first[kDmCap], cnt[kDmCap], gstart[kDmCap], gidx[kDmCap], pos[kDmCap];
    int32_t start[kDmCap + 1], tok[kDmCap], dst[kDmCap];
    unsigned long long gptr[kDmCap];
    int32_t ng, ne;
    int32_t ntile;                                         // the tensor-core experts' tiles (dm_tile_experts)
    int32_t stop;                                          // this block left its ring (the window aborted)
};

// The tensor-core experts' tiles over sm's groups (a group's entries in tiles of kDmTileEnt8).
__device__ __forceinline__ int dm_tile_count(const DmShared& sm) {
    int t = 0;
    for (int g = 0; g < sm.ng; ++g) t += (sm.start[g + 1] - sm.start[g] + kDmTileEnt8 - 1) / kDmTileEnt8;
    return t;
}

// The peer's waits inside a window: the abort word (device), the record (mapped), the host's doorbell (its release:
// UINT32_MAX) and what a record names.
struct DmWatch {
    unsigned int* abort = nullptr;
    uint32_t* diag_m = nullptr;
    const volatile uint32_t* seq_m = nullptr;
    uint32_t* done_m = nullptr;
    uint32_t* mdone_m = nullptr;                           // the mixer's done word, or null
    uint32_t ring = 0;
    int layer = 0, n_tok = 0, n = 0;
    const int32_t* hdr_ids = nullptr;                      // the device copy of the ring's ids (the record's checksum)
};

__device__ __forceinline__ unsigned long long dm_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The first block to give up raises the abort word and writes the record: reason (1 a wait past kDmWaitLimitNs,
// 2 a group of more entries than tokens, 3 released by the host), ring, layer, tokens, block, phase (1 a down wait,
// 2 a grid barrier), group, count / wanted, the block's groups / entries, the group's entries, a checksum of the ids
// the block grouped and of the device header.  Thread 0 of a block calls it.
__device__ void dm_abort(const DmWatch& w, const DmShared* sm, uint32_t reason, uint32_t phase, int g, uint32_t have,
                         uint32_t want) {
    if (atomicCAS(w.abort, 0u, 1u) != 0u) return;
    __threadfence_system();
    *(volatile uint32_t*) w.done_m = 0xffffffffu;   // CUDA0's waits on this window pass
    if (w.mdone_m != nullptr) *(volatile uint32_t*) w.mdone_m = 0xffffffffu;
    __threadfence_system();
    if (w.diag_m == nullptr) return;
    uint32_t h0 = 0, h1 = 0;
    for (int i = 0; sm != nullptr && i < w.n; ++i) {
        h0 = h0 * 16777619u ^ (uint32_t) sm->ids[i] ^ (uint32_t) sm->kind[i] << 20;
        h1 = h1 * 16777619u ^ (uint32_t) __ldcg(w.hdr_ids + i) ^ (uint32_t) __ldcg(w.hdr_ids + kDmCap + i) << 20;
    }
    volatile uint32_t* d = w.diag_m;
    d[1] = w.ring; d[2] = (uint32_t) w.layer; d[3] = (uint32_t) w.n_tok; d[4] = blockIdx.x; d[5] = phase;
    d[6] = (uint32_t) g; d[7] = have; d[8] = want;
    d[9] = sm != nullptr ? (uint32_t) sm->ng : 0u; d[10] = sm != nullptr ? (uint32_t) sm->ne : 0u;
    d[11] = sm != nullptr && g >= 0 && g < sm->ng ? (uint32_t) (sm->start[g + 1] - sm->start[g]) : 0u;
    d[12] = h0; d[13] = h1;
    __threadfence_system();
    d[0] = reason;
    __threadfence_system();
}

// Thread 0's spin until *word >= want (acquire): false when the window was aborted or released meanwhile (the
// release and a wait past kDmWaitLimitNs, when `limit`, abort it with a record).  Only block 0 reads the host's word:
// many blocks reading host memory queue on the bus ahead of the doorbell and the ring's rows; the others follow the
// abort word.
__device__ __forceinline__ bool dm_wait_ge(const DmWatch& w, const DmShared* sm, const unsigned int* word,
                                           unsigned int want, uint32_t phase, int g, bool limit) {
    unsigned int v, spins = 0;
    unsigned long long t0 = 0;
    while ((v = *(const volatile unsigned int*) word) < want) {
        __nanosleep(20);
        if ((++spins & 255u) != 0u) continue;
        if (*(volatile unsigned int*) w.abort != 0u) return false;
        if (blockIdx.x == 0 && *w.seq_m == 0xffffffffu) { dm_abort(w, sm, 3u, phase, g, v, want); return false; }
        if (!limit) continue;
        const unsigned long long t = dm_now();
        if (t0 == 0) t0 = t;
        else if (t - t0 > kDmWaitLimitNs) { dm_abort(w, sm, 1u, phase, g, v, want); return false; }
    }
    __threadfence();
    return true;
}

// The grouped experts of sm's lists (ng groups: blob gptr[g], entries [start[g], start[g+1]) reading q8_1 row tok[e]
// and writing row dst[e] of `out`): block b of nb takes gate/up items (group, 8 rows) b, b + nb, ..., each one
// counted in done[g] when finished, then down items (group, kDmSpan rows) the same way, a group's first down item
// on a block waiting until done[g] holds all of its gate/up items.  A block never waits during its gate/up items, so
// with a co-resident grid every wait ends.  The rows are native_expert_grouped's, bit for bit.
// The two phases are functions of their own: the gate/up items depend on the gate/up formats alone and the down
// items on the down format alone, so a kernel that serves every format pair (dm_experts_any) holds one body a
// gate/up format and one a down format, not one a pair.

// What the gate/up phase hands the down phase: the groups, and the gate/up items a group has (what done[g] counts
// up to).
struct DmGuItems {
    int ng, nrb;
};

// dm_experts_gu: the block's gate/up items.
template<int TG, bool Q2 = false, int TU = TG>
__device__ __forceinline__ DmGuItems dm_experts_gu(DmShared& sm, const block_q8_1* __restrict__ xq,
                                                   const NativeExpertLayout& L, float* gate, float* up,
                                                   unsigned int* done, int b, int nb, bool gu2) {
    const int tid = threadIdx.x;
    if (tid == 0) sm.stop = 0;
    constexpr bool SG = kStageIqGrid<TG>;
    // gu2: gate/up items of GU2_ROWS rows, two a warp (native_gu2_kernel's rows, the same bits); Q2: Q2_0's too
    constexpr bool K2 = Q2 ? kGu2Q2<TG> : kGu2<TG>;
    const bool g2 = K2 && gu2 && gu2_usable(L);
    const uint32_t* s_grid;
    if constexpr (K2) s_grid = g2 ? gu2::stage_grid<TG>(sm.grid, tid) : stage_iq_grid<TG, SG>(sm.grid, tid, kDmThreads);
    else s_grid = stage_iq_grid<TG, SG>(sm.grid, tid, kDmThreads);
    const int warp = tid >> 5, lane = tid & 31;
    const int ng = sm.ng;
    const int ir = g2 ? GU2_ROWS : GU_ROWS;
    const int nrb = (int) ((2 * L.n_ff + ir - 1) / ir);
    for (int it = b; it < ng * nrb; it += nb) {
        const int g = it / nrb, rb = it - g * nrb;
        if constexpr (K2) {
            const int row = rb * GU2_ROWS + 2 * warp;
            if (g2) {
                if (row < 2 * L.n_ff)
                    gu2::pair_gu<TG, TU>((const uint8_t*) sm.gptr[g], row, sm.start[g], sm.start[g + 1], sm.tok, xq, L,
                                         gate, up, s_grid, lane);
            } else {
                dm_gu_item<TG, SG, TU>((const uint8_t*) sm.gptr[g], sm.start[g], sm.start[g + 1], sm.tok, xq, L, rb,
                                       gate, up, s_grid, warp, lane);
            }
        } else {
            dm_gu_item<TG, SG, TU>((const uint8_t*) sm.gptr[g], sm.start[g], sm.start[g + 1], sm.tok, xq, L, rb, gate,
                                   up, s_grid, warp, lane);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(done + g, 1u);
    }
    return {ng, nrb};
}

// dm_experts_down: the block's down items, each group's after its gate/up items are counted in done[g].
template<int TD>
__device__ __forceinline__ void dm_experts_down(DmShared& sm, const NativeExpertLayout& L, float* gate, float* up,
                                                float* out, unsigned int* done, int b, int nb, DmGuItems gu,
                                                const DmWatch* watch) {
    const int tid = threadIdx.x;
    const int ng = gu.ng, nrb = gu.nrb;
    constexpr int R = dm_down_rows<TD>(), SUB = kDmSpan / R;
    const int nsp = (int) ((L.n_embd + kDmSpan - 1) / kDmSpan);
    int g_waited = -1, g_staged = -1, t_staged = -1;
    for (int it = b; it < ng * nsp; it += nb) {
        const int g = it / nsp, sp = it - g * nsp;
        const int e0 = sm.start[g], e1 = sm.start[g + 1];
        __syncthreads();                         // the previous item's reads of hq and out are done
        if (g != g_waited) {
            if (tid == 0) {
                if (watch == nullptr) {
                    while (*(volatile unsigned int*) (done + g) < (unsigned int) nrb) __nanosleep(20);
                    __threadfence();
                } else if (!dm_wait_ge(*watch, &sm, done + g, (unsigned int) nrb, 1u, g, true)) {
                    sm.stop = 1;   // the window is aborted: its rows are not needed
                }
            }
            __syncthreads();
            if (sm.stop) return;
            g_waited = g;
        }
        // a group of more entries than hq holds runs as tiles of kDmTileEnt entries: every entry's rows are its own dot
        // products, so a tile's rows are the group's bit for bit
        for (int t0 = e0; t0 < e1; t0 += kDmTileEnt) {
            const int t1 = min(t0 + kDmTileEnt, e1);
            if (g != g_staged || t0 != t_staged) {
                if (t0 != e0) __syncthreads();   // the previous tile's reads of hq and out are done
                dm_swiglu_q8(gate, up, t0, t1, (int) L.n_ff, sm.hq, tid);
                g_staged = g;
                t_staged = t0;
                __syncthreads();
            }
            for (int sb = 0; sb < SUB; ++sb)
                dm_down_item<TD>((const uint8_t*) sm.gptr[g] + L.down_off + (size_t) ((sp * SUB + sb) * R) * L.d_row, t0, t1,
                                 sm.hq, L, sp * SUB + sb, sm.out + sb * R, tid, kDmSpan, sm.gptr[g]);
            __syncthreads();
            constexpr int q = kDmSpan / 4;           // kDmSpan floats per entry, 16 bytes per thread
            const int nq = (t1 - t0) * q;
            for (int i = tid; i < nq; i += kDmThreads) {
                const int e = i / q, c = i - e * q;
                const int r0 = sp * kDmSpan + c * 4;
                if (r0 < L.n_embd)
                    *(float4*) (out + (size_t) sm.dst[t0 + e] * L.n_embd + r0) = *(const float4*) &sm.out[e * kDmSpan + c * 4];
            }
        }
    }
}

template<int TG, int TD, bool Q2 = false, int TU = TG>
__device__ void dm_experts(DmShared& sm, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, float* gate,
                           float* up, float* out, unsigned int* done, int b, int nb, bool gu2 = false,
                           const DmWatch* watch = nullptr) {
    const DmGuItems gu = dm_experts_gu<TG, Q2, TU>(sm, xq, L, gate, up, done, b, nb, gu2);
    dm_experts_down<TD>(sm, L, gate, up, out, done, b, nb, gu, watch);
}

#define DM_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(40) X(46) X(12) X(13) X(14) X(8)
#define DM_D_FMTS(X) X(20) X(42) X(40) X(46) X(7) X(6) X(8) X(12) X(14) X(13) X(16) X(17) X(18) X(21) X(22)
// i-quant down rows (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21, IQ2_S 22) take dm_down_item's generic row_dot_multi
// path (each has a Split); the pairs are the per-layer mixes of non-uniform GGUFs (ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B)
#define DM_PAIRS(X) \
    X(21, 21) X(22, 21) X(16, 21) X(17, 21) X(18, 21) X(22, 22) X(17, 22) X(21, 22) X(22, 18) X(17, 18) X(18, 18) \
    X(29, 16) X(16, 17) \
    X(16, 22) X(17, 17) X(21, 17) X(29, 17) X(29, 22) X(21, 18) X(19, 16) X(19, 22) \
    X(16, 20) X(17, 20) X(18, 20) X(21, 20) X(22, 20) X(23, 20) X(29, 20) X(42, 20) \
    X(16, 42) X(17, 42) X(18, 42) X(21, 42) X(22, 42) X(23, 42) X(29, 42) X(42, 42) \
    X(16, 6) X(17, 6) X(18, 6) X(21, 6) X(22, 6) X(23, 6) X(29, 6) X(42, 6) \
    X(22, 7) X(18, 7) X(21, 7) \
    X(40, 40) X(46, 46) X(12, 7) X(12, 8) X(13, 8) X(14, 8) X(8, 8) X(21, 8) X(23, 8) \
    X(20, 12) X(21, 12) X(22, 12) X(23, 12) X(20, 13) X(21, 13) X(22, 13) X(23, 13) \
    X(12, 14) X(13, 14) X(14, 14) X(12, 13) X(12, 12) X(14, 12) X(13, 12) \
    X(29, 21) X(13, 13)   // IQ1_M / IQ3_S and Q5_K / Q5_K (issue #66)
// the mixed gate/up layers (GU_MIX) as (gate, up) for gate/up dispatch and (gate, up, down) for supported triples
#define DM_MIX_GU_FMTS(X) X(22, 16) X(13, 12) X(12, 13)
#define DM_MIX(X) X(22, 16, 42) X(13, 12, 12) X(12, 13, 12) X(13, 12, 13) X(12, 13, 13)

// Whether the layer's formats are a combination the kernels are built for (DM_PAIRS, DM_MIX).
__device__ __forceinline__ bool dm_formats_built(const NativeExpertLayout& L) {
    if (L.up_type != L.gu_type) {
        switch ((L.gu_type * 100 + L.up_type) * 100 + L.d_type) {
#define DM_MIX_CASE(TG, TU, TD) case (TG * 100 + TU) * 100 + TD:
            DM_MIX(DM_MIX_CASE)
#undef DM_MIX_CASE
                return true;
            default: return false;
        }
    }
    switch (L.gu_type * 100 + L.d_type) {
#define DM_CASE(TG, TD) case TG * 100 + TD:
        DM_PAIRS(DM_CASE)
#undef DM_CASE
            return true;
        default: return false;
    }
}

// dm_experts for the layer's formats, whichever built combination they are: the gate/up phase of its gate/up formats,
// then the down phase of its down format.
template<bool Q2 = false>
__device__ void dm_experts_any(DmShared& sm, const block_q8_1* xq, const NativeExpertLayout& L, float* gate, float* up,
                               float* out, unsigned int* done, int b, int nb, bool gu2 = false,
                               const DmWatch* watch = nullptr) {
    if (!dm_formats_built(L)) return;
    DmGuItems gu{};
    if (L.up_type != L.gu_type) {
        switch (L.gu_type * 100 + L.up_type) {
#define DM_MIX_GU(TG, TU) \
            case TG * 100 + TU: gu = dm_experts_gu<TG, Q2, TU>(sm, xq, L, gate, up, done, b, nb, gu2); break;
            DM_MIX_GU_FMTS(DM_MIX_GU)
#undef DM_MIX_GU
            default: break;
        }
    } else {
        switch (L.gu_type) {
#define DM_GU_CASE(TG) case TG: gu = dm_experts_gu<TG, Q2>(sm, xq, L, gate, up, done, b, nb, gu2); break;
            DM_GU_FMTS(DM_GU_CASE)
#undef DM_GU_CASE
            default: break;
        }
    }
    switch (L.d_type) {
#define DM_D_CASE(TD) case TD: dm_experts_down<TD>(sm, L, gate, up, out, done, b, nb, gu, watch); break;
        DM_D_FMTS(DM_D_CASE)
#undef DM_D_CASE
        default: break;
    }
}

}  // namespace
}  // namespace xolotl::kernels
