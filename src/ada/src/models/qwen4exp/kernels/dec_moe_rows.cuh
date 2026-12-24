// src/models/qwen4exp/kernels/dec_moe_rows.cuh - the grouped rows one work item at a time: the SwiGLU rows,
// the gate/up and down row items and the VRAM share's group kernels.
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "dec_moe_glue.cuh"

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace xolotl::kernels {
namespace {

// ---------------------------------------------------------------- the grouped rows, one work item at a time
// native_gu_multi_kernel's body for block row `rb` of one group (entries [e0, e1)): the same calls in the same order.
// gate/up row `row` (0 .. 2 n_ff: gate rows, then up rows) at `wr`, for entries [e0, e1)
// `blob` is the expert's blob (its output scales: expert_out_scale).
template<int TG, bool STAGE_GRID>
__device__ __forceinline__ void dm_gu_row(const uint8_t* wr, int row, int e0, int e1, const int32_t* __restrict__ ent_tok,
                                          const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                                          float* __restrict__ gate, float* __restrict__ up, const uint32_t* s_grid,
                                          int lane, unsigned long long blob) {
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    [[maybe_unused]] const float sc = expert_out_scale<TG>(blob, L, is_up ? 1 : 0);
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        if (n == 1) {
            const int off1[1] = { ent_tok[e] * xb };
            float s1[1];
            row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, nb, lane, s1, s_grid);
            tail_scale<TG>(s1, sc);
            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
        } else if (n == 2) {
            const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
            float s2[2];
            row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, nb, lane, s2, s_grid);
            tail_scale<TG>(s2, sc);
            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
        } else {
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
            float s[GRP_NC];
            row_dot_multi<TG, GRP_NC, false, STAGE_GRID>(wr, xq, off, n, nb, lane, s, s_grid);
            tail_scale<TG>(s, sc);
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
        }
    }
}

// TU: the up rows' type; a mixed layer's up rows read their grid from the device table (s_grid is the gate's)
template<int TG, bool STAGE_GRID, int TU = TG>
__device__ __forceinline__ void dm_gu_item(const uint8_t* blob, int e0, int e1, const int32_t* __restrict__ ent_tok,
                                           const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, int rb,
                                           float* __restrict__ gate, float* __restrict__ up, const uint32_t* s_grid,
                                           int warp, int lane) {
    const int row = rb * GU_ROWS + warp;
    if (row >= 2 * L.n_ff) return;
    if constexpr (TG != TU) {
        if (row >= L.n_ff) {
            dm_gu_row<TU, false>(blob + L.up_off + (size_t) (row - L.n_ff) * L.up_row, row, e0, e1, ent_tok, xq, L,
                                 gate, up, nullptr, lane, (unsigned long long) blob);
            return;
        }
    }
    // a uniform layer's gate and up rows are contiguous in the blob: row `row` is at row * gu_row
    dm_gu_row<TG, STAGE_GRID>(blob + (size_t) row * L.gu_row, row, e0, e1, ent_tok, xq, L, gate, up, s_grid, lane,
                              (unsigned long long) blob);
}

template<int TG>
__global__ void __launch_bounds__(256, 4) dm_glue_gu1_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                             float* __restrict__ gate, float* __restrict__ up,
                                                             block_q8_1* __restrict__ hq) {
    (void) hq;
    __shared__ int32_t s_ids[kDmCap], s_start[kDmCap + 1], s_tok[kDmCap];
    __shared__ unsigned long long s_ptr[kDmCap];
    constexpr int kDmWarps = kDmCap / 32;
    __shared__ uint32_t s_tab[kDmGlueExperts];
    __shared__ uint16_t s_gs[kDmGlueExperts];
    __shared__ int2 s_wtot[kDmWarps];
    __shared__ int s_dup;
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    const bool lead = blockIdx.x == 0;
    if (!lead) pdl_trigger();
    const int nwork = (int) gridDim.x - (a.ring_on ? 1 : 0);
    // after a read that counts its progress the blocks start on its counts, not its end, and the last block of the
    // launch to finish (the ring's block among them) zeroes the counts
    const bool counted = a.ring_on && a.ring.pub_ctr != nullptr;
    const unsigned finishers = (unsigned) nwork + (counted ? 1u : 0u);
    auto finish = [&] {
        if (tid == 0) {
            __threadfence();
            if (atomicAdd(&g_dm_glue1_work[1], 1u) == finishers - 1u) {
                g_dm_glue1_work[0] = 0u;
                g_dm_glue1_work[1] = 0u;
                if (counted) {
                    a.ring.pub_ctr[0] = 0u;
                    a.ring.pub_ctr[1] = 0u;
                    a.ring.pub_ctr[2] = 0u;
                }
            }
        }
    };
    if (a.ring_on && blockIdx.x == 1) {   // the ring's block
        if (counted) {
            dm_glue_ring_pub(a.ring, a.xq, tid, (int32_t*) s_tab, false);
            finish();
            return;
        }
        if (tid < 32 && tid * 32 < a.n_expert) {   // the layer's residency rows into L2
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ring.res0 + tid * 32));
            if (a.ring.res1 != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ring.res1 + tid * 32));
        }
        pdl_wait();
        dm_glue_ring(a.ring, a.xq, tid);
        return;
    }
    const int wb = (int) blockIdx.x - (a.ring_on && blockIdx.x > 1 ? 1 : 0);   // the block's place among the workers
    unsigned lw_need = 0u, lw_have = 0u;
    if (tid == 0) dm_landed_read(a, lw_need, lw_have);
    for (int i = tid; i < a.n_expert; i += 256) s_tab[i] = 0u;
    if (tid == 0) s_dup = 0;
    if (tid == 0 && wb * 16 < a.n_expert)   // the layer's table into L2
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptab + wb * 16));
    const int tok = tid / a.k, warp = tid >> 5, lane = tid & 31;
    if (counted) {   // xq and the ids are out once both counts are in
        if (tid == 0) {
            while (dm_ld_acquire(a.ring.pub_ctr) < a.ring.pub_target) __nanosleep(32);
            while (dm_ld_acquire(a.ring.pub_ctr + 1) == 0u) __nanosleep(32);
            dm_landed_wait(a, lw_need, lw_have);   // before the plan: no launch after this one reads a blob early
        }
        __syncthreads();
    } else {
        __syncthreads();
        pdl_wait();
        if (tid == 0) dm_landed_wait(a, lw_need, lw_have);
    }
    const int32_t e0 = tid < n ? __ldcg(a.ids + tid) : -1;
    const bool inr = e0 >= 0 && e0 < a.n_expert;
    const unsigned long long praw = inr ? a.ptab[e0] : 0ull;
    if (tid < n) s_ids[tid] = e0;
    if (inr && (atomicOr(&s_tab[e0], 1u << tok) >> tok & 1u) != 0u) s_dup = 1;
    __syncthreads();
    bool dup = false;
    if (s_dup != 0)
        for (int j = inr ? tok * a.k : tid; j < tid; ++j) dup |= s_ids[j] == e0;
    const bool valid = inr && praw != 0ull && !dup;
    const uint32_t bits = inr ? s_tab[e0] : 0u;
    const uint32_t low = inr ? (bits & ((1u << tok) - 1u)) : 0u;
    const bool is_first = valid && low == 0u;
    const int gcnt = is_first ? __popc(bits) : 0;
    int cinc = gcnt;
    unsigned fb = 0u;
    if (warp < kDmWarps) {
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, cinc, d);
            if (lane >= d) cinc += v;
        }
        fb = __ballot_sync(0xffffffffu, is_first);
        if (lane == 31) s_wtot[warp] = make_int2(__popc(fb), cinc);
    }
    __syncthreads();
    int g0 = 0, e_off = 0, ng = 0, ne = 0;
#pragma unroll
    for (int w = 0; w < kDmWarps; ++w) {
        const int2 t = s_wtot[w];
        if (w < warp) { g0 += t.x; e_off += t.y; }
        ng += t.x;
        ne += t.y;
    }
    if (is_first) {
        const int gi = g0 + __popc(fb & ((1u << lane) - 1u)), gs = e_off + cinc - gcnt;
        s_ptr[gi] = praw;
        s_start[gi] = gs;
        int r = 0;
        for (uint32_t m = bits; m != 0u; m &= m - 1u) s_tok[gs + r++] = __ffs(m) - 1;
        s_gs[e0] = (uint16_t) gs;
    }
    if (tid == 0) s_start[ng] = ne;
    __syncthreads();
    if (lead) {
        DmPlan* P = a.plan;
        if (valid) {
            const int pos = (int) s_gs[e0] + __popc(low);
            P->dst[pos] = tid;
            P->tok[pos] = tok;
        }
        if (tid < ng) P->ptr[tid] = s_ptr[tid];
        if (tid <= ng) P->start[tid] = s_start[tid];
        if (tid == 0) {
            P->counts[0] = ng;
            P->counts[1] = ne;
        }
        __threadfence();
        __syncthreads();
        pdl_trigger();
    }
    const int nx = (int) (2 * L.n_ff + GU_ROWS - 1) / GU_ROWS;
    const int items = nx * ng;   // one (row block, group) item each
    const auto* xq = (const block_q8_1*) a.xq;
    // the first item is the block's own, the rest are taken off the launch's counter as blocks free up; the
    // last block to finish zeroes the counters for the next launch
    __shared__ int s_next[2];
    int it = wb;
    for (int i = 0; it < items; ++i) {
        if (tid == 0) s_next[i & 1] = nwork + (int) atomicAdd(&g_dm_glue1_work[0], 1u);
        const int bx = it % nx, g = it / nx;
        dm_gu_item<TG, false>((const uint8_t*) s_ptr[g], s_start[g], s_start[g + 1], s_tok, xq, L, bx, gate, up, nullptr,
                              warp, lane);
        __syncthreads();
        it = s_next[i & 1];
    }
    finish();
}

template<int TG> int dm_glue1_blocks() {
    static int b[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (b[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_glue_gu1_kernel<TG>, 256, 0) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        b[dev] = std::max(1, (sms - sms / 8) * per);   // as dm_glue_blocks: the side streams keep an eighth
    }
    return b[dev];
}

// rows per down work item: native_down_multi_kernel's block rows at n_ff == 640
template<int TD> __host__ __device__ constexpr int dm_down_rows() { return kDown40<TD> ? 32 : TD == 42 ? 16 : 8; }

// The SwiGLU product and its q8_1 blocks for entries [e0, e1) into shared memory (swiglu_q8_1_entries_kernel's values).
__device__ __forceinline__ void dm_swiglu_q8(const float* __restrict__ gate, const float* __restrict__ up, int e0,
                                             int e1, int n_ff, block_q8_1* s_hq, int tid) {
    const int nv = (e1 - e0) * n_ff;
    const size_t base = (size_t) e0 * n_ff;
    for (int i = tid; i < nv; i += kDmThreads) {   // n_ff is a multiple of 32: whole warps
        const float g = __ldcg(gate + base + i);   // written by other blocks of this launch
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), __ldcg(up + base + i));
        q8_1_store(h, s_hq, i);
    }
}

// native_down_multi_kernel's body for block row `rb` of one group (`rows`: the address of its first row),
// from the group's q8_1 rows in s_hq
// (entry e at s_hq + (e - e0) * (n_ff / 32)); row r of entry e lands in s_out[(e - e0) * ROWS + r - rb * R], R the item's
// rows (dm_down_rows) and ROWS the stride of s_out's entries.  `blob` is the expert's blob (expert_out_scale).
// Widths other than 640 use the warp-a-row body below.
template<int TD>
__device__ __forceinline__ void dm_down_item(const uint8_t* rows, int e0, int e1, const block_q8_1* s_hq,
                                             const NativeExpertLayout& L, int rb, float* s_out, int tid, int ROWS,
                                             unsigned long long blob) {
    const int nb = (int) (L.n_ff / Fmt<TD>::qk);
    const int hb = (int) (L.n_ff / 32);   // q8_1 blocks of one entry in s_hq (dm_swiglu_q8's stride)
    [[maybe_unused]] const float sc = expert_out_scale<TD>(blob, L, 2);
    if (L.n_ff != 640) {   // other widths: native_down_multi_kernel's warp-a-row body, 8 rows a pass, R / 8 passes
        constexpr int R = dm_down_rows<TD>();
        const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
        for (int ps = 0; ps < R / 8; ++ps) {
            const int rl = ps * 8 + warp, r = rb * R + rl;
            if (r >= L.n_embd) break;
            const uint8_t* wr = rows + (size_t) rl * L.d_row;
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e), b = (e - e0) * hb;
                if (n == 1) {
                    const int off1[1] = { b };
                    float s1[1];
                    row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                    tail_scale<TD>(s1, sc);
                    if (lane == 0) s_out[(e - e0) * ROWS + rl] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { b, b + hb };
                    float s2[2];
                    row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                    tail_scale<TD>(s2, sc);
                    if (lane < 2) s_out[(e - e0 + lane) * ROWS + rl] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * hb;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                    tail_scale<TD>(s, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) s_out[(e - e0 + c) * ROWS + rl] = s[c];
                }
            }
        }
        return;
    }
    if constexpr (kDown40<TD>) {   // K = 40 calls per row: 8 lanes a row
        const int rl = tid >> 3, r = rb * 32 + rl, t = tid & 7;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) rl * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) s_out[(e - e0) * ROWS + rl] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) s_out[(e - e0 + t) * ROWS + rl] = s2[t];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) s_out[(e - e0 + c) * ROWS + rl] = s[c];
            }
        }
    } else if constexpr (TD == 42) {
        const int rl = tid >> 4, r = rb * 16 + rl, t = tid & 15;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) rl * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) s_out[(e - e0) * ROWS + rl] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) s_out[(e - e0 + t) * ROWS + rl] = s2[t];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) s_out[(e - e0 + c) * ROWS + rl] = s[c];
            }
        }
    } else {
        const int warp = tid >> 5, lane = tid & 31, r = rb * 8 + warp;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) warp * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                tail_scale<TD>(s1, sc);
                if (lane == 0) s_out[(e - e0) * ROWS + warp] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                tail_scale<TD>(s2, sc);
                if (lane < 2) s_out[(e - e0 + lane) * ROWS + warp] = s2[lane];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) s_out[(e - e0 + c) * ROWS + warp] = s[c];
            }
        }
    }
}

}  // namespace
}  // namespace xolotl::kernels
