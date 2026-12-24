// src/models/qwen4exp/kernels/dec_moe_ring.cuh - what the blocks do between rings: the last arrival, the peer's
// grid barrier, the warm-up words, the next ring's router and the mixer item's projections.
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "dec_moe_experts.cuh"

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

// The last block of a launch (or of a peer ring) to arrive: zero the group counters for the next one.
__device__ __forceinline__ bool dm_arrive(unsigned int* arrive, unsigned int target, unsigned int* done, int ng) {
    __syncthreads();
    bool last = false;
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(arrive, 1u) + 1u == target;
        if (last) {
            for (int g = 0; g < ng; ++g) done[g] = 0u;
            __threadfence();
        }
    }
    return last;
}

// The peer's grid barrier (the k-th waits for k * nb arrivals on `bar`): false when the window was aborted or released
// meanwhile (block 0 watches the host's word, as in dm_wait_ge).  A block that gets false leaves the kernel; the
// others follow at their next wait.
__device__ __forceinline__ bool dm_grid_sync(const DmWatch& w, unsigned int* bar, unsigned int target, int32_t* s_ok) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(bar, 1u);
        bool ok = true;
        unsigned int v, spins = 0;
        while (true) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
            if (v >= target) break;
            spin_pause();
            if ((++spins & 255u) != 0u) continue;
            if (*(volatile unsigned int*) w.abort != 0u) { ok = false; break; }
            if (blockIdx.x == 0 && *w.seq_m == 0xffffffffu) {
                dm_abort(w, nullptr, 3u, 2u, -1, v, target);
                ok = false;
                break;
            }
        }
        *s_ok = ok;
    }
    __syncthreads();
    return *s_ok != 0;
}

// The peer's warm-up words (DmPeerArgs::arrive, zeroed per launch): the ring whose doorbell block 0 has seen, the
// predictor's arrivals, the ring whose expert list is ready, its length, a sink for the touch loads.
constexpr int kDmWarmGo = 3, kDmWarmArr = 4, kDmWarmRing = 5, kDmWarmN = 6, kDmWarmSink = 7;
constexpr int kDmWarmTok = 5;   // tokens of a ring the predictor reads

__device__ __forceinline__ unsigned int dm_ld(const unsigned int* p) { return *(const volatile unsigned int*) p; }

// Between ring `next - 1` (rows xq of n_tok tokens, layer `layer`) and ring `next` (layer + 1), on blocks 1..nb-1
// while block 0 waits for the next doorbell, once every block has left the ring: the router of layer + 1 on these
// rows (int8 rows, a prediction only), every token's top k, the predicted experts the peer holds rank by rank (logits,
// list: the scratch past the counters), then one plain-load pass over those blobs so the next ring's expert reads find
// them in the L2.  Each part is skipped or cut short once the doorbell is in (kDmWarmGo).  Writes nothing the rings
// read.  Not inlined: the rings' expert loop keeps its own register allocation.  `a` is taken by value: a reference to
// the kernel parameter makes ptxas build a local copy that the non-inlined callee reads through an unset base.
template<bool XH>
__device__ __noinline__ void dm_warm(DmPeerArgs a, DmShared& sm, const uint8_t* rows, int n_tok, int layer,
                                     uint32_t next, float* logits, unsigned long long* list, unsigned int ring_arrivals) {
    __shared__ int32_t s_last, s_go;   // block-uniform decisions (go moves while the block reads it)
    __shared__ unsigned int s_n;
    unsigned int* go = a.arrive + kDmWarmGo;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int WB = kDmThreads / 32;
    const int nw = (int) (gridDim.x - 1) * WB, gw = (int) (blockIdx.x - 1) * WB + warp;
    const int ne = a.n_expert, nblk = a.n_embd / 32, l1 = layer + 1;
    const bool on = n_tok > 0 && ne <= kDmPredExperts && a.k <= 32 && n_tok * a.k <= kDmCap;
    if (tid == 0) {
        if (on && ring_arrivals != 0u)   // the router pass waits until every block has left the ring
            while (dm_ld(a.arrive) < ring_arrivals && dm_ld(go) < next && dm_ld(a.arrive + 2) == 0u) __nanosleep(100);
        s_go = dm_ld(go) >= next;
    }
    __syncthreads();
    // the predictor reads at most kDmWarmTok tokens' rows, staged in the block's shared memory (int8 values and the
    // block scales) over the rings' grid, SwiGLU and output buffers
    constexpr int kSx = (int) (sizeof(sm.grid) + sizeof(sm.hq) + sizeof(sm.out));
    const int pt = min(min(n_tok, kDmWarmTok), kSx / (a.n_embd + nblk * 4));
    if (on && (int) (blockIdx.x - 1) * WB < ne && !s_go) {
        int8_t* sx = (int8_t*) sm.grid;
        float* sd = (float*) (sx + (size_t) pt * a.n_embd);
        for (int i = tid; i < pt * nblk; i += kDmThreads) {
            if constexpr (XH) {   // f16 rows (pairs at xh_pos): the block's 32 values to int8 with one scale, in value order
                const uint32_t* xw = (const uint32_t*) rows + (size_t) i * 16;   // 16 words: two groups of eight pairs
                float v[32];
                float amax = 0.0f;
#pragma unroll
                for (int w16 = 0; w16 < 16; ++w16) {
                    const uint32_t wv = __ldcg(xw + w16);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&wv));
                    const int gi = w16 >> 3, j = w16 & 7;
                    v[gi * 16 + j] = f.x;
                    v[gi * 16 + j + 8] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                sd[i] = amax / 127.0f;
                int8_t* q = sx + (size_t) i * 32;
#pragma unroll
                for (int j = 0; j < 32; ++j) q[j] = (int8_t) __float2int_rn(v[j] * inv);
            } else {
                const int* xb = (const int*) ((const block_q8_1*) rows + i);   // tokens' rows back to back, nblk blocks each
                sd[i] = __half2float(__ushort_as_half((unsigned short) (__ldcg(xb) & 0xffff)));
                int* d = (int*) (sx + (size_t) i * 32);
#pragma unroll
                for (int j = 0; j < 8; ++j) d[j] = __ldcg(xb + 1 + j);
            }
        }
        __syncthreads();
        const int8_t* rq = a.rq + (size_t) l1 * ne * a.n_embd;
        const float* rs = a.rs + (size_t) l1 * ne * nblk;
        const int nc = a.n_embd / 16;   // 16-value chunks a row
        for (int e = gw; e < ne; e += nw) {
            float acc[kDmWarmTok];
#pragma unroll
            for (int t = 0; t < kDmWarmTok; ++t) acc[t] = 0.0f;
            const int4* wr = (const int4*) (rq + (size_t) e * a.n_embd);
            for (int c = lane; c < nc; c += 32) {
                const int4 w = __ldcs(wr + c);
                const float sw = __ldcs(rs + (size_t) e * nblk + c / 2);
#pragma unroll
                for (int t = 0; t < kDmWarmTok; ++t) {
                    if (t < pt) {
                        const int4 xv = ((const int4*) (sx + (size_t) t * a.n_embd))[c];
                        int si = __dp4a(w.x, xv.x, 0);
                        si = __dp4a(w.y, xv.y, si); si = __dp4a(w.z, xv.z, si); si = __dp4a(w.w, xv.w, si);
                        acc[t] += sw * sd[t * nblk + c / 2] * (float) si;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < kDmWarmTok; ++t) {
                if (t < pt) {
                    const float v = warp_sum(acc[t]);
                    if (lane == 0) logits[t * kDmPredExperts + e] = v;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(a.arrive + kDmWarmArr, 1u) + 1u == (next - 1u) * (gridDim.x - 1);   // once a ring
        __threadfence();
        s_go = dm_ld(go) >= next;
    }
    __syncthreads();
    if (s_last && on && !s_go) {   // the last to arrive: the list
        int32_t* first = (int32_t*) sm.grid;   // restaged by the next ring's experts
        for (int i = tid; i < kDmPredExperts; i += kDmThreads) first[i] = INT32_MAX;
        const int k = a.k, n = pt * k;
        if (warp < pt) {
            float v[kDmPredExperts / 32];
#pragma unroll
            for (int i = 0; i < kDmPredExperts / 32; ++i) {
                const int e = lane + i * 32;
                v[i] = e < ne ? __ldcg(logits + warp * kDmPredExperts + e) : -INFINITY;
            }
            for (int r = 0; r < k; ++r) {
                float best = v[0];
                int ex = lane;
#pragma unroll
                for (int i = 1; i < kDmPredExperts / 32; ++i)
                    if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
                for (int m = 16; m; m >>= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, best, m);
                    const int oe = __shfl_xor_sync(0xffffffffu, ex, m);
                    if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
                }
#pragma unroll
                for (int i = 0; i < kDmPredExperts / 32; ++i)
                    if (ex == lane + i * 32) v[i] = -INFINITY;
                if (lane == 0) sm.ids[r * pt + warp] = ex;   // rank by rank across the tokens
            }
        }
        __syncthreads();
        if (tid < n) atomicMin(first + sm.ids[tid], tid);
        __syncthreads();
        if (tid < n) {
            const int e = sm.ids[tid];
            const unsigned long long p = first[e] == tid ? a.ptr[(size_t) l1 * ne + e] : 0ull;
            sm.gptr[tid] = p;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int base = 0;
            for (int c = 0; c < n; c += 32) {
                const int i = c + lane;
                const unsigned long long p = i < n ? sm.gptr[i] : 0ull;
                const unsigned int bal = __ballot_sync(0xffffffffu, p != 0ull);
                if (p != 0ull) list[base + __popc(bal & ((1u << lane) - 1u))] = p;
                base += __popc(bal);
            }
            __syncwarp();   // the lanes' list entries before the ring word
            if (lane == 0) {
                a.arrive[kDmWarmN] = base;
                __threadfence();
                atomicMax(a.arrive + kDmWarmRing, next);
            }
        }
    }
    // the touch: wait for the list or the doorbell
    if (tid == 0) {
        unsigned int spins = 0;
        while (dm_ld(a.arrive + kDmWarmRing) < next && dm_ld(go) < next) {
            __nanosleep(64);
            if ((++spins & 63u) == 0u && dm_ld(a.arrive + 2) != 0u) break;
        }
        __threadfence();
        s_n = dm_ld(go) < next && dm_ld(a.arrive + kDmWarmRing) >= next ? dm_ld(a.arrive + kDmWarmN) : 0u;
    }
    __syncthreads();
    const unsigned int nh = s_n;
    if (nh == 0u) return;
    const unsigned int per = (unsigned int) (a.lay[l1].bytes / 16);   // 16-byte units a blob
    const unsigned int total = nh * per;
    unsigned int x = 0;
    for (unsigned int u = (unsigned int) gw * 32u + (unsigned int) lane; u < total; u += (unsigned int) nw * 32u) {
        const unsigned int j = u / per;
        const uint4 q = __ldcg((const uint4*) __ldcg(list + j) + (u - j * per));
        x ^= q.x ^ q.w;
        if (dm_ld(go) >= next) break;
    }
    if (x == 0x9e3779b9u) a.arrive[kDmWarmSink] = x;
}

// The mixer item's projections: rows [0, rows) of w (rb bytes each) against the item's nt q8_1 rows (xs blocks
// apart), one warp a row; token t's sum to out[t * ld + r].
template<int TY>
__device__ __forceinline__ void dm_mix_rows_t(const uint8_t* w, size_t rb, int rows, int n_in, const block_q8_1* x, int xs,
                                              int nt, float* out, int ld, int gw, int nw, int lane) {
    const int nbk = n_in / Fmt<TY>::qk;
    int off[kDmMixMaxT];
#pragma unroll
    for (int c = 0; c < kDmMixMaxT; ++c) off[c] = min(c, nt - 1) * xs;
    for (int r = gw; r < rows; r += nw) {
        float s[kDmMixMaxT];
        row_dot_multi<TY, kDmMixMaxT>(w + (size_t) r * rb, x, off, nt, nbk, lane, s);
#pragma unroll
        for (int c = 0; c < kDmMixMaxT; ++c)
            if (c < nt && lane == c) out[(size_t) c * ld + r] = s[c];
    }
}

__device__ __forceinline__ void dm_mix_rows(int type, const void* w, int rows, int n_in, const block_q8_1* x, int nt,
                                            float* out, int ld, int gw, int nw, int lane) {
    const int xs = n_in / 32;
    switch (type) {
        case 12: dm_mix_rows_t<12>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q4_K), rows, n_in, x, xs, nt, out, ld, gw, nw, lane); break;
        case 13: dm_mix_rows_t<13>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q5_K), rows, n_in, x, xs, nt, out, ld, gw, nw, lane); break;
        case 14: dm_mix_rows_t<14>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q6_K), rows, n_in, x, xs, nt, out, ld, gw, nw, lane); break;
        case 23: dm_mix_rows_t<23>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_iq4_xs), rows, n_in, x, xs, nt, out, ld, gw, nw, lane); break;
        default: break;
    }
}

// dm_mix_rows_t for an output in mapped memory: the block's warps take kDmThreads / 32 consecutive rows, their sums
// meet in shared memory and leave as one contiguous run per token, so each store is a whole segment, not 4 bytes.
template<int TY>
__device__ __forceinline__ void dm_mix_rows_m_t(const uint8_t* w, size_t rb, int rows, int n_in, const block_q8_1* x,
                                                int xs, int nt, float* out, int ld, float (*sp)[kDmThreads / 32]) {
    constexpr int WB = kDmThreads / 32;
    const int nbk = n_in / Fmt<TY>::qk, lane = threadIdx.x & 31, wi = threadIdx.x / 32;
    int off[kDmMixMaxT];
#pragma unroll
    for (int c = 0; c < kDmMixMaxT; ++c) off[c] = min(c, nt - 1) * xs;
    for (int r0 = blockIdx.x * WB; r0 < rows; r0 += gridDim.x * WB) {
        const int r = r0 + wi;
        if (r < rows) {
            float s[kDmMixMaxT];
            row_dot_multi<TY, kDmMixMaxT>(w + (size_t) r * rb, x, off, nt, nbk, lane, s);
#pragma unroll
            for (int c = 0; c < kDmMixMaxT; ++c)
                if (c < nt && lane == c) sp[c][wi] = s[c];
        }
        __syncthreads();
        const int c = threadIdx.x / WB, j = threadIdx.x % WB;
        if (c < nt && r0 + j < rows) out[(size_t) c * ld + r0 + j] = sp[c][j];
        __syncthreads();
    }
}

__device__ __forceinline__ void dm_mix_rows_m(int type, const void* w, int rows, int n_in, const block_q8_1* x, int nt,
                                              float* out, int ld, float (*sp)[kDmThreads / 32]) {
    const int xs = n_in / 32;
    switch (type) {
        case 12: dm_mix_rows_m_t<12>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q4_K), rows, n_in, x, xs, nt, out, ld, sp); break;
        case 13: dm_mix_rows_m_t<13>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q5_K), rows, n_in, x, xs, nt, out, ld, sp); break;
        case 14: dm_mix_rows_m_t<14>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_q6_K), rows, n_in, x, xs, nt, out, ld, sp); break;
        case 23: dm_mix_rows_m_t<23>((const uint8_t*) w, (size_t) (n_in / 256) * sizeof(block_iq4_xs), rows, n_in, x, xs, nt, out, ld, sp); break;
        default: break;
    }
}

}  // namespace
}  // namespace xolotl::kernels
