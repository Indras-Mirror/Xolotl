// src/models/qwen4exp/kernels/dec_moe_glue.cuh - the route inside the gate/up kernels: the ring's rows into
// mapped memory, the landed-word waits and the gate/up glue kernels.
// A section of dec_moe.cuh; it stands on the shared expert kernels' device code that dec_moe_prelude.cuh
// brings before it.
#pragma once

#include "dec_moe_plan.cuh"

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace xolotl::kernels {
namespace {

// ---------------------------------------------------------------- DEC_GLUE & 1: the route inside gate/up
// dm_route_kernel's mode 2 kinds (with the peer's cap) for the ring's entries r_ids (shared memory) from the
// residency rows res0 / res1 (dm_tier_rows), the counts into r_cnt (zeroed: CPU, peer, VRAM, then each further
// peer's), then the ring's header and every entry's kind (mapped, the further peers' rings, and the plan's with
// a.kinds).  Ends without a barrier after the header's stores.
__device__ void dm_ring_head(const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int tid,
                             const int32_t* r_ids, int32_t* r_kind, int32_t* r_pf, int32_t* r_cnt) {
    const int n = a.n_tok * a.k;
    if (tid < n) {
        const int32_t e = r_ids[tid];
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = r_ids[j] != e;
        r_kind[tid] = ok ? dm_tier_rows(a, res0, res1, e) : -1;
    }
    __syncthreads();
    if (a.peer_cap > 0) {   // dm_route_kernel's cap: the peer's groups past peer_cap go to the CPU pool
        int first = tid;
        const bool pe = tid < n && r_kind[tid] == 2;
        if (pe)
            for (int j = 0; j < tid; ++j)
                if (r_ids[j] == r_ids[tid] && r_kind[j] == 2) { first = j; break; }
        if (tid < kDmCap) r_pf[tid] = pe && first == tid;
        __syncthreads();
        int rank = 0;
        if (pe)
            for (int j = 0; j < first; ++j) rank += r_pf[j];
        __syncthreads();
        if (pe && rank >= a.peer_cap) r_kind[tid] = -1;
        __syncthreads();
    }
    if (tid < n) {
        if (r_kind[tid] < 0) atomicAdd(&r_cnt[0], 1);
        else if (r_kind[tid] == 2) atomicAdd(&r_cnt[1], 1);
        else if (r_kind[tid] >= 3) atomicAdd(&r_cnt[r_kind[tid]], 1);   // further peer q at 3 + q
        else atomicAdd(&r_cnt[2], 1);
    }
    __syncthreads();
    int npeers = r_cnt[1];   // every peer's entries
    for (int q = 0; q < a.n_x; ++q) npeers += r_cnt[3 + q];
    dm_xring_headers(a, r_ids, r_kind, n, tid, r_cnt + 3, r_cnt[2], r_cnt[0]);
    if (tid < n) {
        a.ring_m->ids[tid] = r_ids[tid];
        a.ring_m->kind[tid] = r_kind[tid];
        if (a.kinds) a.plan->kind[tid] = r_kind[tid];
    }
    if (tid == 0) {
        DmRing* r = a.ring_m;
        r->n_tok = a.n_tok;
        r->layer = a.layer;
        r->n_vram = r_cnt[2];
        r->n_peer = r_cnt[1];
        r->n_cpu = r_cnt[0];
        if (a.kinds) {
            a.plan->counts[2] = npeers;
            a.plan->counts[3] = r_cnt[0];
        }
    }
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 p = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// The ring's f16 rows into mapped memory: row r of x [n_tok][n_embd] fp32 as the pairs (v_j, v_{j+8}) of each 16-value group
// (xt::xh_pos's layout), rounded to nearest. A thread an eighth of a group: its four pairs, 16 bytes out.
__device__ __forceinline__ void dm_xh_rows(const float* x, uint4* dst, int n_tok, int n_embd, int tid, int nt) {
    const int n = n_tok * (n_embd / 16) * 2;
    for (int i = tid; i < n; i += nt) {
        const int g = i >> 1, q = i & 1;
        const float4 lo = __ldcg((const float4*) (x + (size_t) g * 16 + 4 * q));
        const float4 hi = __ldcg((const float4*) (x + (size_t) g * 16 + 8 + 4 * q));
        const __half2 p0 = __floats2half2_rn(lo.x, hi.x), p1 = __floats2half2_rn(lo.y, hi.y);
        const __half2 p2 = __floats2half2_rn(lo.z, hi.z), p3 = __floats2half2_rn(lo.w, hi.w);
        uint4 o;
        o.x = *reinterpret_cast<const uint32_t*>(&p0);
        o.y = *reinterpret_cast<const uint32_t*>(&p1);
        o.z = *reinterpret_cast<const uint32_t*>(&p2);
        o.w = *reinterpret_cast<const uint32_t*>(&p3);
        dst[i] = o;
    }
}

// DEC_GLUE & 2: dm_route_kernel's mode 2 (with kinds) in one block, the mapped q8_1 rows copied from `xq` (the
// same q8_1_store bits); called after the block's pdl_wait
__device__ void dm_glue_ring(const DmRouteArgs& a, const void* xq, int tid) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_pf[kDmCap], r_cnt[3 + kDmMaxX];
    const int n = a.n_tok * a.k;
    if (tid < 3 + kDmMaxX) r_cnt[tid] = 0;
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;
    if (tid < n) r_ids[tid] = __ldcg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, a.res0, a.res1, tid, r_ids, r_kind, r_pf, r_cnt);
    int npeers = r_cnt[1];
    for (int q = 0; q < a.n_x; ++q) npeers += r_cnt[3 + q];
    if (npeers > 0 || a.rows) {
        if (a.xh) dm_xh_rows(a.x, (uint4*) a.xh_m, a.n_tok, a.n_embd, tid, blockDim.x);
        else   // the q8_1 rows, 16 bytes at a time (a row is n_embd / 32 blocks of 36 bytes)
            for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = __ldcg((const uint4*) xq + i);
    }
    if (r_cnt[0] > 0) {
        const int n4 = a.n_tok * a.n_embd / 4;
        for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = __ldcg((const float4*) a.x + i);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        __threadfence_system();
        *(volatile uint32_t*) a.peer_seq_m = a.ring | (uint32_t) a.n_tok << 16 | (r_cnt[1] > 0 ? 1u << 28 : 0u) |
                                             (a.rows ? 1u << 29 : 0u);
        dm_xring_doorbells(a, r_cnt + 3);
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

__device__ __forceinline__ unsigned dm_ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// the layer's landed word, read at the kernel's start (`have`) and spun on only while it is short of `need`
__device__ __forceinline__ void dm_landed_read(const DmGlueArgs& a, unsigned& need, unsigned& have) {
    if (a.landed == nullptr) return;
    need = __ldcg(a.landed_need);
    have = dm_ld_acquire(a.landed);
}
// (the mapped stop word is read once in a while: every block polling it would crowd the link the copies come over)
__device__ __forceinline__ void dm_landed_wait(const DmGlueArgs& a, unsigned need, unsigned have) {
    if (a.landed == nullptr || have >= need) return;
    for (unsigned i = 1; dm_ld_acquire(a.landed) < need; ++i) {
        if ((i & 1023u) == 0u && a.landed_stop != nullptr && *(const volatile unsigned*) a.landed_stop == 0xffffffffu) break;
        __nanosleep(128);
    }
}

// The ring's block after a read that counts its progress (DmRouteArgs::pub_ctr), started with the read: the layer's
// residency rows into shared memory (s_res: 2 * n_expert words); once the up slices are through, every token's FFN
// input rows to mapped memory while the router runs; once the router items have written xq, its q8_1 rows while the
// top-10 runs; once the ids are out, the kinds and the header, then one fence and every doorbell.  It reads nothing the
// read writes before those counts, so it needs no pdl_wait; with `reset` it zeroes them for the layer's next window.
__device__ void dm_glue_ring_pub(const DmRouteArgs& a, const void* xq, int tid, int32_t* s_res, bool reset) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_pf[kDmCap], r_cnt[3 + kDmMaxX];
    const int n = a.n_tok * a.k;
    int32_t* const res0 = s_res;
    int32_t* const res1 = a.res1 != nullptr ? s_res + a.n_expert : nullptr;
    for (int i = tid; i < a.n_expert; i += blockDim.x) {
        res0[i] = a.res0[i];
        if (res1 != nullptr) res1[i] = a.res1[i];
    }
    if (tid < 3 + kDmMaxX) r_cnt[tid] = 0;
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr + 2) == 0u) __nanosleep(32);
    __syncthreads();
    const int n4 = a.n_tok * (a.n_embd / 4);   // the FFN input rows the CPU pool reads, 16 bytes at a time
    for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = __ldcg((const float4*) a.x + i);
    if (a.xh) dm_xh_rows(a.x, (uint4*) a.xh_m, a.n_tok, a.n_embd, tid, blockDim.x);   // the peers' f16 rows, with the router running
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr) < a.pub_target) __nanosleep(32);
    __syncthreads();
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;   // the q8_1 rows, 16 bytes at a time
    if (!a.xh)
        for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = __ldcg((const uint4*) xq + i);
    if (tid == 0) {
        while (dm_ld_acquire(a.pub_ctr + 1) == 0u) __nanosleep(32);
        if (reset) {
            a.pub_ctr[0] = 0u;
            a.pub_ctr[1] = 0u;
            a.pub_ctr[2] = 0u;
        }
    }
    __syncthreads();
    if (tid < n) r_ids[tid] = __ldcg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, res0, res1, tid, r_ids, r_kind, r_pf, r_cnt);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        *(volatile uint32_t*) a.peer_seq_m = a.ring | (uint32_t) a.n_tok << 16 | (r_cnt[1] > 0 ? 1u << 28 : 0u) |
                                             (a.rows ? 1u << 29 : 0u);
        dm_xring_doorbells(a, r_cnt + 3);
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

// native_gu2_kernel's rows with the VRAM plan built in the block (dm_route_kernel's kinds and dm_group for the VRAM
// tier: an entry is CUDA0's when its id is valid, not repeated within its token and ptab holds its blob).  The blocks
// are co-resident and loop over the (row block, group) items, so each plans once.  Two blocks an SM: the row loop
// keeps its full register budget.
//
// The plan keeps one mask of tokens per expert id (shared atomics, so no pass over the other entries); each entry
// reads its rank, its group's size and whether it opens the group off that mask.  Group indices and starts come from
// warp scans and the warp totals.  Entry order, group order and places are those of dm_group_keys.
constexpr int kDmGlueExperts = 1024;   // expert ids the mask table covers
constexpr int kDmGlueTokens = 32;      // tokens a 32-bit mask holds

template<int TG, int TU = TG>
__global__ void __launch_bounds__(256, 2) dm_glue_gu_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up,
                                                            block_q8_1* __restrict__ hq) {
    __shared__ int32_t s_ids[kDmCap], s_start[kDmCap + 1], s_tok[kDmCap];
    __shared__ unsigned long long s_ptr[kDmCap];
    constexpr int kDmWarps = kDmCap / 32;
    __shared__ uint32_t s_tab[kDmGlueExperts];
    __shared__ uint16_t s_gs[kDmGlueExperts];
    __shared__ int2 s_wtot[kDmWarps];
    __shared__ int s_dup;
    __shared__ alignas(16) uint32_t s_grid_buf[gu2::Fmt2<TG>::kGridWords];
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    const bool lead = blockIdx.x == 0;
    if (!lead) pdl_trigger();   // the lead block lets the SwiGLU and down launches start once the plan is out
    const int nwork = (int) gridDim.x - (a.ring_on ? 1 : 0);
    if (a.ring_on && (int) blockIdx.x == nwork) {   // the ring's block
        if (a.ring.pub_ctr != nullptr) {
            dm_glue_ring_pub(a.ring, a.xq, tid, (int32_t*) s_tab, true);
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
    unsigned lw_need = 0u, lw_have = 0u;
    if (tid == 0) dm_landed_read(a, lw_need, lw_have);
    for (int i = tid; i < a.n_expert; i += 256) s_tab[i] = 0u;
    if (tid == 0) s_dup = 0;
    const uint32_t* s_grid = gu2::stage_grid<TG>(s_grid_buf, tid);
    if (tid == 0 && (int) blockIdx.x * 16 < a.n_expert)   // the layer's table into L2
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptab + blockIdx.x * 16));
    const int tok = tid / a.k, warp = tid >> 5, lane = tid & 31;
    __syncthreads();   // the masks are zero before any entry marks one
    pdl_wait();
    if (tid == 0) dm_landed_wait(a, lw_need, lw_have);   // before the plan: no launch after this one reads a blob early
    // the table entry is read at once; the marking and the barrier hide its latency
    const int32_t e0 = tid < n ? __ldcg(a.ids + tid) : -1;
    const bool inr = e0 >= 0 && e0 < a.n_expert;
    const unsigned long long praw = inr ? a.ptab[e0] : 0ull;
    if (tid < n) s_ids[tid] = e0;
    if (inr && (atomicOr(&s_tab[e0], 1u << tok) >> tok & 1u) != 0u) s_dup = 1;   // a repeat within a token
    __syncthreads();
    // an entry counts once per token and only when ptab holds its blob (a function of the id: a mask never mixes)
    bool dup = false;
    if (s_dup != 0)
        for (int j = inr ? tok * a.k : tid; j < tid; ++j) dup |= s_ids[j] == e0;
    const bool valid = inr && praw != 0ull && !dup;
    const uint32_t bits = inr ? s_tab[e0] : 0u;
    const uint32_t low = inr ? (bits & ((1u << tok) - 1u)) : 0u;   // the earlier tokens that route to the expert
    const bool is_first = valid && low == 0u;
    const int gcnt = is_first ? __popc(bits) : 0;
    int cinc = gcnt;
    unsigned fb = 0u;
    if (warp < kDmWarps) {   // entries are at most kDmCap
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
        for (uint32_t m = bits; m != 0u; m &= m - 1u) s_tok[gs + r++] = __ffs(m) - 1;   // the group's tokens in order
        s_gs[e0] = (uint16_t) gs;   // the group's start, for the lead block's places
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
    const int nx = (int) (2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS;
    const int items = nx * ng;   // one (row block, group) item each: every group's rows spread over all blocks
    const auto* xq = (const block_q8_1*) a.xq;
    for (int it = blockIdx.x; it < items; it += nwork) {
        const int bx = it % nx, g = it / nx;
        const int row = bx * GU2_ROWS + 2 * warp;   // rows row, row + 1: both gate or both up
        if (row < 2 * L.n_ff)
            gu2::pair_gu<TG, TU>((const uint8_t*) s_ptr[g], row, s_start[g], s_start[g + 1], s_tok, xq, L, gate, up,
                                 s_grid, lane);
    }
}

// co-resident blocks on the current device, an eighth of the SMs left to the side streams (shared expert, ring)
template<int TG, int TU = TG> int dm_glue_blocks() {
    static int b[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (b[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_glue_gu_kernel<TG, TU>, 256, 0) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        b[dev] = std::max(1, (sms - sms / 8) * per);
    }
    return b[dev];
}

// dm_glue_gu_kernel for gate/up formats without gu2 row pairs (NVFP4): the same VRAM plan built in the block, then
// native_gu_multi_kernel's block rows (dm_gu_item, the same calls in the same order) as the items.  Four blocks an SM:
// the row loop is latency-bound and needs the occupancy more than the registers.  The blocks stay resident until the
// items run out, so an eighth of the SMs is left to the side streams (the shared expert); the items are handed out by
// a counter as blocks free up, so the blocks finish together.  The ring's block is block 1, resident from the start.
// dm_glue_gu1_kernel's item counter and finished-block count (one gate/up launch at a time on a device)
__device__ unsigned int g_dm_glue1_work[2];

template<int TG>
__global__ void __launch_bounds__(256, 4) dm_glue_gu1_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                             float* __restrict__ gate, float* __restrict__ up,
                                                             block_q8_1* __restrict__ hq);

}  // namespace
}  // namespace xolotl::kernels
