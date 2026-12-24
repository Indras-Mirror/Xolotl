// src/models/qwen4exp/kernels/qsa_prompt_union.cu - see include/xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp.
//
// Query-tile block-union sparse GQA for the prompt path, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu (qsa_shared_kv) with its staging helpers
// (sparse_gqa/tile.cuh, cache.cuh) and softmax (sparse_gqa/compact.cuh). Eight adjacent queries share one CTA per KV
// head: the CTA walks the union of their selected 4-cell blocks once, each block carrying a byte of membership per
// cell (a bit per query), so K and V are staged once for the eight queries and every MMA column is a query head
// (QK = K * Q^T, PV = V^T * P). The union is built in ascending block order with a bitmap (deterministic) in place of
// NInfer's hash table. A tile whose union exceeds the configured cap (at most ULIMIT blocks) takes NInfer's split-D
// kernel instead, per query.
#include "xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/log.hpp"
#include "xolotl/prefill/i8_rows.cuh"
#include "kernels/cuda/fp4_cvt.cuh"
#include "fwht256.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.  qsa_prompt_union_warm() touches one kernel for all of them.

#include "qsa_prompt_union_common.cuh"

namespace xolotl::kernels {
namespace {

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell ----
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_q, int cap, int limit, UnionTile* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * UQ + w;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionTile& tile = tiles[blockIdx.x];
    int hi = n > 0 ? __ldg(my + n - 1) >> 2 : -1;
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // exclusive scan of the words' bit counts: four words a thread
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {   // uniform across the block
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < UCAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();   // the entries are written (and visible to the block) before their memberships
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < UCAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const unsigned lv = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) wsum[w] = lv != 0u;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) m |= (unsigned) wsum[i] << i;
        tile.count = min(base, UCAP);
        tile.live = m;
    }
}

}  // namespace
}  // namespace xolotl::kernels

#include "qsa_prompt_union_tile.cuh"
#include "qsa_prompt_union_split_d.cuh"
#include "qsa_prompt_union_nvfp4.cuh"

namespace xolotl::kernels {
namespace {

// The shared-memory opt-in of a kernel, once a device (it also loads the kernel: lazy loading takes tens of milliseconds
// at the first call, which qsa_prompt_union_warm moves to the start)
template <bool Q8, bool GATE, bool BF>
bool split_d_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(split_d_kernel<Q8, GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitSmem<Q8>)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
template <bool Q8, bool GATE, bool BF>
bool union_attn_ready() {
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(union_attn_kernel<Q8, GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(UnionSmem<Q8>)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
template <bool GATE, bool BF>
bool split_d_nvfp4_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(split_d_nvfp4_kernel<GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitNv4Smem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

template <bool Q8, bool GATE, bool BF>
bool launch_split_d(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const UnionTile* tiles, int64_t n_q, const QsaShapes& s, float* attn, const void* qf,
                    uint16_t* o16, RowQ rq, cudaStream_t st) {
    if (!split_d_ready<Q8, GATE, BF>()) return false;
    const int bytes = (int) sizeof(SplitSmem<Q8>);
    // One KV head's pages stay resident across neighboring query CTAs (z is the head).  Launched as a programmatic
    // dependent of the union walk just before it: the two share no bytes (split-D reads the tiles the union kernel
    // wrote before the walk began, and writes only the rows of the tiles the walk skips), so it needs no grid
    // dependency wait and fills the SMs a call of few union tiles leaves idle while their CTAs walk.  A query's bits
    // are its kernel's alone, as with a plain launch.
    const dim3 grid((unsigned) n_q, 1, (unsigned) s.n_head_kv);
    auto* kernel = split_d_kernel<Q8, GATE, BF>;
#if defined(PDL_LAUNCH)
    if (pdl_kernel_ok((const void*) kernel)) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = (size_t) bytes;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv,
                                  (int) s.page_size, attn, qf, o16, rq);   // an error stays for the caller's check
        return true;
    }
#endif
    kernel<<<grid, 256, bytes, st>>>(q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv,
                                     (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool Q8, bool GATE, bool BF>
bool launch_attn(const void* q, const QsaAttnPools& pools, const UnionTile* tiles, int groups, int64_t n_q,
                 const QsaShapes& s, float* attn, const void* qf, uint16_t* o16, RowQ rq, cudaStream_t st) {
    if (!union_attn_ready<Q8, GATE, BF>()) return false;
    const int bytes = (int) sizeof(UnionSmem<Q8>);
    union_attn_kernel<Q8, GATE, BF><<<dim3((unsigned) groups, (unsigned) s.n_head_kv), 256, bytes, st>>>(
        q, pools, tiles, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool GATE, bool BF>
bool launch_split_d_nvfp4(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                          int64_t cap, int64_t n_q, const QsaShapes& s, float* attn, const void* qf, uint16_t* o16,
                          RowQ rq, cudaStream_t st) {
    if (!split_d_nvfp4_ready<GATE, BF>()) return false;
    const int bytes = (int) sizeof(SplitNv4Smem);
    split_d_nvfp4_kernel<GATE, BF><<<dim3((unsigned) n_q, 1, (unsigned) s.n_head_kv), 256, bytes, st>>>(
        q, pools, ids, steps, (int) cap, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool BF>
bool union_impl(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const void* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    if (n_q <= 0) return true;
    if (s.head_dim != 256 || s.n_head != (int64_t) UHEADS * s.n_head_kv || s.idx_block != 4 || cap <= 0 || !ids ||
        !steps || !pools.page_table || cap > 4 * 513 || scratch == nullptr ||
        scratch_bytes < qsa_prompt_union_scratch_bytes(n_q) || (q_codes && (!q_full || !q_scales || s.n_head_kv > 8)))
        return false;
    if (pools.k_q80 || pools.v_q51) return false;
    const bool fp4 = pools.k_q4 != nullptr;
    const bool q8 = !fp4 && pools.k_q != nullptr;
    if (fp4) {
        if (!pools.v_q4 || !pools.kv_fp4 || ((uintptr_t) pools.k_q4 & 15) != 0 || ((uintptr_t) pools.v_q4 & 15) != 0)
            return false;
    } else if (pools.v_q4) {
        return false;
    } else if (q8) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
    } else if (!pools.k_pool || !pools.v_pool) {
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(((uintptr_t) scratch + 255) & ~(uintptr_t) 255);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    RowQ rq{q_codes, q_scales, reinterpret_cast<int*>(tiles + groups), nullptr};
    rq.pamax = reinterpret_cast<float*>(rq.count + n_q);
    if (q_codes) cudaMemsetAsync(rq.count, 0, (size_t) n_q * sizeof(int), st);
    const bool gate = q_full != nullptr;
    bool ok;
    if (fp4) {
        ok = gate ? launch_split_d_nvfp4<true, BF>(q, pools, ids, steps, cap, n_q, s, attn, q_full, out16, rq, st)
                  : launch_split_d_nvfp4<false, BF>(q, pools, ids, steps, cap, n_q, s, attn, q_full, out16, rq, st);
    } else {
        // the cap: XOLOTL_QSA_UNION_CAP (blocks, 1 .. ULIMIT) for a sweep, else ULIMIT; the output is deterministic for a cap
        static const int limit = [] {
            const char* e = std::getenv("XOLOTL_QSA_UNION_CAP");
            const int v = e ? std::atoi(e) : ULIMIT;
            return v < 1 ? 1 : v > ULIMIT ? ULIMIT : v;
        }();
        union_kernel<<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, limit, tiles);
        // the tiles within the cap walk their union; the wider ones take split-D, per query
        if (q8)
            ok = gate ? launch_attn<true, true, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<true, true, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                      : launch_attn<true, false, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<true, false, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
        else
            ok = gate ? launch_attn<false, true, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<false, true, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                      : launch_attn<false, false, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<false, false, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "qsa_prompt_attn_union: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return ok;
}

}  // namespace

bool qsa_prompt_union_nvfp4_ready() {
    return split_d_nvfp4_ready<true, true>();
}

void qsa_prompt_union_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, union_kernel);
    (void) cudaGetLastError();
    // the int8 and NVFP4 KV gated kernels: their first call otherwise loads them inside the first prompt
    (void) union_attn_ready<true, true, true>();
    (void) split_d_ready<true, true, true>();
    (void) split_d_nvfp4_ready<true, true>();
}
uint64_t qsa_prompt_union_scratch_bytes(int64_t n_q) {
    // the tiles, then RowQ's per-row counters and part amaxes (up to 8 KV heads)
    return (uint64_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile) + 256 + (uint64_t) n_q * (sizeof(int) + 8 * sizeof(float));
}

bool qsa_prompt_attn_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const float* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    return union_impl<false>(q, pools, ids, steps, cap, s, attn, q_full, out16, n_q, scratch, scratch_bytes, stream,
                             q_codes, q_scales);
}
bool qsa_prompt_attn_union_bf16(const uint16_t* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, const uint16_t* q_full, uint16_t* out16, int64_t n_q,
                                void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes, float* q_scales) {
    return union_impl<true>(q, pools, ids, steps, cap, s, nullptr, q_full, out16, n_q, scratch, scratch_bytes, stream,
                            q_codes, q_scales);
}

}  // namespace xolotl::kernels
