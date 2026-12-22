// src/kernels/cuda/window_gemm.cu - see include/xolotl/kernels/window_gemm.hpp: the activation packs, the plan and the
// dispatch to the kernel instantiations (window_gemm_f8.cu, window_gemm_nvfp4.cu).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include "xolotl/log.hpp"

namespace xolotl::kernels::wgemm {
namespace {

using detail::Args;
using detail::Kernel;
using detail::TmArgs;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
[[noreturn]] void refuse(const char* what, const Call& c) {
    xolotl::log::error("xolotl", "window gemm: %s (%lld x %lld)", what, (long long) c.m[0].rows, (long long) c.K);
    std::exit(1);
}

// ---- activations

constexpr int kPackThreads = 512;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// as dense_ops' block_sum (the same order, so norm_pack matches rms_norm_rows bit for bit)
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}
__device__ __forceinline__ uint16_t bf16_bits(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// The pack kernels start their dependents at once (the products stage weights meanwhile) and wait for their inputs.
__global__ void __launch_bounds__(256) pack_kernel(const float* x, int64_t ld_x, int64_t K, int64_t n, uint16_t* out) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / K, c = i - t * K;
    out[i] = bf16_bits(x[t * ld_x + c]);
}

__global__ void __launch_bounds__(256) pack_vec4_kernel(const float4* __restrict__ x, int64_t n4, uint2* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 r;
    r.x = *reinterpret_cast<const unsigned*>(&a);
    r.y = *reinterpret_cast<const unsigned*>(&b);
    out[i] = r;
}

__device__ __forceinline__ float widen(float v) { return v; }
__device__ __forceinline__ float widen(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

// Vectorized norm_pack for BF16 residual rows when K is a multiple of 8 (e.g. K = 5120 -> 640 uint4s, 512 threads).
// Loads and stores are 16 bytes a thread; the sum of squares still runs in rms_norm_rows' order (thread t takes
// elements t, t + 512, ...), read back from a shared copy of the row.
constexpr int kPackVecThreads = kPackThreads;
constexpr int kPackVecMaxChunks = 2;   // up to 512 * 2 * 8 = 8192 elements
__global__ void __launch_bounds__(kPackVecThreads) norm_pack_bf16_vec8_kernel(const uint4* __restrict__ x,
                                                                              const float4* __restrict__ w, float eps,
                                                                              int64_t K, uint4* __restrict__ out,
                                                                              float4* __restrict__ xn) {
    __shared__ float red[kPackVecThreads / 32];
    __shared__ uint16_t row[kPackVecMaxChunks * kPackVecThreads * 8];
    pdl_launch_dependents();
    const int tid = threadIdx.x;
    const int n8 = (int) (K >> 3);
    float4 w0[kPackVecMaxChunks], w1[kPackVecMaxChunks];
    int n_held = 0;
#pragma unroll
    for (int j = 0; j < kPackVecMaxChunks; ++j) {
        const int idx = tid + j * kPackVecThreads;
        if (idx < n8) {
            w0[j] = w[2 * idx];
            w1[j] = w[2 * idx + 1];
            ++n_held;
        }
    }
    pdl_wait();
    const uint4* xr = x + (int64_t) blockIdx.x * n8;
    uint4* o = out + (int64_t) blockIdx.x * n8;
    float4* yr = xn ? xn + (int64_t) blockIdx.x * (2 * n8) : nullptr;
    float xv[kPackVecMaxChunks][8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kPackVecMaxChunks; ++j) {
        if (j < n_held) {
            const uint4 raw = xr[tid + j * kPackVecThreads];
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            xv[j][0] = f0.x; xv[j][1] = f0.y; xv[j][2] = f1.x; xv[j][3] = f1.y;
            xv[j][4] = f2.x; xv[j][5] = f2.y; xv[j][6] = f3.x; xv[j][7] = f3.y;
            reinterpret_cast<uint4*>(row)[tid + j * kPackVecThreads] = raw;
        }
    }
    __syncthreads();
    for (int c = tid; c < K; c += kPackVecThreads) {
        const float v = widen(row[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) K + eps);
#pragma unroll
    for (int j = 0; j < kPackVecMaxChunks; ++j) {
        if (j < n_held) {
            const int idx = tid + j * kPackVecThreads;
            const float4 y0 = {xv[j][0] * inv * w0[j].x, xv[j][1] * inv * w0[j].y,
                               xv[j][2] * inv * w0[j].z, xv[j][3] * inv * w0[j].w};
            const float4 y1 = {xv[j][4] * inv * w1[j].x, xv[j][5] * inv * w1[j].y,
                               xv[j][6] * inv * w1[j].z, xv[j][7] * inv * w1[j].w};
            if (yr) {
                yr[2 * idx] = y0;
                yr[2 * idx + 1] = y1;
            }
            const __nv_bfloat162 c0 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 c1 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 c2 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 c3 = __floats2bfloat162_rn(y1.z, y1.w);
            uint4 r;
            r.x = *reinterpret_cast<const unsigned*>(&c0);
            r.y = *reinterpret_cast<const unsigned*>(&c1);
            r.z = *reinterpret_cast<const unsigned*>(&c2);
            r.w = *reinterpret_cast<const unsigned*>(&c3);
            o[idx] = r;
        }
    }
}

// A row of up to kPackHeld values a thread: its weights are read before the wait (they are constant) and its values once,
// kept in registers for the second pass; longer rows loop.  The sums and products are rms_norm_rows' in its order.
constexpr int kPackHeld = 16;
template <class X>
__global__ void __launch_bounds__(kPackThreads) norm_pack_kernel(const X* x, const float* __restrict__ w, float eps,
                                                                 int64_t K, uint16_t* out, float* xn) {
    __shared__ float red[32];
    pdl_launch_dependents();
    const int tid = threadIdx.x, bd = blockDim.x;
    const bool held = K <= (int64_t) kPackHeld * bd;
    const int n = held ? (int) (K > tid ? (K - tid + bd - 1) / bd : 0) : 0;   // this thread's values: tid + j * bd
    float wv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) wv[j] = j < n ? w[tid + j * bd] : 0.0f;
    pdl_wait();
    const X* xr = x + (int64_t) blockIdx.x * K;
    float* yr = xn ? xn + (int64_t) blockIdx.x * K : nullptr;
    uint16_t* o = out + (int64_t) blockIdx.x * K;
    if (held) {
        float xv[kPackHeld];
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j) xv[j] = j < n ? widen(xr[tid + j * bd]) : 0.0f;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j)
            if (j < n) ss = fmaf(xv[j], xv[j], ss);
        const float inv = rsqrtf(block_sum(ss, red) / (float) K + eps);
#pragma unroll
        for (int j = 0; j < kPackHeld; ++j)
            if (j < n) {
                const float v = xv[j] * inv * wv[j];
                if (yr) yr[tid + j * bd] = v;
                o[tid + j * bd] = bf16_bits(v);
            }
        return;
    }
    float ss = 0.0f;
    for (int64_t c = tid; c < K; c += bd) ss = fmaf(widen(xr[c]), widen(xr[c]), ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) K + eps);
    for (int64_t c = tid; c < K; c += bd) {
        const float v = widen(xr[c]) * inv * w[c];
        if (yr) yr[c] = v;
        o[c] = bf16_bits(v);
    }
}

// ---- the plan

struct Plan {
    const Kernel* k = nullptr;
    int tiles = 0, ks = 1, cps = 0, nchunks = 0, grid = 1;
};

std::atomic<int> plan_dev{-1};   // plan_device

// the SM count of the device that plans (plan_device's, else the current one)
int sm_count() {
    static std::mutex mu;
    static std::map<int, int> known;
    int dev = plan_dev.load(std::memory_order_relaxed);
    if (dev < 0) cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    const auto it = known.find(dev);
    if (it != known.end()) return it->second;
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
    return known[dev] = v > 0 ? v : 1;
}

// blocks of k that fit on the planning device at once: its blocks per SM (the same on every card of the architecture,
// read on the current one after raising the kernel's smem allowance there) times the planning device's SMs
int resident(const Kernel& k) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, int> known;   // per device and kernel: blocks per SM
    int dev = 0;
    cudaGetDevice(&dev);
    int per_sm = 0;
    {
        std::lock_guard<std::mutex> lock(mu);
        const auto it = known.find({dev, k.entry()});
        if (it != known.end()) {
            per_sm = it->second;
        } else {
            cudaFuncSetAttribute(k.entry(), cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.entry(), k.threads, k.smem);
            check("window gemm: occupancy");
            per_sm = known[{dev, k.entry()}] = std::max(1, per_sm);
        }
    }
    return per_sm * sm_count();
}

// An F8 call's warps per block (its K slices), from its shapes alone: more slices when its 16-row tiles are few
int f8_warps(const Call& c) {
    int64_t tiles = 0;
    for (int i = 0; i < c.n; ++i) tiles += (c.m[i].rows + 15) / 16;
    if (c.K % 512 == 0 && tiles < 512) return 8;
    return c.K % 256 == 0 ? 4 : 2;
}

const Kernel& kernel_for(const Call& c, int nt) {
    const bool swiglu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 && swiglu) refuse("an FP8 or BF16 SwiGLU pair", c);
    if (c.fmt == Format::F8) return detail::f8(f8_warps(c), nt);
    if (c.fmt == Format::Bf16) return detail::bf16(nt);
    if (c.fmt == Format::Q8) return detail::q8(nt);
    return swiglu ? detail::nvfp4_swiglu() : detail::nvfp4();
}

}  // namespace

int k_chunk(Format f) {
    if (f == Format::F8) return detail::f8(2, 1).ch;   // the fewest warps, the narrowest K an F8 call can take
    Call c{};
    c.fmt = f;
    return kernel_for(c, 1).ch;
}

namespace {

// The slice count from the call's shapes and the device alone (the T = 1..8 kernel's residency for every T and one group of
// rows): the fewest rounds of items over the resident blocks times the chunks an item streams, plus its share of the
// slices' sums.  A call of several groups takes the same slices, so a row's bits are those of a call of one group.
Plan plan_for(const Call& c, int groups = 1) {
    Plan p;
    p.k = &kernel_for(c, 1);
    const int nm = p.k->nm, rs = p.k->rs;
    p.tiles = 0;
    if (nm == 2) p.tiles = (int) ((c.m[0].rows + rs - 1) / rs);
    else
        for (int i = 0; i < c.n; ++i) p.tiles += (int) ((c.m[i].rows + rs - 1) / rs);
    p.nchunks = (int) (c.K / p.k->ch);
    if (c.fmt == Format::F8) {   // whole K in each block: one item a tile, no slices
        p.cps = p.nchunks;
        p.grid = p.tiles;
        return p;
    }
    const int64_t R = resident(*p.k);
    const int cb = c.fmt == Format::Q8 ? p.k->ch : c.fmt == Format::Bf16 ? 2 * p.k->ch : p.k->ch / 2;   // weight bytes per row per chunk
    const double sums = 1.0 + 64.0 / cb;   // an item's fixed cost in chunks: its pipeline turn and its slice's sums
    if (groups > 1) {   // one group's slices: a row's sums do not depend on the rows beside it
        Plan one = plan_for(c);
        one.grid = (int) std::min<int64_t>((int64_t) one.tiles * one.ks * groups, R);
        return one;
    }
    const int ks_max = std::min(p.nchunks, 64);
    double best = 1e30;
    for (int ks = 1; ks <= ks_max; ++ks) {
        const int cps = (p.nchunks + ks - 1) / ks, kse = (p.nchunks + cps - 1) / cps;
        if (kse != ks) continue;
        const int64_t items = (int64_t) p.tiles * kse * groups;
        // plus the tile's last block's walk over the slices' sums, about a quarter chunk a slice at 16 rows (40 slices
        // of a 256-row matrix cost 15.7 us at T = 16 against 7.7 at 10)
        const double tail = kse > 1 ? 0.25 * kse : 0.0;
        const double cost = (double) ((items + R - 1) / R) * (cps + (kse > 1 ? sums : 0.0)) + tail;
        if (cost < best - 1e-9) {
            best = cost;
            p.ks = kse;
            p.cps = cps;
        }
    }
    p.grid = (int) std::min<int64_t>((int64_t) p.tiles * p.ks * groups, R);
    return p;
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// an NVFP4 matrix's codes ([rows][K / 2] bytes) as boxes of 128 bytes x rs rows, swizzled by 128 bytes (cached: the
// maps of a model's matrices are made once)
detail::WMap code_map(const Matrix& m, int64_t K, int rs) {
    static std::mutex mu;
    static std::map<std::tuple<const void*, int64_t, int64_t, int>, detail::WMap> cache;
    const auto key = std::make_tuple(m.w, m.rows, K, rs);
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    const EncodeFn f = encode_fn();
    if (f == nullptr) refuse("cuTensorMapEncodeTiled is unavailable", Call{});
    CUtensorMap t;
    const cuuint64_t dim[2] = {(cuuint64_t) (K / 2), (cuuint64_t) m.rows}, str[1] = {(cuuint64_t) (K / 2)};
    const cuuint32_t box[2] = {128, (cuuint32_t) rs}, es[2] = {1, 1};
    if (f(&t, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*) const_cast<uint8_t*>(m.w), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        refuse("tensor map", Call{});
    detail::WMap d;
    static_assert(sizeof d == sizeof t, "a map argument is the descriptor's size");
    std::memcpy(&d, &t, sizeof d);
    return cache[key] = d;
}

int64_t part_rows(const Call& c) {
    if (c.epi == Epilogue::SwiGLU) return 2 * c.m[0].rows;
    int64_t r = 0;
    for (int i = 0; i < c.n; ++i) r += c.m[i].rows;
    return r;
}

// one thread per (row, 32-value block): the fp16 scale to the scale plane, the 32 codes to the code plane
__global__ void q8_planes_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K, uint8_t* __restrict__ dst) {
    const int64_t nb = K / 32, i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    const int64_t r = i / nb, b = i - r * nb;
    const uint8_t* blk = src + i * 34;
    uint8_t* codes = dst + r * K + b * 32;
    for (int k = 0; k < 32; ++k) codes[k] = blk[2 + k];
    uint8_t* sc = dst + rows * K + (r * nb + b) * 2;
    sc[0] = blk[0];
    sc[1] = blk[1];
}

}  // namespace

void q8_planes(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream) {
    if (K % 32 != 0) refuse("Q8 planes of K not a multiple of 32", Call{});
    const int64_t n = rows * (K / 32);
    q8_planes_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rows, K, (uint8_t*) planes);
    check("window gemm: q8 planes");
}

std::size_t act_bytes(int64_t K) { return (size_t) kRows * K * sizeof(uint16_t); }

void pack(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream) {
    if (T <= 0) return;
    const int64_t n = (int64_t) T * K;
    if (ld_x == K && (K & 3) == 0 && (((uintptr_t) x | (uintptr_t) act) & 15) == 0) {
        const int64_t n4 = n >> 2;
        launch_pdl(pack_vec4_kernel, dim3((unsigned) ((n4 + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
                   reinterpret_cast<const float4*>(x), n4, reinterpret_cast<uint2*>(act));
    } else {
        launch_pdl(pack_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, ld_x, K, n,
                   (uint16_t*) act);
    }
    check("window gemm: pack");
}

void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    launch_pdl(norm_pack_kernel<float>, dim3(T), dim3(kPackThreads), 0, (cudaStream_t) stream, x, w, eps, K, (uint16_t*) act, xn);
    check("window gemm: norm_pack");
}

void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    if (T <= 0) return;
    if ((K & 7) == 0 && K <= (int64_t) kPackVecMaxChunks * kPackVecThreads * 8 &&
        (((uintptr_t) x | (uintptr_t) w | (uintptr_t) act | (uintptr_t) xn) & 15) == 0) {
        launch_pdl(norm_pack_bf16_vec8_kernel, dim3(T), dim3(kPackVecThreads), 0, (cudaStream_t) stream,
                   reinterpret_cast<const uint4*>(x), reinterpret_cast<const float4*>(w), eps, K,
                   reinterpret_cast<uint4*>(act), reinterpret_cast<float4*>(xn));
    } else {
        launch_pdl(norm_pack_kernel<uint16_t>, dim3(T), dim3(kPackThreads), 0, (cudaStream_t) stream, x, w, eps, K,
                   (uint16_t*) act, xn);
    }
    check("window gemm: norm_pack");
}

void plan_device(int device) { plan_dev.store(device, std::memory_order_relaxed); }

void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets) {
    const Plan p = plan_for(c);
    partial_floats = p.ks > 1 ? (size_t) p.ks * kRows * part_rows(c) : 0;
    tickets = p.ks > 1 ? (size_t) p.tiles : 0;
}

void gemm(const Call& c, const void* act, int T, const Workspace& ws, void* stream) {
    if (T <= 0) return;
    const int groups = (T + kRows - 1) / kRows;
    if (groups > 1 && c.fmt == Format::F8) {   // FP8 slices K inside a block: its row groups run as calls of their own
        for (int r0 = 0; r0 < T; r0 += kRows) {
            Call g = c;
            for (int i = 0; i < c.n; ++i) {
                if (g.m[i].y) g.m[i].y += (int64_t) r0 * c.m[i].ld_y;
                if (g.m[i].y16) g.m[i].y16 += (int64_t) r0 * c.m[i].ld_y;
            }
            gemm(g, static_cast<const uint16_t*>(act) + (int64_t) r0 * c.K, std::min(kRows, T - r0), ws, stream);
        }
        return;
    }
    const Plan p = plan_for(c, groups);
    if (c.n < 1 || c.n > kMaxMatrices || (c.epi == Epilogue::SwiGLU && (c.n != 2 || c.m[1].rows != c.m[0].rows)))
        refuse("matrices", c);
    if (c.act_out && c.epi != Epilogue::SwiGLU) refuse("bf16 rows out of a product other than SwiGLU", c);
    if (c.K % p.k->ch != 0) refuse("K is not a multiple of the chunk", c);
    for (int i = 0; i < c.n; ++i) {
        if (((uintptr_t) c.m[i].w & 15) != 0) refuse("unaligned matrix", c);
        if (c.fmt == Format::Nvfp4 && c.m[i].rows % 128 != 0) refuse("NVFP4 rows not a multiple of 128", c);
        if (c.m[i].row_scales && c.fmt != Format::F8) refuse("a scale per row on a matrix other than F8", c);
    }
    const int64_t pr = part_rows(c);
    if (p.ks > 1 && ((size_t) groups * p.ks * kRows * pr > ws.partial_floats || (size_t) groups * p.tiles > ws.tickets_n))
        refuse("workspace too small", c);
    const int nt = T > 32 ? 8 : T > 16 ? 4 : T > 8 ? 2 : 1;   // 8-column tiles; a row's sums are the same in any
    // an NVFP4 window runs the wide blocks over the plan's slices (the same sums), its tiles their rows'
    const bool wide = c.fmt == Format::Nvfp4;
    const Kernel& k = !wide ? kernel_for(c, nt) : c.epi == Epilogue::SwiGLU ? detail::nvfp4_swiglu_wide(nt) : detail::nvfp4_wide(nt);
    const int64_t R = resident(k);   // (also its smem allowance)
    int tiles = p.tiles, grid = p.grid;
    if (wide) {
        tiles = 0;
        if (c.epi == Epilogue::SwiGLU) tiles = (int) ((c.m[0].rows + k.rs - 1) / k.rs);
        else
            for (int i = 0; i < c.n; ++i) tiles += (int) ((c.m[i].rows + k.rs - 1) / k.rs);
        grid = (int) std::min<int64_t>((int64_t) tiles * p.ks * groups, R);
    }
    Args a{};
    int t0 = 0;
    int64_t off = 0;
    for (int i = 0; i < c.n; ++i) {
        a.w[i] = c.m[i].w;
        a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.fmt == Format::Q8 ? c.K : c.K / 2);
        a.rows[i] = c.m[i].rows;
        a.scale[i] = c.m[i].scale;
        a.row_scales[i] = c.m[i].row_scales;
        a.y[i] = c.m[i].y;
        a.y16[i] = c.m[i].y16;
        a.ld_y[i] = c.m[i].ld_y;
        a.row_off[i] = off;
        a.tile0[i] = t0;
        off += c.m[i].rows;
        if (c.epi != Epilogue::SwiGLU) t0 += (int) ((c.m[i].rows + k.rs - 1) / k.rs);
    }
    a.tile0[c.n] = c.epi == Epilogue::SwiGLU ? tiles : t0;
    a.n = c.epi == Epilogue::SwiGLU ? 1 : c.n;
    a.K = c.K;
    a.part_rows = pr;
    a.T = T;
    a.groups = groups;
    a.tiles = tiles;
    a.ks = p.ks;
    a.cps = p.cps;
    a.nchunks = p.nchunks;
    a.epi = (int) c.epi;
    a.act = (const uint16_t*) act;
    a.act_out = (uint16_t*) c.act_out;
    a.partial = ws.partial;
    a.tickets = ws.tickets;
    if (k.fn_tm) {
        TmArgs t{};
        t.a = a;
        for (int i = 0; i < c.n; ++i) t.wmap[i] = code_map(c.m[i], c.K, k.rs);
        launch_pdl(k.fn_tm, dim3((unsigned) grid), dim3((unsigned) k.threads), (size_t) k.smem, (cudaStream_t) stream, t);
    } else {
        launch_pdl(k.fn, dim3((unsigned) grid), dim3((unsigned) k.threads), (size_t) k.smem, (cudaStream_t) stream, a);
    }
    check("window gemm");
}

}  // namespace xolotl::kernels::wgemm
