// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. A block takes the query heads of one key/value head over a run of positions: its rows
// are (head, position) pairs, head-major, 16 a warp. The keys of tile t + 1 are scored while tile t's softmax and values
// run. An int8 or E4M3 cache's raw rows come into a ring of their own and a helper warp converts them to fp16 tiles.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2); a row's output is multiplied by sigmoid of its gate as it is stored.
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xolotl::models::museglimmer {
namespace {

namespace bk = xolotl::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#if XOLOTL_CUDA_CC >= 90
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

#endif  // XOLOTL_CUDA_CC >= 90

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] of the keys, of the values (fp16: halves, box 64 x 1 x kKeys; else bytes, 128)
    MapArg ksmap, vsmap;   // int8: [cells][16] bytes from the cell's scales on (box 16 x kKeys)
    // the blocks (blockIdx.x, kv heads alternating): the first `big` take 16 * kConsumers / G positions each from the
    // chunk's end down, the rest `small` positions each from row `split` down (shape(), so the last wave is not a few
    // full blocks on a card otherwise idle)
    int big, small, split;
};

constexpr int kConsumers = 7;   // a block's computing warps; one more stages (fp16) or fetches and converts (int8, E4M3)

#if XOLOTL_CUDA_CC >= 90
// KF: the cache format (KvType); kKeys keys a tile, kStages fp16 tile stages, kRawStages raw ones (int8, E4M3)
template <int KF, int kKeys, int kStages, int kRawStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    // a raw stage (int8, E4M3): the keys' codes, the values' codes, then (int8) each row's 16 bytes of scales
    // (NVFP4: a row's codes are HD / 2 bytes, and like int8 each row takes 16 bytes of scales: 8 a head)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (KF == (int) KvType::I8 || KF == (int) KvType::N4 ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr int kBarAt = kRawAt + (kDirect ? 0 : kRawStages * kRaw);
    static constexpr size_t smem() { return (size_t) kBarAt + (2 * kStages + kRawStages) * 8; }   // then the barriers
};

template <int KF, int kKeys, int kStages, int kRawStages>
__global__ void __launch_bounds__(Cfg<KF, kKeys, kStages, kRawStages>::kThreads, 1)
    attn_prompt_kernel(const __grid_constant__ PromptArgs a, int rows) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;   // static: read inside lambdas (MSVC)
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                                 // a stage read by every consumer
    uint64_t* rfull = empty + kStages;                                // a raw stage's rows in
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;                   // positions a block
    const int active = (P * G + 15) / 16;             // its consumers holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, C::kDirect ? 1 : 32), bar_init(empty + s, active);
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // a tile's first cell: a block's keys span less than a ring and a ring is whole tiles, so a tile is consecutive cells;
    // keys past the map's cells (the chunk's end) come in as zeros, keys of a tile outside [kmin, kmax] are written cells
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    if (wp == kConsumers && C::kDirect) {
        if (lane != 0) return;   // the producer: tile i into stage i % kStages once its last use is released
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, c0 = cell0(t0 + i);
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            uint8_t* st = sm + s * C::kStage;
            bar_expect(full + s, C::kStage);
            tma3(st, &a.kmap, 0, h, c0, full + s);
            tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
            tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
            tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
        }
        return;
    }
    if constexpr (!C::kDirect) if (wp == kConsumers) {   // int8, E4M3: tile i's raw rows into raw stage i % kRawStages (lane
                                                       // 0), converted into stage i % kStages by the warp
        const auto fetch = [&](int i) {
            if (lane != 0) return;
            const int r = i % kRawStages, c0 = cell0(t0 + i);
            uint8_t* raw = sm + C::kRawAt + r * C::kRaw;
            bar_expect(rfull + r, C::kRaw);
            tma3(raw, &a.kmap, 0, h, c0, rfull + r);
            tma3(raw + kKeys * C::kRowB, &a.vmap, 0, h, c0, rfull + r);
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                tma2(raw + C::kRawCodes, &a.ksmap, 0, c0, rfull + r);
                tma2(raw + C::kRawCodes + kKeys * 16, &a.vsmap, 0, c0, rfull + r);
            }
        };
        const auto convert = [&](const uint8_t* raw, __half* kt, int x0, int step) {
            constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
#pragma unroll 4
            for (int x = x0; x < n; x += step) {
                const int row = x / per_row, c = x - row * per_row;   // key rows then value rows
                uint4 out;
                if constexpr (KF == (int) KvType::N4) {   // the row's 4 code bytes of piece c, its group's scale byte
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                      raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once: the
                    // product of an int8 and an fp16 is exact in fp32, so this is (float) c * scale rounded to fp16
                    const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
                const int part = row >= kKeys, rr = row - part * kKeys;
                *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
            }
        };
        for (int i = 0; i < kRawStages && t0 + i <= t1; ++i) fetch(i);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, r = i % kRawStages;
            bar_wait(rfull + r, (unsigned) ((i / kRawStages) & 1));
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(sm + C::kRawAt + r * C::kRaw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);   // every lane: its rows written
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // its reads of the raw stage before the refill
            __syncwarp();
            if (t0 + i + kRawStages <= t1) fetch(i + kRawStages);
        }
        return;
    }
    if (wp >= active) return;   // no rows: off the tensor pipe
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };
    float sc[NK][4] = {};
    bar_wait(full, 0);
    qk(keys_of(0), sc);
    for (int i = 0; t0 + i <= t1; ++i) {
        const int s = i % kStages, tile = t0 + i;
        float sn[NK][4] = {};
        if (tile < t1) {
            const int s1 = (i + 1) % kStages;
            bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
            qk(keys_of(s1), sn);
        }
        soft_pv(tile, sc, keys_of(s) + kKeys * HD);
        if constexpr (C::kDirect) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
#pragma unroll
        for (int x = 0; x < NK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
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

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

#endif  // XOLOTL_CUDA_CC >= 90

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM (a consumer alone on
// its scheduler runs faster than two sharing one).  Every row's arithmetic is the same in any block.
int shape(PromptArgs& a, int rows, int G) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * kConsumers / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

#if XOLOTL_CUDA_CC >= 90
template <int KF, int kKeys, int kStages, int kRawStages = 0>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static_assert(C::smem() <= 99 * 1024, "one block an SM");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const cuuint64_t cells = (cuuint64_t) std::min<int64_t>(kv.cap, a.pos0 + rows), nkv = (cuuint64_t) a.sh.n_kv;
    if constexpr (C::kDirect) {
        const cuuint64_t dim[3] = {HD, nkv, cells};
        const cuuint32_t box[3] = {64, 1, kKeys};
        const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) kv.cs}, vs[2] = {HD * 2, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
        const cuuint64_t rb = C::kRowB;   // a head's bytes of a row
        const cuuint64_t dim[3] = {rb, nkv, cells};
        const cuuint32_t box[3] = {(cuuint32_t) rb, 1, kKeys};
        const cuuint64_t ks[2] = {rb, (cuuint64_t) kv.cs}, vs[2] = {rb, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
            const cuuint64_t sdim[2] = {16, cells}, kss[1] = {(cuuint64_t) kv.cs}, vss[1] = {(cuuint64_t) kv.vcs};
            const cuuint32_t sbox[2] = {16, kKeys};
            const int64_t at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes
            const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
            a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
            a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
    }
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, a, rows);
}

#else
#include "attn_prompt_sm89.cuh"
#endif  // XOLOTL_CUDA_CC >= 90

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    // a block's 16 * kConsumers rows are whole positions' heads
    // an int8 cell's scales of every head in the 16 bytes a row stages
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, {}, {}, {}, {}, 0, 0, 0};
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    // tiles of 48 keys (32 from an int8 cache, its conversion the slower), as many stages as fit one block an SM
#if XOLOTL_CUDA_CC >= 90
    if (p.kv_type == KvType::F16) launch<F16, 48, 3>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) launch<I8, 32, 4, 3>(a, rows, G, st);
    else if (p.kv_type == KvType::N4) launch<N4, 32, 4, 3>(a, rows, G, st);
    else launch<F8, 48, 3, 2>(a, rows, G, st);
#else   // below sm_90: the same key tiles, loaded by the whole block
    if (p.kv_type == KvType::F16) launch_ada<F16, 48>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) launch_ada<I8, 32>(a, rows, G, st);
    else if (p.kv_type == KvType::N4) launch_ada<N4, 32>(a, rows, G, st);
    else launch_ada<F8, 48>(a, rows, G, st);
#endif
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace xolotl::models::museglimmer
