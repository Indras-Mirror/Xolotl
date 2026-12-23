// src/kernels/cuda/exl3_gemv.cu - EXL3 trellis decode + grouped small-batch linear (rows 1..8) for Xolotl.
//
// Format and arithmetic ported from exllamav3 (MIT, turboderp; third_party/exllamav3/NOTICE.md + LICENSE): codebook.cuh (3INST / MCG / mul1), exl3_dq.cuh
// (circular window), reconstruct.cu (in-tile tensor-core order), hadamard*.cuh (Sylvester 128).  Host oracle:
// src/core/exl3_ref.cpp (bit-exact vs exllamav3 on Ember-4 tensors).
//
// v1 (correctness first): three launches per grouped call -
//   pre : xr[r][k] = H128(x[r] * suh)                     fp32 scratch
//   main: z[r][n]  = sum_k xr[r][k] * W_hat[k][n]          one warp per 16-wide tile column per k-slice, fp32
//   post: y[r][n]  = H128(z[r]) * svh                      fp16
// Lane t of a warp decodes ring positions 8t..8t+7 of each tile, which land in tile columns t/4 and t/4 + 8 and
// tile rows 2(t%4) + {0,1,8,9} (reconstruct.cu:66-77), so a lane keeps 2 column sums per batch row and the 4
// lanes sharing columns reduce with two shuffles.
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/exl3_lane.cuh"

#include <algorithm>
#include <cstdlib>

namespace strata::kernels::exl3 {
namespace {

constexpr int kWarpsMain = 4;   // k-slices per tile column (one warp each); 16 measured slower per window (16.5 vs 15.3 ms @16K)
constexpr int kTargetBlocks = 1024;   // split-K target: ~8 blocks of 4 warps per SM on the 4090 (128 SMs)
constexpr int kSplitMax = 32;

// job sources: a device array, or the jobs by value in the kernel parameters (graph-capture safe: no device copy)
struct JobsPtr {
    const Job* p;
    __device__ __forceinline__ const Job& operator[](int i) const { return p[i]; }
};
struct JobsVal {
    Job j[kMaxJobsByValue];
    __device__ __forceinline__ const Job& operator[](int i) const { return j[i]; }
};

// codebook.cuh:69-103 - bit-exact: fp16 add / fma round once, as the host oracle does in double.
// Vectorized 2-code decode matching src/dsv41/vendor/exl3.cu:decode2h (half2 __hfma2 / __hadd2, bit-exact).
__device__ __forceinline__ uint32_t decode_code2_u32(uint32_t s0, uint32_t s1, int cb) {
    __half2 out;
    if (cb == 2) {
        const uint32_t a = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
        const uint32_t b = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
        const __half2 h = __halves2half2(__ushort_as_half((unsigned short) a), __ushort_as_half((unsigned short) b));
        out = __hfma2(h, __half2half2(__ushort_as_half((unsigned short) 0x1EEEu)),
                      __half2half2(__ushort_as_half((unsigned short) 0xC931u)));
    } else {
        uint32_t x0 = cb == 0 ? s0 * 89226354u + 64248484u : s0 * 0xCBAC1FEDu;
        uint32_t x1 = cb == 0 ? s1 * 89226354u + 64248484u : s1 * 0xCBAC1FEDu;
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const __half2 lo = __halves2half2(__ushort_as_half((unsigned short) (x0 & 0xFFFFu)),
                                          __ushort_as_half((unsigned short) (x1 & 0xFFFFu)));
        const __half2 hi = __halves2half2(__ushort_as_half((unsigned short) (x0 >> 16)),
                                          __ushort_as_half((unsigned short) (x1 >> 16)));
        out = __hadd2(lo, hi);
    }
    return *reinterpret_cast<const uint32_t*>(&out);
}

// end bit (exclusive) of ring position i: K*(i+1) for integer K, KA*(i+1) + (i+1)/2 for the half rates
// (step_bits: KA + 1 on odd positions, exl3_dq.cuh:267-294)
__device__ __forceinline__ int ring_end(int i, int k2) { return (k2 >> 1) * (i + 1) + (k2 & 1) * ((i + 1) >> 1); }

__device__ __forceinline__ int tile_u16(int k2) { return 8 * k2; }   // 16K u16 = 16*KA + 8 for the half rates too

// v2 decode: lane t's 8 ring positions 8t..8t+7 span bits [ring_end(8t) - 16, ring_end(8t+7)) - at most 7K + 31 + 16 bits from
// a word boundary, so 4 consecutive (circular) 32-bit words hold every window.  The 4 word indices and the 8 window offsets
// are per-lane constants for a given K: computed once, then each tile is 4 loads + 8 funnel extracts + 8 code decodes
// (v1 read 2 words = 4 u16 loads per value).
struct LaneWin {
    int w[4];     // word indices (mod words)
    int s[8];     // right-shift of the 128-bit word window w0:w1:w2:w3 that leaves window q in the low 16 bits (16..112)
};

__device__ __forceinline__ LaneWin lane_win(int lane, int k2) {
    LaneWin L;
    const int words = 4 * k2;
    const int b0 = ring_end(8 * lane, k2) - 16;               // may be negative (lane 0 wraps to the ring's end)
    const int base = b0 >= 0 ? b0 >> 5 : -((-b0 + 31) >> 5);   // floor(b0 / 32)
#pragma unroll
    for (int i = 0; i < 4; ++i) L.w[i] = ((base + i) % words + words) % words;
#pragma unroll
    for (int q = 0; q < 8; ++q) L.s[q] = 112 - (ring_end(8 * lane + q, k2) - 16 - base * 32);
    return L;
}

struct LaneWords { uint32_t a, b, c, d; };

__device__ __forceinline__ LaneWords lane_load(const uint16_t* t, const LaneWin& L, int k2, int lane) {
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(t);
    if (k2 == 8) return LaneWords{__ldg(tw + lane), 0u, 0u, 0u};   // K=4 fast path: 1 word/lane, neighbor via shuffle
    return LaneWords{__ldg(tw + L.w[0]), __ldg(tw + L.w[1]), __ldg(tw + L.w[2]), __ldg(tw + L.w[3])};
}

// Decode lane's 8 weights into 4 packed half2 words: f[i] = (w[2i], w[2i+1]).
// Caller must keep K=4 (k2 == 8) calls warp-uniform because of __shfl_sync.
__device__ __forceinline__ void lane_decode_words_f(const LaneWords& W, const LaneWin& L, int k2, int lane, int cb,
                                                    uint32_t f[4]) {
    uint32_t s[8];
    if (k2 == 8) {
        const uint32_t b = W.a;
        const uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane + 31) & 31);
        const uint32_t x = (uint32_t) ((((uint64_t) a << 32) | (uint64_t) b) >> 20);
        s[0] = (x >> 8) & 0xFFFFu;
        s[1] = (x >> 4) & 0xFFFFu;
        s[2] = x & 0xFFFFu;
        s[3] = (b >> 16) & 0xFFFFu;
        s[4] = (b >> 12) & 0xFFFFu;
        s[5] = (b >> 8) & 0xFFFFu;
        s[6] = (b >> 4) & 0xFFFFu;
        s[7] = b & 0xFFFFu;
    } else {
        const uint64_t hi = ((uint64_t) W.a << 32) | W.b;
        const uint64_t lo = ((uint64_t) W.c << 32) | W.d;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int sh = L.s[q];
            const uint64_t v = sh >= 64 ? hi >> (sh - 64) : (lo >> sh) | (hi << (64 - sh));
            s[q] = (uint32_t) v & 0xFFFFu;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = decode_code2_u32(s[2 * i], s[2 * i + 1], cb);
}

// d += A(16x16 f16, row-major) * B(16x8 f16, col-major), fp32 accumulate
// Turing (sm_75, issue #209) has no m16n8k16 f16 MMA: there it is two m16n8k8 MMAs on the K halves (a0/a1 + b0 = k 0-7,
// a2/a3 + b1 = k 8-15, the PTX fragment layouts of the two shapes line up), the same products accumulated in two steps.
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__HIPCC__)
    (void) d; (void) a; (void) b0; (void) b1;
    __builtin_trap();   // no tensor-core path on AMD: every entry point below refuses before it launches one of these
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}


constexpr int kUnroll = 4;   // tiles whose words a lane has in flight at once (the loop is load-latency bound otherwise)

// 128-point Sylvester Hadamard over 128 threads in shared memory (used only by eff_cols_kernel across rows).
__device__ __forceinline__ float hadamard128_block(float v, float* sm) {
    const int i = threadIdx.x;
    sm[i] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sm[i & ~step], b = sm[i | step];
        __syncthreads();
        sm[i] = (i & step) ? a - b : a + b;
        __syncthreads();
    }
    return sm[i] * 0.088388347648f;
}

// 128-point orthonormal Sylvester Hadamard in a single warp (4 values/lane, 5 shuffles, 0 barriers, 0 smem).
// Matches src/dsv41/vendor/exl3.cu:had128.
__device__ __forceinline__ void had128_warp(float (&v)[4], int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.088388347648f;
}

// grid ((max_k/128 + 3)/4, n_jobs, rows), block 128 (4 warps, 1 chunk/warp)
template <class P>
__global__ void pre_kernel(const __grid_constant__ P jobs, int rows, float* scratch, bool interleaved) {
    const Job j = jobs[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = (blockIdx.x * 4 + warp) * 128, r = blockIdx.z;
    if (kb >= j.k) return;
    const int base = kb + lane * 4;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        const int xi = j.in_map(i);
        const float xv = j.xf != nullptr ? j.xf[(size_t) r * j.x_stride + xi] : __half2float(j.x[(size_t) r * j.x_stride + xi]);
        v[q] = xv * __half2float(j.suh[i]);
    }
    had128_warp(v, lane);
    __half2* dst = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(scratch + j.scratch_off));
    if (interleaved) {   // pair_kernel's x: [k-tile][row][c = 0..3][halves 2c, 2c + 1, 2c + 8, 2c + 9]
        dst += ((size_t) (base >> 4) * rows + r) * 8 + (base & 7) + ((base >> 3) & 1);
        dst[0] = __floats2half2_rn(v[0], v[1]);
        dst[2] = __floats2half2_rn(v[2], v[3]);
        return;
    }
    dst += ((size_t) r * j.k + base) / 2;
    dst[0] = __floats2half2_rn(v[0], v[1]);
    dst[1] = __floats2half2_rn(v[2], v[3]);
}

// grid (max_n/16, S, n_jobs), block 32 * kWarpsMain.  Split-K: block (tn, s) sums k-tiles [s*ts, (s+1)*ts) of tile column tn
// into its own partial z_s[r][n] (z = S partials of rows*n after xr); post_kernel adds the S partials (deterministic, no atomics).
// v3: one m16n8k16 MMA per tile.  A lane's 8 decoded ring positions are exactly its A fragment of W_hat^T (m = tile column
// lane/4 (+8), k = tile row 2(lane%4) + {0,1} (+8); reconstruct.cu's tensor-core order), B = 16 k x 8 batch rows of fp16 xr
// (lane loads row lane/4), so rows 1..8 cost one MMA instead of 16 FMAs + 4 loads per row.
// NB = B operands (8 rows each) fed by one decode of the weights: 1 for rows 1..8, 2 for 9..16.
template <class P, int NB>
__global__ __launch_bounds__(32 * kWarpsMain) void main_kernel_t(const __grid_constant__ P jobs, int rows, float* scratch, int S) {
    __shared__ float red[kWarpsMain][8][16];
    const Job j = jobs[blockIdx.z];
    const int tn = blockIdx.x, s = blockIdx.y;
    if (tn * 16 >= j.n) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int tks = j.k >> 4, tns = j.n >> 4, tw = tile_u16(j.k2);
    const int ts = (tks + S - 1) / S, tk_lo = s * ts, tk_hi = min(tks, tk_lo + ts);
    const __half* xh = reinterpret_cast<const __half*>(scratch + j.scratch_off);
    bool live[NB];
    const uint32_t* xg[NB];   // (x[2c], x[2c+1]) of this lane's row
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        live[b] = 8 * b + g < rows;
        xg[b] = reinterpret_cast<const uint32_t*>(xh + (size_t) (live[b] ? 8 * b + g : 0) * j.k + 2 * c);
    }
    const LaneWin L = lane_win(lane, j.k2);
    float d[NB][4];
#pragma unroll
    for (int b = 0; b < NB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
    for (int tk0 = tk_lo + warp; tk0 < tk_hi; tk0 += kWarpsMain * kUnroll) {
        LaneWords W[kUnroll];
        uint32_t B[kUnroll][NB][2];   // issued with the weights (k 2c.. and 2c+8..; u32 = 2 halfs)
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int tk = tk0 + u * kWarpsMain;
            if (tk < tk_hi) W[u] = lane_load(j.trellis + ((size_t) tk * tns + tn) * tw, L, j.k2, lane);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const bool ok = live[b] && tk < tk_hi;
                B[u][b][0] = ok ? __ldg(xg[b] + tk * 8) : 0u;
                B[u][b][1] = ok ? __ldg(xg[b] + tk * 8 + 4) : 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int tk = tk0 + u * kWarpsMain;
            if (tk >= tk_hi) break;
            uint32_t f[4];
            lane_decode_words_f(W[u], L, j.k2, lane, j.cb, f);
            // q: bit0 -> k+1, bit1 -> k+8, bit2 -> m+8.  A regs: (m g, k 2c..) (m g+8, k 2c..) (m g, k 2c+8..) (m g+8, k 2c+8..)
            const uint32_t A[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
            for (int b = 0; b < NB; ++b) mma_16816(d[b], A, B[u][b][0], B[u][b][1]);
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b > 0) __syncthreads();   // the reduce before has read red
        // C: d0,d1 = (m g, batch rows 2c, 2c+1), d2,d3 = (m g+8, rows 2c, 2c+1)
        red[warp][2 * c][g] = d[b][0];
        red[warp][2 * c + 1][g] = d[b][1];
        red[warp][2 * c][g + 8] = d[b][2];
        red[warp][2 * c + 1][g + 8] = d[b][3];
        __syncthreads();
        if (threadIdx.x < 16 * min(8, rows - 8 * b)) {
            const int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarpsMain; ++w) v += red[w][r][cc];
            // partial s follows xr (rows*k floats reserved): z_s = scratch_off + rows*k + (s*rows + r)*n
            scratch[j.scratch_off + (size_t) rows * j.k + ((size_t) s * rows + 8 * b + r) * j.n + tn * 16 + cc] = v;
        }
    }
}

// The faster main kernel (23 Dec 2026): bitwise main_kernel_t's result (same tiles per warp, same order of sums), K <= 6.5, one rate per launch.
//  - lean decode: 3 words a lane and constant shifts (exl3_lane.cuh) instead of 4 words and 8 run-time 128-bit shifts;
//  - a block takes TWO tile columns against one set of x loads, and x is interleaved (pre_kernel) so that a tile's rows are one read:
//    with 16 rows x was 4 x the weights' traffic;
//  - Job::paired: the tiles stored [column pair][k tile][2] (pair_tiles), so a block reads one contiguous run.
// RTX 4090, 6656 x 19968, us for 1 / 16 rows, before -> after: K 3 106 / 121 -> 62 / 72, K 3.5 101 / 123 -> 67 / 73, K 4 80 / 109 -> 74 / 75,
// K 5 104 / 129 -> 93 / 95.   grid (max_n/32, S, n_jobs), block 32 * kWarpsMain
template <class P, int NB, int K2, int UN>
__global__ __launch_bounds__(32 * kWarpsMain) void pair_kernel(const __grid_constant__ P jobs, int rows, float* scratch, int S) {
    __shared__ float red[kWarpsMain][8][32];
    const Job j = jobs[blockIdx.z];
    const int tg = blockIdx.x, s = blockIdx.y;
    if (tg * 32 >= j.n) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int tks = j.k >> 4, tw = 4 * K2;   // u32 per tile
    const int ts = (tks + S - 1) / S, tk_lo = s * ts, tk_hi = min(tks, tk_lo + ts);
    bool live[NB];
    const uint2* xg[NB];
    const uint2* x0 = reinterpret_cast<const uint2*>(scratch + j.scratch_off);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        live[b] = 8 * b + g < rows;
        xg[b] = x0 + (live[b] ? 8 * b + g : 0) * 4 + c;
    }
    const LaneWin3 L = lane_win3<K2>(lane);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(j.trellis) + (j.paired ? (size_t) tg * tks : (size_t) tg) * 2 * tw;
    const size_t step = (size_t) (j.paired ? 2 : j.n >> 4) * tw;   // from one k tile's column pair to the next
    float d[2][NB][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int b = 0; b < NB; ++b) d[m][b][0] = d[m][b][1] = d[m][b][2] = d[m][b][3] = 0.0f;
    for (int tk0 = tk_lo + warp; tk0 < tk_hi; tk0 += kWarpsMain * UN) {
        uint32_t W[UN][2][3];
        uint2 B[UN][NB];
#pragma unroll
        for (int u = 0; u < UN; ++u) {
            const int tk = tk0 + u * kWarpsMain;
#pragma unroll
            for (int m = 0; m < 2; ++m)
                if (tk < tk_hi) lane_load3<K2>(tr + tk * step + m * tw, L, lane, W[u][m]);
#pragma unroll
            for (int b = 0; b < NB; ++b) B[u][b] = live[b] && tk < tk_hi ? __ldg(xg[b] + (size_t) tk * rows * 4) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < UN; ++u) {
            const int tk = tk0 + u * kWarpsMain;
            if (tk >= tk_hi) break;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                uint32_t st[8], f[4];
                lane_codes3<K2>(W[u][m], L, lane, st);
#pragma unroll
                for (int i = 0; i < 4; ++i) f[i] = decode_code2_u32(st[2 * i], st[2 * i + 1], j.cb);
                const uint32_t A[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                for (int b = 0; b < NB; ++b) mma_16816(d[m][b], A, B[u][b].x, B[u][b].y);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b > 0) __syncthreads();   // the reduce before has read red
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            red[warp][2 * c][16 * m + g] = d[m][b][0];
            red[warp][2 * c + 1][16 * m + g] = d[m][b][1];
            red[warp][2 * c][16 * m + g + 8] = d[m][b][2];
            red[warp][2 * c + 1][16 * m + g + 8] = d[m][b][3];
        }
        __syncthreads();
        const int nr = min(8, rows - 8 * b);
        for (int i = threadIdx.x; i < 32 * nr; i += 32 * kWarpsMain) {
            const int r = i >> 5, cc = i & 31;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarpsMain; ++w) v += red[w][r][cc];
            scratch[j.scratch_off + (size_t) rows * j.k + ((size_t) s * rows + 8 * b + r) * j.n + tg * 32 + cc] = v;
        }
    }
}

// tiles [k tile][column] -> [column pair][k tile][2] into out.  grid (n/32, k/16), block 128: a thread copies one u32 of the pair
__global__ void pair_tiles_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int k, int n, int k2) {
    const int tw = 4 * k2, tg = blockIdx.x, tk = blockIdx.y;
    if ((int) threadIdx.x >= 2 * tw) return;
    out[((size_t) tg * (k >> 4) + tk) * 2 * tw + threadIdx.x] = in[((size_t) tk * (n >> 5) + tg) * 2 * tw + threadIdx.x];
}

// grid ((max_n/128 + 3)/4, n_jobs, rows), block 128 (4 warps, 1 chunk/warp)
template <class P>
__global__ void post_kernel(const __grid_constant__ P jobs, int rows, const float* scratch, int S) {
    const Job j = jobs[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (blockIdx.x * 4 + warp) * 128, r = blockIdx.z;
    if (nb >= j.n) return;
    const int base = nb + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* z = scratch + j.scratch_off + (size_t) rows * j.k + (size_t) r * j.n + base;
    for (int s = 0; s < S; ++s) {
        const float4 zs = *reinterpret_cast<const float4*>(z + (size_t) s * rows * j.n);
        v[0] += zs.x; v[1] += zs.y; v[2] += zs.z; v[3] += zs.w;   // fixed order: deterministic
    }
    had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        const float yv = v[q] * __half2float(j.svh[i]);
        const int yi = j.out_map(i);
        if (j.yf != nullptr) j.yf[(size_t) r * j.y_stride + yi] = yv;
        else j.y[(size_t) r * j.y_stride + yi] = __float2half_rn(yv);
    }
}

// h[r][i] = silu(g[r][i]) * u[r][i]
__global__ void swiglu_kernel(const float* g, const float* u, float* h, int n, long long gs, long long us, long long hs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    const float gv = g[(size_t) r * gs + i];
    h[(size_t) r * hs + i] = gv / (1.0f + __expf(-gv)) * u[(size_t) r * us + i];
}

// prefill: xr[t][i] = H128(x[t][in_map(i)] * suh[i]) fp16.  grid ((k/128 + 3)/4, rows), block 128
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void rows_in_kernel(const void* xp, int x_kind, const uint16_t* x_lo, long long ldx, const __half* suh, HeadMap m,
                               int k, __half* xr, long long ldr) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = (blockIdx.x * 4 + warp) * 128, t = blockIdx.y;
    if (kb >= k) return;
    const int base = kb + lane * 4;
    const uint16_t* x = (const uint16_t*) xp;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        const size_t xi = (size_t) t * ldx + m(i);
        float xv = x_kind == 2 ? ((const float*) xp)[xi] : x_kind == 1 ? bf16_bits_to_f32(x[xi]) : __half2float(__ushort_as_half(x[xi]));
        if (x_lo != nullptr) xv += bf16_bits_to_f32(x_lo[xi]);   // the prompt path's split-BF16 activation (hi + lo)
        v[q] = xv * __half2float(suh[i]);
    }
    had128_warp(v, lane);
    __half2* dst = reinterpret_cast<__half2*>(xr + (size_t) t * ldr + base);
    dst[0] = __floats2half2_rn(v[0], v[1]);
    dst[1] = __floats2half2_rn(v[2], v[3]);
}

// prefill: y[t][out_map(i)] = H128(z[t])[i] * svh[i].  grid ((n/128 + 3)/4, rows), block 128
__global__ void rows_out_kernel(const float* z, long long ldz, const __half* svh, HeadMap m, int n, float* y, long long ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (blockIdx.x * 4 + warp) * 128, t = blockIdx.y;
    if (nb >= n) return;
    const int base = nb + lane * 4;
    const float4 zs = *reinterpret_cast<const float4*>(z + (size_t) t * ldz + base);
    float v[4] = {zs.x, zs.y, zs.z, zs.w};
    had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        y[(size_t) t * ldy + m(i)] = v[q] * __half2float(svh[i]);
    }
}

// effective weight rows (head shim): w[o][i] = H128(w[o][chunk])[i] * suh[i], in place.  grid ((k/128 + 3)/4, rows), block 128
__global__ void eff_rows_kernel(__half* w, int k, const __half* suh) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = (blockIdx.x * 4 + warp) * 128;
    if (kb >= k) return;
    const int base = kb + lane * 4;
    __half2* row = reinterpret_cast<__half2*>(w + (size_t) blockIdx.y * k + base);
    const float2 a = __half22float2(row[0]), b = __half22float2(row[1]);
    float v[4] = {a.x, a.y, b.x, b.y};
    had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= __half2float(suh[base + q]);
    row[0] = __floats2half2_rn(v[0], v[1]);
    row[1] = __floats2half2_rn(v[2], v[3]);
}

// effective weight columns: within each 128-row block, w[o][c] = svh[n0 + o] * sum_o' H[o][o'] w[o'][c].  grid (k/32, rows/128)
__global__ void eff_cols_kernel(__half* w, int k, const __half* svh, int n0) {
    __shared__ float sm[128];
    const int o = blockIdx.y * 128 + threadIdx.x;
    const float sv = __half2float(svh[n0 + o]);
    for (int c = blockIdx.x * 32; c < blockIdx.x * 32 + 32; ++c) {
        const float v = hadamard128_block(__half2float(w[(size_t) o * k + c]), sm);
        __syncthreads();
        w[(size_t) o * k + c] = __float2half_rn(v * sv);
    }
}

// fp16 rows -> GGUF Q8_0 blocks (f16 d, 32 x int8), one warp per block of 32
__global__ void rows_q8_0_kernel(const __half* w, long long n_blocks, uint8_t* out) {
    const long long b = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = __half2float(w[b * 32 + lane]);
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m / 127.0f;
    const int q = d > 0.0f ? __float2int_rn(v / d) : 0;
    uint8_t* blk = out + b * 34;
    if (lane == 0) *(__half*) blk = __float2half_rn(d);
    blk[2 + lane] = (uint8_t) (int8_t) q;
}

// Transposed 128x128 decode via padded shared memory + coalesced uint2 stores (matches vendor/exl3.cu:inner_rows_kernel).
// grid (rows/128, k/128), block 256 (8 warps).
// tile (tk, tn)'s index in the record: row major, or [column pair][k tile][2] (pair_tiles)
__device__ __forceinline__ size_t tile_at(int tk, int tn, int tks, int tns, bool paired) {
    return paired ? ((size_t) (tn >> 1) * tks + tk) * 2 + (tn & 1) : (size_t) tk * tns + tn;
}

__global__ __launch_bounds__(256) void decode_kernel_tr_smem(const uint16_t* __restrict__ trellis, int k, int n, int k2,
                                                             int cb, __half* __restrict__ w, int tn0, bool paired) {
    constexpr int P = 136;   // padded row (halves; 16-byte stride, bank-conflict-free)
    __shared__ __align__(16) __half tile[128 * P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int tns = n >> 4, tw = tile_u16(k2);
    const int nb = blockIdx.x, kb = blockIdx.y;
    const int ks = kb * 8 + warp;
    const int r = warp * 16 + 2 * t;
    const LaneWin L = lane_win(lane, k2);
#pragma unroll
    for (int tc = 0; tc < 8; ++tc) {
        const uint16_t* src = trellis + tile_at(ks, tn0 + nb * 8 + tc, k >> 4, tns, paired) * tw;
        const LaneWords W = lane_load(src, L, k2, lane);
        uint32_t f[4];
        lane_decode_words_f(W, L, k2, lane, cb, f);
        const int c = tc * 16 + g;
        *reinterpret_cast<uint32_t*>(&tile[c * P + r]) = f[0];
        *reinterpret_cast<uint32_t*>(&tile[c * P + r + 8]) = f[1];
        *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r]) = f[2];
        *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r + 8]) = f[3];
    }
    __syncthreads();
    for (int c = warp; c < 128; c += 8) {
        *reinterpret_cast<uint2*>(w + (size_t) (nb * 128 + c) * k + kb * 128 + lane * 4) =
            *reinterpret_cast<const uint2*>(&tile[c * P + lane * 4]);
    }
}

// W8 [n][k] of a mul1 record: the codeword's byte sum / 4 as int8.  sum + 3 rounds with the smallest mean error, a quarter of a step: value =
// (sum - 510.4) * step, W8 = ((sum + 3) >> 2) - 128.  grid (n/128, k/128), block 256: a warp takes one k tile, 8 column tiles in turn.
template <int K2>
__global__ __launch_bounds__(256) void decode_i8_kernel(const uint16_t* __restrict__ trellis, int k, int n, int8_t* __restrict__ w, bool paired) {
    constexpr int P = 136;   // padded row, bank-conflict-free
    __shared__ __align__(8) uint8_t tile[128 * P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = blockIdx.x, kb = blockIdx.y, ks = kb * 8 + warp, r = warp * 16 + 2 * t;
    const LaneWin3 L = lane_win3<K2>(lane);
#pragma unroll
    for (int tc = 0; tc < 8; ++tc) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(trellis + tile_at(ks, nb * 8 + tc, k >> 4, n >> 4, paired) * (8 * K2));
        uint32_t wd[3], s[8];
        lane_load3<K2>(src, L, lane, wd);
        lane_codes3<K2>(wd, L, lane, s);
        const int c = tc * 16 + g;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = __dp4a(s[2 * i] * 0x83DCD12Du, 0x01010101u, 3u) >> 2, b = __dp4a(s[2 * i + 1] * 0x83DCD12Du, 0x01010101u, 3u) >> 2;
            *reinterpret_cast<uint16_t*>(&tile[(c + (i & 2) * 4) * P + r + (i & 1) * 8]) = (uint16_t) ((a | (b << 8)) ^ 0x8080u);
        }
    }
    __syncthreads();
    for (int c = warp; c < 128; c += 8)
        *reinterpret_cast<uint32_t*>(w + (size_t) (nb * 128 + c) * k + kb * 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(&tile[c * P + lane * 4]);
}

// grid (rows), block 256
template <bool I8>   // false: fp16 rows scaled in place (x8 unused)
__global__ void rows_quant_kernel(__half* xr, long long ldr, int k, int8_t* x8, long long ldx8, float* scale) {
    __shared__ float wm[8];
    const int t = blockIdx.x, id = threadIdx.x, lane = id & 31, warp = id >> 5;
    uint2* src = reinterpret_cast<uint2*>(xr + (size_t) t * ldr);
    float m = 0.0f;
    for (int i = id; i < k / 4; i += 256) {
        const uint2 h = src[i];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if (lane == 0) wm[warp] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, wm[i]);
    constexpr float top = I8 ? 127.0f : 4.0f;
    if (id == 0) scale[t] = m / top;
    const float inv = m > 0.0f ? top / m : 0.0f;
    uint32_t* dst = reinterpret_cast<uint32_t*>(x8 + (size_t) t * ldx8);
    for (int i = id; i < k / 4; i += 256) {
        const uint2 h = src[i];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
        if constexpr (!I8) {
            __half2 o[2] = {__floats2half2_rn(a.x * inv, a.y * inv), __floats2half2_rn(b.x * inv, b.y * inv)};
            src[i] = *reinterpret_cast<const uint2*>(o);
        } else dst[i] = ((uint32_t) __float2int_rn(a.x * inv) & 0xFFu) | (((uint32_t) __float2int_rn(a.y * inv) & 0xFFu) << 8) |
                 (((uint32_t) __float2int_rn(b.x * inv) & 0xFFu) << 16) | ((uint32_t) __float2int_rn(b.y * inv) << 24);
    }
}

// rows_out_kernel for an int32 or fp16 product with a scale a row.  grid ((n/128 + 3)/4, rows), block 128
template <class Z>
__global__ void rows_out_scaled_kernel(const Z* z, long long ldz, const float* scale, const __half* svh, HeadMap m, int n, float* y, long long ldy) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (blockIdx.x * 4 + warp) * 128, t = blockIdx.y;
    if (nb >= n) return;
    const int base = nb + lane * 4;
    const Z* zp = z + (size_t) t * ldz + base;
    float v[4];
    if constexpr (sizeof(Z) == 4) {
        const int4 zs = *reinterpret_cast<const int4*>(zp);
        const float f = scale[t] * kI8Weight;
        v[0] = (float) zs.x * f; v[1] = (float) zs.y * f; v[2] = (float) zs.z * f; v[3] = (float) zs.w * f;
    } else {
        const uint2 zs = *reinterpret_cast<const uint2*>(zp);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&zs.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&zs.y));
        const float f = scale[t];
        v[0] = a.x * f; v[1] = a.y * f; v[2] = b.x * f; v[3] = b.y * f;
    }
    had128_warp(v, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        y[(size_t) t * ldy + m(i)] = v[q] * __half2float(svh[i]);
    }
}

__global__ void decode_kernel(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, bool tr, int tn0, bool paired) {
    const int tk = blockIdx.y, tn = blockIdx.x + tn0, lane = threadIdx.x;
    const int tns = n >> 4, tw = tile_u16(k2);
    const uint16_t* src = trellis + tile_at(tk, tn, k >> 4, tns, paired) * tw;
    const LaneWin L = lane_win(lane, k2);
    const LaneWords W = lane_load(src, L, k2, lane);
    uint32_t f[4];
    lane_decode_words_f(W, L, k2, lane, cb, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(&f[i]);
        const __half vals[2] = {__low2half(h2), __high2half(h2)};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int q = 2 * i + s;
            const int r = 2 * (lane & 3) + (q & 1) + ((q & 2) ? 8 : 0);
            const int c = (lane >> 2) + ((q & 4) ? 8 : 0);
            if (tr) w[(size_t) ((tn - tn0) * 16 + c) * k + tk * 16 + r] = vals[s];
            else w[(size_t) (tk * 16 + r) * n + tn * 16 + c] = vals[s];
        }
    }
}

// ---------------------------------------------------------------- device-driven routed experts (expert_grouped)
struct Rec {
    const uint16_t* tr;
    const __half* suh;
    const __half* svh;
    int k, n, k2, cb;
};

__device__ __forceinline__ Rec parse_rec(const uint8_t* p, const uint8_t** next) {
    Rec r;
    r.k2 = *(const uint16_t*) (p + 4);
    r.cb = *(const uint16_t*) (p + 6);
    r.k = (int) *(const uint32_t*) (p + 8);
    r.n = (int) *(const uint32_t*) (p + 12);
    r.suh = (const __half*) (p + 16);
    r.svh = (const __half*) (p + 16 + 2 * (size_t) r.k);
    r.tr = (const uint16_t*) (p + 16 + 2 * (size_t) r.k + 2 * (size_t) r.n);
    if (next) *next = p + record_bytes(r.k, r.n, r.k2);
    return r;
}

// role 0 gate, 1 up, 2 down of the expert blob at `blob`
__device__ __forceinline__ Rec blob_rec(const uint8_t* blob, int role) {
    const uint8_t* p = blob;
    Rec r = parse_rec(p, &p);
    if (role == 0) return r;
    r = parse_rec(p, &p);
    if (role == 1) return r;
    return parse_rec(p, nullptr);
}

// entry e -> its group (expert); false when e is past the device count
__device__ __forceinline__ bool entry_group(const int32_t* grp_start, const int32_t* n_groups, long long cap_groups, int e,
                                            int* g_out) {
    const int ng = min((long long) *n_groups, cap_groups);
    if (ng <= 0 || e >= grp_start[ng]) return false;
    int lo = 0, hi = ng - 1;   // largest g with grp_start[g] <= e
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid; else hi = mid - 1;
    }
    *g_out = lo;
    return true;
}

struct ExpArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_tok;
    long long cap_groups;
    const float* x;
    long long x_stride;
    int n_embd, n_ff;
    float* scratch;   // per entry: xg xu [2 n_embd] | zg zu [2 n_ff] | xd [n_ff] | zd [n_embd]
    float* out;
    // row-groups mode (expert_rows, the prompt path): rg_n >= 0 groups by value, group g = blob rg_blob[g] over entries
    // [rg_start[g], rg_start[g+1]); entry e = row e of the fp16 input xh and of out (ent_tok / ent_dst unused)
    int rg_n;
    float swiglu_limit;   // DeepSeek-V4 SwiGLU clamp (+inf: none)
    const uint8_t* rg_blob[kRowGroupsMax];
    int rg_start[kRowGroupsMax + 1];
    const __half* xh;
};

__device__ __forceinline__ const uint8_t* grp_blob(const ExpArgs& a, int g) {
    return a.rg_n >= 0 ? a.rg_blob[g] : (const uint8_t*) a.grp_ptr[g];
}

// entry e -> its group, either mode
__device__ __forceinline__ bool ent_group(const ExpArgs& a, int e, int* g_out) {
    if (a.rg_n < 0) return entry_group(a.grp_start, a.n_groups, a.cap_groups, e, g_out);
    if (a.rg_n <= 0 || e >= a.rg_start[a.rg_n]) return false;
    int g = 0;
    while (g + 1 < a.rg_n && a.rg_start[g + 1] <= e) ++g;
    *g_out = g;
    return true;
}

__device__ __forceinline__ float* ent_scratch(const ExpArgs& a, int e) {
    return a.scratch + (size_t) e * (size_t) (3 * a.n_embd + 3 * a.n_ff);
}

// 1: xg/xu = H128(x * suh) for gate and up.  grid ((n_embd/128 + 3)/4, cap_entries, 2), block 128 (4 warps)
__global__ void exp_pre_gu(ExpArgs a) {
    const int e = blockIdx.y, role = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = (blockIdx.x * 4 + warp) * 128;
    if (kb >= a.n_embd) return;
    int g;
    if (!ent_group(a, e, &g)) return;
    const Rec r = blob_rec(grp_blob(a, g), role);
    const int base = kb + lane * 4;
    float v[4];
    if (a.rg_n >= 0) {
        const __half2* xh2 = reinterpret_cast<const __half2*>(a.xh + (size_t) e * a.x_stride + base);
        const float2 p0 = __half22float2(xh2[0]), p1 = __half22float2(xh2[1]);
        v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    } else {
        const float4 xf = *reinterpret_cast<const float4*>(a.x + (size_t) a.ent_tok[e] * a.x_stride + base);
        v[0] = xf.x; v[1] = xf.y; v[2] = xf.z; v[3] = xf.w;
    }
    const __half2* sh2 = reinterpret_cast<const __half2*>(r.suh + base);
    const float2 s0 = __half22float2(sh2[0]), s1 = __half22float2(sh2[1]);
    v[0] *= s0.x; v[1] *= s0.y; v[2] *= s1.x; v[3] *= s1.y;
    had128_warp(v, lane);
    __half2* dst = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(ent_scratch(a, e) + (size_t) role * a.n_embd) + base);
    dst[0] = __floats2half2_rn(v[0], v[1]);
    dst[1] = __floats2half2_rn(v[2], v[3]);
}

// Weight-once tile column for one expert group: z_e[tn*16 .. +16] = xr_e . W_hat[:, tn*16 .. +16] for every entry e in [e0, e1)
// (the rows that routed to this expert).  Each decoded tile feeds up to kGrpB m16n8k16 B operands (8 rows each), so the expert's
// weights are decoded once per 8*kGrpB rows (once per verify window; ~once per prompt chunk).  xr_e = fp16 at ent_scratch(e) +
// x_off floats, z_e = fp32 at ent_scratch(e) + z_off floats.
// kGrpB B operands per decoded tile (1 for verify windows, where more cost registers; more on the prompt path), kUn tiles in flight
template <int kGrpB, int kUn = kUnroll>
__device__ __forceinline__ void tile_col_grp(const Rec& r, int tn, const ExpArgs& a, int e0, int e1, size_t x_off, size_t z_off,
                                             float (*red)[8][16]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int tks = r.k >> 4, tns = r.n >> 4, tw = tile_u16(r.k2);
    const LaneWin L = lane_win(lane, r.k2);
    bool first = true;
    for (int p0 = e0; p0 < e1; p0 += 8 * kGrpB) {
        const int nb = min(kGrpB, (e1 - p0 + 7) / 8);   // B operands in this pass
        const uint32_t* xg[kGrpB];
        bool live[kGrpB];
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            const int e = p0 + 8 * b + g;
            live[b] = b < nb && e < e1;
            xg[b] = reinterpret_cast<const uint32_t*>(reinterpret_cast<const __half*>(ent_scratch(a, live[b] ? e : e0) + x_off) + 2 * c);
        }
        float d[kGrpB][4];
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
        for (int tk0 = warp; tk0 < tks; tk0 += kWarpsMain * kUn) {
            LaneWords W[kUn];
            uint32_t B[kUn][kGrpB][2];   // every B fragment of the step issued with the weights (no load before each MMA)
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                const int tk = tk0 + u * kWarpsMain;
                if (tk < tks) W[u] = lane_load(r.tr + ((size_t) tk * tns + tn) * tw, L, r.k2, lane);
#pragma unroll
                for (int b = 0; b < kGrpB; ++b) {
                    const bool ok = tk < tks && live[b];
                    B[u][b][0] = ok ? __ldg(xg[b] + tk * 8) : 0u;
                    B[u][b][1] = ok ? __ldg(xg[b] + tk * 8 + 4) : 0u;
                }
            }
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                const int tk = tk0 + u * kWarpsMain;
                if (tk >= tks) break;
                uint32_t f[4];
                lane_decode_words_f(W[u], L, r.k2, lane, r.cb, f);
                const uint32_t A[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                for (int b = 0; b < kGrpB; ++b)
                    if (b < nb) mma_16816(d[b], A, B[u][b][0], B[u][b][1]);   // nb uniform across the warp
            }
        }
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            if (b >= nb) break;
            const int c0 = p0 + 8 * b, nrow = min(8, e1 - c0);
            if (!first) __syncthreads();   // the previous reduce has read red
            first = false;
            red[warp][2 * c][g] = d[b][0];
            red[warp][2 * c + 1][g] = d[b][1];
            red[warp][2 * c][g + 8] = d[b][2];
            red[warp][2 * c + 1][g + 8] = d[b][3];
            __syncthreads();
            if (threadIdx.x < 16 * nrow) {
                const int rr = threadIdx.x >> 4, cc = threadIdx.x & 15;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarpsMain; ++w) v += red[w][rr][cc];
                (ent_scratch(a, c0 + rr) + z_off)[tn * 16 + cc] = v;
            }
        }
    }
}

// The faster form (23 Dec 2026), bitwise tile_col_grp's result: the lean decode with the rate K2 at compile time (exl3_lane.cuh) and TWO tile
// columns (32 outputs from tc * 32) against one set of x loads.  red [warps][8][32].
template <int kGrpB, int kUn, int K2>
__device__ __forceinline__ void tile_pair_grp(const Rec& r, int tc, const ExpArgs& a, int e0, int e1, size_t x_off, size_t z_off,
                                              float (*red)[8][32]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int tks = r.k >> 4, tw = 4 * K2;   // u32 per tile
    const LaneWin3 L = lane_win3<K2>(lane);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(r.tr) + (size_t) tc * 2 * tw;
    const size_t step = (size_t) (r.n >> 4) * tw;
    bool first = true;
    for (int p0 = e0; p0 < e1; p0 += 8 * kGrpB) {
        const int nb = min(kGrpB, (e1 - p0 + 7) / 8);
        const uint32_t* xg[kGrpB];
        bool live[kGrpB];
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            const int e = p0 + 8 * b + g;
            live[b] = b < nb && e < e1;
            xg[b] = reinterpret_cast<const uint32_t*>(reinterpret_cast<const __half*>(ent_scratch(a, live[b] ? e : e0) + x_off) + 2 * c);
        }
        float d[2][kGrpB][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int b = 0; b < kGrpB; ++b) d[m][b][0] = d[m][b][1] = d[m][b][2] = d[m][b][3] = 0.0f;
        for (int tk0 = warp; tk0 < tks; tk0 += kWarpsMain * kUn) {
            uint32_t W[kUn][2][3], B[kUn][kGrpB][2];
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                const int tk = tk0 + u * kWarpsMain;
#pragma unroll
                for (int m = 0; m < 2; ++m)
                    if (tk < tks) lane_load3<K2>(tr + tk * step + m * tw, L, lane, W[u][m]);
#pragma unroll
                for (int b = 0; b < kGrpB; ++b) {
                    const bool ok = tk < tks && live[b];
                    B[u][b][0] = ok ? __ldg(xg[b] + tk * 8) : 0u;
                    B[u][b][1] = ok ? __ldg(xg[b] + tk * 8 + 4) : 0u;
                }
            }
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                if (tk0 + u * kWarpsMain >= tks) break;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    uint32_t st[8], f[4];
                    lane_codes3<K2>(W[u][m], L, lane, st);
#pragma unroll
                    for (int i = 0; i < 4; ++i) f[i] = decode_code2_u32(st[2 * i], st[2 * i + 1], r.cb);
                    const uint32_t A[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                    for (int b = 0; b < kGrpB; ++b)
                        if (b < nb) mma_16816(d[m][b], A, B[u][b][0], B[u][b][1]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            if (b >= nb) break;
            const int c0 = p0 + 8 * b, nrow = min(8, e1 - c0);
            if (!first) __syncthreads();   // the previous reduce has read red
            first = false;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                red[warp][2 * c][16 * m + g] = d[m][b][0];
                red[warp][2 * c + 1][16 * m + g] = d[m][b][1];
                red[warp][2 * c][16 * m + g + 8] = d[m][b][2];
                red[warp][2 * c + 1][16 * m + g + 8] = d[m][b][3];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < 32 * nrow; i += 32 * kWarpsMain) {
                const int rr = i >> 5, cc = i & 31;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarpsMain; ++w) v += red[w][rr][cc];
                (ent_scratch(a, c0 + rr) + z_off)[tc * 32 + cc] = v;
            }
        }
    }
}

// the record's rate is only known on the card (an expert's matrices may differ): one uniform switch a block, K 2 .. 6 lean, the rest as before
template <int GB, int UN, int UL>
__device__ __forceinline__ void tile_pair(const Rec& r, int tc, const ExpArgs& a, int e0, int e1, size_t x_off, size_t z_off,
                                          float (*red)[8][32]) {
    switch (r.k2) {
#define STRATA_LEAN(K) case K: tile_pair_grp<GB, UL, K>(r, tc, a, e0, e1, x_off, z_off, red); break;
        STRATA_LEAN(4) STRATA_LEAN(5) STRATA_LEAN(6) STRATA_LEAN(7) STRATA_LEAN(8) STRATA_LEAN(9) STRATA_LEAN(10) STRATA_LEAN(12)
#undef STRATA_LEAN
        default:
            for (int m = 0; m < 2; ++m) {
                if (m) __syncthreads();
                tile_col_grp<GB, UN>(r, 2 * tc + m, a, e0, e1, x_off, z_off, reinterpret_cast<float (*)[8][16]>(red));
            }
    }
}

// group g of the launch: false when g is past the device group count
__device__ __forceinline__ bool group_range(const ExpArgs& a, int g, int* e0, int* e1) {
    if (a.rg_n >= 0) {
        if (g >= a.rg_n) return false;
        *e0 = a.rg_start[g];
        *e1 = a.rg_start[g + 1];
        return *e1 > *e0;
    }
    const int ng = min((long long) *a.n_groups, a.cap_groups);
    if (g >= ng) return false;
    *e0 = a.grp_start[g];
    *e1 = a.grp_start[g + 1];
    return *e1 > *e0;
}

// 2: zg/zu.  grid (n_ff/16, cap_groups, 2), block 32*kWarpsMain
template <int GB, int UN = kUnroll>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_main_gu(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][16];
    const int g = blockIdx.y, role = blockIdx.z;
    int e0, e1;
    if (!group_range(a, g, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, g), role);
    tile_col_grp<GB, UN>(r, blockIdx.x, a, e0, e1, (size_t) role * a.n_embd, 2 * (size_t) a.n_embd + (size_t) role * a.n_ff, red);
}

// the same with two tile columns a block.  grid (n_ff/32, cap_groups, 2)
template <int GB, int UN, int UL>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_pair_gu(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][32];
    const int g = blockIdx.y, role = blockIdx.z;
    int e0, e1;
    if (!group_range(a, g, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, g), role);
    tile_pair<GB, UN, UL>(r, blockIdx.x, a, e0, e1, (size_t) role * a.n_embd, 2 * (size_t) a.n_embd + (size_t) role * a.n_ff, red);
}

// 3: g = H128(zg)*svh_g, u = H128(zu)*svh_u, h = silu(g)*u, xd = H128(h * suh_d).  grid ((n_ff/128 + 3)/4, cap_entries), block 128
__global__ void exp_mid(ExpArgs a) {
    const int e = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (blockIdx.x * 4 + warp) * 128;
    if (nb >= a.n_ff) return;
    int g;
    if (!ent_group(a, e, &g)) return;
    const uint8_t* blob = grp_blob(a, g);
    const Rec rg = blob_rec(blob, 0), ru = blob_rec(blob, 1), rd = blob_rec(blob, 2);
    float* s = ent_scratch(a, e);
    const int base = nb + lane * 4;
    const float4 zgf = *reinterpret_cast<const float4*>(s + 2 * (size_t) a.n_embd + base);
    const float4 zuf = *reinterpret_cast<const float4*>(s + 2 * (size_t) a.n_embd + a.n_ff + base);
    float vg[4] = {zgf.x, zgf.y, zgf.z, zgf.w};
    float vu[4] = {zuf.x, zuf.y, zuf.z, zuf.w};
    had128_warp(vg, lane);
    had128_warp(vu, lane);
    const __half2* svg = reinterpret_cast<const __half2*>(rg.svh + base);
    const __half2* svu = reinterpret_cast<const __half2*>(ru.svh + base);
    const __half2* sud = reinterpret_cast<const __half2*>(rd.suh + base);
    const float2 sg0 = __half22float2(svg[0]), sg1 = __half22float2(svg[1]);
    const float2 su0 = __half22float2(svu[0]), su1 = __half22float2(svu[1]);
    const float2 sd0 = __half22float2(sud[0]), sd1 = __half22float2(sud[1]);
    const float gs[4] = {sg0.x, sg0.y, sg1.x, sg1.y};
    const float us[4] = {su0.x, su0.y, su1.x, su1.y};
    const float ds[4] = {sd0.x, sd0.y, sd1.x, sd1.y};
    const float L = a.swiglu_limit;   // +inf: fminf / fmaxf leave the values unchanged
    float vh[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float gc = fminf(vg[q] * gs[q], L);
        const float uc = fminf(fmaxf(vu[q] * us[q], -L), L);
        vh[q] = gc / (1.0f + __expf(-gc)) * uc * ds[q];
    }
    had128_warp(vh, lane);
    __half2* xd = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(s + 2 * (size_t) a.n_embd + 2 * (size_t) a.n_ff) + base);
    xd[0] = __floats2half2_rn(vh[0], vh[1]);
    xd[1] = __floats2half2_rn(vh[2], vh[3]);
}

// 4: zd.  grid (n_embd/16, cap_groups), block 32*kWarpsMain
template <int GB, int UN = kUnroll>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_main_d(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][16];
    int e0, e1;
    if (!group_range(a, blockIdx.y, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, blockIdx.y), 2);
    tile_col_grp<GB, UN>(r, blockIdx.x, a, e0, e1, 2 * (size_t) a.n_embd + 2 * (size_t) a.n_ff, 2 * (size_t) a.n_embd + 3 * (size_t) a.n_ff, red);
}

// grid (n_embd/32, cap_groups)
template <int GB, int UN, int UL>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_pair_d(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][32];
    int e0, e1;
    if (!group_range(a, blockIdx.y, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, blockIdx.y), 2);
    tile_pair<GB, UN, UL>(r, blockIdx.x, a, e0, e1, 2 * (size_t) a.n_embd + 2 * (size_t) a.n_ff, 2 * (size_t) a.n_embd + 3 * (size_t) a.n_ff, red);
}

// 5: out[dst] = H128(zd) * svh_d.  grid ((n_embd/128 + 3)/4, cap_entries), block 128
__global__ void exp_post_d(ExpArgs a) {
    const int e = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (blockIdx.x * 4 + warp) * 128;
    if (nb >= a.n_embd) return;
    int g;
    if (!ent_group(a, e, &g)) return;
    const Rec r = blob_rec(grp_blob(a, g), 2);
    const int base = nb + lane * 4;
    const float4 zdf = *reinterpret_cast<const float4*>(ent_scratch(a, e) + 2 * (size_t) a.n_embd + 3 * (size_t) a.n_ff + base);
    float v[4] = {zdf.x, zdf.y, zdf.z, zdf.w};
    had128_warp(v, lane);
    const __half2* svh2 = reinterpret_cast<const __half2*>(r.svh + base);
    const float2 s0 = __half22float2(svh2[0]), s1 = __half22float2(svh2[1]);
    *reinterpret_cast<float4*>(a.out + (size_t) (a.rg_n >= 0 ? e : a.ent_dst[e]) * a.n_embd + base) =
        make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
}

// XOLOTL_EXL3_PAIR=0: the kernels from before 23 Dec 2026 (bench3 sets it by hand)
bool exp_lean = [] { const char* e = std::getenv("XOLOTL_EXL3_PAIR"); return e == nullptr || std::atoi(e) != 0; }();
}  // namespace

cudaError_t expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_dst, const int32_t* ent_tok, long long cap_groups, long long cap_entries,
                           const float* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                           cudaStream_t stream, float swiglu_limit, int grp_b) {
#if defined(__HIPCC__)
    return cudaErrorNotSupported;   // EXL3 needs NVIDIA's tensor cores (mma_16816)
#endif
    if (cap_entries <= 0) return cudaSuccess;
    if (n_embd % 128 || n_ff % 128 || cap_entries > 65535 || cap_groups <= 0 || cap_groups > 65535) return cudaErrorInvalidValue;
    ExpArgs a{};
    a.grp_ptr = grp_ptr; a.grp_start = grp_start; a.n_groups = n_groups; a.ent_dst = ent_dst; a.ent_tok = ent_tok;
    a.cap_groups = cap_groups; a.x = x; a.x_stride = x_stride; a.n_embd = n_embd; a.n_ff = n_ff; a.scratch = scratch; a.out = out;
    a.rg_n = -1;
    a.swiglu_limit = swiglu_limit;
    const unsigned ce = (unsigned) cap_entries;
    const unsigned emb_blk = (unsigned) ((n_embd / 128 + 3) / 4);
    const unsigned ff_blk = (unsigned) ((n_ff / 128 + 3) / 4);
    exp_pre_gu<<<dim3(emb_blk, ce, 2), 128, 0, stream>>>(a);
    const unsigned cg = (unsigned) cap_groups;
    if (exp_lean && grp_b >= 8) exp_pair_gu<8, 2, 1><<<dim3(n_ff / 32, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else if (exp_lean) exp_pair_gu<1, kUnroll, 2><<<dim3(n_ff / 32, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else if (grp_b >= 8) exp_main_gu<8, 2><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_gu<1><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    exp_mid<<<dim3(ff_blk, ce), 128, 0, stream>>>(a);
    if (exp_lean && grp_b >= 8) exp_pair_d<8, 2, 1><<<dim3(n_embd / 32, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else if (exp_lean) exp_pair_d<1, kUnroll, 2><<<dim3(n_embd / 32, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else if (grp_b >= 8) exp_main_d<8, 2><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_d<1><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    exp_post_d<<<dim3(emb_blk, ce), 128, 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t expert_rows(const RowGroups& rg, const __half* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                        cudaStream_t stream, float swiglu_limit) {
#if defined(__HIPCC__)
    return cudaErrorNotSupported;   // EXL3 needs NVIDIA's tensor cores (mma_16816)
#endif
    if (rg.n <= 0) return cudaSuccess;
    const int rows = rg.start[rg.n];
    if (rg.n > kRowGroupsMax || rows <= 0 || rows > 65535 || n_embd % 128 || n_ff % 128) return cudaErrorInvalidValue;
    ExpArgs a{};
    a.cap_groups = rg.n; a.x_stride = x_stride; a.n_embd = n_embd; a.n_ff = n_ff; a.scratch = scratch; a.out = out;
    a.rg_n = rg.n; a.xh = x;
    a.swiglu_limit = swiglu_limit;
    for (int g = 0; g < rg.n; ++g) a.rg_blob[g] = rg.blob[g];
    for (int g = 0; g <= rg.n; ++g) a.rg_start[g] = rg.start[g];
    const unsigned ce = (unsigned) rows, cg = (unsigned) rg.n;
    const unsigned emb_blk = (unsigned) ((n_embd / 128 + 3) / 4);
    const unsigned ff_blk = (unsigned) ((n_ff / 128 + 3) / 4);
    exp_pre_gu<<<dim3(emb_blk, ce, 2), 128, 0, stream>>>(a);
    static const int pf_gb = [] { const char* v = std::getenv("XOLOTL_EXL3_PF_GB"); return v != nullptr ? std::atoi(v) : 8; }();   // 8: 4K random-token prompt 1,355 -> 1,317 ms vs 4
    if (exp_lean && pf_gb == 8) exp_pair_gu<8, 2, 1><<<dim3(n_ff / 32, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else if (pf_gb == 8) exp_main_gu<8, 2><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_gu<4><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    exp_mid<<<dim3(ff_blk, ce), 128, 0, stream>>>(a);
    if (exp_lean && pf_gb == 8) exp_pair_d<8, 2, 1><<<dim3(n_embd / 32, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else if (pf_gb == 8) exp_main_d<8, 2><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_d<4><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    exp_post_d<<<dim3(emb_blk, ce), 128, 0, stream>>>(a);
    return cudaGetLastError();
}

int split_k(const Job* jobs, int n_jobs) {
    if (n_jobs <= 0) return 1;
    int max_n = 0, min_tks = 1 << 30;
    for (int i = 0; i < n_jobs; ++i) { max_n = std::max(max_n, jobs[i].n); min_tks = std::min(min_tks, jobs[i].k >> 4); }
    static const int cap = [] {   // XOLOTL_EXL3_SPLIT=N caps S (1 = the v2 one-block-per-column kernel), for A/B
        const char* e = std::getenv("XOLOTL_EXL3_SPLIT");
        return e != nullptr && std::atoi(e) > 0 ? std::min(kSplitMax, std::atoi(e)) : kSplitMax;
    }();
    static const long long target = [] {   // XOLOTL_EXL3_TARGET=N blocks (tuning)
        const char* e = std::getenv("XOLOTL_EXL3_TARGET");
        return e != nullptr && std::atoll(e) > 0 ? std::atoll(e) : (long long) kTargetBlocks;
    }();
    const long long base = (long long) (max_n / 16) * n_jobs;
    int S = (int) std::min<long long>(cap, (target + base - 1) / std::max<long long>(1, base));
    S = std::min(S, std::max(1, min_tks / kWarpsMain));   // every warp keeps >= 1 k-tile
    return std::max(1, S);
}

size_t assign_scratch(Job* jobs, int n_jobs, int rows) {
    const int S = split_k(jobs, n_jobs);
    size_t off = 0;
    for (int i = 0; i < n_jobs; ++i) {
        jobs[i].scratch_off = (long long) off;
        off += (size_t) rows * (size_t) (jobs[i].k + (size_t) S * jobs[i].n);
    }
    return off;
}

namespace {
// the rate pair_kernel runs this launch at (every job the same k2, 2..13), 0 = main_kernel_t.  XOLOTL_EXL3_PAIR=0 turns it off
// (only for records that are not paired).
int pair_rate(const Job* jobs, int n_jobs) {
    static const bool on = [] { const char* e = std::getenv("XOLOTL_EXL3_PAIR"); return e == nullptr || std::atoi(e) != 0; }();
    const int k2 = jobs[0].k2;
    bool paired = false;
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].k2 != k2) return 0;
        paired = paired || jobs[i].paired;
    }
    return k2 <= 13 && (on || paired) ? k2 : 0;
}
template <class P>
void launch_pair(int k2, const P& src, int rows, float* scratch, int S, dim3 g, dim3 b, cudaStream_t stream) {
    switch (k2) {
#define STRATA_PAIR(K)                                                                                     \
    case K:                                                                                                \
        if (rows <= 8) pair_kernel<P, 1, K, 2><<<g, b, 0, stream>>>(src, rows, scratch, S);                \
        else pair_kernel<P, 2, K, 2><<<g, b, 0, stream>>>(src, rows, scratch, S);                          \
        break;
        STRATA_PAIR(2) STRATA_PAIR(3) STRATA_PAIR(4) STRATA_PAIR(5) STRATA_PAIR(6) STRATA_PAIR(7) STRATA_PAIR(8)
        STRATA_PAIR(9) STRATA_PAIR(10) STRATA_PAIR(11) STRATA_PAIR(12) STRATA_PAIR(13)
#undef STRATA_PAIR
    }
}
template <class P>
cudaError_t launch_linear(const Job* jobs_host, const P& src, int n_jobs, int rows, float* scratch, cudaStream_t stream) {
#if defined(__HIPCC__)
    return cudaErrorNotSupported;   // EXL3 needs NVIDIA's tensor cores (mma_16816)
#endif
    if (n_jobs <= 0) return cudaSuccess;
    if (rows < 1 || rows > kMaxRows) return cudaErrorInvalidValue;
    int max_k = 0, max_n = 0;
    for (int i = 0; i < n_jobs; ++i) {
        const Job& j = jobs_host[i];
        if (j.k % 128 || j.n % 128 || j.k2 < 2 || j.k2 > 16 || ((j.k2 & 1) && j.cb != 2)) return cudaErrorInvalidValue;
        max_k = std::max(max_k, j.k);
        max_n = std::max(max_n, j.n);
    }
    const int S = split_k(jobs_host, n_jobs);
    const dim3 b(32 * kWarpsMain);
    const int fast = pair_rate(jobs_host, n_jobs);
    if (fast == 0)
        for (int i = 0; i < n_jobs; ++i) if (jobs_host[i].paired) return cudaErrorInvalidValue;   // main_kernel_t reads row-major tiles only
    pre_kernel<P><<<dim3((max_k / 128 + 3) / 4, n_jobs, rows), 128, 0, stream>>>(src, rows, scratch, fast != 0);
    if (fast != 0) launch_pair<P>(fast, src, rows, scratch, S, dim3(max_n / 32, S, n_jobs), b, stream);
    else if (rows <= 8) main_kernel_t<P, 1><<<dim3(max_n / 16, S, n_jobs), b, 0, stream>>>(src, rows, scratch, S);
    else main_kernel_t<P, 2><<<dim3(max_n / 16, S, n_jobs), b, 0, stream>>>(src, rows, scratch, S);
    post_kernel<P><<<dim3((max_n / 128 + 3) / 4, n_jobs, rows), 128, 0, stream>>>(src, rows, scratch, S);
    return cudaGetLastError();
}
}  // namespace

cudaError_t grouped_linear(const Job* jobs_host, const Job* jobs_dev, int n_jobs, int rows, float* scratch,
                           cudaStream_t stream) {
    return launch_linear(jobs_host, JobsPtr{jobs_dev}, n_jobs, rows, scratch, stream);
}

cudaError_t grouped_linear_v(const Job* jobs_host, int n_jobs, int rows, float* scratch, cudaStream_t stream) {
    if (n_jobs > kMaxJobsByValue) return cudaErrorInvalidValue;
    JobsVal v{};
    for (int i = 0; i < n_jobs; ++i) v.j[i] = jobs_host[i];
    return launch_linear(jobs_host, v, n_jobs, rows, scratch, stream);
}

cudaError_t swiglu(const float* g, long long g_stride, const float* u, long long u_stride, float* h, long long h_stride, int n,
                   int rows, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    swiglu_kernel<<<dim3((n + 255) / 256, rows), 256, 0, stream>>>(g, u, h, n, g_stride, u_stride, h_stride);
    return cudaGetLastError();
}

cudaError_t rows_in(const void* x, int x_kind, const uint16_t* x_lo, long long ldx, const __half* suh, HeadMap m, int k,
                    int rows, __half* xr, long long ldr, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (k % 128 || rows > 65535 || x_kind < 0 || x_kind > 2) return cudaErrorInvalidValue;
    rows_in_kernel<<<dim3((k / 128 + 3) / 4, rows), 128, 0, stream>>>(x, x_kind, x_lo, ldx, suh, m, k, xr, ldr);
    return cudaGetLastError();
}

cudaError_t rows_out(const float* z, long long ldz, const __half* svh, HeadMap m, int n, int rows, float* y, long long ldy,
                     cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (n % 128 || rows > 65535) return cudaErrorInvalidValue;
    rows_out_kernel<<<dim3((n / 128 + 3) / 4, rows), 128, 0, stream>>>(z, ldz, svh, m, n, y, ldy);
    return cudaGetLastError();
}

cudaError_t decode_matrix_i8(const uint16_t* trellis, int k, int n, int k2, int8_t* w8, cudaStream_t stream, bool paired) {
#if defined(__HIPCC__)
    return cudaErrorNotSupported;
#else
    if (!i8_ok(k, n, k2, 2)) return cudaErrorInvalidValue;
    const dim3 g(n / 128, k / 128);
    switch (k2) {
#define STRATA_I8(K) case K: decode_i8_kernel<K><<<g, 256, 0, stream>>>(trellis, k, n, w8, paired); break;
        STRATA_I8(2) STRATA_I8(3) STRATA_I8(4) STRATA_I8(5) STRATA_I8(6) STRATA_I8(7) STRATA_I8(8) STRATA_I8(9) STRATA_I8(10)
        STRATA_I8(11) STRATA_I8(12) STRATA_I8(13)
#undef STRATA_I8
    }
    return cudaGetLastError();
#endif
}

cudaError_t rows_quant_i8(const __half* xr, long long ldr, int k, int rows, int8_t* x8, long long ldx8, float* scale, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (k % 128 || ldx8 % 4 || ldr % 4) return cudaErrorInvalidValue;
    rows_quant_kernel<true><<<rows, 256, 0, stream>>>(const_cast<__half*>(xr), ldr, k, x8, ldx8, scale);
    return cudaGetLastError();
}

cudaError_t rows_norm_f16(__half* xr, long long ldr, int k, int rows, float* scale, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (k % 128 || ldr % 4) return cudaErrorInvalidValue;
    rows_quant_kernel<false><<<rows, 256, 0, stream>>>(xr, ldr, k, nullptr, 0, scale);
    return cudaGetLastError();
}

cudaError_t rows_out_f16(const __half* z, long long ldz, const float* scale, const __half* svh, HeadMap m, int n, int rows, float* y,
                         long long ldy, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (n % 128 || rows > 65535) return cudaErrorInvalidValue;
    rows_out_scaled_kernel<__half><<<dim3((n / 128 + 3) / 4, rows), 128, 0, stream>>>(z, ldz, scale, svh, m, n, y, ldy);
    return cudaGetLastError();
}

cudaError_t rows_out_i8(const int32_t* z, long long ldz, const float* scale, const __half* svh, HeadMap m, int n, int rows, float* y,
                        long long ldy, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (n % 128 || rows > 65535) return cudaErrorInvalidValue;
    rows_out_scaled_kernel<int32_t><<<dim3((n / 128 + 3) / 4, rows), 128, 0, stream>>>(z, ldz, scale, svh, m, n, y, ldy);
    return cudaGetLastError();
}

cudaError_t effective_rows_q8_0(const uint16_t* trellis, const __half* suh, const __half* svh, int k, int n, int k2, int cb,
                                int n0, int n1, __half* scratch, uint8_t* q8_out, cudaStream_t stream) {
    if (k % 128 || n % 128 || n0 % 128 || n1 % 128 || n0 < 0 || n1 > n || n1 <= n0 || (n1 - n0) > 65535) return cudaErrorInvalidValue;
    const int rows = n1 - n0;
    decode_kernel_tr_smem<<<dim3(rows / 128, k / 128), 256, 0, stream>>>(trellis, k, n, k2, cb, scratch, n0 / 16, false);
    eff_rows_kernel<<<dim3((k / 128 + 3) / 4, rows), 128, 0, stream>>>(scratch, k, suh);
    eff_cols_kernel<<<dim3(k / 32, rows / 128), 128, 0, stream>>>(scratch, k, svh, n0);
    const long long nb = (long long) rows * k / 32;
    rows_q8_0_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, stream>>>(scratch, nb, q8_out + (size_t) n0 * (k / 32) * 34);
    return cudaGetLastError();
}

cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream,
                          bool transposed, bool paired) {
    if (k % 16 || n % 16 || k2 < 2 || k2 > 16) return cudaErrorInvalidValue;
    if (transposed && (k % 128 == 0) && (n % 128 == 0))
        decode_kernel_tr_smem<<<dim3(n / 128, k / 128), 256, 0, stream>>>(trellis, k, n, k2, cb, w, 0, paired);
    else
        decode_kernel<<<dim3(n / 16, k / 16), 32, 0, stream>>>(trellis, k, n, k2, cb, w, transposed, 0, paired);
    return cudaGetLastError();
}

cudaError_t pair_tiles(uint16_t* trellis, int k, int n, int k2, void* tmp, cudaStream_t stream) {
    if (k % 128 || n % 128 || k2 < 2 || k2 > 16 || k / 16 > 65535) return cudaErrorInvalidValue;
    const size_t bytes = (size_t) k * n / 16 * k2;   // k2 / 2 bits a weight
    pair_tiles_kernel<<<dim3(n / 32, k / 16), 128, 0, stream>>>((const uint32_t*) trellis, (uint32_t*) tmp, k, n, k2);
    const cudaError_t e = cudaGetLastError();
    return e != cudaSuccess ? e : cudaMemcpyAsync(trellis, tmp, bytes, cudaMemcpyDeviceToDevice, stream);
}

}  // namespace strata::kernels::exl3
