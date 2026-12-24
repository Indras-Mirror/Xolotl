// src/models/qwen4exp/prefill/kernels_body_hc.inc - the hyper-connection kernels of kernels_body.inc: included by it
// once per shape (Q4_NS, Q4_SHAPE), after the constants and helpers at its head.
namespace Q4_NS {
namespace {

// ---------------------------------------------------------------- hyper-connection
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
template <class RT>
__global__ void gr_mix_r_kernel(const RT* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = rv(R[j]) * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// The up product and gr_mix_r in one pass (gr_up_mix): a block takes UM_BM tokens and UM_BD columns d of all HC
// streams (rows c * N + d of w_up), so the FP32 gate rows stay in registers.  Every gate value is one m16n8k16 chain
// over k in order from zero, the chain cuBLAS runs for this product, and the mix is gr_mix_r_kernel's arithmetic.
constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC * UM_BD, UM_BK = 32, UM_ST = 3, UM_KT = LR / UM_BK;
constexpr int UM_SMEM = UM_ST * (UM_BM + UM_BN) * UM_BK * 2;
static_assert(LR % UM_BK == 0 && N % UM_BD == 0 && UM_KT >= UM_ST - 1, "gr_up_mix tiles");

__device__ __forceinline__ void um_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void um_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
__device__ __forceinline__ void um_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a tile row (UM_BK bf16) is four 16-byte chunks, the chunk index XORed with the row's bits 1-2 so that the eight rows
// of an ldmatrix read sit in distinct banks
__device__ __forceinline__ int um_at(int row, int chunk) { return row * UM_BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

template <class RT>
__device__ void gr_up_mix_block(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up,
                                const RT* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo, int64_t T, int bd,
                                int64_t bm, uint16_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = bm * UM_BM;
    const int d0 = bd * UM_BD;
    uint16_t* As = smem;                              // [UM_ST][UM_BM][UM_BK]: lo16 rows
    uint16_t* Bs = smem + UM_ST * UM_BM * UM_BK;      // [UM_ST][UM_BN][UM_BK]: row c * UM_BD + j = w_up row c * N + d0 + j
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), lo16 + (ok ? (t0 + row) * LR : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w_up + wr * LR + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
    // the residual rows the mix reads, into L2 while the product runs
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UM_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UM_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) um_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    // the mix: a thread holds tokens g and g + 8 of each 16-token tile and columns 2q, 2q + 1 of each 8-column tile,
    // for every stream
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r = rv2(R + t * D + c * N + d);
                    const float2 wv = *reinterpret_cast<const float2*>(w + c * N + d);
                    const float x0 = r.x * rsc[c] * wv.x, x1 = r.y * rsc[c] * wv.y;   // gr_norm_kernel's value
                    s0 = fmaf(x0, sigm(acc[mt][c][db][rh * 2]), s0);
                    s1 = fmaf(x1, sigm(acc[mt][c][db][rh * 2 + 1]), s1);
                }
                s0 /= (float) HC;
                s1 /= (float) HC;
                const int64_t i = t * N + d;
                if (mixed) *reinterpret_cast<float2*>(mixed + i) = make_float2(s0, s1);
                if (mixed16) {
                    const uint16_t h0 = bf(s0), h1 = bf(s1);
                    *reinterpret_cast<uint32_t*>(mixed16 + i) = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    if (mixed16_lo)
                        *reinterpret_cast<uint32_t*>(mixed16_lo + i) =
                            (uint32_t) bf_lo(s0, h0) | ((uint32_t) bf_lo(s1, h1) << 16);
                }
                if (mixed_h) *reinterpret_cast<uint32_t*>(mixed_h + i) = (uint32_t) hf(s0) | ((uint32_t) hf(s1) << 16);
            }
        }
}
template <class RT>
__global__ void __launch_bounds__(256, 2) gr_up_mix_kernel(const uint16_t* __restrict__ lo16,
                                                          const uint16_t* __restrict__ w_up, const RT* __restrict__ R,
                                                          const float* __restrict__ rs, const float* __restrict__ w,
                                                          float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                                          uint16_t* __restrict__ mixed_h,
                                                          uint16_t* __restrict__ mixed16_lo, int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    gr_up_mix_block(lo16, w_up, R, rs, w, mixed, mixed16, mixed_h, mixed16_lo, T, (int) blockIdx.x,
                    (int64_t) blockIdx.y, um_smem);
}
// gr_up_mix on the int8 tensor cores (the pack's int8 hc up rows, prefill/i8_gemm.hpp's planes): the same tiles and
// smem layout with a 16-byte chunk holding 16 int8 values (an m16n8k32 s8 fragment reads what an m16n8k16 b16 one
// does), the gate value i8_gemm's epilogue, (float) sum * s_token * s_row, and the mix gr_mix_r_kernel's arithmetic -
// the bits of i8 gemm + gr_mix_r, without the FP32 gate rows in memory.
constexpr int UQ_KT = LR / 2 / UM_BK;
static_assert(LR % (2 * UM_BK) == 0 && UQ_KT >= UM_ST - 1, "gr_up_mix_q tiles");
__device__ __forceinline__ void uq_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void uq_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The weight row staged as column g (0..31) of a block's tile: a warp's 16 columns are its two 8-column MMA tiles, and
// tile db column c holds d = 4 (c / 2) + 2 db + c % 2, so the lane that owns columns 2 q, 2 q + 1 of both tiles holds
// the four adjacent d = 4 q .. 4 q + 3.
__device__ __forceinline__ int um_col(int g) {
    const int s = g & 15, db = s >> 3, c = s & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * db + (c & 1);
}
// F8: E4M3 codes on both sides (gr_silu_q_kernel<true>'s rows, the pack's hc_fp8 rows with their BF16 row scales ws)
template <bool F8>
__global__ void __launch_bounds__(256, 2) gr_up_mix_q_kernel(const int8_t* __restrict__ lq, const float* __restrict__ ls,
                                                            const int8_t* __restrict__ wq, const void* __restrict__ ws_,
                                                            const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                            const float* __restrict__ w, float* __restrict__ mixed,
                                                            uint16_t* __restrict__ mixed16,
                                                            uint16_t* __restrict__ mixed_h, int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    constexpr int RW = LR / 2;                        // a row in 16-bit units
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = (int64_t) blockIdx.y * UM_BM;
    const int d0 = (int) blockIdx.x * UM_BD;
    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(lq);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wq);
    uint16_t* As = um_smem;
    uint16_t* Bs = um_smem + UM_ST * UM_BM * UM_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), a16 + (ok ? (t0 + row) * RW : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + um_col(row % UM_BD);
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w16 + wr * RW + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    using Acc = std::conditional_t<F8, float, int>;
    Acc acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UQ_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UQ_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) uq_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float sa = ls[t];
            const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
            // the column order of the weight rows (um_col) puts four adjacent columns d in one lane's accumulators
            // (db 0: d, d + 1; db 1: d + 2, d + 3), so every read and write of the rows is one 8-byte access
            const int d = d0 + wn * 16 + 4 * q;
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint2 ru = *reinterpret_cast<const uint2*>(R + t * D + c * N + d);
                const float4 wv = *reinterpret_cast<const float4*>(w + c * N + d);
                float sw[4];
                if constexpr (F8) {
                    const uint2 b4 = *reinterpret_cast<const uint2*>((const uint16_t*) ws_ + c * N + d);
                    sw[0] = __uint_as_float(b4.x << 16);
                    sw[1] = __uint_as_float(b4.x & 0xffff0000u);
                    sw[2] = __uint_as_float(b4.y << 16);
                    sw[3] = __uint_as_float(b4.y & 0xffff0000u);
                } else {
                    const float4 f4 = *reinterpret_cast<const float4*>((const float*) ws_ + c * N + d);
                    sw[0] = f4.x; sw[1] = f4.y; sw[2] = f4.z; sw[3] = f4.w;
                }
                const float rv4[4] = {__uint_as_float(ru.x << 16), __uint_as_float(ru.x & 0xffff0000u),
                                      __uint_as_float(ru.y << 16), __uint_as_float(ru.y & 0xffff0000u)};
                const float wv4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gj = (float) acc[mt][c][j >> 1][rh * 2 + (j & 1)] * sa * sw[j];
                    const float xj = rv4[j] * rsc[c] * wv4[j];
                    s4[j] = fmaf(xj, sigm(gj), s4[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) s4[j] /= (float) HC;
            const int64_t i = t * N + d;
            if (mixed) {
                *reinterpret_cast<float2*>(mixed + i) = make_float2(s4[0], s4[1]);
                *reinterpret_cast<float2*>(mixed + i + 2) = make_float2(s4[2], s4[3]);
            }
            if (mixed16)
                *reinterpret_cast<uint2*>(mixed16 + i) = make_uint2((uint32_t) bf(s4[0]) | ((uint32_t) bf(s4[1]) << 16),
                                                                    (uint32_t) bf(s4[2]) | ((uint32_t) bf(s4[3]) << 16));
            if (mixed_h)
                *reinterpret_cast<uint2*>(mixed_h + i) = make_uint2((uint32_t) hf(s4[0]) | ((uint32_t) hf(s4[1]) << 16),
                                                                    (uint32_t) hf(s4[2]) | ((uint32_t) hf(s4[3]) << 16));
        }
}
// gr_silu then i8::quantize of its BF16 rows (i8_rows.cuh: the same codes and scale): a warp per token
// F8: E4M3 codes of the FP32 values with the scale amax / 448 (fp8_a8_quantize's), in place of the int8 image of the
// BF16 rows
template <bool F8>
__global__ void gr_silu_q_kernel(const float* __restrict__ lo, int8_t* __restrict__ lq, float* __restrict__ ls, int64_t T) {
    constexpr int PER = LR / 32;
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    float v[PER];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const float x = lo[t * LR + i * 32 + lane] / (float) HC;
        const float y = x / (1.0f + __expf(-x));
        v[i] = F8 ? y : __uint_as_float((uint32_t) bf(y) << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = xolotl::prefill::i8::warp_amax(amax);
    if constexpr (F8) {
        const float scale = amax > 0.0f ? amax / 448.0f : 0.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i)
            lq[t * LR + i * 32 + lane] = (int8_t) __nv_cvt_float_to_fp8(v[i] * inv, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) ls[t] = scale;
    } else {
        const float inv = xolotl::prefill::i8::row_inv(amax);
#pragma unroll
        for (int i = 0; i < PER; ++i) lq[t * LR + i * 32 + lane] = xolotl::prefill::i8::code(v[i], inv);
        if (lane == 0) ls[t] = xolotl::prefill::i8::row_scale(amax);
    }
}
// The hc read of one half for a token, all HC streams at once (a 256-thread group per stream, 8 adjacent values per
// access): with WRITE, first the previous half's write R[t, c, :] = bf16(R + bo[t, :] 2 sigmoid(inj[t, c] / hc)),
// stored back; then the row scales rs = 1 / rms of the BF16 rows, the normed rows z = x rs w (FP32), this half's
// injection logits inj[t, j] = sum_k wi[j, k] z[k] (wi the BF16 hc inject rows [HC][D]: the inject product, here
// instead of a GEMM over a BF16 copy of z), the BF16 image xn16 (null: none) and the int8 image for the hc down
// product (codes xq [T][D], one scale xs[t] over the D values; null: none; F8: E4M3 codes, the scale amax / 448).  The
// block reads inj (WRITE) before it writes it.  The structure is ninfer's combine_norm_encode (src/ops/gated_residual/mix/fp8/rtx5090/fused_prefill.cuh).
constexpr int HR_V = N / 8, HR_P = (HR_V + 255) / 256;
static_assert(N % 8 == 0 && HC * 8 == 32, "hc_read groups");
// COMB: bo is not stored but summed here, once per token into shared memory, from the routed experts' BF16 rows and
// the shared expert's gated output, element for element as moe_combine16_kernel sums them (the same bits).
template <bool WRITE, bool COMB, bool F8>
__global__ void __launch_bounds__(256 * HC) hc_read_kernel(uint16_t* __restrict__ R, const uint16_t* __restrict__ bo,
                                                           float* inj, const float* __restrict__ w,
                                                           const uint16_t* __restrict__ wi, float eps,
                                                           float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                           int8_t* __restrict__ xq, float* __restrict__ xs,
                                                           HcCombine cb) {
    __shared__ float sh_ss[32], sh_m[32], sh_d[HC][32];
    __shared__ __align__(16) float sh_bo[COMB ? N : 1];
    const int64_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, gt = threadIdx.x & 255, lane = threadIdx.x & 31, wg = threadIdx.x >> 5;
    const int64_t row = t * HC + c;
    uint16_t* r = R + row * N;
    // this thread's R chunks are read before the combine runs, so their latency overlaps the pick reads
    uint4 ur[HR_P];
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i < HR_V) ur[p] = *reinterpret_cast<const uint4*>(r + i * 8);
    }
    if (COMB) {
        // two values a thread (one 4-byte read of each pick's row), every pick's read in flight at once; the sum over
        // the picks in order, per element, as moe_combine16_kernel
        constexpr int KMAX = 16;
        const float gsh = sigm(cb.sg[t]);
        for (int d2 = threadIdx.x; d2 < N / 2; d2 += 256 * HC) {
            uint32_t raw[KMAX];
#pragma unroll
            for (int k = 0; k < KMAX; ++k)
                if (k < cb.k) raw[k] = reinterpret_cast<const uint32_t*>(cb.Dm + (int64_t) cb.slot[t * cb.k + k] * N)[d2];
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < KMAX; ++k)
                if (k < cb.k) {
                    const float wk = cb.w[t * cb.k + k];
                    s0 = fmaf(wk, __uint_as_float(raw[k] << 16), s0);
                    s1 = fmaf(wk, __uint_as_float(raw[k] & 0xffff0000u), s1);
                }
            const uint32_t shw = reinterpret_cast<const uint32_t*>(cb.shared + t * N)[d2];
            // rounded to BF16 as moe_combine16_kernel stores it
            *reinterpret_cast<float2*>(sh_bo + d2 * 2) =
                make_float2(bfv(bf(s0 + __uint_as_float(shw << 16) * gsh)), bfv(bf(s1 + __uint_as_float(shw & 0xffff0000u) * gsh)));
        }
        __syncthreads();
    }
    float sc = 0.0f;
    if (WRITE) sc = 2.0f * sigm(inj[t * HC + c] / (float) HC);
    float v[HR_P][8];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const uint4 u = ur[p];
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[p][e] = bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16)));
        if (WRITE) {
            float bb[8];
            if (COMB) {
                const float4 b0 = *reinterpret_cast<const float4*>(sh_bo + i * 8);
                const float4 b1 = *reinterpret_cast<const float4*>(sh_bo + i * 8 + 4);
                bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
            } else {
                const uint4 bu = *reinterpret_cast<const uint4*>(bo + t * N + i * 8);
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) bb[e] = bfv((uint16_t) (bw[e >> 1] >> ((e & 1) * 16)));
            }
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t h = bf(fmaf(bb[e], sc, v[p][e]));
                v[p][e] = bfv(h);
                o[e >> 1] |= (uint32_t) h << ((e & 1) * 16);
            }
            *reinterpret_cast<uint4*>(r + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(v[p][e], v[p][e], ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) sh_ss[wg] = ss;
    __syncthreads();
    const float rs = rsqrtf(warp_sum(lane < 8 ? sh_ss[c * 8 + lane] : 0.0f) / (float) N + eps);
    if (gt == 0) rs_out[row] = rs;
    float amax = 0.0f, dot[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) dot[j] = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const int64_t k = (int64_t) c * N + i * 8;
        const float4 w0 = *reinterpret_cast<const float4*>(w + k);
        const float4 w1 = *reinterpret_cast<const float4*>(w + k + 4);
        const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[p][e] = v[p][e] * rs * ww[e];
            amax = fmaxf(amax, fabsf(v[p][e]));
        }
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const uint4 u = *reinterpret_cast<const uint4*>(wi + j * D + k);
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[p][e], bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16))), dot[j]);
        }
        if (xn16) {
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e >> 1] |= (uint32_t) bf(v[p][e]) << ((e & 1) * 16);
            *reinterpret_cast<uint4*>(xn16 + row * N + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
    amax = warp_max(amax);
    if (lane == 0) sh_m[wg] = amax;
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float d = warp_sum(dot[j]);
        if (lane == 0) sh_d[j][wg] = d;
    }
    __syncthreads();
    if (wg < HC) {
        const float d = warp_sum(sh_d[wg][lane]);
        if (lane == 0) inj[t * HC + wg] = d;
    }
    if (xq == nullptr) return;
    amax = xolotl::prefill::i8::warp_amax(sh_m[lane]);
    if constexpr (F8) {
        const float scale = amax > 0.0f ? amax / 448.0f : 0.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int p = 0; p < HR_P; ++p) {
            const int i = gt + p * 256;
            if (i >= HR_V) continue;
            uint32_t o[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const __nv_fp8x2_storage_t lo2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[p][h * 4] * inv, v[p][h * 4 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[p][h * 4 + 2] * inv, v[p][h * 4 + 3] * inv), __NV_SATFINITE, __NV_E4M3);
                o[h] = (uint32_t) lo2 | ((uint32_t) hi2 << 16);
            }
            *reinterpret_cast<uint2*>(xq + t * D + (int64_t) c * N + i * 8) = make_uint2(o[0], o[1]);
        }
        if (threadIdx.x == 0) xs[t] = scale;
        return;
    }
    const float inv = xolotl::prefill::i8::row_inv(amax);
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        int8_t* q = xq + t * D + (int64_t) c * N + i * 8;
        xolotl::prefill::i8::codes4(q, v[p][0], v[p][1], v[p][2], v[p][3], inv);
        xolotl::prefill::i8::codes4(q + 4, v[p][4], v[p][5], v[p][6], v[p][7], inv);
    }
    if (threadIdx.x == 0) xs[t] = xolotl::prefill::i8::row_scale(amax);
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = bf(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// hc_read_kernel's write alone
__global__ void gr_write_kernel(uint16_t* __restrict__ R, const uint16_t* __restrict__ bo, const float* __restrict__ inj,
                                int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = bf(fmaf(bfv(bo[t * N + d]), 2.0f * sigm(inj[t * HC + c] / (float) HC), bfv(R[i])));
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, uint16_t* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = bf(e[t * N + d]);
}
// The rows between their BF16 form (the first half of the FP32 allocation) and FP32, in place: elements [a, b) with
// b <= 2a read and write disjoint bytes, so widening runs the ranges from the top down and narrowing from the bottom up.
__global__ void r_widen_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const float x = bfv(R[i]);
    reinterpret_cast<float*>(R)[i] = x;
}
__global__ void r_narrow_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const uint16_t h = bf(reinterpret_cast<const float*>(R)[i]);
    R[i] = h;
}

}  // namespace
}  // namespace Q4_NS
