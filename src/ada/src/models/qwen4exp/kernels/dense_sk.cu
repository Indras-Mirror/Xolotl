// src/models/qwen4exp/kernels/dense_sk.cu - int8-row projections of a decode window of any width: tiles of 1 to 8 tokens
// in one pass over the weights, and windows past 8 tokens in dense_sk_mma_kernel, the same arithmetic on tensor cores.
// In the tile kernel a warp owns a weight row and every lane holds a contiguous run of it in registers before the
// activations arrive (the loads are in flight beside the previous kernel's tail); the window's q8_1 rows are staged in shared memory
// once per CTA.  The shape follows NInfer's sliced-K projection kernels (Apache-2.0).
//
// A row's float arithmetic is dense_tc's int8 path, term for term, so a window's rows carry the bits of the tensor-core
// kernels (and of the mid chain, which shares them) at any window size: exact int32 dots of the 32-value blocks, each
// logical warp's blocks added in order (acc = fmaf(d_x, dot, acc)), the logical warps' sums in dense_tc's order, the row
// scale last.  Logical warp w = 4 q + h owns blocks 16 c + 4 h .. + 3 of the 512-value chunks c = q, q + Q, .. (Q = 2
// at K = 2048, the pair kernel; 6 at K = 4096, the one-matrix kernel's 24 logical warps).
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace xolotl::kernels {
namespace {

constexpr int kRowsPerCta = 8;   // a warp a row
constexpr int kQ81B = 36;        // q8_1 block: half2 (d, sum), 32 codes

// The lanes' share of a row: CH 16-byte chunks (NBL = CH / 2 blocks).  K = 4096: lane L holds logical warp
// (q, h)'s chunk c = L / 4 (h = L % 4) whole; K = 2048: lanes 2 G and 2 G + 1 split chunk-quarter G's four blocks.
// A logical warp's chain runs through its lanes in order: step(L) is the lane's place in it, pred(L) the lane before.
template <int CH>
struct Chain {
    static constexpr int K = CH * 512, NB = K / 32, NBL = CH / 2, Q = CH == 8 ? 6 : 2, NC = K / 512;
    static constexpr int kSteps = CH == 8 ? 2 : 4;
    __device__ static int step(int L) { return CH == 8 ? (L >> 2 >= Q ? 1 : 0) : ((L >> 3) >> 1) * 2 + (L & 1); }
    __device__ static int pred(int L) { return CH == 8 ? L - 4 * Q : ((L & 1) ? L - 1 : L - 15); }
    // the lane ending logical warp (q, h)'s chain
    __device__ static int last(int q, int h) {
        const int c = q + (NC - 1 - q) / Q * Q;   // its last chunk
        return CH == 8 ? 4 * c + h : 2 * (4 * c + h) + 1;
    }
    // shared-memory offset of lane run L's 16-byte chunk j: the chunks swizzled within the run, so a quarter warp's
    // reads of one chunk index fall in distinct banks
    __device__ static int chunk_off(int L, int j) { return L * CH * 16 + 16 * (j ^ (CH == 8 ? (L & 7) : ((L >> 1) & 3))); }
};
static_assert(Chain<4>::K == 2048 && Chain<8>::K == 4096, "chain shapes");

template <int T, int CH>
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8, "a tile of one to eight columns");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL;
    __shared__ __align__(16) int8_t codes[T][K];
    __shared__ float dsc[T][NB];
    __shared__ float part[kRowsPerCta][T][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // blockIdx.y: the window's tile of T columns (a column's dots and sums are its own: its bits do not depend on the tile)
    x += (size_t) blockIdx.y * T * NB * kQ81B;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    uint4 wv[CH];
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K + (size_t) lane * CH * 16;
#pragma unroll
        for (int i = 0; i < CH; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr) + i);
    }
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    pdl_wait();
    pdl_launch_dependents();
    float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;   // the output pointers only after the wait (pdl_order)
    // stage the window: block b of token t -> its 32 codes and its scale
    for (int u = tid; u < T * NB; u += kRowsPerCta * 32) {
        const int t = u / NB, b = u - t * NB;
        const uint8_t* blk = x + ((size_t) t * NB + b) * kQ81B;
        dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
        uint4 a0, a1;
        a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
        a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL))]) = a0;
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL) + 1)]) = a1;
    }
    __syncthreads();
    if (g >= n0 + n1) return;
    // the exact dots of the lane's blocks
    int dot[T][NBL];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int k = 0; k < NBL; ++k) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k)]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k + 1)]);
            const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
            int s = __dp4a((int) b0.x, (int) a0.x, 0);
            s = __dp4a((int) b0.y, (int) a0.y, s);
            s = __dp4a((int) b0.z, (int) a0.z, s);
            s = __dp4a((int) b0.w, (int) a0.w, s);
            s = __dp4a((int) b1.x, (int) a1.x, s);
            s = __dp4a((int) b1.y, (int) a1.y, s);
            s = __dp4a((int) b1.z, (int) a1.z, s);
            s = __dp4a((int) b1.w, (int) a1.w, s);
            dot[t][k] = s;
        }
    // each logical warp's chain, lane after lane
    const int my_step = C::step(lane), pred = C::pred(lane) & 31;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int st = 0; st < C::kSteps; ++st) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float in = __shfl_sync(0xffffffffu, acc[t], pred);
            if (my_step == st) {
                float a = st == 0 ? 0.0f : in;
#pragma unroll
                for (int k = 0; k < NBL; ++k) a = fmaf(dsc[t][lane * NBL + k], (float) dot[t][k], a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) part[warp][t][lane] = acc[t];
    __syncwarp();
    if (lane < T) {   // the logical warps' sums: h = w(0, h) + w(1, h) + .., then (h0 + h1) + (h2 + h3)
        const float* pw = part[warp][lane];
        float h[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = pw[C::last(0, hb)];
#pragma unroll
            for (int q = 1; q < C::Q; ++q) v += pw[C::last(q, hb)];
            h[hb] = v;
        }
        y[(size_t) lane * n_out + row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
    }
}

// The tensor-core form of dense_sk_kernel for wide windows: the same arithmetic, so a column's bits are the ones the
// dp4a form gives it.  A block's int32 dot is exact either way (m16n8k32 over the block's 32 codes); the float side
// replays dense_sk_kernel's order exactly: logical warp (q, h)'s chain takes the blocks of chunks c = q, q + Q, ..
// (blocks 4 (4 c + h) .. + 3) in order, each fmaf(block scale, dot, a) from a = 0; h = chain(0, h) + chain(1, h) + ..;
// then ((h0 + h1) + (h2 + h3)) * row scale.  The chains are independent, so a CTA walks K chain after chain (h, then q,
// then the chain's chunks): one running chain per output, its h sum, and the finished pair (h0 + h1) and h2.
//
// A CTA takes BM rows by BN tokens (blockIdx.y the token tile) in four warps of (BM / 2) x (BN / 2); each step stages a
// chain's 128-byte piece of K (four blocks) for the rows and the tokens in shared memory (cp.async, kStages deep), and
// each block is one m16n8k32 per fragment.  The dot leaves the MMA biased by 1.5 * 2^23 (its accumulator input), so the
// float it is in is one subtraction away and exact (|dot| <= 32 * 127 * 127 < 2^22).
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {   // zero-filled when !valid
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

constexpr int kMmaWideFrom = 8;   // windows of more columns take the tensor-core form
constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits
// the shared offset of 16-byte piece j (0..7) of row r of a 128-byte-row tile: swizzled so ldmatrix's eight rows hit
// distinct banks
__device__ __forceinline__ int sw(int r, int j) { return r * 128 + ((j ^ (r & 7)) << 4); }

// the step order: step i (0 .. 4 NC - 1) is chain piece (h, c); first / last: the chain's first and last chunk
template <int CH>
struct Steps {
    using C = Chain<CH>;
    static constexpr int N = 4 * C::NC;
    __host__ __device__ static constexpr int h(int i) { return i / C::NC; }
    __host__ __device__ static constexpr int c(int i) {   // the j-th chunk of an h: chain q = 0's chunks, then q = 1's, ..
        int j = i % C::NC;
        for (int q = 0; q < C::Q; ++q) {
            const int len = (C::NC - 1 - q) / C::Q + 1;
            if (j < len) return q + j * C::Q;
            j -= len;
        }
        return 0;
    }
};

template <int CH, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN) dense_sk_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                           const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                           const uint8_t* __restrict__ x, int ncols) {
    using C = Chain<CH>;
    using S = Steps<CH>;
    constexpr int NT = 32 * WM * WN, K = C::K, NB = C::NB, Q = C::Q, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    constexpr int SPAN = 4 * kQ81B;   // a token's four q8_1 blocks of a step, 16-byte aligned (NB and the step's first block are multiples of 4)
    static_assert(TM % 16 == 0 && TN % 8 == 0, "warp tiles of 16 rows by 8 tokens");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;                       // [ST][BM][128], swizzled
    uint8_t* const sb = smem + ST * BM * 128;       // [ST][BN][SPAN], the q8_1 blocks as they are
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
    const int wr = warp / WN, wc = warp % WN;
    const int r0 = blockIdx.x * BM;   // over both matrices (each a multiple of BM rows)
    const bool second = r0 >= n0;
    const int row0 = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const int tok0 = blockIdx.y * BN;
    const uint8_t* wrow = wm + (size_t) row0 * K;
    const int nvalid = min(BN, ncols - tok0);

    auto load_a = [&](int st, int i) {
        const int off = S::c(i) * 512 + S::h(i) * 128;
        uint8_t* d = sa + st * BM * 128;
#pragma unroll
        for (int u = 0; u < BM * 8 / NT; ++u) {
            const int e = tid + u * NT, r = e >> 3, j = e & 7;
            cp16(d + sw(r, j), wrow + (size_t) r * K + off + j * 16);
        }
    };
    auto load_b = [&](int st, int i) {
        const uint8_t* src = x + ((size_t) tok0 * NB + 4 * (4 * S::c(i) + S::h(i))) * kQ81B;
        uint8_t* d = sb + st * BN * SPAN;
        for (int e = tid; e < BN * (SPAN / 16); e += NT) {
            const int n = e / (SPAN / 16), j = e - n * (SPAN / 16);
            cp16z(d + n * SPAN + j * 16, src + (size_t) (n < nvalid ? n : 0) * NB * kQ81B + j * 16, n < nvalid);
        }
    };
    // weights first: they do not depend on the kernel before
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        load_b(st, st);
        cp_commit();
    }

    float acc[MI][NI][4], vh[MI][NI][4], pa[MI][NI][4], pb[MI][NI][4];
    const float bias = __int_as_float(kMmaBias);
#pragma unroll 1
    for (int i = 0; i < S::N; ++i) {
        cp_wait<ST - 2>();
        __syncthreads();
        {   // the next stage's loads go out before this one's products
            const int nx = i + ST - 1;
            if (nx < S::N) {
                load_a(nx % ST, nx);
                load_b(nx % ST, nx);
            }
            cp_commit();
        }
        const int st = i % ST, c = S::c(i), h = S::h(i);
        if (c < Q) {   // a chain's first chunk
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;
        }
        const uint8_t* A = sa + st * BM * 128;
        const uint8_t* B = sb + st * BN * SPAN + (wc * TN + g) * SPAN;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t a[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {   // rows +0..7 / +8..15 by k 0..15 / 16..31
                const int r = wr * TM + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldsm_x4(a[mi], A + sw(r, 2 * k + (lane >> 4)));
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* bt = B + ni * 8 * SPAN + k * kQ81B;   // token g of the fragment: its block k
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bt + 4 + 4 * q4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bt + 20 + 4 * q4);
                const uint8_t* bs = B + (ni * 8 + 2 * q4 - g) * SPAN + k * kQ81B;   // the scales of tokens 2 q4, 2 q4 + 1
                const float s0 = __half2float(*reinterpret_cast<const __half*>(bs));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(bs + SPAN));
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    int d[4] = {kMmaBias, kMmaBias, kMmaBias, kMmaBias};
                    mma_s8(d, a[mi], b0, b1);
                    acc[mi][ni][0] = fmaf(s0, __int_as_float(d[0]) - bias, acc[mi][ni][0]);   // row g, column 2 q4
                    acc[mi][ni][1] = fmaf(s1, __int_as_float(d[1]) - bias, acc[mi][ni][1]);   // row g, column 2 q4 + 1
                    acc[mi][ni][2] = fmaf(s0, __int_as_float(d[2]) - bias, acc[mi][ni][2]);   // row g + 8
                    acc[mi][ni][3] = fmaf(s1, __int_as_float(d[3]) - bias, acc[mi][ni][3]);
                }
            }
        }
        if (c + Q >= C::NC) {   // a chain's last chunk: into its h's sum
            const bool q0 = c % Q == 0, hl = c % Q == Q - 1;   // hl: the h's last chain
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = q0 ? acc[mi][ni][e] : vh[mi][ni][e] + acc[mi][ni][e];
                        vh[mi][ni][e] = v;
                        if (hl) {
                            if (h == 0) pa[mi][ni][e] = v;
                            else if (h == 1) pa[mi][ni][e] = pa[mi][ni][e] + v;
                            else if (h == 2) pb[mi][ni][e] = v;
                            else pa[mi][ni][e] = pa[mi][ni][e] + (pb[mi][ni][e] + v);
                        }
                    }
        }
    }
    cp_wait<0>();
    float* y = second ? y1 : y0;
    const float* rs = reinterpret_cast<const float*>(wm + (size_t) n_out * K);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r = row0 + wr * TM + mi * 16 + g;
        const float rs0 = __ldg(rs + r), rs1 = __ldg(rs + r + 8);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t = tok0 + wc * TN + ni * 8 + 2 * q4;
            if (t < ncols) {
                y[(size_t) t * n_out + r] = __fmul_rn(pa[mi][ni][0], rs0);
                y[(size_t) t * n_out + r + 8] = __fmul_rn(pa[mi][ni][2], rs1);
            }
            if (t + 1 < ncols) {
                y[(size_t) (t + 1) * n_out + r] = __fmul_rn(pa[mi][ni][1], rs0);
                y[(size_t) (t + 1) * n_out + r + 8] = __fmul_rn(pa[mi][ni][3], rs1);
            }
        }
    }
}

template <int CH, int BM, int BN, int WM, int WN, int ST>
void launch_mma(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int bytes = ST * (BM * 128 + BN * 4 * kQ81B);
    static_assert(bytes <= 99 * 1024, "the stages fit a CTA's shared memory");
    constexpr int kMaxDevices = 16;   // the attribute belongs to the device's copy of the kernel: once a device
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (bytes > 48 * 1024 && (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire))) {
        (void) cudaFuncSetAttribute(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    launch_pdl(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, dim3((unsigned) ((n0 + n1) / BM), (unsigned) ((ncols + BN - 1) / BN)),
               dim3(32 * WM * WN), (size_t) bytes, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}

template <int T, int CH>
void launch_sk(int tiles, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), dim3(kRowsPerCta * 32), (size_t) 0,
               s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}

// tiles of eight columns in one launch, then the last tile of fewer (its own launch)
template <int CH>
void launch_ch(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int NB = Chain<CH>::NB;
    // the tensor-core form past eight columns, the same bits; a projection of few rows keeps the tiles of eight up to 32
    // columns (its weights read in more CTAs).  The tile shapes are the fastest measured on the RTX 5090 at each width.
    const int rows = n0 + n1;
    const bool by128 = n0 % 128 == 0 && n1 % 128 == 0;
    // The MMA path copies q8_1 blocks with cp16z. The smaller tiles need only four-byte alignment.
    if (ncols > kMmaWideFrom && ((uintptr_t) x & 15) == 0 && n0 % 64 == 0 && n1 % 64 == 0 && (rows > 2048 || ncols > 32)) {
        if (rows >= 4096 && by128) {
            if (ncols <= 32) launch_mma<CH, 128, 32, 4, 1, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            else launch_mma<CH, 128, 64, 4, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (ncols <= 128) {
            launch_mma<CH, 32, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (rows >= 2048 && by128) {
            launch_mma<CH, 128, 32, 4, 1, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else {
            launch_mma<CH, 64, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        }
        return;
    }
    const int full = ncols / 8, rest = ncols % 8;
    if (full > 0) launch_sk<8, CH>(full, w0, y0, n0, w1, y1, n1, x, s);
    if (rest == 0) return;
    const size_t c0 = (size_t) full * 8;
    const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
    float* y0r = y0 + c0 * n0;
    float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
    switch (rest) {
        case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 3: launch_sk<3, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 4: launch_sk<4, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 5: launch_sk<5, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 6: launch_sk<6, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        default: launch_sk<7, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
    }
}

}  // namespace

bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
    return (n_in == 2048 || n_in == 4096) && ncols >= 1 && ncols <= 8 * 65535 && n_out0 % kRowsPerCta == 0 && (w1 == nullptr || n_out1 % kRowsPerCta == 0) &&
           ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && ((uintptr_t) x & 3) == 0;
}

void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else launch_ch<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "dense_sk: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace xolotl::kernels
