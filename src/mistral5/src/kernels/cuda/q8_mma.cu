// src/kernels/cuda/q8_mma.cu - see include/basalt/kernels/q8_mma.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/kernels/q8/q8_a16_mma.cuh (q8_a16_mma_kernel),
// q8_schedule.cuh (Q8A16MmaSchedule) and the tile tables of src/ops/linear/split/q8/shapes/n6144_k2048.cu,
// src/ops/linear/swiglu/q8/shapes/n12288_k2048.cu and src/ops/dynamic_grouped_conv/add/add.cpp. The output here is FP32
// rows [token][row] in place of BF16, and the gate/up pair runs as two products.
#include "basalt/kernels/q8_mma.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::q8mma {
namespace {

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Segs {
    Seg s[kMaxSegs];
    int tile0[kMaxSegs];   // each segment's first row tile
    int n;
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int ActivationStages, int MinBlocksPerSm>
struct Schedule {
    static constexpr int kBlockRows = BlockRows, kBlockTokens = BlockTokens, kBlockK = BlockK;
    static constexpr int kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kActivationStages = ActivationStages, kStages = 2, kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarpGridRows = BlockRows / WarpRows, kWarpGridTokens = BlockTokens / WarpTokens;
    static constexpr int kThreads = kWarpGridRows * kWarpGridTokens * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8, kMmaKSteps = BlockK / 16;
    static constexpr int kScaleCacheBytes = 16;
    static constexpr int kSharedBytes =
        BlockRows * BlockK * 3 + ActivationStages * BlockTokens * BlockK * 2 + BlockRows * kScaleCacheBytes;
    static_assert(BlockRows % WarpRows == 0 && BlockTokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q8_a16_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const Segs segs, int k, int n) {
    // the block's matrix: the segments' row tiles follow each other along x
    int seg = 0;
    while (seg + 1 < segs.n && (int) blockIdx.x >= segs.tile0[seg + 1]) ++seg;
    const uint8_t* __restrict__ codes = segs.s[seg].codes;
    const uint8_t* __restrict__ scales = segs.s[seg].scales;
    float* __restrict__ y = segs.s[seg].y;
    const int m = segs.s[seg].rows;
    const int64_t ld_y = segs.s[seg].ld_y;
    constexpr int BM = Cfg::kBlockRows, BN = Cfg::kBlockTokens, BK = Cfg::kBlockK;
    constexpr int WM = Cfg::kWarpRows, WN = Cfg::kWarpTokens;
    constexpr int MT = Cfg::kMmaRows, NT = Cfg::kMmaTokens, KSUB = Cfg::kMmaKSteps;

    struct OperandStorage {
        alignas(16) __nv_bfloat16 weights[BM * BK];
        alignas(16) __nv_bfloat16 activations[Cfg::kActivationStages][BN * BK];
        alignas(16) uint8_t codes[BM * BK];
        alignas(16) uint8_t scales[BM * Cfg::kScaleCacheBytes];
    };
    extern __shared__ __align__(16) unsigned char scratch[];
    auto& shared = *reinterpret_cast<OperandStorage*>(scratch);
    auto& As = shared.weights;
    auto& Bs = shared.activations;
    auto& Cr = shared.codes;
    auto& Sr = shared.scales;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / Cfg::kWarpGridTokens;
    const int wn = warp % Cfg::kWarpGridTokens;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int m0 = ((int) blockIdx.x - segs.tile0[seg]) * BM;
    const int n0 = (int) blockIdx.y * BN;
    const int kg = k / 32;

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Cfg::kThreads) {
            const int nl = item / (BK / 8);
            const int k8 = item - nl * (BK / 8);
            const int nn = n0 + nl;
            cp_async_cg(&Bs[stage][nl * BK + swizzle_xor_64(nl, k8 * 8)], &x[(int64_t) (nn < n ? nn : 0) * k + k0 + k8 * 8],
                        nn < n ? 16 : 0);
        }
    };

    auto stage_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        const int g0 = kt * GROUPS;
#pragma unroll 1
        for (int item = tid; item < BM * (BK / 16); item += Cfg::kThreads) {
            const int row = item / (BK / 16);
            const int chunk = item - row * (BK / 16);
            const int grow = m0 + row;
            const bool valid = grow < m;
            cp_async_cg(&Cr[row * BK + chunk * 16], &codes[((int64_t) (valid ? grow : 0) * kg + g0) * 32 + chunk * 16],
                        valid ? 16 : 0);
        }
        if ((kt % SCALE_CACHE_TILES) == 0) {
            for (int row = tid; row < BM; row += Cfg::kThreads) {
                const int grow = m0 + row;
                const bool valid = grow < m;
                cp_async_cg(&Sr[row * Cfg::kScaleCacheBytes], &scales[((int64_t) (valid ? grow : 0) * kg + g0) * 2],
                            valid ? 16 : 0);
            }
        }
    };

    auto dequant_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        constexpr int kChunksPerRow = BK / 8;
        const int scale_tile_offset = (kt % SCALE_CACHE_TILES) * GROUPS * 2;
        for (int item = tid; item < BM * kChunksPerRow; item += Cfg::kThreads) {
            const int row = item / kChunksPerRow;
            const int chunk = item - row * kChunksPerRow;
            const int col = chunk * 8;
            const int gg = col >> 5;
            const float scale = __half2float(
                __ushort_as_half(*reinterpret_cast<const uint16_t*>(&Sr[row * Cfg::kScaleCacheBytes + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * BK + col]);
            union alignas(16) {
                uint4 raw;
                __nv_bfloat162 pair[4];
            } decoded;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0 = (int) (int8_t) (word & 0xffu);
                const int q1 = (int) (int8_t) ((word >> 8) & 0xffu);
                decoded.pair[pair] = __floats2bfloat162_rn((float) q0 * scale, (float) q1 * scale);
            }
            *reinterpret_cast<uint4*>(&As[row * BK + swizzle_xor_64(row, col)]) = decoded.raw;
        }
    };

    const int nkt = k / BK;
    // (a programmatic dependent: the first weights stage before the wait, the activations after it)
    stage_w(0);
    pdl_wait();
    stage_x(0, 0);
    cp_commit();

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt % Cfg::kStages;
        cp_wait_all();
        __syncthreads();
        dequant_w(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            if constexpr (Cfg::kActivationStages == Cfg::kStages) stage_x(next % Cfg::kStages, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][MT][4];
        unsigned bf[2][NT][2];
        auto load_fragments = [&](int slot, int ks) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int ar = wm * WM + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2], af[slot][mi][3],
                            smem_addr(&As[ar * BK + swizzle_xor_64(ar, ac)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin;
                const int bc = ks * 16 + b_koff;
                ldmatrix_x2(bf[slot][ni][0], bf[slot][ni][1],
                            smem_addr(&Bs[Cfg::kActivationStages == 1 ? 0 : stage][br * BK + swizzle_xor_64(br, bc)]));
            }
        };

        load_fragments(0, 0);
#pragma unroll
        for (int ks = 0; ks < KSUB; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < KSUB) load_fragments(slot ^ 1, ks + 1);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) mma_bf16(acc[mi][ni], af[slot][mi], bf[slot][ni][0], bf[slot][ni][1]);
        }

        if constexpr (Cfg::kActivationStages == 1) {
            if (next < nkt) {
                __syncthreads();
                stage_x(0, next);
                cp_commit();
            }
        }
    }

    const auto store = [&](int row, int token, float value) {
        if (row < m && token < n) y[(int64_t) token * ld_y + row] = value;
    };
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int c0 = n0 + wn * WN + ni * 8 + 2 * lid;
            const float* a = acc[mi][ni];
            store(r0, c0, a[0]);
            store(r0, c0 + 1, a[1]);
            store(r0 + 8, c0, a[2]);
            store(r0 + 8, c0 + 1, a[3]);
        }
    }
}

struct Args {
    const Seg* segs;
    int nseg, k, n;
    const uint16_t* x;
    cudaStream_t s;
};

template <class Cfg>
void launch(const Args& a) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(q8_a16_mma_kernel<Cfg>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSharedBytes);
        attr = true;
    }
    Segs sg{};
    int tiles = 0;
    for (int i = 0; i < a.nseg; ++i) {
        sg.s[i] = a.segs[i];
        sg.tile0[i] = tiles;
        tiles += (int) ((a.segs[i].rows + Cfg::kBlockRows - 1) / Cfg::kBlockRows);
    }
    sg.n = a.nseg;
    const dim3 grid((unsigned) tiles, (unsigned) ((a.n + Cfg::kBlockTokens - 1) / Cfg::kBlockTokens));
    launch_pdl(q8_a16_mma_kernel<Cfg>, grid, dim3(Cfg::kThreads), (size_t) Cfg::kSharedBytes, a.s,
               reinterpret_cast<const __nv_bfloat16*>(a.x), sg, a.k, a.n);
}

using R32T64 = Schedule<32, 64, 64, 32, 16, 2, 3>;
using R32T80 = Schedule<32, 80, 64, 32, 16, 2, 3>;
using R32T96 = Schedule<32, 96, 64, 32, 16, 2, 2>;
using R32T128 = Schedule<32, 128, 64, 32, 16, 2, 2>;
using R64T64 = Schedule<64, 64, 64, 64, 16, 2, 2>;
using R64T96 = Schedule<64, 96, 64, 64, 16, 2, 2>;
using R64T128 = Schedule<64, 128, 64, 64, 16, 2, 2>;
using R128T64 = Schedule<128, 64, 64, 64, 16, 2, 2>;
using R128T80 = Schedule<128, 80, 64, 64, 16, 2, 2>;
using R64x32T64K128A1 = Schedule<64, 64, 128, 32, 16, 1, 2>;


// ---- a few tokens: ninfer's q8_a16_sliced_k_mma (q8_a16_sliced_k_mma.cuh, whole weight tiles). A CTA owns 16 rows; its
// KW warps each take a 64-wide slice of the K group (KW * 64), the codes widen to BF16 in registers, and the CTA sums the
// warps' FP32 partials once at the end. Two stages where they fit a CTA's shared memory: the next K group's codes,
// scales and activations load while this one's products run (the same arithmetic in the same order as one stage).
template <int Cap, int KW, int MinBlocks, bool SharedScales>
struct Sliced {
    static constexpr int kCap = Cap, kKWarps = KW, kThreads = KW * 32, kWarpK = 64, kBlockK = KW * 64, kRows = 16;
    static constexpr int kRowsPerLoaderWarp = KW > kRows ? 1 : kRows / KW;
    static constexpr int kScaleBytesPerRow = kBlockK / 16;
    static constexpr int kStageBytes = kRows * kBlockK + KW * Cap * kWarpK * 2 + kRows * kScaleBytesPerRow;
    static constexpr int kStages = 2 * kStageBytes <= 99 * 1024 ? 2 : 1;
};

template <class S>
struct SlicedStorage {
    union alignas(16) {
        struct {
            uint8_t codes[S::kStages][S::kRows][S::kBlockK];
            __nv_bfloat16 activations[S::kStages][S::kKWarps][S::kCap * S::kWarpK];
            uint8_t scales[S::kStages][S::kRows][S::kScaleBytesPerRow];
        } staging;
        float partial[S::kKWarps * (S::kCap / 8) * 32 * 4];
    };
};

__device__ __forceinline__ void cp_async_ca16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ unsigned i8x2_bf16x2(unsigned w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn((float) (int8_t) (w & 0xffu), (float) (int8_t) ((w >> 8) & 0xffu));
    return *reinterpret_cast<const unsigned*>(&p);
}

template <class S, bool SharedScales>
__global__ __launch_bounds__(S::kThreads) void q8_sliced_kernel(const __nv_bfloat16* __restrict__ x, const Segs segs, int k,
                                                                int n) {
    constexpr int kTileK = S::kWarpK, kWarps = S::kKWarps, kRowsPerCta = S::kRows, kGroupK = S::kBlockK, kTileCols = S::kCap;
    constexpr int kNt = kTileCols / 8;
    int seg = 0;
    while (seg + 1 < segs.n && (int) blockIdx.x >= segs.tile0[seg + 1]) ++seg;
    const uint8_t* __restrict__ codes = segs.s[seg].codes;
    const uint8_t* __restrict__ scales = segs.s[seg].scales;
    float* __restrict__ y = segs.s[seg].y;
    const int64_t ld_y = segs.s[seg].ld_y;
    const int cta_row0 = ((int) blockIdx.x - segs.tile0[seg]) * kRowsPerCta;
    const int column_offset = (int) blockIdx.y * kTileCols;
    const int live_columns = min(kTileCols, n - column_offset);
    const int kGroups = k / kGroupK;

    extern __shared__ __align__(16) unsigned char sliced_smem[];
    auto& shared = *reinterpret_cast<SlicedStorage<S>*>(sliced_smem);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;

    const auto stage_x = [&](int slot, int group_k0) {
        auto& b_shared = shared.staging.activations;
        const int items = kTileCols * (kTileK / 8);
        for (int item = lane; item < items; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8 = item - col * (kTileK / 8);
            const int kk = group_k0 + warp * kTileK + k8 * 8;
            const int src_col = col < live_columns ? col : 0;
            cp_async_ca16(&b_shared[slot][warp][col * kTileK + swizzle_xor_64(col, k8 * 8)],
                          &x[(int64_t) (column_offset + src_col) * k + kk], col < live_columns ? 16 : 0);
        }
    };
    const auto stage_codes = [&](int slot, int group_k0) {
        constexpr int loader_warps = kWarps > kRowsPerCta ? kWarps / kRowsPerCta : 1;
#pragma unroll
        for (int row_item = 0; row_item < S::kRowsPerLoaderWarp; ++row_item) {
            const int row = (warp / loader_warps) * S::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane + (warp % loader_warps) * 32; chunk < kGroupK / 16; chunk += loader_warps * 32)
                cp_async_cg(&shared.staging.codes[slot][row][(chunk ^ (row & 7)) * 16],
                            codes + (int64_t) (cta_row0 + row) * k + group_k0 + chunk * 16, 16);
        }
        if constexpr (SharedScales) {
            constexpr int chunk_bytes = S::kScaleBytesPerRow >= 16 ? 16 : 8;
            constexpr int chunks = S::kScaleBytesPerRow / chunk_bytes;
            for (int item = tid; item < kRowsPerCta * chunks; item += kWarps * 32) {
                const int row = item / chunks, chunk = item % chunks;
                const int group = group_k0 / 32 + chunk * (chunk_bytes / 2);
                const uint8_t* src = scales + (int64_t) (cta_row0 + row) * (k / 16) + group * 2;
                uint8_t* dst = &shared.staging.scales[slot][row][chunk * chunk_bytes];
                if constexpr (chunk_bytes == 16)
                    cp_async_cg(dst, src, 16);
                else
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
            }
        }
    };

    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3, warp_koff = warp * kTileK;
    float acc[kNt][4];
#pragma unroll
    for (int ni = 0; ni < kNt; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    stage_codes(0, 0);
    pdl_wait();
    stage_x(0, 0);
    cp_commit();
#pragma unroll 1
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int group_k0 = group_index * kGroupK;
        const int slot = S::kStages == 2 ? group_index & 1 : 0;
        if (S::kStages == 2 && group_index + 1 < kGroups) {   // the next group into the other slot, then this one's wait
            stage_codes(slot ^ 1, group_k0 + kGroupK);
            stage_x(slot ^ 1, group_k0 + kGroupK);
            cp_commit();
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            cp_wait_all();
        }
        __syncthreads();
        unsigned lane_scale_pair = 0;
        if (lid < 2) {
            if constexpr (SharedScales)
                lane_scale_pair = *reinterpret_cast<const unsigned*>(&shared.staging.scales[slot][gid + lid * 8][warp_koff / 16]);
            else
                lane_scale_pair = __ldg(reinterpret_cast<const unsigned*>(scales + (int64_t) (cta_row0 + gid + lid * 8) * (k / 16) +
                                                                         (group_k0 + warp_koff) / 16));
        }
        const unsigned top_scale_pair = __shfl_sync(0xffffffffu, lane_scale_pair, lane & ~3);
        const unsigned bot_scale_pair = __shfl_sync(0xffffffffu, lane_scale_pair, (lane & ~3) + 1);
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            float group_acc[kNt][4];
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) group_acc[ni][0] = group_acc[ni][1] = group_acc[ni][2] = group_acc[ni][3] = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks = group * 2 + ki;
                const int code_col = ks * 16 + lid * 2;
                const auto load_code_pair = [&](int code_row, int col) {
                    const int chunk = (warp_koff + col) >> 4;
                    const int offset = (chunk ^ (code_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const unsigned short*>(&shared.staging.codes[slot][code_row][offset]);
                };
                const unsigned af[4] = {i8x2_bf16x2(load_code_pair(gid, code_col)), i8x2_bf16x2(load_code_pair(gid + 8, code_col)),
                                        i8x2_bf16x2(load_code_pair(gid, code_col + 8)),
                                        i8x2_bf16x2(load_code_pair(gid + 8, code_col + 8))};
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    unsigned bf0, bf1;
                    const int br = ni * 8 + b_rin;
                    ldmatrix_x2(bf0, bf1, smem_addr(&shared.staging.activations[slot][warp][br * kTileK + swizzle_xor_64(br, ks * 16 + b_koff)]));
                    mma_bf16(group_acc[ni], af, bf0, bf1);
                }
            }
            const float top_scale = __half2float(__ushort_as_half((unsigned short) (group == 0 ? top_scale_pair & 0xffffu : top_scale_pair >> 16)));
            const float bot_scale = __half2float(__ushort_as_half((unsigned short) (group == 0 ? bot_scale_pair & 0xffffu : bot_scale_pair >> 16)));
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                acc[ni][0] = fmaf(group_acc[ni][0], top_scale, acc[ni][0]);
                acc[ni][1] = fmaf(group_acc[ni][1], top_scale, acc[ni][1]);
                acc[ni][2] = fmaf(group_acc[ni][2], bot_scale, acc[ni][2]);
                acc[ni][3] = fmaf(group_acc[ni][3], bot_scale, acc[ni][3]);
            }
        }
        __syncthreads();   // the slot is free for the group after next
        if (S::kStages == 1 && group_index + 1 < kGroups) {
            stage_codes(0, group_k0 + kGroupK);
            stage_x(0, group_k0 + kGroupK);
            cp_commit();
        }
    }
    __syncthreads();
    float* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni)
            *reinterpret_cast<float4*>(partial + ((warp * kNt + ni) * 32 + lane) * 4) = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
    }
    __syncthreads();
    if ((warp & 1) == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            const float4 partner = *reinterpret_cast<const float4*>(partial + (((warp + 1) * kNt + ni) * 32 + lane) * 4);
            acc[ni][0] += partner.x;
            acc[ni][1] += partner.y;
            acc[ni][2] += partner.z;
            acc[ni][3] += partner.w;
            if (warp != 0)
                *reinterpret_cast<float4*>(partial + ((warp * kNt + ni) * 32 + lane) * 4) = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            float4 sum = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 v = *reinterpret_cast<const float4*>(partial + ((split * kNt + ni) * 32 + lane) * 4);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            const int col0 = ni * 8 + 2 * lid;
            const int r0 = cta_row0 + gid;
            if (col0 < live_columns) {
                y[(int64_t) (column_offset + col0) * ld_y + r0] = sum.x;
                y[(int64_t) (column_offset + col0) * ld_y + r0 + 8] = sum.z;
            }
            if (col0 + 1 < live_columns) {
                y[(int64_t) (column_offset + col0 + 1) * ld_y + r0] = sum.y;
                y[(int64_t) (column_offset + col0 + 1) * ld_y + r0 + 8] = sum.w;
            }
        }
    }
}

template <int Cap, int KW, int MinBlocks, bool SharedScales>
void launch_sliced(const Args& a) {
    using S = Sliced<Cap, KW, MinBlocks, SharedScales>;
    Segs sg{};
    int tiles = 0;
    for (int i = 0; i < a.nseg; ++i) {
        sg.s[i] = a.segs[i];
        sg.tile0[i] = tiles;
        tiles += a.segs[i].rows / S::kRows;
    }
    sg.n = a.nseg;
    constexpr int smem = (int) sizeof(SlicedStorage<S>);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(q8_sliced_kernel<S, SharedScales>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    const dim3 grid((unsigned) tiles, (unsigned) ((a.n + Cap - 1) / Cap));
    launch_pdl(q8_sliced_kernel<S, SharedScales>, grid, dim3(S::kThreads), (size_t) smem, a.s,
               reinterpret_cast<const __nv_bfloat16*>(a.x), sg, a.k, a.n);
}

// ninfer's tables for few tokens (Sliced<capacity, k warps, min blocks, staged scales>)
bool whole_tiles(const Args& a) {
    for (int i = 0; i < a.nseg; ++i)
        if (a.segs[i].rows % 16 != 0) return false;
    return true;
}
// linear_split/q8/shapes/n2560_k2048.cu
bool split_small(const Args& a) {
    if (!whole_tiles(a)) return false;
    const int t = a.n;
    if (t <= 4) return launch_sliced<8, 8, 5, false>(a), true;
    if (t <= 8) return launch_sliced<8, 8, 5, true>(a), true;
    if (t <= 16) return launch_sliced<16, 8, 4, true>(a), true;
    if (t <= 32) return launch_sliced<32, 8, 2, true>(a), true;
    return false;
}
// linear_split/q8/shapes/n12288_k2048.cu (gate and up)
bool swiglu_small(const Args& a) {
    if (!whole_tiles(a)) return false;
    const int t = a.n;
    if (t <= 4) return launch_sliced<8, 8, 5, false>(a), true;
    if (t <= 8) return launch_sliced<8, 8, 5, true>(a), true;
    if (t <= 16) return launch_sliced<16, 8, 4, true>(a), true;
    if (t <= 24) return launch_sliced<24, 8, 3, true>(a), true;
    if (t <= 32) return launch_sliced<32, 8, 2, true>(a), true;
    return false;
}
// linear_add/q8/shapes/n2048_k4096.cu (o) and n2048_k6144.cu (down)
bool add_small(const Args& a) {
    if (!whole_tiles(a)) return false;
    const int t = a.n;
    if (a.k == 6144) {
        if (t <= 4) return launch_sliced<8, 8, 2, false>(a), true;
        if (t <= 8) return launch_sliced<8, 8, 2, true>(a), true;
        if (t <= 16) return launch_sliced<16, 8, 2, true>(a), true;
        if (t <= 24) return launch_sliced<24, 8, 2, true>(a), true;
        if (t <= 32) return launch_sliced<32, 8, 2, true>(a), true;
        if (t <= 40) return launch_sliced<40, 4, 3, true>(a), true;
        if (t <= 48) return launch_sliced<48, 4, 3, true>(a), true;
        return false;
    }
    if (t <= 4) return launch_sliced<8, 16, 1, false>(a), true;
    if (t <= 8) return launch_sliced<8, 16, 1, true>(a), true;
    if (t <= 12) return launch_sliced<16, 16, 1, true>(a), true;
    if (t <= 16) return launch_sliced<16, 8, 2, true>(a), true;
    if (t <= 24) return launch_sliced<24, 8, 2, true>(a), true;
    if (t <= 32) return launch_sliced<32, 8, 2, true>(a), true;
    if (t <= 40) return launch_sliced<40, 8, 2, true>(a), true;
    if (t <= 48) return launch_sliced<48, 8, 2, true>(a), true;
    return false;
}
// linear_projection/q8/shapes/n2048_k10240.cu (the taps' fc)
bool fc_small(const Args& a) {
    if (!whole_tiles(a)) return false;
    const int t = a.n;
    if (t <= 4) return launch_sliced<8, 8, 2, false>(a), true;
    if (t <= 8) return launch_sliced<8, 8, 2, true>(a), true;
    if (t <= 16) return launch_sliced<16, 8, 2, true>(a), true;
    if (t <= 24) return launch_sliced<24, 8, 2, true>(a), true;
    if (t <= 32) return launch_sliced<32, 4, 2, true>(a), true;
    if (t <= 40) return launch_sliced<40, 4, 2, true>(a), true;
    if (t <= 48) return launch_sliced<48, 4, 2, true>(a), true;
    return false;
}

// linear_split/q8/shapes/n6144_k2048.cu above 96 tokens
void split(const Args& a) {
    const int t = a.n;
    if (t <= 192) return launch<R32T64>(a);
    if (t <= 288) return launch<R64T96>(a);
    if (t <= 320) return launch<R64T64>(a);
    if (t <= 384) return launch<R64T128>(a);
    if (t <= 448) return launch<R128T64>(a);
    if (t <= 560) return launch<R128T80>(a);
    launch<R64T128>(a);
}

// linear_swiglu/q8/shapes/n12288_k2048.cu above 48 tokens
void swiglu(const Args& a) {
    const int t = a.n;
    if (t <= 64) return launch<R32T64>(a);
    if (t <= 80) return launch<R32T80>(a);
    if (t <= 96) return launch<R32T96>(a);
    if (t <= 128) return launch<R64T64>(a);
    if (t <= 192) return launch<R32T64>(a);
    if (t <= 240) return launch<R128T80>(a);
    if (t <= 255) return launch<R32T128>(a);
    if (t <= 256) return launch<R64T128>(a);
    if (t <= 264) return launch<R64T64>(a);
    if (t <= 288) return launch<R64T96>(a);
    if (t <= 320) return launch<R64T64>(a);
    if (t <= 384) return launch<R64T128>(a);
    if (t <= 448) return launch<R128T64>(a);
    if (t <= 512) return launch<R64T128>(a);
    if (t <= 560) return launch<R128T80>(a);
    launch<R64T128>(a);
}

}  // namespace

bool takes(Table t, int64_t K, int T) {
    if (K % 256 != 0 || K > (1 << 20) || T < 1) return false;
    const bool sliced = K % 1024 == 0;   // whole K groups of the widest sliced tile
    switch (t) {
    case Table::Split: return (sliced && T <= 32) || T > 96;
    case Table::SwiGLU: return (sliced && T <= 32) || T > 48;
    case Table::Projection: return (sliced && T <= 48) || T > 88;
    case Table::Fc: return sliced || T > 48;
    }
    return false;
}

namespace {
void dispatch(Table t, const Args& a) {
    switch (t) {
    case Table::Split: if (!split_small(a)) split(a); break;
    case Table::SwiGLU: if (!swiglu_small(a)) swiglu(a); break;
    case Table::Projection: if (!add_small(a)) launch<R64x32T64K128A1>(a); break;
    case Table::Fc:
        if (!fc_small(a)) {
            if (a.n <= 256) launch<R32T64>(a);
            else launch<R64T128>(a);
        }
        break;
    }
}
}  // namespace

void run(Table t, const Seg* segs, int n, int64_t K, const uint16_t* x, int T, void* stream) {
    dispatch(t, Args{segs, n, (int) K, T, x, (cudaStream_t) stream});
}

}  // namespace basalt::kernels::q8mma
