// src/kernels/cuda/head_topk.cu - see include/basalt/kernels/head_topk.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/topk/fp8/kernel/mma.cuh
// (fp8_mma_linear_topk_kernel and its schedules), src/ops/linear/topk/merge.cu, src/ops/linear/topk/workspace.h and the
// score/id order keys of src/ops/common/cuda/reduce.cuh. The head here is the pack's int8 rows with FP32 row scales in
// place of FP8 rows with BF16 scales: a code widens to BF16 exactly.
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kRowsPerProducer = 64;
constexpr int kMergeFanIn = 32;
constexpr int kMaxChunk = 128;
constexpr int kMergeThreads = 256, kMergeItems = 2;

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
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
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// larger scores win, ties prefer lower ids; key 0 is below every score/id pair
struct Greater {
    __device__ __forceinline__ bool operator()(uint64_t l, uint64_t r) const { return l > r; }
};
__device__ __forceinline__ uint32_t ordered_score_bits(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ uint64_t order_key(float v, int32_t id) {
    return ((uint64_t) ordered_score_bits(v) << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}
__device__ __forceinline__ float score_of(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0 ? (o ^ 0x80000000u) : ~o);
}
__device__ __forceinline__ int32_t id_of(uint64_t key) { return key == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) key); }

// two int8 codes as a BF16 pair (exact)
__device__ __forceinline__ unsigned i8x2_to_bf16x2(unsigned w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn((float) (int8_t) (w & 0xffu), (float) (int8_t) ((w >> 8) & 0xffu));
    return *reinterpret_cast<const unsigned*>(&p);
}

struct Map {   // a chunk's column c -> its source row
    int first, block, per;
    __device__ __forceinline__ int row(int c) const {
        const int g = first + c;
        return (g / per) * block + (block - per) + g % per;
    }
};

// a list's entry is the head row of its position (a negative one: no row); without a list the position is the row
__device__ __forceinline__ int head_row(const int32_t* __restrict__ ids, int position) { return ids != nullptr ? ids[position] : position; }

using WarpSort = cub::WarpMergeSort<uint64_t, 2, 32>;

template <int TileColumns, int kBlockK>
struct Schedule {
    static constexpr int kColumnWarps = TileColumns == 120 ? 3 : TileColumns <= 48 ? TileColumns / 8 : 2;
    static constexpr int kWarps = 4 * kColumnWarps;
    static constexpr int kThreads = kWarps * 32;
};

template <int TileColumns, int kBlockK>
struct alignas(16) Mainloop {
    __nv_bfloat16 weights[kRowsPerProducer][kBlockK];
    __nv_bfloat16 activations[TileColumns][kBlockK];
    uint8_t codes[kRowsPerProducer][kBlockK];
};
template <int TileColumns, int kBlockK>
struct Reduction {
    float scores[TileColumns][kRowsPerProducer];
    typename WarpSort::TempStorage sort[Schedule<TileColumns, kBlockK>::kWarps];
};
template <int TileColumns, int kBlockK>
union alignas(16) Storage {
    Mainloop<TileColumns, kBlockK> mainloop;
    Reduction<TileColumns, kBlockK> reduction;
};

template <int TileColumns, int kBlockK>
__global__ __launch_bounds__(Schedule<TileColumns, kBlockK>::kThreads, 2) void topk_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden, Map map, const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ row_scales, const int32_t* __restrict__ row_ids, int valid_rows,
    uint64_t* __restrict__ partial_keys, int producer_groups, int columns) {
    constexpr int kKTiles = kHidden / kBlockK;
    constexpr int kBlockRows = kRowsPerProducer;
    constexpr int kSortItems = 2;
    constexpr int kWarps = Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads = Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps = Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kWarpColumns = TileColumns / kColumnWarps;
    constexpr int kTokenMmas = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128 && kHidden % kBlockK == 0);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<Storage<TileColumns, kBlockK>*>(shared_bytes);
    const int producer = (int) blockIdx.x;
    const int column_begin = (int) blockIdx.y * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    auto& mainloop = reusable.mainloop;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3;
    const int b_row = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    const int row_begin = producer * kBlockRows;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kItems = TileColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column = item / (kBlockK / 8);
                const int k8 = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_xor_64(column, k8 * 8)];
                if (column < live_columns)
                    cp_async_ca(destination, hidden + (int64_t) map.row(column_begin + column) * kHidden + k_begin + k8 * 8, 16);
                else
                    cp_async_ca(destination, hidden + k_begin + k8 * 8, 0);
            }
        };
        // a K tile's plane bytes (i8p.cuh): a 128-value tile is its own 128 bytes; a 64-value half takes its nibble bytes,
        // then its bits 6..7, then its bits 0..1, the same arrangement at half the width
        const auto stage_codes = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk = item - local_row * (kBlockK / 16);
                const int row = max(head_row(row_ids, min(row_begin + local_row, valid_rows - 1)), 0);
                int offset = k_begin + chunk * 16;
                if constexpr (kBlockK == 64) {
                    const int tile = k_begin & ~127, half = (k_begin >> 6) & 1;
                    offset = tile + (chunk < 2 ? 32 * half + 16 * chunk : chunk == 2 ? 64 + 16 * half : 96 + 16 * half);
                }
                cp_async_cg(&mainloop.codes[local_row][chunk * 16], weight_codes + (int64_t) row * kHidden + offset);
            }
        };
        const auto decode_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row = item / kChunksPerRow;
                const int chunk = item - row * kChunksPerRow;
                const int col = chunk * 8;
                // values col..col+7: quarter p of block j of the staged span (nibbles, then bits 6..7 and 0..1 a quarter
                // and three quarters in)
                const int j = col >> 5, p = (col >> 3) & 3;
                const uint32_t nib = *reinterpret_cast<const uint32_t*>(&mainloop.codes[row][16 * j + 4 * p]);
                const uint32_t top = *reinterpret_cast<const uint32_t*>(&mainloop.codes[row][kBlockK / 2 + 8 * j + 4 * (p >> 1)]);
                const uint32_t low = *reinterpret_cast<const uint32_t*>(&mainloop.codes[row][3 * kBlockK / 4 + 8 * j + 4 * (p >> 1)]);
                int v0, v1;
                q80p::codes(nib, top, low, p, v0, v1);
                const uint2 packed = make_uint2((uint32_t) v0, (uint32_t) v1);
                uint4 decoded;
                decoded.x = i8x2_to_bf16x2(packed.x & 0xffffu);
                decoded.y = i8x2_to_bf16x2(packed.x >> 16);
                decoded.z = i8x2_to_bf16x2(packed.y & 0xffffu);
                decoded.w = i8x2_to_bf16x2(packed.y >> 16);
                *reinterpret_cast<uint4*>(&mainloop.weights[row][swizzle_xor_64(row, col)]) = decoded;
            }
        };

        stage_activation(0);
        stage_codes(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait_all();
            __syncthreads();
            decode_codes();
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_codes(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4], unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(&mainloop.weights[weight_row][swizzle_xor_64(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_xor_64(activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    mma_bf16(accumulators[token_mma], a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0], b_fragments[slot][token_mma][1]);
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        const int head0 = row_begin + local_row0 < valid_rows ? head_row(row_ids, row_begin + local_row0) : -1;
        const int head1 = row_begin + local_row1 < valid_rows ? head_row(row_ids, row_begin + local_row1) : -1;
        const float scale0 = head0 >= 0 ? row_scales[head0] : 0.0f;
        const float scale1 = head1 >= 0 ? row_scales[head1] : 0.0f;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            scores[column0][local_row0] = accumulators[token_mma][0] * scale0;
            scores[column0][local_row1] = accumulators[token_mma][2] * scale1;
            scores[column0 + 1][local_row0] = accumulators[token_mma][1] * scale0;
            scores[column0 + 1][local_row1] = accumulators[token_mma][3] * scale1;
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row = row_begin + local_row;
            const int head = row < valid_rows ? head_row(row_ids, row) : -1;
            if (head >= 0) keys[item] = order_key(reusable.reduction.scores[column][local_row], head);
        }
        WarpSort(reusable.reduction.sort[reducer_warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kTop)
                partial_keys[((int64_t) (column_begin + column) * producer_groups + producer) * kTop + rank] = keys[item];
        }
    }
}

using MergeSort = cub::BlockMergeSort<uint64_t, kMergeThreads, kMergeItems>;

__global__ __launch_bounds__(kMergeThreads, 2) void reduce_kernel(const uint64_t* __restrict__ input_keys,
                                                                   uint64_t* __restrict__ output_keys, int input_groups,
                                                                   int output_groups) {
    const int output_group = (int) blockIdx.x;
    const int column = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    __shared__ typename MergeSort::TempStorage sort_storage;
    uint64_t keys[kMergeItems];
    pdl_wait();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int p = tid * kMergeItems + item;
        const int local_partial = p / kTop;
        const int rank = p - local_partial * kTop;
        const int input_group = output_group * kMergeFanIn + local_partial;
        keys[item] = input_group < input_groups ? input_keys[((int64_t) column * input_groups + input_group) * kTop + rank] : 0;
    }
    MergeSort(sort_storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = tid * kMergeItems + item;
        if (rank < kTop) output_keys[((int64_t) column * output_groups + output_group) * kTop + rank] = keys[item];
    }
}

__global__ __launch_bounds__(kMergeThreads, 2) void final_merge_kernel(const uint64_t* input, int input_groups, Map map,
                                                                       float* out, int stride) {
    __shared__ typename MergeSort::TempStorage storage;
    const int column = (int) blockIdx.x;
    uint64_t keys[kMergeItems];
    pdl_wait();
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        keys[item] = rank < input_groups * kTop ? input[(int64_t) column * input_groups * kTop + rank] : 0;
    }
    MergeSort(storage).Sort(keys, Greater{});
    float* o = out + (int64_t) map.row(column) * stride;
    if (threadIdx.x == 0) o[0] = o[1] = 0.0f;
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        if (rank < kTop) {
            const int32_t id = id_of(keys[item]);
            o[2 + 2 * rank] = __int_as_float(id);
            o[3 + 2 * rank] = score_of(keys[item]);
        }
    }
}


// ---- a few columns: ninfer's fp8_grouped_ksplit_topk_kernel (fp8/kernel/sliced.cuh) over the int8 rows. A producer owns
// 128 rows, 32 at a time (two 16-row MMA tiles a warp, so a staged K group of the window's activations serves 32 rows);
// its 8 warps split K (64 each of a 512-wide group), the CTA sums their partials, and each column keeps its best 16
// across the producer's rows. Bounded for three blocks an SM (at most 80 registers): a drafter's head runs beside the
// async commit's one-warp blocks, and two producers at more registers no longer fit an SM quarter beside such a warp,
// so ~10% of the producers ran as a second wave.
constexpr int kSlicedRows = 128, kSlicedTileRows = 32, kSlicedWarps = 8, kSlicedTileK = 64;
constexpr int kSlicedBlockK = kSlicedWarps * kSlicedTileK;
using PairSort = cub::WarpMergeSort<uint64_t, 1, 32>;

template <int Capacity>
__global__ __launch_bounds__(kSlicedWarps * 32, 3) void topk_sliced_kernel(const __nv_bfloat16* __restrict__ hidden, Map map,
                                                                         const uint8_t* __restrict__ weight_codes,
                                                                         const float* __restrict__ row_scales,
                                                                         const int32_t* __restrict__ row_ids, int valid_rows,
                                                                         uint64_t* __restrict__ partial_keys, int producer_groups,
                                                                         int columns) {
    constexpr int kTileK = kSlicedTileK, kWarps = kSlicedWarps, kRows = kSlicedTileRows;
    constexpr int kBlockK = kSlicedBlockK, kGroups = kHidden / kBlockK, kTileCols = Capacity;
    constexpr int kTokenMmas = kTileCols / 8, kRowTiles = kSlicedRows / kRows, kRowsPerLoaderWarp = kRows / kWarps;
    constexpr int kM = kRows / 16;   // 16-row MMA tiles a row tile
    static_assert(kHidden % kBlockK == 0 && Capacity % 8 == 0);
    union SharedStorage {
        struct {
            uint8_t codes[kRows][kBlockK];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
        } staging;
        float partial[kWarps * kM * kTokenMmas * 32 * 4 + kRows * kTileCols];
    };
    struct TopK {
        uint64_t top_keys[Capacity][kTop];
        typename PairSort::TempStorage sort[kWarps];
    };
    __shared__ __align__(16) SharedStorage shared;
    __shared__ TopK topk;
    auto& code_shared = shared.staging.codes;
    auto& x_shared = shared.staging.activations;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_k_offset = ((lane >> 3) & 1) << 3, warp_k0 = warp * kTileK;
    for (int p = tid; p < Capacity * kTop; p += blockDim.x) topk.top_keys[p / kTop][p % kTop] = 0;
    const auto stage_codes = [&](int row_begin, int group_k0) {
#pragma unroll
        for (int row_item = 0; row_item < kRowsPerLoaderWarp; ++row_item) {
            const int local_row = warp * kRowsPerLoaderWarp + row_item;
            const int row = max(head_row(row_ids, row_begin + local_row), 0);
            for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (local_row & 7);
                cp_async_cg(&code_shared[local_row][swizzled_chunk * 16],
                            weight_codes + (int64_t) row * kHidden + group_k0 + chunk * 16);
            }
        }
    };
    __syncthreads();
    // the codes and row ids are the head's (constant): the first tile's are staged before the producer's rows land (PDL);
    // the wait comes before the loop, so no later tile's load can be scheduled above it
    stage_codes((int) blockIdx.x * kSlicedRows, 0);
    pdl_wait();

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin = (int) blockIdx.x * kSlicedRows + row_tile * kRows;
        const auto stage_activation = [&](int group_k0) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column = item / (kTileK / 8);
                const int k8 = item - column * (kTileK / 8);
                const int source = map.row(column < columns ? column : 0);
                cp_async_ca(&x_shared[warp][column * kTileK + swizzle_xor_64(column, k8 * 8)],
                            hidden + (int64_t) source * kHidden + group_k0 + warp * kTileK + k8 * 8, column < columns ? 16 : 0);
            }
        };
        // the staged group's planes (i8p.cuh: a 128-value tile keeps its 128 bytes) decoded in place into int8 codes: a
        // thread a 32-value block, the 16 threads of a row in one warp, a row's reads before its writes
        const auto decode_codes = [&]() {
            static_assert(kRows * (kBlockK / 32) % (kWarps * 32) == 0, "blocks a thread");
#pragma unroll
            for (int item = tid; item < kRows * (kBlockK / 32); item += kWarps * 32) {
            const int local_row = item / (kBlockK / 32), b = item % (kBlockK / 32), tile = b / 4, j = b % 4;
            const auto at = [&](int logical) {
                return &code_shared[local_row][(((logical >> 4) ^ (local_row & 7)) << 4) + (logical & 15)];
            };
            i8p::Block blk;
            blk.nib = *reinterpret_cast<const uint4*>(at(128 * tile + 16 * j));
            blk.top = *reinterpret_cast<const uint2*>(at(128 * tile + 64 + 8 * j));
            blk.low = *reinterpret_cast<const uint2*>(at(128 * tile + 96 + 8 * j));
            uint32_t q[8];
            i8p::codes(blk, q);
            __syncwarp();
            *reinterpret_cast<uint4*>(at(32 * b)) = make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(at(32 * b + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
            }
        };
        float accumulators[kM][kTokenMmas][4] = {};
        if (row_tile > 0) stage_codes(row_begin, 0);
        stage_activation(0);
        cp_commit();
        cp_wait_all();
        __syncthreads();
        decode_codes();
        __syncthreads();
#pragma unroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col = k_step * 16 + lid * 2;
                const auto load_pair = [&](int local_row, int col) {
                    const int chunk = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const uint16_t*>(&code_shared[local_row][offset]);
                };
#pragma unroll
                for (int m = 0; m < kM; ++m) {
                    const unsigned a0 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col));
                    const unsigned a1 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col));
                    const unsigned a2 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col + 8));
                    const unsigned a3 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col + 8));
#pragma unroll
                    for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                        unsigned b0, b1;
                        const int row = token_mma * 8 + b_row;
                        ldmatrix_x2(b0, b1, smem_addr(&x_shared[warp][row * kTileK + swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                        mma_bf16(accumulators[m][token_mma], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if (group_index + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (group_index + 1) * kBlockK;
                stage_codes(row_begin, next_k0);
                stage_activation(next_k0);
                cp_commit();
                cp_wait_all();
                __syncthreads();
                decode_codes();
                __syncthreads();
            }
        }
        __syncthreads();
        float* partial = shared.partial;
        const auto slot = [&](int w, int m, int token_mma) { return partial + (((w * kM + m) * kTokenMmas + token_mma) * 32 + lane) * 4; };
        float* scores = partial + kWarps * kM * kTokenMmas * 32 * 4;
        if ((warp & 1) != 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                        make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                    accumulators[m][token_mma][3]);
        }
        __syncthreads();
        if ((warp & 1) == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const float4 partner = *reinterpret_cast<const float4*>(slot(warp + 1, m, token_mma));
                    accumulators[m][token_mma][0] += partner.x;
                    accumulators[m][token_mma][1] += partner.y;
                    accumulators[m][token_mma][2] += partner.z;
                    accumulators[m][token_mma][3] += partner.w;
                    if (warp != 0)
                        *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                            make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                        accumulators[m][token_mma][3]);
                }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                const int top_row = head_row(row_ids, row_begin + 16 * m + gid), bot_row = head_row(row_ids, row_begin + 16 * m + gid + 8);
                const float top_scale = top_row >= 0 ? row_scales[top_row] : 0.0f;
                const float bot_scale = bot_row >= 0 ? row_scales[bot_row] : 0.0f;
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    float4 sum = make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1],
                                             accumulators[m][token_mma][2], accumulators[m][token_mma][3]);
#pragma unroll
                    for (int split = 2; split < kWarps; split += 2) {
                        const float4 value = *reinterpret_cast<const float4*>(slot(split, m, token_mma));
                        sum.x += value.x;
                        sum.y += value.y;
                        sum.z += value.z;
                        sum.w += value.w;
                    }
                    const int column0 = token_mma * 8 + 2 * lid, r0 = 16 * m + gid;
                    scores[r0 * kTileCols + column0] = sum.x * top_scale;
                    scores[(r0 + 8) * kTileCols + column0] = sum.z * bot_scale;
                    scores[r0 * kTileCols + column0 + 1] = sum.y * top_scale;
                    scores[(r0 + 8) * kTileCols + column0 + 1] = sum.w * bot_scale;
                }
            }
        }
        __syncthreads();
        for (int column = warp; column < columns; column += kWarps) {   // grouped_ksplit_topk_consume, 16 rows a round
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                uint64_t key[1] = {0};
                if (lane < kTop) {
                    const int row = row_begin + 16 * m + lane;
                    const int head = row < valid_rows ? head_row(row_ids, row) : -1;
                    if (head >= 0) key[0] = order_key(scores[(16 * m + lane) * kTileCols + column], head);
                } else {
                    key[0] = topk.top_keys[column][lane - kTop];
                }
                __syncwarp();
                PairSort(topk.sort[warp]).Sort(key, Greater{});
                if (lane < kTop) topk.top_keys[column][lane] = key[0];
                __syncwarp();
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < columns * kTop; p += blockDim.x) {   // grouped_ksplit_topk_publish
        const int column = p / kTop, rank = p - column * kTop;
        partial_keys[((int64_t) column * producer_groups + blockIdx.x) * kTop + rank] = topk.top_keys[column][rank];
    }
}

template <int Capacity>
void launch_sliced(const uint16_t* x, Map map, int columns, const uint8_t* codes, const float* scales, const int32_t* ids,
                   int rows, uint64_t* partial, int producers, cudaStream_t s) {
    launch_pdl(topk_sliced_kernel<Capacity>, dim3((unsigned) producers), dim3(kSlicedWarps * 32), 0, s,
               reinterpret_cast<const __nv_bfloat16*>(x), map, codes, scales, ids, rows,
               partial, producers, columns);
}

struct Groups {
    int producer, merge, secondary;
};
// ninfer's split: up to 24 columns on the sliced producers (128 rows each), more on the tensor-core tiles (64 rows)
constexpr int kSlicedMaxColumns = 24;
bool sliced(int64_t rows, int columns) { return columns <= kSlicedMaxColumns && rows % kSlicedRows == 0; }
Groups groups_for(int64_t rows, int columns) {
    Groups g;
    const int per = sliced(rows, columns) ? kSlicedRows : kRowsPerProducer;
    g.producer = (int) ((rows + per - 1) / per);
    g.merge = (g.producer + kMergeFanIn - 1) / kMergeFanIn;
    g.secondary = g.merge > kMergeFanIn ? (g.merge + kMergeFanIn - 1) / kMergeFanIn : 0;
    return g;
}

template <int TileColumns, int kBlockK>
void launch_mma(const uint16_t* x, Map map, int columns, const uint8_t* codes, const float* scales, const int32_t* ids,
                int rows, uint64_t* partial, int producers, cudaStream_t s) {
    constexpr int smem = (int) sizeof(Storage<TileColumns, kBlockK>);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(topk_mma_kernel<TileColumns, kBlockK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    const dim3 grid((unsigned) producers, (unsigned) ((columns + TileColumns - 1) / TileColumns));
    topk_mma_kernel<TileColumns, kBlockK><<<grid, Schedule<TileColumns, kBlockK>::kThreads, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), map, codes, scales, ids, rows, partial,
        producers, columns);
}

}  // namespace

size_t scratch_bytes(int64_t rows, int max_columns) {
    const Groups g = groups_for(rows, kSlicedMaxColumns + 1);   // the most producers (the 64-row tiles)
    const int c = max_columns < kMaxChunk ? max_columns : kMaxChunk;
    return ((size_t) g.producer + g.merge + g.secondary) * c * kTop * sizeof(uint64_t);
}

void run(const uint16_t* x, int columns, int block, int per, const uint8_t* planes, const float* row_scales,
         const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    for (int first = 0; first < columns; first += kMaxChunk) {
        const int n = columns - first < kMaxChunk ? columns - first : kMaxChunk;
        const Groups g = groups_for(rows, n);
        uint64_t* partial = static_cast<uint64_t*>(scratch);
        uint64_t* merged = partial + (size_t) g.producer * n * kTop;
        uint64_t* secondary = merged + (size_t) g.merge * n * kTop;
        const Map map{first, block, per};
        if (sliced(rows, n)) {
            if (n <= 8) launch_sliced<8>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
            else if (n <= 16) launch_sliced<16>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
            else launch_sliced<24>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        } else if (n <= 32) launch_mma<32, 128>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 64) launch_mma<64, 128>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 96) launch_mma<96, 64>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else if (n <= 112) launch_mma<112, 64>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        else launch_mma<128, 64>(x, map, n, planes, row_scales, row_ids, (int) rows, partial, g.producer, s);
        const uint64_t* final_input = partial;
        int final_groups = g.producer;
        if (g.producer > kMergeFanIn) {
            launch_pdl(reduce_kernel, dim3((unsigned) g.merge, (unsigned) n), dim3(kMergeThreads), 0, s, (const uint64_t*) partial,
                       merged, g.producer, g.merge);
            final_input = merged;
            final_groups = g.merge;
            if (g.secondary != 0) {
                launch_pdl(reduce_kernel, dim3((unsigned) g.secondary, (unsigned) n), dim3(kMergeThreads), 0, s,
                           (const uint64_t*) merged, secondary, g.merge, g.secondary);
                final_input = secondary;
                final_groups = g.secondary;
            }
        }
        launch_pdl(final_merge_kernel, dim3((unsigned) n), dim3(kMergeThreads), 0, s, final_input, final_groups, map, out, stride);
    }
}

}  // namespace basalt::kernels::head_topk
