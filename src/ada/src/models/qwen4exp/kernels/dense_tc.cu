// src/models/qwen4exp/kernels/dense_tc.cu - see include/xolotl/models/qwen4exp/kernels/dense_tc.hpp.
//
// A tile is 16 MT rows; its 512-value chunks (two super-blocks of each row) are one ring slot each.  Warp w of a
// tile takes m-tile (w / 4) % MT (16 rows) and half super-block w % 4 of every chunk (4 blocks of 32 values, whose
// weight words it loads once: Q6_K and Q5_K share their high bits, Q4_K / Q5_K pairs share their bytes).  One mma per
// block (two for Q6_K's 16-value scales; Q8_0's codes are the A operand as stored) gives the exact integer dots of 16 rows x 8 columns, and each lane adds its
// four (row, column) terms in a fixed order: blocks in ascending order within the half super-block, chunks in order.
// The four warps of an m-tile are then added in order.  The result does not depend on MT.  KS = 2: the chunk is 1024
// values and warp group w / (4 MT) takes its half; the groups' sums are added in order after their own.
//
// Persistent: block b takes tiles b, b + G, ...; their chunks stream through one ring of S slots (16-byte cp.async
// per thread, issued S - 1 chunks ahead across tile boundaries, the first ones before the grid dependency wait:
// weights are constant).  The q8_1 columns are read through L1.
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "dense_tc_dot.cuh"
#include "dense_tc_ring.cuh"
#include "dense_tc_pair.cuh"
#include "dense_tc_wide.cuh"

namespace xolotl::kernels {
namespace {

template<int TYPE, int S, int MT, int KS>
size_t smem_bytes() {
    return (size_t) S * 16 * MT * row_stride(KS * Fmt<TYPE>::SB) + (size_t) MT * KS * 4 * 16 * kMaxCols * 4 +
           (TYPE == 21 ? 2048 : 0);
}

// dense_tc_tile_block's shared memory at a row stride of rs
template<int TYPE>
constexpr int tile_smem_bytes(int rs) {
    return 128 + 8 * 16 * kMaxCols * 4 + (TYPE == 21 ? 2048 : 0) + 2 * 16 * rs;
}

int sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v;
    }();
    return n;
}

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
// The dynamic shared-memory opt-in of a launch family is applied once per device (a layer split launches these from
// several threads, one per card). A failed opt-in is fatal: the launch would otherwise fail later as invalid.
static int opt_in_device(const char* who) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        xolotl::log::error("xolotl", "%s: device %d out of range", who, dev);
        std::abort();
    }
    return dev;
}
static void opt_in_check(cudaError_t e, const char* who) {
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "%s: shared-memory opt-in failed: %s", who, cudaGetErrorString(e));
        std::abort();
    }
}

// The live configuration: DEC_DTC2 2 | 4 | 8 | 16 and DEC_PAIR 2 | 4 | 16 (see src/core/verify/).
constexpr int g_pair = 22;

template<int TYPE, int S, int MT, int KS>
void launch_s(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const size_t smem = smem_bytes<TYPE, S, MT, KS>();
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_kernel<TYPE, S, MT, KS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "dense_tc");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_kernel<TYPE, S, MT, KS>, MT * KS * 128, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 16 * MT - 1) / (16 * MT);
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_kernel<TYPE, S, MT, KS>, dim3((unsigned) grid), dim3(MT * KS * 128), smem, s,
               (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, ncols);
}

template<int TYPE>
void launch_tile(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int row_bytes = (n_in / 256) * Fmt<TYPE>::SB;
    const int rs = row_bytes;
    const int smem = tile_smem_bytes<TYPE>(rs);
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_tile");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_tile_kernel<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024), "dense_tc_tile");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_tile_kernel<TYPE>, 256, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_tile_kernel<TYPE>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, rs);
}

// the one-tile path takes the shape: a tile per SM of the planning card (core::plan_sms), so a later stage on a smaller
// card takes the main card's path (the two paths round differently)
template<int TYPE>
bool one_ok(const void* w, int n_in, int n_out) {
    return ((uintptr_t) w & 15) == 0 && (n_in / 256) * Fmt<TYPE>::SB % 16 == 0 &&
           (n_out + 15) / 16 <= xolotl::core::plan_sms() && one_smem_bytes<TYPE, 24>(n_in) <= 99 * 1024;
}

template<int TYPE, int NW>
void launch_one(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_one");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_one_kernel<TYPE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024), "dense_tc_one");
        attr[dev].store(true, std::memory_order_release);
    }
    // the tiles split by rows over the blocks the SMs hold at once: fewer bytes a block, so the copies land sooner.
    // Every part still runs the whole tile's mma and column loads, so parts past one wave only add a second wave.
    const int smem = one_smem_bytes<TYPE, NW>(n_in);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_one_kernel<TYPE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 15) / 16;
    int split = 1;
    // (a one-column window keeps a block a tile: the split's extra blocks only cost it)
    if (ncols > 1)
        while (split < 8 && ntiles * split * 2 <= occ * sm_count()) split *= 2;
    launch_pdl(dense_tc_one_kernel<TYPE, NW>, dim3((unsigned) (ntiles * split)), dim3(NW * 32), (size_t) smem, s,
               (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, ncols, split);
}

// The layout follows the shape alone (never the column count): where every 16-row tile has a block of its own and fits
// in shared memory, one bulk copy per row, issued before the grid dependency wait; else whole 16-row tiles where two
// fit in shared memory and the weights are 16-byte aligned; else 16-row tiles in 512-value chunks, and where those
// leave SMs idle, two warp groups per tile taking alternate 512-value halves of 1024.
template<int TYPE>
DenseTcLayout layout_of(const void* w, int n_in, int n_out) {
#if XOLOTL_CUDA_CC >= 90
    if (one_ok<TYPE>(w, n_in, n_out)) return DenseTcLayout::one;
    if (((uintptr_t) w & 15) == 0 && 2 * 16 * (n_in / 256) * Fmt<TYPE>::SB <= 90 * 1024) return DenseTcLayout::tile;
#else
    (void) w;
#endif
    return n_in % 1024 == 0 && (n_out + 15) / 16 < sm_count() ? DenseTcLayout::split2 : DenseTcLayout::split1;
}

template<int TYPE>
void launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    static_assert(tile_smem_bytes<TYPE>(90 * 1024 / 32) <= 99 * 1024, "two tiles (and the codebook) fit the opt-in");
    const DenseTcLayout l = layout_of<TYPE>(w, n_in, n_out);
    if (l == DenseTcLayout::one) launch_one<TYPE, 24>(w, x, y, n_in, n_out, ncols, s);
    else if (l == DenseTcLayout::tile) launch_tile<TYPE>(w, x, y, n_in, n_out, ncols, s);
    else if (l == DenseTcLayout::split2) launch_s<TYPE, 3, 1, 2>(w, x, y, n_in, n_out, ncols, s);
    else launch_s<TYPE, 3, 1, 1>(w, x, y, n_in, n_out, ncols, s);
}

// the wide int8-row launch (dense_tc_wide_nb_kernel) of one matrix (m1.n_out 0) or a pair; the tree as the shape takes
// it alone
template<int Q, int TREE, int NW>
void launch_wide_nb(PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s) {
    const int tb = 16 * (n_in + 16), pb = 0, nslot = 128 + 2 * tb <= 99 * 1024 ? 2 : 1;
    const int smem = 128 + pb + nslot * tb;
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_wide");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_wide_nb_kernel<Q, TREE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "dense_tc_wide");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_wide_nb_kernel<Q, TREE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (m0.n_out + 15) / 16 + (m1.n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_wide_nb_kernel<Q, TREE, NW>, dim3((unsigned) grid), dim3(NW * 32), (size_t) smem, s, m0, m1,
               (const uint8_t*) x, n_in, ncols, nslot);
}
template<int Q, int TREE, int NW>
void launch_wide(PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s) {
    const int tb = 16 * (n_in + 16), pb = NW * Q * 512, nslot = 2 * (128 + pb + tb + 1024) <= 100 * 1024 ? 1 : 128 + pb + 2 * tb <= 99 * 1024 ? 2 : 1;
    const int smem = 128 + pb + nslot * tb;
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_wide");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_wide_kernel<Q, TREE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "dense_tc_wide");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_wide_kernel<Q, TREE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (m0.n_out + 15) / 16 + (m1.n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_wide_kernel<Q, TREE, NW>, dim3((unsigned) grid), dim3(NW * 32), (size_t) smem, s, m0, m1,
               (const uint8_t*) x, n_in, ncols, nslot);
}
// whether two blocks (the partial sums' bytes pb, a weight tile) fit in a SM's shared memory: the narrower block then
// overlaps one block's barriers with the other's work
bool two_ctas(int pb, int n_in) { return 2 * (128 + pb + 16 * (n_in + 16) + 1024) <= 100 * 1024; }
// the int8-row form takes the wide launch past kMaxCols columns where its tile fits in shared memory
bool wide_ok(int type, const void* w, const void* x, int n_in) {
#if XOLOTL_CUDA_CC >= 90
    return type == kNativeI8Row && n_in % 512 == 0 && 128 + 24 * 1024 + 16 * (n_in + 16) <= 99 * 1024 && ((uintptr_t) w & 15) == 0 &&
           ((uintptr_t) x & 3) == 0;
#else
    (void) type; (void) w; (void) x; (void) n_in;
    return false;
#endif
}
// one matrix: the tree of the layout launch<kNativeI8Row> picks for the shape
void launch_wide_one(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const PairMat m0{(const uint8_t*) w, y, kNativeI8Row, n_out}, m1{(const uint8_t*) w, y, kNativeI8Row, 0};
    if (one_ok<kNativeI8Row>(w, n_in, n_out)) return launch_wide_nb<6, kWideOne, 4>(m0, m1, x, n_in, ncols, s);   // (24 roles a warp: no shared-memory exchange)
    if (2 * 16 * (n_in / 256) * Fmt<kNativeI8Row>::SB <= 90 * 1024) return two_ctas(2 * 8 * 512, n_in) ? launch_wide<2, kWideTile, 8>(m0, m1, x, n_in, ncols, s)
                                                         : launch_wide<2, kWideTile, 16>(m0, m1, x, n_in, ncols, s);
    const bool few = (n_out + 15) / 16 < sm_count();
    if (n_in % 1024 == 0 && few) return launch_wide<2, kWideS2, 16>(m0, m1, x, n_in, ncols, s);
    launch_wide<1, kWideS1, 16>(m0, m1, x, n_in, ncols, s);
}

#endif
}  // namespace
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

bool dense_tc_supported(int t, int n_in) noexcept {
    return n_in > 0 && n_in % 512 == 0 &&
           (t == 12 || t == 13 || t == 14 || t == 23 || t == 21 || t == 11 || t == 42 || t == 8 || t == kNativeI8Row);
}

bool dense_tc_supported(int t, int n_in, int n_out, const void* w) noexcept {
    if (w == nullptr || n_out < 1 || ((uintptr_t) w & 3) != 0) return false;
    return dense_tc_supported(t, n_in);
}

bool dense_tc_type_on(int t) noexcept {
    if (t == kNativeI8Row) return true;
    constexpr int m = 255;   // Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, Q3_K, Q2_0, Q8_0
    return (m & (t == 12 ? 1 : t == 13 ? 2 : t == 14 ? 4 : t == 23 ? 8 : t == 21 ? 16 : t == 11 ? 32 : t == 42 ? 64 : t == 8 ? 128 : 0)) != 0;
}

DenseTcLayout dense_tc_layout(int type, int n_in, int n_out, const void* w) noexcept {
    if (!dense_tc_supported(type, n_in, n_out, w) || !dense_tc_type_on(type)) return DenseTcLayout::none;
    switch (type) {
        case 12: return layout_of<12>(w, n_in, n_out);
        case 13: return layout_of<13>(w, n_in, n_out);
        case 14: return layout_of<14>(w, n_in, n_out);
        case 21: return layout_of<21>(w, n_in, n_out);
        case 11: return layout_of<11>(w, n_in, n_out);
        case 42: return layout_of<42>(w, n_in, n_out);
        case 8: return layout_of<8>(w, n_in, n_out);
        default: return layout_of<23>(w, n_in, n_out);
    }
}

static void dense_tc_tile(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!dense_tc_supported(type, n_in, n_out, w) || ncols < 1 || ncols > kMaxCols || n_out < 1 || ((uintptr_t) w & 3) != 0 ||
        ((uintptr_t) x & 3) != 0) {
        xolotl::log::error("xolotl", "dense_tc: type %d n_in %d n_out %d ncols %d not supported", type, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    switch (type) {
        case 12: launch<12>(w, x, y, n_in, n_out, ncols, s); break;
        case 13: launch<13>(w, x, y, n_in, n_out, ncols, s); break;
        case 14: launch<14>(w, x, y, n_in, n_out, ncols, s); break;
        case 21: launch<21>(w, x, y, n_in, n_out, ncols, s); break;
        case 11: launch<11>(w, x, y, n_in, n_out, ncols, s); break;
        case 42: launch<42>(w, x, y, n_in, n_out, ncols, s); break;
        case 8: launch<8>(w, x, y, n_in, n_out, ncols, s); break;
        case kNativeI8Row: launch<kNativeI8Row>(w, x, y, n_in, n_out, ncols, s); break;
        default: launch<23>(w, x, y, n_in, n_out, ncols, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "dense_tc: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A window of more columns than one mma takes runs in tiles of kMaxCols columns, each column its own dots (the weights
// come from L2 after the first tile): a column's bits do not depend on its tile.
void dense_tc(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    // int8-row weights: every window width in dense_sk's tiles, so a row's bits do not depend on the window it is in
    if (type == kNativeI8Row && dense_sk_supported(n_in, ncols, n_out, 0, w, nullptr, x)) {
        dense_sk(w, y, n_out, nullptr, nullptr, 0, x, n_in, ncols, stream);
        return;
    }
    if (type == 8 && ncols > kMaxCols && dense_sk_q8_supported(n_in, ncols, n_out, 0, w, nullptr, x)) {
        const DenseTcLayout lay = layout_of<8>(w, n_in, n_out);
        if (lay != DenseTcLayout::one || ncols > 16) {
            dense_sk_q8(lay, w, y, n_out, nullptr, nullptr, 0, x, n_in, ncols, stream);
            return;
        }
    }
    if (ncols > kMaxCols && wide_ok(type, w, x, n_in) && dense_tc_supported(type, n_in, n_out, w)) {
        launch_wide_one(w, x, y, n_in, n_out, ncols, (cudaStream_t) stream);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            xolotl::log::error("xolotl", "dense_tc wide: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    const size_t xrow = (size_t) (n_in / 32) * 36;   // a q8_1 row
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += kMaxCols)
        dense_tc_tile(type, w, (const uint8_t*) x + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in, n_out,
                      std::min(kMaxCols, ncols - c0), stream);
}

bool dense_tc_pair_supported(int t0, int t1, int n_in) noexcept {
#if XOLOTL_CUDA_CC >= 80
    auto ok = [&](int t) {
        return t == 12 || t == 13 || t == 14 || t == 21 || t == 23 || t == 11 || t == 42 || t == 8 || t == kNativeI8Row;
    };
    if (!ok(t0) || !ok(t1) || n_in <= 0 || n_in % 512 != 0) return false;
    const int tb = 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    return 128 + 8 * 16 * kMaxCols * 4 + 2048 + 2 * tb <= 99 * 1024;
#else
    (void) t0; (void) t1; (void) n_in;
    return false;
#endif
}

static void dense_tc_pair_tile(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
                               const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (!dense_tc_pair_supported(t0, t1, n_in) || ncols < 1 || ncols > kMaxCols || n_out0 < 1 || n_out1 < 1 ||
        ((uintptr_t) w0 & 15) != 0 || ((uintptr_t) w1 & 15) != 0 || ((uintptr_t) x_q8_1 & 3) != 0) {
        xolotl::log::error("xolotl", "dense_tc_pair: types %d/%d n_in %d not supported", t0, t1, n_in);
        std::exit(1);
    }
    int smem = 128 + 8 * 16 * kMaxCols * 4 + 2048 + 2 * 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_pair");
    if (!attr[dev].load(std::memory_order_acquire)) {
        // The type is spelled out because some front ends cannot deduce it from a braced list of these kernel
        // pointers. The six instantiations in a fixed order.
        void (*const pair_kernels[])(PairMat, PairMat, const uint8_t*, int, int) = {
            dense_tc_pair_kernel<false, false, false>, dense_tc_pair_kernel<true, false, false>,
            dense_tc_pair_kernel<true, true, false>, dense_tc_pair_kernel<false, false, true>,
            dense_tc_pair_kernel<true, false, true>, dense_tc_pair_kernel<true, true, true>};
        for (auto k : pair_kernels)
            opt_in_check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                         "dense_tc_pair");
        attr[dev].store(true, std::memory_order_release);
    }
    auto lq_type = [](int t) { return t == 11 || t == 42 || t == 8 || t == kNativeI8Row; };
    const bool lq = lq_type(t0) || lq_type(t1);
    // each warp's x fragments in registers across its tiles, and two warp-sum buffers where the block is alone on its
    // SM either way
    const bool xr = (g_pair & 2) && n_in <= 3072;
    auto kern = lq ? (xr ? dense_tc_pair_kernel<true, false, true> : dense_tc_pair_kernel<false, false, true>)
                   : (xr ? dense_tc_pair_kernel<true, false, false> : dense_tc_pair_kernel<false, false, false>);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    if (xr && (g_pair & 4) && occ == 1 && smem + 4096 <= 99 * 1024) {
        kern = lq ? dense_tc_pair_kernel<true, true, true> : dense_tc_pair_kernel<true, true, false>;
        smem += 4096;
    }
    if (occ < 1) occ = 1;
    const int ntiles = (n_out0 + 15) / 16 + (n_out1 + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    const PairMat m0{(const uint8_t*) w0, y0, t0, n_out0}, m1{(const uint8_t*) w1, y1, t1, n_out1};
    launch_pdl(kern, dim3((unsigned) grid), dim3(256), (size_t) smem, (cudaStream_t) stream, m0, m1,
               (const uint8_t*) x_q8_1, n_in, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "dense_tc_pair: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dense_tc_pair(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (t0 == kNativeI8Row && t1 == kNativeI8Row && dense_sk_supported(n_in, ncols, n_out0, n_out1, w0, w1, x_q8_1)) {
        dense_sk(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, stream);
        return;
    }
    if (t0 == 8 && t1 == 8 && ncols > kMaxCols && dense_sk_q8_supported(n_in, ncols, n_out0, n_out1, w0, w1, x_q8_1)) {
        dense_sk_q8(DenseTcLayout::tile, w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, stream);
        return;
    }
    if (ncols > kMaxCols && t0 == kNativeI8Row && t1 == kNativeI8Row && wide_ok(t0, w0, x_q8_1, n_in) &&
        wide_ok(t1, w1, x_q8_1, n_in) && dense_tc_pair_supported(t0, t1, n_in)) {
        const PairMat m0{(const uint8_t*) w0, y0, t0, n_out0}, m1{(const uint8_t*) w1, y1, t1, n_out1};
        if (two_ctas(2 * 8 * 512, n_in)) launch_wide<2, kWideTile, 8>(m0, m1, x_q8_1, n_in, ncols, (cudaStream_t) stream);
        else launch_wide<2, kWideTile, 16>(m0, m1, x_q8_1, n_in, ncols, (cudaStream_t) stream);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            xolotl::log::error("xolotl", "dense_tc_pair wide: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += kMaxCols)
        dense_tc_pair_tile(t0, w0, y0 + (size_t) c0 * n_out0, n_out0, t1, w1, y1 + (size_t) c0 * n_out1, n_out1,
                           (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, n_in, std::min(kMaxCols, ncols - c0), stream);
}

void dense_tc_l2_prefetch(const void* w, size_t bytes, void* stream) {
#if XOLOTL_CUDA_CC >= 90
    if (((uintptr_t) w & 15) != 0 || bytes < 16) return;
    launch_pdl(dense_tc_l2_kernel, dim3(16), dim3(32), 0, (cudaStream_t) stream, (const uint8_t*) w, bytes);
#else
    (void) w; (void) bytes; (void) stream;
#endif
}

int dense_tc_pair_mask() { return g_pair; }

int dense_tc_mask() { return 29; }   // DEC_DTC 1 | 4 | 8 | 16 (see src/core/verify/)

#endif
}  // namespace xolotl::kernels
