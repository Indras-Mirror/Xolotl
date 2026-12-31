// src/prefill/moe_fp4.cu - see include/xolotl/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "xolotl/kernels/e4m3_sm86.cuh"
#include "xolotl/prefill/moe_fp4.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "xolotl/core/progress.hpp"
#include "xolotl/log.hpp"


// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.  warm() touches one kernel for all of them.

#include "moe_fp4_common.cuh"
#if XOLOTL_CUDA_CC >= 100
#include "moe_fp4_quant.cuh"
#include "moe_fp4_gemm.cuh"
#include "moe_fp4_batch.cuh"
#include "moe_fp4_tma.cuh"
#endif

namespace xolotl::prefill::fp4 {

#if XOLOTL_CUDA_CC >= 100
size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

bool batch_supported() { return true; }
bool tma_fits(int n_embd, int ff) { return tma::fits(n_embd, ff); }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    plan_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    if (n <= 0 || n > 1024) { xolotl::log::error("xolotl", "prefill fp4: %d experts to plan", n); core::end_engine(1); }
    plan_blocks_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, tma::kGateTiles);
    ck(cudaGetLastError(), "plan blocks");
}

void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 1152) quantize_kernel<3, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else if (cols == 704) quantize_kernel<2, false, true><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
        else { xolotl::log::error("xolotl", "prefill fp4: %lld columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 2048) quantize_kernel<4, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_kernel<1, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 640) quantize_kernel<2, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 5120) quantize_kernel<10, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 17408) quantize_kernel<34, false><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { xolotl::log::error("xolotl", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize");
}

void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 1152 || cols == 1536) quantize_f16_kernel<3><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else if (cols == 512) quantize_f16_kernel<1><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld, rows);
    else { xolotl::log::error("xolotl", "prefill fp4: %lld fp16 columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize_f16");
}

void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols == 2560) quantize_kernel<5, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { xolotl::log::error("xolotl", "prefill fp4: %lld FP16 token columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens f16");
}

void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (two) {
        if (cols == 2304) quantize_kernel<5, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2048) quantize_kernel<4, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 2816) quantize_kernel<6, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else if (cols == 1536) quantize_kernel<3, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
        else { xolotl::log::error("xolotl", "prefill fp4: %lld token columns (two terms)", (long long) cols); std::exit(1); }
    } else if (cols == 2560) quantize_kernel<5, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 2048) quantize_kernel<4, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 512) quantize_kernel<1, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else if (cols == 640) quantize_kernel<2, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else { xolotl::log::error("xolotl", "prefill fp4: %lld columns", (long long) cols); std::exit(1); }
    ck(cudaGetLastError(), "quantize tokens");
}

void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}

// the shared-memory opt-in is per device and per kernel (a layer split runs these on several, from different threads)
template <bool GATHER, bool SWIGLU, bool FLAT = false, bool TWO = false> void launch(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU, FLAT, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                smem_bytes<TWO ? 2 : 1>()), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel<GATHER, SWIGLU, FLAT, TWO><<<grid, kThreads, smem_bytes<TWO ? 2 : 1>(), s>>>(a);
    ck(cudaGetLastError(), "gemm");
}
template <bool GATHER, bool SWIGLU> void launch256(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_kernel_256<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_kernel_256<GATHER, SWIGLU><<<grid, kThreads, kSmem256, s>>>(a);
    ck(cudaGetLastError(), "gemm256");
}

void run(const Product& p, void* stream) {
    if (p.base || p.blobs) {   // a layer's experts in one launch
        if (p.n <= 0 || p.blocks <= 0) return;
        if ((p.ids != nullptr) != p.swiglu || !p.blk_off) {
            xolotl::log::error("xolotl", "prefill fp4: a layer's experts need blk_off and token rows with the gate");
            std::exit(1);
        }
        const bool wide = p.two && p.w_rows % kRows256 == 0;
        if (p.w_cols % 64 || (!wide && (p.w_cols / 64 * 36) % 8)) {
            xolotl::log::error("xolotl", "prefill fp4: %lld weight columns (whole 64-value blocks; the 128-row tiles take 8-byte rows)",
                               (long long) p.w_cols);
            std::exit(1);
        }
        GemmArgs a{};
        a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
        a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.dst_f16 = p.dst_f16; a.ld_dst = p.ld_dst;
        a.tail_off = p.tail_off;
        a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) ((p.two ? 2 : 1) * p.w_cols / 2) : nullptr;
        a.base = p.base; a.stride = p.stride; a.blobs = p.blobs; a.blk_off = p.blk_off; a.n = p.n; a.dst_ids = p.dst_ids;
        a.cg = p.gate_softcap; a.cu = p.up_softcap; a.swiglu_limit = p.swiglu_limit; a.gelu = p.gelu;
        const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) p.blocks, 1);
        if (p.two) {
            if (wide) {
                const dim3 grid256((unsigned) (p.w_rows / kRows256), (unsigned) p.blocks, 1);
                if (p.swiglu) launch256<true, true>(a, grid256, (cudaStream_t) stream);
                else launch256<false, false>(a, grid256, (cudaStream_t) stream);
            } else {
                if (p.swiglu) launch<true, true, true, true>(a, grid, (cudaStream_t) stream);
                else launch<false, false, true, true>(a, grid, (cudaStream_t) stream);
            }
        } else if (p.swiglu) launch<true, true, true>(a, grid, (cudaStream_t) stream);
        else launch<false, false, true>(a, grid, (cudaStream_t) stream);
        return;
    }
    if (p.n <= 0 || p.max_rows <= 0) return;
    if ((p.ids != nullptr) != p.swiglu || p.gelu || p.w_cols % kKTile) {
        xolotl::log::error("xolotl", "prefill fp4: token rows go with the SwiGLU output only (whole k-tiles, no GELU)");
        std::exit(1);
    }
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int) (p.w_rows / 2); a.a4 = (const uint8_t*) p.a4;
    a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids; a.dst = p.dst; a.ld_dst = p.ld_dst;
    a.tail_off = p.tail_off;
    a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) (p.w_cols / 2) : nullptr;
    const int block_rows = kBlockTiles * kTileTokens;
    const dim3 grid((unsigned) (p.w_rows / kRowsPerBlock), (unsigned) ((p.max_rows + block_rows - 1) / block_rows),
                    (unsigned) p.n);
    if (p.swiglu) launch<true, true>(a, grid, (cudaStream_t) stream);
    else launch<false, false>(a, grid, (cudaStream_t) stream);
}

int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}

void run_experts(const Group& g, int i0, int n, void* stream) {
    const int kN = g.n_embd, kFF = g.ff;
    if (kN <= 0 || kFF <= 0) { xolotl::log::error("xolotl", "prefill fp4: the group names no expert widths"); std::exit(1); }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0], nr = bh[n] - r0;
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;   // gate/up from the token planes, straight to this run's H rows
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst = g.h - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);   // this run's own row bounds
    plan(g.rel, n, g.toh, stream);
    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, kFF, kFF, nr, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = g.gsh; dn.bounds = g.rel; dn.tile_off = g.toh;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}

int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}

void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch) {
        xolotl::log::error("xolotl", "prefill fp4: batch of %d experts exceeds %d", b.n, kMaxBatch);
        std::exit(1);
    }
    const int kN = b.n_embd, kFF = b.ff;
    if (kN <= 0 || kFF <= 0) { xolotl::log::error("xolotl", "prefill fp4: the batch names no expert widths"); std::exit(1); }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t blocks = max_blocks(b.total_rows, b.n);
    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);

    if (tma_fits(kN, kFF)) {
        tma::Args a{};
        for (int j = 0; j < b.n; ++j) a.blob[j] = b.blob[j];
        a.n = b.n; a.bounds = b.bounds; a.tile_off = b.tile_off; a.blk_off = b.blk_off; a.blk_gate = b.blk_gate; a.ids = b.ids;
        a.rows = kFF; a.half = kFF; a.k = kN;
        a.a4 = (const uint8_t*) b.a4x;
        a.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
        a.gs = b.gsx; a.h = b.h_bf16; a.ld = kFF; a.tail_off = b.tail_off;
        tma::launch<true>(a, 2 * kFF, 0, b.total_rows, s);
        if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
        ck(cudaGetLastError(), "quantize_bf16");
        a.rows = kN; a.half = 0; a.k = kFF;
        a.a4 = (const uint8_t*) b.a4h; a.a4s = nullptr; a.gs = b.gsh; a.h = nullptr; a.dm = b.dm; a.ld = kN;
        a.dm16 = b.dm16;
        tma::launch<false>(a, kN, b.down_off, b.total_rows, s);
        return;
    }

    BatchGemmArgs gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0; gu.w_cols = kN; gu.half = kFF; gu.n = b.n;
    gu.a4 = (const uint8_t*) b.a4x;
    gu.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (kN / 2);
    gu.gs = b.gsx;
    gu.bounds = b.bounds; gu.tile_off = b.tile_off; gu.blk_off = b.blk_off;
    gu.ids = b.ids;
    gu.dst_bf16 = b.h_bf16; gu.ld_dst = kFF; gu.tail_off = b.tail_off;
    launch_batch<true, true>(gu, dim3((unsigned) (2 * kFF / kRowsPerBlock), (unsigned) blocks, 1), s);

    if (kFF == 512) quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    else quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    ck(cudaGetLastError(), "quantize_bf16");

    BatchGemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off; dn.w_cols = kFF; dn.half = kN / 2; dn.n = b.n;
    dn.a4 = (const uint8_t*) b.a4h; dn.gs = b.gsh;
    dn.bounds = b.bounds; dn.tile_off = b.tile_off; dn.blk_off = b.blk_off;
    dn.dst = b.dm; dn.ld_dst = kN;
    launch_batch<false, false>(dn, dim3((unsigned) (kN / kRowsPerBlock), (unsigned) blocks, 1), s);
}

void warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, rebase_kernel);
    (void) cudaGetLastError();
}
}  // namespace xolotl::prefill::fp4
#else
}  // namespace xolotl::prefill::fp4
#include "moe_fp4_ada.cuh"
#endif
