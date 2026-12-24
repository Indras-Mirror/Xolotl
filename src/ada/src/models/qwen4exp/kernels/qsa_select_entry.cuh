// src/models/qwen4exp/kernels/qsa_select_entry.cuh - the entry points of qsa_select.cu's scorers and top-k: the
// reference, tensor-core, BF16, segmented and cluster launches and the device checks behind them.
#pragma once

#include "qsa_select_cluster.cuh"
#include "qsa_select_common.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "xolotl/kernels/pdl.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_seg.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace xolotl::kernels {

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {   // Qwen4-MoE's indexer head: the wide kernel (qsa_select_wide.cu)
        qsa_block_scores_wide(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 || pooled_stride < IDX_DIM) {
        xolotl::log::error("xolotl", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        core::end_engine(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
        int gx = grid_of[dev].load(std::memory_order_acquire);
        if (gx == 0) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            gx = 2 * (sms > 0 ? sms : 64);
            grid_of[dev].store(gx, std::memory_order_release);
        }
        const dim3 g((unsigned) gx);
        const auto go = [&](auto kernel, dim3 grid) {
            launch_pdl(kernel, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled, pooled_stride, dead, q_idx, steps,
                       (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        };
        if (nq == 1) go(block_scores_rg_kernel<1, 0>, g);
        else if (nq <= 2) go(block_scores_rg_kernel<2, 0>, g);
        else if (nq <= 4) go(block_scores_rg_kernel<4, 0>, g);
        else {   // rows of four queries side by side, the grid's CTAs split between them, reading the same key rows: each
                 // lane keeps four rows in flight
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            go(block_scores_rg_kernel<4, 4>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows));
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_scores rg: %s", cudaGetErrorString(e)); core::end_engine(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_scores: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {
        qsa_block_scores_seg_wide(t, q_idx, steps, nq, max_blocks, s, scores, stream);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * MQS || t.n_rows < nq) {
        xolotl::log::error("xolotl", "qsa_block_scores_seg: unsupported indexer geometry or row count");
        core::end_engine(1);
    }
    launch_pdl(block_scores_seg_kernel, dim3(256, (unsigned) ((nq + MQS - 1) / MQS)), dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, t, q_idx, steps,
               (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_scores_seg: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

namespace {
// This card runs block_scores_tc_kernel: TF32 MMA needs a recent card (an older one keeps the warp kernel), and the
// kernel's shared memory is opted in per device (a layer split runs it on several).
bool tc_device_ok() {
    static std::atomic<int> cc_major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc_major[dev].store(major, std::memory_order_release);
    }
    if (major < 8) return false;
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!attr[dev].load(std::memory_order_relaxed)) {
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            attr[dev].store(true, std::memory_order_release);
        }
    }
    return true;
}
}  // namespace

bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_scores_tc: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || !tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    // stripes of key stages per query tile: about four CTAs an SM over the call (NInfer's worker count)
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;   // at least eight stages a CTA: its queries' fragments amortized
    if (stripes < 1) stripes = 1;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
        pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const auto& p = core::progress();
        xolotl::log::error("xolotl", "qsa_block_scores_bf16: %s at %s (%lld), chunk %lld, queries %lld, blocks %lld/%lld",
                           cudaGetErrorString(e), p.where.load(), (long long) p.detail.load(), (long long) p.chunk.load(),
                           (long long) nq, (long long) reach, (long long) max_blocks);
        core::end_engine(1);
    }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        xolotl::log::error("xolotl", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

namespace {
bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const int64_t per_cta = (max_blocks + CL_N - 1) / CL_N;
    if (per_cta > 0xffff) return false;   // at most this many blocks can land in a single 16-bit bin
    const auto kern = block_topk_cluster_kernel;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs thread-block clusters (the
    // card's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which.
    static std::atomic<int> ok[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int okv = ok[dev].load(std::memory_order_acquire);
    if (okv == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, kern) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        okv = code ? 1 : 2;
        ok[dev].store(okv, std::memory_order_release);
    }
    if (okv != 1) return false;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (pdl_launch_wanted()) {   // a dependent of the scores kernel
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_topk cluster: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    // a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids
    if (nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream)) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        xolotl::log::error("xolotl", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}


}  // namespace xolotl::kernels
