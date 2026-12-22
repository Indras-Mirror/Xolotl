// src/kernels/cuda/sampler.cu - the sampler chain, in llama.cpp's order.
//
//     penalties -> top_k -> top_a -> tfs -> typical -> top_p -> min_p -> xtc -> temperature -> pick
//
// koboldcpp's default order (gpttype_adapter.cpp SampleLogits): rep_pen, top_k, top_a, tfs, typical, top_p
// (+ min_p), temp; xtc sits before the temperature stage as llama.cpp's does.  The list filters and
// dynatemp/smoothing are koboldcpp's semantics (sample_top_a / sample_tail_free / sampler_typical /
// llama_sample_xtc_apply / sample_entropy / sample_temperature) and need top_k <= 64 (request_parse refuses
// them wider).
//
// THE ORDER IS THE WHOLE CONTENT OF THIS FILE.  llama.cpp builds its chain by walking `params.samplers`, whose default
// is { PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE } - ONE penalties stage, first,
// and TEMPERATURE AFTER THE TRUNCATION FILTERS.  Every order produces a valid token, so only a comparison at the
// distribution level can tell them apart; the parity test does that against an independently computed distribution.
//
// `sampler_greedy_kernel` is the plain argmax, one block per token over the vocabulary (with thread-block clusters and without penalties,
// `sampler_greedy_cluster_kernel`: the same token from a cluster of 8 CTAs per row).  The sampled chain has these
// implementations, which pick the same token, bit for bit:
//   - the SORTED SPLIT (top_k <= 32, the engine's): `sampler_sort_kernel` cuts each row into 4,096-logit blocks over
//     the whole GPU, each finds its first k with bitonic networks, and the row's last block merges the lists and runs
//     the tail (`sampled_tail_pair`), all in one launch;
//   - the ROUNDS SPLIT (a wider top_k): `sampler_fused_kernel`, the same blocks with k warp-argmax rounds each, also in
//     one launch, and `sampled_tail_warp`;
//   - the two-launch split (the parity test's reference): `sampler_split_part_kernel` keeps each block's top_k and
//     `sampler_split_merge_kernel` merges the lists and runs `sampled_tail_warp`;
//   - `sampler_one_block_kernel` (the fallback when no split can run): one block per token, `top_k` block-argmax
//     rounds, each over the logits after the previous pick.
// `sampled_tail_warp` and `sampled_tail_pair` run top_p / min_p / temperature / draw with the same arithmetic.
// A list longer than 64 (top_k 0 = the whole vocabulary, or top_k > 64) takes the WIDE PATH: each row's penalised
// logits sorted in the selection order (`sampler_wide_keys_kernel`, a radix sort), then `sampler_wide_tail_kernel`,
// the same arithmetic over the sorted list.
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/core/diag.hpp"
#include "philox.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include "xolotl/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "sampler_common.cuh"
#include "sampler_greedy.cuh"
#include "sampler_tail.cuh"
#include "sampler_split.cuh"
#include "sampler_sort.cuh"
#include "sampler_wide.cuh"

namespace xolotl::kernels {

size_t sampler_wide_bytes(int n_vocab) {
    size_t temp = 0;
    return n_vocab > 0 ? wide_set_bytes(n_vocab, temp) : 0;
}

bool sampler_wide_reserve(int n_vocab, void* stream) {
    WideBuffers w{};
    return n_vocab > 0 && wide_buffers(stream, n_vocab, w);
}

bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not - thread-block clusters, code built
    // for it (an older build's PTX holds a trap: the PTX version says which), and room for one cluster of kAmCtas CTAs.
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_cluster_kernel, logits, n_vocab, out);
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "sample_tokens cluster launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool sample_greedy_top_prob(const float* logits, int n_tokens, int n_vocab, const int32_t* map, int* out, float* probs,
                            void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return true;
    if (n_tokens > 65535) return false;
    // per device, as in sample_greedy_cluster: 1 runs here, 2 does not
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kAmCtas, 1, 1);
    cfg.blockDim = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (ok[dev] == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, sampler_greedy_top_prob_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, sampler_greedy_top_prob_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_tokens, 1);
    const cudaError_t e = cudaLaunchKernelEx(&cfg, sampler_greedy_top_prob_cluster_kernel, logits, n_vocab, map, out,
                                             probs);
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "sample_greedy_top_prob launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    sample_tokens_probe(logits, n_tokens, n_vocab, history, history_len, p, out, nullptr, 0, nullptr, stream);
}

namespace {

// The sampled path's split: 0 the two launches (block lists, then one warp per row), 1 the one launch with k argmax
// rounds per warp (`sampler_fused_kernel`), 2 the one launch with bitonic networks (`sampler_sort_kernel`, top_k <= 32;
// a wider top_k takes 1), 3 the wide path at any length.  Every one picks the same token.  A list longer than 64
// takes the wide path whatever the split.
constexpr int kEngineSplit = 2;

void ensure_dynamic_smem(const void* func, int slot, unsigned shmem) {
    if (shmem <= 32u * 1024u) return;
    static std::mutex mu;
    static unsigned raised[2][64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (shmem <= raised[slot][dev]) return;
    if (cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shmem) == cudaSuccess)
        raised[slot][dev] = shmem;
    else
        (void) cudaGetLastError();
}

void sample_tokens_impl(int split, const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (qprob == nullptr) n_query = 0;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        xolotl::log::error("xolotl", "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                               ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned)   // the penalty bitmap
                               : 0;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (p.greedy || p.temperature <= 0.0f) {
        // Without penalties (shmem == 0: no window) with cluster support, a cluster of CTAs per token - the same token; see
        // `sampler_greedy_cluster_kernel`.
        // One block per token, 1,024 threads over the vocabulary.  See `sampler_greedy_kernel`.
        const int gthreads = 1024;
        if (!(shmem == 0 && p.logit_bias == nullptr && p.allow_mask == nullptr && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream))) {
            ensure_dynamic_smem((const void*) sampler_greedy_kernel, 0, shmem);
            sampler_greedy_kernel<<<(unsigned) n_tokens, gthreads, shmem, cs>>>(
                logits, n_vocab, history, history_len, p, p.penalty_last_n, p.penalty_last_n, out);
        }
    } else {
        // The split top_k over 4,096-logit blocks (61 per row for 248,320 logits).  The one-block kernel when the
        // split cannot run: a wider vocabulary than the merge holds, more than `kSplitMaxRows` rows (the engine
        // samples at most a verify window), a stream under capture, no scratch.
        const int k = sampled_k(p.top_k, n_vocab);
        const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        int2* scratch = nullptr;
        unsigned* done = nullptr;
        if (k <= kSelMax && split != 3 && n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows &&
            !stream_capturing(stream))
            // sized for 16 rows and 64 entries at least, so a verify window or a wider top_k does not regrow it
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax, &done);
        if ((p.row_seeds != nullptr || p.row_counters != nullptr) && !(k > kSelMax || split == 3)) {
            xolotl::log::error("xolotl", "sample_tokens: row_seeds and row_counters are for the wide path (a list longer than %d)", kSelMax);
            std::exit(1);
        }
        const dim3 grid((unsigned) n_blocks, (unsigned) n_tokens);
        if (k > kSelMax || split == 3) {
            sample_wide(logits, n_tokens, n_vocab, history, history_len, p, k, out, query, n_query, qprob, stream);
        } else if (scratch == nullptr) {
            ensure_dynamic_smem((const void*) sampler_one_block_kernel, 1, shmem);
            sampler_one_block_kernel<<<(unsigned) n_tokens, 1024, shmem, cs>>>(
                logits, n_vocab, history, history_len, p, out, query, n_query, qprob);
        } else if (split == 2 && k <= kSortSpan) {
            sampler_sort_kernel<<<grid, kSortWarps * 32, 0, cs>>>(logits, n_vocab, history, history_len, p, k, n_blocks,
                                                                  scratch, done, out, query, n_query, qprob);
        } else if (split >= 1) {
            sampler_fused_kernel<8, 16><<<grid, 512, 0, cs>>>(logits, n_vocab, history, history_len, p, k, n_blocks,
                                                              scratch, done, out, query, n_query, qprob);
        } else {
            sampler_split_part_kernel<<<grid, kSplitWarps * 32, 0, cs>>>(logits, n_vocab, history, history_len, p, k,
                                                                          n_blocks, scratch);
            sampler_split_merge_kernel<<<(unsigned) n_tokens, 32, 0, cs>>>(scratch, n_blocks, n_vocab, p, k, out,
                                                                          query, n_query, qprob);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "sample_tokens launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) cudaDeviceSynchronize();
}

}  // namespace

bool sample_rows_supported(const SamplerParams* host, int n_rows, int n_vocab, void* stream) {
    if (n_rows <= 0 || n_rows > kSplitMaxRows || stream_capturing(stream)) return false;
    if ((n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan > kSplitMaxBlocks) return false;
    for (int t = 0; t < n_rows; ++t) {
        const SamplerParams& p = host[t];
        if (p.greedy || p.temperature <= 0.0f) continue;
        if (sampled_k(p.top_k, n_vocab) > kSortSpan || p.n_drawn > 1) return false;
    }
    return true;
}

namespace {
// the params' device copy, one per (device, stream) like the split's scratch; never freed
SamplerParams* rows_params_device(void* stream) {
    struct Slot { int device; void* stream; SamplerParams* ptr; };
    static std::mutex mu;
    static std::vector<Slot> slots;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    for (const Slot& sl : slots)
        if (sl.device == device && sl.stream == stream) return sl.ptr;
    SamplerParams* d = nullptr;
    if (cudaMalloc((void**) &d, kSplitMaxRows * sizeof(SamplerParams)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    slots.push_back({device, stream, d});
    return d;
}
}  // namespace

void sample_rows_sorted(const float* logits, int n_rows, int n_vocab, const int* history, int history_len,
                        const SamplerParams* host_params, int* out, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    SamplerParams* d_params = rows_params_device(stream);
    if (d_params == nullptr ||
        cudaMemcpyAsync(d_params, host_params, (size_t) n_rows * sizeof(SamplerParams), cudaMemcpyHostToDevice, cs) !=
            cudaSuccess) {
        xolotl::log::error("xolotl", "sample_rows_sorted: the params upload failed");
        std::exit(1);
    }
    const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    unsigned* done = nullptr;
    int2* scratch = split_scratch(stream, (size_t) (n_rows > 16 ? n_rows : 16) * n_blocks * kSelMax, &done);
    if (scratch == nullptr) {
        xolotl::log::error("xolotl", "sample_rows_sorted: no scratch");
        std::exit(1);
    }
    SamplerParams unused;
    sampler_sort_kernel<<<dim3((unsigned) n_blocks, (unsigned) n_rows), kSortWarps * 32, 0, cs>>>(
        logits, n_vocab, history, history_len, unused, 0, n_blocks, scratch, done, out, nullptr, 0, nullptr, d_params);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "sample_rows_sorted launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream) {
    sample_tokens_impl(kEngineSplit, logits, n_tokens, n_vocab, history, history_len, p, out, query, n_query, qprob,
                       stream);
}

void sample_tokens_split(int split, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, const SamplerParams& p, int* out, const int* query, int n_query, float* qprob,
                         void* stream) {
    sample_tokens_impl(split, logits, n_tokens, n_vocab, history, history_len, p, out, query, n_query, qprob, stream);
}


}  // namespace xolotl::kernels
