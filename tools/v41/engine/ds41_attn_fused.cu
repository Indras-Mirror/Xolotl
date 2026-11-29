#include "ds41_attn_fused.cuh"
#include "ds41_attn_decode.cuh"
#include "ggml-cuda/mma.cuh"

#include "ggml.h"
#include "ggml-cuda.h"
#include <cfloat>
#include <cstdlib>

#include <math_constants.h>
#include <mma.h>

namespace ds41_attn {
namespace {
using namespace nvcuda;
constexpr int tile = 16;

struct alignas(32) Workspace {
    half q[tile * width], kv[tile * width], prob[tile * tile];
    float scores[tile * tile], numerator[tile * width];
    float max_score[tile], denominator[tile], rescale[tile];
};
static_assert(packed_bytes == width / QK_NVFP4 * sizeof(block_nvfp4));

// One warp handles 16 heads of one query. It keeps one decoded K=V tile
// in shared memory and updates an FP32 online softmax and numerator.
__global__ void fused_kernel(Inputs in, float * out, float * lse) {
    const int query = blockIdx.x;
    const int head = blockIdx.y * tile;
    const int lane = threadIdx.x;
    extern __shared__ __align__(32) unsigned char workspace[];
    auto & [q, kv, prob, scores, numerator, max_score, denominator, rescale] =
        *reinterpret_cast<Workspace *>(workspace);

    const size_t offset = (size_t(query) * heads + head) * width;
    for (int i = lane; i < tile * width; i += 32) {
        q[i] = __hmul(__float2half(in.q[offset + i]), __float2half(scale));
        numerator[i] = 0;
    }
    if (lane < tile) {
        max_score[lane] = in.sinks[head + lane];
        denominator[lane] = 1;
    }
    __syncwarp();

    const half * mask = in.mask + query * padded;
    for (int start = 0; start < candidates; start += tile) {
        for (int j = 0; j < tile; ++j) {
            const int slot = start + j;
            half * dst = kv + j * width;
            if (__half2float(mask[slot]) == -CUDART_INF_F) {
                for (int d = lane; d < width; d += 32) dst[d] = __float2half(0);
            } else if (slot < window) {
                const float * src = in.raw + in.window_ids[query * window + slot] * width;
                for (int d = lane; d < width; d += 32) dst[d] = __float2half(src[d]);
            } else {
                const int id = in.compressed_ids[query * selected + slot - window];
                decode(in.packed + size_t(id) * packed_bytes, dst, lane);
            }
        }
        __syncwarp();

        wmma::fragment<wmma::accumulator, tile, tile, tile, float> logits;
        wmma::fill_fragment(logits, 0.0f);
        for (int d = 0; d < width; d += tile) {
            wmma::fragment<wmma::matrix_a, tile, tile, tile, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, tile, tile, tile, half, wmma::col_major> b;
            wmma::load_matrix_sync(a, q + d, width);
            wmma::load_matrix_sync(b, kv + d, width);
            wmma::mma_sync(logits, a, b, logits);
        }
        wmma::store_matrix_sync(scores, logits, tile, wmma::mem_row_major);
        __syncwarp();

        if (lane < tile) {
            float * row = scores + lane * tile;
            float next_max = max_score[lane];
            for (int j = 0; j < tile; ++j) {
                row[j] += __half2float(mask[start + j]);
                next_max = fmaxf(next_max, row[j]);
            }
            const float factor = expf(max_score[lane] - next_max);
            float sum = denominator[lane] * factor;
            for (int j = 0; j < tile; ++j) {
                const float p = expf(row[j] - next_max);
                sum += p;
                prob[lane * tile + j] = __float2half(p);
            }
            max_score[lane] = next_max;
            denominator[lane] = sum;
            rescale[lane] = factor;
        }
        __syncwarp();

        for (int i = lane; i < tile * width; i += 32) numerator[i] *= rescale[i / width];
        __syncwarp();
        wmma::fragment<wmma::matrix_a, tile, tile, tile, half, wmma::row_major> p;
        wmma::load_matrix_sync(p, prob, tile);
        for (int d = 0; d < width; d += tile) {
            wmma::fragment<wmma::matrix_b, tile, tile, tile, half, wmma::row_major> v;
            wmma::fragment<wmma::accumulator, tile, tile, tile, float> o;
            wmma::load_matrix_sync(v, kv + d, width);
            wmma::load_matrix_sync(o, numerator + d, width, wmma::mem_row_major);
            wmma::mma_sync(o, p, v, o);
            wmma::store_matrix_sync(numerator + d, o, width, wmma::mem_row_major);
        }
        __syncwarp();
    }
    for (int i = lane; i < tile * width; i += 32) out[offset + i] = numerator[i] / denominator[i / width];
    if (lane < tile) lse[query * heads + head + lane] = max_score[lane] + logf(denominator[lane]);
}

constexpr int heads_per_warp = 8;
constexpr int warps = 4;
constexpr int kv_batch = 32;
constexpr int stride = width / 2 + 4; // One 16-byte pad per row, as for production Q.

using ggml_cuda_mma::get_half2;
using ggml_cuda_mma::load_ldmatrix;
using ggml_cuda_mma::load_ldmatrix_trans;
using ggml_cuda_mma::mma;
using MmaA = ggml_cuda_mma::tile<16, 8, half2>;
using MmaB = ggml_cuda_mma::tile<8, 8, half2>;
using MmaC = ggml_cuda_mma::tile<16, 8, float>;

struct alignas(32) MmaWorkspace {
    half2 q[warps * heads_per_warp][stride];
    half2 kv[kv_batch][stride];
};

// Adapt the 512-wide production MMA path's eight-column warp fragments,
// online softmax and transposed V loads to the selected row IDs.
// Every CTA shares its decoded K=V tile across four warps.
template<bool full>
__global__ void fused_mma_kernel(Inputs in, float * out, float * lse, int splits) {
#if defined(TURING_MMA_AVAILABLE)
    const int query = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int head_base = blockIdx.y * warps * heads_per_warp;
    const int warp_head = warp * heads_per_warp;
    const int split = blockIdx.z;
    const int count = full ? candidates : window + in.selected_rows;
    const int batches = (count + kv_batch - 1) / kv_batch;
    const int first = split * batches / splits;
    const int end = (split + 1) * batches / splits;
    extern __shared__ __align__(32) unsigned char workspace[];
    auto & smem = *reinterpret_cast<MmaWorkspace *>(workspace);

    const size_t q_offset = (size_t(query) * heads + head_base) * width;
    for (int i = lane; i < heads_per_warp * (width / 2); i += 32) {
        const int head = warp_head + i / (width / 2);
        const int d = i % (width / 2);
        const float * src = in.q + q_offset + head * width + 2 * d;
        smem.q[head][d] = __hmul2(__floats2half2_rn(src[0], src[1]), __float2half2_rn(scale));
    }

    const half * mask = in.mask + query * (full ? padded : in.mask_stride);
    MmaC pv[width / MmaC::I];
    float maximum[2];
    float sum[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        maximum[j] = split == 0 ? in.sinks[head_base + warp_head + MmaC::get_j(j)] : -FLT_MAX;
        sum[j] = split == 0 ? 1.0f : 0.0f;
    }

    for (int batch = first; batch < end; ++batch) {
        for (int row = warp; row < kv_batch; row += warps) {
            const int slot = batch * kv_batch + row;
            half2 * dst = smem.kv[row];
            if ((!full && slot >= count) || __half2float(mask[slot]) == -CUDART_INF_F) {
                for (int d = lane; d < width / 2; d += 32) dst[d] = __float2half2_rn(0.0f);
            } else if (slot < window) {
                const float * src = in.raw + in.window_ids[query * window + slot] * width;
                for (int d = lane; d < width / 2; d += 32) {
                    dst[d] = __floats2half2_rn(src[2 * d], src[2 * d + 1]);
                }
            } else {
                const int id = in.compressed_ids[query * (full ? selected : in.selected_rows) + slot - window];
                decode(in.packed + size_t(id) * packed_bytes, reinterpret_cast<half *>(dst), lane);
            }
        }
        __syncthreads();

        MmaC scores[kv_batch / MmaC::I];
#pragma unroll
        for (int d = 0; d < width / 2; d += MmaB::J) {
            MmaB q;
            load_ldmatrix(q, &smem.q[warp_head][d], stride);
#pragma unroll
            for (int k = 0; k < kv_batch / MmaC::I; ++k) {
                MmaA key;
                load_ldmatrix(key, &smem.kv[k * MmaC::I][d], stride);
                mma(scores[k], key, q);
            }
        }

        // Each lane owns two adjacent heads and two KV rows per MMA tile.
        // Lanes four apart own disjoint rows of those same heads.
        float next[2] = {maximum[0], maximum[1]};
#pragma unroll
        for (int k = 0; k < kv_batch / MmaC::I; ++k) {
#pragma unroll
            for (int l = 0; l < MmaC::ne; ++l) {
                const int slot = batch * kv_batch + k * MmaC::I + MmaC::get_i(l);
                scores[k].x[l] += (full || slot < count) ? __half2float(mask[slot]) : -CUDART_INF_F;
                next[l % 2] = fmaxf(next[l % 2], scores[k].x[l]);
            }
        }

        float factor[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2) {
                next[j] = fmaxf(next[j], __shfl_xor_sync(0xffffffff, next[j], delta));
            }
            // A -inf sink with a fully masked tile leaves next = -inf; exp(-inf - -inf) is NaN, so treat "nothing visible yet"
            // as factor 1 / p 0 (review ATTN_DISPATCH_REVIEW.md item 3). Finite inputs are unchanged.
            factor[j] = next[j] == -CUDART_INF_F ? 1.0f : expf(maximum[j] - next[j]);
            maximum[j] = next[j];
            sum[j] *= factor[j];
        }

        float tile_sum[2] = {};
#pragma unroll
        for (int k = 0; k < kv_batch / MmaC::I; ++k) {
#pragma unroll
            for (int l = 0; l < MmaC::ne; ++l) {
                const float p = next[l % 2] == -CUDART_INF_F ? 0.0f : expf(scores[k].x[l] - next[l % 2]);
                tile_sum[l % 2] += p;
                scores[k].x[l] = p;
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2) {
                tile_sum[j] += __shfl_xor_sync(0xffffffff, tile_sum[j], delta);
            }
            sum[j] += tile_sum[j];
        }

        MmaB prob[kv_batch / MmaC::I];
#pragma unroll
        for (int k = 0; k < kv_batch / MmaC::I; ++k) {
            prob[k] = ggml_cuda_mma::get_transposed(get_half2(scores[k]));
        }
#pragma unroll
        for (int d = 0; d < width / MmaC::I; ++d) {
#pragma unroll
            for (int l = 0; l < MmaC::ne; ++l) pv[d].x[l] *= factor[l % 2];
#pragma unroll
            for (int k = 0; k < kv_batch / MmaC::I; ++k) {
                MmaA value;
                load_ldmatrix_trans(value, &smem.kv[k * MmaC::I][d * MmaA::J], stride);
                mma(pv[d], value, prob[k]);
            }
        }
        __syncthreads();
    }

    const int64_t output_base = (int64_t(query) * splits + split) * heads + head_base + warp_head;
    float reciprocal[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        reciprocal[j] = sum[j] > 0.0f ? 1.0f / sum[j] : 0.0f;
        if (lse && lane < 4) lse[output_base + MmaC::get_j(j)] = maximum[j] + logf(sum[j]);
    }
#pragma unroll
    for (int d = 0; d < width / MmaC::I; ++d) {
#pragma unroll
        for (int l = 0; l < MmaC::ne; ++l) {
            const int64_t head = output_base + MmaC::get_j(l);
            out[head * width + d * MmaC::I + MmaC::get_i(l)] = pv[d].x[l] * reciprocal[l % 2];
        }
    }
#endif
}

// Partition-local outputs are normalized and weighted by their partition LSE.
// The sink contributes only to partition zero.
__global__ void merge_mma_partitions(const float * partial, const float * partial_lse,
                                     float * out, float * lse, int splits) {
    const int query = blockIdx.x;
    const int head = blockIdx.y;
    const int64_t base = int64_t(query) * splits * heads + head;
    __shared__ float weights[max_fused_splits];
    __shared__ float total;
    if (threadIdx.x == 0) {
        float maximum = -CUDART_INF_F;
        for (int s = 0; s < splits; ++s) maximum = fmaxf(maximum, partial_lse[base + s * heads]);
        float sum = 0;
        for (int s = 0; s < splits; ++s) {
            weights[s] = expf(partial_lse[base + s * heads] - maximum);
            sum += weights[s];
        }
        total = sum;
        if (lse) lse[int64_t(query) * heads + head] = maximum + logf(sum);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        float value = 0;
        for (int s = 0; s < splits; ++s) value += weights[s] * partial[(base + s * heads) * width + d];
        out[(int64_t(query) * heads + head) * width + d] = value / total;
    }
}

}

cudaError_t configure_fused(bool legacy) {
    if (legacy) {
        return cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Workspace));
    }
    const auto status = cudaFuncSetAttribute(fused_mma_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MmaWorkspace));
    if (status != cudaSuccess) return status;
    return cudaFuncSetAttribute(fused_mma_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MmaWorkspace));
}

int fused_splits(int rows) {
    // BWL-18 autotune hook (opt-in, default unchanged): STRATA_ATTN_FUSED_SPLITS=<n> forces n KV splits (1..max_fused_splits)
    // for every row count, so the split sweep can measure each value; a per-GPU table replaces this once tuned.
    // Read ONCE per process (review item 4): graph allocation and the launch callback must agree on the split count even if the
    // environment changes after the graph is built. Accept a whole integer in 1..max_fused_splits; otherwise use the default policy.
    static const int forced = [] {
        const char * s = std::getenv("STRATA_ATTN_FUSED_SPLITS");
        if (!s || !*s) return 0;
        char * end = nullptr;
        const long n = std::strtol(s, &end, 10);
        return (*end == '\0' && n >= 1 && n <= max_fused_splits) ? int(n) : 0;
    }();
    if (forced) return forced;
    return rows <= 3 ? max_fused_splits : rows <= 16 ? 4 : 1;
}

void fused(Inputs in, float * out, float * lse, float * scratch, int rows, bool legacy, cudaStream_t stream) {
    if (legacy) {
        fused_kernel<<<dim3(rows, heads / tile), 32, sizeof(Workspace), stream>>>(in, out, lse);
        return;
    }
    const int splits = fused_splits(rows);
    float * partial = splits == 1 ? out : scratch;
    float * partial_lse = splits == 1 ? lse : scratch + int64_t(rows) * splits * heads * width;
    const dim3 grid(rows, heads / (warps * heads_per_warp), splits);
    const dim3 block(32, warps);
    if (in.selected_rows == selected && in.mask_stride == padded) {
        fused_mma_kernel<true><<<grid, block, sizeof(MmaWorkspace), stream>>>(in, partial, partial_lse, splits);
    } else {
        fused_mma_kernel<false><<<grid, block, sizeof(MmaWorkspace), stream>>>(in, partial, partial_lse, splits);
    }
    if (splits > 1) {
        merge_mma_partitions<<<dim3(rows, heads), 128, 0, stream>>>(partial, partial_lse, out, lse, splits);
    }
}
#ifdef GGML_CUDA_CUSTOM_MAGIC
namespace {
void graph_cuda(ggml_tensor * dst, void * stream, void *) {
    auto ** src = dst->src;
    const int rows = src[0]->ne[2];
    Inputs in {ggml_get_data_f32(src[0]), ggml_get_data_f32(src[1]), static_cast<const uint8_t *>(src[2]->data),
               static_cast<const int32_t *>(src[3]->data), static_cast<const int32_t *>(src[4]->data),
               static_cast<const half *>(src[5]->data), ggml_get_data_f32(src[6]), int(src[4]->ne[0]), int(src[5]->ne[0])};
    float * out = ggml_get_data_f32(dst);
    fused(in, out, nullptr, out + int64_t(rows) * heads * width, rows, false, static_cast<cudaStream_t>(stream));
}
void graph_cpu(ggml_tensor *, int, int, void *) {
    GGML_ABORT("DS41 fused attention requires CUDA");
}
ggml_cuda_custom_op graph_op {GGML_CUDA_CUSTOM_MAGIC, graph_cuda, nullptr};
}

ggml_tensor * fused_graph(ggml_context * ctx, ggml_tensor * q, ggml_tensor * raw, ggml_tensor * packed,
                         ggml_tensor * wi, ggml_tensor * ci, ggml_tensor * mask, ggml_tensor * sinks) {
    ggml_tensor * args[] = {q, raw, packed, wi, ci, mask, sinks};
    for (const ggml_tensor * t : args) GGML_ASSERT(ggml_is_contiguous(t));
    const int64_t rows = q->ne[2];
    const int splits = fused_splits(int(rows));
    const int64_t scratch = splits > 1 ? rows * splits * heads * (width + 1) : 0;
    auto * op = ggml_custom_4d(ctx, GGML_TYPE_F32, rows * heads * width + scratch, 1, 1, 1,
                              args, 7, graph_cpu, 1, &graph_op);
    ggml_set_name(op, "ds41_fused_attention");
    return ggml_view_3d(ctx, op, width, heads, rows, width * sizeof(float), width * heads * sizeof(float), 0);
}
#endif
}
