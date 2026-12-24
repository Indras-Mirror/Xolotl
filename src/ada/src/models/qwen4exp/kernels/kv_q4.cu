// src/models/qwen4exp/kernels/kv_q4.cu - see include/xolotl/models/qwen4exp/kernels/kv_q4.hpp. Q4_0 blocks for K8V4 V and the shared NVFP4 layout
// (with KV-streaming integration and a deterministic group maximum).
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/kernels/kv_fp4.cuh"
#include "xolotl/models/qwen4exp/kernels/kv_stream.hpp"
#include "fwht256.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

namespace xolotl::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "kv_q4: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers. Orthonormal (scale
// 1/sqrt(256) = 1/16), so it is its own inverse. The butterflies are fwht256_regs, which the prompt attention
// calls too when it rotates q and its output itself.
__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane];
    fwht256_regs(reg, lane, scale);
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

// Two 16-value NVFP4 groups packed into one 18-byte block_q4_0 slot: d = d0 | (d1 << 8) (E4M3 scale bytes),
// qs[j] = code(j) | (code(j + 16) << 4) (E2M1 nibbles).
__device__ __forceinline__ uint16_t fp4_group(float x, int lane, uint8_t& byte) {
    const float amax = kv4_amax16(x);
    const uint32_t sc_byte = kv4_group_scale(amax);
    const float s = kv4_e4m3_value(sc_byte);
    const uint32_t qc = kv4_group_code(x, s);
    const uint32_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    const uint32_t d1 = __shfl_down_sync(0xffffffffu, sc_byte, 16);
    (void) lane;
    return (uint16_t) (sc_byte | (d1 << 8));
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads. KV streaming: the VRAM
// page only if the block is resident (table >= 0), the host copy always (identity layout) when there is one.
template <bool FP4>
__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const bool is_v = blockIdx.z == 1;
    const float x = (is_v ? vcur : kcur)[h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = FP4 ? fp4_group(x, t, byte) : q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
template <bool FP4>
__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = FP4 ? fp4_group(x, th, byte) : q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

// Fused BF16 -> FWHT-256 -> NVFP4 pack for both K and V in one launch (4 warps/block, one warp per 256-dim row).
__global__ void kv_append_fp4_bf16_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const uint16_t* __restrict__ K_bf16, const uint16_t* __restrict__ V_bf16,
                                          int kv_heads, int head_dim, int page_size, int64_t total_rows,
                                          KvHostPools host, KvHostPools stage) {
    const int64_t row_idx = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row_idx >= total_rows) return;
    const bool is_v = (row_idx & 1) != 0;
    const int64_t th = row_idx >> 1;
    const int64_t t = th / kv_heads;
    const int h = (int) (th % kv_heads);
    const int64_t pos = pos0 + t;
    const int lane = threadIdx.x;

    const uint16_t* src = (is_v ? V_bf16 : K_bf16) + t * (int64_t) (kv_heads * head_dim) + h * head_dim;
    float reg[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        reg[b] = __uint_as_float((uint32_t) src[b * 32 + lane] << 16);
    }
    fwht256_regs(reg, lane, 1.0f / 16.0f);

    const long long page = (long long) table[pos / page_size];
    const long long vram_row = (page * kv_heads + h) * page_size + (pos % page_size);
    const long long id_row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);

    uint8_t* const vram_pool = is_v ? v_q4 : k_q4;
    uint8_t* const host_pool = is_v ? host.v_q4 : host.k_q4;
    uint8_t* const stage_pool = is_v ? stage.v_q4 : stage.k_q4;

#pragma unroll
    for (int b = 0; b < 8; ++b) {
        uint8_t byte;
        const uint16_t d = fp4_group(reg[b], lane, byte);
        if (page >= 0) q4_store(vram_pool, vram_row, b, lane, d, byte);
        if (host_pool != nullptr) q4_store(host_pool, id_row, b, lane, d, byte);
        if (stage_pool != nullptr) q4_store(stage_pool, id_row, b, lane, d, byte);
    }
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
template <bool FP4>
__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
    if (page < 0) {
        k_scratch[dst_offset] = 0;
        v_scratch[dst_offset] = 0;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    if constexpr (FP4) {
        const float kd = kv4_e4m3_value(t < 16 ? (k_blk->d & 0xffu) : (k_blk->d >> 8)) * 16384.0f;
        const float vd = kv4_e4m3_value(t < 16 ? (v_blk->d & 0xffu) : (v_blk->d >> 8)) * 16384.0f;
        const uint32_t kq = t < 16 ? (k_byte & 0x0Fu) : (k_byte >> 4);
        const uint32_t vq = t < 16 ? (v_byte & 0x0Fu) : (v_byte >> 4);
        k_scratch[dst_offset] = f16_from_f32(kv4_e2m1_value14(kq) * kd);
        v_scratch[dst_offset] = f16_from_f32(kv4_e2m1_value14(vq) * vd);
    } else {
        const float kd = f32_from_f16(k_blk->d);
        const float vd = f32_from_f16(v_blk->d);
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        xolotl::log::error("xolotl", "%s: head_dim must be 256 (the Hadamard transform's size)", what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host, bool fp4) {
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), 2);
    const KvHostPools h = host ? *host : KvHostPools{};
    if (fp4)
        kv_append_q4_kernel<true><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    else
        kv_append_q4_kernel<false><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    check("kv_append_q4 launch");
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage,
                  bool fp4) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v) {
        if (fp4)
            kv_append_q4_batch_kernel<true><<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                                 (int) s.head_dim, (int) s.page_size, is_v, h, st);
        else
            kv_append_q4_batch_kernel<false><<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                                  (int) s.head_dim, (int) s.page_size, is_v, h, st);
    }
    check("kv_append_q4 batch launch");
}

void kv_append_fp4_bf16(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T,
                        const uint16_t* K_bf16, const uint16_t* V_bf16, const QsaShapes& s, void* stream,
                        const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_fp4_bf16");
    const int64_t total_rows = T * s.n_head_kv * 2;
    const int64_t num_blocks = (total_rows + 3) / 4;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    kv_append_fp4_bf16_kernel<<<dim3((unsigned) num_blocks), dim3(32, 4), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, pos0, K_bf16, V_bf16, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        total_rows, h, st);
    check("kv_append_fp4_bf16 launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream, bool fp4) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    if (fp4)
        kv_gather_q4_kernel<true><<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
            v_scratch);
    else
        kv_gather_q4_kernel<false><<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
            k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
            v_scratch);
    check("kv_gather_q4 launch");
}

}  // namespace xolotl::kernels
