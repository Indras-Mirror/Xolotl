// src/models/qwen4exp/kernels/kv_k8v5.cu - see include/xolotl/models/qwen4exp/kernels/kv_k8v5.hpp.
//
// The packers quantize against the STORED fp16 scales (as kv_q8.cu does), so a kernel and a host reference that
// dequantizes with the stored bits agree exactly. Ties round to even (`__float2int_rn`), the contract in
// kv_k8v5.hpp for Q8_0 and the nearest-integer rule for Q5_1's codes.
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include "xolotl/log.hpp"

namespace xolotl::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "kv_k8v5: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % K8V5_BLOCK != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        xolotl::log::error("xolotl", "kv_k8v5: %s: head_dim %lld must be a multiple of %d", what,
                           (long long) s.head_dim, K8V5_BLOCK);
        std::exit(1);
    }
}

__device__ __forceinline__ void store_key(uint8_t* base, long long row, int b, int lane, uint16_t d, int8_t q,
                                          int head_dim) {
    const uint64_t row_bytes = kv8_key_bytes((uint64_t) head_dim);
    kv8_store_q8(reinterpret_cast<block_q8_0_kv*>(base + (uint64_t) row * row_bytes) + b, lane, d, q);
}

__device__ __forceinline__ void store_value(uint8_t* base, long long row, int b, int lane, uint16_t d, uint16_t m,
                                            uint32_t qh, uint8_t byte, int head_dim) {
    const uint64_t row_bytes = kv8_value_bytes((uint64_t) head_dim);
    kv8_store_q5(reinterpret_cast<block_q5_1_kv*>(base + (uint64_t) row * row_bytes) + b, lane, d, m, qh, byte);
}

// One block = one 32-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads.
__global__ void kv_append_k8v5_kernel(uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51,
                                      uint8_t* __restrict__ hk_q80, uint8_t* __restrict__ hv_q51,
                                      const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                      const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                      int head_dim, int page_size) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const bool is_v = blockIdx.z == 1;
    const long long blk = pos / page_size;
    const int page = table[blk];
    const bool write_host = is_v ? (hv_q51 != nullptr) : (hk_q80 != nullptr);
    if (page < 0 && !write_host) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const long long hrow = (blk * kv_heads + h) * page_size + (pos % page_size);
    const float x = (is_v ? vcur : kcur)[h * head_dim + b * K8V5_BLOCK + lane];
    if (is_v) {
        uint16_t d, m;
        uint32_t qh;
        const uint8_t byte = kv8_q5_lane(x, d, m, qh);
        if (page >= 0) store_value(v_q51, row, b, lane, d, m, qh, byte, head_dim);
        if (hv_q51 != nullptr) store_value(hv_q51, hrow, b, lane, d, m, qh, byte, head_dim);
    } else {
        uint16_t d;
        const int8_t q = kv8_q8_lane(x, d);
        if (page >= 0) store_key(k_q80, row, b, lane, d, q, head_dim);
        if (hk_q80 != nullptr) store_key(hk_q80, hrow, b, lane, d, q, head_dim);
    }
}

// The prompt form: grid (T, kv_heads, 2 * blocks), one 32-value group per block, K then V.
__global__ void kv_append_k8v5_batch_kernel(uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51,
                                            uint8_t* __restrict__ hk_q80, uint8_t* __restrict__ hv_q51,
                                            uint8_t* __restrict__ sk_q80, uint8_t* __restrict__ sv_q51,
                                            const int32_t* __restrict__ table, int64_t pos0,
                                            const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                            int head_dim, int page_size) {
    const int blocks = head_dim / K8V5_BLOCK;
    const int is_v = blockIdx.z >= blocks;
    const int b = blockIdx.z - (is_v ? blocks : 0);
    const int h = blockIdx.y, lane = threadIdx.x;
    const long long pos = pos0 + blockIdx.x;
    const long long blk = pos / page_size;
    const int page = table[blk];
    const bool write_host = is_v ? (hv_q51 != nullptr) : (hk_q80 != nullptr);
    const bool write_stage = is_v ? (sv_q51 != nullptr) : (sk_q80 != nullptr);
    if (page < 0 && !write_host && !write_stage) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const long long hrow = (blk * kv_heads + h) * page_size + (pos % page_size);
    const float* src = is_v ? V : K;
    const float x = src[(blockIdx.x * kv_heads + h) * head_dim + b * K8V5_BLOCK + lane];
    if (is_v) {
        uint16_t d, m;
        uint32_t qh;
        const uint8_t byte = kv8_q5_lane(x, d, m, qh);
        if (page >= 0) store_value(v_q51, row, b, lane, d, m, qh, byte, head_dim);
        if (hv_q51 != nullptr) store_value(hv_q51, hrow, b, lane, d, m, qh, byte, head_dim);
        if (sv_q51 != nullptr) store_value(sv_q51, hrow, b, lane, d, m, qh, byte, head_dim);
    } else {
        uint16_t d;
        const int8_t q = kv8_q8_lane(x, d);
        if (page >= 0) store_key(k_q80, row, b, lane, d, q, head_dim);
        if (hk_q80 != nullptr) store_key(hk_q80, hrow, b, lane, d, q, head_dim);
        if (sk_q80 != nullptr) store_key(sk_q80, hrow, b, lane, d, q, head_dim);
    }
}

// One thread = 4 consecutive values of one cell and head (as kv_q8's gather does with char4/ushort4).
__global__ void kv_gather_k8v5_kernel(const uint8_t* __restrict__ k_q80, const uint8_t* __restrict__ v_q51,
                                      const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                      const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                      uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const int page = table[cell / page_size];
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    if (page < 0) {
        const ushort4 zero = make_ushort4(0, 0, 0, 0);
        reinterpret_cast<ushort4*>(k_scratch)[dst] = zero;
        reinterpret_cast<ushort4*>(v_scratch)[dst] = zero;
        return;
    }
    const long long row = ((long long) page * kv_heads + h) * page_size + (cell % page_size);
    const int d0 = q4 * 4;
    const int b = d0 / K8V5_BLOCK, at = d0 % K8V5_BLOCK;

    const block_q8_0_kv* kb = reinterpret_cast<const block_q8_0_kv*>(
        k_q80 + (uint64_t) row * kv8_key_bytes((uint64_t) head_dim)) + b;
    ushort4 ko;
    ko.x = f16_from_f32(kv8_q8_value(*kb, at + 0));
    ko.y = f16_from_f32(kv8_q8_value(*kb, at + 1));
    ko.z = f16_from_f32(kv8_q8_value(*kb, at + 2));
    ko.w = f16_from_f32(kv8_q8_value(*kb, at + 3));

    const block_q5_1_kv* vb = reinterpret_cast<const block_q5_1_kv*>(
        v_q51 + (uint64_t) row * kv8_value_bytes((uint64_t) head_dim)) + b;
    ushort4 vo;
    vo.x = f16_from_f32(kv8_q5_value(*vb, at + 0));
    vo.y = f16_from_f32(kv8_q5_value(*vb, at + 1));
    vo.z = f16_from_f32(kv8_q5_value(*vb, at + 2));
    vo.w = f16_from_f32(kv8_q5_value(*vb, at + 3));

    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

}  // namespace

void kv_append_k8v5_step(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, const int32_t* step,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                         uint8_t* hk_q80, uint8_t* hv_q51) {
    validate(s, "kv_append_k8v5");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / K8V5_BLOCK), 2);
    kv_append_k8v5_kernel<<<grid, K8V5_BLOCK, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, hk_q80, hv_q51, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_k8v5 launch");
}

void kv_append_k8v5(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, int64_t pos0, int64_t T,
                    const float* K, const float* V, const QsaShapes& s, void* stream,
                    uint8_t* hk_q80, uint8_t* hv_q51, uint8_t* sk_q80, uint8_t* sv_q51) {
    if (T <= 0) return;
    validate(s, "kv_append_k8v5");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (2 * (s.head_dim / K8V5_BLOCK)));
    kv_append_k8v5_batch_kernel<<<grid, K8V5_BLOCK, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, hk_q80, hv_q51, sk_q80, sv_q51, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_k8v5 batch launch");
}

void kv_gather_k8v5_step(const uint8_t* k_q80, const uint8_t* v_q51, const int32_t* page_table, const int32_t* ids,
                         const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                         uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_k8v5");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    kv_gather_k8v5_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_k8v5 launch");
}

}  // namespace xolotl::kernels
