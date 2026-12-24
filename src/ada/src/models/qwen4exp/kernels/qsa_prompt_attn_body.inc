// qsa_prompt_attn_body.inc - the code of qsa_prompt_attn.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/xolotl/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = Q4_SHAPE.heads / 2;             // query heads per KV head
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// m16n8k16 with f16 inputs and FP32 accumulation.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

}  // namespace
}  // namespace Q4_NS

// the parts, in order: each is included once per shape, like this file
#include "qsa_prompt_attn_body_gather.inc"
#include "qsa_prompt_attn_body_warp.inc"

namespace Q4_NS {
namespace {

template <int KIND, bool GATE>
bool launch_warp(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf, uint16_t* o16) {
    if ((reinterpret_cast<uintptr_t>(q) & 15) != 0) return false;   // the kernel reads q in float4s: the caller falls back
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device (a layer split runs this on several)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3<KIND>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_warp_kernel<KIND, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_warp_kernel<KIND, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : attn + q0 * s.n_head * HD, (int) cap,
            GATE ? qf + q0 * s.n_head * 2 * HD : nullptr, GATE ? o16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static std::atomic<bool> attr[64];   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80 != nullptr) {   // K8V5: Q8_0 K blocks + Q5_1 V blocks
        if (pools.v_q51 == nullptr) return false;
        return launch<7>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q4 != nullptr) {   // NVFP4: the v3 warp kernel
        if (pools.v_q4 == nullptr || !pools.kv_fp4) return false;
        // NVFP4 rows run on the v3 warp kernel, which decodes the code bytes into its MMA fragments at use.
        return launch_warp<KV3_NVFP4, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_warp<KV3_INT8, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch_warp<KV3_FP16, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
}

bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80) return false;   // K8V5: no gated kernel for it
    if (pools.k_q4) {   // NVFP4 rotates q in the gated kernel's prologue and the output in its epilogue
        if (pools.v_q4 == nullptr || !pools.kv_fp4) return false;
        return launch_warp<KV3_NVFP4, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (pools.v_q4) return false;   // hybrid K8V4: no gated kernel for it
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_warp<KV3_INT8, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch_warp<KV3_FP16, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
}

}  // namespace Q4_NS
