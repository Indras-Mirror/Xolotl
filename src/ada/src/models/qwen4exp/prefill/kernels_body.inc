// src/models/qwen4exp/prefill/kernels_body.inc - the prompt-chunk kernels of kernels.cu, included once per shape: Q4_NS is the
// namespace the copy lives in and Q4_SHAPE the shape its constants come from (models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int N = Q4_SHAPE.embd, HC = 4, D = N * HC, LR = Q4_SHAPE.lr, FF = Q4_SHAPE.ff, NH = Q4_SHAPE.heads;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
// the residual rows R: BF16 in the prompt path (FP32 in the drafter's own pass)
__device__ __forceinline__ float bfv(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float rv(float x) { return x; }
__device__ __forceinline__ float rv(uint16_t x) { return bfv(x); }
__device__ __forceinline__ float2 rv2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 rv2(const uint16_t* p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return make_float2(bfv((uint16_t) (u & 0xffffu)), bfv((uint16_t) (u >> 16)));
}
// four adjacent values of R (16-byte aligned pairs: 8 bytes of BF16, 16 of FP32) read and written, and a value as R keeps it
__device__ __forceinline__ void r_load4(const uint16_t* p, float* v) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    v[0] = __uint_as_float(u.x << 16); v[1] = __uint_as_float(u.x & 0xffff0000u);
    v[2] = __uint_as_float(u.y << 16); v[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ void r_load4(const float* p, float* v) {
    const float4 u = *reinterpret_cast<const float4*>(p);
    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
}
__device__ __forceinline__ void r_put(uint16_t* p, float v) { *p = bf(v); }
__device__ __forceinline__ void r_put(float* p, float v) { *p = v; }
__device__ __forceinline__ void r_store4(uint16_t* p, const float* v) {   // v already rounded (r_round)
    *reinterpret_cast<uint2*>(p) = make_uint2((__float_as_uint(v[0]) >> 16) | (__float_as_uint(v[1]) & 0xffff0000u),
                                              (__float_as_uint(v[2]) >> 16) | (__float_as_uint(v[3]) & 0xffff0000u));
}
__device__ __forceinline__ void r_store4(float* p, const float* v) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
template <class RT> __device__ __forceinline__ float r_round(float v) {
    if constexpr (sizeof(RT) == 2) return bfv(bf(v));
    else return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { xolotl::log::error("xolotl", "prefill %s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

}  // namespace
}  // namespace Q4_NS

// the parts, in order: each is included once per shape, like this file
#include "kernels_body_hc.inc"
#include "kernels_body_moe.inc"
#include "kernels_body_qsa.inc"
#include "kernels_body_entry.inc"
