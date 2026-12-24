// src/models/qwen4exp/prefill/kernels_body_moe.inc - the MoE kernels of kernels_body.inc: included by it
// once per shape (Q4_NS, Q4_SHAPE), after the constants and helpers at its head.
namespace Q4_NS {
namespace {

// ---------------------------------------------------------------- MoE
template <int REG, int KT, bool NORM>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < KT; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * KT + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KT) wout[t * KT + lane] = NORM ? selected / selected_sum : selected;
}
// Pack blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 2 * FF * (N / 4), O_GU_SC = O_D_CODES + (size_t) N * (FF / 4),
                     O_D_SC = O_GU_SC + (size_t) 2 * FF * (N / 64) * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = 2LL * FF * (N / 4), n_d = 1LL * N * (FF / 4);
    if (i < n_gu) {
        const int64_t row = i / (N / 4), byte = i % (N / 4);
        const uint8_t c = blob[row * (N / 4) + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * (N / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / (FF / 4), byte = j % (FF / 4);
        const uint8_t c = blob[O_D_CODES + row * (FF / 4) + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * (FF / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FF + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * 2 * FF + 2 * k], u = gu[r * 2 * FF + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
// fp16(silu(g) * u), saturated (hf_sat), of one row (a block of 128 threads), straight into the row of an int8 plane
// (prefill/i8_rows.cuh), as i8::quantize of those FP16 rows would write it
__global__ void __launch_bounds__(128) swiglu_pair_i8_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                                             int8_t* __restrict__ codes, float* __restrict__ scales,
                                                             int64_t width) {
    __shared__ float red[4];
    const int64_t r = blockIdx.x;
    const uint16_t* gr = g + r * width;
    const uint16_t* ur = u + r * width;
    auto four = [&](int64_t c, float (&v)[4]) {
        const uint2 a = *reinterpret_cast<const uint2*>(gr + c), b = *reinterpret_cast<const uint2*>(ur + c);
        const float ga[4] = {bfv((uint16_t) a.x), bfv((uint16_t) (a.x >> 16)), bfv((uint16_t) a.y), bfv((uint16_t) (a.y >> 16))};
        const float ub[4] = {bfv((uint16_t) b.x), bfv((uint16_t) (b.x >> 16)), bfv((uint16_t) b.y), bfv((uint16_t) (b.y >> 16))};
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(__ushort_as_half(hf_sat(ga[j] / (1.0f + __expf(-ga[j])) * ub[j])));
    };
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = i8::block_amax<128>(amax, red);
    const float inv = i8::row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        i8::codes4(codes + r * width + c, v[0], v[1], v[2], v[3], inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(amax);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
template <int KT>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                   const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KT; ++k) s = fmaf(w[t * KT + k], Dm[(int64_t) slot[t * KT + k] * N + d], s);
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}
// moe_combine_kernel for a pick count it is not built for
__global__ void moe_combine_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                       const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                       const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T, int k) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) s = fmaf(w[t * k + j], Dm[(int64_t) slot[t * k + j] * N + d], s);
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}

// moe_combine_kernel over BF16 slot rows
template <int KT>
__global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                     const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KT; ++k)
        s = fmaf(w[t * KT + k], __uint_as_float((uint32_t) Dm[(int64_t) slot[t * KT + k] * N + d] << 16), s);
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}

}  // namespace
}  // namespace Q4_NS
