// src/models/qwen4exp/prefill/kernels_body_entry.inc - each shape's entry points of kernels_body.inc: included by it
// once per shape (Q4_NS, Q4_SHAPE), after every kernel part.
namespace Q4_NS {

template <class KT>
void kv_append_t(const KT* K, const KT* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const xolotl::kernels::KvHostPools* host, const xolotl::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<KT><<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : xolotl::kernels::KvHostPools{}, stage ? *stage : xolotl::kernels::KvHostPools{});
    check("kv_append");
}
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const xolotl::kernels::KvHostPools* host, const xolotl::kernels::KvHostPools* stage) {
    kv_append_t(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
}
void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const xolotl::kernels::KvHostPools* host, const xolotl::kernels::KvHostPools* stage) {
    kv_append_t(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo);
    check("gr_norm_rs");
}
template <class RT>
void gr_mix_r_t(const RT* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
                int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_kernel<RT><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_t(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_t(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
template <class RT>
bool gr_up_mix_t(const uint16_t* lo16, const uint16_t* w_up, const RT* R, const float* rs, const float* w_norm,
                 float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    const auto al = [](const void* p, uintptr_t a) { return ((uintptr_t) p & (a - 1)) == 0; };
    if (!al(lo16, 16) || !al(w_up, 16) || !al(R, 8) || !al(rs, 16) || !al(w_norm, 8) || !al(mixed, 8) ||
        !al(mixed16, 4) || !al(mixed_h, 4) || !al(mixed16_lo, 4))
        return false;
    if (T <= 0) return true;
    const dim3 grid(N / UM_BD, (unsigned) ((T + UM_BM - 1) / UM_BM));
    gr_up_mix_kernel<RT><<<grid, 256, UM_SMEM, (cudaStream_t) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h,
                                                                        mixed16_lo, T);
    check("gr_up_mix");
    return true;
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    return gr_up_mix_t(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    return gr_up_mix_t(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
template <bool F8>
void gr_up_mix_q_t(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const void* ws, const uint16_t* R,
                   const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                   void* stream) {
    if (T <= 0) return;
    gr_silu_q_kernel<F8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(lo, lq, ls, T);
    check("gr_silu_q");
    const dim3 grid(N / UM_BD, (unsigned) ((T + UM_BM - 1) / UM_BM));
    if (r_f32())
        gr_up_mix_q_kernel<F8, float><<<grid, 256, UM_SMEM, (cudaStream_t) stream>>>(lq, ls, wq, ws, (const float*) R, rs, w_norm,
                                                                                     mixed, mixed16, mixed_h, T);
    else
        gr_up_mix_q_kernel<F8, uint16_t><<<grid, 256, UM_SMEM, (cudaStream_t) stream>>>(lq, ls, wq, ws, R, rs, w_norm, mixed,
                                                                                        mixed16, mixed_h, T);
    check("gr_up_mix_q");
}
void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs,
                 const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    gr_up_mix_q_t<false>(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R,
                  const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                  void* stream) {
    gr_up_mix_q_t<true>(lo, (int8_t*) lq, ls, (const int8_t*) wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
template <bool F8, class RT>
void hc_read_t(RT* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
               uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    if (T <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (cb != nullptr)
        hc_read_kernel<true, true, F8, RT><<<(unsigned) T, 256 * HC, 0, s>>>(R, nullptr, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, *cb);
    else if (bo != nullptr)
        hc_read_kernel<true, false, F8, RT><<<(unsigned) T, 256 * HC, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, HcCombine{});
    else
        hc_read_kernel<false, false, F8, RT><<<(unsigned) T, 256 * HC, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, HcCombine{});
    check("hc_read");
}
void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
             uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    if (r_f32()) hc_read_t<false>((float*) R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb);
    else hc_read_t<false>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb);
}
void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps,
                float* rs, uint8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    if (r_f32()) hc_read_t<true>((float*) R, bo, inj, w_norm, w_inj, eps, rs, nullptr, (int8_t*) xq, xs, T, stream, cb);
    else hc_read_t<true>(R, bo, inj, w_norm, w_inj, eps, rs, nullptr, (int8_t*) xq, xs, T, stream, cb);
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream) {
    if (r_f32()) gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>((float*) R, bo, inj, T);
    else gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, T);
    check("gr_write");
}
void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream) {
    if (r_f32()) gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, (float*) R, T);
    else gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void r_widen(uint16_t* R, int64_t n, void* stream) {
    if (n <= 0 || r_f32()) return;
    int64_t b = n;
    for (; b > 1; b = (b + 1) / 2) r_widen_kernel<<<blocks_for(b - (b + 1) / 2), 256, 0, (cudaStream_t) stream>>>(R, (b + 1) / 2, b);
    r_widen_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(R, 0, 1);
    check("r_widen");
}
void r_narrow(uint16_t* R, int64_t n, void* stream) {
    if (n <= 0 || r_f32()) return;
    r_narrow_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(R, 0, 1);
    for (int64_t a = 1; a < n; a *= 2) {
        const int64_t b = std::min(2 * a, n);
        r_narrow_kernel<<<blocks_for(b - a), 256, 0, (cudaStream_t) stream>>>(R, a, b);
    }
    check("r_narrow");
}
template <int KT>
static bool route_k(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, bool norm) {
    const unsigned blocks = (unsigned) ((T + 7) / 8);
    if (n_expert == 512 && norm) route_kernel<16, KT, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 512) route_kernel<16, KT, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && norm) route_kernel<8, KT, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256) route_kernel<8, KT, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else return false;
    return true;
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm) {
    // the warp kernels for 512 or 256 experts and 10 or 8 picks; any other count takes the generic top-k kernel
    const bool warp = k == 10 ? route_k<10>(logits, ids, weights, T, n_expert, stream, norm)
                    : k == 8 ? route_k<8>(logits, ids, weights, T, n_expert, stream, norm) : false;
    if (!warp) xolotl::kernels::router_top10(logits, (int) T, (int) n_expert, (int) k, ids, weights, stream, norm);
    check("route");
}
__global__ void route_count_kernel(const int32_t* __restrict__ ids, int64_t n, uint32_t* __restrict__ hist, int n_expert) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int32_t e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(hist + e, 1u);
    }
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    route_count_kernel<<<(unsigned) std::min<int64_t>(64, (n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ids, n, hist, n_expert);
    check("route_count");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for(2LL * FF * (N / 4) + 1LL * N * (FF / 4)), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for(2LL * FF * (N / 4) + 1LL * N * (FF / 4)), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width) {
    if (n <= 0) return;
    const int64_t w = width > 0 ? width : (int64_t) FF;
    swiglu_pair_i8_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(g, u, static_cast<int8_t*>(plane),
                                                                          i8::plane_scales(plane, n, w), w);
    check("swiglu_pair_i8");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                 int64_t T, int64_t k, void* stream) {
    switch (k) {
        case 10: moe_combine_kernel<10><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        case 8: moe_combine_kernel<8><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        default: moe_combine_dyn_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, (int) k);
    }
    check("moe_combine");
}
void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                   int64_t T, int64_t k, void* stream) {
    switch (k) {
        case 10: moe_combine16_kernel<10><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        case 8: moe_combine16_kernel<8><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        default: xolotl::log::error("xolotl", "moe_combine16: %lld picks", (long long) k); std::exit(1);
    }
    check("moe_combine16");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const xolotl::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (src/models/qwen4exp/load/model.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = xolotl::kernels::rope_scaling_invalid(scaling)) {
        xolotl::log::error("xolotl", "prefill rope: invalid rope scaling: %s", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const xolotl::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const xolotl::kernels::RopeTab rt = xolotl::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            xolotl::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            xolotl::kernels::mrope_table(), rt);
    check("rope");
}
template <class ST, class DT>
void norm_rope_t(const ST* src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const xolotl::kernels::RopeScaling& scaling,
               void* stream) {
    if (T <= 0) return;
    if (const char* why = xolotl::kernels::rope_scaling_invalid(scaling)) {
        xolotl::log::error("xolotl", "prefill rope: invalid rope scaling: %s", why);
        std::exit(1);
    }
    if (dim < 64 || dim > 256 || dim % 32 != 0) {
        xolotl::log::error("xolotl", "norm_rope: head width %lld", (long long) dim);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const xolotl::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const xolotl::kernels::RopeTab rt = xolotl::kernels::rope_table_for(scaling);
    const unsigned rows = (unsigned) (T * heads);
    if (rt.cos != nullptr)
        norm_rope_kernel<true, ST, DT><<<rows, (unsigned) dim, 0, (cudaStream_t) stream>>>(
            src, s_ld, s_hs, dst, d_ld, d_hs, w, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, xolotl::kernels::mrope_table(), rt);
    else
        norm_rope_kernel<false, ST, DT><<<rows, (unsigned) dim, 0, (cudaStream_t) stream>>>(
            src, s_ld, s_hs, dst, d_ld, d_hs, w, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, xolotl::kernels::mrope_table(), rt);
    check("norm_rope");
}
void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const xolotl::kernels::RopeScaling& scaling,
               void* stream) {
    norm_rope_t(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
}
void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const xolotl::kernels::RopeScaling& scaling,
               void* stream) {
    norm_rope_t(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    split_q_kernel<<<blocks_for(T * NH * 256), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    gate_attn_kernel<<<blocks_for(T * NH * 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T);
    check("gate_attn");
}

}  // namespace Q4_NS
