// nc_trunk_fused.inc - fused single-token (decode) kernels of the MoE routed branch (sp-trunk lane, 12-19).
// Included at the end of nc_kernels.cu, inside namespace strata::nemochonk, so the helpers of that file are in scope.
//
// Each kernel replaces a short chain of launches by one and computes every value with the SAME expression order as the kernels it
// replaces (k_wide_read_rmsnorm_v4, k_bf16_gemv_m1, k_rmsnorm_tmpl<bf16>), so the greedy tokens are bit-identical:
//   nc_route_down_fused : wide read + RMSNorm of the shortcut stream, router logits (gate GEMV, f32) and the latent down projection (bf16) in one launch.
//                         Each block recomputes the 3072-wide norm in shared memory (36 KB of streams from L2), then 8 warps do one weight row each.
//   nc_rmsnorm_up_fused : RMSNorm(768, ones) of the combined expert output + the up projection to 3072.
// T == 1 only (a verify window keeps the unfused kernels; its rows see the same arithmetic).

__global__ void __launch_bounds__(256) k_route_down_fused(const float* __restrict__ streams, const float* __restrict__ read_param,
                                                          const __nv_bfloat16* __restrict__ norm_w, const __nv_bfloat16* __restrict__ Wg,
                                                          const __nv_bfloat16* __restrict__ Wd, float* __restrict__ router,
                                                          __nv_bfloat16* __restrict__ latent, int NG, int ND, float eps) {
    constexpr int H = 3072, H4 = H / 4, K8 = H / 8;
    __shared__ __align__(16) __nv_bfloat16 s_a[H];
    __shared__ float s_warp[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool valid = row < NG + ND;
    const uint4* w_row = nullptr;
    uint4 wv_first = make_uint4(0, 0, 0, 0);
    if (valid) {
        w_row = reinterpret_cast<const uint4*>(row < NG ? Wg + (int64_t)row * H : Wd + (int64_t)(row - NG) * H);
        wv_first = nc_ld_cs_u4(w_row + lane);  // the weights do not depend on the previous kernel: requested before the wait
    }
    ncpdl::trigger();
    ncpdl::wait();
    // ---- identical to k_wide_read_rmsnorm_v4 (T = 1) ----
    {
        const float f0 = d_sigmoid(read_param[0]);
        const float f1 = d_sigmoid(read_param[1]);
        const float f2 = d_sigmoid(read_param[2]);
        const float4* st0 = reinterpret_cast<const float4*>(streams);
        const float4* st1 = st0 + H4;
        const float4* st2 = st1 + H4;
        float4 xr[6];
        float sumsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = tid + k * 256;
            if (i < H4) {
                float4 a = st0[i];
                float4 b = st1[i];
                float4 c = st2[i];
                float4 m;
                m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
                m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
                m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
                m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
                xr[k] = m;
                sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
            }
        }
        sumsq = warp_reduce_sum(sumsq);
        if (lane == 0) s_warp[warp] = sumsq;
        __syncthreads();
        float total = (tid < 8) ? s_warp[tid] : 0.0f;
        if (warp == 0) total = warp_reduce_sum(total);
        if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
        __syncthreads();
        const float inv_rms = s_warp[0];
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
        uint2* out4 = reinterpret_cast<uint2*>(s_a);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = tid + k * 256;
            if (i < H4) {
                uint2 wbits = nw4[i];
                float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
                float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
                float4 m = xr[k];
                uint2 ob;
                ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
                ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
                out4[i] = ob;
            }
        }
    }
    __syncthreads();
    if (!valid) return;
    // ---- identical to k_bf16_gemv_m1 (two accumulation chains per 8 values) ----
    const uint4* a_row = reinterpret_cast<const uint4*>(s_a);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = (j == lane) ? wv_first : nc_ld_cs_u4(w_row + j);
        uint4 av = a_row[j];
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc0))));
        acc1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc1))));
    }
    const float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        if (row < NG) router[row] = s;
        else latent[row - NG] = nc_f32_to_bf16_dev(s);
    }
}

void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream) {
    ncpdl::launch(k_route_down_fused, dim3((NG + ND + 7) / 8), dim3(256), 0, stream, streams, read_param, norm_w, Wg, Wd, router, latent, NG, ND, eps);
}

__global__ void __launch_bounds__(256) k_rmsnorm_up_fused(const __nv_bfloat16* __restrict__ in, const __nv_bfloat16* __restrict__ nw,
                                                          const __nv_bfloat16* __restrict__ Wu, __nv_bfloat16* __restrict__ out, int N, float eps) {
    constexpr int H = 768, K8 = H / 8;
    __shared__ __align__(16) __nv_bfloat16 s_n[H];
    __shared__ float s_warp[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool valid = row < N;
    const uint4* w_row = nullptr;
    uint4 wv_first = make_uint4(0, 0, 0, 0);
    if (valid) {
        w_row = reinterpret_cast<const uint4*>(Wu + (int64_t)row * H);
        wv_first = nc_ld_cs_u4(w_row + lane);
    }
    ncpdl::trigger();
    ncpdl::wait();
    // ---- identical to k_rmsnorm_tmpl<__nv_bfloat16> (T = 1, 256 threads) ----
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += 256) {
        const float x = nc_bf16_to_f32_dev(in[h]);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_warp[warp] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (warp == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (int h = tid; h < H; h += 256) {
        const float x = nc_bf16_to_f32_dev(in[h]);
        s_n[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(nw[h]));
    }
    __syncthreads();
    if (!valid) return;
    const uint4* a_row = reinterpret_cast<const uint4*>(s_n);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = (j == lane) ? wv_first : nc_ld_cs_u4(w_row + j);
        uint4 av = a_row[j];
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc0))));
        acc1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc1))));
    }
    const float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) out[row] = nc_f32_to_bf16_dev(s);
}

void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream) {
    ncpdl::launch(k_rmsnorm_up_fused, dim3((N + 7) / 8), dim3(256), 0, stream, in, nw, Wu, out, N, eps);
}
