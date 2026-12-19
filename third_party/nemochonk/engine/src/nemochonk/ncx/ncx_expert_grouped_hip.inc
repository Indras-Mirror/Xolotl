// ncx_expert_grouped_hip.inc - AMD (RDNA3 / RDNA3.5 / RDNA4) prefill experts on f16 WMMA, grouped by expert (sp-hip lane). Included by ncx_expert_grouped.inc.
//
// The same plan as the TF32 mma.sync kernels (k_group_pairs sorts the pairs of a chunk by expert into work items of up to 16 pairs of ONE expert): one weight decode per
// expert and token group instead of one per (token, expert) pair. A 16-token activation tile is the A matrix (M = 16), 16 decoded weight rows are the B matrix, the
// result is the 16 x 16 float accumulator of v_wmma_f32_16x16x16_f16 (f16 inputs, f32 accumulation; weights = decoded value x scale rounded to f16, activations rounded to
// f16: 11 mantissa bits against TF32's 10).
//   gfx12 (RDNA4): A / B fragments are 8 halves per lane: lane l holds row (A) / column (B) l % 16 and k = 8 * (l / 16) .. +7; C: 8 floats, token m = 8 * (l / 16) + i, column l % 16.
//   gfx11 (RDNA3, 3.5): A / B fragments are 16 halves per lane (lanes 16..31 repeat lanes 0..15), k = 0..15; C: token m = 2 * i + l / 16, column l % 16 (checked on the RX 7900 XT).
// A lane's 8 consecutive k of a tile are exactly one codec chunk (8 weights of a 256-weight superblock): tile t of a superblock covers chunks 2t and 2t+1, gfx12 lane half h takes
// chunk 2t + h, gfx11 lanes take both. Weights of 64 / 32 consecutive k share one scale, so the scale is applied at decode time (no int accumulators to rescale).
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HAVE_WMMA 1
typedef _Float16 ncx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncx_h16 __attribute__((ext_vector_type(16)));
typedef float ncx_f8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef ncx_h8 ncx_frag;
constexpr int NCX_CPT = 1;  // codec chunks a lane supplies per 16 x 16 tile
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncx_h16 ncx_frag;
constexpr int NCX_CPT = 2;
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 2 * i + h; }
#endif
#endif

constexpr int NCX_WXS1 = 768 + 8;    // halves per activation row in shared memory (w1); 16-byte aligned rows, shifted banks
constexpr int NCX_WXS2 = 1024 + 8;   // w2: one 1024-wide tile of the 4096 activations

// one 16 x 16 tile of one lane: A fragment from the shared tile (row m, k0 + ...), B fragment from the chunk(s) the lane decoded
#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a(const _Float16* xs, int stride, int m, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0), hi = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
__device__ __forceinline__ void ncx_pack8(ncx_frag& b, int off, const float (&w)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[off + j] = (_Float16)w[j];
}
#endif

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p) for the pairs of one expert; grid (4096 / 128, work items), 256 threads (8 warps x 16 weight rows)
__global__ void __launch_bounds__(256) k_expert_w1_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS1];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    if (warp < COLS / 128) {  // warp w owns latent chunk w of every token row
        for (int q = 0; q < NCX_GPC; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            _Float16* xp = &xs[q * NCX_WXS1 + warp * 128 + lane * 4];
            xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        #pragma unroll 1
        for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                ncx_frag b;
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c1, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                const ncx_frag a = ncx_load_a(xs, NCX_WXS1, n, sbi * 256 + kg * 128 + 16 * t, hh);
                c = ncx_wmma(a, b, c);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act; grid (768 / 128, work items), 256 threads; the 4096 activations go through shared memory in 4 tiles of 1024
__global__ void __launch_bounds__(256) k_expert_w2_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS2];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {  // 16 rows x 256 float4
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            _Float16* xp = &xs[q * NCX_WXS2 + c4 * 4];
            xp[0] = (_Float16)v.x; xp[1] = (_Float16)v.y; xp[2] = (_Float16)v.z; xp[3] = (_Float16)v.w;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            #pragma unroll 1
            for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    ncx_frag b;
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c2, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                    const ncx_frag a = ncx_load_a(xs, NCX_WXS2, n, sl * 256 + kg * 128 + 16 * t, hh);
                    c = ncx_wmma(a, b, c);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}
