// Provenance: own code (sp-pp lane, no llama.cpp or ggml code); the mma.sync operand lists follow the PTX ISA syntax.
// ncx_expert_grouped_i8.inc - INT8 tensor-core prefill experts (sp-pp lane, 12-19). Included by ncx_expert_grouped.inc (NVIDIA only).
//
// The TF32 grouped kernels (k_expert_w1_m / k_expert_w2_m) decode every weight to float and convert six operands per m16n8k8 mma with cvt.rna.tf32, so
// they are ALU bound, not tensor bound. Here the weights are decoded to exact int8 (MXFP4: 2 x E2M1; S3_K: 2q - 7; E8P: signed lattice magnitudes), the
// activations are quantised once per (pair, 128-block) to int8 (one plane, or two planes hi * 256 + lo for X16), and the product runs on mma.sync
// m16n8k32 s8 (sm_80+): 4x the TF32 tensor rate, and no per-operand conversion.
//   * The WEIGHTS are the A operand (16 rows per warp), the activations of up to 16 pairs (two n-tiles of 8) the B operand. C then holds weight rows in
//     its row index, so the per-row weight scale is the one the lane loaded for its own A rows, no shuffle.
//   * k order: lane (g, t) of step r owns the 8 weights of chunk c = t + 4r (the codecs' own layout, as in the TF32 kernels); the k slots of an mma are
//     the 32 weights of the step, which is exactly one MXFP4 scale group (32) / half of an S3_K / E8P scale group (64). The int32 accumulators of two
//     steps are chained for the 64-groups.
//   * Per step: mma -> (float) int32 * row scale -> block accumulator; per 128-block: block accumulator * activation scale -> output accumulator.
// The activation scale is per (pair, 128 values), the same granularity as the decode path's int8 experts (ncx_sm86_experts.cuh), whose golden passes.
// Pipeline: k_group_pairs -> k_i8_w1 (latent quantised in the prologue) -> k_expert_act_q (relu^2, H-transform, quantisation of the 4096 w1 outputs)
//           -> k_i8_w2.
// Selected by g_grouped_i8 (0 = TF32 grouped, 1 = int8 activation plane, 2 = two planes); needs sc.aq / sc.as (the decode path's activation scratch).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

__device__ __forceinline__ void mma_s8_m16n8k32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// the 8 weights of one chunk -> two int8x4 words (k slots 0..3 and 4..7)
template <int C>
__device__ __forceinline__ void i8_dec(const SbRaw& r, const uint32_t* lut, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == DC_MX) {
        w0 = (uint32_t)sm86q::mx4_i8(r.a);
        w1 = (uint32_t)sm86q::mx4_i8(r.a >> 16);
    } else if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = lut[(r.a & 0xFFu) | ((r.b & 0xFu) << 8)];
        w1 = lut[((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8)];
    }
}
template <int C>
__device__ __forceinline__ float i8_wscale(const SbRaw& r) {
    return C == DC_E8P ? r.eff : 0.5f * r.eff;  // MXFP4 / S3_K ints are 2x the value
}

// One 256-weight superblock `sbi` of the rows r0g (= row g) and r0g + 8 of a warp, against NT n-tiles (8 pairs each) of staged int8 activations.
//   xh / xl   : smem planes, row stride xs (bytes), token row = n * 8 + g, tile-local k of this superblock = kloc
//   xsc       : smem [token][8] activation scales, block b = sblk + (r >> 2)
template <int C, bool X16, int NT>
__device__ __forceinline__ void i8_sb(const uint8_t* __restrict__ base, int rows, int K, int row0, int sbi, int g, int t, const uint32_t* lut,
                                      const uint8_t* e8p, const int8_t* xh, const int8_t* xl, int xs, int kloc, const float* xsc, int sblk, int ntl,
                                      float (&acc)[NT][4]) {
    SbRaw ra[8], rb[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sb_load1(C, base, rows, K, row0, sbi, t + 4 * r, ra[r]);
        sb_load1(C, base, rows, K, row0 + 8, sbi, t + 4 * r, rb[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sb_load2(C, ra[r], e8p);
        sb_load2(C, rb[r], e8p);
    }
    float blk[NT][4];
    int ch[NT][4], cl[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { blk[n][j] = 0.f; ch[n][j] = 0; cl[n][j] = 0; }
    constexpr bool GRP2 = C != DC_MX;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint32_t wa0, wa1, wb0, wb1;
        i8_dec<C>(ra[r], lut, wa0, wa1);
        i8_dec<C>(rb[r], lut, wb0, wb1);
        const bool first = !GRP2 || (r & 1) == 0;
        const bool last = !GRP2 || (r & 1) == 1;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n < ntl) {
                const int off = (n * 8 + g) * xs + kloc + 32 * r + 8 * t;
                if (first) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { ch[n][j] = 0; cl[n][j] = 0; }
                }
                const int2 bh = *reinterpret_cast<const int2*>(xh + off);
                mma_s8_m16n8k32(ch[n], wa0, wb0, wa1, wb1, (uint32_t)bh.x, (uint32_t)bh.y);
                if constexpr (X16) {
                    const int2 bl = *reinterpret_cast<const int2*>(xl + off);
                    mma_s8_m16n8k32(cl[n], wa0, wb0, wa1, wb1, (uint32_t)bl.x, (uint32_t)bl.y);
                }
                if (last) {
                    const float fa = i8_wscale<C>(ra[r]), fb = i8_wscale<C>(rb[r]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int iv = X16 ? ch[n][j] * 256 + cl[n][j] : ch[n][j];
                        blk[n][j] = fmaf((float)iv, j < 2 ? fa : fb, blk[n][j]);
                    }
                }
            }
        }
        if ((r & 3) == 3) {
            const int b = sblk + (r >> 2);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const float s0 = xsc[(n * 8 + 2 * t) * 8 + b], s1 = xsc[(n * 8 + 2 * t + 1) * 8 + b];
                    acc[n][0] = fmaf(blk[n][0], s0, acc[n][0]);
                    acc[n][1] = fmaf(blk[n][1], s1, acc[n][1]);
                    acc[n][2] = fmaf(blk[n][2], s0, acc[n][2]);
                    acc[n][3] = fmaf(blk[n][3], s1, acc[n][3]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) blk[n][j] = 0.f;
            }
        }
    }
}

constexpr int NCX_I8_XS1 = 768 + 32;    // row stride (bytes) of the staged latent: = 32 mod 128, so a half-warp's int2 loads (4 rows x 32 B) hit 32 distinct banks
constexpr int NCX_I8_XS2 = 1024 + 32;   // the same for one 1024-wide tile of the second matrix's input

// W1: h[p][r] = dot(row r of w1 (4096 x 768), z_p), grid (4096 / 128, work items), 256 threads (8 warps x 16 rows). Dynamic smem: planes + scales.
template <bool X16, int NT>
__global__ void __launch_bounds__(256) k_i8_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ zq, const float* __restrict__ zs,
                                                const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768, PLANE = (8 * NT) * NCX_I8_XS1;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm1[];
    __shared__ __align__(16) uint32_t lut[4096];
    int8_t* xh = sm1;
    int8_t* xl = sm1 + (X16 ? PLANE : 0);
    float* xsc = reinterpret_cast<float*>(sm1 + (X16 ? 2 : 1) * PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (d.c1 == DC_S3) sm86q::init_s3_lut(lut);
    {   // the latents were quantised once per token (k_zq, both with and without the H-transform); here they are only copied
        const int var = d.flags & 1;
        for (int i = threadIdx.x; i < (8 * NT) * 48; i += 256) {
            const int q = i / 48, c16 = i - q * 48;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* zp = zq + ((size_t)(order[s0 + q] / K10) * 2 + var) * 1536 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(zp);
                if constexpr (X16) vl = *reinterpret_cast<const uint4*>(zp + 768);
            }
            *reinterpret_cast<uint4*>(xh + q * NCX_I8_XS1 + c16 * 16) = vh;
            if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * NCX_I8_XS1 + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[q * 8 + j] = q < cnt ? zs[((size_t)(order[s0 + q] / K10) * 2 + var) * 8 + j] : 1.0f;
        }
    }
    __syncthreads();
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.f;
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        if (d.c1 == DC_MX) i8_sb<DC_MX, X16, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else if (d.c1 == DC_E8P) i8_sb<DC_E8P, X16, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else i8_sb<DC_S3, X16, NT>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
    }
    // c0,c1 = row g, tokens 2t, 2t+1; c2,c3 = row g + 8
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * t + (j & 1);
            if (q < cnt) h[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
}

// relu^2 of the w1 outputs, H-transform when the second matrix is rotated, quantisation per 128 -> aq[p][plane][4096], as[p][32]; grid (4096 / 512, pairs), 128 threads
template <bool X16>
__global__ void __launch_bounds__(128) k_expert_act_q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const float* __restrict__ h,
                                                       float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 4 + warp;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + chunk * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (d.flags & 2) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<X16>(v, sc, wh, wl);
    int8_t* ap = aq + (size_t)p * 8192;
    *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
    if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p); grid (768 / 128, work items), 256 threads; the input is staged in tiles of 1024
template <bool X16, int NT>
__global__ void __launch_bounds__(256) k_i8_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                                const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, PLANE = (8 * NT) * NCX_I8_XS2;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm2[];
    __shared__ __align__(16) uint32_t lut[4096];
    int8_t* xh = sm2;
    int8_t* xl = sm2 + (X16 ? PLANE : 0);
    float* xsc = reinterpret_cast<float*>(sm2 + (X16 ? 2 : 1) * PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (d.c2 == DC_S3) sm86q::init_s3_lut(lut);
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < (8 * NT) * 64; i += 256) {  // 16 rows x 64 uint4 per plane
            const int q = i >> 6, c16 = i & 63;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* ap = aq + (size_t)order[s0 + q] * 8192 + kt * 1024 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(ap);
                if constexpr (X16) vl = *reinterpret_cast<const uint4*>(ap + 4096);
            }
            *reinterpret_cast<uint4*>(xh + q * NCX_I8_XS2 + c16 * 16) = vh;
            if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * NCX_I8_XS2 + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[q * 8 + j] = q < cnt ? asc[(size_t)order[s0 + q] * 32 + kt * 8 + j] : 1.0f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int sbi = kt * 4 + s;
            if (d.c2 == DC_MX) i8_sb<DC_MX, X16, NT>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
            else if (d.c2 == DC_E8P) i8_sb<DC_E8P, X16, NT>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
            else i8_sb<DC_S3, X16, NT>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
        }
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * t + (j & 1);
            if (q < cnt) y[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
}

// latent quantisation once per token: variant 0 plain, variant 1 with the H-transform (the expert's flag bit 0 picks); zq[tok][var][plane][768], zs[tok][var][8]; grid ntok, 192 threads
template <bool X16>
__global__ void __launch_bounds__(192) k_zq(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v0[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v0[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int var = 0; var < 2; ++var) {
        float v[4] = {v0[0], v0[1], v0[2], v0[3]};
        if (var) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, sc, wh, wl);
        int8_t* o = zq + ((size_t)tok * 2 + var) * 1536;
        *reinterpret_cast<uint32_t*>(o + warp * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(o + 768 + warp * 128 + lane * 4) = wl;
        if (lane == 0) zs[((size_t)tok * 2 + var) * 8 + warp] = sc;
    }
}
static int8_t* g_zq = nullptr;
static float* g_zs = nullptr;
static int g_zq_cap = 0;

static int g_grouped_i8 = 0;  // 0 = TF32 grouped experts, 1 = int8 activation plane, 2 = two planes (hi * 256 + lo); arch table / NCX_GROUPED_I8

template <bool X16, int NT>
static void launch_i8_chain(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc,
                            const int* order, const int* wl_e, const int* wl_s, const int* wl_c, const int* ng, int need2, cudaStream_t st) {
    const size_t smem1 = (size_t)(X16 ? 2 : 1) * (8 * NT) * NCX_I8_XS1 + (8 * NT) * 8 * sizeof(float);
    const size_t smem2 = (size_t)(X16 ? 2 : 1) * (8 * NT) * NCX_I8_XS2 + (8 * NT) * 8 * sizeof(float);
    static bool attr_set = false;
    if (!attr_set) {
        attr_set = true;
        cudaFuncSetAttribute(k_i8_w1<X16, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
        cudaFuncSetAttribute(k_i8_w2<X16, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
    }
    if (g_cur_T > g_zq_cap) {
        if (g_zq) { cudaFree(g_zq); cudaFree(g_zs); }
        g_zq_cap = std::max(g_cur_T, 1024);
        if (cudaMalloc(&g_zq, (size_t)g_zq_cap * 3072) != cudaSuccess || cudaMalloc(&g_zs, (size_t)g_zq_cap * 64) != cudaSuccess) { std::fprintf(stderr, "ncx: grouped i8 latent scratch alloc failed\n"); std::abort(); }
    }
    k_zq<X16><<<g_cur_T, 192, 0, st>>>(sc.z, g_zq, g_zs);
    k_i8_w1<X16, NT><<<dim3(4096 / 128, need2), 256, smem1, st>>>(tab, order, wl_e, wl_s, wl_c, ng, g_zq, g_zs, e8p, K10, sc.h);
    if (g_probe) g_probe("x_w1");
    k_expert_act_q<X16><<<dim3(4096 / 512, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
    k_i8_w2<X16, NT><<<dim3(768 / 128, need2), 256, smem2, st>>>(tab, order, wl_e, wl_s, wl_c, ng, sc.aq, sc.as, e8p, sc.y);
    if (g_probe) g_probe("x_w2");
}
