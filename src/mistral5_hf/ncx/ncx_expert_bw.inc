// ncx_expert_bw.inc - Blackwell sm_120 (RTX 50 / PRO 6000) prefill experts on the block-scaled tensor cores (sp-pp-bw lane).
//
// Included by ncx_expert_grouped.inc and used by its launcher. Same work items as the TF32 path (up to 16 pairs of one expert), but the multiply is the
// warp-level  mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.<A>.<B>.f32.ue8m0  with the WEIGHTS as the A operand
// (16 weight rows per warp tile, decoded once per 32-k block) and the activations of the pairs as the B operand (8 tokens per MMA, two MMAs per decode):
//   - activations: FP8 e4m3 with one UE8M0 (power of two) scale per 32 k and pair (MXFP8), made by k_bw_prep_w1 / k_bw_act;
//   - MXFP4 experts: the pack's own nibbles as e2m1 and the pack's own UE8M0 scale per 32 k and row go straight into the MMA (exact products);
//   - S3_K / E8P experts: the codec values (S3: 2q-7, E8P: the lattice magnitudes with their signs) are small integers = exact e4m3; the non power of two
//     per-64 scale of the superblock (D * sub / 255) is applied in fp32 on the partial sums of two MMAs (unit block scales);
//   - accumulation in fp32.
// Fragment layout (verified on an RTX 5090, tests mma_probe: exact against a host reference):
//   A (16 x 32, row = weight row):  a0 = row g, k 4t..4t+3;  a1 = row g+8, same k;  a2 = row g, k 16+4t..;  a3 = row g+8, k 16+4t..   (g = lane/4, t = lane%4)
//   B (32 x 8,  col = token):       b0 = k 4t..4t+3 of col g;  b1 = k 16+4t..+3 of col g;  an e2m1 value sits in a byte as nibble << 2 (bits 5:2)
//   C: c0,c1 = row g, cols 2t,2t+1;  c2,c3 = row g+8
//   scales: the A scale of row g comes from lane t=0 (byte 0 of its register), that of row g+8 from lane t=1; the B scale of col g from lane t=0.
// The k order inside one MMA is free as long as A and B agree: lane t takes the 8 consecutive k 8t..8t+7 of a 32-block (= codec chunk 4*kb + t, one 32-bit
// load for MXFP4), a0/a1 hold its elements 0..3, a2/a3 elements 4..7, and the B registers the same elements of the token.
// UE8M0 255 (the pack's "zero") is NaN in the hardware: such weight scales are replaced by 0 (2^-127), the product is then below 1e-30.
//
// Used for experts whose both matrices are MXFP4 / S3_K / E8P (ncx_bw_ok); the others stay on the TF32 kernels (their launches skip the BW experts).
// Selected by NCX_BW=1 / the arch table (set_bw_experts); needs the sm_120a image (feature macro below), else the host never selects it.
// Intermediate buffers alias the sc.aq / sc.as scratch of the int8 expert path: per pair p, activations at aq + p * 8192 (768 bytes for w1, 4096 for w2),
// scale bytes at as + p * 128 (24 for w1, 128 for w2); the w1 ones are dead once k_expert_w1 has run, so w2's overwrite them.
#include <cuda_fp8.h>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define NCX_BW_ARCH 1
#endif

__global__ void k_bw_feat(int* out) {
#if defined(NCX_BW_ARCH)
    out[0] = 1;
#else
    out[0] = 0;
#endif
}

template <bool W4A>  // true: A = e2m1 (MXFP4 weights), false: A = e4m3; B = e4m3 in both
__device__ __forceinline__ void bw_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if defined(NCX_BW_ARCH)
    if constexpr (W4A) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    }
#endif
}

// 4 packed nibbles (low 16 bits of w, nibble 0 lowest) -> 4 bytes holding the e2m1 as nibble << 2
__device__ __forceinline__ uint32_t bw_fp4x4(uint32_t w) {
    const uint32_t y = __byte_perm(w, 0u, 0x1100);  // bytes b0 b0 b1 b1
    return ((y << 2) & 0x003C003Cu) | ((y >> 2) & 0x3C003C00u);
}

// UE8M0 weight scales: 255 -> 0 per byte
__device__ __forceinline__ uint32_t bw_fix_scales(uint32_t s) {
    uint32_t t = s & (s >> 4);
    t &= t >> 2;
    t &= t >> 1;
    t &= 0x01010101u;
    return s & ~(t * 255u);
}

// 4 floats per lane (one 8-lane group = one 32-block): scale byte (UE8M0) + 4 e4m3 bytes. Returns the packed fp8.
__device__ __forceinline__ uint32_t bw_quant4(const float (&v)[4], int lane, uint8_t& sbyte) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    int e = 0;
    if (m > 0.f) {
        const uint32_t bits = __float_as_uint(m * (1.0f / 448.0f));
        e = (int)((bits >> 23) & 255u) - 127;
        if (bits & 0x7FFFFFu) ++e;
        e = max(-126, min(126, e));
    }
    sbyte = (uint8_t)(127 + e);
    const float inv = __uint_as_float((uint32_t)(127 - e) << 23);  // 2^-e
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    return (lo & 0xFFFFu) | (hi << 16);
}

// same, plus the residual plane: lo = x - dequant(hi), quantised with a scale 2^-4 smaller (the rounding error of an e4m3 value is at most 16 of its 2^e
// units, i.e. 256 units of 2^(e-4): fits the e4m3 range); the MMA adds hi and lo products into the same accumulators. Scale byte of lo = sbyte - 4.
__device__ __forceinline__ void bw_quant4x(const float (&v)[4], int lane, uint8_t& sbyte, uint32_t& hi, uint32_t& lo) {
    hi = bw_quant4(v, lane, sbyte);
    const float inv = __uint_as_float((uint32_t)(127 - ((int)sbyte - 127)) << 23);  // 2^-e
    float r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((hi >> (8 * i)) & 255u), __NV_E4M3);
        r[i] = (v[i] * inv - __half2float(*reinterpret_cast<const __half*>(&hr))) * 16.0f;
    }
    const uint32_t a = __nv_cvt_float2_to_fp8x2(make_float2(r[0], r[1]), __NV_SATFINITE, __NV_E4M3);
    const uint32_t b = __nv_cvt_float2_to_fp8x2(make_float2(r[2], r[3]), __NV_SATFINITE, __NV_E4M3);
    lo = (a & 0xFFFFu) | (b << 16);
}

// Activation of the first matrix: z (latent, bf16) of the token of every pair, FWHT128 when the expert wants it, quantised per 32 to e4m3 + UE8M0.
// grid: np pairs, 192 threads (6 warps = the 6 chunks of 128). Output per pair: 768 e4m3 bytes at aq + p * 8192, 24 scale bytes at asb + p * 128.
__global__ void __launch_bounds__(192) k_bw_prep_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const __nv_bfloat16* __restrict__ zb,
                                                    int K10, uint8_t* __restrict__ aq, uint8_t* __restrict__ asb, int x2) {
    const int p = pl ? pl[blockIdx.x] : blockIdx.x;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr || !ncx_bw_ok(d)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = p / K10;
    float v[4];
    const __nv_bfloat16* zr = zb + (size_t)t * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    if (d.flags & 1) warp_fwht128(v, lane);
    uint8_t sb;
    uint32_t q, ql = 0;
    if (x2) bw_quant4x(v, lane, sb, q, ql);
    else q = bw_quant4(v, lane, sb);
    *reinterpret_cast<uint32_t*>(aq + (size_t)p * 8192 + warp * 128 + lane * 4) = q;
    if (x2) *reinterpret_cast<uint32_t*>(aq + (size_t)p * 8192 + 4096 + warp * 128 + lane * 4) = ql;
    if ((lane & 7) == 0) asb[(size_t)p * 128 + warp * 4 + (lane >> 3)] = sb;
}

// a = clamped relu^2 of h (+ FWHT128 when the w2 matrix wants it), quantised to e4m3 + UE8M0. grid (32 / 4, np), 128 threads (4 warps = 4 chunks of 128)
// Output per pair: 4096 e4m3 bytes at aq + p * 8192, 128 scale bytes at asb + p * 128.
__global__ void __launch_bounds__(128) k_bw_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const float* __restrict__ h,
                                                float clamp_scale, uint8_t* __restrict__ aq, uint8_t* __restrict__ asb, int x2) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr || !ncx_bw_ok(d)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 4 + warp;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + chunk * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (d.flags & 2) warp_fwht128(v, lane);
    uint8_t sb;
    uint32_t q, ql = 0;
    if (x2) bw_quant4x(v, lane, sb, q, ql);
    else q = bw_quant4(v, lane, sb);
    *reinterpret_cast<uint32_t*>(aq + (size_t)p * 8192 + chunk * 128 + lane * 4) = q;
    if (x2) *reinterpret_cast<uint32_t*>(aq + (size_t)p * 8192 + 4096 + chunk * 128 + lane * 4) = ql;
    if ((lane & 7) == 0) asb[(size_t)p * 128 + chunk * 4 + (lane >> 3)] = sb;
}

// e4m3 bytes of 2q-7 for q = 0..7 (S3_K weights x 2: odd integers -7..7, exact)
#define NCX_BW_S3_LO 0xB8C4CACEu  // q 0..3: -7 -5 -3 -1
#define NCX_BW_S3_HI 0x4E4A4438u  // q 4..7: +1 +3 +5 +7

// decode tables in global memory (built once per pack by k_bw_tabs_init, copied to shared memory by the blocks that need them)
__device__ uint32_t g_bw_s3lut[4096];  // 12-bit index (4 two-bit fields, 4 high bits) -> 4 e4m3 bytes of 2q-7
__device__ uint2 g_bw_e8t[256];        // E8P index -> its 8 lattice magnitudes as e4m3 bytes (small integers, exact)
__global__ void k_bw_tabs_init(const uint8_t* __restrict__ e8p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4096) {
        const uint32_t sel = (uint32_t)(((i & 3) | (((i >> 8) & 1) << 2)) | ((((i >> 2) & 3) | (((i >> 9) & 1) << 2)) << 4) | ((((i >> 4) & 3) | (((i >> 10) & 1) << 2)) << 8) |
                                        ((((i >> 6) & 3) | (((i >> 11) & 1) << 2)) << 12));
        g_bw_s3lut[i] = __byte_perm(NCX_BW_S3_LO, NCX_BW_S3_HI, sel);
    }
    if (i < 256) {
        uint2 r = make_uint2(0, 0);
        if (e8p != nullptr) {
            const uint2 m = *reinterpret_cast<const uint2*>(e8p + (size_t)i * 8);
            uint32_t w[2] = {m.x, m.y}, o[2] = {0, 0};
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2)
                #pragma unroll
                for (int j = 0; j < 4; ++j) o[h2] |= (uint32_t)(__nv_cvt_float_to_fp8((float)((w[h2] >> (8 * j)) & 255u), __NV_SATFINITE, __NV_E4M3) & 255) << (8 * j);
            r = make_uint2(o[0], o[1]);
        }
        g_bw_e8t[i] = r;
    }
}

constexpr int NCX_BW_RT = 2;  // 16-row weight tiles per warp (the activation tile of a block is reused by 2 x 8 x 16 = 256 weight rows)
constexpr int NCX_BW_ROWS_PER_BLOCK = 8 * 16 * NCX_BW_RT;

// W1 (W2 = false): h[p][r] = dot(row r of w1 (4096 x 768), x_p);  W2 = true: y[p][r] = dot(row r of w2 (768 x 4096), a_p). One launch per codec CODEC
// (the work items of experts with another codec in this matrix return at once). grid (ROWS / 256, work items), 256 threads.
template <int CODEC, bool W2>
__global__ void __launch_bounds__(256) k_bw_mm(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                               const int* __restrict__ wl_c, const int* __restrict__ ng, const uint8_t* __restrict__ aq, const uint8_t* __restrict__ asb,
                                               float* __restrict__ out, int x2) {
    constexpr int RT = NCX_BW_RT;
    constexpr int ROWS = W2 ? 768 : 4096, COLS = W2 ? 4096 : 768, TK = W2 ? 512 : 768, NKT = COLS / TK, KBT = TK / 32, XP = TK + 32;
    constexpr int SBB = CODEC == DC_E8P ? 70 : 102;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || (W2 ? d.c2 : d.c1) != CODEC || !ncx_bw_ok(d)) return;
    __shared__ __align__(16) uint8_t xa[2 * 16 * XP];  // hi plane, then the residual plane (x2)
    __shared__ __align__(16) uint8_t xsm[16 * 32];
    __shared__ __align__(16) uint32_t tabs[CODEC == DC_S3 ? 4096 : (CODEC == DC_E8P ? 512 : 4)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (CODEC == DC_S3) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(tabs)[tid + 256 * i] = reinterpret_cast<const uint4*>(g_bw_s3lut)[tid + 256 * i];
    } else if constexpr (CODEC == DC_E8P) {
        reinterpret_cast<uint2*>(tabs)[tid] = g_bw_e8t[tid];
    }
    const uint8_t* base = d.base + (W2 ? d.w2off : 0);
    int rowA[RT], rowB[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        rowA[r] = blockIdx.x * NCX_BW_ROWS_PER_BLOCK + r * 128 + warp * 16 + g;
        rowB[r] = rowA[r] + 8;
    }
    const uint8_t *wA[RT], *wB[RT], *srow[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        if constexpr (CODEC == DC_MX) {
            wA[r] = base + (size_t)rowA[r] * (COLS / 2) + 4 * t;
            wB[r] = base + (size_t)rowB[r] * (COLS / 2) + 4 * t;
            srow[r] = base + (size_t)ROWS * (COLS / 2) + (size_t)((t & 1) ? rowB[r] : rowA[r]) * (COLS / 32);
        } else {
            wA[r] = base + (size_t)rowA[r] * (COLS / 256) * SBB;
            wB[r] = base + (size_t)rowB[r] * (COLS / 256) * SBB;
            srow[r] = nullptr;
        }
    }
    const uint8_t* xr0 = xa + g * XP + 8 * t;        // token g of tile 0
    const uint8_t* xr1 = xa + (g + 8) * XP + 8 * t;  // token g+8 of tile 1
    const uint8_t* xl0 = xr0 + 16 * XP;              // the same in the residual plane
    const uint8_t* xl1 = xr1 + 16 * XP;
    float c[RT][2][4];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) c[r][nt][e] = 0.f;
    const bool two = cnt > 8;
    #pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        for (int i = tid; i < 16 * (TK / 16); i += 256) {
            const int q = i / (TK / 16), c4 = i % (TK / 16);
            uint4 v = make_uint4(0, 0, 0, 0);
            uint4 vl = make_uint4(0, 0, 0, 0);
            if (q < cnt) {
                const uint8_t* ap = aq + (size_t)order[s0 + q] * 8192 + kt * TK + c4 * 16;
                v = *reinterpret_cast<const uint4*>(ap);
                if (x2) vl = *reinterpret_cast<const uint4*>(ap + 4096);
            }
            *reinterpret_cast<uint4*>(xa + q * XP + c4 * 16) = v;
            if (x2) *reinterpret_cast<uint4*>(xa + (16 + q) * XP + c4 * 16) = vl;
        }
        if (tid < 32) {
            const int q = tid >> 1, c2 = tid & 1;
            uint4 v = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(asb + (size_t)order[s0 + q] * 128 + kt * KBT + c2 * 16);
            *reinterpret_cast<uint4*>(xsm + q * 32 + c2 * 16) = v;
        }
        __syncthreads();
        if constexpr (CODEC == DC_MX) {
            #pragma unroll 1
            for (int k4 = 0; k4 < KBT / 4; ++k4) {
                const int kbg = kt * KBT + k4 * 4;
                uint32_t wa[RT][4], wb[RT][4], sw[RT];
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wa[r][j] = *reinterpret_cast<const uint32_t*>(wA[r] + (kbg + j) * 16);
                        wb[r][j] = *reinterpret_cast<const uint32_t*>(wB[r] + (kbg + j) * 16);
                    }
                    sw[r] = bw_fix_scales(*reinterpret_cast<const uint32_t*>(srow[r] + kbg));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kb = k4 * 4 + j;
                    const uint2 x0 = *reinterpret_cast<const uint2*>(xr0 + kb * 32);
                    const uint32_t sb0 = xsm[g * 32 + kb];
                    uint2 x1 = make_uint2(0, 0), y0 = make_uint2(0, 0), y1 = make_uint2(0, 0);
                    uint32_t sb1 = 0x7f;
                    if (two) {
                        x1 = *reinterpret_cast<const uint2*>(xr1 + kb * 32);
                        sb1 = xsm[(g + 8) * 32 + kb];
                    }
                    if (x2) {
                        y0 = *reinterpret_cast<const uint2*>(xl0 + kb * 32);
                        if (two) y1 = *reinterpret_cast<const uint2*>(xl1 + kb * 32);
                    }
                    const uint32_t tl0 = sb0 > 4u ? sb0 - 4u : 0u, tl1 = sb1 > 4u ? sb1 - 4u : 0u;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        const uint32_t a0 = bw_fp4x4(wa[r][j] & 0xFFFFu), a1 = bw_fp4x4(wb[r][j] & 0xFFFFu), a2 = bw_fp4x4(wa[r][j] >> 16), a3 = bw_fp4x4(wb[r][j] >> 16);
                        const uint32_t sa = (sw[r] >> (8 * j)) & 255u;
                        bw_mma<true>(c[r][0], a0, a1, a2, a3, x0.x, x0.y, sa, sb0);
                        if (two) bw_mma<true>(c[r][1], a0, a1, a2, a3, x1.x, x1.y, sa, sb1);
                        if (x2) {
                            bw_mma<true>(c[r][0], a0, a1, a2, a3, y0.x, y0.y, sa, tl0);
                            if (two) bw_mma<true>(c[r][1], a0, a1, a2, a3, y1.x, y1.y, sa, tl1);
                        }
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int grp = 0; grp < KBT / 2; ++grp) {  // 64 weights = 2 blocks of 32 = one sub-scale of the superblock
                const int kbg = kt * KBT + grp * 2;
                const int sbi = kbg >> 3, kbl = kbg & 7;
                float effA[RT], effB[RT];
                const uint8_t *sA[RT], *sB[RT];
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    sA[r] = wA[r] + (size_t)sbi * SBB;
                    sB[r] = wB[r] + (size_t)sbi * SBB;
                    const float sc = CODEC == DC_S3 ? (0.5f / 255.0f) : (1.0f / 255.0f);
                    effA[r] = ld_half_le(sA[r]) * (float)sA[r][2 + (kbl >> 1)] * sc;
                    effB[r] = ld_half_le(sB[r]) * (float)sB[r][2 + (kbl >> 1)] * sc;
                }
                float tmp[RT][2][4];
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) tmp[r][nt][e] = 0.f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int kb = grp * 2 + j;
                    const int ch = (kbl + j) * 4 + t;  // 8-weight chunk of the superblock
                    uint32_t ra[RT], ha[RT], rb[RT], hb[RT];
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        ra[r] = *reinterpret_cast<const uint16_t*>(sA[r] + 6 + 2 * ch);
                        rb[r] = *reinterpret_cast<const uint16_t*>(sB[r] + 6 + 2 * ch);
                        if constexpr (CODEC == DC_S3) {
                            ha[r] = sA[r][70 + ch];
                            hb[r] = sB[r][70 + ch];
                        }
                    }
                    const uint2 x0 = *reinterpret_cast<const uint2*>(xr0 + kb * 32);
                    const uint32_t sb0 = xsm[g * 32 + kb];
                    uint2 x1 = make_uint2(0, 0), y0 = make_uint2(0, 0), y1 = make_uint2(0, 0);
                    uint32_t sb1 = 0x7f;
                    if (two) {
                        x1 = *reinterpret_cast<const uint2*>(xr1 + kb * 32);
                        sb1 = xsm[(g + 8) * 32 + kb];
                    }
                    if (x2) {
                        y0 = *reinterpret_cast<const uint2*>(xl0 + kb * 32);
                        if (two) y1 = *reinterpret_cast<const uint2*>(xl1 + kb * 32);
                    }
                    const uint32_t tl0 = sb0 > 4u ? sb0 - 4u : 0u, tl1 = sb1 > 4u ? sb1 - 4u : 0u;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        uint32_t a0, a1, a2, a3;
                        if constexpr (CODEC == DC_S3) {
                            a0 = tabs[(ra[r] & 0xFFu) | ((ha[r] & 0xFu) << 8)];
                            a2 = tabs[((ra[r] >> 8) & 0xFFu) | ((ha[r] >> 4) << 8)];
                            a1 = tabs[(rb[r] & 0xFFu) | ((hb[r] & 0xFu) << 8)];
                            a3 = tabs[((rb[r] >> 8) & 0xFFu) | ((hb[r] >> 4) << 8)];
                        } else {
                            const uint2 ma = *reinterpret_cast<const uint2*>(&tabs[2 * (ra[r] & 255u)]), mb = *reinterpret_cast<const uint2*>(&tabs[2 * (rb[r] & 255u)]);
                            const uint32_t sga = ra[r] >> 8, sgb = rb[r] >> 8;
                            a0 = ma.x | ((((sga & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a2 = ma.y | (((((sga >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a1 = mb.x | ((((sgb & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a3 = mb.y | (((((sgb >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                        }
                        bw_mma<false>(tmp[r][0], a0, a1, a2, a3, x0.x, x0.y, 0x7f7f7f7fu, sb0);
                        if (two) bw_mma<false>(tmp[r][1], a0, a1, a2, a3, x1.x, x1.y, 0x7f7f7f7fu, sb1);
                        if (x2) {
                            bw_mma<false>(tmp[r][0], a0, a1, a2, a3, y0.x, y0.y, 0x7f7f7f7fu, tl0);
                            if (two) bw_mma<false>(tmp[r][1], a0, a1, a2, a3, y1.x, y1.y, 0x7f7f7f7fu, tl1);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        c[r][nt][0] = fmaf(tmp[r][nt][0], effA[r], c[r][nt][0]);
                        c[r][nt][1] = fmaf(tmp[r][nt][1], effA[r], c[r][nt][1]);
                        c[r][nt][2] = fmaf(tmp[r][nt][2], effB[r], c[r][nt][2]);
                        c[r][nt][3] = fmaf(tmp[r][nt][3], effB[r], c[r][nt][3]);
                    }
            }
        }
    }
    // C: c[r][nt][0,1] = weight row rowA[r], tokens nt*8 + 2t, +1; c[r][nt][2,3] = weight row rowB[r]
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int slot = nt * 8 + 2 * t + e;
            if (slot < cnt) {
                float* o = out + (size_t)order[s0 + slot] * ROWS;
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    o[rowA[r]] = c[r][nt][e];
                    o[rowB[r]] = c[r][nt][2 + e];
                }
            }
        }
}
