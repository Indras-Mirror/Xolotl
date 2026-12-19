// Provenance: own code (nc-spark / sp-pp lanes, no llama.cpp or ggml code); the mma.sync operand lists follow the PTX ISA syntax (the same operand syntax every CUDA tensor-core wrapper uses).
// ncx_expert_grouped.inc - prefill path of the routed experts on tensor cores: one weight decode per EXPERT, not per (token, expert) pair
// (nc-spark lane).
//
// Included by ncx_kernels.cu before launch_expert_pairs. With a chunk of T tokens (T*10 pairs, ~10 per expert at T = 512) the per-pair kernels
// read and decode every expert slab once for each token that chose it. At T = 512 the w1 + w2 kernels were 87 % of the prefill time on the GB10
// (4.9 of 5.7 ms/token, 183 tok/s) and they are bound by the decode and fma work, not by the loads (a first version that only shared the loads
// between the pairs of an expert was not faster). Here:
//   k_group_pairs   counting-sorts the pairs by expert into work items of up to 16 pairs of one expert (one block);
//   k_expert_w1_m   a warp owns 8 weight rows; its lane (g, t) decodes chunks t, t+4, ... of row g (8 weights each, the codecs' own layout) and feeds
//                   them straight into mma.sync m16n8k8 TF32 with the 16 token rows as the A matrix; the k order is permuted the same way for A and
//                   B (slot t of a step = element e of chunk t+4r, slot t+4 = element e+1), so no data moves between lanes;
//   k_expert_act    (existing) clamped relu^2 and the optional H-transform of the w1 output;
//   k_expert_w2_m   the same for w2 with K = 4096 in tiles of 1024 held in shared memory.
// TF32 inputs (10 mantissa bits) with fp32 accumulation: not bit-identical to the fp32 per-pair kernels; checked by the golden top-1 / KL.
// Selected by the arch table (grouped_prefill; GB10 on); NCX_NO_GROUPED=1 / NCX_GROUPED=1 override.
#define NCX_GPC 16  // pairs per work item = the M of the mma

#if !defined(STRATA_USE_HIP)
#include "ncx_expert_bw.inc"  // sp-pp-bw: sm_120 block-scaled MXFP4 kernels (selected by g_bw_on in the launcher below)
#include "ncx_expert_bw_big.inc"  // sp-basalt-pp: the same kernels for up to 64 pairs of an expert per CTA (big chunks)
__device__ __forceinline__ uint32_t to_tf32(float x) {
    uint32_t r;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
    r = 0;  // the grouped path is gated off below sm_80 by the arch table
#endif
    return r;
}
__device__ __forceinline__ void mma_tf32_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
#endif  // !STRATA_USE_HIP
// the 8 weights of one chunk (lane's share of a superblock), scaled
__device__ __forceinline__ void sb_decode8(int code, const SbRaw& r, float (&w)[8]) {
    if (code == DC_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (r.a >> (8 * j)) & 0xFFu;
            w[2 * j] = e2m1_val(byte & 15) * r.eff;
            w[2 * j + 1] = e2m1_val(byte >> 4) * r.eff;
        }
    } else if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t mw[2] = {r.b, r.c};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mag = (float)((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
            w[k] = (((sg >> k) & 1u) ? -mag : mag) * r.eff;
        }
    } else {  // S3_K
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
            w[k] = ((float)q - 3.5f) * r.eff;
        }
    }
}

template <int GPCV>
__global__ void k_group_pairs_t(const int* __restrict__ ids, const int* __restrict__ pl, int np, int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s,
                              int* __restrict__ wl_c, int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) atomicAdd(&cnt[ids[pl ? pl[i] : i]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + GPCV - 1) / GPCV;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {  // sp-trunk: pl (pool mode) lists the pairs of the experts that are resident in this group; order keeps pair ids
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * GPCV < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * GPCV;
            wl_c[g] = min(GPCV, c - k * GPCV);
        }
    }
}

#if !defined(STRATA_USE_HIP)
constexpr int NCX_XST1 = 768 + 4;    // smem row stride of the w1 activations (floats)
constexpr int NCX_XST2 = 1024 + 4;   // smem row stride of one w2 activation tile

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p) for the pairs p of one expert; grid (4096 / 64, work items), 256 threads; dynamic smem 16 * NCX_XST1 floats
__global__ void __launch_bounds__(256) k_expert_w1_m(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h, int skip_mx) {
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) float xs[];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (skip_mx && ncx_bw_ok(d)) return;  // sp-pp-bw: done by k_bw_mm<.., false>
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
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
            *reinterpret_cast<float4*>(&xs[q * NCX_XST1 + warp * 128 + lane * 4]) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    __syncthreads();
    const int row = blockIdx.x * 64 + warp * 8 + g;  // weight row of this lane's B column
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        SbRaw rr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, t + 4 * r, rr[r]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) sb_load2(d.c1, rr[r], e8p);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w[8];
            sb_decode8(d.c1, rr[r], w);
            #pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const int k = sbi * 256 + 8 * (t + 4 * r) + e;
                const float2 x0 = *reinterpret_cast<const float2*>(&xs[g * NCX_XST1 + k]);
                const float2 x1 = *reinterpret_cast<const float2*>(&xs[(g + 8) * NCX_XST1 + k]);
                mma_tf32_m16n8k8(c, to_tf32(x0.x), to_tf32(x1.x), to_tf32(x0.y), to_tf32(x1.y), to_tf32(w[e]), to_tf32(w[e + 1]));
            }
        }
    }
    // c0,c1 = token g, weight rows 2t, 2t+1 of this warp's 8; c2,c3 = token g+8
    const int rbase = blockIdx.x * 64 + warp * 8 + 2 * t;
    if (g < cnt) {
        const int p = order[s0 + g];
        *reinterpret_cast<float2*>(&h[(size_t)p * ROWS + rbase]) = make_float2(c[0], c[1]);
    }
    if (g + 8 < cnt) {
        const int p = order[s0 + g + 8];
        *reinterpret_cast<float2*>(&h[(size_t)p * ROWS + rbase]) = make_float2(c[2], c[3]);
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act; grid (768 / 64, work items), 256 threads; dynamic smem 16 * NCX_XST2 floats
__global__ void __launch_bounds__(256) k_expert_w2_m(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y, int skip_mx) {
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) float xs[];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    if (skip_mx && ncx_bw_ok(d)) return;  // sp-pp-bw: done by k_bw_mm<.., true>
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row = blockIdx.x * 64 + warp * 8 + g;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {  // 16 rows x 256 float4
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            *reinterpret_cast<float4*>(&xs[q * NCX_XST2 + c4 * 4]) = v;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            SbRaw rr[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) sb_load1(d.c2, base, ROWS, COLS, row, sbi, t + 4 * r, rr[r]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) sb_load2(d.c2, rr[r], e8p);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float w[8];
                sb_decode8(d.c2, rr[r], w);
                #pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    const int k = sl * 256 + 8 * (t + 4 * r) + e;
                    const float2 x0 = *reinterpret_cast<const float2*>(&xs[g * NCX_XST2 + k]);
                    const float2 x1 = *reinterpret_cast<const float2*>(&xs[(g + 8) * NCX_XST2 + k]);
                    mma_tf32_m16n8k8(c, to_tf32(x0.x), to_tf32(x1.x), to_tf32(x0.y), to_tf32(x1.y), to_tf32(w[e]), to_tf32(w[e + 1]));
                }
            }
        }
    }
    const int rbase = blockIdx.x * 64 + warp * 8 + 2 * t;
    if (g < cnt) {
        const int p = order[s0 + g];
        *reinterpret_cast<float2*>(&y[(size_t)p * ROWS + rbase]) = make_float2(c[0], c[1]);
    }
    if (g + 8 < cnt) {
        const int p = order[s0 + g + 8];
        *reinterpret_cast<float2*>(&y[(size_t)p * ROWS + rbase]) = make_float2(c[2], c[3]);
    }
}

#include "ncx_expert_grouped_i8.inc"

#else
#include "ncx_expert_grouped_hip.inc"
#endif  // !STRATA_USE_HIP

struct GroupedScratch {
    int* order = nullptr;
    int* wl = nullptr;  // wl_e | wl_s | wl_c, each cap2 ints
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};
static GroupedScratch g_gs;
static bool g_grouped_attr = false;

// true when the grouped path ran
static bool launch_expert_pairs_grouped(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                        ExpertScratch& sc, cudaStream_t st) {
    // The choice must not depend on how many pairs one launch holds (pool prefill splits a chunk into resident / scratch groups whose sizes change with the pool state):
    // that made the same pair TF32 in one run and dp4a in another (plain vs drafted prefill, golden md5). Rows of the call decide: chunks of >= 32 rows only, never decode windows.
    if (!g_grouped_on || g_cur_T < NCX_GROUPED_MIN_T || np < 1 || np > (1 << 20) || g_expert_mode != 0 || sc.a == nullptr) return false;
    const int need2 = 512 + (np + NCX_GPC - 1) / NCX_GPC;
    if (np > g_gs.cap || need2 > g_gs.cap2) {
        if (g_gs.order) { cudaFree(g_gs.order); cudaFree(g_gs.wl); cudaFree(g_gs.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + NCX_GPC - 1) / NCX_GPC;
        if (cudaMalloc(&g_gs.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&g_gs.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&g_gs.ng, 4) != cudaSuccess) {
            (void)cudaGetLastError();
            g_gs = GroupedScratch{};
            return false;
        }
        g_gs.cap = cap;
        g_gs.cap2 = cap2;
    }
#if defined(STRATA_USE_HIP)
    const size_t smem1 = 0, smem2 = 0;  // the WMMA kernels keep their half-precision activation tiles in static shared memory
#else
    const size_t smem1 = (size_t)NCX_GPC * NCX_XST1 * sizeof(float), smem2 = (size_t)NCX_GPC * NCX_XST2 * sizeof(float);
    if (!g_grouped_attr) {
        cudaFuncSetAttribute(k_expert_w1_m, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
        cudaFuncSetAttribute(k_expert_w2_m, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
        g_grouped_attr = true;
    }
#endif
    { static bool said = false; if (!said) { said = true; std::fprintf(stderr, "[ncx] grouped prefill experts active (%s)\n",
#if defined(STRATA_USE_HIP)
        "AMD f16 WMMA"
#else
        "TF32 mma"
#endif
        ); } }
    const int* wl_e = g_gs.wl;
    const int* wl_s = g_gs.wl + g_gs.cap2;
    const int* wl_c = g_gs.wl + 2 * g_gs.cap2;
    if (g_probe) g_probe("x_prep");
#if !defined(STRATA_USE_HIP)
    // sp-pp-bw: experts with MXFP4 in both matrices go to the sm_120 block-scaled MMA kernels (fp8 activations in sc.aq / sc.as), the rest stays on TF32 below
    const bool bw = g_bw_on && sc.aq != nullptr && sc.as != nullptr;
    uint8_t* aq8 = reinterpret_cast<uint8_t*>(sc.aq);
    uint8_t* as8 = reinterpret_cast<uint8_t*>(sc.as);
    if (!bw && g_grouped_i8 > 0 && sc.aq != nullptr && sc.as != nullptr) {  // sp-pp: INT8 mma path; work items of 8 * nt pairs (nt n-tiles share one weight decode)
        static const int nt_env = std::getenv("NCX_I8_NT") ? std::atoi(std::getenv("NCX_I8_NT")) : 0;
        int nt = nt_env > 0 ? nt_env : (g_cur_T < 768 ? 2 : 4);  // 4 n-tiles (32 pairs per item): kbench 5090 T=1024 1212 us vs 1684 (2) vs 1752 (8)
        if (g_grouped_i8 >= 2 && nt > 4) nt = 4;  // two planes of 64 pairs would not fit in shared memory
#define NCX_I8_GO(NTV)                                                                                                                                       \
    k_group_pairs_t<8 * NTV><<<1, 1024, 0, st>>>(d_ids, d_pairs, np, g_gs.order, g_gs.wl, g_gs.wl + g_gs.cap2, g_gs.wl + 2 * g_gs.cap2, g_gs.ng);                \
    if (g_grouped_i8 >= 2) launch_i8_chain<true, NTV>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, need2, st);  \
    else launch_i8_chain<false, NTV>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, need2, st);
        if (nt >= 8) { NCX_I8_GO(8) }
        else if (nt >= 4) { NCX_I8_GO(4) }
        else if (nt >= 2) { NCX_I8_GO(2) }
        else { NCX_I8_GO(1) }
#undef NCX_I8_GO
        return true;
    }
    k_group_pairs_t<NCX_GPC><<<1, 1024, 0, st>>>(d_ids, d_pairs, np, g_gs.order, g_gs.wl, g_gs.wl + g_gs.cap2, g_gs.wl + 2 * g_gs.cap2, g_gs.ng);
    bool big = false;  // sp-basalt-pp: big-chunk item lists built (ncx_expert_bw_big.inc)
    if (bw) {
        static const uint8_t* s_e8_src[16] = {};
        int bwdev = 0;
        cudaGetDevice(&bwdev);
        bwdev &= 15;
        if (e8p == nullptr || e8p != s_e8_src[bwdev]) {  // decode tables of S3_K / E8P (e8p is the pack's lattice table)
            k_bw_tabs_init<<<16, 256, 0, st>>>(e8p);
            s_e8_src[bwdev] = e8p;
        }
        k_bw_prep_w1<<<np, 192, 0, st>>>(tab, d_ids, d_pairs, sc.z, K10, aq8, as8, g_bw_x2);
        big = ncx_bw_big_prepare(d_ids, d_pairs, np, g_bw_x2, st);  // sp-basalt-pp: experts with >= 24 pairs in items of 64 (k_bw_mm_big), the rest below
        ncx_bw_mm_all(big, false, tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, need2, np, aq8, as8, sc.h, g_bw_x2, st);
    }
    k_expert_w1_m<<<dim3(4096 / 64, need2), 256, smem1, st>>>(tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, sc.z, e8p, K10, sc.h, bw ? 1 : 0);
#else
    k_group_pairs_t<NCX_GPC><<<1, 1024, 0, st>>>(d_ids, d_pairs, np, g_gs.order, g_gs.wl, g_gs.wl + g_gs.cap2, g_gs.wl + 2 * g_gs.cap2, g_gs.ng);
    k_expert_w1_w<<<dim3(4096 / 128, need2), 256, 0, st>>>(tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, sc.z, e8p, K10, sc.h);
#endif
    if (g_probe) g_probe("x_w1");
#if !defined(STRATA_USE_HIP)
    k_expert_act<<<dim3(4096 / 128, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a, bw ? 1 : 0);
    if (bw) {
        k_bw_act<<<dim3(32 / 4, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, aq8, as8, g_bw_x2);
        ncx_bw_mm_all(big, true, tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, need2, np, aq8, as8, sc.y, g_bw_x2, st);
    }
    k_expert_w2_m<<<dim3(768 / 64, need2), 256, smem2, st>>>(tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, sc.a, e8p, sc.y, bw ? 1 : 0);
#else
    k_expert_act<<<dim3(4096 / 128, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a);
    k_expert_w2_w<<<dim3(768 / 128, need2), 256, 0, st>>>(tab, g_gs.order, wl_e, wl_s, wl_c, g_gs.ng, sc.a, e8p, sc.y);
#endif
    if (g_probe) g_probe("x_w2");
    return true;
}
