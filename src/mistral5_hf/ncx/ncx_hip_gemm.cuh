// ncx_hip_gemm.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) prefill GEMM of the S8_K trunk on f16 WMMA (sp-hip lane). Included by ncx_kernels.cu after ncx_expert_grouped.inc
// (it uses that file's WMMA helpers).
//
// y[M, N] = W x[M, K] with W = int8 q[N][K] and one float scale per 64 weights (stored FWHT-rotated, so x gets the 128-block Walsh-Hadamard transform first).
// The old path dequantised the whole matrix to bf16 for every chunk (N*K*2 bytes written + read) and ran a hipBLAS bf16 GEMM. Here the int8 weights are read once per
// 64-token block, converted to f16 (q * scale) in registers and fed to v_wmma_f32_16x16x16_f16; the activations are prepared once per call as f16 (k_xprep_h).
//   block = 8 warps; a warp owns 16 weight rows, the block 128 rows x 64 tokens (4 token tiles, 4 accumulators per lane); K goes through shared memory in tiles of 256.
//   gfx12: a lane reads 16 consecutive weights (k0 + 16h .. +15 of a 32-wide super-tile) and uses them for two tiles; the A fragments use the same k permutation.
//   gfx11: a lane reads the 16 weights of a tile (lanes 16..31 repeat lanes 0..15) with natural k order.
#pragma once

#define NCX_GEMM_MT 64   // tokens per block
#define NCX_GEMM_KT 256  // K per shared-memory tile
#define NCX_GEMM_XST (NCX_GEMM_KT + 8)

__global__ void k_xprep_h(const __nv_bfloat16* __restrict__ x, int K, int fwht, _Float16* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = (_Float16)v;
}

template <typename OutT>
__global__ void __launch_bounds__(256) k_gemm_q8_w(const int8_t* __restrict__ q, const float* __restrict__ sc, const _Float16* __restrict__ xh, int M, int N, int K,
                                                    OutT* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    __shared__ __align__(16) _Float16 xs[NCX_GEMM_MT * NCX_GEMM_XST];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * NCX_GEMM_MT;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;
    const int row = r0 + n;
    const int8_t* qr = q + (size_t)(live ? row : 0) * K;
    const float* sr = sc + (size_t)(live ? row : 0) * (K >> 6);
    ncx_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = ncx_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < K; kt += NCX_GEMM_KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GEMM_MT * (NCX_GEMM_KT / 8); i += 256) {  // 64 rows x 32 uint4
            const int mm = i >> 5, c8 = i & 31;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + mm < M) v = *reinterpret_cast<const uint4*>(xh + (size_t)(m0 + mm) * K + kt + c8 * 8);
            *reinterpret_cast<uint4*>(&xs[mm * NCX_GEMM_XST + c8 * 8]) = v;
        }
        __syncthreads();
        if (!live) continue;
        #pragma unroll 2
        for (int st = 0; st < NCX_GEMM_KT / 32; ++st) {  // super-tile of 32 k = two 16 x 16 tiles
            const int k0 = kt + st * 32;
            const float e = sr[k0 >> 6];
#if defined(__GFX12__)
            const uint4 qq = *reinterpret_cast<const uint4*>(qr + k0 + 16 * hh);  // this lane's 16 weights
            const int8_t* qb = reinterpret_cast<const int8_t*>(&qq);
            ncx_frag b0, b1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { b0[j] = (_Float16)((float)qb[j] * e); b1[j] = (_Float16)((float)qb[8 + j] * e); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const _Float16* xp = &xs[(16 * j + n) * NCX_GEMM_XST + st * 32 + 16 * hh];
                const ncx_frag a0 = *reinterpret_cast<const ncx_h8*>(xp), a1 = *reinterpret_cast<const ncx_h8*>(xp + 8);
                acc[j] = ncx_wmma(a0, b0, acc[j]);
                acc[j] = ncx_wmma(a1, b1, acc[j]);
            }
#else
            const uint4 q0 = *reinterpret_cast<const uint4*>(qr + k0), q1 = *reinterpret_cast<const uint4*>(qr + k0 + 16);
            const int8_t* p0 = reinterpret_cast<const int8_t*>(&q0);
            const int8_t* p1 = reinterpret_cast<const int8_t*>(&q1);
            ncx_frag b0, b1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) { b0[j] = (_Float16)((float)p0[j] * e); b1[j] = (_Float16)((float)p1[j] * e); }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = ncx_wmma(ncx_load_a(xs, NCX_GEMM_XST, 16 * j + n, st * 32, hh), b0, acc[j]);
                acc[j] = ncx_wmma(ncx_load_a(xs, NCX_GEMM_XST, 16 * j + n, st * 32 + 16, hh), b1, acc[j]);
            }
#endif
        }
    }
    if (!live) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + 16 * j + ncx_tok(i, hh);
            if (m < M) y[(size_t)m * N + r0 + n] = cvt_out<OutT>(acc[j][i]);
        }
    }
#endif
}

static _Float16* g_xh_h = nullptr;
static size_t g_xh_h_cap = 0;
static int g_gemm_wmma_on = 0;  // set from the arch table / NCX_WMMA_GEMM

template <typename OutT>
static bool gemm_q8_w_launch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, OutT* y, cudaStream_t st) {
    if (!g_gemm_wmma_on || M <= 8 || (K % NCX_GEMM_KT) != 0 || (N % 16) != 0) return false;
    const size_t need = (size_t)M * K * sizeof(_Float16);
    if (need > g_xh_h_cap) {
        if (g_xh_h) cudaFree(g_xh_h);
        g_xh_h = nullptr;
        g_xh_h_cap = 0;
        if (cudaMalloc(&g_xh_h, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_xh_h_cap = need;
    }
    k_xprep_h<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, g_xh_h);
    k_gemm_q8_w<OutT><<<dim3((N + 127) / 128, (M + NCX_GEMM_MT - 1) / NCX_GEMM_MT), 256, 0, st>>>(q, sc, g_xh_h, M, N, K, y);
    return true;
}
void set_gemm_wmma(bool on) { g_gemm_wmma_on = on ? 1 : 0; }
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st) {
    return gemm_q8_w_launch<__nv_bfloat16>(q, sc, x, M, N, K, fwht, y, st);
}
