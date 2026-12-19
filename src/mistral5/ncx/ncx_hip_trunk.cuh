// ncx_hip_trunk.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) trunk GEMV and its microbench ("ncx gbench"). Included by ncx_kernels.cu after ncx_sm86_trunk.cuh.
//
// The trunk matrices are int8 [N][K] with one float scale per 64 weights and are stored FWHT-rotated, so the activation gets the
// 128-block Walsh-Hadamard transform first (optionally the clamped relu^2 before it). Single-token decode reads every byte once: the
// kernel is a streaming read and must reach the card's memory bandwidth. Design points:
//   * every weight load of the warp's rows is issued before the activation prologue (the loads hide its latency);
//   * RW rows per warp: more bytes in flight per wave and the activation prologue is paid once for 8 * RW rows;
//   * the activation is quantised in the prologue to 16-bit (two int8 planes) or int8 and the dot runs on v_dot4 (sudot4 on gfx11 / gfx12,
//     sdot4 on gfx103x through hip_compat __dp4a): 4 MACs per instruction instead of a convert + FMA per weight.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace hipq {

template <int KT, int RW, bool X16, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8h(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N,
                                                  int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[X16 ? K : 16];
    __shared__ float xsc[NCH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    uint4 qq[RW][NC];
    float e[RW][NC];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);
        const int8_t* qr = q + (size_t)row * K;
        const float* sr = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[r][c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
            e[r][c] = sr[base >> 6];
        }
    }
    for (int ch = warp; ch < NCH; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
        uint4 l4 = make_uint4(0, 0, 0, 0);
        if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(xl + base);
        const float s = xsc[base >> 7];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            int sh = __dp4a((int)qq[r][c].x, (int)h4.x, 0);
            sh = __dp4a((int)qq[r][c].y, (int)h4.y, sh);
            sh = __dp4a((int)qq[r][c].z, (int)h4.z, sh);
            sh = __dp4a((int)qq[r][c].w, (int)h4.w, sh);
            if constexpr (X16) {
                int sl = __dp4a((int)qq[r][c].x, (int)l4.x, 0);
                sl = __dp4a((int)qq[r][c].y, (int)l4.y, sl);
                sl = __dp4a((int)qq[r][c].z, (int)l4.z, sl);
                sl = __dp4a((int)qq[r][c].w, (int)l4.w, sl);
                acc[r] = fmaf(e[r][c] * s, (float)(sh * 256 + sl), acc[r]);
            } else {
                acc[r] = fmaf(e[r][c] * s, (float)sh, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = cvt_out<OutT>(a);
    }
}

template <int KT, int RW, bool X16, bool ACT, typename OutT>
static void launch_h_inst(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    k_gemv_q8h<KT, RW, X16, ACT, OutT><<<dim3((N + 8 * RW - 1) / (8 * RW)), 256, 0, st>>>(q, sc, x, N, fwht ? 1 : 0, cs, y);
}
template <int RW, bool X16, bool ACT, typename OutT>
static void launch_h_k(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    switch (K) {
        case 1536: launch_h_inst<1536, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 3072: launch_h_inst<3072, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 4096: launch_h_inst<4096, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 6144: launch_h_inst<6144, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        default: break;
    }
}
// rw: rows per warp (1, 2, 4); x16: 16-bit activation planes
template <bool ACT, typename OutT>
static void launch_h(int rw, bool x16, const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    if (x16) {
        if (rw >= 4) launch_h_k<4, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    } else {
        if (rw >= 4) launch_h_k<4, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    }
}

}  // namespace hipq
