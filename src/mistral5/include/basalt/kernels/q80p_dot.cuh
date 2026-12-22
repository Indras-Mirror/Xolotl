// include/basalt/kernels/q80p_dot.cuh - the exact logit of a bit-plane Q8_0 head row against q8_1 columns.
#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/q80p.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::kernels::q80p {

__device__ __forceinline__ float chain_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}

//
// A logit is one float chain per stream over the row's 32-value blocks, then a fixed tree over the streams:
//   isum(b)  = the exact int32 dot of block b's codes and the column's q8_1 codes (an integer sum: any order, any unit),
//   dd(b)    = d_w(b) * d_x(b)                                  (one float product),
//   stream s = the blocks s, s + 32, s + 64 (those below NB), first term dd * float(isum), then fmaf(dd, float(isum), acc),
//   logit    = the streams added by xor distance 16, 8, 4, 2, 1 (the pair (s, s ^ o) at each step).
// The DP4A kernels run a stream a lane; the wide pass runs a block's 16 x 8 sums on the int8 tensor cores and builds the same
// streams and tree in registers, so a logit has the same bits at every column count.
template <int NB>
constexpr int kBlk = (NB + 31) / 32;
template <int NB>
struct BlockRow {   // the lane's blocks lane + 32 i
    uint4 nib[kBlk<NB>];
    uint2 top[kBlk<NB>], low[kBlk<NB>];
    float d[kBlk<NB>];
};
template <bool Stream, int NB>
__device__ __forceinline__ void row_load(const uint8_t* __restrict__ row, int lane, BlockRow<NB>& r) {
#pragma unroll
    for (int i = 0; i < kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint4* n = reinterpret_cast<const uint4*>(row + q80p::nib_at(NB)) + b;
            const uint2* t = reinterpret_cast<const uint2*>(row + q80p::top_at(NB)) + b;
            const uint2* l = reinterpret_cast<const uint2*>(row + q80p::low_at(NB)) + b;
            const half* d = reinterpret_cast<const half*>(row + q80p::kScales) + b;
            if constexpr (Stream) {
                r.nib[i] = __ldcs(n); r.top[i] = __ldcs(t); r.low[i] = __ldcs(l); r.d[i] = __half2float(__ldcs(d));
            } else {
                r.nib[i] = __ldg(n); r.top[i] = __ldg(t); r.low[i] = __ldg(l); r.d[i] = __half2float(__ldg(d));
            }
        }
    }
}
// xe: per column j, q8_1 block b and word pair p, {q[2p], q[2p + 1], the block's scale as float, 0}
template <int NB, int NC>
__device__ __forceinline__ void row_dot(const BlockRow<NB>& r, const int4* __restrict__ xe, int lane, float (&out)[NC]) {
    float acc[NC];
#pragma unroll
    for (int i = 0; i < kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            int v0[4], v1[4];
            const uint32_t nib[4] = {r.nib[i].x, r.nib[i].y, r.nib[i].z, r.nib[i].w};
            const uint32_t tp[2] = {r.top[i].x, r.top[i].y}, lw[2] = {r.low[i].x, r.low[i].y};
#pragma unroll
            for (int p = 0; p < 4; ++p) q80p::codes(nib[p], tp[p >> 1], lw[p >> 1], p, v0[p], v1[p]);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                int sumi = 0;
                float dx = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int4 e = xe[((size_t) j * NB + b) * 4 + p];
                    sumi = DP4A(v0[p], e.x, sumi);
                    sumi = DP4A(v1[p], e.y, sumi);
                    dx = __int_as_float(e.z);
                }
                const float dd = __fmul_rn(r.d[i], dx);
                acc[j] = i == 0 ? __fmul_rn(dd, __int2float_rn(sumi)) : __fmaf_rn(dd, __int2float_rn(sumi), acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) out[j] = chain_warp_sum(acc[j]);
}


}  // namespace basalt::kernels::q80p
