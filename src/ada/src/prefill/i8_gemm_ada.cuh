// src/prefill/i8_gemm_ada.cuh - Ada (sm_89) segmented INT8 m16n8k32 GEMM fallback for prefill/i8_gemm.cu.
#pragma once

namespace xolotl::prefill::i8 {
namespace {

constexpr int kAdaBt = 64, kAdaBr = 128, kAdaBk = 64, kAdaSt = 2;
constexpr int kAdaWt = 2, kAdaWr = 4, kAdaNt = kAdaWt * kAdaWr * 32;
constexpr int kAdaWtok = kAdaBt / kAdaWt, kAdaWrow = kAdaBr / kAdaWr;
constexpr int kAdaMt = kAdaWtok / 16, kAdaMr = kAdaWrow / 8;

struct AdaSeg {
    const int8_t* w;
    const float* scale;
    void* dst;
    int64_t ld;
    int rows, tile0;
};
struct AdaArgs {
    const int8_t* act;
    const float* a_scale;
    AdaSeg seg[kMaxSegments];
    int nseg, ntok, k_cols, tok_tiles, epi;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
template <bool Planes>
__device__ __forceinline__ int ada_sw(int row, int byte) {
    if constexpr (Planes) return row * 128 + (byte ^ ((row & 7) << 4));
    else return row * kAdaBk + (byte ^ ((row & 3) << 4));
}

template <bool Planes>
__global__ void __launch_bounds__(kAdaNt) gemm_ada_kernel(const __grid_constant__ AdaArgs p) {
    constexpr int kBk = Planes ? 128 : kAdaBk;
    constexpr int kActBytes = kAdaSt * kAdaBt * kBk;
    constexpr int kWBytes = kAdaSt * kAdaBr * kBk;
    __shared__ __align__(128) unsigned char smem[kActBytes + kWBytes];
    unsigned char* const act_s = smem;
    unsigned char* const w_s = smem + kActBytes;

    const int b = (int) blockIdx.x;
    const int tt = b % p.tok_tiles, rt = b / p.tok_tiles;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const AdaSeg& s = p.seg[si];
    const int row0 = (rt - s.tile0) * kAdaBr, tok0 = tt * kAdaBt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const int k_tiles = p.k_cols / kBk;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kAdaBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        const int k0 = kt * kBk;
        constexpr int ROW_CHUNKS = kBk / 16;
        constexpr int A_CHUNKS = (kAdaBt * kBk) / 16;
        for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.ntok;
            ada_cp16z(as + ada_sw<Planes>(r, c), ok ? (p.act + (int64_t) tk * p.k_cols + k0 + c) : p.act, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBr * kBk) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int wr = row0 + r;
            ada_cp16z(ws + ada_sw<Planes>(r, c), s.w + (int64_t) wr * p.k_cols + k0 + c, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int acc[kAdaMt][kAdaMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    if (k_tiles > 0) issue_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int st = kt & 1;
        const unsigned char* const as = act_s + st * kAdaBt * kBk;
        unsigned char* const ws = w_s + st * kAdaBr * kBk;
        if constexpr (Planes) {
            for (int it = tid; it < kAdaBr * 4; it += kAdaNt) {
                const int row = it >> 2, j = it & 3;
                xolotl::kernels::i8p::Block blk;
                blk.nib = *reinterpret_cast<const uint4*>(ws + ada_sw<true>(row, 16 * j));
                blk.top = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 64 + 8 * j));
                blk.low = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 96 + 8 * j));
                uint32_t q[8];
                xolotl::kernels::i8p::codes(blk, q);
                __syncwarp();
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int ks = 0; ks < kBk / 32; ++ks) {
            unsigned a[kAdaMt][4], b_frag[kAdaMr][2];
#pragma unroll
            for (int mt = 0; mt < kAdaMt; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      ada_su(as + ada_sw<Planes>(wtk * kAdaWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr)
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1],
                          ada_su(ws + ada_sw<Planes>(wrw * kAdaWrow + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < kAdaMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr)
                    mma_s8(acc[mt][mr], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < kAdaMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kAdaWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < kAdaMr; ++mr) {
                const int r = row0 + wrw * kAdaWrow + mr * 8 + 2 * (lane & 3);
                const float2 sw2 = __ldg(reinterpret_cast<const float2*>(s.scale + r));
                const float2 v = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw2.x),
                                             i8_value(acc[mt][mr][2 * h + 1], sa, sw2.y));
                i8_store2(s.dst, s.ld, tk, r, v, p.epi);
            }
        }
}

}  // namespace

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue, size_t) {
    if (tokens <= kGemvMaxT) return {};
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    return {kAdaBt, kAdaBr, 1, 0, false, 0};
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
    const bool planes = seg[0].planes;
    for (int i = 1; i < nseg; ++i)
        if (seg[i].planes != planes) {
            xolotl::log::error("xolotl", "i8 gemm: mixed bit-plane and dense segments are unsupported on Ada");
            std::exit(1);
        }
    if (planes && w_cols % 128 != 0) {
        xolotl::log::error("xolotl", "i8 gemm: bit-plane columns (%lld) must be a multiple of 128", (long long) w_cols);
        std::exit(1);
    }
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    AdaArgs p{};
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {static_cast<const int8_t*>(s.w),
                    s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) (s.rows / kAdaBr);
    }
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.k_cols = (int) w_cols;
    p.tok_tiles = (int) ((tokens + kAdaBt - 1) / kAdaBt);
    p.epi = (int) epi;
    if (planes) gemm_ada_kernel<true><<<(unsigned) (p.tok_tiles * tiles), kAdaNt, 0, (cudaStream_t) stream>>>(p);
    else gemm_ada_kernel<false><<<(unsigned) (p.tok_tiles * tiles), kAdaNt, 0, (cudaStream_t) stream>>>(p);
    ck("gemm");
}

}  // namespace xolotl::prefill::i8
