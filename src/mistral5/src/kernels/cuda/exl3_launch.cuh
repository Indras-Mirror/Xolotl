// src/kernels/cuda/exl3_launch.cuh - the launch helpers of exl3_kernels.cu: the rate tables, the rows and pair rows
// launches, the multi-rate PAIR1 launch and the dequantizer launch.
#pragma once

#include "exl3_band_pair.cuh"
#include "exl3_dequant.cuh"
#include "exl3_rows.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

#define EXL3_RATES(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#define STQ_PAIR_RATES(X) X(24) X(26) X(28) X(30) X(32) X(34) X(36) X(38) X(40) X(42) \
                          X(44) X(46) X(48) X(50) X(52) X(54) X(56) X(58) X(60) X(62) X(64)

// a band's warps: five where the input's 128-value blocks split evenly over them, else eight
template<int NWARP>
void launch_rows_w(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (k2) {
#define X(K2) case K2: launch_pdl(exl3_rows_kernel<K2, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: bitrate %d/2", k2); std::exit(1);
    }
}

template<int NWARP>
void launch_pair_rows_w(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (n) {
#define X(N) case N: launch_pdl(exl3_rows_kernel<0, N, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        STQ_PAIR_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: PAIR1 rate %d", n); std::exit(1);
    }
}

void launch_rows(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 5 == 0) launch_rows_w<5>(k2, grid, s, a);
    else launch_rows_w<8>(k2, grid, s, a);
}

void launch_pair_rows(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 4 == 0) launch_pair_rows_w<4>(n, grid, s, a);
    else if (nb % 5 == 0) launch_pair_rows_w<5>(n, grid, s, a);
    else launch_pair_rows_w<8>(n, grid, s, a);
}

template<int NWARP>
void launch_pair_v8_w(const dim3& grid, cudaStream_t s, const PairV8Args& a, bool use_band_pair) {
    if (use_band_pair) launch_pdl(exl3_pair_bands_v8_kernel<NWARP>, grid, dim3(32 * NWARP), 0, s, a);
    else launch_pdl(exl3_pair_rows_v8_kernel<NWARP>, grid, dim3(32 * NWARP), 0, s, a);
}

bool try_launch_pair_v8(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* grp_idx,
                        const uint32_t* grp_mat_off, const Exl3RateBucket* buckets, int n_buckets, const ActRef& x,
                        float* out, long long cap, int n_mat, int n_in, int n_out, cudaStream_t s) {
    int n_active = 0, total = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        if (buckets[bi].count <= 0) continue;
        if (!cpu::stq_pair_supported(buckets[bi].type)) return false;
        ++n_active;
        total += buckets[bi].count;
    }
    if (n_active < 1 || n_active > kMaxPairV8Buckets || total <= 0) return false;
    PairV8Args a{};
    a.grp_ptr = grp_ptr;
    a.grp_start = grp_start;
    a.grp_idx = grp_idx;
    a.grp_mat_off = grp_mat_off;
    a.x = x;
    a.out = out;
    a.cap = cap;
    a.n_mat = n_mat;
    a.n_in = n_in;
    a.n_out = n_out;
    a.total_groups = total;
    int pos = 0, out_bi = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        const Exl3RateBucket& b = buckets[bi];
        if (b.count <= 0) continue;
        const int n = cpu::stq_pair_n(b.type);
        const PairRow pr = kPairRows[(n - 24) / 2];
        a.buckets[out_bi++] = {pos, pos + b.count, b.off, n, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
        pos += b.count;
    }
    a.n_buckets = out_bi;
    // Use the zero-spill band-pair cp.async kernel whenever the band-pair grid stays well-populated (>= 512 blocks).
    const int gy = total > 65535 ? 65535 : total;
    const bool use_band_pair = (n_out % 32 == 0) && ((long long) n_mat * (n_out / 32) * gy >= 512);
    const dim3 grid((unsigned) (n_mat * (n_out / (use_band_pair ? 32 : 16))), (unsigned) gy);
    const int nb = n_in / kHad;
    if (nb % 4 == 0) launch_pair_v8_w<4>(grid, s, a, use_band_pair);
    else if (nb % 5 == 0) launch_pair_v8_w<5>(grid, s, a, use_band_pair);
    else launch_pair_v8_w<8>(grid, s, a, use_band_pair);
    return true;
}

size_t al256(size_t n) { return (n + 255) & ~(size_t) 255; }

// Matrices of one type in the original basis: matrix m's row r is dst row (r * row_mul + row_add), n_in values, laid
// out as one flat list of (input block, output block) tiles.
void dequant_matrices(int type, DqArgs& a, int nm, cudaStream_t s) {
    int base = 0;
    for (int i = 0; i < nm; ++i) {
        DqMat& M = a.m[i];
        M.nkb = M.n_in / kHad;
        M.blocks = M.nkb * (M.n_out / kHad);
        M.base = base;
        base += M.blocks;
    }
    a.nm = nm;
    if (base <= 0) return;
    if (cpu::stq_pair_supported(type)) {   // PAIR1: the same launch, the pair codebook and the pair-major tile order
        switch (cpu::stq_pair_n(type)) {
#define X(N)                                                                                        \
    case N:                                                                                         \
        set_smem<0, N>();                                                                           \
        exl3_dequant_kernel<0, N><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                        \
        break;
            STQ_PAIR_RATES(X)
#undef X
            default: basalt::log::error("basalt", "exl3 dequantizer: PAIR1 type %d", type); std::exit(1);
        }
        check("exl3 dequantizer");
        return;
    }
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                 \
    case K2:                                                                                  \
        set_smem<K2, 0>();                                                                    \
        exl3_dequant_kernel<K2, 0><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                 \
        break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3 dequantizer: type %d", type); std::exit(1);
    }
    check("exl3 dequantizer");
}

}  // namespace
}  // namespace basalt::kernels
