// src/kernels/cuda/window_gemm_kernels.hpp - the decode window products' kernel instantiations, one .cu per format.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

/// The kernel for windows of up to 8 (nt 1), 16 (nt 2), 32 (nt 4) or 64 (nt 8: bf16/q8 split across four warps per row tile, two tiles each) rows.  Every nt of a kind has the same block shape;
/// F8 with kw warps on K slices (window_gemm_sliced.cuh).
const Kernel& f8(int kw, int nt);
const Kernel& bf16(int nt);
const Kernel& q8(int nt);
/// NVFP4's planning kernels, alone and as a SwiGLU pair: their rows and residency set a call's slices.
const Kernel& nvfp4();
const Kernel& nvfp4_swiglu();
/// NVFP4 windows at every width: more rows a warp, the slices planned with nvfp4 / nvfp4_swiglu.
const Kernel& nvfp4_wide(int nt);
const Kernel& nvfp4_swiglu_wide(int nt);

template <int F, int RS, int NM, int CH, int ST, int NT, int MW, int CS = 1, bool TM = false> Kernel make_kernel() {
    using C = Cfg<F, RS, NM, CH, ST>;
    Kernel k;
    if constexpr (TM) k.fn_tm = wgemm_kernel<F, RS, NM, CH, ST, NT, MW, CS, true>;
    else k.fn = wgemm_kernel<F, RS, NM, CH, ST, NT, MW, CS>;
    k.threads = C::kThreads * CS / MW;
    k.smem = TM ? ST * NM * (RS * C::CB + (CH / 64) * 512) + 1024 : C::kSmem;
    k.rs = RS;
    k.ch = CH;
    k.nm = NM;
    return k;
}

}  // namespace basalt::kernels::wgemm::detail
