// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// every window: RS_W rows a block, MW_W row tiles a warp, so a warp's activation loads serve MW_W tiles of weights (the
// loads, not the products, set a card's power at these widths), the weights staged by tensor copies; past 16 rows two
// warps split a tile's columns; the same sums in the same order
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
// below sm_90 there are no tensor copies: the same blocks load weights with plain loads
constexpr bool kTM = BASALT_CUDA_CC >= 90;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, kTM>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, kTM>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, kTM>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, kTM>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// a SwiGLU pair: 64-row blocks of both matrices, each 128-row scale line read by two blocks
const Kernel& nvfp4_swiglu_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, kTM>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 1, kTM>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 2, kTM>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST, 4, MW_W, 2, kTM>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
