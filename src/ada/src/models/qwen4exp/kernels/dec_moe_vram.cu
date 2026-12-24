// src/models/qwen4exp/kernels/dec_moe_vram.cu - the VRAM share's pair kernels and their launch (see dec_moe_vram.hpp), on dec_moe.cuh's device code.
#include "dec_moe_prelude.cuh"
#include "dec_moe_vram.hpp"

namespace xolotl::kernels {

// cooperative: the grid is resident at once (the down items wait on other blocks' gate/up items)
template<typename F>
void dm_vram_launch(F kernel, int blocks, void* stream, const DmPlan* plan, const block_q8_1* xq, NativeExpertLayout L,
                    float* gate, float* up, float* out, unsigned int* sync) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned) blocks);
    cfg.blockDim = dim3(kDmThreads);
    cfg.stream = (cudaStream_t) stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeCooperative;
    at[0].val.cooperative = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, plan, xq, L, gate, up, out, sync);
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "dec_moe_vram: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

int dm_vram_pair_launch(const NativeExpertLayout& L, bool tma, const DmPlan* plan, const block_q8_1* xq, float* gate,
                        float* up, float* out, unsigned int* sync, void* stream) {
    int blocks = 0;
    if (tma) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900  // the TMA kernel exists on this build
        switch (L.gu_type * 100 + L.d_type) {
#define DM_T(TG, TD) case TG * 100 + TD: \
            blocks = dm_vram_tma_blocks<TG, TD>(); \
            if (blocks > 0) dm_vram_launch(dm_vram_tma_kernel<TG, TD>, blocks, stream, plan, xq, L, gate, up, out, sync); \
            break;
            DM_PAIRS(DM_T)
#undef DM_T
            default: break;
        }
#endif  // the TMA kernel exists on this build
        return blocks;
    }
    switch (L.gu_type * 100 + L.d_type) {
#define DM_V(TG, TD) case TG * 100 + TD: \
        blocks = dm_vram_blocks<TG, TD>(); \
        if (blocks > 0) dm_vram_launch(dm_vram_kernel<TG, TD>, blocks, stream, plan, xq, L, gate, up, out, sync); \
        break;
        DM_PAIRS(DM_V)
#undef DM_V
        default: break;
    }
    return blocks;
}

}  // namespace xolotl::kernels
