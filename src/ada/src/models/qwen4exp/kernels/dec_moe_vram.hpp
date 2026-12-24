// src/models/qwen4exp/kernels/dec_moe_vram.hpp - the VRAM share's pair kernels (dm_vram_kernel and dm_vram_tma_kernel: one kernel a gate/up and down
// format pair), in a TU of their own (dec_moe_vram.cu) for dec_moe.cu to launch.  Included after dec_moe.cuh, which has the types.
#pragma once

namespace xolotl::kernels {
// Launches the pair kernel of L's formats (`tma`: the TMA kernel) as a cooperative grid on `stream`.  Returns the
// grid's blocks: 0 or less when no kernel is built for the pair or the device holds no block of it (nothing launched).
int dm_vram_pair_launch(const NativeExpertLayout& L, bool tma, const DmPlan* plan, const block_q8_1* xq, float* gate,
                        float* up, float* out, unsigned int* sync, void* stream);
}  // namespace xolotl::kernels
