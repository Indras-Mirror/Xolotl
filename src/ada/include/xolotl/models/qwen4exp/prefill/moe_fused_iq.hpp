// include/xolotl/models/qwen4exp/prefill/moe_fused_iq.hpp - the fused int8 prompt experts (moe_fused.hpp) for the native GGUF
// experts (an expert is its raw GGUF slices [gate rows | up rows | down rows], formats per layer in
// expert_layout().fmt), used wherever available (devices with int8 MMA; others use MMQ).
//
// The grouping on the GPU (fused::group), the per-expert pointers (fused::Batch: a cache slot or a ring slot, no
// gather) and the launch shape are the Q2_0 path's.  What differs is the load stage: the i-quant blocks are decoded to
// int8 in shared memory before the mma (codebook and sign lookups, as llama.cpp's MMQ load_tiles does), with the
// block's scale per 32 (or per 16: IQ2_XS, IQ2_S, multiplied at m16n8k16) beside them.  The activations and H are
// int8 per 32 values in their natural order here (quantize_act_native), not the Q2_0 path's permuted one.
//
// Covered: gate/up IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0; down Q2_0, IQ4_NL, Q4_K, Q8_0
// at 2560 x 640 and 2048 x 512 (Q4_K down at 2048 x 512 where 256 divides n_ff).  Other layers keep MMQ.
#pragma once

#include "xolotl/models/qwen4exp/prefill/moe_fused.hpp"

#include <cstddef>
#include <cstdint>

namespace xolotl::prefill::fused {

/// One layer's native expert geometry (cpu::NativeFmt's fields the kernels read; 2560 x 640 or 2048 x 512).
struct NativeGeom {
    int gu_type = -1, d_type = -1;    ///< ggml types
    size_t gu_row = 0, d_row = 0;     ///< bytes per gate row and per down row
    size_t up_off = 0, down_off = 0;  ///< inside the blob
    int up_type = -1;                 ///< the up rows' type and row bytes (-1: the gate's)
    size_t up_row = 0;
    int n_embd = 2560, n_ff = 640;    ///< layer hidden and expert intermediate widths
};

/// enabled() (int8 MMA), and the kernels cover this gate/up and down pair at `n_embd` x `n_ff` on this device
/// (`up_type`: the up rows' type, -1 for gu_type's; a mix is covered for the pairs the kernels are built for).
bool native_supported(int gu_type, int d_type, int up_type = -1, int n_embd = 2560, int n_ff = 640);

/// x [rows][cols] FP32 -> `xa` (act_bytes(rows, cols)): int8 per 32 values in natural order, the native kernels' form.
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

/// experts() for native blobs: b.blob[e - e0] is the native blob of expert e (gate at 0, up at g.up_off, down at
/// g.down_off; 16-byte aligned and 16-byte-multiple size for v2 cp.async, 2-byte aligned for v1).  `xa` from
/// quantize_act_native; H in `ha` (act_bytes(n, g.n_ff)); down into `dm` at the rows of `group`.
void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);

/// experts_native() runs gate/up (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q8_0, one format for gate and
/// up) and down (Q2_0, IQ4_NL, Q4_K, Q8_0) on the v2 kernels (raw weight bytes by cp.async, decoded straight into the
/// mma fragments, a work item over up to 128 routed rows); mixed gate/up keeps the v1 kernels at 2560 x 640.  Same
/// math, rounded in another order.
/// Tests: native_v2_override(1 / 0) forces v2 on / off, -1 returns to the default.
void native_v2_override(int mode);
/// v2 is wanted (the default or the override) and its kernels run on the current device.
bool native_v2_ready();
/// Whether the v2 kernels take this layer's gate/up or its down at `n_embd` x `n_ff` (up_type -1: the gate's format).
bool native_v2_covers(int gu_type, int d_type, int up_type = -1, int n_embd = 2560, int n_ff = 640);

}  // namespace xolotl::prefill::fused
