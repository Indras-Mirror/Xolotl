// src/models/deepseek41/mixed_experts.hpp - the prompt path over a layer that mixes EXL3 experts with ggml formats: an expert's
// layout and its matrices as fp16, whatever its format.
#pragma once

#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "models/deepseek41/layer_ops.hpp"

namespace xolotl::models::deepseek41 {

inline kernels::NativeExpertLayout expert_layout_of(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return is_exl3_type(gu_type) ? kernels::exl3_expert_layout(gu_type, d_type, n_embd, n_ff)
                                 : kernels::native_expert_layout(gu_type, d_type, n_embd, n_ff);
}

/// The fused trellis kernel takes an expert of this layout; the others go through fp16 whatever their rows.
inline bool fuses(const kernels::NativeExpertLayout& L) { return is_exl3_type(L.gu_type); }

/// Gate and up interleaved (row 2r gate, 2r + 1 up), n_embd values each.
inline void expert_gu_f16(const kernels::NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    if (fuses(L)) kernels::exl3_dequant_gu_f16(L, blob, dst, stream);
    else kernels::iq_dequant_gu_f16(L.gu_type, blob, (const uint8_t*) blob + L.up_off, L.n_ff, L.n_embd, dst, stream);
}

/// The down matrix, n_embd rows of n_ff.
inline void expert_down_f16(const kernels::NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    if (fuses(L)) kernels::exl3_dequant_down_f16(L, blob, dst, stream);
    else kernels::iq_dequant_f16(L.d_type, (const uint8_t*) blob + L.down_off, L.n_embd * L.n_ff, dst, stream);
}

}  // namespace xolotl::models::deepseek41
