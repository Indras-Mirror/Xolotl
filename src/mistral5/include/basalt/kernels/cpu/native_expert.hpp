// include/basalt/kernels/cpu/native_expert.hpp - one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows], and the arithmetic is ggml's
// own (`ggml_get_type_traits_cpu`, extracted in src/kernels/cpu/ggml): the activation is quantized with the weight type's `vec_dot_type` and each row
// is one `vec_dot`, exactly what llama.cpp's CPU backend computes for the same tensor.  The EXL3 types (exl3_cpu.hpp, 160 + 2 K)
// transform their input per expert and per matrix, so their "quantized" activation is the token's floats as they are
// (`kNativeActF32`) and the kernels do the rest; their rows come in blocks of 128.
#pragma once

#include "basalt/ggml/ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels::cpu {

/// Bytes of the largest quantized activation any native layer uses (5120 values as Q8_K: 20 x 292).  An EXL3 layer's
/// activation is n_embd floats and can be larger: size a per-token row with `native_act_stride()`.
inline constexpr size_t kNativeActBytes = 6144;
/// The widest expert intermediate a native layer may have (the float buffers between gate/up and down).
inline constexpr int kNativeMaxFF = 4096;
/// Bytes of the largest down activation (kNativeMaxFF values as float for STQ/EXL3, or Q8_K / Q8_0).
inline constexpr size_t kNativeHBytes = 4 * (size_t) kNativeMaxFF;
/// `NativeFmt::gu_act` / `d_act` of a layer whose activation is the floats themselves (ggml F32).
inline constexpr int kNativeActF32 = 0;

/// One layer's native expert geometry.  Gate and up usually share a type; a layer whose up rows have their own type
/// (Unsloth's UD-IQ1_S mixes IQ2_S gate with IQ2_XXS up on one layer) keeps it in `up_type` / `up_row`.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< ggml types of gate (and of up unless up_type says otherwise) and of down
    int up_type = -1;                   ///< the up rows' type (gu_type when they agree)
    int gu_act = -1, d_act = -1;        ///< their vec_dot_type (the activation formats; gate and up share one)
    int64_t n_embd = 0, n_ff = 0;
    /// The down rows' width: n_ff, or an MXFP8 down's n_ff padded with zero columns to whole 128-value blocks (the
    /// activation's values past n_ff are zero), as the card's grouped experts read it.
    int64_t n_ffk = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per gate row and per down row
    size_t up_row = 0;                  ///< bytes per up row (gu_row when the types agree)
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t tail = 0;                    ///< NVFP4: the blob's last 16 bytes, FP32 {s_gate, s_up, s_down, 0};
                                        ///< EXL3: its six fp16 vectors suh_g svh_g suh_u svh_u suh_d svh_d
    size_t act_bytes = 0, h_bytes = 0;  ///< activation sizes (n_embd of gu_act, n_ff of d_act)
    float swiglu_limit = 0.f;           ///< > 0: gate capped at it and up clamped to +-it before the product
    float gate_softcap = 0.f, up_softcap = 0.f;   ///< > 0: the softcapped SwiGLU (swiglu.hpp); the caller sets them
    bool gelu = false;                  ///< the GELU gate (swiglu.hpp); the caller sets it
    float relu2_cap = 0.f;              ///< > 0: no gate rows, h = relu(c tanh(u / c))^2 (native_fmt_gateless)
};

/// Fills `f` for a layer (`swiglu_limit`: the model's SwiGLU limit, 0 for none; `up_type`: the up rows' type, -1 for
/// gu_type's); false (with a reason) when there is no dot product for a type or gate and up need different activations.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit = 0.f, int up_type = -1);

/// `f` (from native_fmt) as a gateless expert: n_ff up rows at the blob's start, then the down rows; h = relu(cap tanh(u /
/// cap))^2.
void native_fmt_gateless(NativeFmt& f, float cap);

/// The bytes between two tokens' activations where the loaded expert layout (expert_layout.hpp) decides them: kNativeActBytes,
/// or the widest `act_bytes` of the layout's layers when that is more (EXL3), rounded up to 64.  Valid once the layout is loaded.
size_t native_act_stride();

/// x (n_embd floats) -> the gate/up activation (act_bytes).
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes; zeros past n_ff up to n_ffk).
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// The blob carries one FP32 {gate, up, down, 0} tail. Only NVFP4 projections use their scale.
inline constexpr size_t kNvfp4Tail = 16;

constexpr size_t native_scale_bytes(int gu, int down) noexcept {
    return gu == GGML_TYPE_NVFP4 || down == GGML_TYPE_NVFP4 ? kNvfp4Tail : 0;
}

/// Gate and up share their activation format. A Q8_0 projection can coexist with a scaled NVFP4 projection.
constexpr bool native_scales_supported(int gu, int up, int down) noexcept {
    if (!native_scale_bytes(gu, down)) return up != GGML_TYPE_NVFP4;
    return (up < 0 || up == gu) && (gu == GGML_TYPE_NVFP4 || gu == GGML_TYPE_Q8_0) &&
           (down == GGML_TYPE_NVFP4 || down == GGML_TYPE_Q8_0);
}

/// ff[t][r] = swiglu(gate_r . a[t], up_r . a[t]) for rows r in [r0, r1), `nt` tokens, the layer's SwiGLU (swiglu.hpp;
/// NVFP4: gate and up times s_gate and s_up first).  EXL3: the 128-row blocks that start in [r0, r1), here and in
/// native_down_rows.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1) (NVFP4: times s_down).
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

}  // namespace basalt::kernels::cpu
