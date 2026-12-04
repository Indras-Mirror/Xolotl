// include/strata/kernels/gdn_gate.hpp - the DeltaNet (GDN) output-gate activation, one switch for every kernel that
// closes a GDN layer with y = rms_norm(o) * gamma * act(z).
//
// Qwen3.8-Flash-Next (qwen4exp) uses SIGMOID; Qwen4 (transformers #51678: output_gate_type or else hidden_act, class
// default SiLU) may use SILU.  The converter (tools/qwen4/convert_qwen4.py) writes `<arch>.ssm.output_gate`; the engine
// reads it once at load (absent = sigmoid, every Flash-Next GGUF) and sets this switch.  Kernels take it as a plain
// int argument (uniform across the grid), and the sigmoid branch is the exact expression the kernels had before.
#pragma once

namespace strata::kernels {
inline bool& gdn_gate_silu_flag() { static bool v = false; return v; }   // one instance per process (inline ODR)
inline void set_gdn_gate_silu(bool on) { gdn_gate_silu_flag() = on; }
inline bool gdn_gate_silu() { return gdn_gate_silu_flag(); }
}  // namespace strata::kernels

#if defined(__CUDACC__) || defined(__HIPCC__)
/// sigmoid(z) (silu == 0: bit-identical to the old `1.0f / (1.0f + __expf(-z))`) or z * sigmoid(z) (silu != 0)
__device__ __forceinline__ float strata_gdn_gate(float z, int silu) {
    const float s = 1.0f / (1.0f + __expf(-z));
    return silu ? z * s : s;
}
#endif
