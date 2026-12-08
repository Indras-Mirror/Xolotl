// include/strata/kernels/abl_proj.hpp - a runtime low-rank projection on every residual writer's output.
//
// Opt-in (--abl-proj FILE[:SCALE]): y <- y - s Q (Q^T y) on the token mixer block's output and on the whole MoE block's
// output (routed + shared) of every layer, before the hyper-connection write.  Q is E x k orthonormal (k <= 8).  Equal
// to editing every writer W' = (I - s Q Q^T) W, without a requant.  Off: zero overhead, byte-identical to stock.
// Files: "ABLQ", int32 E, int32 k, float32 Q[E][k] (row-major; one basis, every layer, strength = SCALE), or
// "ABL2", int32 E, int32 n_layers, int32 kmax, then per layer int32 k (0 = untouched), float strength, float Q[E][kmax]
// (zero-padded; SCALE multiplies the strengths), or "ABL3" = ABL2 with two floats per layer record (token-mixer
// strength, MoE-block strength) - one basis, a strength per site (8 Dec: Unbound s1 bake, per-writer strengths).
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

/// Load "FILE" or "FILE:SCALE" (default scale 1).  Uploads Q to every visible CUDA device.  false + err on failure.
bool abl_proj_load(const std::string& spec, int n_embd, std::string& summary, std::string& err);
bool abl_proj_on();
/// rows rows of y (row stride ld floats, n_embd used), on the current device, on `stream` (a cudaStream_t).
/// site: 0 = the token mixer block output, 1 = the MoE block output (only ABL3 tells them apart).
void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream, int site = 0);

/// XOLOTL_HEAD_LORA=FILE (STRATA_HEAD_LORA also read) (8 Dec, A/B: the Unbound lm_head calibration in situ): logits += B (A x), x = the head's
/// normalized input. File "HLRA", int32 r, int32 E, int32 V, float A[r][E], float B[V][r] (scale folded in).
bool head_lora_load_env(int n_embd, int64_t n_vocab, std::string& summary, std::string& err);   // true + "" when unset
bool head_lora_on();

/// XOLOTL_KV_FP4SIM=1 (or STRATA_) (A/B, 8 Dec): round K and V through NVFP4 before they are stored (E2M1 values, E4M3 scale per
/// 16, fp32 scale per 256-wide head row) - the format Qwen4's QSA KV was trained in; quality only (storage unchanged).
bool kv_fp4sim_on();
void kv_fp4sim(float* k, float* v, int64_t n_rows256, void* stream);
void head_lora_rows(const float* x, int ldx, float* logits, int ldl, int rows, void* stream);

}  // namespace strata::kernels
