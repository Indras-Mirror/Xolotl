// include/strata/kernels/abl_proj.hpp - a runtime low-rank projection on every residual writer's output.
//
// Opt-in (--abl-proj FILE[:SCALE]): y <- y - s Q (Q^T y) on the token mixer block's output and on the whole MoE block's
// output (routed + shared) of every layer, before the hyper-connection write.  Q is E x k orthonormal (k <= 8).  Equal
// to editing every writer W' = (I - s Q Q^T) W, without a requant.  Off: zero overhead, byte-identical to stock.
// Files: "ABLQ", int32 E, int32 k, float32 Q[E][k] (row-major; one basis, every layer, strength = SCALE), or
// "ABL2", int32 E, int32 n_layers, int32 kmax, then per layer int32 k (0 = untouched), float strength, float Q[E][kmax]
// (zero-padded; SCALE multiplies the strengths).
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

/// Load "FILE" or "FILE:SCALE" (default scale 1).  Uploads Q to every visible CUDA device.  false + err on failure.
bool abl_proj_load(const std::string& spec, int n_embd, std::string& summary, std::string& err);
bool abl_proj_on();
/// rows rows of y (row stride ld floats, n_embd used), on the current device, on `stream` (a cudaStream_t).
void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream);

}  // namespace strata::kernels
