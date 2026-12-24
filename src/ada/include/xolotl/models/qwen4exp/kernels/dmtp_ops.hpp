// include/xolotl/models/qwen4exp/kernels/dmtp_ops.hpp - the element-wise steps of the DMTP block drafter between its
// products (decode/dmtp.hpp): the hyper-connection mix, combine and the T1 conditioner's norm.
//
// Rows are the block's slots, row-major fp32.  The block state x is [T][hc * N]: stream i of row t at x + t * hc * N + i * N.
#pragma once

#include <cstdint>

namespace xolotl::kernels {

/// x[t][i * N + c] = emb[t][c], plus delta[c] on row t1_slot (added once, before the streams replicate).
void dmtp_block_init(const float* emb, const float* delta, int t1_slot, int T, int hc, int64_t N, float* x, void* stream);
/// xhat[t] = x[t] * rsqrt(mean(x[t]^2) + eps) * (1 + gamma[c]), each N-wide stream of a row on its own; gamma [hc * N].
void dmtp_hc_norm(const float* x, const float* gamma, float eps, int T, int hc, int64_t N, float* xhat, void* stream);
/// out[t][k] = silu(z[t][k] / hc)  (z and out [T][lowrank]; out may be z).
void dmtp_gate_pre(const float* z, int T, int64_t lowrank, int hc, float* out, void* stream);
/// mixed[t][c] = mean over the streams i of sigmoid(w[t][i * N + c]) * xhat[t][i * N + c]  (w, xhat [T][hc * N]).
void dmtp_mix_mean(const float* w, const float* xhat, int T, int hc, int64_t N, float* mixed, void* stream);
/// The gated residual add of one sublayer: g[t][i] = 2 * sigmoid((B . xhat[t]) / hc), x[t][i] += g[t][i] * y[t], y first
/// clamped to +-clamp_abs when clamp_abs > 0.  B bf16 [hc][hc * N]; x, xhat [T][hc * N]; y [T][N].
void dmtp_hc_combine(float* x, const float* y, const float* xhat, const uint16_t* b_inject, int T, int hc, int64_t N,
                     float clamp_abs, void* stream);
/// dmtp_hc_combine with the inject products already formed: inj [T][hc] holds B . xhat[t] (a gemm's output).
void dmtp_hc_combine_inj(float* x, const float* y, const float* inj, int T, int hc, int64_t N, float clamp_abs, void* stream);
/// out[c] = h[c] * rsqrt(mean(h^2) + eps) * gamma[c]  (the conditioner's plain RMSNorm, gamma [N] not zero-centered).
void dmtp_conditioner_norm(const float* h, const float* gamma, float eps, int64_t N, float* out, void* stream);

}  // namespace xolotl::kernels
