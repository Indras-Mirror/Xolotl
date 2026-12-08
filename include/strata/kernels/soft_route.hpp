#pragma once
#include <cstdint>
namespace strata::kernels {
/// xolotl (8 Dec, experiment, off by default): continuous top-k. Qwen4's router sits on a knife edge (median logit gap
/// between the 8th and 9th expert ~0.01-0.02, the same size as quantisation noise on the logits), so hard top-k swaps
/// tail experts on tiny perturbations and the stack amplifies them ~1.2x per layer. This post-pass tapers the weight of
/// each token's boundary expert (lowest logit among its k) by smoothstep((l_k - l_k+1) / eps) and renormalises to the
/// original sum, so the MoE output is continuous through every swap. No extra experts are computed.
/// XOLOTL_SOFT_ROUTE_EPS=<logits> turns it on (0/unset = off, routing byte-identical).
float soft_route_eps();
/// logits [T, n_expert] raw router logits; ids/weights [T, k] as any router path wrote them (any slot order).
void soft_route_boundary(const float* logits, const int32_t* ids, float* weights, int64_t T, int n_expert, int k,
                         float eps, void* stream);
}
