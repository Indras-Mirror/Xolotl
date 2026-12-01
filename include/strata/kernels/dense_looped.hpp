#pragma once
// xolotl: Looped-Qwen3.8 retrofit adapter kernels (src/kernels/cuda/dense_looped.cu).  FP32, column-major by token.
namespace strata::kernels {
void looped_lowrank_a(const float* x, int ldx, const float* A, int lda, int n_in, float* h, int r, int cols, bool accumulate,
                      void* stream);
void looped_lowrank_b(const float* h, int r, const float* B, float* out, int n_out, int cols, void* stream);
void looped_ws_combine(float* x, const float* anchor, const float* ns, const float* delta, const float* tg, const float* gm,
                       int E, int cols, void* stream);
void looped_mix_combine(float* x, const float* delta, const float* g, const float* dk, int E, int cols, void* stream);
void looped_loopcd(float* x, const float* ref, float omega, int E, int cols, void* stream);
}  // namespace strata::kernels
