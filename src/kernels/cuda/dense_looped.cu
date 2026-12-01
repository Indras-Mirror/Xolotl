// xolotl: kernels for the Looped-Qwen3.8 retrofit adapter (sliderforthewin/Looped-Qwen3.8-27B, MIT;
// github.com/jasontitus/loopedqwen).  FP32 throughout, one column = one token.  The math, from looped_qwen38.py:
//   WorkspaceEntry   x0 = a + tanh(gs) * (rms_match(ns, a) - a) + gm * (B_e (A_e [ns; na]))   ns = norm_s(m_prev), na = norm_a(a)
//   CrossPassMixer   x' = x + dk * x + g * (B_m (A_m norm(m_prev)))
//   LoopCD-Hidden    h = rms_match(m + w (m - ref), m)
// rms_match(src, ref) = src * sqrt(mean(ref^2) + 1e-6) / sqrt(mean(src^2) + 1e-6).
#include "strata/kernels/dense_looped.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ float block_sum(float v) {
    __shared__ float part[32];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (!lane) part[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += part[i];
    return t;
}

// h[c][k] (+)= sum_j A[k*lda + j] * x[c*ldx + j]       grid (r, cols)
__global__ void lowrank_a_kernel(const float* __restrict__ x, int ldx, const float* __restrict__ A, int lda, int n_in,
                                 float* __restrict__ h, int r, int accumulate) {
    const int k = blockIdx.x, c = blockIdx.y;
    const float* a = A + (size_t) k * lda;
    const float* xc = x + (size_t) c * ldx;
    float acc = 0.f;
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) acc += a[j] * xc[j];
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        float* o = h + (size_t) c * r + k;
        *o = accumulate ? *o + acc : acc;
    }
}

// out[c][o] = sum_k B[o*r + k] * h[c][k]               grid (ceil(n_out/256), cols)
__global__ void lowrank_b_kernel(const float* __restrict__ h, int r, const float* __restrict__ B, float* __restrict__ out,
                                 int n_out) {
    extern __shared__ float hs[];
    const int c = blockIdx.y;
    for (int k = threadIdx.x; k < r; k += blockDim.x) hs[k] = h[(size_t) c * r + k];
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const float* b = B + (size_t) o * r;
    float acc = 0.f;
    for (int k = 0; k < r; ++k) acc += b[k] * hs[k];
    out[(size_t) c * n_out + o] = acc;
}

// x = a + tg*(rms_match(ns, a) - a) + gm*delta          one block per column
__global__ void ws_combine_kernel(float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ ns,
                                  const float* __restrict__ delta, const float* __restrict__ tg, const float* __restrict__ gm,
                                  int E) {
    const size_t c = (size_t) blockIdx.x * E;
    float sa = 0.f, sn = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float av = a[c + i], nv = ns[c + i];
        sa += av * av;
        sn += nv * nv;
    }
    sa = block_sum(sa);
    __syncthreads();
    sn = block_sum(sn);
    const float k = sqrtf(sa / E + 1e-6f) / sqrtf(sn / E + 1e-6f);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float av = a[c + i];
        x[c + i] = av + tg[i] * (ns[c + i] * k - av) + gm[i] * delta[c + i];
    }
}

// x = x + dk*x + g*delta
__global__ void mix_combine_kernel(float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ g,
                                   const float* __restrict__ dk, int E, int64_t n) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int i = (int) (t % E);
    const float xv = x[t];
    x[t] = xv + dk[i] * xv + g[i] * delta[t];
}

// x = rms_match(x + w (x - ref), x)                     one block per column
__global__ void loopcd_kernel(float* __restrict__ x, const float* __restrict__ ref, float w, int E) {
    const size_t c = (size_t) blockIdx.x * E;
    float sx = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float xv = x[c + i], hv = xv + w * (xv - ref[c + i]);
        sx += xv * xv;
        sh += hv * hv;
    }
    sx = block_sum(sx);
    __syncthreads();
    sh = block_sum(sh);
    const float k = sqrtf(sx / E + 1e-6f) / sqrtf(sh / E + 1e-6f);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float xv = x[c + i];
        x[c + i] = (xv + w * (xv - ref[c + i])) * k;
    }
}

}  // namespace

void looped_lowrank_a(const float* x, int ldx, const float* A, int lda, int n_in, float* h, int r, int cols, bool accumulate,
                      void* stream) {
    if (cols <= 0) return;
    lowrank_a_kernel<<<dim3((unsigned) r, (unsigned) cols), 256, 0, (cudaStream_t) stream>>>(x, ldx, A, lda, n_in, h, r,
                                                                                              accumulate ? 1 : 0);
    check("looped_lowrank_a");
}

void looped_lowrank_b(const float* h, int r, const float* B, float* out, int n_out, int cols, void* stream) {
    if (cols <= 0) return;
    lowrank_b_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) cols), 256, (size_t) r * 4, (cudaStream_t) stream>>>(
        h, r, B, out, n_out);
    check("looped_lowrank_b");
}

void looped_ws_combine(float* x, const float* anchor, const float* ns, const float* delta, const float* tg, const float* gm,
                       int E, int cols, void* stream) {
    if (cols <= 0) return;
    ws_combine_kernel<<<(unsigned) cols, 256, 0, (cudaStream_t) stream>>>(x, anchor, ns, delta, tg, gm, E);
    check("looped_ws_combine");
}

void looped_mix_combine(float* x, const float* delta, const float* g, const float* dk, int E, int cols, void* stream) {
    const int64_t n = (int64_t) E * cols;
    if (n <= 0) return;
    mix_combine_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, delta, g, dk, E, n);
    check("looped_mix_combine");
}

void looped_loopcd(float* x, const float* ref, float omega, int E, int cols, void* stream) {
    if (cols <= 0) return;
    loopcd_kernel<<<(unsigned) cols, 256, 0, (cudaStream_t) stream>>>(x, ref, omega, E);
    check("looped_loopcd");
}


// ---- xolotl: weight-space-programming capture (xolotl-dense --wsp-capture).  X is [T][C] (token-contiguous).
static __global__ void wsp_colsum_kernel(const float* X, int C, const float* w, int T, float* acc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float wt = w[t];
        if (wt != 0.0f) s += wt * X[(size_t) t * C + c];
    }
    acc[c] += s;
}
static __global__ void wsp_rownorm_kernel(const float* X, int C, const float* w, float* acc) {
    const int t = blockIdx.x;
    const float wt = w[t];
    if (wt == 0.0f) return;
    __shared__ float red[256];
    float s = 0.0f;
    for (int c = threadIdx.x; c < C; c += 256) { const float v = X[(size_t) t * C + c]; s += v * v; }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(acc, wt * sqrtf(red[0]));
}
void wsp_colsum(const float* X, int C, const float* w, int T, float* acc, void* stream) {
    if (T <= 0 || C <= 0) return;
    wsp_colsum_kernel<<<(unsigned) ((C + 255) / 256), 256, 0, (cudaStream_t) stream>>>(X, C, w, T, acc);
    check("wsp_colsum");
}
void wsp_rownorm(const float* X, int C, const float* w, int T, float* acc, void* stream) {
    if (T <= 0 || C <= 0) return;
    wsp_rownorm_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, C, w, acc);
    check("wsp_rownorm");
}

}  // namespace strata::kernels
