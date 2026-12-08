// src/kernels/cuda/abl_proj.cu - see include/strata/kernels/abl_proj.hpp
#include "strata/kernels/abl_proj.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kMaxK = 8;
constexpr int kMaxDev = 16;
constexpr int kMaxLayers = 256;
bool g_on = false;
int g_E = 0, g_kmax = 0;
int g_nl = 0;                      // 0 = one basis for every layer (ABLQ), else per layer (ABL2)
int g_k[kMaxLayers] = {};
float g_s[kMaxLayers] = {};
float g_s2[kMaxLayers] = {};       // ABL3: the MoE-block strength (ABLQ/ABL2: = g_s)
float* g_q[kMaxDev] = {};          // [nl or 1][E][kmax]

float* g_m[kMaxDev] = {};          // ABL4: [nl][2 sites][kmax][kmax] (y -= Q M Q^T y), else null

__global__ void abl_proj_kernel(float* __restrict__ y, int ld, int E, const float* __restrict__ Q, int k, float s,
                                const float* __restrict__ M) {
    float* row = y + (size_t) blockIdx.x * (size_t) ld;
    float acc[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) acc[j] = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = row[i];
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < k) acc[j] += v * Q[(size_t) i * k + j];
    }
    __shared__ float red[kMaxK][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) {
        float a = acc[j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[j][warp] = a;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) {
            float a = lane < nw ? red[j][lane] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[j][0] = M ? a : a * s;
        }
    }
    __syncthreads();
    float t[kMaxK];
    if (M) {   // ABL4: t = M c (two stacked projections, exact)
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) {
            float d = 0.0f;
            for (int q = 0; q < k; ++q) d += M[j * k + q] * red[q][0];
            t[j] = j < k ? d : 0.0f;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) t[j] = red[j][0];
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < k) d += t[j] * Q[(size_t) i * k + j];
        row[i] -= d;
    }
}

}  // namespace

bool abl_proj_load(const std::string& spec, int n_embd, std::string& summary, std::string& err) {
    std::string path = spec;
    float s = 1.0f;
    const size_t c = spec.rfind(':');
    if (c != std::string::npos && c + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + c + 1, &end);
        if (end != nullptr && *end == '\0') { s = v; path = spec.substr(0, c); }
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "--abl-proj: cannot open " + path; return false; }
    char magic[4];
    int32_t E = 0, k = 0, nl = 0;
    f.read(magic, 4); f.read((char*) &E, 4);
    std::vector<float> q, abl4_m;
    if (f && std::memcmp(magic, "ABLQ", 4) == 0) {             // one basis, every layer, strength = the spec's scale
        f.read((char*) &k, 4);
        if (!f || E != n_embd || k < 1 || k > kMaxK) { err = "--abl-proj: bad ABLQ header in " + path; return false; }
        q.resize((size_t) E * k);
        f.read((char*) q.data(), (std::streamsize) (q.size() * sizeof(float)));
        g_nl = 0; g_kmax = k; g_k[0] = k; g_s[0] = s; g_s2[0] = s;
    } else if (f && (std::memcmp(magic, "ABL2", 4) == 0 || std::memcmp(magic, "ABL3", 4) == 0)) {
        const bool v3 = magic[3] == '3';      // per layer: int32 k, float strength, float Q[E][kmax]; scale multiplies
        f.read((char*) &nl, 4); f.read((char*) &k, 4);
        if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) { err = "--abl-proj: bad ABL2 header in " + path; return false; }
        q.assign((size_t) nl * E * k, 0.0f);
        for (int l = 0; l < nl; ++l) {
            int32_t kl = 0; float sl = 0.0f, sl2 = 0.0f;
            f.read((char*) &kl, 4); f.read((char*) &sl, 4);
            if (v3) f.read((char*) &sl2, 4); else sl2 = sl;
            f.read((char*) (q.data() + (size_t) l * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
            if (!f || kl < 0 || kl > k) { err = "--abl-proj: bad ABL2 layer record in " + path; return false; }
            g_k[l] = kl; g_s[l] = sl * s; g_s2[l] = sl2 * s;
        }
        g_nl = nl; g_kmax = k;
    } else if (f && std::memcmp(magic, "ABL4", 4) == 0) {      // per layer: int32 k, float M[2][kmax][kmax], float Q[E][kmax]
        f.read((char*) &nl, 4); f.read((char*) &k, 4);
        if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) { err = "--abl-proj: bad ABL4 header in " + path; return false; }
        q.assign((size_t) nl * E * k, 0.0f);
        abl4_m.assign((size_t) nl * 2 * k * k, 0.0f);
        for (int l = 0; l < nl; ++l) {
            int32_t kl = 0;
            f.read((char*) &kl, 4);
            f.read((char*) (abl4_m.data() + (size_t) l * 2 * k * k), (std::streamsize) ((size_t) 2 * k * k * sizeof(float)));
            f.read((char*) (q.data() + (size_t) l * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
            if (!f || kl < 0 || kl > k) { err = "--abl-proj: bad ABL4 layer record in " + path; return false; }
            for (int i = 0; i < 2 * k * k; ++i) abl4_m[(size_t) l * 2 * k * k + i] *= s;   // SCALE scales M (approx. for stacks)
            g_k[l] = kl; g_s[l] = kl > 0 ? 1.0f : 0.0f; g_s2[l] = g_s[l];
        }
        g_nl = nl; g_kmax = k;
    } else {
        err = "--abl-proj: " + path + " is not an ABLQ/ABL2 file";
        return false;
    }
    if (!f) { err = "--abl-proj: short file " + path; return false; }
    int ndev = 0, cur = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { err = "--abl-proj: no CUDA device"; return false; }
    cudaGetDevice(&cur);
    for (int d = 0; d < ndev && d < kMaxDev; ++d) {
        cudaSetDevice(d);
        if (cudaMalloc(&g_q[d], q.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(g_q[d], q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaSetDevice(cur);
            err = "--abl-proj: upload to CUDA" + std::to_string(d) + " failed";
            return false;
        }
        if (!abl4_m.empty() && (cudaMalloc(&g_m[d], abl4_m.size() * sizeof(float)) != cudaSuccess ||
                                cudaMemcpy(g_m[d], abl4_m.data(), abl4_m.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            cudaSetDevice(cur);
            err = "--abl-proj: ABL4 matrix upload to CUDA" + std::to_string(d) + " failed";
            return false;
        }
    }
    cudaSetDevice(cur);
    g_E = E; g_on = s != 0.0f;
    int active = 0;
    for (int l = 0; l < (g_nl ? g_nl : 1); ++l) active += g_k[l] > 0 && (g_s[l] != 0.0f || g_s2[l] != 0.0f);
    char buf[200];
    if (g_nl) std::snprintf(buf, sizeof buf, "per layer, rank <= %d, %d of %d layers, scale x%.3f, token mixer + MoE block outputs", k, active, g_nl, s);
    else std::snprintf(buf, sizeof buf, "rank %d, strength %.3f, token mixer + MoE block outputs of every layer", k, s);
    summary = buf;
    return true;
}

bool abl_proj_on() { return g_on; }

void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream, int site) {
    if (!g_on || rows <= 0 || layer < 0) return;
    const int li = g_nl ? (int) layer : 0;
    if (g_nl && layer >= g_nl) return;
    const float sl = site == 1 ? g_s2[li] : g_s[li];
    if (g_k[li] <= 0 || sl == 0.0f) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev || g_q[dev] == nullptr) return;
    const float* q = g_q[dev] + (size_t) li * g_E * g_kmax;
    const float* m = g_m[dev] ? g_m[dev] + ((size_t) li * 2 + (site == 1 ? 1 : 0)) * g_kmax * g_kmax : nullptr;
    abl_proj_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(y, ld, g_E, q, g_kmax, sl, m);
}


// ---- XOLOTL_HEAD_LORA (STRATA_HEAD_LORA also read): logits += B (A x) -------------------------------------------------------------------------
namespace {
static const char* xol_env(const char* x, const char* s) { const char* v = std::getenv(x); return (v && *v) ? v : std::getenv(s); }
constexpr int kHlMaxR = 64, kHlMaxRows = 64;
bool g_hl_on = false;
int g_hl_r = 0, g_hl_E = 0, g_hl_dev = -1;
int64_t g_hl_V = 0;
float *g_hl_A = nullptr, *g_hl_B = nullptr, *g_hl_t = nullptr;

__global__ void hl_ax_kernel(const float* __restrict__ x, int ldx, const float* __restrict__ A, int E, int r,
                             float* __restrict__ t) {
    const int j = blockIdx.x, row = blockIdx.y;
    const float* xr = x + (size_t) row * ldx;
    const float* a = A + (size_t) j * E;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) acc += a[i] * xr[i];
    __shared__ float red[256];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) t[row * kHlMaxR + j] = red[0];
}

__global__ void hl_bt_kernel(const float* __restrict__ t, const float* __restrict__ B, int r, int64_t V,
                             float* __restrict__ logits, int ldl) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    __shared__ float ts[kHlMaxR];
    if ((int) threadIdx.x < r) ts[threadIdx.x] = t[row * kHlMaxR + threadIdx.x];
    __syncthreads();
    if (v >= V) return;
    const float* b = B + v * r;
    float acc = 0.0f;
    for (int j = 0; j < r; ++j) acc += b[j] * ts[j];
    logits[(size_t) row * ldl + v] += acc;
}
}  // namespace

bool head_lora_load_env(int n_embd, int64_t n_vocab, std::string& summary, std::string& err) {
    summary.clear();
    const char* path = xol_env("XOLOTL_HEAD_LORA", "STRATA_HEAD_LORA");
    if (path == nullptr || path[0] == '\0') return true;
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t r = 0, E = 0, V = 0;
    f.read(magic, 4); f.read((char*) &r, 4); f.read((char*) &E, 4); f.read((char*) &V, 4);
    if (!f || std::memcmp(magic, "HLRA", 4) != 0 || r < 1 || r > kHlMaxR || E != n_embd || (int64_t) V != n_vocab) {
        err = std::string("XOLOTL_HEAD_LORA: bad header (want HLRA, r <= 64, E = n_embd, V = n_vocab) in ") + path;
        return false;
    }
    std::vector<float> A((size_t) r * E), B((size_t) V * r);
    f.read((char*) A.data(), (std::streamsize) (A.size() * 4));
    f.read((char*) B.data(), (std::streamsize) (B.size() * 4));
    if (!f) { err = std::string("XOLOTL_HEAD_LORA: short file ") + path; return false; }
    cudaGetDevice(&g_hl_dev);
    if (cudaMalloc(&g_hl_A, A.size() * 4) != cudaSuccess || cudaMalloc(&g_hl_B, B.size() * 4) != cudaSuccess ||
        cudaMalloc(&g_hl_t, (size_t) kHlMaxRows * kHlMaxR * 4) != cudaSuccess ||
        cudaMemcpy(g_hl_A, A.data(), A.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_hl_B, B.data(), B.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "XOLOTL_HEAD_LORA: upload failed";
        return false;
    }
    g_hl_r = r; g_hl_E = E; g_hl_V = V; g_hl_on = true;
    char buf[160];
    std::snprintf(buf, sizeof buf, "rank %d over %d tokens, %.1f MiB of VRAM, from %s", r, V,
                  (double) (A.size() + B.size()) * 4 / 1048576.0, path);
    summary = buf;
    return true;
}

bool head_lora_on() { return g_hl_on; }

void head_lora_rows(const float* x, int ldx, float* logits, int ldl, int rows, void* stream) {
    if (!g_hl_on || rows <= 0) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev != g_hl_dev) return;   // one device (the head's)
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int r0 = 0; r0 < rows; r0 += kHlMaxRows) {
        const int n = rows - r0 < kHlMaxRows ? rows - r0 : kHlMaxRows;
        hl_ax_kernel<<<dim3(g_hl_r, n), 256, 0, cs>>>(x + (size_t) r0 * ldx, ldx, g_hl_A, g_hl_E, g_hl_r, g_hl_t);
        hl_bt_kernel<<<dim3((unsigned) ((g_hl_V + 255) / 256), n), 256, 0, cs>>>(g_hl_t, g_hl_B, g_hl_r, g_hl_V,
                                                                                 logits + (size_t) r0 * ldl, ldl);
    }
}


// ---- STRATA_KV_FP4SIM: NVFP4 round trip on K/V rows ---------------------------------------------------------------
namespace {
__device__ float e4m3_round(float x) {   // x >= 0
    if (x <= 0.0f) return 0.0f;
    if (x >= 448.0f) return 448.0f;
    int e = (int) floorf(log2f(x));
    if (e < -6) e = -6;                    // subnormal step 2^-9
    const float p = exp2f((float) e);
    return rintf(x / p * 8.0f) / 8.0f * p;
}
__device__ float e2m1_round(float a) {   // a >= 0, nearest of 0 .5 1 1.5 2 3 4 6
    if (a < 0.25f) return 0.0f;
    if (a < 0.75f) return 0.5f;
    if (a < 1.25f) return 1.0f;
    if (a < 1.75f) return 1.5f;
    if (a < 2.5f) return 2.0f;
    if (a < 3.5f) return 3.0f;
    if (a < 5.0f) return 4.0f;
    return 6.0f;
}
// one block of 256 threads per 256-wide row; 16 groups of 16
__global__ void fp4sim_kernel(float* __restrict__ x) {
    float* r = x + (size_t) blockIdx.x * 256;
    const int i = threadIdx.x;
    const float v = r[i];
    __shared__ float gmax[16], rmax;
    float a = fabsf(v);
    for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 16));
    if ((i & 15) == 0) gmax[i >> 4] = a;
    __syncthreads();
    if (i == 0) { float m = 0.0f; for (int g = 0; g < 16; ++g) m = fmaxf(m, gmax[g]); rmax = m; }
    __syncthreads();
    if (rmax <= 0.0f) return;
    const float gs = rmax / (6.0f * 448.0f);                 // row (tensor) scale: block scales land in E4M3 range
    const float bs = e4m3_round(gmax[i >> 4] / 6.0f / gs) * gs;
    if (bs <= 0.0f) { r[i] = 0.0f; return; }
    const float q = e2m1_round(fabsf(v) / bs) * bs;
    r[i] = v < 0.0f ? -q : q;
}
}  // namespace

bool kv_fp4sim_on() {
    static const bool on = [] { const char* e = xol_env("XOLOTL_KV_FP4SIM", "STRATA_KV_FP4SIM"); return e && e[0] == '1'; }();
    return on;
}

void kv_fp4sim(float* k, float* v, int64_t n_rows256, void* stream) {
    if (!kv_fp4sim_on() || n_rows256 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    fp4sim_kernel<<<(unsigned) n_rows256, 256, 0, cs>>>(k);
    fp4sim_kernel<<<(unsigned) n_rows256, 256, 0, cs>>>(v);
}

}  // namespace strata::kernels
