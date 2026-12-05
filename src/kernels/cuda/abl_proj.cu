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
float* g_q[kMaxDev] = {};          // [nl or 1][E][kmax]

__global__ void abl_proj_kernel(float* __restrict__ y, int ld, int E, const float* __restrict__ Q, int k, float s) {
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
            if (lane == 0) red[j][0] = a * s;
        }
    }
    __syncthreads();
    float t[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) t[j] = red[j][0];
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
    std::vector<float> q;
    if (f && std::memcmp(magic, "ABLQ", 4) == 0) {             // one basis, every layer, strength = the spec's scale
        f.read((char*) &k, 4);
        if (!f || E != n_embd || k < 1 || k > kMaxK) { err = "--abl-proj: bad ABLQ header in " + path; return false; }
        q.resize((size_t) E * k);
        f.read((char*) q.data(), (std::streamsize) (q.size() * sizeof(float)));
        g_nl = 0; g_kmax = k; g_k[0] = k; g_s[0] = s;
    } else if (f && std::memcmp(magic, "ABL2", 4) == 0) {      // per layer: int32 k, float strength, float Q[E][kmax]; scale multiplies
        f.read((char*) &nl, 4); f.read((char*) &k, 4);
        if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) { err = "--abl-proj: bad ABL2 header in " + path; return false; }
        q.assign((size_t) nl * E * k, 0.0f);
        for (int l = 0; l < nl; ++l) {
            int32_t kl = 0; float sl = 0.0f;
            f.read((char*) &kl, 4); f.read((char*) &sl, 4);
            f.read((char*) (q.data() + (size_t) l * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
            if (!f || kl < 0 || kl > k) { err = "--abl-proj: bad ABL2 layer record in " + path; return false; }
            g_k[l] = kl; g_s[l] = sl * s;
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
    }
    cudaSetDevice(cur);
    g_E = E; g_on = s != 0.0f;
    int active = 0;
    for (int l = 0; l < (g_nl ? g_nl : 1); ++l) active += g_k[l] > 0 && g_s[l] != 0.0f;
    char buf[200];
    if (g_nl) std::snprintf(buf, sizeof buf, "per layer, rank <= %d, %d of %d layers, scale x%.3f, token mixer + MoE block outputs", k, active, g_nl, s);
    else std::snprintf(buf, sizeof buf, "rank %d, strength %.3f, token mixer + MoE block outputs of every layer", k, s);
    summary = buf;
    return true;
}

bool abl_proj_on() { return g_on; }

void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream) {
    if (!g_on || rows <= 0 || layer < 0) return;
    const int li = g_nl ? (int) layer : 0;
    if (g_nl && layer >= g_nl) return;
    if (g_k[li] <= 0 || g_s[li] == 0.0f) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev || g_q[dev] == nullptr) return;
    const float* q = g_q[dev] + (size_t) li * g_E * g_kmax;
    abl_proj_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(y, ld, g_E, q, g_kmax, g_s[li]);
}

}  // namespace strata::kernels
