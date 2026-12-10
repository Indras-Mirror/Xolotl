// src/kernels/cuda/lora_stack.cu - see include/strata/kernels/lora_stack.hpp
#include "strata/kernels/lora_stack.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace strata::kernels {
namespace {
constexpr int kMaxR = 256, kChunk = 64, kMaxLayers = 128;   // 10 Dec: 64 -> 256 (Unbound v1.2 QSA deltas are rank 96; stacked adapters add ranks)
static const char* xol_env(const char* x, const char* s) { const char* v = std::getenv(x); return (v && *v) ? v : std::getenv(s); }
struct Ent { const float* a = nullptr; const float* b = nullptr; int in = 0, out = 0, r = 0; };
bool g_on = false;
int g_dev = -1, g_nl = 0;
Ent g_e[kMaxLayers][kLsCount];
float* g_tmp = nullptr;   // [kLsCount][kChunk][kMaxR]: one scratch per target (targets run on different streams)

template <typename T> __device__ __forceinline__ float ld(const T* p) { return (float) *p; }
template <> __device__ __forceinline__ float ld<uint16_t>(const uint16_t* p) { return __half2float(*(const __half*) p); }

template <typename T>
__global__ void ls_ax(const T* __restrict__ x, int ldx, const float* __restrict__ A, int in, float* __restrict__ t) {
    const int j = blockIdx.x, row = blockIdx.y;
    const T* xr = x + (size_t) row * ldx;
    const float* a = A + (size_t) j * in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < in; i += blockDim.x) acc += a[i] * ld<T>(xr + i);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { float s = 0.0f; for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w]; t[row * kMaxR + j] = s; }
}

__global__ void ls_bt(const float* __restrict__ t, const float* __restrict__ B, int r, int out, float* __restrict__ y, int ldy) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    __shared__ float ts[kMaxR];
    if ((int) threadIdx.x < r) ts[threadIdx.x] = t[row * kMaxR + threadIdx.x];
    __syncthreads();
    if (o >= out) return;
    const float* b = B + (size_t) o * r;
    float acc = 0.0f;
    for (int j = 0; j < r; ++j) acc += b[j] * ts[j];
    y[(size_t) row * ldy + o] += acc;
}

template <typename T>
void add_impl(const T* x, int ldx, float* y, int ldy, int64_t layer, int target, int rows, void* stream) {
    if (!g_on || rows <= 0 || layer < 0 || layer >= g_nl || target < 0 || target >= kLsCount) return;
    const Ent& e = g_e[layer][target];
    if (!e.a) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev != g_dev) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = g_tmp + (size_t) target * kChunk * kMaxR;
    for (int r0 = 0; r0 < rows; r0 += kChunk) {
        const int n = rows - r0 < kChunk ? rows - r0 : kChunk;
        ls_ax<T><<<dim3(e.r, n), 256, 0, cs>>>(x + (size_t) r0 * ldx, ldx, e.a, e.in, tmp);
        ls_bt<<<dim3((e.out + 255) / 256, n), 256, 0, cs>>>(tmp, e.b, e.r, e.out, y + (size_t) r0 * ldy, ldy);
    }
}
}  // namespace

bool lora_stack_load_env(int n_layers, std::string& summary, std::string& err) {
    summary.clear();
    const char* path = xol_env("XOLOTL_LORA_STACK", "STRATA_LORA_STACK");
    if (path == nullptr || path[0] == '\0') return true;
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    f.read(magic, 4); f.read((char*) &n, 4);
    if (!f || std::memcmp(magic, "LST1", 4) != 0 || n < 1 || n_layers > kMaxLayers) {
        err = std::string("XOLOTL_LORA_STACK: not an LST1 file (or too many layers): ") + path;
        return false;
    }
    cudaGetDevice(&g_dev);
    g_nl = n_layers;
    size_t bytes = 0;
    int counts[kLsCount] = {};
    for (int i = 0; i < n; ++i) {
        int32_t h[5];
        f.read((char*) h, sizeof h);
        const int L = h[0], tg = h[1], in = h[2], out = h[3], r = h[4];
        if (!f || L < 0 || L >= n_layers || tg < 0 || tg >= kLsCount || r < 1 || r > kMaxR || in < 1 || out < 1) {
            err = std::string("XOLOTL_LORA_STACK: bad entry ") + std::to_string(i) + " in " + path;
            return false;
        }
        std::vector<float> a((size_t) r * in), b((size_t) out * r);
        f.read((char*) a.data(), (std::streamsize) (a.size() * 4));
        f.read((char*) b.data(), (std::streamsize) (b.size() * 4));
        if (!f) { err = std::string("XOLOTL_LORA_STACK: short file ") + path; return false; }
        float *da = nullptr, *db = nullptr;
        if (cudaMalloc(&da, a.size() * 4) != cudaSuccess || cudaMalloc(&db, b.size() * 4) != cudaSuccess ||
            cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "XOLOTL_LORA_STACK: upload failed";
            return false;
        }
        g_e[L][tg] = Ent{da, db, in, out, r};
        bytes += (a.size() + b.size()) * 4;
        ++counts[tg];
    }
    if (cudaMalloc(&g_tmp, (size_t) kLsCount * kChunk * kMaxR * 4) != cudaSuccess) { err = "XOLOTL_LORA_STACK: scratch"; return false; }
    g_on = true;
    char buf[256];
    std::snprintf(buf, sizeof buf, "%d deltas (qkv %d z %d out %d q %d k %d v %d o %d shg %d shu %d shd %d router %d), %.1f MiB of VRAM, from %s",
                  n, counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7], counts[8], counts[9], counts[10],
                  bytes / 1048576.0, path);
    summary = buf;
    return true;
}

bool lora_stack_on() { return g_on; }
bool lora_stack_has(int64_t layer, int target) {
    return g_on && layer >= 0 && layer < g_nl && target >= 0 && target < kLsCount && g_e[layer][target].a != nullptr;
}
void lora_stack_add(const float* x, int ldx, float* y, int ldy, int64_t layer, int target, int rows, void* stream) {
    add_impl<float>(x, ldx, y, ldy, layer, target, rows, stream);
}
void lora_stack_add_f16(const uint16_t* x, int ldx, float* y, int ldy, int64_t layer, int target, int rows, void* stream) {
    add_impl<uint16_t>(x, ldx, y, ldy, layer, target, rows, stream);
}

}  // namespace strata::kernels
