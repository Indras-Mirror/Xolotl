// src/models/qwen4exp/kernels/ple_dev.cu - see include/xolotl/models/qwen4exp/kernels/ple_dev.hpp.
#include "xolotl/models/qwen4exp/kernels/ple_dev.hpp"
#include "xolotl/kernels/f16_bits.hpp"
#include "xolotl/log.hpp"

#include <cuda_runtime.h>
#include <chrono>
#include <mutex>
#include <stdexcept>

namespace xolotl::kernels {
namespace {

__constant__ int8_t kIq4NlDev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int exl3_bytesum_dev(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    return (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
}

// one block per (head, token), one thread per value
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_kernel(PleDev d, const int32_t* __restrict__ tokens,
                                                                      const int32_t* __restrict__ prev2,
                                                                      float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, hd = d.hd;
    __shared__ uint32_t s_row;
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    if (threadIdx.x == 0) {
        // the token's predecessors, oldest first: prev2, then the window's earlier tokens
        int32_t p[2];
        for (int s = 0; s < 2; ++s) {
            const int j = t - 2 + s;   // index into the window; negative reads prev2
            p[s] = j >= 0 ? tokens[j] : *(const volatile int32_t*) (prev2 + 2 + j);
        }
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[t];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            const int32_t v = cut ? TOKEN_NULL : p[(NGRAM_SIZE - 1) - s];
            cut = cut || v < 0 || v == d.consts.eos;
            ctx[s] = cut ? d.consts.eos : v;
        }
        const int n = h / HEADS_PER_NGRAM + 2;
        uint64_t mixed = (uint64_t) ctx[0] * d.consts.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * d.consts.mult[j];
        s_row = (uint32_t) (mixed % d.consts.vocab[h] + d.consts.offset[h]);
    }
    __syncthreads();
    const uint32_t row = s_row;
    float* const o = out + ((size_t) t * PLE_N_HEADS + h) * hd;
    if (row >= d.n_rows) {   // read_row: an out-of-range row reads as zeros
        if ((int) threadIdx.x < hd) o[threadIdx.x] = 0.0f;
        return;
    }
    const uint16_t* src = (const uint16_t*) (d.rows + (size_t) row * d.row_bytes);
    for (int i = threadIdx.x; i < (int) d.row_bytes / 2; i += blockDim.x) s_w[i] = src[i];
    __syncthreads();
    const int i = threadIdx.x;
    if (i >= hd) return;
    if (d.fmt == 0) {   // IQ4_NL: 18-byte blocks, an f16 scale then split halves
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 18;
        const int j = i % 32;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint8_t q = blk[2 + (j & 15)];
        o[i] = __fmul_rn(sc, (float) kIq4NlDev[j < 16 ? (q & 15) : (q >> 4)]);
        return;
    }
    if (d.fmt == 2) {   // Q8_0: 34-byte blocks, an f16 scale then 32 int8
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 34;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        o[i] = __fmul_rn((float) (int8_t) blk[2 + i % 32], sc);
        return;
    }
    if (d.fmt == 3) {   // Q4_1: 20-byte blocks, f16 scale, f16 min, then split halves
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 20;
        const int j = i % 32;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        const float mn = f32_from_f16((uint16_t) (blk[2] | (blk[3] << 8)));
        const uint8_t q = blk[4 + (j & 15)];
        const int code = j < 16 ? (q & 15) : (q >> 4);
        o[i] = __fadd_rn(__fmul_rn((float) code, sc), mn);
        return;
    }
    if (d.fmt == 4) {   // Q4_0: 18-byte blocks, f16 scale then split halves
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 18;
        const int j = i % 32;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint8_t q = blk[2 + (j & 15)];
        const int code = (j < 16 ? (q & 15) : (q >> 4)) - 8;
        o[i] = __fmul_rn((float) code, sc);
        return;
    }
    // EXL3 tail-biting ring: step i's 16-bit state is its own K bits lowest, the earlier steps' above
    const int k = d.exl3_k, words = hd * k / 16;
    const uint32_t mask = (1u << k) - 1;
    const uint16_t* st = s_w + 1;
    auto symbol = [&](int s) {
        const int bit = s * k, lo = bit >> 4, hi = lo + 1 == words ? 0 : lo + 1;
        return ((((uint32_t) st[hi] << 16) | st[lo]) >> (bit & 15)) & mask;
    };
    const int back = (15 + k) / k;
    uint32_t state = 0;
    for (int s = i - back; s <= i; ++s) state = (state << k) | symbol(s < 0 ? s + hd : s);
    state &= 0xffffu;
    const float scale = f32_from_f16(s_w[0]);
    float v = __fmul_rn(d.mul1[exl3_bytesum_dev(state)], scale);
    int hb = PLE_N_HEADS - 1;
    while (hb > 0 && row < d.consts.offset[hb]) --hb;
    v = __fadd_rn(v, d.bias[(size_t) hb * hd + i]);
    o[i] = v;
}

std::mutex g_mu;
PleDev g_dev;
const uint8_t* g_base = nullptr;
bool g_failed = false;

}  // namespace

const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why) {
    std::lock_guard<std::mutex> lk(g_mu);
    PleHostView v;
    if (!table.host_view(v)) {
        why = std::string("the table (") + table.format() + (table.mode() == PleIo::Mmap ? ", in memory" : ", read from the SSD") +
              ") has no device decode";
        return nullptr;
    }
    if (v.hd > PLE_HEAD_DIM || v.row_bytes > (uint32_t) PLE_ROW_BYTES_MAX || (v.row_bytes & 1) != 0 ||
        ((uintptr_t) v.data & 1) != 0) {
        why = "the table's rows do not fit the device decode";
        return nullptr;
    }
    if (g_base == v.data && g_dev.rows != nullptr) return &g_dev;
    if (g_failed) { why = "the table's registration failed earlier"; return nullptr; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t page = 4096;
    // a table held in RAM by its registration with the driver is read through that one; any other is registered here
    const bool held = v.device != nullptr;
    const uintptr_t b0 = held ? (uintptr_t) v.data : (uintptr_t) v.data & ~(uintptr_t) (page - 1);
    const uintptr_t b1 = ((uintptr_t) v.data + (size_t) v.n_rows * v.row_bytes + page - 1) & ~(uintptr_t) (page - 1);
    void* dp = (void*) v.device;
    cudaError_t e = held ? cudaSuccess : cudaHostRegister((void*) b0, b1 - b0, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e == cudaSuccess && !held) e = cudaHostGetDevicePointer(&dp, (void*) b0, 0);
    float *bias = nullptr, *mul1 = nullptr;
    if (e == cudaSuccess && v.fmt == 1) {
        e = cudaMalloc((void**) &bias, sizeof(float) * PLE_N_HEADS * v.hd);
        if (e == cudaSuccess) e = cudaMalloc((void**) &mul1, sizeof(float) * 1021);
        if (e == cudaSuccess) e = cudaMemcpy(bias, v.head_bias, sizeof(float) * PLE_N_HEADS * v.hd, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(mul1, v.mul1_by_sum, sizeof(float) * 1021, cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        g_failed = true;
        why = std::string("the table's registration failed: ") + cudaGetErrorString(e);
        return nullptr;
    }
    g_dev.rows = (const uint8_t*) dp + ((uintptr_t) v.data - b0);
    g_dev.n_rows = v.n_rows;
    g_dev.row_bytes = v.row_bytes;
    g_dev.hd = v.hd;
    g_dev.fmt = v.fmt;
    g_dev.exl3_k = v.exl3_k;
    g_dev.bias = bias;
    g_dev.mul1 = mul1;
    g_dev.consts = consts;
    g_base = v.data;
    if (held)
        xolotl::log::info("xolotl ple", "device gather: reads the %.1f GiB table through the registration that holds it in RAM",
                          (double) (b1 - b0) / (1u << 30));
    else
        xolotl::log::info("xolotl ple", "device gather: %.1f GiB table registered in %.2f s",
                          (double) (b1 - b0) / (1u << 30),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return &g_dev;
}

void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream) {
    if (T < 1 || d.rows == nullptr) throw std::invalid_argument("ple_dev_gather: no table or no tokens");
    ple_dev_gather_kernel<<<dim3(PLE_N_HEADS, (unsigned) T), PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, tokens, prev2, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_gather: ") + cudaGetErrorString(e));
}

}  // namespace xolotl::kernels
