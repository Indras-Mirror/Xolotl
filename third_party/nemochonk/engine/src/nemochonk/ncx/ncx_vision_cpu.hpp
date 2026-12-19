// ncx_vision_cpu.hpp - internal: CPU (RAM + all cores) path of the Pixtral vision encoder (see ncx_vision.hpp).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ncx {
struct Pack;
}

namespace ncxv {

// float -> bf16-representable float (round to nearest even), the rounding torch applies on every bf16 store
inline float bf16r(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}
inline float bf16_to_f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// persistent worker pool: run(n, f) calls f(task, worker) for task in [0, n) on all workers (+ the caller)
struct Pool {
    explicit Pool(int nthreads);
    ~Pool();
    int size() const { return nth; }
    void run(int ntasks, const std::function<void(int, int)>& f);

  private:
    void worker(int id);
    int nth = 1;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    const std::function<void(int, int)>* fn = nullptr;
    std::atomic<int> next{0};
    int total = 0, gen = 0, busy = 0;
    bool stop = false;
};

// weight matrix [N, K] packed in 16-row panels: element (n, k) at [(n/16)*Kp + k]*16 + n%16
struct CpuMat {
    int N = 0, K = 0, Kp = 0;  // Kp = K rounded up to 64 (zero padded)
    bool q8 = false;           // int8 + per-(row, 64-col group) scale (S8_K), else fp32
    bool fwht = false;         // stored rotated: W x = W' (H x), H = normalised FWHT128 per 128-block
    std::vector<int8_t> q;
    std::vector<float> s;  // [(n/16)*(Kp/64) + g]*16 + n%16
    std::vector<float> f;
    size_t bytes() const { return q.size() + s.size() * 4 + f.size() * 4; }
};
void pack_s8k(const uint8_t* raw, int N, int K, bool fwht, CpuMat& m);
void pack_bf16(const uint16_t* w, int N, int K, CpuMat& m);

// Y[M, N] (fp32) = X[M, K] W^T.  X rows have stride ldx >= K; X is transformed (FWHT / padding) into the pool scratch.
void cpu_linear(Pool& pool, const CpuMat& W, const float* X, int M, size_t ldx, float* Y, std::vector<float>& xscratch);

bool avx2_available();

struct CpuVision {
    int threads = 0;
    bool round_bf16 = true;  // round activations to bf16 where the reference stores bf16 (false: fp32 throughout)
    int attn_gemm_min_n = 1024;  // patches from which attention runs through the packed GEMM (env NCXV_ATTN_GEMM_MIN)
    bool load(const ncx::Pack& pk, std::string& err);
    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err);
    size_t ram_bytes() const;

    std::unique_ptr<Pool> pool;
    CpuMat patch, merger, w_in, w_out;
    std::vector<float> ln_pre, pre_mm;
    struct Layer {
        std::vector<float> attn_norm, ffn_norm;
        CpuMat wq, wk, wv, wo, w1, w2, w3;
    };
    std::vector<Layer> layers;
    size_t scratch_bytes = 0;
};

}  // namespace ncxv
