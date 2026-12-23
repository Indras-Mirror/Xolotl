// ds41_exl3_dense.cu - see ds41_exl3_dense.hpp.
#include "ds41_exl3_dense.hpp"

#include "ggml-cuda.h"
#include "strata/core/exl3_ref.hpp"
#include "strata/kernels/exl3.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

namespace gk = strata::kernels::exl3;

namespace {

constexpr int kP = 8;                 // op_params[0..5] = ggml_custom_op_params; ours start at int 8
constexpr long long kRows = 512;      // prompt-path row block
constexpr long long kRows8 = 1024;    // the fast prompt paths'
constexpr int kMaxDev = 16;

template <typename T> T param(const ggml_tensor * t, int i) { T v; std::memcpy(&v, &t->op_params[kP + i], sizeof(T)); return v; }
template <typename T> void set_param(ggml_tensor * t, int i, T v) { std::memcpy(&t->op_params[kP + i], &v, sizeof(T)); }

struct Dev {
    bool ok = false;
    float * scratch = nullptr;  size_t scratch_floats = 0;   // grouped GEMV
    __half * w = nullptr;       size_t w_halfs = 0;          // prompt: W_hat [n][k]
    __half * xr = nullptr;      size_t xr_halfs = 0;         // prompt: rotated rows [kRows][k]
    float * z = nullptr;        size_t z_floats = 0;         // prompt: GEMM out [kRows][n]
    int8_t * x8 = nullptr;      size_t x8_bytes = 0;         // int8 prompt: quantised rows [kRows8][k]
    float * sc = nullptr;                                    // int8 prompt: the rows' scales [kRows8]
    cublasHandle_t h = nullptr;
};
bool g_fast = false;
enum { kExact = 0, kF16 = 1, kI8 = 2 };
// how a matrix reads a prompt.  Fast: int8 for the wide FFN matrices (most of the work), fp16 accumulation for the rest (attention, which loses
// more to 8 bits).  XOLOTL_EXL3_PROMPT = exact | fp16 | int8 | mixed overrides.
int prompt_mode(int k, int n, int k2, int cb) {
    static const int force = [] {
        const char * v = std::getenv("XOLOTL_EXL3_PROMPT");
        return !v ? -1 : !std::strcmp(v, "exact") ? 0 : !std::strcmp(v, "fp16") ? 1 : !std::strcmp(v, "int8") ? 2 : !std::strcmp(v, "mixed") ? 3 : -1;
    }();
    const int want = force >= 0 ? force : g_fast ? 3 : 0;
    if (want == 0) return kExact;
    const bool wide = n > 2 * k || (k > 2 * n && n >= 1024);
    return want >= 2 && (want == 2 || wide) && gk::i8_ok(k, n, k2, cb) ? kI8 : kF16;
}
Dev g_dev[kMaxDev];
std::mutex g_mu;

int gemv_max() {
    static const int v = [] {
        const char * e = std::getenv("STRATA_DENSE_EXL3_GEMV_MAX");
        return e && std::atoi(e) > 0 ? std::atoi(e) : 32;
    }();
    return v;
}

struct Rec { const uint16_t * tr; const __half * suh; const __half * svh; };
Rec rec_at(const uint8_t * base, size_t rec_bytes, int g, int k, int n) {
    const uint8_t * r = base + (size_t) g * rec_bytes;
    Rec o;
    o.suh = reinterpret_cast<const __half *>(r + 16);
    o.svh = reinterpret_cast<const __half *>(r + 16 + 2 * (size_t) k);
    o.tr = reinterpret_cast<const uint16_t *>(r + 16 + 2 * (size_t) k + 2 * (size_t) n);
    return o;
}

void fail(const char * what, cudaError_t e) {
    std::fprintf(stderr, "ds41_exl3_dense: %s: %s\n", what, cudaGetErrorString(e));
    std::abort();   // a wrong product would silently corrupt the model's output
}

// ---------------------------------------------------------------------------------------------------- CUDA path
void mm_cuda(ggml_tensor * dst, void * stream, void *) {
    cudaStream_t s = (cudaStream_t) stream;
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * blob = dst->src[1];
    const int k = param<int>(dst, 0), n = param<int>(dst, 1), k2 = param<int>(dst, 2), cb = param<int>(dst, 3);
    const int G = param<int>(dst, 4);
    const size_t rec_bytes = param<size_t>(dst, 5);
    const bool paired = param<int>(dst, 7) != 0;
    const int64_t T = x->ne[1];
    const float * xd = (const float *) x->data;
    float * yd = (float *) dst->data;
    const uint8_t * base = (const uint8_t *) blob->data;
    int dev = 0;
    cudaGetDevice(&dev);
    Dev & D = g_dev[dev];
    if (!D.ok) { std::fprintf(stderr, "ds41_exl3_dense: device %d has no EXL3 scratch (init)\n", dev); std::abort(); }
    if (T <= gemv_max()) {
        // grouped GEMV: up to 8 jobs (groups) x kMaxRows rows a launch
        for (int g0 = 0; g0 < G; g0 += gk::kMaxJobsByValue) {
            const int nj = std::min(G - g0, gk::kMaxJobsByValue);
            for (int64_t t0 = 0; t0 < T; t0 += gk::kMaxRows) {
                const int rows = (int) std::min<int64_t>(gk::kMaxRows, T - t0);
                gk::Job jobs[gk::kMaxJobsByValue];
                for (int j = 0; j < nj; ++j) {
                    const int g = g0 + j;
                    const Rec r = rec_at(base, rec_bytes, g, k, n);
                    gk::Job & J = jobs[j];
                    J.trellis = r.tr; J.suh = r.suh; J.svh = r.svh;
                    J.k = k; J.n = n; J.k2 = k2; J.cb = cb; J.paired = paired;
                    J.xf = xd + ((size_t) g * T + t0) * k;  J.x_stride = k;
                    J.yf = yd + ((size_t) g * T + t0) * n;  J.y_stride = n;
                }
                const size_t need = gk::assign_scratch(jobs, nj, rows);
                if (need > D.scratch_floats) {
                    std::fprintf(stderr, "ds41_exl3_dense: GEMV scratch %zu > %zu floats\n", need, D.scratch_floats);
                    std::abort();
                }
                const cudaError_t e = gk::grouped_linear_v(jobs, nj, rows, D.scratch, s);
                if (e != cudaSuccess) fail("grouped_linear_v", e);
            }
        }
        return;
    }
    cublasSetStream(D.h, s);
    const gk::HeadMap id;
    const int mode = prompt_mode(k, n, k2, cb);
    if (mode == kF16) {
        // W_hat decoded once per group, rows in 1024-row blocks scaled into range, fp16 GEMM with fp16 accumulation
        __half * z = reinterpret_cast<__half *>(D.z);
        for (int g = 0; g < G; ++g) {
            const Rec r = rec_at(base, rec_bytes, g, k, n);
            cudaError_t e = gk::decode_matrix(r.tr, k, n, k2, cb, D.w, s, true, paired);
            if (e != cudaSuccess) fail("decode_matrix", e);
            const float * xg = xd + (size_t) g * T * k;
            float * yg = yd + (size_t) g * T * n;
            for (int64_t t0 = 0; t0 < T; t0 += kRows8) {
                const int rows = (int) std::min<int64_t>(kRows8, T - t0);
                e = gk::rows_in(xg + (size_t) t0 * k, 2, nullptr, k, r.suh, id, k, rows, D.xr, k, s);
                if (e == cudaSuccess) e = gk::rows_norm_f16(D.xr, k, k, rows, D.sc, s);
                if (e != cudaSuccess) fail("rows_norm_f16", e);
                const __half one = __float2half(1.0f), zero = __float2half(0.0f);
                const cublasStatus_t st = cublasGemmEx(D.h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, D.w, CUDA_R_16F, k, D.xr, CUDA_R_16F, k,
                                                       &zero, z, CUDA_R_16F, n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "ds41_exl3_dense: cublasGemmEx fp16 %d\n", (int) st); std::abort(); }
                e = gk::rows_out_f16(z, n, D.sc, r.svh, id, n, rows, yg + (size_t) t0 * n, n, s);
                if (e != cudaSuccess) fail("rows_out_f16", e);
            }
        }
        return;
    }
    if (mode == kI8) {
        // W8 decoded once per group, rows in 1024-row blocks, int8 x int8 -> int32 GEMM
        int8_t * w8 = reinterpret_cast<int8_t *>(D.w);
        int32_t * z = reinterpret_cast<int32_t *>(D.z);
        for (int g = 0; g < G; ++g) {
            const Rec r = rec_at(base, rec_bytes, g, k, n);
            cudaError_t e = gk::decode_matrix_i8(r.tr, k, n, k2, w8, s, paired);
            if (e != cudaSuccess) fail("decode_matrix_i8", e);
            const float * xg = xd + (size_t) g * T * k;
            float * yg = yd + (size_t) g * T * n;
            for (int64_t t0 = 0; t0 < T; t0 += kRows8) {
                const int rows = (int) std::min<int64_t>(kRows8, T - t0);
                e = gk::rows_in(xg + (size_t) t0 * k, 2, nullptr, k, r.suh, id, k, rows, D.xr, k, s);
                if (e == cudaSuccess) e = gk::rows_quant_i8(D.xr, k, k, rows, D.x8, k, D.sc, s);
                if (e != cudaSuccess) fail("rows_quant_i8", e);
                const int32_t one = 1, zero = 0;
                const cublasStatus_t st = cublasGemmEx(D.h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w8, CUDA_R_8I, k, D.x8, CUDA_R_8I, k,
                                                       &zero, z, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "ds41_exl3_dense: cublasGemmEx int8 %d\n", (int) st); std::abort(); }
                e = gk::rows_out_i8(z, n, D.sc, r.svh, id, n, rows, yg + (size_t) t0 * n, n, s);
                if (e != cudaSuccess) fail("rows_out_i8", e);
            }
        }
        return;
    }
    // prompt path: W_hat decoded once per group, rows in 512-row blocks, fp16 GEMM with fp32 accumulation
    for (int g = 0; g < G; ++g) {
        const Rec r = rec_at(base, rec_bytes, g, k, n);
        cudaError_t e = gk::decode_matrix(r.tr, k, n, k2, cb, D.w, s, true, paired);   // [n][k]
        if (e != cudaSuccess) fail("decode_matrix", e);
        const float * xg = xd + (size_t) g * T * k;
        float * yg = yd + (size_t) g * T * n;
        for (int64_t t0 = 0; t0 < T; t0 += kRows) {
            const int rows = (int) std::min<int64_t>(kRows, T - t0);
            e = gk::rows_in(xg + (size_t) t0 * k, 2, nullptr, k, r.suh, id, k, rows, D.xr, k, s);
            if (e != cudaSuccess) fail("rows_in", e);
            const float one = 1.0f, zero = 0.0f;
            // column-major: Z^T [n x rows] = W_cm^T [n x k] * XR^T [k x rows]   (W row-major [n][k] = col-major k x n)
            const cublasStatus_t st = cublasGemmEx(D.h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, D.w, CUDA_R_16F, k,
                                                   D.xr, CUDA_R_16F, k, &zero, D.z, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                                   CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "ds41_exl3_dense: cublasGemmEx %d\n", (int) st); std::abort(); }
            e = gk::rows_out(D.z, n, r.svh, id, n, rows, yg + (size_t) t0 * n, n, s);
            if (e != cudaSuccess) fail("rows_out", e);
        }
    }
}

ggml_cuda_custom_op g_op{GGML_CUDA_CUSTOM_MAGIC, mm_cuda, nullptr};

// ---------------------------------------------------------------------------------------------------- CPU fallback
// The host oracle (strata/core/exl3_ref: fp16 inputs and outputs, double inside).  For tests only - slow.
void mm_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) return;
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * blob = dst->src[1];
    const int k = param<int>(dst, 0), n = param<int>(dst, 1), k2 = param<int>(dst, 2), cb = param<int>(dst, 3);
    const int G = param<int>(dst, 4);
    const size_t rec_bytes = param<size_t>(dst, 5);
    const int64_t T = x->ne[1];
    const uint8_t * base = (const uint8_t *) blob->data;
    std::vector<uint16_t> xh((size_t) T * k), yh((size_t) T * n);
    for (int g = 0; g < G; ++g) {
        const Rec r = rec_at(base, rec_bytes, g, k, n);
        const float * xg = (const float *) x->data + (size_t) g * T * k;
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = strata::core::exl3::double_to_f16(xg[i]);
        strata::core::exl3::linear_forward(r.tr, (const uint16_t *) r.suh, (const uint16_t *) r.svh, k, n, k2 / 2.0,
                                           (strata::core::exl3::Codebook) cb, xh.data(), (int) T, yh.data());
        float * yg = (float *) dst->data + (size_t) g * T * n;
        for (size_t i = 0; i < yh.size(); ++i) yg[i] = (float) strata::core::exl3::f16_to_double(yh[i]);
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- loader
bool Ds41Exl3Dense::parse(const std::string & d, std::string & err) {
    dir = d;
    std::ifstream idx(d + "/dense_exl3.txt");
    if (!idx) { err = "STRATA_DENSE_EXL3: cannot read " + d + "/dense_exl3.txt"; return false; }
    std::ifstream blob(d + "/dense.exl3", std::ios::binary);
    if (!blob) { err = "STRATA_DENSE_EXL3: cannot read " + d + "/dense.exl3"; return false; }
    blob.seekg(0, std::ios::end);
    const size_t fsize = (size_t) blob.tellg();
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        Ds41Exl3Mat m;
        std::string name;
        if (!(ss >> name >> m.file_off >> m.bytes >> m.groups) || m.groups < 1) { err = "STRATA_DENSE_EXL3: bad line: " + line; return false; }
        if (m.file_off % 256 || m.file_off + m.bytes > fsize) { err = "STRATA_DENSE_EXL3: " + name + ": bad offset/size"; return false; }
        for (int g = 0; g < m.groups; ++g) {
            uint8_t h[16];
            blob.seekg((std::streamoff) (m.file_off + (g ? (size_t) g * m.rec_bytes : 0)));
            if (!blob.read((char *) h, 16) || std::memcmp(h, "EXL3", 4) != 0) { err = "STRATA_DENSE_EXL3: " + name + ": no EXL3 header"; return false; }
            uint16_t k2, cb; uint32_t k, n;
            std::memcpy(&k2, h + 4, 2); std::memcpy(&cb, h + 6, 2); std::memcpy(&k, h + 8, 4); std::memcpy(&n, h + 12, 4);
            if (g == 0) {
                m.k = (int) k; m.n = (int) n; m.k2 = k2; m.cb = cb;
                m.rec_bytes = gk::record_bytes((int) k, (int) n, k2);
                if (m.rec_bytes * (size_t) m.groups != m.bytes) { err = "STRATA_DENSE_EXL3: " + name + ": size != groups x record"; return false; }
            } else if ((int) k != m.k || (int) n != m.n || (int) k2 != m.k2 || (int) cb != m.cb) {
                err = "STRATA_DENSE_EXL3: " + name + ": groups differ in shape / rate";
                return false;
            }
        }
        if (m.k % 128 || m.n % 128 || m.k2 < 2 || m.k2 > 16 || ((m.k2 & 1) && m.cb != 2) || m.cb < 0 || m.cb > 2) {
            err = "STRATA_DENSE_EXL3: " + name + ": unsupported shape / rate (k, n multiples of 128; k2 2..16)";
            return false;
        }
        total_bytes += m.bytes;
        mats[name] = m;
    }
    if (mats.empty()) { err = "STRATA_DENSE_EXL3: " + d + "/dense_exl3.txt lists no tensor"; return false; }
    return true;
}

bool Ds41Exl3Dense::upload(std::string & err) {
    std::ifstream blob(dir + "/dense.exl3", std::ios::binary);
    std::vector<char> buf;
    // tiles in reading order on the card (the file keeps exllamav3's order): the same results, 10-40 % faster products.
    // STRATA_DENSE_EXL3_PAIR=0 keeps the file's order.
    static const bool pair = [] { const char * e = std::getenv("STRATA_DENSE_EXL3_PAIR"); return !e || std::atoi(e) != 0; }();
    size_t tmp_bytes = 0;
    for (const auto & kv : mats) tmp_bytes = std::max(tmp_bytes, kv.second.rec_bytes);
    void * tmp = nullptr;
    for (auto & kv : mats) {
        Ds41Exl3Mat & m = kv.second;
        m.paired = false;
        if (!m.blob) { err = "STRATA_DENSE_EXL3: " + kv.first + " has no tensor"; return false; }
        buf.resize(m.bytes);
        blob.seekg((std::streamoff) m.file_off);
        if (!blob.read(buf.data(), (std::streamsize) m.bytes)) { err = "STRATA_DENSE_EXL3: short read for " + kv.first; return false; }
        ggml_backend_tensor_set(m.blob, buf.data(), 0, m.bytes);
        if (!pair || m.k2 > 13 || ggml_backend_buffer_is_host(m.blob->buffer)) continue;
        if (!tmp && cudaMalloc(&tmp, tmp_bytes) != cudaSuccess) { cudaGetLastError(); tmp = nullptr; continue; }   // no room: the file's order
        cudaError_t e = cudaSuccess;
        for (int g = 0; g < m.groups && e == cudaSuccess; ++g)
            e = gk::pair_tiles(const_cast<uint16_t *>(rec_at((const uint8_t *) m.blob->data, m.rec_bytes, g, m.k, m.n).tr), m.k, m.n, m.k2, tmp, nullptr);
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { err = "STRATA_DENSE_EXL3: pair_tiles " + kv.first + ": " + cudaGetErrorString(e); cudaFree(tmp); return false; }
        m.paired = true;
    }
    if (tmp) cudaFree(tmp);
    return true;
}

void ds41_exl3_prompt_fast(bool on) { g_fast = on; }

bool ds41_exl3_dense_init(const Ds41Exl3Dense & x3, int cuda_device, std::string & err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (cuda_device < 0 || cuda_device >= kMaxDev) { err = "STRATA_DENSE_EXL3: bad CUDA device"; return false; }
    Dev & D = g_dev[cuda_device];
    size_t gemv = 0, w = 0, xr = 0, z = 0, x8 = 0;
    for (const auto & kv : x3.mats) {
        const Ds41Exl3Mat & m = kv.second;
        gk::Job jobs[gk::kMaxJobsByValue];
        const int nj = std::min(m.groups, gk::kMaxJobsByValue);
        for (int j = 0; j < nj; ++j) { jobs[j].k = m.k; jobs[j].n = m.n; jobs[j].k2 = m.k2; jobs[j].cb = m.cb; }
        gemv = std::max(gemv, gk::assign_scratch(jobs, nj, gk::kMaxRows));
        const int mode = prompt_mode(m.k, m.n, m.k2, m.cb);
        const bool m8 = mode != kExact;
        w = std::max(w, (size_t) m.k * m.n / (mode == kI8 ? 2 : 1));
        xr = std::max(xr, (size_t) (m8 ? kRows8 : kRows) * m.k);
        z = std::max(z, (size_t) (m8 ? kRows8 : kRows) * m.n);
        if (m8) x8 = std::max(x8, (size_t) kRows8 * m.k);
    }
    if (D.ok && gemv <= D.scratch_floats && w <= D.w_halfs && xr <= D.xr_halfs && z <= D.z_floats && x8 <= D.x8_bytes) return true;
    gemv = std::max(gemv, D.scratch_floats); w = std::max(w, D.w_halfs); xr = std::max(xr, D.xr_halfs); z = std::max(z, D.z_floats); x8 = std::max(x8, D.x8_bytes);
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(cuda_device);
    if (D.ok) {   // grow (another stage / sidecar with bigger matrices; called at load, no graph in flight)
        cudaDeviceSynchronize();
        cudaFree(D.scratch); cudaFree(D.w); cudaFree(D.xr); cudaFree(D.z); cudaFree(D.x8); cudaFree(D.sc);
        D.x8 = nullptr; D.sc = nullptr;
        D.ok = false;
    }
    bool ok = cudaMalloc(&D.scratch, gemv * 4) == cudaSuccess && cudaMalloc(&D.w, w * 2) == cudaSuccess &&
              cudaMalloc(&D.xr, xr * 2) == cudaSuccess && cudaMalloc(&D.z, z * 4) == cudaSuccess &&
              (x8 == 0 || (cudaMalloc(&D.x8, x8) == cudaSuccess && cudaMalloc(&D.sc, kRows8 * 4) == cudaSuccess)) &&
              (D.h || cublasCreate(&D.h) == CUBLAS_STATUS_SUCCESS);
    if (ok) cublasSetMathMode(D.h, CUBLAS_DEFAULT_MATH);
    cudaSetDevice(prev);
    if (!ok) { err = "STRATA_DENSE_EXL3: scratch / cuBLAS init failed on device " + std::to_string(cuda_device); return false; }
    D.scratch_floats = gemv; D.w_halfs = w; D.xr_halfs = xr; D.z_floats = z; D.x8_bytes = x8;
    D.ok = true;
    std::fprintf(stderr, "ds41: EXL3 dense: %zu tensors, %.2f GB; device %d scratch %.0f MB\n", x3.mats.size(),
                 x3.total_bytes / 1e9, cuda_device, (gemv * 4 + w * 2 + xr * 2 + z * 4 + x8) / 1e6);
    return true;
}

ggml_tensor * ds41_exl3_mm(ggml_context * c, const Ds41Exl3Mat & m, ggml_tensor * x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == m.k && x->ne[2] == m.groups && x->ne[3] == 1);
    if (!ggml_is_contiguous(x)) x = ggml_cont(c, x);
    ggml_tensor * args[2] = {x, m.blob};
    ggml_tensor * y = ggml_custom_4d(c, GGML_TYPE_F32, m.n, x->ne[1], m.groups, 1, args, 2, mm_cpu, 1, &g_op);
    set_param<int>(y, 0, m.k);
    set_param<int>(y, 1, m.n);
    set_param<int>(y, 2, m.k2);
    set_param<int>(y, 3, m.cb);
    set_param<int>(y, 4, m.groups);
    set_param<size_t>(y, 5, m.rec_bytes);
    set_param<int>(y, 7, m.paired ? 1 : 0);
    return y;
}
