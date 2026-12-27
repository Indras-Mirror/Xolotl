// src/models/museglimmer/exl3_mat.cpp - see exl3_mat.hpp.
#include "models/museglimmer/exl3_mat.hpp"

#include "models/museglimmer/model.hpp"
#include "xolotl/platform/file.hpp"

#include "strata/kernels/exl3.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace xolotl::models::museglimmer {
namespace {
namespace x3 = strata::kernels::exl3;

constexpr int kMaxK2 = 13;   // the paired tiles' and the int8 products' limit (6.5 bits)

struct Record {
    const __half *suh, *svh;
    const uint16_t* trellis;
};
Record record(const Mat& m) {   // [header 16][suh K][svh rows][trellis]
    const auto* suh = reinterpret_cast<const __half*>(m.w + 16);
    return {suh, suh + m.K, reinterpret_cast<const uint16_t*>(suh + m.K + m.rows)};
}
// a head's rotary pairs (GGUF's row order) to its two halves (this engine's)
x3::HeadMap rows_map(const Mat& m) {
    x3::HeadMap h;
    if (m.pairs) h = {0, kHeadDim / 2, 2, 1, (int) (m.rows / kHeadDim)};
    return h;
}
void must(cudaError_t e, const char* what) {   // a wrong product would silently change the output
    if (e != cudaSuccess) throw std::runtime_error(std::string("museglimmer EXL3: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

bool exl3_record_ok(int fd, const TensorRef& t, int64_t rows, int64_t K, std::string& err) {
    const int k2 = t.type - kExl3Type;
    unsigned char h[16] = {};
    uint16_t hk2 = 0, cb = 0;
    uint32_t hk = 0, hn = 0;
    if (k2 < 2 || k2 > kMaxK2 || K % 128 || rows % 128 || t.shape.size() != 2 || (int64_t) t.shape[0] != K || (int64_t) t.shape[1] != rows ||
        t.bytes != x3::record_bytes((int) K, (int) rows, k2) || !platform::pread_all(fd, h, sizeof(h), t.offset)) {
        err = t.name + ": not an EXL3 record of [" + std::to_string(rows) + "][" + std::to_string(K) + "] at 1 to 6.5 bits";
        return false;
    }
    std::memcpy(&hk2, h + 4, 2), std::memcpy(&cb, h + 6, 2), std::memcpy(&hk, h + 8, 4), std::memcpy(&hn, h + 12, 4);
    if (std::memcmp(h, "EXL3", 4) != 0 || hk2 != k2 || cb != 2 || hk != K || hn != rows) {
        err = t.name + ": its EXL3 header does not match the pack's table (or is not the mul1 codebook)";
        return false;
    }
    return true;
}

bool exl3_pair_tiles(const std::vector<Mat*>& mats, std::string& err) {
    size_t most = 0;
    for (const Mat* m : mats) most = std::max(most, (size_t) (m->K * m->rows) * m->exl3() / 16);
    void* tmp = nullptr;
    if (most == 0) return true;
    if (cudaMalloc(&tmp, most) != cudaSuccess) {   // no room: the file's order, slower
        cudaGetLastError();
        return true;
    }
    cudaError_t e = cudaSuccess;
    for (Mat* m : mats) {
        if (e == cudaSuccess) e = x3::pair_tiles(const_cast<uint16_t*>(record(*m).trellis), (int) m->K, (int) m->rows, m->exl3(), tmp, nullptr);
        m->paired = e == cudaSuccess;
    }
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    cudaFree(tmp);
    if (e != cudaSuccess) err = std::string("ordering the EXL3 tiles: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

size_t exl3_window_floats(const Geometry& g) {
    const int E = g.n_embd, F = g.n_ff, qd = g.n_head * g.hd, kd = g.n_kv * g.hd;
    size_t most = 0;
    // any of a call's matrices may share a bitrate
    const auto call = [&](int k, std::initializer_list<int> rows) {
        for (unsigned set = 1; set < 1u << rows.size(); ++set) {
            x3::Job j[x3::kMaxJobsByValue];
            int n = 0, i = 0;
            for (const int r : rows)
                if (set >> i++ & 1) j[n].k = k, j[n++].n = r;
            most = std::max(most, x3::assign_scratch(j, n, x3::kMaxRows));
        }
    };
    call(E, {qd, qd, kd, kd});
    call(qd, {E});
    call(E, {F, F});
    call(F, {E});
    return most + 64;
}

void exl3_window_products(const NativeOut* out, int n, const float* x, int rows, float* scratch, cudaStream_t st) {
    for (int k2 = 2; k2 <= kMaxK2; ++k2) {
        x3::Job jobs[x3::kMaxJobsByValue];
        int nj = 0;
        for (int i = 0; i < n; ++i) {
            const Mat& m = *out[i].m;
            if (m.exl3() != k2) continue;
            const Record r = record(m);
            x3::Job& j = jobs[nj++];
            j.trellis = r.trellis, j.suh = r.suh, j.svh = r.svh;
            j.k = (int) m.K, j.n = (int) m.rows, j.k2 = k2, j.cb = 2;
            j.x_stride = (int) m.K, j.y_stride = (int) m.rows;
            j.xf = x, j.yf = out[i].y;
            j.paired = m.paired, j.out_map = rows_map(m);
        }
        if (nj == 0) continue;
        for (int r0 = 0; r0 < rows; r0 += x3::kMaxRows) {
            const int nr = std::min(x3::kMaxRows, rows - r0);
            x3::assign_scratch(jobs, nj, nr);
            must(x3::grouped_linear_v(jobs, nj, nr, scratch, st), "a window's products");
            for (int i = 0; i < nj; ++i) jobs[i].xf += (size_t) nr * jobs[i].x_stride, jobs[i].yf += (size_t) nr * jobs[i].y_stride;
        }
    }
}

void exl3_prompt_product(const Mat& m, const float* x, float* y, int64_t ld, int rows, const Exl3Prompt& p, cudaStream_t st) {
    const Record r = record(m);
    const int k = (int) m.K, n = (int) m.rows, k2 = m.exl3();
    const x3::HeadMap in, map = rows_map(m);
    const cublasHandle_t h = (cublasHandle_t) p.blas;
    auto* xr = reinterpret_cast<__half*>(p.xr);
    cublasSetStream(h, st);
    must(x3::rows_in(x, 2, nullptr, k, r.suh, in, k, rows, xr, k, st), "a prompt's rows");
    cublasStatus_t e;
    if (n > 2 * k || (k > 2 * n && n >= 1024)) {   // the MLP's: most of the work
        auto* w8 = reinterpret_cast<int8_t*>(p.w);
        must(x3::decode_matrix_i8(r.trellis, k, n, k2, w8, st, m.paired), "a matrix as int8");
        must(x3::rows_quant_i8(xr, k, k, rows, p.x8, k, p.scale, st), "a prompt's int8 rows");
        const int32_t one = 1, zero = 0;
        e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w8, CUDA_R_8I, k, p.x8, CUDA_R_8I, k, &zero, p.z, CUDA_R_32I, n,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (e == CUBLAS_STATUS_SUCCESS) must(x3::rows_out_i8(p.z, n, p.scale, r.svh, map, n, rows, y, ld, st), "a prompt's products");
    } else {   // the attention's lose more to 8 bits
        auto* wh = reinterpret_cast<__half*>(p.w);
        auto* z = reinterpret_cast<__half*>(p.z);
        must(x3::decode_matrix(r.trellis, k, n, k2, 2, wh, st, true, m.paired), "a matrix as fp16");
        must(x3::rows_norm_f16(xr, k, k, rows, p.scale, st), "a prompt's fp16 rows");
        const __half one = __float2half(1.f), zero = __float2half(0.f);
        e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, wh, CUDA_R_16F, k, xr, CUDA_R_16F, k, &zero, z, CUDA_R_16F, n,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
        if (e == CUBLAS_STATUS_SUCCESS) must(x3::rows_out_f16(z, n, p.scale, r.svh, map, n, rows, y, ld, st), "a prompt's products");
    }
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer EXL3: cuBLAS status " + std::to_string((int) e));
}

}  // namespace xolotl::models::museglimmer
