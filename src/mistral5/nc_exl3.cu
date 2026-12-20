// nc_exl3.cu - XQ-EXL3 routed experts for the Mistral 5 engine: sidecar loader, GPU lane, CPU lane (see nc_exl3.hpp).
#include "nc_exl3.hpp"

#include "strata/kernels/exl3.hpp"
#include "strata/dsv41/exl3_cpu.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include <fcntl.h>
#include <unistd.h>

namespace strata::nemochonk {

namespace x3 = strata::kernels::exl3;
namespace xc = strata::dsv41k::cpu;

// ---------------------------------------------------------------------------------------------------- sidecar
NcExl3Sidecar::~NcExl3Sidecar() {
    if (fd_ >= 0) ::close(fd_);
}

static bool parse_mat(const uint8_t* hdr, uint32_t base, int want_k, int want_n, int want_k2, int want_cb, NcExl3Mat& m,
                      size_t& rec_bytes, std::string& err) {
    if (std::memcmp(hdr, "EXL3", 4) != 0) { err = "bad record magic"; return false; }
    uint16_t k2, cb;
    uint32_t k, n;
    std::memcpy(&k2, hdr + 4, 2);
    std::memcpy(&cb, hdr + 6, 2);
    std::memcpy(&k, hdr + 8, 4);
    std::memcpy(&n, hdr + 12, 4);
    if ((int) k != want_k || (int) n != want_n || (int) k2 != want_k2 || (int) cb != want_cb) {
        char b[256];
        std::snprintf(b, sizeof b, "record header k %u n %u k2 %u cb %u != table k %d n %d k2 %d cb %d", k, n, k2, cb, want_k,
                      want_n, want_k2, want_cb);
        err = b;
        return false;
    }
    if (k2 < 2 || k2 > 16 || ((k2 & 1) && cb != 2) || cb > 2 || k % 128 || n % 128) { err = "unsupported record"; return false; }
    m.k = (int) k;
    m.n = (int) n;
    m.k2 = k2;
    m.cb = cb;
    m.suh = base + 16;
    m.svh = m.suh + 2 * k;
    m.trellis = m.svh + 2 * n;
    rec_bytes = x3::record_bytes((int) k, (int) n, k2);
    return true;
}

bool NcExl3Sidecar::load(const std::string& dir, int n_blocks, int n_experts, int latent, int hidden, std::string& err) {
    n_blocks_ = n_blocks;
    n_experts_ = n_experts;
    tab_.assign((size_t) n_blocks * (size_t) n_experts, NcExl3Expert{});
    const std::string tpath = dir + "/exl3_experts.txt", bpath = dir + "/experts.exl3";
    std::ifstream tf(tpath);
    if (!tf) { err = "EXL3 sidecar: cannot open " + tpath; return false; }
    fd_ = ::open(bpath.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "EXL3 sidecar: cannot open " + bpath + ": " + std::strerror(errno); return false; }
    const off_t fsize = ::lseek(fd_, 0, SEEK_END);
    std::string line;
    int ln = 0;
    while (std::getline(tf, line)) {
        ++ln;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        long long blk, ex, k21, k22, cb;
        unsigned long long off, bytes;
        if (!(is >> blk >> ex >> off >> bytes >> k21 >> k22 >> cb)) {
            err = "EXL3 sidecar: bad line " + std::to_string(ln) + " in " + tpath;
            return false;
        }
        if (blk < 0 || blk >= n_blocks || ex < 0 || ex >= n_experts) {
            err = "EXL3 sidecar: line " + std::to_string(ln) + ": block/expert out of range";
            return false;
        }
        if (off + bytes > (unsigned long long) fsize) {
            err = "EXL3 sidecar: line " + std::to_string(ln) + ": blob past the end of experts.exl3";
            return false;
        }
        NcExl3Expert& e = tab_[(size_t) blk * (size_t) n_experts + (size_t) ex];
        if (e.bytes) { err = "EXL3 sidecar: duplicate entry line " + std::to_string(ln); return false; }
        uint8_t h[16];
        size_t r1 = 0, r2 = 0;
        std::string perr;
        if (::pread(fd_, h, 16, (off_t) off) != 16 || !parse_mat(h, 0, latent, hidden, (int) k21, (int) cb, e.w1, r1, perr)) {
            err = "EXL3 sidecar: line " + std::to_string(ln) + " w1: " + (perr.empty() ? "read failed" : perr);
            return false;
        }
        if (::pread(fd_, h, 16, (off_t) (off + r1)) != 16 ||
            !parse_mat(h, (uint32_t) r1, hidden, latent, (int) k22, (int) cb, e.w2, r2, perr)) {
            err = "EXL3 sidecar: line " + std::to_string(ln) + " w2: " + (perr.empty() ? "read failed" : perr);
            return false;
        }
        if (r1 + r2 != bytes) {
            err = "EXL3 sidecar: line " + std::to_string(ln) + ": blob bytes " + std::to_string(bytes) + " != records " +
                  std::to_string(r1 + r2);
            return false;
        }
        e.file_off = off;
        e.bytes = bytes;
        ++n_listed_;
    }
    path_ = dir;
    return true;
}

bool NcExl3Sidecar::read_blob(const NcExl3Expert& e, void* dst, std::string& err) const {
    size_t done = 0;
    while (done < e.bytes) {
        const ssize_t r = ::pread(fd_, (uint8_t*) dst + done, e.bytes - done, (off_t) (e.file_off + done));
        if (r <= 0) { err = "EXL3 sidecar: read failed: " + std::string(std::strerror(errno)); return false; }
        done += (size_t) r;
    }
    return true;
}

int NcExl3Sidecar::count(int block) const {
    int c = 0;
    for (int e = 0; e < n_experts_; ++e) c += find(block, e) ? 1 : 0;
    return c;
}

// ---------------------------------------------------------------------------------------------------- GPU lane
namespace {
constexpr int kNB = 256;   // groups per batch

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }

__global__ void k_gather(const __nv_bfloat16* __restrict__ lat, const int32_t* __restrict__ tok, int rows, int L,
                         float* __restrict__ x) {
    const int gi = blockIdx.y, r = blockIdx.z;
    const int t = tok[gi * 8 + r];
    float* dst = x + ((size_t) gi * rows + r) * L;
    const __nv_bfloat16* src = lat + (size_t) t * L;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < L; i += gridDim.x * blockDim.x) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_act(float* __restrict__ h, size_t n, float s, float inv_s) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = h[i];
        float a = 0.0f;
        if (v > 0.0f) {
            float c = bf16r(s * tanhf(v * inv_s));
            a = c > 0.0f ? c * c : 0.0f;
        }
        h[i] = bf16r(a);
    }
}

__global__ void k_scatter(const float* __restrict__ y, const int32_t* __restrict__ tok, const float* __restrict__ wt, int rows,
                          int L, float* __restrict__ out) {
    const int gi = blockIdx.y, r = blockIdx.z;
    const int t = tok[gi * 8 + r];
    const float w = wt[gi * 8 + r];
    const float* src = y + ((size_t) gi * rows + r) * L;
    float* dst = out + (size_t) t * L;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < L; i += gridDim.x * blockDim.x) atomicAdd(dst + i, w * src[i]);
}
}  // namespace

void NcExl3GpuScratch::release() {
    cudaFree(x); cudaFree(h); cudaFree(y); cudaFree(lin); cudaFree(tok); cudaFree(wt); cudaFree(jobs);
    x = h = y = lin = nullptr; tok = nullptr; wt = nullptr; jobs = nullptr; nb = 0; lin_floats = 0;
    cudaFree(rx); cudaFree(rr); cudaFree(rw); cudaFree(rz); cudaFree(rh); cudaFree(rtok); cudaFree(rwt);
    rx = rz = rh = rwt = nullptr; rr = rw = nullptr; rtok = nullptr; rmax = rtot = 0;
}

bool NcExl3GpuScratch::ensure_rows(int want_max, int want_tot, int latent, int hidden, std::string& err) {
    auto al = [&](void** p, size_t b) {
        cudaFree(*p);
        *p = nullptr;
        if (cudaMalloc(p, b) != cudaSuccess) { err = "EXL3 rows lane: cudaMalloc " + std::to_string(b) + " B failed"; return false; }
        return true;
    };
    if (want_max > rmax) {
        const int r = std::max(want_max, 64);
        if (!al((void**) &rx, (size_t) r * latent * 4) || !al((void**) &rr, (size_t) r * hidden * 2) ||
            !al((void**) &rz, (size_t) r * hidden * 4) || !al((void**) &rh, (size_t) r * hidden * 4))
            return false;
        if (!rw && !al((void**) &rw, (size_t) latent * hidden * 2)) return false;
        rmax = r;
    }
    if (want_tot > rtot) {
        const int r = std::max(want_tot, 256);
        if (!al((void**) &rtok, (size_t) r * 4) || !al((void**) &rwt, (size_t) r * 4)) return false;
        rtot = r;
    }
    return true;
}

int nc_exl3_rows_min() {
    static const int v = [] {
        const char* e = std::getenv("XOLOTL_NC_EXL3_ROWS");
        return e && std::atoi(e) > 0 ? std::atoi(e) : 24;
    }();
    return v;
}

namespace {
__global__ void k_gather_idx(const __nv_bfloat16* __restrict__ lat, const int32_t* __restrict__ tok, int L, float* __restrict__ x) {
    const int r = blockIdx.y;
    const __nv_bfloat16* src = lat + (size_t) tok[r] * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) x[(size_t) r * L + i] = __bfloat162float(src[i]);
}
__global__ void k_scatter_idx(const float* __restrict__ y, const int32_t* __restrict__ tok, const float* __restrict__ wt, int L,
                              float* __restrict__ out) {
    const int r = blockIdx.y;
    const float w = wt[r];
    float* dst = out + (size_t) tok[r] * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) atomicAdd(dst + i, w * y[(size_t) r * L + i]);
}
}  // namespace

bool nc_exl3_experts_rows(const NcExl3RowsJob* jobs, int n_jobs, const int32_t* tok, const float* wt, int total,
                          const __nv_bfloat16* latent_in, float* latent_accum, int L, int I, float clamp_scale,
                          cublasHandle_t cublas, NcExl3GpuScratch& s, cudaStream_t stream, std::string& err) {
    if (n_jobs <= 0) return true;
    int rmax = 0;
    for (int i = 0; i < n_jobs; ++i) rmax = std::max(rmax, jobs[i].rows);
    if (!s.ensure_rows(rmax, total, L, I, err)) return false;
    cudaMemcpyAsync(s.rtok, tok, (size_t) total * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(s.rwt, wt, (size_t) total * 4, cudaMemcpyHostToDevice, stream);
    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;
    auto linear = [&](const uint8_t* blob, const NcExl3Mat& m, const float* xin, int rows, float* yout) -> bool {
        // xin [rows][m.k] f32 -> yout [rows][m.n] f32 = x W (EXL3: H(H(x * suh) W') * svh)
        cudaError_t e = x3::rows_in(xin, 2, nullptr, m.k, (const __half*) (blob + m.suh), x3::HeadMap{}, m.k, rows,
                                    (__half*) s.rr, m.k, stream);
        if (e == cudaSuccess)
            e = x3::decode_matrix((const uint16_t*) (blob + m.trellis), m.k, m.n, m.k2, m.cb, (__half*) s.rw, stream, true);
        if (e != cudaSuccess) { err = std::string("EXL3 rows lane: ") + cudaGetErrorString(e); return false; }
        // Z (row-major [rows][n]) = Xr [rows][k] . Wt^T, Wt = rw [n][k]  ->  col-major Z^T (n x rows) = Wt (n x k) . Xr^T
        const cublasStatus_t cs = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, m.n, rows, m.k, &one, s.rw, CUDA_R_16F, m.k,
                                               s.rr, CUDA_R_16F, m.k, &zero, s.rz, CUDA_R_32F, m.n, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT);
        if (cs != CUBLAS_STATUS_SUCCESS) { err = "EXL3 rows lane: cublasGemmEx failed " + std::to_string((int) cs); return false; }
        e = x3::rows_out(s.rz, m.n, (const __half*) (blob + m.svh), x3::HeadMap{}, m.n, rows, yout, m.n, stream);
        if (e != cudaSuccess) { err = std::string("EXL3 rows lane: ") + cudaGetErrorString(e); return false; }
        return true;
    };
    for (int i = 0; i < n_jobs; ++i) {
        const NcExl3RowsJob& J = jobs[i];
        if (J.rows <= 0) continue;
        for (int r0 = 0; r0 < J.rows; r0 += 65535) {
            const int rows = std::min(65535, J.rows - r0);
            const int32_t* dtok = s.rtok + J.row0 + r0;
            k_gather_idx<<<dim3(1, rows), 256, 0, stream>>>(latent_in, dtok, L, s.rx);
            if (!linear(J.blob, J.meta->w1, s.rx, rows, s.rh)) return false;
            const size_t nh = (size_t) rows * I;
            k_act<<<(unsigned) std::min<size_t>((nh + 255) / 256, 8192), 256, 0, stream>>>(s.rh, nh, clamp_scale, 1.0f / clamp_scale);
            if (!linear(J.blob, J.meta->w2, s.rh, rows, s.rx)) return false;
            k_scatter_idx<<<dim3(1, rows), 256, 0, stream>>>(s.rx, dtok, s.rwt + J.row0 + r0, L, latent_accum);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("EXL3 rows lane: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool NcExl3GpuScratch::ensure(int want, int latent, int hidden, std::string& err) {
    if (nb >= want) return true;
    release();
    auto al = [&](void** p, size_t b) {
        if (cudaMalloc(p, b) != cudaSuccess) { err = "EXL3 lane: cudaMalloc " + std::to_string(b) + " B failed"; return false; }
        return true;
    };
    const size_t g8 = (size_t) want * 8;
    if (!al((void**) &x, g8 * latent * 4) || !al((void**) &h, g8 * hidden * 4) || !al((void**) &y, g8 * latent * 4) ||
        !al((void**) &tok, g8 * 4) || !al((void**) &wt, g8 * 4) || !al(&jobs, (size_t) 2 * want * sizeof(x3::Job) + (size_t) want * 8 * 8))
        return false;
    nb = want;
    return true;
}

bool nc_exl3_experts_gpu(const NcExl3GpuGroup* groups, int n_groups, const __nv_bfloat16* latent_in, float* latent_accum,
                         int latent, int hidden, float clamp_scale, NcExl3GpuScratch& s, cudaStream_t stream,
                         std::string& err) {
    if (n_groups <= 0) return true;
    if (!s.ensure(std::min(n_groups, kNB), latent, hidden, err)) return false;
    // bucket by row count: one grouped_linear call takes one `rows`
    std::vector<int> order((size_t) n_groups);
    for (int i = 0; i < n_groups; ++i) order[(size_t) i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return groups[a].count < groups[b].count; });
    std::vector<x3::Job> j1, j2;
    std::vector<int32_t> htok;
    std::vector<float> hwt;
    std::vector<uint8_t> pack;
    for (size_t p = 0; p < order.size();) {
        const int rows = groups[order[p]].count;
        size_t q = p;
        while (q < order.size() && groups[order[q]].count == rows && (int) (q - p) < s.nb) ++q;
        const int nb = (int) (q - p);
        j1.assign((size_t) nb, x3::Job{});
        j2.assign((size_t) nb, x3::Job{});
        htok.assign((size_t) nb * 8, 0);
        hwt.assign((size_t) nb * 8, 0.0f);
        for (int i = 0; i < nb; ++i) {
            const NcExl3GpuGroup& G = groups[order[p + (size_t) i]];
            const NcExl3Mat &a = G.meta->w1, &b = G.meta->w2;
            for (int r = 0; r < rows; ++r) { htok[(size_t) i * 8 + r] = G.tok[r]; hwt[(size_t) i * 8 + r] = G.wt[r]; }
            x3::Job& A = j1[(size_t) i];
            A.trellis = (const uint16_t*) (G.blob + a.trellis);
            A.suh = (const __half*) (G.blob + a.suh);
            A.svh = (const __half*) (G.blob + a.svh);
            A.k = a.k; A.n = a.n; A.k2 = a.k2; A.cb = a.cb;
            A.xf = s.x + (size_t) i * rows * latent; A.x_stride = latent;
            A.yf = s.h + (size_t) i * rows * hidden; A.y_stride = hidden;
            x3::Job& B = j2[(size_t) i];
            B.trellis = (const uint16_t*) (G.blob + b.trellis);
            B.suh = (const __half*) (G.blob + b.suh);
            B.svh = (const __half*) (G.blob + b.svh);
            B.k = b.k; B.n = b.n; B.k2 = b.k2; B.cb = b.cb;
            B.xf = s.h + (size_t) i * rows * hidden; B.x_stride = hidden;
            B.yf = s.y + (size_t) i * rows * latent; B.y_stride = latent;
        }
        const size_t need = std::max(x3::assign_scratch(j1.data(), nb, rows), x3::assign_scratch(j2.data(), nb, rows));
        if (need > s.lin_floats) {
            cudaFree(s.lin);
            s.lin = nullptr;
            if (cudaMalloc((void**) &s.lin, need * 4) != cudaSuccess) { err = "EXL3 lane: scratch alloc failed"; return false; }
            s.lin_floats = need;
        }
        // one H2D copy: [jobs1 nb][jobs2 nb][tok nb*8][wt nb*8] packed in the device job buffer
        x3::Job* dj1 = (x3::Job*) s.jobs;
        x3::Job* dj2 = dj1 + nb;
        int32_t* dtok = (int32_t*) (dj2 + nb);
        float* dwt = (float*) (dtok + (size_t) nb * 8);
        pack.resize((size_t) 2 * nb * sizeof(x3::Job) + (size_t) nb * 8 * 8);
        std::memcpy(pack.data(), j1.data(), (size_t) nb * sizeof(x3::Job));
        std::memcpy(pack.data() + (size_t) nb * sizeof(x3::Job), j2.data(), (size_t) nb * sizeof(x3::Job));
        std::memcpy(pack.data() + (size_t) 2 * nb * sizeof(x3::Job), htok.data(), (size_t) nb * 8 * 4);
        std::memcpy(pack.data() + (size_t) 2 * nb * sizeof(x3::Job) + (size_t) nb * 8 * 4, hwt.data(), (size_t) nb * 8 * 4);
        cudaMemcpyAsync(s.jobs, pack.data(), pack.size(), cudaMemcpyHostToDevice, stream);
        k_gather<<<dim3(1, nb, rows), 256, 0, stream>>>(latent_in, dtok, rows, latent, s.x);
        cudaError_t e = x3::grouped_linear(j1.data(), dj1, nb, rows, s.lin, stream);
        if (e == cudaSuccess) {
            const size_t nh = (size_t) nb * rows * hidden;
            k_act<<<(unsigned) std::min<size_t>((nh + 255) / 256, 4096), 256, 0, stream>>>(s.h, nh, clamp_scale, 1.0f / clamp_scale);
            e = x3::grouped_linear(j2.data(), dj2, nb, rows, s.lin, stream);
        }
        if (e == cudaSuccess) {
            k_scatter<<<dim3(1, nb, rows), 256, 0, stream>>>(s.y, dtok, dwt, rows, latent, latent_accum);
            e = cudaGetLastError();
        }
        if (e != cudaSuccess) { err = std::string("EXL3 lane: ") + cudaGetErrorString(e); return false; }
        // the host vectors are reused next batch: pageable async H2D copies stage the source before returning
        p = q;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------- CPU lane
static xc::Exl3Part part_of(const uint8_t* blob, const NcExl3Mat& m) {
    xc::Exl3Part p;
    p.trellis = (const uint32_t*) (blob + m.trellis);
    p.suh = (const uint16_t*) (blob + m.suh);
    p.svh = (const uint16_t*) (blob + m.svh);
    p.k = m.k;
    p.n = m.n;
    p.K = m.k2 / 2;
    p.K2 = (m.k2 & 1) ? m.k2 : 0;
    return p;
}

static inline float bf16r_h(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

// band outputs for cnt activations of matrix m (input k values each) -> y[i][128]
static void band_n(const xc::Exl3Part& m, const float* const* x, int cnt, int c0, float (*y)[128]) {
    std::vector<float> xh((size_t) cnt * m.k);
    float xs[8], acc[8][128];
    const float* xp[8];
    float* ap[8];
    for (int i = 0; i < cnt; ++i) {
        xs[i] = xc::exl3_cpu_prepare(m, x[i], xh.data() + (size_t) i * m.k);
        xp[i] = xh.data() + (size_t) i * m.k;
        ap[i] = acc[i];
    }
    if (m.K2 & 1) {   // half rates: only the one-activation band kernel takes them (band_acc_n reads K alone)
        for (int i = 0; i < cnt; ++i) xc::exl3_cpu_band_acc(m, xp[i], c0, 0, m.k / 16, ap[i]);
    } else {
        xc::exl3_cpu_band_acc_n(m, xp, cnt, c0, 0, m.k / 16, ap);
    }
    for (int i = 0; i < cnt; ++i) xc::exl3_cpu_band_out(m, acc[i], xs[i], c0, y[i]);
}

void nc_exl3_cpu_w1_band(const uint8_t* blob, const NcExl3Expert& e, const float* const* x, int cnt, int band,
                         float clamp_scale, float* const* inter) {
    const xc::Exl3Part m = part_of(blob, e.w1);
    float y[8][128];
    const int c0 = band * 128;
    band_n(m, x, cnt, c0, y);
    for (int i = 0; i < cnt; ++i)
        for (int j = 0; j < 128; ++j) {
            const float v = y[i][j];
            float a = 0.0f;
            if (v > 0.0f) {
                const float c = bf16r_h(clamp_scale * std::tanh(v / clamp_scale));
                a = c > 0.0f ? c * c : 0.0f;
            }
            inter[i][c0 + j] = bf16r_h(a);
        }
}

void nc_exl3_cpu_w2_band(const uint8_t* blob, const NcExl3Expert& e, const float* const* inter, int cnt, int band,
                         float* const* out, const float* wt) {
    const xc::Exl3Part m = part_of(blob, e.w2);
    float y[8][128];
    const int c0 = band * 128;
    band_n(m, inter, cnt, c0, y);
    for (int i = 0; i < cnt; ++i)
        for (int j = 0; j < 128; ++j) out[i][c0 + j] += wt[i] * y[i][j];
}

}  // namespace strata::nemochonk
