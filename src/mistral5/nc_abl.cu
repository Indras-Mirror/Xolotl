// nc_abl.cu - runtime uncensor sidecar for the Mistral 5 engine (see nc_abl.hpp).
#include "nc_abl.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace strata::nemochonk {

namespace {
constexpr int kMaxK = 8;

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// y[t] -= s Q (Q^T y[t]);  Q [H][k] row-major (h-th row = the k basis coordinates of dimension h)
__global__ void k_abl_proj(__nv_bfloat16* __restrict__ y, int H, const float* __restrict__ Q, int k, float s) {
    __shared__ float red[kMaxK][8];
    __shared__ float c[kMaxK];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __nv_bfloat16* row = y + (size_t) t * H;
    float acc[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) acc[j] = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        const float v = __bfloat162float(row[h]);
        const float* q = Q + (size_t) h * k;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < k) acc[j] = fmaf(q[j], v, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) {
        float a = acc[j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[j][warp] = a;
    }
    __syncthreads();
    if (tid < kMaxK) {
        float a = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) a += red[tid][w];
        c[tid] = a * s;
    }
    __syncthreads();
    for (int h = tid; h < H; h += blockDim.x) {
        const float* q = Q + (size_t) h * k;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < k) d = fmaf(q[j], c[j], d);
        row[h] = __float2bfloat16(__bfloat162float(row[h]) - d);
    }
}

// out[h] = sum_r f_r streams[last][r][h]  (the wide read's mix before its RMSNorm), f_r = sigmoid(read) unless prebaked
__global__ void k_abl_read(const float* __restrict__ streams, const float* __restrict__ read, int T, int H, int R, bool prebaked,
                           float* __restrict__ out) {
    const float* st = streams + (size_t) (T - 1) * R * H;
    float f[4];
    for (int r = 0; r < R && r < 4; ++r) f[r] = prebaked ? read[r] : sigm(read[r]);
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < H; h += gridDim.x * blockDim.x) {
        float m = 0.0f;
        for (int r = 0; r < R && r < 4; ++r) m = fmaf(st[(size_t) r * H + h], f[r], m);
        out[h] = m;
    }
}
}  // namespace

void nc_abl_proj_bf16(__nv_bfloat16* y, int T, int H, const float* Q, int k, float s, cudaStream_t stream) {
    if (T <= 0 || k <= 0 || s == 0.0f || !Q) return;
    k_abl_proj<<<T, 256, 0, stream>>>(y, H, Q, k > kMaxK ? kMaxK : k, s);
}

void nc_abl_read_last(const float* streams, const float* read_param, int T, int H, int R, bool prebaked, float* out,
                      cudaStream_t stream) {
    if (T <= 0) return;
    k_abl_read<<<(H + 255) / 256, 256, 0, stream>>>(streams, read_param, T, H, R, prebaked, out);
}

bool NcAblFile::load(const std::string& spec, int n_blocks, int H, std::string& err) {
    std::string path = spec;
    float scale = 1.0f;
    const size_t cpos = spec.rfind(':');
    if (cpos != std::string::npos && cpos + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + cpos + 1, &end);
        if (end && *end == '\0') { scale = v; path = spec.substr(0, cpos); }
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "--abl-proj: cannot open " + path; return false; }
    char magic[4];
    int32_t E = 0, k = 0, nl = 0;
    f.read(magic, 4);
    f.read((char*) &E, 4);
    if (!f || E != H) { err = "--abl-proj: " + path + ": dim " + std::to_string(E) + " != model " + std::to_string(H); return false; }
    blocks.assign((size_t) n_blocks, Block{});
    if (std::memcmp(magic, "ABLQ", 4) == 0) {
        f.read((char*) &k, 4);
        if (!f || k < 1 || k > 8) { err = "--abl-proj: bad ABLQ header"; return false; }
        std::vector<float> one((size_t) E * k);
        f.read((char*) one.data(), (std::streamsize) (one.size() * 4));
        for (auto& b : blocks) { b.k = k; b.s0 = b.s1 = scale; b.q = one; }
    } else if (std::memcmp(magic, "ABL2", 4) == 0 || std::memcmp(magic, "ABL3", 4) == 0) {
        const bool v3 = magic[3] == '3';
        f.read((char*) &nl, 4);
        f.read((char*) &k, 4);
        if (!f || k < 1 || k > 8 || nl < 1 || nl > 4096) { err = "--abl-proj: bad header in " + path; return false; }
        for (int l = 0; l < nl; ++l) {
            int32_t kk = 0;
            float a = 0.0f, b = 0.0f;
            f.read((char*) &kk, 4);
            f.read((char*) &a, 4);
            if (v3) f.read((char*) &b, 4); else b = a;
            std::vector<float> q((size_t) E * k);
            f.read((char*) q.data(), (std::streamsize) (q.size() * 4));
            if (!f || kk < 0 || kk > k) { err = "--abl-proj: bad layer record " + std::to_string(l); return false; }
            if (l < n_blocks && kk > 0) {
                // keep the first kk columns, packed [E][kk]
                Block& B = blocks[(size_t) l];
                B.k = kk;
                B.s0 = a * scale;
                B.s1 = b * scale;
                B.q.resize((size_t) E * kk);
                for (int e = 0; e < E; ++e)
                    for (int j = 0; j < kk; ++j) B.q[(size_t) e * kk + j] = q[(size_t) e * k + j];
            }
        }
        if (nl != n_blocks)
            std::fprintf(stderr, "[nc] --abl-proj: %s has %d layers, the model %d blocks (extra ignored, missing off)\n",
                         path.c_str(), nl, n_blocks);
    } else {
        err = "--abl-proj: " + path + " is not an ABLQ/ABL2/ABL3 file (ABL4 not supported here)";
        return false;
    }
    int on = 0;
    for (const auto& b : blocks) on += (b.k > 0 && (b.s0 != 0.0f || b.s1 != 0.0f));
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s x%.3g: %d of %d blocks", path.c_str(), scale, on, n_blocks);
    summary = buf;
    return true;
}

}  // namespace strata::nemochonk
