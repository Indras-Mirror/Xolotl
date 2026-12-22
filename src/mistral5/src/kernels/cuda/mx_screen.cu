// src/kernels/cuda/mx_screen.cu - see include/basalt/kernels/mx_screen.hpp.
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

// One thread per 32-weight group: the group's MXFP8 values fitted into the copy.
template <int N_IN>
__global__ void mx_screen_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * NB) return;
    const int64_t row = row0 + i / NB;
    const int g = (int) (i % NB);
    const uint8_t* blk = head + (size_t) row * (N_IN / 128) * kMxBlock + (size_t) (g / 4) * kMxBlock;
    const float d = mxmma::ue8m0_f32(blk[g % 4]);
    const uint8_t* q = blk + 4 + 32 * (g % 4);
    float w[32];
    for (int l = 0; l < 32; l += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[l] | ((uint32_t) q[l + 1] << 8));
        const __half2 v = *reinterpret_cast<const __half2*>(&h2);
        w[l] = d * __low2float(v);
        w[l + 1] = d * __high2float(v);
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN, bool MAPPED>
__global__ void __launch_bounds__(128) mx_screen_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                              const px::X81* __restrict__ x, int n_rows,
                                                              const int32_t* __restrict__ map, float2* __restrict__ cand,
                                                              float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, MAPPED>(sh, (int) blockIdx.x, wq, sc, x, n_rows, map, cand, part);
}

constexpr int kCap = px::kMaxCand;   // 64: a multiple of 16

struct Picked {   // the scratch past the tiles': the listed rows, their approximate and exact scores, their count
    int list[kCap];
    float lp[kCap], ex[kCap];
    int count;
    float prob;
};

// The rows near the best approximate score, padded with the first listed row to a multiple of 16.
template <bool MAPPED>
__global__ void __launch_bounds__(512) mx_screen_collect_kernel(int n_tiles, const float2* __restrict__ cand,
                                                                const int32_t* __restrict__ map, Picked* __restrict__ out,
                                                                int32_t* __restrict__ out_id) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    if (threadIdx.x == 0) f.cnt = 0;
    const int n = px::collect<MAPPED, true>(f, n_tiles, map, cand, out_id, &out->prob);
    const int tid = threadIdx.x;
    if (tid < kCap) {
        out->list[tid] = n == 0 ? 0 : f.list[tid < n ? tid : 0];
        out->lp[tid] = tid < n ? f.lp[tid] : 0.0f;
    }
    if (tid == 0) out->count = n;
}

template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_pick_kernel(int n_tiles, const float2* __restrict__ part,
                                                            const int32_t* __restrict__ map, Picked* __restrict__ in,
                                                            int32_t* __restrict__ out_id, float* __restrict__ out_prob,
                                                            float* __restrict__ out_logprob) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    const int n = in->count, lane = threadIdx.x;
    for (int c = lane; c < n; c += 32) {
        f.list[c] = in->list[c];
        f.lp[c] = in->lp[c];
        f.ex[c] = in->ex[c];
    }
    __syncwarp();
    if (n > 0) px::pick<MAPPED, true>(f, n, n_tiles, map, part, out_id, &in->prob);
    __syncwarp();
    if (lane == 0 && out_prob) *out_prob = in->prob;
    if (lane == 0 && out_logprob) *out_logprob = logf(in->prob);
}

void check_width(int n_in, const char* what) {
    if (!mx_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t picked_at(int64_t n_rows) { return (px::scratch_bytes(n_rows) + 255) / 256 * 256; }

}  // namespace

bool mx_screen_supported(int n_in) noexcept { return n_in == 3072 || n_in == 2048 || n_in == 4096; }

size_t mx_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t mx_screen_scratch_bytes(int64_t n_rows) { return picked_at(n_rows) + sizeof(Picked); }

namespace {
void pack(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n * (n_in / 32) + 127) / 128);
    const uint8_t* h = (const uint8_t*) head_mxfp8;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048) mx_screen_pack_kernel<2048><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else if (n_in == 3072) mx_screen_pack_kernel<3072><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else mx_screen_pack_kernel<4096><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
}
}  // namespace

void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "mx_screen_pack");
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    pack(head_mxfp8, n_in, n_rows, 0, n_rows, screen, s);
    check("mx_screen_pack");
}

void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream) {
    check_width(n_in, "mx_screen_pack_rows");
    if (n <= 0) return;
    pack(head_mxfp8, n_in, n_rows, row0, n, screen, (cudaStream_t) stream);
    check("mx_screen_pack_rows");
}

namespace {
template <int N_IN, bool MAPPED>
void launch_top1(const uint4* wq, const uint32_t* sc, const void* head, const void* x_q8_1, int n_in, int64_t n_rows,
                 const int32_t* map, float2* cand, float2* part, Picked* pk, int32_t* out_id, float* out_prob,
                 float* out_logprob, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    launch_pdl(mx_screen_score_kernel<N_IN, MAPPED>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1,
               (int) n_rows, map, cand, part);
    launch_pdl(mx_screen_collect_kernel<MAPPED>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, map, pk, out_id);
    native_mxfp8_mmvq_rows(head, x_q8_1, n_in, pk->list, &pk->count, kCap, 1, pk->ex, s);
    launch_pdl(mx_screen_pick_kernel<MAPPED>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, map, pk, out_id, out_prob,
               out_logprob);
}
}  // namespace

void mx_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream) {
    check_width(n_in, "mx_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_rows) * px::kPer;
    Picked* pk = (Picked*) ((char*) scratch + picked_at(n_rows));
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_TOP1(N, M) launch_top1<N, M>(wq, sc, head_mxfp8, x_q8_1, n_in, n_rows, map, cand, part, pk, out_id, out_prob, out_logprob, s)
    if (map) {
        if (n_in == 2048) MX_TOP1(2048, true);
        else if (n_in == 3072) MX_TOP1(3072, true);
        else MX_TOP1(4096, true);
    } else {
        if (n_in == 2048) MX_TOP1(2048, false);
        else if (n_in == 3072) MX_TOP1(3072, false);
        else MX_TOP1(4096, false);
    }
#undef MX_TOP1
    check("mx_screen_top1");
}

}  // namespace basalt::kernels
