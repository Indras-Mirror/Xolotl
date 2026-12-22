// src/vision/gemm_cpu.cpp - see gemm_cpu.hpp.  AVX2 + FMA: a 3 x 4 register tile (12 acc + 3 x + 1 w = 16 ymm,
// zero register spills), L2-blocked bf16 column-panel unpack with M-strip cache reuse, and direct fp32 weight reads.
#include "gemm_cpu.hpp"

#include "cpu_pool.hpp"

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include <vector>

namespace basalt::vision {

namespace {

constexpr int kMC = 48;                  // M-strip height (multiple of 3 so full strips run tile<3>)
constexpr int kMaxPanelTiles = 8;        // up to 8 column tiles (32 columns) per unpacked panel
constexpr int kPanelTargetFloats = 1 << 18;  // ~1 MB unpacked panel cap per worker thread

inline float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void round_bf16_range(const float* src, float* dst, size_t n) {
    const __m256i v7fff = _mm256_set1_epi32(0x7fff);
    const __m256i vone = _mm256_set1_epi32(1);
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(0xffff0000u));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vone);
        u = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(u, v7fff), lsb), vmask);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
    for (; i < n; ++i) dst[i] = bf16_round(src[i]);
}

inline void unpack_bf16_row(const uint16_t* src, float* dst, int K) {
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        const __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
        const __m256i w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
        _mm256_storeu_ps(dst + k, _mm256_castsi256_ps(w32));
    }
    for (; k < K; ++k) {
        const uint32_t u = static_cast<uint32_t>(src[k]) << 16;
        std::memcpy(dst + k, &u, 4);
    }
}

inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

// Y rows [m0, m0 + ROWS) x columns [n0, n0 + ncols): 4 weight row pointers in wrows.
// Preserves exact 8-lane accumulation + hsum + scalar tail order (bit-exact with gemm_cpu_neon.cpp).
template <int ROWS>
void tile(const float* X, const float* const wrows[4], float* Y, int m0, int n0, int ncols, int N, int K) {
    __m256 acc[ROWS][4];
    for (int i = 0; i < ROWS; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = _mm256_setzero_ps();
    const float* xr[ROWS];
    for (int i = 0; i < ROWS; ++i) xr[i] = X + static_cast<size_t>(m0 + i) * K;
    const float* wr[4] = {wrows[0], wrows[1], wrows[2], wrows[3]};
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 xv[ROWS];
        for (int i = 0; i < ROWS; ++i) xv[i] = _mm256_loadu_ps(xr[i] + k);
        for (int j = 0; j < 4; ++j) {
            const __m256 wv = _mm256_loadu_ps(wr[j] + k);
            for (int i = 0; i < ROWS; ++i) acc[i][j] = _mm256_fmadd_ps(xv[i], wv, acc[i][j]);
        }
    }
    for (int i = 0; i < ROWS; ++i)
        for (int j = 0; j < ncols; ++j) {
            float s = hsum(acc[i][j]);
            for (int kk = k; kk < K; ++kk) s += xr[i][kk] * wr[j][kk];
            Y[static_cast<size_t>(m0 + i) * N + n0 + j] = s;
        }
}

void run_m_strip(const float* X, const float* const wrows[4], float* Y,
                 int m_lo, int m_hi, int n0, int nc, int N, int K) {
    int m0 = m_lo;
    for (; m0 + 3 <= m_hi; m0 += 3) tile<3>(X, wrows, Y, m0, n0, nc, N, K);
    const int rem = m_hi - m0;
    if (rem == 2) tile<2>(X, wrows, Y, m0, n0, nc, N, K);
    else if (rem == 1) tile<1>(X, wrows, Y, m0, n0, nc, N, K);
}

template <class Work>
void dispatch_range(int units, int threads, Work&& work) {
    vision_parallel_for(units, threads, std::forward<Work>(work));
}

template <class RunBlock>
void dispatch_gemm(int M, int N, int threads, RunBlock run_block) {
    const int ntiles = (N + 3) / 4;
    const int mblocks = (M + kMC - 1) / kMC;
    if (ntiles < threads && mblocks > ntiles) {
        dispatch_range(mblocks, threads, [&](int a, int b) {
            run_block(0, ntiles, a * kMC, std::min(M, b * kMC));
        });
    } else {
        dispatch_range(ntiles, threads, [&](int a, int b) {
            run_block(a, b, 0, M);
        });
    }
}

inline int panel_tiles_for(int K) {
    return std::clamp(static_cast<int>(kPanelTargetFloats / (4LL * K)), 1, kMaxPanelTiles);
}

}  // namespace

// Probed outside the AVX-512 translation unit so hosts without AVX-512 never enter EVEX-compiled code.
bool cpu_has_bf16() { return basalt::platform::cpu_has_avx512_bf16(); }

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    if (M <= 0 || N <= 0 || K < 0) return;
    if (K == 0) {
        std::fill_n(Y, static_cast<size_t>(M) * N, 0.0f);
        return;
    }
    static const bool has_bf16 = cpu_has_bf16();
    if (round_x && has_bf16) { gemm_bf16_avx512(X, W, Y, M, N, K, threads); return; }

    threads = std::max(1, threads);
    if (round_x) {
        const size_t total = static_cast<size_t>(M) * K;
        thread_local std::vector<float> xr;
        if (xr.size() < total) xr.resize(total);
        float* const xr_ptr = xr.data();
        if (threads > 1 && total >= 65536) {
            const int chunks = static_cast<int>(std::min<size_t>(static_cast<size_t>(threads), (total + 8191) / 8192));
            dispatch_range(chunks, chunks, [&](int a, int b) {
                const size_t lo = total * static_cast<size_t>(a) / static_cast<size_t>(chunks);
                const size_t hi = total * static_cast<size_t>(b) / static_cast<size_t>(chunks);
                round_bf16_range(X + lo, xr_ptr + lo, hi - lo);
            });
        } else {
            round_bf16_range(X, xr_ptr, total);
        }
        X = xr_ptr;
    }

    const int panel_tiles = panel_tiles_for(K);
    dispatch_gemm(M, N, threads, [&](int t_lo, int t_hi, int m_start, int m_end) {
        const int cap = std::min(panel_tiles, t_hi - t_lo);
        const size_t wf_need = static_cast<size_t>(cap) * 4 * K;
        thread_local std::vector<float> wf;
        if (wf.size() < wf_need) wf.resize(wf_need);
        for (int p = t_lo; p < t_hi; p += panel_tiles) {
            const int p_end = std::min(t_hi, p + panel_tiles);
            const int p_cnt = p_end - p;
            for (int dt = 0; dt < p_cnt; ++dt) {
                const int n0 = (p + dt) * 4;
                const int nc = std::min(4, N - n0);
                float* base = wf.data() + static_cast<size_t>(dt) * 4 * K;
                for (int j = 0; j < nc; ++j)
                    unpack_bf16_row(W + static_cast<size_t>(n0 + j) * K, base + static_cast<size_t>(j) * K, K);
            }
            for (int m_lo = m_start; m_lo < m_end; m_lo += kMC) {
                const int m_hi = std::min(m_end, m_lo + kMC);
                for (int dt = 0; dt < p_cnt; ++dt) {
                    const int n0 = (p + dt) * 4;
                    const int nc = std::min(4, N - n0);
                    const float* base = wf.data() + static_cast<size_t>(dt) * 4 * K;
                    const float* wrows[4];
                    for (int j = 0; j < 4; ++j) wrows[j] = base + static_cast<size_t>(std::min(j, nc - 1)) * K;
                    run_m_strip(X, wrows, Y, m_lo, m_hi, n0, nc, N, K);
                }
            }
        }
    });
}

void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads) {
    if (M <= 0 || N <= 0 || K < 0) return;
    if (K == 0) {
        std::fill_n(Y, static_cast<size_t>(M) * N, 0.0f);
        return;
    }
    threads = std::max(1, threads);
    const int panel_tiles = panel_tiles_for(K);
    dispatch_gemm(M, N, threads, [&](int t_lo, int t_hi, int m_start, int m_end) {
        for (int p = t_lo; p < t_hi; p += panel_tiles) {
            const int p_end = std::min(t_hi, p + panel_tiles);
            for (int m_lo = m_start; m_lo < m_end; m_lo += kMC) {
                const int m_hi = std::min(m_end, m_lo + kMC);
                for (int t = p; t < p_end; ++t) {
                    const int n0 = t * 4;
                    const int nc = std::min(4, N - n0);
                    const float* wrows[4];
                    for (int j = 0; j < 4; ++j) wrows[j] = W + static_cast<size_t>(n0 + std::min(j, nc - 1)) * K;
                    run_m_strip(X, wrows, Y, m_lo, m_hi, n0, nc, N, K);
                }
            }
        }
    });
}

}  // namespace basalt::vision
