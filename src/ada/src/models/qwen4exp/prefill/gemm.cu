#include <vector>
// src/models/qwen4exp/prefill/gemm.cu - see include/xolotl/models/qwen4exp/prefill/gemm.hpp.
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/kernels/dequant_bf16.hpp"
#include "xolotl/prefill/i8_gemm.hpp"
#include "xolotl/prefill/q8_gemm.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <tuple>
#include "xolotl/core/diag.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/log.hpp"
#include "ple_warm.hpp"


namespace xolotl::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        xolotl::log::error("xolotl", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) xolotl::log::warn("xolotl", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}



// ---------------------------------------------------------------- thin products
// Y[T, N] = X[T, K] . W[N, K]^T for N <= kThinMaxN (a GDN gate pair, a router, a one-row gate): one kernel of our own
// instead of cuBLAS, whose first launch of each shape's kernel costs milliseconds of host heuristics and a lazy module
// load inside the first prompt.  A block takes 64 tokens x 64 rows of W over the whole K in steps of 64 (cp.async, three
// stages), each warp 32 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros.
// The sum order depends on nothing but K, so every card gives the same bits.
constexpr int TH_BM = 64, TH_BN = 64, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2));
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e];
                }
        }
}
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct PinnedWidth {
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    bool ok = false;
    size_t need_ws = 0;
};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<std::pair<int, int64_t>, PinnedWidth> bc;   // (device, T) -> (X, Y, algo_check)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    if (!ok)
        xolotl::log::warn("xolotl", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts and algo check of one (device, width) of a shape, made once.
PinnedWidth pinned_layouts(Pinned& p, cublasLtHandle_t lt, int device, int type, int64_t N, int64_t K, int64_t T,
                           int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    const auto key = std::make_pair(device, T);
    if (const auto it = p.bc.find(key); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {};
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const bool ok = cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS;
    return p.bc.emplace(key, PinnedWidth{b, c, ok, ok ? chk.workspaceSize : 0}).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    xolotl::log::warn("xolotl", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

detail::PleWarmGate& ple_warm_gate() {
    static detail::PleWarmGate gate;
    return gate;
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    // The prompt path's kernel files, and cuBLAS's products at the prompt's shapes, now, on zeroed memory of its own:
    // each loads its kernels on the first launch (milliseconds to tens of milliseconds each, cuBLAS's heuristics too),
    // which would otherwise stall the first prompt.  The thin products (N <= 256) are our own kernel; cuBLAS keeps the
    // FP16 native projections and the PLE block's key and value products (BF16, at the chunk sizes of the list below).
    warm_prompt_kernels();
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    // The PLE products run over sub-batches of a long chunk (up to the whole chunk), and cuBLAS picks a different kernel
    // for a long M than for a short one: each distinct kernel loads on its first launch (about ten milliseconds the first
    // long one).  Warm a short and the long sizes a prompt chunk reaches; the long ones when the card has the room.
    const int64_t T16 = 256, N16 = 8192, K16 = 2048, E = xolotl::kernels::ple_n_embd(), HD = xolotl::kernels::ple_hc_dim();
    size_t free_b = 0, total_b = 0;
    const bool have_mem = xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    if (!have_mem) (void) cudaGetLastError();
    auto warm_need = [&](int64_t t) -> size_t {
        return (size_t) t * std::max(HD, E) * 4 + (size_t) t * std::max(K16, E) * 2 +
               (size_t) std::max(N16 * K16, HD * E) * 2 + (96u << 20);
    };
    if (!have_mem || !detail::ple_warm_fits(free_b, warm_need(4096))) return true;
    std::vector<int64_t> warm_t = {4096};
    for (const int64_t t : {16384, 32768}) {
        if (detail::ple_warm_fits(free_b, warm_need(t), 4ull << 30)) warm_t.push_back(t);   // leave the card's other users their room
    }
    const int64_t kWarmMax = warm_t.back();
    const size_t wb = (size_t) std::max(N16 * K16, HD * E) * 2, xb = (size_t) kWarmMax * std::max(K16, E) * 2,
                 yb = (size_t) kWarmMax * std::max(N16, HD) * 4, wsb = 32u << 20;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, wb + xb + yb + wsb) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;   // no room for the warm-up: the first prompt pays the loads
    }
    cublasHandle_t h = g_prepared[dev];
    void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
    float* Y = (float*) (tmp + wb + xb);
    const float alpha = 1.0f, beta = 0.0f;
    cudaMemset(tmp, 0, wb + xb);
    note(cublasSetWorkspace(h, ws, wsb), "cublasSetWorkspace");
    note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N16, (int) T16, (int) K16, &alpha, W, CUDA_R_16F, (int) K16, X,
                      CUDA_R_16F, (int) K16, &beta, Y, CUDA_R_32F, (int) N16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
         "cublasGemmEx f16 warm-up");
    for (const int64_t wt : warm_t)
        for (const int64_t n : {HD, E})
            note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) wt, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                              CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx bf16 warm-up");
    cudaDeviceSynchronize();
    note(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    cudaFree(tmp);
    // the warm-up is best-effort, as its malloc path is: an error it left set would fail the first read's next drain
    (void) cudaGetLastError();
    return true;
}

void Gemm::warm_ple_products(int64_t rows) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const int64_t E = xolotl::kernels::ple_n_embd(), HD = xolotl::kernels::ple_hc_dim();
    auto query_free = [](size_t& free_b) -> bool {
        size_t total_b = 0;
        if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    ple_warm_gate().try_schedule(dev, rows, E, HD, query_free, [dev, rows, E, HD](const detail::PleWarmPlan& plan) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        size_t free_b = 0, total_b = 0;
        if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
            !detail::ple_warm_fits(free_b, plan.need_bytes)) {
            (void) cudaGetLastError();
            return;
        }
        cublasHandle_t h = nullptr;
        cudaStream_t st = nullptr;
        uint8_t* tmp = nullptr;
        if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS &&
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMalloc((void**) &tmp, plan.alloc_bytes) == cudaSuccess) {
            void *W = tmp, *X = tmp + plan.wb, *ws = tmp + plan.wb + plan.xb + plan.yb;
            float* Y = (float*) (tmp + plan.wb + plan.xb);
            const float alpha = 1.0f, beta = 0.0f;
            cudaMemsetAsync(tmp, 0, plan.wb + plan.xb, st);
            cublasSetStream(h, st);
            cublasSetWorkspace(h, ws, plan.wsb);
            for (const int64_t n : {HD, E})
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) E, &alpha, W, CUDA_R_16BF,
                             (int) E, X, CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(st);
        }
        if (h != nullptr) cublasDestroy(h);
        if (st != nullptr) cudaStreamDestroy(st);
        if (tmp != nullptr) cudaFree(tmp);
        (void) cudaGetLastError();
    });
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    // the workspace after the stream: cublasSetStream resets a handle to the default pool, which this model's start
    // shrinks (ModelAdapter::blas_own_workspaces)
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later), set after the
    // stream (cublasSetStream resets a handle to the default pool, see init_external).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && thin_fits(X, W, N, K, beta)) {
        thin(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
        return;
    }
    const float alpha = 1.0f;
    if (lt_ != nullptr && (device_ == 0 || xolotl::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const PinnedWidth w = pinned_layouts(p, (cublasLtHandle_t) lt_, device_, type, N, K, T, ldy);
            if (w.b != nullptr && w.ok && w.need_ws <= ws_bytes_) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, w.b, &beta, Y, w.c, Y, w.c,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    if (prefill::i8::plane_bytes(T, K) > i8_act_bytes_) {
        xolotl::log::error("xolotl", "prefill i8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    if (X != nullptr)
        prefill::i8::quantize(X, x_type == 1 ? prefill::i8::In::F16 : prefill::i8::In::BF16, T, K, K, i8_act_, stream_);
    prefill::i8::Segment seg[prefill::i8::kMaxSegments];
    for (int i = 0; i < n; ++i)
        seg[i] = {outs[i].codes, outs[i].N, outs[i].Y, outs[i].ldy > 0 ? outs[i].ldy : outs[i].N, (const float*) outs[i].scales};
    // the dequantization scratch is free between products: a split-K product's int32 sums
    prefill::i8::gemm_segmented(seg, n, K, i8_act_, T, epi, stream_, scratch_, (size_t) scratch_elems_ * sizeof(uint16_t));
}

void Gemm::bind_i8(void* plane, size_t bytes) {
    i8_act_ = plane;
    i8_act_bytes_ = bytes;
}

void Gemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K,
              int64_t ldy, float beta) {
    const I8Out o{codes, scales, N, Y, ldy};
    i8_multi(X, x_type, T, K, &o, 1, beta != 0.0f ? prefill::i8::Epilogue::Add : prefill::i8::Epilogue::Store);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    xolotl::kernels::Hc8View v;
    if (xolotl::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            xolotl::log::error("xolotl", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            xolotl::log::error("xolotl", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            xolotl::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    bool one_launch = n >= 1 && n <= 3;
    for (int i = 0; one_launch && i < n; ++i) {
        xolotl::kernels::Hc8View v;
        one_launch = !(xolotl::kernels::hc8_view(segs[i].W, v) && v.owned) && thin_fits(X, segs[i].W, segs[i].N, K, 0.0f);
    }
    if (!one_launch) {
        for (int i = 0; i < n; ++i) bf16_w(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy);
        return;
    }
    ThinSegs sg{};
    sg.n = n;
    for (int i = 0; i < n; ++i) {
        sg.W[i] = segs[i].W; sg.Y[i] = segs[i].Y; sg.N[i] = (int) segs[i].N;
        sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
    }
    thin_launch(false, X, sg, T, K, 0.0f, (cudaStream_t) stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "prefill gemm: thin products: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    xolotl::kernels::Hc8View v;
    if (!xolotl::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    xolotl::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi)
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, beta != 0.0f ? prefill::q8::Epilogue::Add : prefill::q8::Epilogue::Store);
        return;
    }
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { xolotl::log::error("xolotl", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            xolotl::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    xolotl::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

void Gemm::q8_act(const uint16_t* X, int64_t T, int64_t K) {
    if (prefill::q8::act_bytes(T, K) > i8_act_bytes_) {
        xolotl::log::error("xolotl", "prefill q8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    prefill::q8::quantize_h(X, false, T, K, K, i8_act_, stream_);
}

int64_t Gemm::q8_rows(int64_t N, int64_t K) const {
    // the most rows (all of them, or a multiple of 128) whose planes fit the scratch
    const auto fits = [&](int64_t n) {
        return (((size_t) n * (size_t) K + 15) & ~size_t(15)) + prefill::q8::scale_plane_bytes(n, K) <=
               (size_t) scratch_elems_ * sizeof(uint16_t);
    };
    if (fits(N)) return N;
    int64_t n = (N / 128) * 128;
    while (n > 0 && !fits(n)) n -= 128;
    if (n <= 0) {
        xolotl::log::error("xolotl", "prefill q8: no scratch for the planes of 128 rows of %lld", (long long) K);
        std::exit(1);
    }
    return n;
}

prefill::q8::Segment Gemm::q8_planes(const void* W_blocks, int64_t r0, int64_t n, int64_t K, float* Y, int64_t ldy) {
    int8_t* codes = reinterpret_cast<int8_t*>(scratch_);
    uint16_t* scales = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(scratch_) +
                                                   (((size_t) n * (size_t) K + 15) & ~size_t(15)));
    prefill::q8::from_q8_0(W_blocks, r0, n, K, codes, scales, stream_);
    return prefill::q8::Segment{codes, n, scales, Y, ldy};
}

void Gemm::q8_multi(const uint16_t* X, int64_t T, int64_t K, const Q8Out* outs, int n, prefill::q8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    q8_act(X, T, K);   // once for every output
    const bool bf = epi == prefill::q8::Epilogue::StoreBF16;
    const auto out_ptr = [&](const Q8Out& o, int64_t r0) {
        return bf ? reinterpret_cast<float*>(static_cast<uint16_t*>(o.Y) + r0) : static_cast<float*>(o.Y) + r0;
    };
    const auto plane_bytes = [&](int64_t rows) {
        return (((size_t) rows * (size_t) K + 15) & ~size_t(15)) + ((prefill::q8::scale_plane_bytes(rows, K) + 15) & ~size_t(15));
    };
    // every output's planes side by side in the scratch when they fit: one launch for up to three outputs
    size_t all = 0;
    for (int i = 0; i < n; ++i) all += plane_bytes(outs[i].N);
    if (n <= 3 && all <= (size_t) scratch_elems_ * sizeof(uint16_t)) {
        prefill::q8::Segment sg[3];
        uint8_t* at = reinterpret_cast<uint8_t*>(scratch_);
        for (int i = 0; i < n; ++i) {
            const Q8Out& o = outs[i];
            int8_t* codes = reinterpret_cast<int8_t*>(at);
            uint16_t* scales = reinterpret_cast<uint16_t*>(at + (((size_t) o.N * (size_t) K + 15) & ~size_t(15)));
            prefill::q8::from_q8_0(o.W_blocks, 0, o.N, K, codes, scales, stream_);
            sg[i] = prefill::q8::Segment{codes, o.N, scales, out_ptr(o, 0), o.ldy > 0 ? o.ldy : o.N};
            at += plane_bytes(o.N);
        }
        prefill::q8::gemm_segmented(sg, n, K, i8_act_, T, epi, stream_);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const Q8Out& o = outs[i];
        const int64_t ldy = o.ldy > 0 ? o.ldy : o.N;
        const int64_t rows = q8_rows(o.N, K);
        for (int64_t r0 = 0; r0 < o.N; r0 += rows) {
            const int64_t m = std::min(rows, o.N - r0);
            const prefill::q8::Segment sg = q8_planes(o.W_blocks, r0, m, K, out_ptr(o, r0), ldy);
            prefill::q8::gemm_segmented(&sg, 1, K, i8_act_, T, epi, stream_);
        }
    }
}

namespace {
__global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width,
                                   int64_t ldy) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    dst[r * ldy + c] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float((uint32_t) in[i] << 16);
    out[i] = __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}
__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                       uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float((uint32_t) g[i] << 16), b = __uint_as_float((uint32_t) u[i] << 16);
    const float h = a / (1.0f + __expf(-a)) * b;
    out[i] = __half_as_ushort(__float2half_rn(isnan(h) ? h : fminf(fmaxf(h, -65504.0f), 65504.0f)));
}
unsigned blocks_of(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void Gemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldy) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi), the BF16 rows written by the product itself
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, prefill::q8::Epilogue::StoreBF16);
        return;
    }
    // the weight's rows dequantized once (in row slices when the scratch cannot hold them all), then every token of the
    // chunk against them, as many at a time as the FP32 buffer holds
    const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
    if (rows <= 0 || scratch_ == nullptr || nat_ == nullptr || nat_elems_ < rows) {
        xolotl::log::error("xolotl", "prefill gemm: no buffer for a native product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        xolotl::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        const int64_t tb = nat_elems_ / n;
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t m = std::min<int64_t>(tb, T - t0);
            f16(X + t0 * K, scratch_, nat_, m, n, K, n);
            narrow_bf16_kernel<<<blocks_of(m * n), 256, 0, (cudaStream_t) stream_>>>(nat_, Y + t0 * ldy + r0, m, n, ldy);
        }
    }
}

void Gemm::bf16_bf16(const uint16_t* X, const uint16_t* W, uint16_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    // the matrix stays resident: the tokens go through the bound FP32 buffer a batch at a time
    if (K <= 0 || nat_ == nullptr || nat_elems_ < N) {
        xolotl::log::error("xolotl", "prefill gemm: no buffer for a BF16 product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    const int64_t tb = nat_elems_ / N;
    for (int64_t t0 = 0; t0 < T; t0 += tb) {
        const int64_t m = std::min<int64_t>(tb, T - t0);
        product(CUDA_R_16BF, X + t0 * K, W, nat_, m, N, K, N, 0.0f, "cublasGemmEx bf16");
        narrow_bf16_kernel<<<blocks_of(m * N), 256, 0, (cudaStream_t) stream_>>>(nat_, Y + t0 * ldy, m, N, ldy);
    }
}

void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, void* stream) {
    if (n > 0) bf16_to_f16_kernel<<<blocks_of(n), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream) {
    if (rows > 0) swiglu_pair_f16_kernel<<<blocks_of(rows * width), 256, 0, (cudaStream_t) stream>>>(g, u, out, rows * width);
}

}  // namespace xolotl::prefill
