// src/models/qwen4exp/kernels/hc_fused.cu - see include/xolotl/models/qwen4exp/kernels/hc_fused.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/q8_1_finite.hpp"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "xolotl/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "hc_fused_common.cuh"
#include "hc_fused_prims.cuh"
#include "hc_fused_i8.cuh"
#include "hc_fused_kernel.cuh"

namespace xolotl::kernels {
#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code

#ifndef HC_FUSED_READ
bool hc_fused_q8_rows_ok() { return true; }

unsigned hc_fused_pub_arrivals() { return NRT; }
#endif

}  // namespace xolotl::kernels

#include "hc_fused_wide.cuh"
#include "hc_fused_wide_hc8.cuh"
#include "hc_fused_hc8.cuh"

namespace xolotl::kernels {

#ifdef HC_FUSED_VARIANT
bool hc_fused_supported_a3b() { return dev_info().ok; }
void hc_fused_set_debug_a3b(unsigned long long* dbg) {
#if XOLOTL_CUDA_CC >= 90
    g_dbg = dbg;
#else
    (void) dbg;
#endif
}
#else
bool hc_fused_supported_a3b();
void hc_fused_set_debug_a3b(unsigned long long* dbg);
// both widths' builds set up together: the first read may run inside a graph capture
bool hc_fused_supported() { return dev_info().ok && hc_fused_supported_a3b(); }
void hc_fused_init() { (void) hc_fused_supported(); }
void hc_fused_set_debug(unsigned long long* dbg) {
#if XOLOTL_CUDA_CC >= 90
    g_dbg = dbg;
#endif
    hc_fused_set_debug_a3b(dbg);
}
#endif

#ifdef HC_FUSED_VARIANT   // another width's build keeps its copies of these to itself
namespace {
#endif
#if XOLOTL_CUDA_CC >= 90
// cuTensorMapEncodeTiled from the driver; the maps of a read's 8-bit matrices, kept per q_down.
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(p);
    }();
    return f;
}
// dims[0] elements of the type, innermost; strides (bytes) of dims 1.. ; box per dim.
bool tmap(CUtensorMap* m, const void* base, CUtensorMapDataType ty, int rank, const cuuint64_t* dims,
          const cuuint64_t* strides, const cuuint32_t* box) {
    const EncodeFn f = encode_fn();
    if (f == nullptr || base == nullptr) return false;
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return f(m, ty, (cuuint32_t) rank, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// A row-major [rows][cols] matrix (row stride `stride` bytes), box [box_r][box_c].
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride,
             uint32_t box_c, uint32_t box_r) {
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r};
    return tmap(m, base, ty, 2, dim, str, box);
}
struct CnMaps {
    CUtensorMap tm[6];
    bool ok;
};
// The tensor maps of a read's 8-bit matrices; false when one failed.
bool cn_maps(const HcFusedArgs& h, CUtensorMap* tm) {
    static std::mutex mu;
    static std::unordered_map<const void*, CnMaps> cache;
    std::lock_guard<std::mutex> lk(mu);
    // the int8-row form: its codes in place of the 8-bit copies' (their scales are read from global memory)
    const void* qdown = h.i8_down != nullptr ? (const void*) h.i8_down : (const void*) h.q_down;
    const void* qup = h.i8_up != nullptr ? (const void*) h.i8_up : (const void*) h.q_up;
    auto it = cache.find(qdown);
    if (it == cache.end()) {
        CnMaps c{};
        constexpr auto U64 = CU_TENSOR_MAP_DATA_TYPE_UINT64, U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
        c.ok = tmap_2d(&c.tm[0], qdown, U64, D / 8, LR, D, CN_W / 8, 4) &&
               (h.i8_down != nullptr || tmap_2d(&c.tm[1], h.s_down, U16, D / G8, LR, D / G8 * 2, CN_W / G8, 4)) &&
               (h.q_inject == nullptr || (tmap_2d(&c.tm[2], h.q_inject, U64, D / 8, HC, D, CN_W / 8, 4) &&
                                          tmap_2d(&c.tm[3], h.s_inject, U16, D / G8, HC, D / G8 * 2, CN_W / G8, 4)));
        // q_up [HC][N][LR] as (16 bytes, column, stream, k-chunk) -> hc_up_tma's chunk layout; s_up [HC][N][SU8]
        const cuuint64_t qd[4] = {2, N, HC, LR / 16}, qs[3] = {LR, (cuuint64_t) N * LR, 16};
        const cuuint32_t qb[4] = {2, UPCM_SL, HC, LR / 16};
        const cuuint64_t sd[3] = {SU8, N, HC}, ss[2] = {SU8 * 2, (cuuint64_t) N * SU8 * 2};
        const cuuint32_t sb[3] = {SU8, UPCM_SL, HC};
        c.ok = c.ok && tmap(&c.tm[4], qup, U64, 4, qd, qs, qb) && (h.i8_up != nullptr || tmap(&c.tm[5], h.s_up, U16, 3, sd, ss, sb));
        it = cache.emplace(qdown, c).first;
    }
    std::copy(it->second.tm, it->second.tm + 6, tm);
    return it->second.ok;
}
#endif  // XOLOTL_CUDA_CC >= 90
#ifdef HC_FUSED_VARIANT
}  // namespace
#endif

// chain: a later tile of a wide window (HcLaunch::chain); early_after: the next tile let in once this one waited
static void hc_fused_read_tile(const HcFusedArgs& a, void* stream, bool chain = false, bool early_after = false) {
    const DevInfo& d = dev_info();
    if (!d.ok || a.T < 1 || a.T > MAXT || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.pub_ctr && (!a.w_router || !a.xq)) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router) || (a.c_parts && (a.T != 1 || !a.apply || !a.c_w || a.c_k < 1 || a.c_k > 16)) ||
        ((a.i8_down == nullptr) != (a.i8_up == nullptr))) {
        xolotl::log::error("xolotl", "hc_fused_read: invalid arguments or unsupported device");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    L.nb = d.sms;
    L.slot = g_slot;
    g_slot = (g_slot + 1) % NSLOT;
    L.dbg = g_dbg;
    L.t10_dummy = d.t10;
    L.t10_scratch = d.t10 + NE;
    L.early = early_after ? 2 : a.next_early ? 1 : 0;
    L.chain = chain ? 1 : 0;
    // the 8-bit copies of the matrices; the prefetches then take the copies too
    {
        HcFusedArgs& h = L.a;
        bool q8 = false;
        if (h.q_down == nullptr) {
            const bool i8 = d.major >= 9 && a.i8_down != nullptr && a.i8_up != nullptr;   // the int8-row form needs no 8-bit down and up
            q8 = (hc8_lookup(a.w_down, &h.q_down, &h.s_down) || i8) && (hc8_lookup(a.w_up, &h.q_up, &h.s_up) || i8) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
            for (int r = 0; q8 && r < 4; ++r) {
                const int8_t* q = nullptr;
                const uint16_t* sc = nullptr;
                size_t bytes = 0;
                if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
            }
        } else {
            q8 = ((h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr) || (d.major >= 9 && a.i8_down != nullptr && a.i8_up != nullptr)) &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            xolotl::log::error("xolotl", "hc_fused_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT;
    L.cns = L.cnp + CN_PART;
    L.lg64 = d.lg + (size_t) L.slot * MAXT * NE;
#if XOLOTL_CUDA_CC >= 90
    if (d.major >= 9) {
        CUtensorMap maps[6];
        if (!cn_maps(L.a, maps)) {
            xolotl::log::error("xolotl", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
            std::exit(1);
        }
        std::memcpy(L.tm, maps, sizeof L.tm);
    }
#endif
    const bool use_i8 = d.major >= 9 && a.i8_down != nullptr;
    L.nu = a.xq != nullptr && a.w_router == nullptr ? CN_MIN_NU : 0;   // whole q8_1 blocks
    launch_pdl(kKernels[use_i8 ? 1 : 0][g_dbg != nullptr ? 1 : 0][a.T - 1], dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM,
               (cudaStream_t) stream, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "hc_fused_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if XOLOTL_CUDA_CC >= 90
// A wide window in the int8-row form (HcFusedArgs::i8_down): the stages as kernels over the whole window (hc_wide_*).
static void hc_fused_read_wide(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    const cudaStream_t s = (cudaStream_t) stream;
    if (!d.ok || a.T > kHcMaxWindow || !a.R || !a.R_out || !a.w_norm || !a.lo || !a.rs || !a.mixed || !a.xn ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) || (a.apply && a.inj_prev == a.inject_out)) {
        xolotl::log::error("xolotl", "hc_fused_read: invalid arguments for a wide int8-row read");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    HcFusedArgs& h = L.a;
    if (a.w_inject != nullptr && h.q_inject == nullptr && !hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject)) {
        xolotl::log::error("xolotl", "hc_fused_read: w_inject needs its 8-bit copy (hc8_prepare)");
        std::exit(1);
    }
    if (a.w_inject == nullptr) h.q_inject = nullptr;
    CUtensorMap maps[6];
    if (!cn_maps(h, maps)) {
        xolotl::log::error("xolotl", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
        std::exit(1);
    }
    std::memcpy(L.tm, maps, sizeof L.tm);
    char* base = d.wide + (size_t) g_wide_slot * kWideSlotBytes;
    g_wide_slot = (g_wide_slot + 1) % kWideSlots;
    WideArgs W;
    W.xq = reinterpret_cast<HcQ81*>(base);
    W.cnp = reinterpret_cast<float*>(base + kWideXq);
    W.cns = reinterpret_cast<float*>(base + kWideXq + kWideCnp);
    W.loq = reinterpret_cast<HcQ81*>(base + kWideXq + kWideCnp + kWideCns);
    const int T = a.T;
    // down's CTAs started beside the x tile slow it at 33 to 64 tokens (a window whose x tile does not fill the SMs: measured), so
    // x there releases them only when it ends; every other stage and window starts its dependent at once
    W.x_early = T <= 32 || T > 64;
    // the x kernel's tile: the fewest waves of CTAs (one an SM) the window's whole tiles take, shared out over them evenly
    const int waves = (CN_HS * ((T + MAXT - 1) / MAXT) + d.sms - 1) / d.sms;
    const int tiles = std::max(1, waves * d.sms / CN_HS);
    const int XT = std::max(1, std::min(MAXT, (T + tiles - 1) / tiles));
    const int full = T / XT, rest = T - full * XT;
    if (full > 0) launch_pdl(kWideX[XT - 1], dim3(CN_HS, (unsigned) full), dim3(THREADS), (size_t) SMEM, s, L, W, 0);
    if (rest > 0) launch_pdl(kWideX[rest - 1], dim3(CN_HS, 1), dim3(THREADS), (size_t) SMEM, s, L, W, full * XT);
    launch_pdl(hc_wide_down_kernel<4>, dim3(LR / 64, (unsigned) ((T + 31) / 32), CN_HS), dim3(128), (size_t) 0, s, (const int8_t*) h.i8_down, W, T);
    launch_pdl(hc_wide_lo_kernel, dim3((unsigned) T), dim3(THREADS), (size_t) 0, s, L, W);
    if (T <= 32) {   // short windows: one kernel (past that the chain's column tiles of 320 beat it)
        launch_pdl(hc_wide_upmix_kernel, dim3(N / 32, (unsigned) ((T + 7) / 8)), dim3(256), (size_t) 0, s, L, W, (const int8_t*) h.i8_up);
    } else {
        constexpr int kUpCols = 320;   // native_i8row_mmvq's columns a call
        for (int c0 = 0; c0 < T; c0 += kUpCols)
            xolotl::kernels::native_i8row_mmvq(h.i8_up, W.loq + (size_t) c0 * (LR / 32), h.xn + (size_t) c0 * D, LR, D,
                                               std::min(kUpCols, T - c0), stream);
        launch_pdl(hc_wide_mix_kernel, dim3((unsigned) T, N / THREADS), dim3(THREADS), (size_t) 0, s, L);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "hc_fused_read (wide): %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A wide window in the 8-bit copy form (hc8): the stages as kernels over the whole window, matching hc_fused_read_tile
// bit for bit.
static void hc_fused_read_wide_hc8(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    const cudaStream_t s = (cudaStream_t) stream;
    if (!d.ok || a.T > kHcMaxWindow || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router)) {
        xolotl::log::error("xolotl", "hc_fused_read: invalid arguments for a wide 8-bit read");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    HcFusedArgs& h = L.a;
    {
        bool q8 = false;
        if (h.q_down == nullptr) {
            q8 = hc8_lookup(a.w_down, &h.q_down, &h.s_down) && hc8_lookup(a.w_up, &h.q_up, &h.s_up) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
        } else {
            q8 = h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            xolotl::log::error("xolotl", "hc_fused_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    CUtensorMap maps[6];
    if (!cn_maps(h, maps)) {
        xolotl::log::error("xolotl", "hc_fused_read: the tensor maps of the 8-bit matrices failed");
        std::exit(1);
    }
    std::memcpy(L.tm, maps, sizeof L.tm);
    char* base = d.wide + (size_t) g_wide_slot * kWideSlotBytes;
    g_wide_slot = (g_wide_slot + 1) % kWideSlots;
    WideArgs W{};
    W.cnp = reinterpret_cast<float*>(base + kWideXq);
    W.cns = reinterpret_cast<float*>(base + kWideXq + kWideCnp);
    const int T = a.T;
    W.x_early = T <= 32 || T > 64;
    const int max_tiles = (T + MAXT - 1) / MAXT;
    const int XT = CN_HS * max_tiles >= d.sms ? MAXT : std::max(1, std::min(MAXT, (T + std::max(1, d.sms / CN_HS) - 1) / std::max(1, d.sms / CN_HS)));
    const int full = T / XT, rest = T - full * XT;
    if (full > 0) launch_pdl(kWideX8[XT - 1], dim3(CN_HS, (unsigned) full), dim3(THREADS), (size_t) SMEM, s, L, W, 0);
    if (rest > 0) launch_pdl(kWideX8[rest - 1], dim3(CN_HS, 1), dim3(THREADS), (size_t) SMEM, s, L, W, full * XT);
    if (T <= 32) {
        launch_pdl(hc_wide_down_hc8_kernel<32>, dim3(LR / 32, CN_HS, (unsigned) ((T + 7) / 8)),
                   dim3(THREADS), (size_t) 0, s, h.q_down, h.s_down, h.xn, W, T);
    } else if (LR % 128 == 0 && T >= 160) {
        constexpr int RB_HI = LR % 128 == 0 ? 128 : 64;
        launch_pdl(hc_wide_down_hc8_kernel<RB_HI>, dim3(LR / RB_HI, CN_HS, (unsigned) ((T + 7) / 8)),
                   dim3(THREADS), (size_t) 0, s, h.q_down, h.s_down, h.xn, W, T);
    } else {
        launch_pdl(hc_wide_down_hc8_kernel<64>, dim3(LR / 64, CN_HS, (unsigned) ((T + 7) / 8)),
                   dim3(THREADS), (size_t) 0, s, h.q_down, h.s_down, h.xn, W, T);
    }
    launch_pdl(hc_wide_lo_hc8_kernel, dim3((unsigned) T), dim3(THREADS), (size_t) 0, s, L, W);
    if (T <= 16) {
        launch_pdl(hc_wide_upmix_hc8_kernel<1, 1>, dim3(N / 32, (unsigned) ((T + 7) / 8)), dim3(THREADS), (size_t) 0, s, L);
    } else {
        launch_pdl(hc_wide_upmix_hc8_kernel<2, 1>, dim3(N / 32, (unsigned) ((T + 15) / 16)), dim3(THREADS), (size_t) 0, s, L);
    }
#ifndef HC_FUSED_VARIANT
    if (h.w_router != nullptr) {
        const int rfull = T / MAXT, rrest = T - rfull * MAXT;
        if (rfull > 0) launch_pdl(kWideRouter[MAXT - 1], dim3(NRT, (unsigned) rfull), dim3(THREADS), (size_t) 0, s, L, 0);
        if (rrest > 0) launch_pdl(kWideRouter[rrest - 1], dim3(NRT, 1), dim3(THREADS), (size_t) 0, s, L, rfull * MAXT);
        launch_pdl(hc_wide_top10_kernel, dim3((unsigned) ((T + WARPS - 1) / WARPS)), dim3(THREADS), (size_t) 0, s, L);
    }
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "hc_fused_read (wide hc8): %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
#endif  // XOLOTL_CUDA_CC >= 90

// A window of more tokens than a tile (MAXT: the tokens' x rows share one CTA's shared memory) runs as one read per tile
// of MAXT tokens, each with its own counter set; every token's outputs are independent of the tile it is in.  The tiles
// run side by side: a tile's CTAs take the SMs the previous tile's leave (programmatic launch), and each tile waits on
// the previous one only at its end.  The published counts (pub_ctr) are one read's, so a wide window has none.
#ifndef HC_FUSED_READ
#define HC_FUSED_READ hc_fused_read
void hc_fused_read_a3b(const HcFusedArgs& a, void* stream);
#define HC_FUSED_DISPATCH 1
#endif
void HC_FUSED_READ(const HcFusedArgs& a, void* stream) {
#ifdef HC_FUSED_DISPATCH
    if (a.n_embd == 2048) {   // the 2048-wide shape: the pack's hc_fp8 rows read as NInfer's FP8 mix chain, else the 8-bit copies' read built at that width
        if (!hc_fp8_mix_has(a.w_down)) return hc_fused_read_a3b(a, stream);
        if (!hc_fp8_mix_read(a, stream)) {
            xolotl::log::error("xolotl", "hc_fused_read: the FP8 read refused its arguments");
            std::exit(1);
        }
        return;
    }
#endif
#ifdef HC_FUSED_VARIANT
    if (a.w_router != nullptr) {
        xolotl::log::error("xolotl", "hc_fused_read: the router part is built at Flash-Next's width only");
        std::exit(1);
    }
#endif
    if (a.n_embd != N) {
        xolotl::log::error("xolotl", "hc_fused_read: built for width %d, called at %d", N, a.n_embd);
        std::exit(1);
    }
    if (a.T <= MAXT) {
        hc_fused_read_tile(a, stream);
        return;
    }
#if XOLOTL_CUDA_CC >= 90
    if (LR == THREADS && a.i8_down != nullptr && a.i8_up != nullptr && a.w_router == nullptr && a.pub_ctr == nullptr) {
        hc_fused_read_wide(a, stream);
        return;
    }
    if (a.i8_down == nullptr && a.i8_up == nullptr && a.pub_ctr == nullptr && a.T <= kHcMaxWindow) {
        hc_fused_read_wide_hc8(a, stream);
        return;
    }
#endif
    if (a.T > kHcMaxWindow || a.pub_ctr != nullptr) {
        xolotl::log::error("xolotl", "hc_fused_read: a window of %d tokens%s", a.T, a.pub_ctr != nullptr ? " with published counts" : "");
        std::exit(1);
    }
    for (int t0 = 0; t0 < a.T; t0 += MAXT) {
        const int m = std::min(MAXT, a.T - t0);
        const bool last = t0 + m >= a.T;
        HcFusedArgs b = a;
        b.T = m;
        auto at = [&](auto*& p, size_t per) { if (p != nullptr) p += (size_t) t0 * per; };
        at(b.R, (size_t) D);
        at(b.R_out, (size_t) D);
        at(b.bo_prev, (size_t) N);
        at(b.c_parts, (size_t) a.c_k * N);
        at(b.c_w, (size_t) a.c_k);
        at(b.c_shared, (size_t) N);
        at(b.inj_prev, (size_t) HC);
        at(b.lo, (size_t) LR);
        at(b.rs, (size_t) HC);
        at(b.inject_out, (size_t) HC);
        at(b.mixed, (size_t) N);
        at(b.xn, (size_t) D);
        at(b.logits, (size_t) NE);
        at(b.ids, (size_t) KT);
        at(b.weights, (size_t) KT);
        at(b.gate_sh, (size_t) 1);
        if (b.xq != nullptr) b.xq = (char*) b.xq + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        if (b.xq_sh != nullptr) b.xq_sh = (char*) b.xq_sh + (size_t) t0 * (N / 32) * sizeof(HcQ81);
        // the tiles run side by side: each lets the next one in (the first once the kernel before the read is done)
        b.next_early = last ? a.next_early : t0 > 0;
        if (!last)
            for (int r = 0; r < 4; ++r) { b.pf[r] = nullptr; b.pf_bytes[r] = 0; }
        hc_fused_read_tile(b, stream, t0 > 0, t0 == 0);
    }
}

#ifdef HC_FUSED_DISPATCH
namespace {
__global__ void hold_sms_kernel(volatile int* go, int* started) {
    extern __shared__ char hold_smem[];
    if (threadIdx.x == 0) {
        hold_smem[0] = 0;
        atomicAdd(started, 1);
        __threadfence_system();
        while (*go == 0) __nanosleep(1000);
    }
}
}  // namespace
void hc_test_hold_sms(int k, int* go, int* started, void* stream) {
    constexpr int bytes = 64 * 1024;
    cudaFuncSetAttribute(hold_sms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    hold_sms_kernel<<<k, 32, bytes, (cudaStream_t) stream>>>(go, started);
}
#endif

#endif
}  // namespace xolotl::kernels
