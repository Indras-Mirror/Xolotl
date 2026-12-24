// src/models/qwen4exp/prefill/moe_fused_iq.cu - see include/xolotl/models/qwen4exp/prefill/moe_fused_iq.hpp (the native prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
//
// v2 (IQ2/IQ3/IQ4_XS/Q4_K/Q8_0 gate/up, Q2_0/IQ4_NL/Q4_K/Q8_0 down).  The kernels above decode a stage's weights into shared
// memory for 64 routed rows, read each weight from global memory with 16-bit loads that touch one line per row, and
// pay three float operations per output and 32 values.  v2 instead:
//   - copies each weight row's raw GGUF bytes with 16-byte cp.async (from the 16-byte aligned chunks around them;
//     the bytes keep their offset within 16) - coalesced, no decode stage in between;
//   - decodes the weights straight into the mma A fragments (lane (g, t) needs entries t and 4 + t of rows g and
//     g + 8 of a 32-value sub-block: two codebook words with their signs, or one IQ4_NL word through the table);
//   - gives every warp its own 32 weight rows against all the item's routed rows (up to 128, 16 n8 tiles), so each
//     weight is decoded once per item and no warp waits for another's decode;
//   - takes the dot's scale in one fma: d_w is a half times a small integer, so 1.5 * 2^23 * d_w is exact and
//     fma(as_float(D), d_w, -1.5 * 2^23 * d_w) is round(dot * d_w); then acc = fma(that, d_x, acc);
//   - hands out items through an atomic counter (items differ in size: their routed rows), and prefetches the next
//     item's first weights into L2 while the current one runs.
// Same math as above, rounded in another order: the products agree to the last bits, H's int8 codes almost always.
#include "xolotl/models/qwen4exp/prefill/moe_fused_iq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "xolotl/ggml/ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "xolotl/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "xolotl/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "moe_fused_iq_common.cuh"
#include "moe_fused_iq_dev.cuh"
#include "moe_fused_iq_native.cuh"
#include "moe_fused_iq_v2.cuh"

namespace xolotl::prefill::fused {
namespace {

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (int8 tensor cores, device code in this build, fits), and their occupancy
// the mixed gate/up layers' (gate, up) formats the kernels are built for
#define FUSED_MIX(X) X(T_IQ2_S, T_IQ2_XXS)

struct DevInfo {
    bool done = false, ok = false;
    int sms = 0, occ = 1;
    bool mix_ok = false;   // the FUSED_MIX kernels run here
    int mix_occ = 1;
    int v2 = -1, v2_occ = 1;   // the v2 kernels: -1 not set up yet, 0 unavailable, 1 ready
};
std::mutex g_mu;
DevInfo g_dev[32];

template <int T, bool GU, int WW, int TU = T> bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW, TU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW, TU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW, TU)) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW, TU>, THREADS, smem_bytes(T, WW, TU)) !=
            cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU, int TU = T> bool setup_one(int& occ) {
    return setup_ww<T, GU, 4, TU>(occ) && setup_ww<T, GU, 2, TU>(occ);
}
template <int WT, bool GU> bool setup_v2(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, v2_kernel<WT, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(v2_kernel<WT, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, V2<WT, GU>::SMEM) !=
        cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, v2_kernel<WT, GU>, V2_THREADS, V2<WT, GU>::SMEM) !=
            cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    if (major < 8) return d;
    int occ = 1 << 20;
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);
    d.occ = d.ok ? occ : 1;
    int mocc = 1 << 20;
    d.mix_ok = d.ok;
#define MIX_SETUP(TG, TU) d.mix_ok = d.mix_ok && setup_one<TG, true, TU>(mocc);
    FUSED_MIX(MIX_SETUP)
#undef MIX_SETUP
    d.mix_occ = d.mix_ok ? mocc : 1;
    cudaGetLastError();
    return d;
}

// the v2 kernels are used unless a test overrides it
std::atomic<int> g_v2_override{-1};
bool v2_wanted() {
    const int o = g_v2_override.load();
    return o >= 0 ? o == 1 : true;
}
// the v2 kernels' blocks per SM when they are wanted and run on the current device, else 0
int v2_occ() {
    if (!v2_wanted() || !dev_info().ok) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.v2 < 0) {
        d.v2 = 0;
        int occ = 1 << 20;
        if (setup_v2<T_IQ2_XXS, true>(occ) && setup_v2<T_IQ2_XS, true>(occ) && setup_v2<T_IQ2_S, true>(occ) &&
            setup_v2<T_IQ3_XXS, true>(occ) && setup_v2<T_IQ3_S, true>(occ) && setup_v2<T_IQ4_XS, true>(occ) &&
            setup_v2<T_Q4_K, true>(occ) && setup_v2<T_Q8_0, true>(occ) && setup_v2<T_Q2_0, false>(occ) &&
            setup_v2<T_IQ4_NL, false>(occ) && setup_v2<T_Q4_K, false>(occ) && setup_v2<T_Q8_0, false>(occ)) {
            d.v2 = 1;
            d.v2_occ = occ;
        } else {
            xolotl::log::warn("xolotl", "the v2 fused prompt kernels do not run on this device; the native kernels stay");
        }
        cudaGetLastError();
    }
    return d.v2 == 1 ? d.v2_occ : 0;
}
// the v2 kernels' item counters, past the grouping tables (group_bytes() leaves 64 bytes for them)
int* v2_counters(const void* scratch, int64_t n, int n_expert) {
    const size_t tiles = (size_t) (n + kTileRows - 1) / kTileRows + (size_t) n_expert;
    const size_t at = (tiles_at(n_expert) + tiles * sizeof(int2) + 15) / 16 * 16;
    return (int*) ((uint8_t*) const_cast<void*>(scratch) + at);
}

bool v1_gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool v1_d_covered(int t) { return t == T_Q2_0 || t == T_IQ4_NL; }
bool gu_covered(int t) { return v1_gu_covered(t) || t == T_Q4_K || t == T_Q8_0; }
bool d_covered(int t) { return v1_d_covered(t) || t == T_Q4_K || t == T_Q8_0; }

template <int T, bool GU, int TU = T>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4, TU><<<grid, THREADS, smem_bytes(T, 4, TU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2, TU><<<grid, THREADS, smem_bytes(T, 2, TU), s>>>(b, g, tb, a, src, o, dm);
}

bool mix_covered(int tg, int tu) {
    switch (tg * 100 + tu) {
#define MIX_OK(TG, TU) case TG * 100 + TU: return true;
        FUSED_MIX(MIX_OK)
#undef MIX_OK
        default: return false;
    }
}

template <int WT, bool GU>
void launch_v2(unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
               const int32_t* src, void* out, float* dm, int* ctr, cudaStream_t s) {
    v2_kernel<WT, GU><<<grid, V2_THREADS, V2<WT, GU>::SMEM, s>>>(b, g, tb, (const uint8_t*) act, src, (uint8_t*) out,
                                                                   dm, ctr);
}
bool v2_gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS ||
           t == T_Q4_K || t == T_Q8_0;
}
bool v2_d_covered(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q4_K || t == T_Q8_0; }
bool shape_supported(int n_embd, int n_ff) {
    return (n_embd == 2560 && n_ff == 640) || (n_embd == 2048 && n_ff == 512);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.
int pick_ww(int64_t n, int n_expert) {
    const double avg = (double) n / std::max(n_expert, 1);
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

bool native_supported(int gu_type, int d_type, int up_type, int n_embd, int n_ff) {
    if (!requested() || !shape_supported(n_embd, n_ff)) return false;
    const int ut = up_type < 0 ? gu_type : up_type;
    if (!d_covered(d_type) || n_embd % block_qk(gu_type) != 0 || n_embd % block_qk(ut) != 0 ||
        n_ff % block_qk(d_type) != 0)
        return false;
    const bool flash = (n_embd == 2560 && n_ff == 640);
    if (ut != gu_type) {
        if (!flash || !mix_covered(gu_type, ut) || !dev_info().mix_ok) return false;
        return v1_d_covered(d_type) || (v2_d_covered(d_type) && v2_occ() > 0);
    }
    if (!gu_covered(gu_type)) return false;
    const bool need_v2 = !flash || !v1_gu_covered(gu_type) || !v1_d_covered(d_type);
    if (need_v2) return v2_gu_covered(gu_type) && v2_d_covered(d_type) && v2_occ() > 0;
    return dev_info().ok;
}

void native_v2_override(int mode) { g_v2_override.store(mode); }
bool native_v2_ready() { return v2_occ() > 0; }
bool native_v2_covers(int gu_type, int d_type, int up_type, int n_embd, int n_ff) {
    if (!shape_supported(n_embd, n_ff)) return false;
    const int ut = up_type < 0 ? gu_type : up_type;
    if (n_embd % block_qk(gu_type) != 0 || n_embd % block_qk(ut) != 0 || n_ff % block_qk(d_type) != 0) return false;
    const bool gu = (ut == gu_type) && v2_gu_covered(gu_type);
    const bool d = v2_d_covered(d_type);
    return (n_embd == 2560 && n_ff == 640) ? (gu || d) : (gu && d);
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

void experts_native(const Batch& b, const NativeGeom& g_in, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    NativeGeom g = g_in;
    if (g.up_type < 0) {
        g.up_type = g.gu_type;
        g.up_row = g.gu_row;
    }
    const bool mix = g.up_type != g.gu_type;
    const bool flash = (g.n_embd == 2560 && g.n_ff == 640);
    const int occ2 = ((v2_gu_covered(g.gu_type) && !mix) || v2_d_covered(g.d_type)) ? v2_occ() : 0;
    const bool v2_gu = occ2 > 0 && v2_gu_covered(g.gu_type) && !mix;
    const bool v2_d = occ2 > 0 && v2_d_covered(g.d_type);
    const bool gu_ok = v2_gu || (flash && (mix ? d.mix_ok && mix_covered(g.gu_type, g.up_type) : d.ok && v1_gu_covered(g.gu_type)));
    const bool d_ok = v2_d || (flash && d.ok && v1_d_covered(g.d_type));
    if (!shape_supported(g.n_embd, g.n_ff) || !gu_ok || !d_ok ||
        g.n_embd % block_qk(g.gu_type) != 0 || g.n_embd % block_qk(g.up_type) != 0 || g.n_ff % block_qk(g.d_type) != 0) {
        xolotl::log::error("xolotl", "prefill fused experts (native): types %d / %d / %d at %d x %d are not covered here",
                           g.gu_type, g.up_type, g.d_type, g.n_embd, g.n_ff);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int ww = pick_ww(n, n_expert);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / weight_rows(ww)), (int64_t) d.sms * (mix ? d.mix_occ : d.occ));
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (g.n_embd / weight_rows(ww)), (int64_t) d.sms * d.occ);
    // v2: gate/up and down each on its own where it covers the format (H is the same either way)
    int* ctr = nullptr;
    if (v2_gu || v2_d) {
        ctr = v2_counters(scratch, n, n_expert);
        ck(cudaMemsetAsync(ctr, 0, 2 * sizeof(int), s), "v2 counters");
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            xolotl::log::info("xolotl", "prompt experts on the v2 native kernels");
    }
    if (v2_gu) {
        const unsigned gr = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / V2_WR), (int64_t) d.sms * occ2);
        switch (g.gu_type) {
            case T_IQ2_XXS: launch_v2<T_IQ2_XXS, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_IQ2_XS: launch_v2<T_IQ2_XS, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_IQ2_S: launch_v2<T_IQ2_S, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_IQ3_S: launch_v2<T_IQ3_S, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_IQ4_XS: launch_v2<T_IQ4_XS, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_Q4_K: launch_v2<T_Q4_K, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            case T_Q8_0: launch_v2<T_Q8_0, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
            default: launch_v2<T_IQ3_XXS, true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s); break;
        }
    } else if (mix) {
        switch (g.gu_type * 100 + g.up_type) {
#define MIX_GO(TG, TU) case TG * 100 + TU: launch<TG, true, TU>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
            FUSED_MIX(MIX_GO)
#undef MIX_GO
            default: break;
        }
    } else switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (v2_d) {
        const unsigned gr = (unsigned) std::min<int64_t>(tiles * (g.n_embd / V2_WR), (int64_t) d.sms * occ2);
        switch (g.d_type) {
            case T_Q2_0: launch_v2<T_Q2_0, false>(gr, b, g, tb, ha, src, nullptr, dm, ctr + 1, s); break;
            case T_Q4_K: launch_v2<T_Q4_K, false>(gr, b, g, tb, ha, src, nullptr, dm, ctr + 1, s); break;
            case T_Q8_0: launch_v2<T_Q8_0, false>(gr, b, g, tb, ha, src, nullptr, dm, ctr + 1, s); break;
            default: launch_v2<T_IQ4_NL, false>(gr, b, g, tb, ha, src, nullptr, dm, ctr + 1, s); break;
        }
    } else if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native");
}

}  // namespace xolotl::prefill::fused
