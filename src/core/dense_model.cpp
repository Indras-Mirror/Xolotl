// src/core/dense_model.cpp - see include/strata/core/dense_model.hpp.
#include "strata/core/dense_model.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/dense_arch.hpp"
#include "strata/kernels/dense_kernels.hpp"
#include "strata/kernels/dense_looped.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#ifdef STRATA_DENSE_MMQ
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifndef STRATA_USE_HIP
#include <cuda.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <utility>

namespace strata::core {
namespace {

// ---- KV spill (--kv-resident N): a K or V cache is ONE virtual range whose pages are VRAM for the first N cells of
// every KV head and pinned host RAM (mapped for the GPU, read over PCIe) for the rest.  Every kernel sees the same
// flat [kv_head][cell][bytes] array as before, so nothing that reads or writes the cache changes; a context that
// stays under N cells never touches host RAM.  The driver entry points are resolved at run time (as core/vmm.cpp does).
#ifdef STRATA_USE_HIP
// #231: not in the AMD build (nobody has checked HIP's virtual memory API for host pages): --kv-resident is refused.
struct SpillBuf { uintptr_t va = 0; };
void spill_free(SpillBuf&) {}
bool spill_alloc(SpillBuf&, int, int64_t, uint64_t, int64_t, std::string& err) {
    err = "dense model: the KV cache does not fit in VRAM and this AMD (HIP) build cannot keep part of it in host RAM "
          "(--kv-resident is CUDA only): use a smaller --ctx or a smaller KV type";
    return false;
}
#else
struct SpillApi {
    bool ok = false;
    int dev = -1;
    CUmemLocation host{};
    size_t gran = 0;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    std::string why;
};
template <class F> bool spill_resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) { (void) cudaGetLastError(); return false; }
    f = (F) p;
    return true;
}
const SpillApi& spill_api() {
    static SpillApi& a = *new SpillApi;   // never destroyed: the model frees its ranges in its destructor
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) { a.why = "no CUDA device"; return; }
        if (!spill_resolve("cuDeviceGetAttribute", attr) || !spill_resolve("cuMemGetAllocationGranularity", granularity) ||
            !spill_resolve("cuMemAddressReserve", a.reserve) || !spill_resolve("cuMemAddressFree", a.free_va) ||
            !spill_resolve("cuMemCreate", a.create) || !spill_resolve("cuMemRelease", a.release) ||
            !spill_resolve("cuMemMap", a.map) || !spill_resolve("cuMemUnmap", a.unmap) || !spill_resolve("cuMemSetAccess", a.access)) {
            a.why = "the driver lacks the virtual memory API";
            return;
        }
        int vmm = 0, host_vmm = 0, numa = -1;
        attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev);
#if CUDA_VERSION >= 13000
        attr(&host_vmm, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev);
#else
        // #138 / #148: the enum postdates the CUDA 12.x headers; ask the driver by its value.  An older driver rejects
        // the query, host_vmm stays 0 and the spill path is off, as it should be.
        attr(&host_vmm, (CUdevice_attribute) 141, (CUdevice) a.dev);
#endif
        attr(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, (CUdevice) a.dev);
        if (!vmm || !host_vmm) { a.why = "this GPU/driver cannot map host memory through the virtual memory API"; return; }
        a.host.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        a.host.id = numa >= 0 ? numa : 0;
        CUmemAllocationProp pd{}, ph{};
        pd.type = ph.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        pd.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pd.location.id = a.dev;
        ph.location = a.host;
        size_t gd = 0, gh = 0;
        if (granularity(&gd, &pd, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            granularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !gd || !gh) {
            a.why = "no allocation granularity for host/device pages";
            return;
        }
        a.gran = std::max(gd, gh);
        a.ok = true;
    });
    return a;
}

struct SpillBuf {
    CUdeviceptr va = 0;
    size_t size = 0;
    struct Run { size_t off, len; CUmemGenericAllocationHandle h; };
    std::vector<Run> runs;
    uint64_t dev_bytes = 0, host_bytes = 0;
};

void spill_free(SpillBuf& b) {
    const SpillApi& a = spill_api();
    if (!a.ok) return;
    for (auto& r : b.runs) {
        a.unmap(b.va + r.off, r.len);
        a.release(r.h);
    }
    b.runs.clear();
    if (b.va) a.free_va(b.va, b.size);
    b.va = 0;
    b.size = 0;
}

// a [heads][cells][cb] cache: the pages that hold any of cells [0, hot) of any head are VRAM, the others host RAM
bool spill_alloc(SpillBuf& b, int heads, int64_t cells, uint64_t cb, int64_t hot, std::string& err) {
    const SpillApi& a = spill_api();
    if (!a.ok) { err = "dense model: --kv-resident: " + a.why; return false; }
    const uint64_t g = a.gran, region = (uint64_t) cells * cb, total = (uint64_t) heads * region;
    b.size = (size_t) ((total + g - 1) / g * g);
    if (a.reserve(&b.va, b.size, g, 0, 0) != CUDA_SUCCESS) { err = "dense model: --kv-resident: cannot reserve the address range"; b.va = 0; return false; }
    const uint64_t pages = b.size / g;
    auto hot_page = [&](uint64_t i) {
        const uint64_t lo = i * g, hi = lo + g;
        for (int h = 0; h < heads; ++h) {
            const uint64_t s = (uint64_t) h * region, e = s + (uint64_t) hot * cb;
            if (lo < e && s < hi) return true;
        }
        return false;
    };
    for (uint64_t i = 0; i < pages;) {
        const bool dev = hot_page(i);
        uint64_t j = i + 1;
        while (j < pages && hot_page(j) == dev) ++j;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        if (dev) { prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = a.dev; }
        else prop.location = a.host;
        SpillBuf::Run r{(size_t) (i * g), (size_t) ((j - i) * g), 0};
        if (a.create(&r.h, r.len, &prop, 0) != CUDA_SUCCESS) {
            err = std::string("dense model: --kv-resident: cannot allocate ") + std::to_string(r.len >> 20) + " MiB of " +
                  (dev ? "VRAM" : "pinned host RAM") + " for the KV cache";
            spill_free(b);
            return false;
        }
        if (a.map(b.va + r.off, r.len, 0, r.h, 0) != CUDA_SUCCESS) {
            a.release(r.h);
            err = "dense model: --kv-resident: cannot map the KV pages";
            spill_free(b);
            return false;
        }
        b.runs.push_back(r);
        (dev ? b.dev_bytes : b.host_bytes) += r.len;
        i = j;
    }
    CUmemAccessDesc ad{};
    ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad.location.id = a.dev;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (a.access(b.va, b.size, &ad, 1) != CUDA_SUCCESS) {
        err = "dense model: --kv-resident: the GPU cannot be given access to the KV pages";
        spill_free(b);
        return false;
    }
    return true;
}
#endif  // STRATA_USE_HIP

using namespace strata::kernels;

constexpr uint32_t kF32 = 0, kF16 = 1, kBF16 = 30;
constexpr int NC = DenseModel::kMaxCols;

// The GGUF types a quantized weight may have: exactly what native_mmvq takes.
const char* kSupported = "Q4_0, Q5_0, Q8_0, Q2_0, PTQ1_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS";

// xolotl (Bonsai): a prism.hadamard-folded weight W_f = W*D*H reads y = H*(D*P(x)) instead of x (dense_hadamard_rows).
struct HRot {
    const float* signs = nullptr;   // device, `width` values of +/-1; null = identity
    int width = 0, block = 0;
    int hd = 0, nk = 0, rep = 0;    // GDN value-head regroup (ssm_out only), rep <= 1 = none
};

struct QMat {
    void* dev = nullptr;
    int type = -1;
    int n_in = 0, n_out = 0;
    const HRot* hr = nullptr;       // non-null: the input must be Hadamard-transformed first
    const struct Lora* lora = nullptr;   // non-null: + scale * B (A x) on the output (x primal)
};

// xolotl: one projection's low-rank adapter, on the device
struct Lora {
    float* a = nullptr;             // [rank][n_in]
    float* b = nullptr;             // [n_out][rank]
    int rank = 0;
    float scale = 1.0f;             // adapter scale * alpha / rank
    const Lora* next = nullptr;     // stacked adapter on the same projection (--lora under a --looped pass LoRA)
};

struct Layer {
    bool attn = false;
    float* attn_norm = nullptr;
    float* post_norm = nullptr;
    QMat ffn_gate, ffn_up, ffn_down;
    // Hyper-connections (the gated residual): the two mixers' weights, in the engine form gr_read takes.  The
    // matrices are BF16 (uint16_t) and the norms F32, exactly as the MoE path pins them in layout.cpp.
    uint16_t *hc_attn_down = nullptr, *hc_attn_up = nullptr, *hc_attn_inject = nullptr;
    uint16_t *hc_ffn_down = nullptr, *hc_ffn_up = nullptr, *hc_ffn_inject = nullptr;
    float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    // xolotl mHC routers (SenseNova-Loop), F32: [rows][S*n_embd] and [rows]; null on a layer outside the mHC block
    float *mhc_attn_w = nullptr, *mhc_attn_b = nullptr, *mhc_ffn_w = nullptr, *mhc_ffn_b = nullptr;
    // GDN mixer
    QMat qkv, z, ssm_out;
    float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float *alpha_w = nullptr, *beta_w = nullptr;    // ssm_alpha / ssm_beta when the file stores them as floats ...
    QMat alpha_q, beta_q;                           // ... or here when it stores them quantized (UD-Q4_K_M: Q8_0)
    bool ab_quant = false;
    float *state = nullptr, *conv_state = nullptr;
    std::vector<float*> st_slots, cv_slots;         // snapshots after columns 0..draft_max-1; rollback() swaps one in (MTP only)
    // attention mixer
    QMat q, k, v, o;
    float *q_norm = nullptr, *k_norm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
};

/// The multi-token-prediction block: a full-attention layer plus the projection of [embedding | hidden].
struct Mtp {
    QMat eh_proj;                                   // [2 * n_embd -> n_embd]
    float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
    QMat q, k, v, o, ffn_gate, ffn_up, ffn_down;
    float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;          // its own KV cache
    QMat head;                                      // the output head: its own, or the trunk's
};

std::string upper_type(uint32_t t) { return strata::ggml_type_name(t); }

// A tensor of one GGUF file, found by name across the shards.
struct Found {
    const strata::GgufFile* file = nullptr;
    const strata::TensorInfo* tensor = nullptr;
};

// Host-side dequantization of `n` values laid out as whole blocks (a row, or a whole small tensor).
bool dequant_row(uint32_t type, const uint8_t* src, int n, float* out) {
    switch (type) {
    case kF32: strata::dequantize_f32(src, out, n); return true;
    case kF16: strata::dequantize_f16(src, out, n); return true;
    case kBF16: strata::dequantize_bf16(src, out, n); return true;
    default: break;
    }
    int elems = 0, bytes = 0;
    if (!strata::block_geometry(type, elems, bytes) || n % elems) return false;
    for (int b = 0; b < n / elems; ++b) {
        const uint8_t* blk = src + (size_t) b * bytes;
        float* o = out + (size_t) b * elems;
        switch (type) {
        case 2: strata::dequantize_q4_0(blk, o); break;
        case 6: strata::dequantize_q5_0(blk, o); break;
        case 8: strata::dequantize_q8_0(blk, o); break;
        case 11: strata::dequantize_q3_K(blk, o); break;
        case 12: strata::dequantize_q4_K(blk, o); break;
        case 13: strata::dequantize_q5_K(blk, o); break;
        case 14: strata::dequantize_q6_K(blk, o); break;
        case 20: strata::dequantize_iq4_nl(blk, o); break;
        case 23: strata::dequantize_iq4_xs(blk, o); break;
        case 42: strata::dequantize_q2_0(blk, o); break;
        case 143: strata::dequantize_ptq1_0(blk, o); break;
        default: return false;
        }
    }
    return true;
}

// llama.cpp names a split file <base>-00001-of-0000N.gguf
std::vector<std::string> shard_paths(const std::string& path) {
    static const std::regex re(R"((.*-)(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_match(path, m, re)) return {path};
    const int n = std::stoi(m[3].str());
    std::vector<std::string> out;
    for (int i = 1; i <= n; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof buf, "%05d", i);
        out.push_back(m[1].str() + buf + "-of-" + m[3].str() + ".gguf");
    }
    return out;
}

// integer metadata that may be a scalar or (per layer) an array: the first element
bool meta_int(const strata::GgufFile& g, const std::string& key, int64_t& out) {
    const strata::MetaValue* v = g.get(key);
    if (!v) return false;
    if (v->type == strata::MetaType::ARRAY) {
        if (v->items.empty()) return false;
        out = (int64_t) v->items[0].u;
        return true;
    }
    out = (int64_t) v->u;
    return true;
}

// Debug aid (STRATA_DENSE_DEBUG): statistics of a device vector, printed to stderr.
void trace_vec(const char* what, int64_t pos, int layer, const char* kind, const float* dev, int n, void* stream) {
    cudaStreamSynchronize((cudaStream_t) stream);
    std::vector<float> h((size_t) n);
    if (cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "dbg pos=%lld %s: copy failed\n", (long long) pos, what);
        return;
    }
    double mx = 0.0, sum2 = 0.0;
    int nan = 0, inf = 0;
    for (float v : h) {
        if (std::isnan(v)) { ++nan; continue; }
        if (std::isinf(v)) { ++inf; continue; }
        mx = std::max(mx, (double) std::fabs(v));
        sum2 += (double) v * v;
    }
    std::fprintf(stderr, "dbg pos=%lld layer=%2d %-4s %-7s max|v|=%-12.5g rms=%-12.5g nan=%d inf=%d\n", (long long) pos, layer,
                 kind, what, mx, std::sqrt(sum2 / std::max(1, n)), nan, inf);
}

void trace_logits(int64_t pos, const float* dev, int n, void* stream) {
    cudaStreamSynchronize((cudaStream_t) stream);
    std::vector<float> h((size_t) n);
    if (cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    std::vector<int> idx;
    int nan = 0;
    for (int i = 0; i < n; ++i) { if (std::isnan(h[(size_t) i])) ++nan; else idx.push_back(i); }
    const size_t k = std::min<size_t>(5, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + (std::ptrdiff_t) k, idx.end(),
                      [&](int a, int b) { return h[(size_t) a] > h[(size_t) b]; });
    std::fprintf(stderr, "dbg pos=%lld logits nan=%d top:", (long long) pos, nan);
    for (size_t i = 0; i < k; ++i) std::fprintf(stderr, " %d(%.3f)", idx[i], h[(size_t) idx[i]]);
    std::fprintf(stderr, "\n");
}

}  // namespace

// STRATA_DENSE_PROF=1: where the time of every run() pass goes (GPU events around the pieces, host enqueue time),
// printed to stderr every 8 passes.  The pass is synchronized at its end, so this slows decoding slightly: it is a
// measuring mode, not a way to run.
struct Prof {
    enum { GEMV_Q4K, GEMV_Q6K, GEMV_Q80, GEMV_OTHER, QUANT, GDN_LOOP, ATTN_LOOP, MHC, NB };
    bool enabled = false, on = false;
    std::vector<cudaEvent_t> ev;
    size_t used = 0;
    struct Seg { int bucket; size_t a, b; };
    std::vector<Seg> segs;
    size_t t0 = 0;
    std::chrono::steady_clock::time_point host0;
    double ms[NB] = {}, total_ms = 0, host_ms = 0;
    long long passes = 0, cols = 0;
    size_t get() {
        if (used == ev.size()) { cudaEvent_t e = nullptr; cudaEventCreate(&e); ev.push_back(e); }
        return used++;
    }
    void begin(void* s) {
        on = true; used = 0; segs.clear();
        t0 = get();
        cudaEventRecord(ev[t0], (cudaStream_t) s);
        host0 = std::chrono::steady_clock::now();
    }
    void finish(void* s, int n) {
        host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host0).count();
        const size_t t1 = get();
        cudaEventRecord(ev[t1], (cudaStream_t) s);
        cudaEventSynchronize(ev[t1]);
        on = false;
        float tot = 0;
        cudaEventElapsedTime(&tot, ev[t0], ev[t1]);
        total_ms += tot;
        for (const Seg& g : segs) { float m = 0; cudaEventElapsedTime(&m, ev[g.a], ev[g.b]); ms[g.bucket] += m; }
        ++passes; cols += n;
        if (passes % 8 == 0) {
            double known = 0;
            for (int i = 0; i < NB; ++i) known += ms[i];
            const double P = (double) passes;
            std::fprintf(stderr,
                         "xolotl-dense prof: %.1f cols/pass, GPU %.1f ms/pass = gemv Q4_K %.1f + Q6_K %.1f + Q8_0 %.1f + other %.1f"
                         " | quantize %.1f | gdn token loop %.1f | attn token loop %.1f | mhc %.1f | rest %.1f ; host enqueue %.1f ms/pass\n",
                         (double) cols / P, total_ms / P, ms[GEMV_Q4K] / P, ms[GEMV_Q6K] / P, ms[GEMV_Q80] / P, ms[GEMV_OTHER] / P,
                         ms[QUANT] / P, ms[GDN_LOOP] / P, ms[ATTN_LOOP] / P, ms[MHC] / P, (total_ms - known) / P, host_ms / P);
            for (double& m : ms) m = 0;
            total_ms = host_ms = 0; passes = cols = 0;
        }
    }
};

struct PScope {
    Prof* p; int bucket; size_t a = 0; void* s;
    PScope(Prof* pp, int b, void* st) : p(pp), bucket(b), s(st) {
        if (p->on) { a = p->get(); cudaEventRecord(p->ev[a], (cudaStream_t) s); }
    }
    ~PScope() {
        if (!p->on) return;
        const size_t e = p->get();
        cudaEventRecord(p->ev[e], (cudaStream_t) s);
        p->segs.push_back({bucket, a, e});
    }
};

struct DenseModel::Impl {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::map<std::string, Found> index;
    std::vector<Layer> layers;
    Mtp mtp;
    // xolotl: an external drafter's inputs (DenseOptions::taps): tap_slot[l] = this layer's place in a tap row, -1 none
    std::vector<int> tap_slot;
    int n_taps = 0;
    float* taps_run = nullptr;                      // [NC][n_taps * n_embd]: the last run()'s columns
    float* taps_ring = nullptr;                     // [kTapRing][n_taps * n_embd]: prefill rows at position % kTapRing
    std::vector<void*> allocations;                 // everything cudaMalloc'ed here, freed in the destructor
    std::vector<void*> host_allocs;                 // weights that did not fit in VRAM: mapped pinned host memory
    std::vector<SpillBuf> spill;                    // --kv-resident: K/V caches split between VRAM and host RAM
    int64_t kv_hot = 0;                             // cells per KV head kept in VRAM (max_context: all of them)
    uint64_t budget = UINT64_MAX;                   // bytes of weights that may go to VRAM
    uint64_t dev_used = 0, host_bytes = 0;
    int host_tensors = 0;
    struct Ckpt { uint8_t* host = nullptr; int64_t pos = -1; };
    std::vector<Ckpt> ckpt;
    uint64_t ckpt_bytes = 0;
    long long dbg_from = -1, dbg_to = -1;           // STRATA_DENSE_DEBUG=A:B traces the steps with A <= position < B
    Prof prof;                                      // STRATA_DENSE_PROF=1
    int kfmt = DENSE_KV_F16, vfmt = DENSE_KV_F16;   // how the KV cache stores K and V (--kv)
    cudaStream_t stream = nullptr;
    cudaEvent_t embed_done = nullptr;

    // a token embedding table: rows are dequantized on the host and staged through pinned memory
    struct EmbdSrc {
        Found f;
        uint32_t type = 0;
        size_t row_bytes = 0;
    };
    EmbdSrc embd, embd_mtp;
    float* embd_stage = nullptr;                    // pinned, NC * n_embd floats
    const float* const* img_rows = nullptr;         // set_embd_rows(): per-cell image rows (nullptr = the table)
    int64_t img_n = 0;

    float* output_norm = nullptr;
    QMat head;
    // ---- hyper-connections (hc > 0): the residual STACK and its mixers.  Absent (null) on a plain dense file.
    uint16_t *out_hc_down = nullptr, *out_hc_up = nullptr;
    float* out_hc_norm = nullptr;
    float* R = nullptr;                 ///< [NC][hc * n_embd]  the residual stack, hc streams per column
    float* hc_xn = nullptr;             ///< [NC][hc * n_embd]  gr_read's activated streams (its workspace, mine here)
    float* hc_gated = nullptr;          ///< [NC][hc * n_embd]  the gated stream product, before the mean
    float* hc_lo = nullptr;             ///< [NC][hc_lr]        the bottleneck
    float* hc_inject = nullptr;         ///< [NC][hc]           one injection per stream, per column
    // ---- xolotl mHC: the stream stack, the router's branch and its coefficients (NC columns each)
    float* mhc_R = nullptr;             ///< [NC][S][n_embd]
    float* mhc_br = nullptr;            ///< [NC][n_embd]        the branch the layer's mixer / FFN reads (pre-norm)
    float* mhc_cf = nullptr;            ///< [NC][2S + S*S]      pre, post, mix
    strata::kernels::GrShapes gr_shape;
    strata::kernels::GrWorkspace gr_ws;  ///< the single-token gr_read path's scratch (carved from gr_ws_mem)
    void* gr_ws_mem = nullptr;
    void* q8_1 = nullptr;                           // shared activation scratch of the native GEMVs
    // xolotl: the interleaved copy of q8_1 (native_q8_1_interleave) for native_mmvq_il at 2..8 columns - one 16-byte
    // load reads a position of every column, where native_mmvq's exact kernels issue one 4-byte load per column (LSU-
    // bound at 8: ncu 78 % LSU, DRAM 72 %).  Written once per quantize(), on the first GEMV that takes it; bitwise
    // native_mmvq's output.  STRATA_MMVQ_IL=0 keeps native_mmvq.
    void* q8_il = nullptr;
    bool il_ready = false;
    int il_n_in = 0;
    int64_t max_context = 0;

    uint64_t ptq1_q2_bytes = 0;                    // PTQ1_0 files: the largest matrix as Q2_0 (the prompt path's copy)
    // ---- the batched prompt path (prefill_setup() / prefill()); see the block definitions below.
#ifdef STRATA_DENSE_MMQ
    struct Pf {
        int64_t T = 0;
        strata::prefill::mmq::Context ctx;      // MMQ keeps a small scratch pool for its stream-k fixup
        float *x = nullptr, *xn = nullptr, *mix = nullptr;
        float *qkv = nullptr, *h = nullptr, *alpha = nullptr, *beta = nullptr, *gate = nullptr;
        float *z = nullptr, *y = nullptr;
        float *q_full = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr;
        float *attn = nullptr, *attn32 = nullptr;
        float *ffn_g = nullptr, *ffn_u = nullptr, *ffn_h = nullptr;
        float* hbuf = nullptr;                  // prism.hadamard files only: the transformed activations, T * max_in
        void* q2 = nullptr;                     // PTQ1_0 files only: one matrix expanded to Q2_0 for the MMQ (lossless)
        const float* primal = nullptr;          // the rows the last pf_quantize() was given (LoRA reads them)
        int primal_in = 0;
        float *mhc_R = nullptr, *mhc_br = nullptr, *mhc_cf = nullptr;   // mHC files only: [T][S][E], [T][E], [T][2S+S*S]
        float* stage = nullptr;                 // pinned embedding stage, T rows
        int32_t* pos_dev = nullptr;             // the position of every row, for RoPE
        void* xq = nullptr;                     // the q8_1 activations MMQ multiplies with
        int32_t* ids = nullptr;                 // iota: MMQ writes each row back to its own index
        int32_t* bounds = nullptr;              // {0, T}: one group, the whole chunk
        // Pinned twins of bounds, cycled so a chunk never overwrites a copy the stream has not read yet.
        static constexpr int kBoundsSlots = 8;
        int32_t* bounds_host = nullptr;
        int bounds_slot = 0;
        std::vector<void*> allocs;              // this arena's cudaMalloc'ed buffers (freed by ~Pf)

        ~Pf() {
            for (void* p : allocs) cudaFree(p);
            if (stage) cudaFreeHost(stage);
            if (bounds_host) cudaFreeHost(bounds_host);
        }
    };
    std::unique_ptr<Pf> pf;
#endif

    // activations (device, f32), NC columns each
    float *x = nullptr, *xn = nullptr, *mix = nullptr;
    float *qkv = nullptr, *h = nullptr, *alpha = nullptr, *beta = nullptr, *gate = nullptr;
    float *z = nullptr, *y = nullptr;
    float *q_full = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *attn = nullptr, *attn32 = nullptr;
    float *ffn_g = nullptr, *ffn_u = nullptr, *ffn_h = nullptr;
    float* logits = nullptr;
    float* attn_scratch = nullptr;
    int32_t* pos_dev = nullptr;                     // one position per row, for NC columns' worth of rows
    // The rope configuration the analytic kernel is launched with (rope_scaling.hpp).  Seeded from the
    // process config and re-based on the file's rope.freq_base at load(): the dense path has no CLI rope
    // knobs, so this stays `none` (the identity) unless something else has set a scaling.
    RopeScaling rope;
    // the hidden state and the MTP side
    float *hid = nullptr;                           // post-norm hidden of the last run(), NC columns
    float *h_last = nullptr;                        // post-norm hidden at the last fed position
    float *m_e = nullptr, *hin = nullptr, *cat = nullptr, *mtp_logits = nullptr;
    float* mtp_h = nullptr;                         // the MTP block's own output hidden (chains the next draft step)
    int* d_tok = nullptr;
    float* d_prob = nullptr;
    QMat draft_head;                                // the MTP drafts' shortlist head (DenseOptions::draft_vocab), or empty
    std::vector<int32_t> draft_ids;                 // draft_head row -> token id
    int draft_base = 0, draft_cap = 0;              // shortlist rows, and the free rows after them for the prompt's tokens
    std::vector<uint8_t> draft_in;                  // per token id: 1 = in the shortlist
    const uint8_t* draft_src = nullptr;             // the head's rows in the file
    uint64_t draft_row = 0;                         // bytes per head row
    std::vector<int32_t> draft_extra;               // the prompt tokens currently appended
    std::vector<uint8_t> draft_stage;

    // ---- helpers
    template <class T> bool alloc(T** out, uint64_t bytes, std::string& err, const char* what) {
        void* p = nullptr;
        const cudaError_t s = cudaMalloc(&p, bytes ? bytes : 16);
        if (s != cudaSuccess) {
            err = std::string("dense model: cannot allocate ") + what + " (" + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(s);
            return false;
        }
        allocations.push_back(p);
        *out = (T*) p;
        return true;
    }

    const Found* find(const std::string& name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : &it->second;
    }
    const Found* find_any(std::initializer_list<const char*> names, const std::string& prefix) const {
        for (const char* n : names)
            if (const Found* f = find(prefix + n)) return f;
        return nullptr;
    }

    // A float vector or matrix (F32, F16, BF16 or any type the host can dequantize) uploaded as F32.
    bool upload_floats(const Found* f, const std::string& name, uint64_t expect, float** out, std::string& err) {
        if (!f) { err = "dense model: missing tensor " + name; return false; }
        uint64_t n = 1;
        for (uint64_t d : f->tensor->shape) n *= d;
        if (expect && n != expect) {
            err = "dense model: " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(expect);
            return false;
        }
        const uint8_t* src = f->file->tensor_data(*f->tensor);
        std::vector<float> host(n);
        if (n > (uint64_t) INT_MAX || !dequant_row(f->tensor->type, src, (int) n, host.data())) {
            err = "dense model: " + name + " is " + upper_type(f->tensor->type) +
                  ", which cannot be read as floats (expected F32, F16, BF16 or a quantized type)";
            return false;
        }
        if (!alloc(out, n * 4, err, name.c_str())) return false;
        const cudaError_t s = cudaMemcpy(*out, host.data(), n * 4, cudaMemcpyHostToDevice);
        if (s != cudaSuccess) { err = "dense model: upload " + name + ": " + cudaGetErrorString(s); return false; }
        return true;
    }

    // A matrix uploaded in the engine's BF16 form, which is what `gr_read`'s projections take (the MoE path pins the
    // same form: layout.cpp calls these Bf16InF32).  A BF16 source round-trips exactly; an F32 source is rounded
    // once here, on the host, so the kernel sees exactly what the reference does.
    bool upload_bf16(const Found* f, const std::string& name, uint64_t expect, uint16_t** out, std::string& err) {
        if (!f) { err = "dense model: missing tensor " + name; return false; }
        uint64_t n = 1;
        for (uint64_t d : f->tensor->shape) n *= d;
        if (expect && n != expect) {
            err = "dense model: " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(expect);
            return false;
        }
        if (n > (uint64_t) INT_MAX) { err = "dense model: " + name + " is too large to convert on the host"; return false; }
        const uint8_t* src = f->file->tensor_data(*f->tensor);
        std::vector<float> host(n);
        if (!dequant_row(f->tensor->type, src, (int) n, host.data())) {
            err = "dense model: " + name + " is " + upper_type(f->tensor->type) + ", which cannot be read as floats";
            return false;
        }
        std::vector<uint16_t> bf(n);
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t x;
            std::memcpy(&x, &host[i], 4);
            if ((x & 0x7fffffffu) > 0x7f800000u) { bf[i] = (uint16_t) ((x >> 16) | 0x40); continue; }   // NaN stays NaN
            x += 0x7fffu + ((x >> 16) & 1u);                                                             // round to nearest even
            bf[i] = (uint16_t) (x >> 16);
        }
        if (!alloc(out, n * 2, err, name.c_str())) return false;
        const cudaError_t s = cudaMemcpy(*out, bf.data(), n * 2, cudaMemcpyHostToDevice);
        if (s != cudaSuccess) { err = "dense model: upload " + name + ": " + cudaGetErrorString(s); return false; }
        return true;
    }

    // A quantized matrix, kept in its GGUF blocks: in VRAM while the budget lasts, in mapped host memory after.
    bool upload_mat(const Found* f, const std::string& name, int n_in, int n_out, QMat& out, uint64_t& total,
                    std::string& err) {
        if (!f) { err = "dense model: missing tensor " + name; return false; }
        const strata::TensorInfo& t = *f->tensor;
        if (t.shape.size() != 2 || t.shape[0] != (uint64_t) n_in || t.shape[1] != (uint64_t) n_out) {
            err = "dense model: " + name + " has shape [" + std::to_string(t.shape.empty() ? 0 : t.shape[0]) + ", " +
                  std::to_string(t.shape.size() > 1 ? t.shape[1] : 0) + "], expected [" + std::to_string(n_in) + ", " +
                  std::to_string(n_out) + "]";
            return false;
        }
        if (!native_mmvq_supported((int) t.type)) {
            err = "dense model: " + name + " is " + upper_type(t.type) + ", which the native GEMVs do not take. "
                  "Supported: " + kSupported;
            return false;
        }
        int elems = 0, block_bytes = 0;
        if (!strata::block_geometry(t.type, elems, block_bytes) || (uint64_t) n_in % (uint64_t) elems) {
            err = "dense model: " + name + ": invalid block geometry"; return false;
        }
        const uint64_t bytes = native_mmvq_weight_bytes((int) t.type, n_in, n_out);
        const uint64_t in_file = (uint64_t) n_in * n_out / (uint64_t) elems * (uint64_t) block_bytes;
        const uint64_t payload = f->file->file_size() - f->file->data_start();
        if (bytes != in_file || t.offset > payload || bytes > payload - t.offset) {
            err = "dense model: " + name + ": payload size mismatch or truncated file"; return false;
        }
        void* dev = nullptr;
        cudaError_t s = cudaSuccess;
        if (dev_used + bytes <= budget) {
            s = cudaMalloc(&dev, bytes);
            if (s == cudaSuccess) s = cudaMemcpy(dev, f->file->tensor_data(t), bytes, cudaMemcpyHostToDevice);
            if (s != cudaSuccess) {                 // the card is fuller than cudaMemGetInfo said: spill this one
                if (dev) cudaFree(dev);
                dev = nullptr;
                cudaGetLastError();
            } else {
                allocations.push_back(dev);
                dev_used += bytes;
            }
        }
        if (!dev) {
            // Host-resident: pinned + mapped, so the GEMV kernel reads the blocks over PCIe on every token.
            void* host = nullptr;
            s = cudaHostAlloc(&host, bytes, cudaHostAllocMapped);
            if (s == cudaSuccess) s = cudaHostGetDevicePointer(&dev, host, 0);
            if (s != cudaSuccess) {
                if (host) cudaFreeHost(host);
                err = "dense model: " + name + " fits neither in VRAM nor in pinned host memory (" +
                      std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(s);
                return false;
            }
            std::memcpy(host, f->file->tensor_data(t), bytes);
            host_allocs.push_back(host);
            host_bytes += bytes;
            ++host_tensors;
        }
        out = QMat{dev, (int) t.type, n_in, n_out};
        out.hr = hrot_for(name, n_in);
        out.lora = lora_for(name, n_in, n_out);
        total += bytes;
        return true;
    }

    // ---- prism.hadamard (Ternary Bonsai): folded weights, their sign vectors, and the latent embedding table
    std::map<std::string, int> hd_weights;          // folded weight name -> block size
    std::map<int, std::vector<float>> hd_signs;     // width -> +/-1 (explicit sign mode); empty map = identity
    std::map<int, float*> hd_signs_dev;
    std::deque<HRot> hd_rots;                       // stable addresses: QMat::hr points in here
    std::set<std::string> hd_used;                  // folded weights actually uploaded
    int hd_inv_block = 0;                           // > 0: token_embd rows are latent, e = D*(H*row)
    int hd_v_heads = 0, hd_k_heads = 0;             // GDN geometry for the ssm_out regroup
    bool hd_v_grouped = false;
    float* hbuf = nullptr;                          // decode scratch for the transformed activations, NC * max_in
    bool hadamard() const { return !hd_weights.empty(); }

    // ---- LoRA adapters (DenseOptions::lora + more_loras): weight name -> a chain of A/B on the device
    struct Adapter {
        std::unique_ptr<strata::GgufFile> file;
        std::string path;
        float scale = 1.0f, alpha = 0.0f;
        std::set<std::string> used;
    };
    std::vector<Adapter> adapters;
    std::deque<Lora> loras;
    std::set<std::string> lora_used;               // projections any adapter touches
    const Lora* lora_for(const std::string& name, int n_in, int n_out) {
        const Lora* head = nullptr;
        for (auto& ad : adapters) {
            const strata::TensorInfo* ta = nullptr;
            const strata::TensorInfo* tb = nullptr;
            for (const auto& t : ad.file->tensors()) {
                if (t.name == name + ".lora_a") ta = &t;
                else if (t.name == name + ".lora_b") tb = &t;
            }
            if (!ta && !tb) continue;
            if (!ta || !tb) throw std::runtime_error("LoRA " + ad.path + ": " + name + " has only one of lora_a / lora_b");
            // ggml order: lora_a ne = {n_in, rank}, lora_b ne = {rank, n_out}
            if (ta->shape.size() != 2 || tb->shape.size() != 2) throw std::runtime_error("LoRA " + ad.path + ": " + name + " is not 2-D");
            const int64_t r = (int64_t) ta->shape[1];
            if ((int64_t) ta->shape[0] != n_in || (int64_t) tb->shape[0] != r || (int64_t) tb->shape[1] != n_out || r < 1 || r > 16)
                throw std::runtime_error("LoRA " + ad.path + ": " + name + " has the wrong shape (or rank > 16)");
            std::vector<float> ha((size_t) (r * n_in)), hb((size_t) (r * n_out));
            if (!dequant_row(ta->type, ad.file->tensor_data(*ta), (int) ha.size(), ha.data()) ||
                !dequant_row(tb->type, ad.file->tensor_data(*tb), (int) hb.size(), hb.data()))
                throw std::runtime_error("LoRA " + ad.path + ": " + name + " is not F32 / F16 / BF16");
            Lora L;
            L.rank = (int) r;
            L.scale = ad.scale * (ad.alpha > 0.0f ? ad.alpha / (float) r : 1.0f);
            if (cudaMalloc(&L.a, ha.size() * 4) != cudaSuccess || cudaMalloc(&L.b, hb.size() * 4) != cudaSuccess)
                throw std::runtime_error("LoRA: no VRAM for " + name);
            allocations.push_back(L.a);
            allocations.push_back(L.b);
            cudaMemcpy(L.a, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(L.b, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
            L.next = head;                          // adapters on the same projection chain; lora_add sums them
            ad.used.insert(name);
            lora_used.insert(name);
            loras.push_back(L);
            head = &loras.back();
        }
        return head;
    }
    void lora_add(const QMat& w, const float* x, float* y, int cols, void* s) {
        for (const Lora* l = w.lora; l; l = l->next) dense_lora_apply(x, l->a, l->b, y, w.n_in, w.n_out, l->rank, cols, l->scale, s);
    }

    // ---- xolotl: Looped-Qwen3.8 retrofit adapter (DenseOptions::looped, tools/looped/looped_to_gguf.py).  The plan is
    // [0, cs) + T x [cs, ce) + [ce, n): every execution of a core layer has its own KV / GDN state (the layer-schedule
    // machinery).  Pass 0 is the stock model; passes p >= 1 enter through the WorkspaceEntry, run a CrossPassMixer
    // before each core layer and carry pass-gated LoRA; the coda layers carry their own LoRA; LoopCD-Hidden (omega)
    // extrapolates the last pass before the coda.  All pass-dependent gates are folded into the file for one T.
    struct LoopSlot { int pass = -1, core = -1; };
    struct LoopMix { float *norm = nullptr, *a = nullptr, *b = nullptr; std::vector<float*> g, dk; };
    std::unique_ptr<strata::GgufFile> loop_file;
    int loop_T = 0, loop_cs = 0, loop_ce = 0, loop_R = 0;
    float loop_omega = 0.0f;
    bool loop_ref_first = false;
    std::vector<LoopSlot> loop_slots;
    float *ws_norm_s = nullptr, *ws_norm_a = nullptr, *ws_ea = nullptr, *ws_eb = nullptr;
    std::vector<float*> ws_tg, ws_gm;
    std::vector<LoopMix> loop_mix;
    std::deque<Lora> loop_loras;
    std::map<std::string, float*> loop_dev;         // loaded loop tensors by name (lora_a shared across passes)
    float *lp_anchor = nullptr, *lp_mprev = nullptr, *lp_mref = nullptr, *lp_t1 = nullptr, *lp_t2 = nullptr, *lp_h = nullptr;
    int lp_cap = 0, lp_E = 0;
    const strata::TensorInfo* loop_find(const std::string& name) const {
        for (const auto& t : loop_file->tensors()) if (t.name == name) return &t;
        return nullptr;
    }
    // a loop tensor on the device (F32), `count` values expected; cached by name
    float* loop_tensor(const std::string& name, uint64_t count, std::vector<float>* host = nullptr) {
        const strata::TensorInfo* t = loop_find(name);
        if (!t) throw std::runtime_error("looped: the adapter has no " + name);
        uint64_t n = 1;
        for (auto d : t->shape) n *= d;
        if (n != count) throw std::runtime_error("looped: " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(count));
        std::vector<float> h(n);
        if (!dequant_row(t->type, loop_file->tensor_data(*t), (int) n, h.data())) throw std::runtime_error("looped: " + name + " is not F32");
        if (host) *host = h;
        const auto it = loop_dev.find(name);
        if (it != loop_dev.end()) return it->second;
        float* d = nullptr;
        if (cudaMalloc(&d, n * 4) != cudaSuccess) throw std::runtime_error("looped: no VRAM for " + name);
        allocations.push_back(d);
        cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
        loop_dev[name] = d;
        return d;
    }
    int loop_rank(const std::string& name) const {
        const strata::TensorInfo* t = loop_find(name);
        return t ? (int) t->shape[1] : 0;   // numpy [r, n_in] -> ggml ne {n_in, r}
    }
    // attach pass p's (or the coda's, tag "coda") LoRA to one quantized projection of a slot
    void loop_attach(QMat& w, const std::string& base, const std::string& tag) {
        const int r = loop_rank(base + ".lora_a");
        if (!r) return;
        if (r > 16) throw std::runtime_error("looped: " + base + " rank > 16");
        Lora L;
        L.rank = r;
        L.scale = 1.0f;                             // the file's B already carries alpha/r and the pass gate
        L.a = loop_tensor(base + ".lora_a", (uint64_t) r * w.n_in);
        L.b = loop_tensor(base + "." + tag + ".lora_b", (uint64_t) w.n_out * r);
        L.next = w.lora;                            // keep a --lora adapter (e.g. Concept) on this projection
        loop_loras.push_back(L);
        w.lora = &loop_loras.back();
    }
    // ssm_alpha / ssm_beta are float matrices [VH][E] used directly; the slot gets its own folded copy W + B A
    float* loop_fold(const float* W, int n_out, int n_in, const std::string& base, const std::string& tag) {
        const int r = loop_rank(base + ".lora_a");
        if (!r) return const_cast<float*>(W);
        std::vector<float> a, b, w((size_t) n_out * n_in);
        loop_tensor(base + ".lora_a", (uint64_t) r * n_in, &a);
        loop_tensor(base + "." + tag + ".lora_b", (uint64_t) n_out * r, &b);
        cudaMemcpy(w.data(), W, w.size() * 4, cudaMemcpyDeviceToHost);
        for (int o = 0; o < n_out; ++o)
            for (int k = 0; k < r; ++k) {
                const float bk = b[(size_t) o * r + k];
                const float* ak = a.data() + (size_t) k * n_in;
                float* wo = w.data() + (size_t) o * n_in;
                for (int j = 0; j < n_in; ++j) wo[j] += bk * ak[j];
            }
        float* d = nullptr;
        if (cudaMalloc(&d, w.size() * 4) != cudaSuccess) throw std::runtime_error("looped: no VRAM for " + base);
        allocations.push_back(d);
        cudaMemcpy(d, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        return d;
    }
    void loop_ensure(int cols, void* s) {
        if (cols <= lp_cap) return;
        cudaStreamSynchronize((cudaStream_t) s);
        for (float* p : {lp_anchor, lp_mprev, lp_mref, lp_t1, lp_t2, lp_h}) if (p) cudaFree(p);
        const size_t eb = (size_t) cols * lp_E * 4;
        if (cudaMalloc(&lp_anchor, eb) != cudaSuccess || cudaMalloc(&lp_mprev, eb) != cudaSuccess ||
            cudaMalloc(&lp_mref, eb) != cudaSuccess || cudaMalloc(&lp_t1, eb) != cudaSuccess ||
            cudaMalloc(&lp_t2, eb) != cudaSuccess || cudaMalloc(&lp_h, (size_t) cols * loop_R * 4) != cudaSuccess)
            throw std::runtime_error("looped: no VRAM for the pass buffers (" + std::to_string(cols) + " columns)");
        lp_cap = cols;
    }
    // XOLOTL_LOOPED_DUMP=<dir>: the first call of the hooks on (pass 1, core 0) writes x_in, anchor, m_prev, x_out
    // (n x E float32 each) so tools/looped/check_hook.py can recompute WorkspaceEntry + mixer 0 in numpy
    int loop_dumped = 0;
    // ---- xolotl: --wsp-capture accumulators (device).  Masks are float per sequence position.
    float *wsp_think = nullptr, *wsp_pre = nullptr;            // [cap]
    int64_t wsp_cap = 0, wsp_off = 0;                          // mask capacity; the chunk's first position
    int wsp_l = -1;                                            // the slot whose FFN runs (-1 = off)
    float *wsp_res_think = nullptr, *wsp_res_pre = nullptr;    // [n_slot][E]
    float *wsp_ffn_in = nullptr, *wsp_ffn_norm = nullptr;      // [n_slot][n_ff], [n_slot]
    double wsp_n_think = 0, wsp_n_pre = 0;
    bool wsp_on() const { return wsp_think != nullptr; }
    void loop_dump(const char* tag, const float* d, int n) {
        const char* dir = std::getenv("XOLOTL_LOOPED_DUMP");
        if (!dir) return;
        std::vector<float> h((size_t) n * lp_E);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost);
        const std::string f = std::string(dir) + "/" + tag + ".f32";
        if (FILE* fp = std::fopen(f.c_str(), "wb")) { std::fwrite(h.data(), 4, h.size(), fp); std::fclose(fp); }
    }
    void loop_pre(int si, float* x, int n, void* s) {
        const LoopSlot& ls = loop_slots[(size_t) si];
        if (ls.core < 0) return;
        const bool dump = !loop_dumped && ls.pass == 1 && ls.core == 0 && std::getenv("XOLOTL_LOOPED_DUMP");
        if (dump) { loop_dump("x_in", x, n); loop_dump("anchor", lp_anchor, n); loop_dump("mprev", lp_mprev, n); }
        struct Done { DenseModel::Impl* I; bool on; float* x; int n; ~Done() { if (on) { I->loop_dump("x_out", x, n); I->loop_dumped = 1; } } } done{this, dump, x, n};
        const int E = lp_E, R = loop_R;
        loop_ensure(n, s);
        if (ls.pass == 0) {
            if (ls.core == 0) cudaMemcpyAsync(lp_anchor, x, (size_t) n * E * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
            return;
        }
        if (ls.core == 0) {   // WorkspaceEntry(anchor, m_prev)
            dense_rms_norm(lp_mprev, ws_norm_s, lp_t1, n, E, 1e-5f, s);    // ns
            dense_rms_norm(lp_anchor, ws_norm_a, lp_t2, n, E, 1e-5f, s);   // na
            looped_lowrank_a(lp_t1, E, ws_ea, 2 * E, E, lp_h, R, n, false, s);
            looped_lowrank_a(lp_t2, E, ws_ea + E, 2 * E, E, lp_h, R, n, true, s);
            looped_lowrank_b(lp_h, R, ws_eb, lp_t2, E, n, s);             // delta (na is spent)
            looped_ws_combine(x, lp_anchor, lp_t1, lp_t2, ws_tg[(size_t) ls.pass], ws_gm[(size_t) ls.pass], E, n, s);
        }
        const LoopMix& m = loop_mix[(size_t) ls.core];   // CrossPassMixer_i(x, m_prev)
        dense_rms_norm(lp_mprev, m.norm, lp_t1, n, E, 1e-5f, s);
        looped_lowrank_a(lp_t1, E, m.a, E, E, lp_h, R, n, false, s);
        looped_lowrank_b(lp_h, R, m.b, lp_t2, E, n, s);
        looped_mix_combine(x, lp_t2, m.g[(size_t) ls.pass], m.dk[(size_t) ls.pass], E, n, s);
    }
    void loop_post(int si, float* x, int n, void* s) {
        const LoopSlot& ls = loop_slots[(size_t) si];
        if (ls.core != loop_ce - loop_cs - 1) return;
        const size_t b = (size_t) n * lp_E * 4;
        if (ls.pass == loop_T - 1) {
            if (loop_omega != 0.0f) looped_loopcd(x, loop_ref_first ? lp_mref : lp_mprev, loop_omega, lp_E, n, s);
            return;
        }
        if (ls.pass == 0 && loop_ref_first) cudaMemcpyAsync(lp_mref, x, b, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
        cudaMemcpyAsync(lp_mprev, x, b, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
    }
    const float* act_primal = nullptr;              // the rows the last quantize() was given, before any transform
    int act_cols = 0;

    const HRot* hrot_for(const std::string& name, int n_in) {
        const auto it = hd_weights.find(name);
        if (it == hd_weights.end()) return nullptr;
        hd_used.insert(name);
        HRot r;
        r.width = n_in;
        r.block = it->second;
        if (!hd_signs.empty()) {
            const auto sd = hd_signs_dev.find(n_in);
            if (sd == hd_signs_dev.end()) throw std::runtime_error("prism.hadamard has no sign vector for width " + std::to_string(n_in) + " (" + name + ")");
            r.signs = sd->second;
        }
        if (hd_v_grouped && name.find(".ssm_out.") != std::string::npos) {
            if (hd_k_heads <= 0 || hd_v_heads <= 0 || hd_v_heads % hd_k_heads || n_in % hd_v_heads)
                throw std::runtime_error("prism.hadamard: bad GDN head geometry for " + name);
            r.hd = n_in / hd_v_heads;
            r.nk = hd_k_heads;
            r.rep = hd_v_heads / hd_k_heads;
        }
        for (const HRot& o : hd_rots)
            if (o.signs == r.signs && o.width == r.width && o.block == r.block && o.hd == r.hd && o.nk == r.nk && o.rep == r.rep) return &o;
        hd_rots.push_back(r);
        return &hd_rots.back();
    }

    // e = D * (H * row) in place, for a latent (inverse-listed) token_embd row of E values
    void hd_inverse_row(float* e, int E) const {
        const int B = hd_inv_block;
        const float sc = 1.0f / std::sqrt((float) B);
        for (int b0 = 0; b0 < E; b0 += B) {
            float* v = e + b0;
            for (int len = 1; len < B; len <<= 1)
                for (int i = 0; i < B; i += 2 * len)
                    for (int j = i; j < i + len; ++j) {
                        const float a = v[j], c = v[j + len];
                        v[j] = a + c;
                        v[j + len] = a - c;
                    }
            for (int i = 0; i < B; ++i) v[i] *= sc;
        }
        if (!hd_signs.empty()) {
            const auto sd = hd_signs.find(E);
            if (sd != hd_signs.end())
                for (int i = 0; i < E; ++i) e[i] *= sd->second[(size_t) i];
        }
    }
    // one token_embd row -> primal floats (dequantize, then undo the latent rotation when the table is folded)
    bool embd_row(uint32_t type, const uint8_t* row, int E, float* out) const {
        if (!dequant_row(type, row, E, out)) return false;
        if (hd_inv_block > 0) hd_inverse_row(out, E);
        return true;
    }

    bool setup_embd(EmbdSrc& e, const Found* f, int n_embd, std::string& err) {
        e.f = *f;
        e.type = f->tensor->type;
        int elems = 0, bytes = 0;
        if (!strata::block_geometry(e.type, elems, bytes) || n_embd % elems) {
            err = "dense model: " + std::string("embedding table has an unsupported type ") + upper_type(e.type);
            return false;
        }
        e.row_bytes = (size_t) n_embd / (size_t) elems * (size_t) bytes;
        std::vector<float> probe((size_t) n_embd);      // a dry run on row 0 tells now whether the host knows the type
        if (!dequant_row(e.type, f->file->tensor_data(*f->tensor), n_embd, probe.data())) {
            err = "dense model: cannot dequantize the embedding table of type " + upper_type(e.type);
            return false;
        }
        return true;
    }

    // n embedding rows -> device, one copy; the pinned stage is reused only after the previous copy finished
    // cell0 >= 0: the rows are cells cell0.., and a cell with an image row (set_embd_rows) takes that row instead
    bool upload_embeddings(const EmbdSrc& src, const int32_t* toks, int n, int E, int n_vocab, float* dst,
                           std::string& err, float* stage = nullptr, int64_t cell0 = -1) {
        float* st = stage ? stage : embd_stage;
        if (cudaEventSynchronize(embed_done) != cudaSuccess) { err = "dense model: embedding event"; return false; }
        for (int j = 0; j < n; ++j) {
            if (toks[j] < 0 || toks[j] >= n_vocab) { err = "dense model: token id outside the vocabulary"; return false; }
            if (cell0 >= 0 && img_rows != nullptr && cell0 + j < img_n && img_rows[cell0 + j] != nullptr) {
                std::memcpy(st + (size_t) j * E, img_rows[cell0 + j], (size_t) E * sizeof(float));
                continue;
            }
            const uint8_t* row = src.f.file->tensor_data(*src.f.tensor) + (size_t) toks[j] * src.row_bytes;
            if (!embd_row(src.type, row, E, st + (size_t) j * E)) { err = "dense model: embedding dequantization"; return false; }
        }
        cudaMemcpyAsync(dst, st, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream);
        cudaEventRecord(embed_done, stream);
        return true;
    }

    // y = W x for n columns; the activation must already be quantized (quantize()) with the same n.
    static bool mmvq_il_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }();
        return on;
    }
    // xolotl: STRATA_DENSE_ACT_F32=1 - Q8_0 projections read the FP32 activation quantize() was given instead of its
    // q8_1 copy (dense_gemv_q80_f32).  Opt-in quality path for activation-sensitive files (SenseNova-Loop); other
    // weight types keep MMVQ.  The MMQ prefill is switched off with it (prefill_setup), so the prompt is exact too.
    static bool act_f32_on() {
        static const bool on = [] { const char* v = std::getenv("STRATA_DENSE_ACT_F32"); return v != nullptr && v[0] == '1'; }();
        return on;
    }
    const float* act_src = nullptr;   ///< the FP32 rows the last quantize() read (valid until they are overwritten)
    int act_n_in = 0;
    void gemv(const QMat& w, float* y, int n, void* s) {
        gemv_base(w, y, n, s);
        if (w.lora && w.n_in == act_n_in) lora_add(w, act_primal, y, n, s);
    }
    void gemv_base(const QMat& w, float* y, int n, void* s) {
        PScope ps(&prof, w.type == 12 ? Prof::GEMV_Q4K : w.type == 14 ? Prof::GEMV_Q6K : w.type == 8 ? Prof::GEMV_Q80 : Prof::GEMV_OTHER, s);
        if (w.type == 8 && act_src != nullptr && w.n_in == act_n_in && act_f32_on()) {
            dense_gemv_q80_f32(w.dev, act_src, y, w.n_in, w.n_out, n, s);
            return;
        }
        if (n >= 2 && q8_il != nullptr && w.n_in == il_n_in && mmvq_il_on() && native_mmvq_il_supported(w.type, n, w.n_out)) {
            if (!il_ready) {
                native_q8_1_interleave(q8_1, q8_il, w.n_in, n, s);
                il_ready = true;
            }
            native_mmvq_il(w.type, w.dev, q8_1, q8_il, y, w.n_in, w.n_out, n, s);
            return;
        }
        native_mmvq(w.type, w.dev, q8_1, y, w.n_in, w.n_out, n, s);
    }
    void quantize(const float* x, int n_in, int n, void* s, const HRot* hr = nullptr) {
        PScope ps(&prof, Prof::QUANT, s);
        act_primal = x;
        act_cols = n;
        if (hr) {
            dense_hadamard_rows(x, hbuf, hr->signs, n_in, n, hr->block, hr->hd, hr->nk, hr->rep, s);
            x = hbuf;
        }
        native_quantize_q8_1(x, q8_1, n_in, n, s);
        il_ready = false;
        il_n_in = n_in;
        act_src = x;
        act_n_in = n_in;
    }

    // ---- the blocks.  Input is I.xn (the normalized residual) unless stated; the output goes to I.mix.
    void gdn_block(const DenseConfig& c, Layer& L, int n, bool snapshot, void* s);
    void attn_block(const DenseConfig& c, const QMat& wq, const QMat& wk, const QMat& wv, const QMat& wo,
                    const float* qn, const float* kn, uint16_t* kc, uint16_t* vc, int n, int pos0, void* s);
    void ffn_block(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, const float* post_norm, int n, void* s);
    void ffn_matmul(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, int n, void* s);
    // One hyper-connection read: the residual stack in, the mixer's input written into `xn` and the per-stream
    // injection into `hc_inject`.  Absent on a plain dense file.
    void hc_read(const Layer& L, bool attn_mixer, float eps, int n, void* s);
    bool mtp_block(const DenseConfig& c, int n, int pos0, bool want_logits, void* s);
    bool mtp_kv_only = true;                      // an ingest writes the block's K/V rows only (STRATA_DENSE_MTP_KV_ONLY=0: the whole block)

#ifdef STRATA_DENSE_MMQ
    // ---- the same blocks over a chunk of T tokens, reading and writing Pf instead of the NC-column buffers.
    void pf_quantize(const float* src, int wtype, int n_in, int64_t T, void* s, const HRot* hr = nullptr);
    void pf_gemv(const QMat& w, float* y, int64_t T, void* s);
    void pf_gdn_block(const DenseConfig& c, Layer& L, int64_t T, void* s);
    void pf_attn_block(const DenseConfig& c, const QMat& wq, const QMat& wk, const QMat& wv, const QMat& wo,
                       const float* qn, const float* kn, uint16_t* kc, uint16_t* vc, int64_t T, int pos0, void* s);
    void pf_ffn_block(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, const float* post_norm,
                      int64_t T, void* s);
    void pf_ffn_matmul(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, int64_t T, void* s);
#endif
};

// The GDN mixer over n columns.  The recurrence is order-dependent, but "order-dependent" does not mean "one launch
// per column": the chunk kernels walk the columns inside a single launch with the state in registers, so n columns
// cost the same handful of launches as one.  That matters twice over here.  The delta-rule state is 3 MiB per layer,
// and the per-column kernels read and write it once per column; over 48 GDN layers and a 3-column speculative pass
// that is 446 MB of traffic that a chunk does not have.  And the rollback snapshots, which used to be two 3 MiB
// copies per column, are now stores the recurrence makes from registers it already holds.
void DenseModel::Impl::gdn_block(const DenseConfig& c, Layer& L, int n, bool snapshot, void* s) {
    const int C = c.conv_channels(), V = c.value_dim(), E = c.n_embd;
    const int S = c.ssm_state, KH = c.ssm_k_heads, VH = c.ssm_v_heads, qk = S * KH;
    quantize(xn, E, n, s, L.qkv.hr);
    gemv(L.qkv, qkv, n, s);
    gemv(L.z, z, n, s);
    if (L.ab_quant) {                               // the scratch still holds xn: nothing quantized in between
        if (L.alpha_q.hr != L.qkv.hr) quantize(xn, E, n, s, L.alpha_q.hr);   // prism.hadamard: alpha/beta are not folded
        gemv(L.alpha_q, alpha, n, s);
        gemv(L.beta_q, beta, n, s);
    } else {
        dense_gemv_f32_rows(L.alpha_w, xn, alpha, E, VH, n, s);
        dense_gemv_f32_rows(L.beta_w, xn, beta, E, VH, n, s);
    }
    {
    PScope ps_gdn(&prof, Prof::GDN_LOOP, s);
    // slot[j] receives the state right after column j, which is what rollback(j) restores.  run() guarantees
    // n - 1 <= draft_max, so the slots allocated at load() are exactly enough.
    DenseGdnSnap snaps, snapc;
    if (snapshot) {
        for (int j = 0; j < n - 1; ++j) { snaps.slot[j] = L.st_slots[(size_t) j]; snapc.slot[j] = L.cv_slots[(size_t) j]; }
        snaps.n = n - 1;
        snapc.n = n - 1;
    }
    dense_gdn_conv_chunk(L.conv_state, qkv, L.conv_w, h, C, n, snapc, s);
    dense_gdn_l2_norm(h, n, C, 0, KH, S, c.rms_eps, s);
    dense_gdn_l2_norm(h, n, C, qk, KH, S, c.rms_eps, s);
    dense_gdn_gates(alpha, L.dt, L.ssm_a, gate, beta, VH, n, s);
    dense_gdn_rec_chunk(L.state, h, gate, beta, z, L.ssm_norm, c.rms_eps, y, KH, VH, n, snaps, s);
    }
    quantize(y, V, n, s, L.ssm_out.hr);
    gemv(L.ssm_out, mix, n, s);
}

void DenseModel::Impl::attn_block(const DenseConfig& c, const QMat& wq, const QMat& wk, const QMat& wv, const QMat& wo,
                                  const float* qn, const float* kn, uint16_t* kc, uint16_t* vc, int n, int pos0, void* s) {
    const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim;
    quantize(xn, E, n, s, wq.hr);
    gemv(wq, q_full, n, s);
    gemv(wk, kcur, n, s);
    gemv(wv, vcur, n, s);
    const float scale = 1.0f / std::sqrt((float) D);
    {
    PScope ps_attn(&prof, Prof::ATTN_LOOP, s);
    // Everything up to the attention itself is per-row work with no dependency between rows, so it runs over all n
    // columns at once: the strided copy that splits q from its output gate, the per-head norms, RoPE and the KV
    // append are one launch each instead of one per column.  The attention stays the split-K decode kernel, which
    // parallelises over the cache - the one part that wants the columns kept apart.
    dense_split_q(q_full, qcur, n * H, D, s);
    rms_norm_weighted(qcur, qn, n * H, D, c.rms_eps, s);
    rms_norm_weighted(kcur, kn, n * HK, D, c.rms_eps, s);
    // The position of a row is its column, so the table is written per tensor: rows / n_head for q, rows / n_kv for
    // k.  Two writes, exactly as the prompt path does, into a buffer sized for the wider of the two.
    dense_positions_i32(pos_dev, n * H, H, pos0, s);
    native_rope_apply(qcur, qcur, n * H, D, c.n_rot, rope, pos_dev, s);
    dense_positions_i32(pos_dev, n * HK, HK, pos0, s);
    native_rope_apply(kcur, kcur, n * HK, D, c.n_rot, rope, pos_dev, s);
    dense_kv_append_rows_fmt(kc, vc, kfmt, vfmt, kcur, vcur, n, pos0, HK, D, (int) max_context, s);
    // xolotl: every column in one launch (the cache is read once per window, not once per column); a column gets the
    // same bits alone as inside a window, so single steps and verified columns agree
    dense_attn_decode_multi_fmt(qcur, kc, vc, kfmt, vfmt, attn, attn_scratch, H, HK, D, pos0 + 1, n, (int) max_context, scale, s);
    dense_gate_apply(attn, q_full, attn32, n * H, H, D, s);
    }
    quantize(attn32, H * D, n, s, wo.hr);
    gemv(wo, mix, n, s);
}

// The FFN itself over n columns: `xn` holds the mixer's input, `mix` receives the output.  No residual add - the
// caller owns the residual (add_inplace on a plain model, gr_write on a hyper-connection one).
void DenseModel::Impl::ffn_matmul(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, int n, void* s) {
    quantize(xn, c.n_embd, n, s, g.hr);
    gemv(g, ffn_g, n, s);
    gemv(u, ffn_u, n, s);
    dense_swiglu(ffn_g, ffn_u, ffn_h, (int64_t) n * c.n_ff, s);
    quantize(ffn_h, c.n_ff, n, s, d.hr);
    gemv(d, mix, n, s);
}

// x += ffn(rms_norm(x, post_norm)), for n columns
void DenseModel::Impl::ffn_block(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, const float* post_norm,
                                 int n, void* s) {
    const int E = c.n_embd;
    dense_rms_norm(x, post_norm, xn, n, E, c.rms_eps, s);
    ffn_matmul(c, g, u, d, n, s);
    add_inplace(x, mix, (int64_t) n * E, s);
}

// One hyper-connection read: the residual stack (R) -> the mixer's input (xn) and the per-stream injection.
// The same kernels the MoE path runs (kernels/gr.hpp, `build_hc_mix`), so a dense and a MoE file of this family
// mix their streams identically.
void DenseModel::Impl::hc_read(const Layer& L, bool attn_mixer, float eps, int n, void* s) {
    strata::kernels::gr_read_multi(R, attn_mixer ? L.hc_attn_norm : L.hc_ffn_norm,
                                   attn_mixer ? L.hc_attn_down : L.hc_ffn_down,
                                   attn_mixer ? L.hc_attn_up : L.hc_ffn_up,
                                   attn_mixer ? L.hc_attn_inject : L.hc_ffn_inject,
                                   eps, gr_shape, gr_ws, hc_xn, hc_lo, hc_gated, xn, hc_inject, n, s);
}

#ifdef STRATA_DENSE_MMQ
// ============================================================================ the batched prompt blocks
// The same arithmetic as the blocks above over a chunk of T tokens.  The projections go through MMQ: the weights
// stay in their GGUF blocks, the activations are rounded to q8_1 and the products run on int8 tensor cores, so a
// weight is read once per CHUNK instead of once per eight tokens.

/// q8_1 activations for the next pf_gemv().  The layout MMQ wants depends on the WEIGHT type, so every type change
/// needs its own pass over the activations.
void DenseModel::Impl::pf_quantize(const float* src, int wtype, int n_in, int64_t T, void* s, const HRot* hr) {
    PScope ps(&prof, Prof::QUANT, s);
    if (wtype == 143) wtype = 42;            // PTQ1_0 goes through the Q2_0 MMQ (pf_gemv expands it): Q2_0's layout
    pf->primal = src;
    pf->primal_in = n_in;
    if (hr) {
        dense_hadamard_rows(src, pf->hbuf, hr->signs, n_in, (int) T, hr->block, hr->hd, hr->nk, hr->rep, s);
        src = pf->hbuf;
    }
    strata::prefill::mmq::quantize(src, nullptr, pf->xq, wtype, n_in, n_in, T, s);
}

/// y[t, :] = W x[t, :] for the T rows already quantized into pf->xq (one MMQ group: the whole chunk).
void DenseModel::Impl::pf_gemv(const QMat& w, float* y, int64_t T, void* s) {
    PScope ps(&prof, w.type == 12 ? Prof::GEMV_Q4K : w.type == 14 ? Prof::GEMV_Q6K
                                : w.type == 8 ? Prof::GEMV_Q80 : Prof::GEMV_OTHER, s);
    strata::prefill::mmq::Product p;
    p.w = w.dev;
    p.type = w.type;
    if (w.type == 143) {                      // PTQ1_0: no MMQ of its own yet; the same trits as Q2_0, expanded per call
        native_ptq1_0_to_q2_0(w.dev, pf->q2, (size_t) w.n_in * (size_t) w.n_out, s);
        p.w = pf->q2;
        p.type = 42;
    }
    p.w_rows = w.n_out;
    p.w_cols = w.n_in;
    p.expert_bytes = strata::prefill::mmq::matrix_bytes(p.type, w.n_out, w.n_in);   // one group: never stepped over
    p.n = 1;
    p.xq = pf->xq;
    p.bounds = pf->bounds;                    // {0, T}
    p.ids = pf->ids;                          // iota: each row goes back to its own index
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = w.n_out;
    pf->ctx.run(p, s);
    if (w.lora && w.n_in == pf->primal_in) lora_add(w, pf->primal, y, (int) T, s);
}

void DenseModel::Impl::pf_gdn_block(const DenseConfig& c, Layer& L, int64_t T, void* s) {
    const int C = c.conv_channels(), V = c.value_dim(), E = c.n_embd;
    const int S = c.ssm_state, KH = c.ssm_k_heads, VH = c.ssm_v_heads;
    pf_quantize(pf->xn, L.qkv.type, E, T, s, L.qkv.hr);
    pf_gemv(L.qkv, pf->qkv, T, s);
    if (L.z.type != L.qkv.type || L.z.hr != L.qkv.hr) pf_quantize(pf->xn, L.z.type, E, T, s, L.z.hr);
    pf_gemv(L.z, pf->z, T, s);
    if (L.ab_quant) {                         // the two tiny projections, quantized in the file
        if (L.alpha_q.type != L.z.type || L.alpha_q.hr != L.z.hr) pf_quantize(pf->xn, L.alpha_q.type, E, T, s, L.alpha_q.hr);
        pf_gemv(L.alpha_q, pf->alpha, T, s);
        if (L.beta_q.type != L.alpha_q.type || L.beta_q.hr != L.alpha_q.hr) pf_quantize(pf->xn, L.beta_q.type, E, T, s, L.beta_q.hr);
        pf_gemv(L.beta_q, pf->beta, T, s);
    } else {
        dense_gemv_f32_rows(L.alpha_w, pf->xn, pf->alpha, E, VH, (int) T, s);
        dense_gemv_f32_rows(L.beta_w, pf->xn, pf->beta, E, VH, (int) T, s);
    }
    {
        PScope ps_gdn(&prof, Prof::GDN_LOOP, s);
        // conv + SiLU over the chunk (the 3-value history carries over), the L2 norm of the q and k heads of every
        // token, the per-head gates, then the delta-rule recurrence walking the chunk with the output norm folded in.
        // {} = no rollback snapshots: a prompt chunk is never partially undone.
        dense_gdn_conv_chunk(L.conv_state, pf->qkv, L.conv_w, pf->h, C, (int) T, {}, s);
        dense_gdn_l2_norm(pf->h, (int) T, C, 0, KH, S, c.rms_eps, s);
        dense_gdn_l2_norm(pf->h, (int) T, C, S * KH, KH, S, c.rms_eps, s);
        dense_gdn_gates(pf->alpha, L.dt, L.ssm_a, pf->gate, pf->beta, VH, (int) T, s);
        dense_gdn_rec_chunk(L.state, pf->h, pf->gate, pf->beta, pf->z, L.ssm_norm, c.rms_eps, pf->y, KH, VH, (int) T, {}, s);
    }
    pf_quantize(pf->y, L.ssm_out.type, V, T, s, L.ssm_out.hr);
    pf_gemv(L.ssm_out, pf->mix, T, s);
}

void DenseModel::Impl::pf_attn_block(const DenseConfig& c, const QMat& wq, const QMat& wk, const QMat& wv,
                                     const QMat& wo, const float* qn, const float* kn, uint16_t* kc, uint16_t* vc,
                                     int64_t T, int pos0, void* s) {
    const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim;
    pf_quantize(pf->xn, wq.type, E, T, s, wq.hr);
    pf_gemv(wq, pf->q_full, T, s);
    if (wk.type != wq.type || wk.hr != wq.hr) pf_quantize(pf->xn, wk.type, E, T, s, wk.hr);
    pf_gemv(wk, pf->kcur, T, s);
    if (wv.type != wk.type || wv.hr != wk.hr) pf_quantize(pf->xn, wv.type, E, T, s, wv.hr);
    pf_gemv(wv, pf->vcur, T, s);
    const float scale = 1.0f / std::sqrt((float) D);
    {
        PScope ps_attn(&prof, Prof::ATTN_LOOP, s);
        // q is the first head_dim of every head's [q | gate] block; the norms and RoPE are per row, so they batch.
        dense_split_q(pf->q_full, pf->qcur, (int) (T * H), D, s);
        rms_norm_weighted(pf->qcur, qn, T * H, D, c.rms_eps, s);
        rms_norm_weighted(pf->kcur, kn, T * HK, D, c.rms_eps, s);
        dense_positions_i32(pf->pos_dev, (int) (T * H), H, (int32_t) pos0, s);
        native_rope_apply(pf->qcur, pf->qcur, (int) (T * H), D, c.n_rot, rope, pf->pos_dev, s);
        dense_positions_i32(pf->pos_dev, (int) (T * HK), HK, (int32_t) pos0, s);
        native_rope_apply(pf->kcur, pf->kcur, (int) (T * HK), D, c.n_rot, rope, pf->pos_dev, s);
        dense_kv_append_rows_fmt(kc, vc, kfmt, vfmt, pf->kcur, pf->vcur, (int) T, pos0, HK, D, (int) max_context, s);
        dense_attn_chunk_fmt(pf->qcur, kc, vc, kfmt, vfmt, pf->attn, (int) T, pos0, H, HK, D, (int) max_context, scale, s);
        dense_gate_apply(pf->attn, pf->q_full, pf->attn32, (int) (T * H), H, D, s);
    }
    pf_quantize(pf->attn32, wo.type, H * D, T, s, wo.hr);
    pf_gemv(wo, pf->mix, T, s);
}

void DenseModel::Impl::pf_ffn_block(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d,
                                    const float* post_norm, int64_t T, void* s) {
    const int E = c.n_embd;
    dense_rms_norm(pf->x, post_norm, pf->xn, (int) T, E, c.rms_eps, s);
    pf_ffn_matmul(c, g, u, d, T, s);
    add_inplace(pf->x, pf->mix, (int64_t) T * E, s);
}

// The FFN alone over the chunk: pf->xn in, pf->mix out, no norm and no residual (the mHC write owns the residual).
void DenseModel::Impl::pf_ffn_matmul(const DenseConfig& c, const QMat& g, const QMat& u, const QMat& d, int64_t T,
                                     void* s) {
    const int E = c.n_embd;
    pf_quantize(pf->xn, g.type, E, T, s, g.hr);
    pf_gemv(g, pf->ffn_g, T, s);
    if (u.type != g.type || u.hr != g.hr) pf_quantize(pf->xn, u.type, E, T, s, u.hr);
    pf_gemv(u, pf->ffn_u, T, s);
    dense_swiglu(pf->ffn_g, pf->ffn_u, pf->ffn_h, (int64_t) T * c.n_ff, s);
    if (wsp_on() && wsp_l >= 0)
        strata::kernels::wsp_colsum(pf->ffn_h, c.n_ff, wsp_think + wsp_off, (int) T, wsp_ffn_in + (size_t) wsp_l * c.n_ff, s);
    pf_quantize(pf->ffn_h, d.type, c.n_ff, T, s, d.hr);
    pf_gemv(d, pf->mix, T, s);
    if (wsp_on() && wsp_l >= 0) strata::kernels::wsp_rownorm(pf->mix, c.n_embd, wsp_think + wsp_off, (int) T, wsp_ffn_norm + wsp_l, s);
}
#endif  // STRATA_DENSE_MMQ

// The MTP block over n columns whose [e_norm | h_norm] inputs are in `cat`.  Leaves the head's logits for the
// last column in mtp_logits when asked.
bool DenseModel::Impl::mtp_block(const DenseConfig& c, int n, int pos0, bool want_logits, void* s) {
    const Mtp& M = mtp;
    const int E = c.n_embd;
    quantize(cat, 2 * E, n, s, M.eh_proj.hr);
    gemv(M.eh_proj, x, n, s);                       // x = the block's input and its attention residual
    dense_rms_norm(x, M.attn_norm, xn, n, E, c.rms_eps, s);
    if (!want_logits && mtp_kv_only) {
        // An ingest keeps nothing of the block but its K/V rows: the block is one layer, so a position's K and V come
        // from this input alone, and the block's output is read only by a draft step (want_logits).  The rows below are
        // attn_block()'s own launches in its order (same quantize, same projections, same norm, RoPE and append), so
        // the cache gets the same bits; the q projection, the attention over the cache, the output projection and the
        // whole FFN are not run.  Measured 2026-11-11 (RTX 4090, Swift-1.5 27B IQ3_S, k8v4, draft 3): prompt read-in
        // +19 % at 2K and +29 % at 30K, greedy answers and draft cycles identical.  STRATA_DENSE_MTP_KV_ONLY=0 = the old path.
        const int HK = c.n_head_kv, D = c.head_dim;
        quantize(xn, E, n, s, M.k.hr);
        gemv(M.k, kcur, n, s);
        gemv(M.v, vcur, n, s);
        rms_norm_weighted(kcur, M.k_norm, n * HK, D, c.rms_eps, s);
        dense_positions_i32(pos_dev, n * HK, HK, pos0, s);
        native_rope_apply(kcur, kcur, n * HK, D, c.n_rot, rope, pos_dev, s);
        dense_kv_append_rows_fmt(M.kc, M.vc, kfmt, vfmt, kcur, vcur, n, pos0, HK, D, (int) max_context, s);
        return true;
    }
    attn_block(c, M.q, M.k, M.v, M.o, M.q_norm, M.k_norm, M.kc, M.vc, n, pos0, s);
    add_inplace(x, mix, (int64_t) n * E, s);
    ffn_block(c, M.ffn_gate, M.ffn_up, M.ffn_down, M.post_norm, n, s);
    if (want_logits) {
        dense_rms_norm(x + (size_t) (n - 1) * E, M.head_norm, xn, 1, E, c.rms_eps, s);
        cudaMemcpyAsync(mtp_h, xn, (size_t) E * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
        quantize(xn, E, 1, s, M.head.hr);
        gemv(draft_head.dev ? draft_head : M.head, mtp_logits, 1, s);
    }
    return true;
}

DenseModel::DenseModel() : impl_(new Impl) {}

DenseModel::~DenseModel() {
    if (!impl_) return;
    if (impl_->stream) cudaStreamSynchronize(impl_->stream);
    for (void* p : impl_->allocations) cudaFree(p);
    for (void* p : impl_->host_allocs) cudaFreeHost(p);
    for (auto& b : impl_->spill) spill_free(b);
    for (auto& c : impl_->ckpt) if (c.host) cudaFreeHost(c.host);
#ifdef STRATA_DENSE_MMQ
    if (impl_->pf && impl_->pf->stage) cudaFreeHost(impl_->pf->stage);
#endif
    if (impl_->embd_stage) cudaFreeHost(impl_->embd_stage);
    if (impl_->embed_done) cudaEventDestroy(impl_->embed_done);
    if (impl_->stream) cudaStreamDestroy(impl_->stream);
}

float* DenseModel::logits_col(int j) const { return impl_->logits + (size_t) j * cfg_.n_vocab; }
int DenseModel::n_taps() const { return impl_->n_taps; }
const float* DenseModel::run_taps() const { return impl_->taps_run; }
const float* DenseModel::ring_taps() const { return impl_->taps_ring; }
const void* DenseModel::head_weights() const { return impl_->head.dev; }
bool DenseModel::hadamard_folded() const { return impl_->hadamard(); }
int DenseModel::head_type() const { return impl_->head.type; }
int64_t DenseModel::head_rows() const { return impl_->head.n_out; }
void DenseModel::set_embd_rows(const float* const* rows, int64_t n) {
    impl_->img_rows = rows;
    impl_->img_n = rows != nullptr ? n : 0;
}

bool DenseModel::embed_host(int32_t token, float* out, std::string& err) const {
    const Impl& I = *impl_;
    if (token < 0 || token >= cfg_.n_vocab) { err = "dense model: token id outside the vocabulary"; return false; }
    const uint8_t* row = I.embd.f.file->tensor_data(*I.embd.f.tensor) + (size_t) token * I.embd.row_bytes;
    if (!I.embd_row(I.embd.type, row, cfg_.n_embd, out)) { err = "dense model: embedding dequantization"; return false; }
    return true;
}
void* DenseModel::stream() const { return impl_->stream; }

bool DenseModel::load(const std::string& path, int64_t max_context, std::string& err, const DenseOptions& opt) {
    Impl& I = *impl_;
    bool with_mtp = opt.mtp;
    const int draft_max = std::max(1, std::min(opt.draft_max, NC - 1));
    try {
        // ---- 1. the files and the tensor index
        for (const std::string& p : shard_paths(path)) I.files.emplace_back(new strata::GgufFile(p));
        for (const auto& f : I.files)
            for (const auto& t : f->tensors()) I.index[t.name] = Found{f.get(), &t};
        const strata::GgufFile& g0 = *I.files.front();

        // ---- 2. the configuration, from the model's own metadata
        const strata::MetaValue* arch = g0.get("general.architecture");
        if (!arch) { err = "dense model: missing general.architecture"; return false; }
        cfg_.arch = arch->s;
        const std::string a = cfg_.arch + ".";
        if (g0.get(a + "expert_count") && g0.get(a + "expert_count")->u > 0) {
            err = "dense model: this GGUF is a MoE model; run it with `strata`, not `xolotl-dense`";
            return false;
        }
        {
            // Qwen4-generation dense files carry the Flash-Next additions.  Hyper-connections are served (below);
            // a QSA indexer and PLE are not, and an architecture this engine was never validated on is opt-in.
            strata::core::DenseArchProbe probe;
            const strata::MetaValue* hc = g0.get(a + "hyper_connection.count");
            probe.hyper_connections = hc != nullptr && hc->is_num() && hc->num() > 0;
            const strata::MetaValue* ix = g0.get(a + "attention.indexer.head_count");
            probe.qsa_indexer = ix != nullptr && ix->is_num() && ix->num() > 0;
            const strata::MetaValue* pl = g0.get(a + "ple.layers");
            probe.ple = pl != nullptr && pl->type == strata::MetaType::ARRAY && pl->count > 0;
            if (!probe.ple)
                for (const auto& entry : I.index)
                    if (entry.first.ends_with(".ple_key.weight")) { probe.ple = true; break; }
            const char* experimental = std::getenv("STRATA_DENSE_EXPERIMENTAL_ARCH");
            const std::string refusal = strata::core::dense_arch_refusal(
                cfg_.arch, probe, experimental != nullptr && experimental[0] == '1');
            if (!refusal.empty()) { err = refusal; return false; }
        }
        int64_t v = 0;
        auto need = [&](const char* key, int& dst) {
            if (!meta_int(g0, a + key, v)) { err = std::string("dense model: missing ") + a + key; return false; }
            dst = (int) v;
            return true;
        };
        int block_count = 0;
        if (!need("block_count", block_count) || !need("embedding_length", cfg_.n_embd) ||
            !need("feed_forward_length", cfg_.n_ff) || !need("attention.head_count", cfg_.n_head) ||
            !need("attention.head_count_kv", cfg_.n_head_kv) || !need("attention.key_length", cfg_.head_dim) ||
            !need("rope.dimension_count", cfg_.n_rot) || !need("ssm.conv_kernel", cfg_.ssm_d_conv) ||
            !need("ssm.state_size", cfg_.ssm_state) || !need("ssm.group_count", cfg_.ssm_k_heads) ||
            !need("ssm.time_step_rank", cfg_.ssm_v_heads))
            return false;
        // block_count counts the MTP block(s) stored after the trunk; llama.cpp runs only the trunk
        cfg_.n_nextn = meta_int(g0, a + "nextn_predict_layers", v) ? (int) v : 0;
        cfg_.n_layer = block_count - cfg_.n_nextn;
        if (cfg_.n_layer <= 0) { err = "dense model: no trunk layers"; return false; }
        // Hyper-connections (the Qwen4 gated residual).  Absent keys mean the plain pre-norm residual.
        cfg_.hc = meta_int(g0, a + "hyper_connection.count", v) && v > 0 ? (int) v : 0;
        cfg_.hc_lr = meta_int(g0, a + "hyper_connection.low_rank", v) ? (int) v : 0;
        if (!cfg_.has_hc()) cfg_.hc_lr = 0;
        if (const std::string why = strata::core::dense_hc_refusal(cfg_.hc, cfg_.hc_lr, cfg_.n_embd, with_mtp);
            !why.empty()) {
            err = why;
            return false;
        }
        // ---- xolotl: the layer schedule (a looped file's own, or --layer-schedule) and mHC
        {
            int64_t ls = 0, le = 0, lc = 0;
            if (meta_int(g0, a + "loop.start", ls) && meta_int(g0, a + "loop.end", le) && meta_int(g0, a + "loop.count", lc)) {
                std::string why;
                cfg_.plan = strata::core::dense_loop_plan(cfg_.n_layer, (int) ls, (int) le, (int) lc, why);
                if (!why.empty()) { err = why; return false; }
            }
            {   // xolotl: --looped <adapter.gguf> (or XOLOTL_LOOPED) sets the plan [0,cs) + T x [cs,ce) + [ce,n)
                std::string lp = opt.looped;
                if (const char* e = std::getenv("XOLOTL_LOOPED"); lp.empty() && e && *e) lp = e;
                if (!lp.empty()) {
                    I.loop_file.reset(new strata::GgufFile(lp));
                    const strata::MetaValue* ty = I.loop_file->get("adapter.type");
                    const strata::MetaValue* la = I.loop_file->get("general.architecture");
                    if (!ty || ty->s != "looped") { err = "dense model: " + lp + " is not a looped adapter GGUF"; return false; }
                    if (!la || la->s != cfg_.arch) { err = "dense model: the looped adapter is for " + (la ? la->s : std::string("?")); return false; }
                    auto u = [&](const char* k) { const strata::MetaValue* m = I.loop_file->get(k); return m ? (int) m->num() : 0; };
                    I.loop_T = u("loop.passes"); I.loop_cs = u("loop.core_start"); I.loop_ce = u("loop.core_end");
                    if (const strata::MetaValue* m = I.loop_file->get("loop.omega")) I.loop_omega = (float) m->num();
                    if (const char* e = std::getenv("XOLOTL_LOOPED_OMEGA")) I.loop_omega = (float) std::atof(e);
                    if (const strata::MetaValue* m = I.loop_file->get("loop.cd_ref")) I.loop_ref_first = m->s == "first";
                    if (!cfg_.plan.empty()) { err = "dense model: --looped on a file that already loops"; return false; }
                    std::string why;
                    cfg_.plan = strata::core::dense_loop_plan(cfg_.n_layer, I.loop_cs, I.loop_ce, I.loop_T, why);
                    if (!why.empty()) { err = why; return false; }
                    std::fprintf(stderr, "xolotl-dense: looped adapter %s: core [%d, %d) x %d passes, LoopCD omega %.3f (%s)\n",
                                 lp.c_str(), I.loop_cs, I.loop_ce, I.loop_T, I.loop_omega, I.loop_ref_first ? "first" : "prev");
                }
            }
            std::string sched = opt.layer_schedule;   // XOLOTL_LAYER_SCHEDULE: the same, for --check / --selftest runs
            if (const char* e = std::getenv("XOLOTL_LAYER_SCHEDULE"); sched.empty() && e && *e) sched = e;
            if (const std::string why = strata::core::dense_parse_schedule(sched, cfg_.n_layer, cfg_.plan);
                !why.empty()) {
                err = why;
                return false;
            }
            if (meta_int(g0, a + "mhc.streams", v) && v > 0) {
                int64_t ms = 0, me = 0;
                if (!meta_int(g0, a + "mhc.start", ms) || !meta_int(g0, a + "mhc.end", me) || ms < 0 || me <= ms ||
                    me > cfg_.n_layer || v > 4) {
                    err = "dense model: mhc.streams is set but mhc.start / mhc.end are missing or out of range (or more than 4 streams)";
                    return false;
                }
                cfg_.mhc_streams = (int) v;
                cfg_.mhc_start = (int) ms;
                cfg_.mhc_end = (int) me;
                if (meta_int(g0, a + "mhc.iterations", v)) cfg_.mhc_iters = (int) v;
                if (const auto* e = g0.get(a + "mhc.pre_scale")) cfg_.mhc_pre_scale = (float) e->num();
                if (const auto* e = g0.get(a + "mhc.fixed_identity")) cfg_.mhc_fixed_identity = e->num() != 0;
                if (cfg_.has_hc()) { err = "dense model: a file with both the gated residual and mHC is not a known model"; return false; }
                if (with_mtp) { err = "dense model: mHC with the MTP block is not wired; start without --mtp"; return false; }
                if (const std::string why = strata::core::dense_mhc_plan_refusal(cfg_.plan, cfg_.n_layer, cfg_.mhc_start, cfg_.mhc_end);
                    !why.empty()) {
                    err = why;
                    return false;
                }
                std::fprintf(stderr, "xolotl-dense: mHC: %d streams on layers [%d, %d), Sinkhorn %d%s\n", cfg_.mhc_streams,
                             cfg_.mhc_start, cfg_.mhc_end, cfg_.mhc_iters, cfg_.mhc_fixed_identity ? " (fixed identity)" : "");
            }
            if (!cfg_.plan.empty()) {
                if (cfg_.has_hc()) { err = "dense model: a layer schedule with the gated residual is not wired"; return false; }
                if (!opt.taps.empty()) { err = "dense model: drafter taps (--dflash2) are not wired for a layer schedule"; return false; }
                std::fprintf(stderr, "xolotl-dense: layer schedule: %d executions of %d layers (%s)\n", cfg_.n_slot(), cfg_.n_layer,
                             sched.empty() ? "the file's loop" : sched.c_str());
            }
        }
        if (const auto* e = g0.get(a + "attention.layer_norm_rms_epsilon")) cfg_.rms_eps = (float) e->num();
        if (const auto* e = g0.get(a + "rope.freq_base")) cfg_.rope_base = (float) e->num();
        // The rope the analytic kernel applies: the process scaling (rope_scaling.hpp, `none` unless a caller
        // has set one) re-based on what this file declares.  The base is the file's, never the caller's: the
        // angles must match the weights.
        I.rope = rope_scaling();
        I.rope.freq_base = (double) cfg_.rope_base;
        {   // xolotl: a file that declares YaRN (SenseNova-Loop: factor 2 over 262144, the 512K extension).  Off by
            // default (YaRN is the long-context step, not part of normal runs or tests); with
            // STRATA_DENSE_FILE_ROPE=1 the engine applies the file's YaRN at every position, as the HF config does.
            const char* fr = std::getenv("STRATA_DENSE_FILE_ROPE");
            const bool file_rope = fr && fr[0] == '1';
            const strata::MetaValue* rt0 = g0.get(a + "rope.scaling.type");
            if (!file_rope && rt0 && rt0->type == strata::MetaType::STRING && rt0->s == "yarn")
                std::fprintf(stderr, "xolotl-dense: rope: the file declares YaRN; not applied (STRATA_DENSE_FILE_ROPE=1 for the 512K extension)\n");
            const strata::MetaValue* rt = g0.get(a + "rope.scaling.type");
            if (file_rope && I.rope.type == RopeScalingType::None && rt && rt->type == strata::MetaType::STRING && rt->s == "yarn") {
                I.rope.type = RopeScalingType::YaRN;
                if (const auto* e = g0.get(a + "rope.scaling.factor")) I.rope.factor = e->num();
                if (const auto* e = g0.get(a + "rope.scaling.original_context_length")) I.rope.orig_ctx = e->num();
                I.rope.ext_factor = 1.0;
                std::fprintf(stderr, "xolotl-dense: rope: YaRN from the file (factor %.2f over %.0f, magnitude %.4f)\n",
                             I.rope.factor, I.rope.orig_ctx, I.rope.mscale());
            }
        }
        if (const char* why = rope_scaling_invalid(I.rope)) {
            err = std::string("dense model: invalid rope scaling configuration: ") + why;
            return false;
        }
        if (const auto* e = g0.get("tokenizer.ggml.eos_token_id")) cfg_.eos_id = (int32_t) e->u;
        if (meta_int(g0, a + "ssm.inner_size", v) && v != cfg_.value_dim()) {
            err = "dense model: ssm.inner_size " + std::to_string(v) + " != state_size * time_step_rank";
            return false;
        }
        if (cfg_.ssm_state != 128 || cfg_.ssm_d_conv != 4 || cfg_.ssm_v_heads % cfg_.ssm_k_heads != 0) {
            err = "dense model: the GDN kernels are written for state_size 128 and conv_kernel 4";
            return false;
        }
        if (cfg_.head_dim % 32 != 0 || cfg_.head_dim > 256 || cfg_.n_head % cfg_.n_head_kv != 0 ||
            cfg_.n_rot > cfg_.head_dim || cfg_.n_rot % 2 != 0) {
            err = "dense model: unsupported attention geometry";
            return false;
        }
        if (cfg_.n_embd % 256 != 0 || cfg_.n_ff % 256 != 0 || cfg_.value_dim() % 256 != 0 ||
            (cfg_.n_head * cfg_.head_dim) % 256 != 0) {
            err = "dense model: every GEMV input width must be a multiple of 256 (K-quant super-block)";
            return false;
        }
        const Found* tok = I.find("token_embd.weight");
        if (!tok || tok->tensor->shape.size() != 2 || tok->tensor->shape[0] != (uint64_t) cfg_.n_embd) {
            err = "dense model: token_embd.weight missing or not [n_embd, n_vocab]";
            return false;
        }
        cfg_.n_vocab = (int) tok->tensor->shape[1];
        max_context_ = max_context;
        I.max_context = max_context;
        if (max_context < 16) { err = "dense model: context must be at least 16"; return false; }
        const int E = cfg_.n_embd;
        const int mtp_block_idx = cfg_.n_layer;           // the MTP block follows the trunk
        const std::string mp = "blk." + std::to_string(mtp_block_idx) + ".";
        uint64_t draft_bytes = 0;                         // the --draft-vocab head, 0 = none (section 4 decides)
        if (with_mtp && (cfg_.n_nextn < 1 || !I.find(mp + "nextn.eh_proj.weight"))) {
            err = "dense model: this GGUF has no MTP block (nextn_predict_layers = " + std::to_string(cfg_.n_nextn) +
                  "); start without --mtp";
            return false;
        }

        cudaError_t cs = cudaStreamCreate(&I.stream);
        if (cs == cudaSuccess) cs = cudaEventCreateWithFlags(&I.embed_done, cudaEventDisableTiming);
        if (cs == cudaSuccess) cs = cudaHostAlloc((void**) &I.embd_stage, (size_t) NC * E * 4, cudaHostAllocDefault);
        if (cs != cudaSuccess) { err = std::string("dense model: CUDA setup: ") + cudaGetErrorString(cs); return false; }
        if (const char* e = std::getenv("STRATA_DENSE_PROF")) I.prof.enabled = e[0] && e[0] != '0';
        if (const char* e = std::getenv("STRATA_DENSE_MTP_KV_ONLY")) I.mtp_kv_only = e[0] && e[0] != '0';
        if (const char* e = std::getenv("STRATA_DENSE_MMVQ_FAST"))      // the multi-column layout that is faster but not bitwise equal to 1 column
            if (e[0] && e[0] != '0') { native_mmvq_set_multi_exact(false); std::fprintf(stderr, "xolotl-dense: multi-column GEMV: upstream layout\n"); }
        if (const char* e = std::getenv("STRATA_DENSE_DEBUG")) {
            long long a0 = 0, b0 = 0;
            if (std::sscanf(e, "%lld:%lld", &a0, &b0) == 2) { I.dbg_from = a0; I.dbg_to = b0; }
        }

        // ---- 2b. prism.hadamard (Ternary Bonsai): weights folded with a signed block Walsh-Hadamard (llama.cpp
        // load_hparams_hadamard).  W*x = W_f*(H*(D*x)): every folded weight reads its input through dense_hadamard_rows,
        // and a latent token_embd row is restored as D*(H*row).
        if (const strata::MetaValue* hv = g0.get("prism.hadamard.version")) {
            const strata::MetaValue* tied = g0.get("prism.hadamard.tied_output");
            if (hv->u != 1 || (tied && tied->u)) {
                err = "dense model: prism.hadamard version " + std::to_string(hv->u) + (tied && tied->u ? " (tied output)" : "") +
                      " is not supported (version 1, untied, is)";
                return false;
            }
            auto str = [&](const char* k) { const strata::MetaValue* m = g0.get(k); return m ? m->s : std::string(); };
            const strata::MetaValue* bs = g0.get("prism.hadamard.block_size");
            const int B = bs ? (int) bs->u : 0;
            if (B < 32 || B > 1024 || (B & (B - 1))) { err = "dense model: prism.hadamard.block_size " + std::to_string(B) + " (32..1024, a power of two)"; return false; }
            if (str("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard" || str("prism.hadamard.axis") != "input-last-dimension") {
                err = "dense model: unsupported prism.hadamard transform/axis";
                return false;
            }
            const std::string mode = str("prism.hadamard.sign_mode");
            if (mode == "explicit") {
                const strata::MetaValue* w = g0.get("prism.hadamard.sign_widths");
                const strata::MetaValue* vals = g0.get("prism.hadamard.sign_values");
                if (!w || !vals || w->items.empty()) { err = "dense model: prism.hadamard explicit signs missing"; return false; }
                size_t off = 0;
                for (const auto& wi : w->items) {
                    const int width = (int) (int64_t) wi.u;
                    if (width <= 0 || width % B || off + (size_t) width > vals->items.size() || I.hd_signs.count(width)) {
                        err = "dense model: bad prism.hadamard sign width " + std::to_string(width);
                        return false;
                    }
                    auto& vec = I.hd_signs[width];
                    vec.resize((size_t) width);
                    for (int i = 0; i < width; ++i) {
                        const int64_t sv = (int64_t) vals->items[off + (size_t) i].u;
                        if (sv != 1 && sv != -1) { err = "dense model: prism.hadamard sign values must be +/-1"; return false; }
                        vec[(size_t) i] = (float) sv;
                    }
                    off += (size_t) width;
                }
                if (off != vals->items.size()) { err = "dense model: prism.hadamard.sign_values length mismatch"; return false; }
                for (const auto& [width, vec] : I.hd_signs) {
                    float* d = nullptr;
                    if (!I.alloc(&d, (uint64_t) width * 4, err, "prism.hadamard signs")) return false;
                    if (cudaMemcpy(d, vec.data(), (size_t) width * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dense model: sign upload"; return false; }
                    I.hd_signs_dev[width] = d;
                }
            } else if (mode != "identity") {
                err = "dense model: unsupported prism.hadamard.sign_mode " + mode;
                return false;
            }
            const strata::MetaValue* names = g0.get("prism.hadamard.weight_names");
            if (!names || names->items.empty()) { err = "dense model: prism.hadamard.weight_names is empty"; return false; }
            for (const auto& n : names->items) I.hd_weights[n.s] = B;
            if (const strata::MetaValue* inv = g0.get("prism.hadamard.inverse_weight_names"))
                for (const auto& n : inv->items) {
                    if (n.s != "token_embd.weight") { err = "dense model: prism.hadamard inverse table " + n.s + " is not supported"; return false; }
                    I.hd_inv_block = B;
                }
            const strata::MetaValue* gg = g0.get("prism.hadamard.gdn_v_grouped");
            I.hd_v_grouped = gg && gg->u;
            I.hd_v_heads = cfg_.ssm_v_heads;
            I.hd_k_heads = cfg_.ssm_k_heads;
            if (I.hd_inv_block && with_mtp && I.find(mp + "nextn.embed_tokens.weight")) {
                err = "dense model: prism.hadamard with an MTP embedding table of its own is not supported";
                return false;
            }
            if (cfg_.has_hc() || cfg_.has_mhc()) { err = "dense model: prism.hadamard on a hyper-connection file is not supported"; return false; }
            std::fprintf(stderr, "xolotl-dense: prism.hadamard v1: %zu folded weights, block %d, %zu sign vectors%s%s\n",
                         I.hd_weights.size(), B, I.hd_signs.size(), I.hd_inv_block ? ", latent token_embd" : "",
                         I.hd_v_grouped ? ", GDN v-grouped" : "");
        }

        // ---- 2c. LoRA adapters (llama.cpp adapter GGUFs), applied on the projections' outputs at run time
        {
            std::vector<DenseOptions::LoraSpec> specs;
            if (!opt.lora.empty()) specs.push_back({opt.lora, opt.lora_scale});
            else if (const char* e = std::getenv("STRATA_DENSE_LORA")) {
                const char* sc = std::getenv("STRATA_DENSE_LORA_SCALE");
                specs.push_back({e, sc ? (float) std::atof(sc) : opt.lora_scale});
            }
            for (const auto& m : opt.more_loras) specs.push_back(m);
            // STRATA_DENSE_LORA_MORE="a.gguf@1.25,b.gguf": more adapters for the test modes (--logits, --wsp-capture)
            if (const char* e = std::getenv("STRATA_DENSE_LORA_MORE")) {
                std::string v = e;
                for (size_t p0 = 0; p0 < v.size();) {
                    size_t p1 = v.find(',', p0);
                    if (p1 == std::string::npos) p1 = v.size();
                    std::string item = v.substr(p0, p1 - p0);
                    float sc = 1.0f;
                    if (const size_t at = item.rfind('@'); at != std::string::npos) { sc = (float) std::atof(item.c_str() + at + 1); item.resize(at); }
                    if (!item.empty()) specs.push_back({item, sc});
                    p0 = p1 + 1;
                }
            }
            for (const auto& sp : specs) {
                if (sp.path.empty()) continue;
                Impl::Adapter ad;
                ad.path = sp.path;
                ad.file.reset(new strata::GgufFile(sp.path));
                const strata::MetaValue* ty = ad.file->get("adapter.type");
                const strata::MetaValue* la = ad.file->get("general.architecture");
                if (!ty || ty->s != "lora") { err = "dense model: " + sp.path + " is not a LoRA adapter GGUF"; return false; }
                if (!la || la->s != cfg_.arch) { err = "dense model: the LoRA " + sp.path + " is for " + (la ? la->s : std::string("?")) + ", the model is " + cfg_.arch; return false; }
                const strata::MetaValue* al = ad.file->get("adapter.lora_alpha");
                ad.alpha = al ? (float) al->num() : 0.0f;
                ad.scale = sp.scale;
                std::fprintf(stderr, "xolotl-dense: LoRA %s, scale %.3f, alpha %.3f, %zu tensors\n", sp.path.c_str(), ad.scale,
                             ad.alpha, ad.file->tensors().size());
                I.adapters.push_back(std::move(ad));
            }
        }

        // ---- 3. the embedding tables stay in the (mapped) file; a row is dequantized per token
        if (!I.setup_embd(I.embd, tok, E, err)) return false;
        I.embd_mtp = I.embd;
        const Found* mtp_embd = with_mtp ? I.find(mp + "nextn.embed_tokens.weight") : nullptr;
        if (mtp_embd && !I.setup_embd(I.embd_mtp, mtp_embd, E, err)) return false;

        // ---- 3b. the KV cache format (strata's --kv)
        {
            std::string kv = opt.kv;
            for (char& ch : kv) ch = (char) std::tolower((unsigned char) ch);
            if (kv.empty() || kv == "fp16" || kv == "f16") { I.kfmt = DENSE_KV_F16; I.vfmt = DENSE_KV_F16; kv_name_ = "fp16"; }
            else if (kv == "int8" || kv == "q8_0" || kv == "q8") { I.kfmt = DENSE_KV_Q8; I.vfmt = DENSE_KV_Q8; kv_name_ = "int8"; }
            else if (kv == "q4_0" || kv == "q4") { I.kfmt = DENSE_KV_Q4; I.vfmt = DENSE_KV_Q4; kv_name_ = "q4_0"; }
            else if (kv == "k8v4") { I.kfmt = DENSE_KV_Q8; I.vfmt = DENSE_KV_Q4; kv_name_ = "k8v4"; }
            else { err = "dense model: --kv must be fp16, int8, q4_0 or k8v4 (got '" + opt.kv + "')"; return false; }
            if ((I.kfmt == DENSE_KV_Q4 || I.vfmt == DENSE_KV_Q4) && cfg_.head_dim != 256) {
                err = "dense model: --kv " + kv_name_ + " rotates 256 values per head, but this model's head_dim is " +
                      std::to_string(cfg_.head_dim) + "; use fp16 or int8";
                return false;
            }
        }
        const uint64_t kcell = dense_kv_cell_bytes(I.kfmt, cfg_.head_dim), vcell = dense_kv_cell_bytes(I.vfmt, cfg_.head_dim);

        // ---- 4. the VRAM budget for the weights
        uint64_t total = 0;
        const int C = cfg_.conv_channels(), V = cfg_.value_dim(), H = cfg_.n_head, HK = cfg_.n_head_kv, D = cfg_.head_dim;
        {   // What is free, minus the KV caches, the rollback snapshots and a margin for the CUDA context, the
            // activations and the kernels.  The rest of the weights stays in pinned host memory.
            int n_attn = 0, n_gdn = 0;
            for (int si = 0; si < cfg_.n_slot(); ++si) {   // xolotl: per execution slot (a loop's repeats each own a cache)
                if (I.find("blk." + std::to_string(cfg_.phys(si)) + ".attn_q.weight")) ++n_attn; else ++n_gdn;
            }
            // --kv-resident: the cells of every trunk attention layer that live in VRAM (the rest spill to host RAM,
            // spill_alloc); the MTP block's own cache stays whole in VRAM.  auto (-1) is settled below, once the
            // weights are known: the weights come first (they are read every token), the KV takes what is left.
            I.kv_hot = opt.kv_resident > 0 ? std::min<int64_t>(opt.kv_resident, max_context) : max_context;
            uint64_t kv_per_layer = (uint64_t) HK * (uint64_t) I.kv_hot * (kcell + vcell);
            const uint64_t kv_full_layer = (uint64_t) HK * (uint64_t) max_context * (kcell + vcell);
            const uint64_t snap_one = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4 +
                                      (uint64_t) C * (cfg_.ssm_d_conv - 1) * 4;     // one snapshot of one GDN layer
            const uint64_t tap_bytes = opt.taps.empty() ? 0 :
                (uint64_t) (NC + DenseModel::kTapRing) * opt.taps.size() * (uint64_t) cfg_.n_embd * 4;
            // the decode attention's partials: one region per column of a window (the extra NC - 1, ~19 MB each at 200K)
            const uint64_t scratch_extra = (uint64_t) (NC - 1) * dense_attn_scratch_bytes(cfg_.n_head, cfg_.head_dim, (int) max_context);
            // the prompt prefill's scratch for the chunk the caller will ask for (allocated lazily at the first prompt,
            // so it has to be kept out of the weights' budget or a full card fails on its first request; see
            // size_scratch below).  Sized from opt.prompt_chunk, clamped exactly as prefill_setup() clamps it, so a
            // bigger --prompt-chunk reserves more up front instead of over-committing the weights.
            for (const auto& kv : I.index) {   // PTQ1_0: the prompt path expands one matrix at a time to Q2_0
                const strata::TensorInfo& t = *kv.second.tensor;
                if (t.type == 143 && t.shape.size() == 2 && kv.first.compare(0, 4, "blk.") == 0)   // layers only: the head never goes through pf_gemv
                    I.ptq1_q2_bytes = std::max<uint64_t>(I.ptq1_q2_bytes, (uint64_t) t.shape[0] * t.shape[1] / 64 * 18);
            }
            const uint64_t pf_reserve = [&]() -> uint64_t {
                const uint64_t per_tok = 4ull * (3ull * E + 2ull * C + 3ull * cfg_.ssm_v_heads + 2ull * V + 2ull * H * 2 * D +
                                                 3ull * H * D + 2ull * HK * D + 3ull * cfg_.n_ff + std::max(H, HK)) + 4 +
                                         2ull * std::max({E, V, cfg_.n_ff, H * D});   // + the q8_1 copy of the widest input
                const uint64_t MSu = (uint64_t) std::max(0, cfg_.mhc_streams);
                const uint64_t mhc_tok = cfg_.has_mhc() ? 4ull * (MSu * E + E + 2 * MSu + MSu * MSu) : 0;   // P.mhc_*
                const int64_t req = opt.prompt_chunk > 0 ? opt.prompt_chunk : kPrefillDefaultCols;
                const int64_t chunk = std::max<int64_t>(NC, std::min<int64_t>(req, kPrefillMaxCols));
                return (uint64_t) chunk * (per_tok + mhc_tok) + (16ull << 20) + I.ptq1_q2_bytes;
            }();
            auto reserved_for = [&](bool mtp) {
                return pf_reserve + (uint64_t) n_attn * kv_per_layer + (mtp ? kv_full_layer : 0) +
                       ((mtp || opt.spec_snapshots) ? (uint64_t) n_gdn * snap_one * (uint64_t) draft_max : 0) + tap_bytes + scratch_extra;
            };
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            {   // --vram-reserve-mib N: leave N MiB free for another program (the vision encoder)
                const uint64_t reserve = (uint64_t) std::max(0, opt.vram_reserve_mib) << 20;
                free_b = free_b > reserve ? free_b - reserve : 0;
            }
            const uint64_t margin = 1024ull << 20;
            auto budget_for = [&](bool mtp) -> int64_t { return (int64_t) free_b - (int64_t) reserved_for(mtp) - (int64_t) margin; };
            // the bytes of every quantized matrix the trunk (and the MTP block) will upload
            auto bytes_of_prefix = [&](const std::string& pre) {
                uint64_t sum = 0;
                for (auto it = I.index.lower_bound(pre); it != I.index.end() && it->first.compare(0, pre.size(), pre) == 0; ++it) {
                    const strata::TensorInfo& t = *it->second.tensor;
                    if (t.shape.size() != 2 || !native_mmvq_supported((int) t.type)) continue;
                    try { sum += native_mmvq_weight_bytes((int) t.type, (int) t.shape[0], (int) t.shape[1]); } catch (const std::exception&) {}
                }
                return sum;
            };
            uint64_t trunk_bytes = 0, mtp_bytes = 0;
            for (int l = 0; l < cfg_.n_layer; ++l) trunk_bytes += bytes_of_prefix("blk." + std::to_string(l) + ".");
            if (I.find("output.weight")) trunk_bytes += bytes_of_prefix("output.weight");
            else if (tok) trunk_bytes += native_mmvq_supported((int) tok->tensor->type)
                    ? native_mmvq_weight_bytes((int) tok->tensor->type, E, cfg_.n_vocab) : 0;
            mtp_bytes = bytes_of_prefix(mp);
            if (with_mtp && !opt.draft_vocab.empty()) {     // the shortlist head is a second, smaller copy of head rows
                const Found* h = I.find("output.weight") ? I.find("output.weight") : tok;
                if (h && native_mmvq_supported((int) h->tensor->type))
                    draft_bytes = native_mmvq_weight_bytes((int) h->tensor->type, E,
                                                           (int) opt.draft_vocab.size() + std::max(0, opt.draft_vocab_extra));
            }
            const bool user_cap = std::getenv("STRATA_DENSE_GPU_MIB") != nullptr;
            if (opt.kv_resident < 0) {   // auto: every cell that fits beside the weights stays in VRAM
                const int64_t per_cell = (int64_t) n_attn * HK * (int64_t) (kcell + vcell);
                kv_per_layer = 0;
                const int64_t room = budget_for(with_mtp) - (int64_t) (trunk_bytes + (with_mtp ? mtp_bytes : 0) + draft_bytes);
                int64_t hot = per_cell > 0 && room > 0 ? room / per_cell / 1024 * 1024 : 0;
                hot = std::max<int64_t>(hot, std::min<int64_t>(8192, max_context));
                I.kv_hot = std::min<int64_t>(hot, max_context);
                kv_per_layer = (uint64_t) HK * (uint64_t) I.kv_hot * (kcell + vcell);
            }
            if (I.kv_hot < max_context)
                std::fprintf(stderr, "xolotl-dense: KV spill: %lld of %lld cells per KV head in VRAM (%.2f GiB), the rest in pinned "
                             "host RAM (%.2f GiB, read over PCIe once the context passes %lld)\n",
                             (long long) I.kv_hot, (long long) max_context, n_attn * kv_per_layer / 1073741824.0,
                             n_attn * (double) (kv_full_layer - kv_per_layer) / 1073741824.0, (long long) I.kv_hot);
            if (with_mtp && !user_cap && !opt.mtp_force && budget_for(true) < (int64_t) (trunk_bytes + mtp_bytes)) {
                // the longest context at which everything, MTP included, stays in VRAM
                const int64_t per_token = (int64_t) (n_attn + 1) * HK * (int64_t) (kcell + vcell);   // KV bytes per token, MTP layer too
                const int64_t room = (int64_t) free_b - (int64_t) margin - (int64_t) (trunk_bytes + mtp_bytes) -
                                     (int64_t) ((uint64_t) n_gdn * snap_one * (uint64_t) draft_max);
                const int64_t fit_ctx = room > 0 ? (room / per_token) / 1024 * 1024 : 0;
                std::fprintf(stderr,
                             "xolotl-dense: MTP is OFF: the weights (%.2f GiB with the MTP block), the KV cache for %lld tokens and "
                             "the %d rollback snapshot(s) do not all fit in VRAM, so some weights would be read over PCIe on every "
                             "token - slower, not faster.%s\n",
                             (trunk_bytes + mtp_bytes) / 1073741824.0, (long long) max_context, draft_max,
                             fit_ctx >= 2048 ? "" : " Even a short context would not fit: use a smaller quant.");
                if (fit_ctx >= 2048)
                    std::fprintf(stderr, "xolotl-dense:   with MTP on, a --context up to about %lld tokens fits in this GPU "
                                 "(or use --draft-max 1); --mtp-force keeps MTP at the current context anyway.\n",
                                 (long long) fit_ctx);
                with_mtp = false;
            }
            // the shortlist head only if it fits next to everything else: without the room it is left out, MTP stays on
            if (draft_bytes && (!with_mtp || (!user_cap && budget_for(true) < (int64_t) (trunk_bytes + mtp_bytes + draft_bytes)))) {
                if (with_mtp)
                    std::fprintf(stderr, "xolotl-dense: --draft-vocab left out: no VRAM for its %.0f MiB (MTP stays on, drafts use the full head)\n",
                                 draft_bytes / 1048576.0);
                draft_bytes = 0;
            }
            const uint64_t reserved = reserved_for(with_mtp);
            const uint64_t kv_need = (uint64_t) (n_attn + (with_mtp ? 1 : 0)) * kv_per_layer;
            if (user_cap) {                                                  // explicit cap for the weights, in MiB
                I.budget = (uint64_t) std::atoll(std::getenv("STRATA_DENSE_GPU_MIB")) << 20;
            } else if ((int64_t) free_b > (int64_t) (reserved + margin)) {
                I.budget = (uint64_t) budget_for(with_mtp) - draft_bytes;   // the weights leave the shortlist head its room
            } else {
                err = "dense model: the KV cache for a context of " + std::to_string(max_context) + " needs " +
                      std::to_string(kv_need >> 20) + " MiB, but only " + std::to_string(free_b >> 20) +
                      " MiB of VRAM are free (1 GiB is kept as margin). Use a shorter --context.";
                return false;
            }
            std::fprintf(stderr, "xolotl-dense: VRAM %zu MiB free of %zu; KV cache %llu MiB (%s, context %lld)%s; "
                         "%llu MiB of weights may go to the GPU (the model needs %.0f MiB), the rest stays in host memory\n",
                         free_b >> 20, total_b >> 20, (unsigned long long) (kv_need >> 20), kv_name_.c_str(), (long long) max_context,
                         with_mtp ? " + MTP snapshots" : "", (unsigned long long) (I.budget >> 20),
                         (double) (trunk_bytes + (with_mtp ? mtp_bytes : 0)) / 1048576.0);
        }

        // ---- 5. the MTP block first: it is small, and a draft that has to cross PCIe is not worth making
        if (with_mtp) {
            Mtp& M = I.mtp;
            auto mat = [&](const char* nm, int n_in, int n_out, QMat& out) {
                return I.upload_mat(I.find(mp + nm), mp + nm, n_in, n_out, out, total, err);
            };
            auto flt = [&](const char* nm, uint64_t n, float** out) {
                return I.upload_floats(I.find(mp + nm), mp + nm, n, out, err);
            };
            if (!mat("nextn.eh_proj.weight", 2 * E, E, M.eh_proj) || !flt("nextn.enorm.weight", E, &M.enorm) ||
                !flt("nextn.hnorm.weight", E, &M.hnorm) || !flt("attn_norm.weight", E, &M.attn_norm) ||
                !flt("post_attention_norm.weight", E, &M.post_norm) || !flt("attn_q_norm.weight", D, &M.q_norm) ||
                !flt("attn_k_norm.weight", D, &M.k_norm) || !mat("attn_q.weight", E, H * 2 * D, M.q) ||
                !mat("attn_k.weight", E, HK * D, M.k) || !mat("attn_v.weight", E, HK * D, M.v) ||
                !mat("attn_output.weight", H * D, E, M.o) || !mat("ffn_gate.weight", E, cfg_.n_ff, M.ffn_gate) ||
                !mat("ffn_up.weight", E, cfg_.n_ff, M.ffn_up) || !mat("ffn_down.weight", cfg_.n_ff, E, M.ffn_down))
                return false;
            if (I.find(mp + "nextn.shared_head_norm.weight")) {
                if (!flt("nextn.shared_head_norm.weight", E, &M.head_norm)) return false;
            } else if (!I.upload_floats(I.find("output_norm.weight"), "output_norm.weight", E, &M.head_norm, err)) {
                return false;
            }
            if (I.find(mp + "nextn.shared_head_head.weight") &&
                !mat("nextn.shared_head_head.weight", E, cfg_.n_vocab, M.head))
                return false;                              // otherwise the trunk's head is shared (set below)
            const uint64_t kb = (uint64_t) HK * (uint64_t) max_context * kcell, vb = (uint64_t) HK * (uint64_t) max_context * vcell;
            if (!I.alloc(&M.kc, kb, err, "MTP K cache") || !I.alloc(&M.vc, vb, err, "MTP V cache")) return false;
            kv_bytes_ += kb + vb;
        }

        // ---- 6. the trunk layers
        // xolotl: one Layer per EXECUTION SLOT.  A physical layer's first slot uploads its weights; a repeat (a loop's
        // second pass) copies those device pointers (the allocations are owned centrally, so nothing is freed twice)
        // and gets its own recurrent state, snapshots and KV cache - the per-visit state the reference keeps.
        auto alloc_state = [&](Layer& L) -> bool {
            if (!L.attn) {
                const uint64_t sbytes = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4;
                const uint64_t cbytes = (uint64_t) C * (cfg_.ssm_d_conv - 1) * 4;
                if (!I.alloc(&L.state, sbytes, err, "GDN state") || !I.alloc(&L.conv_state, cbytes, err, "conv state")) return false;
                if (with_mtp || opt.spec_snapshots) {
                    L.st_slots.assign((size_t) draft_max, nullptr);
                    L.cv_slots.assign((size_t) draft_max, nullptr);
                    for (int j = 0; j < draft_max; ++j)
                        if (!I.alloc(&L.st_slots[(size_t) j], sbytes, err, "GDN state snapshot") ||
                            !I.alloc(&L.cv_slots[(size_t) j], cbytes, err, "conv snapshot"))
                            return false;
                }
                return true;
            }
            const uint64_t kb = (uint64_t) HK * (uint64_t) max_context * kcell, vb = (uint64_t) HK * (uint64_t) max_context * vcell;
            if (I.kv_hot < max_context) {   // --kv-resident: VRAM for the first kv_hot cells, host RAM after
                I.spill.emplace_back();
                if (!spill_alloc(I.spill.back(), HK, max_context, kcell, I.kv_hot, err)) { I.spill.pop_back(); return false; }
                L.kc = (uint16_t*) (uintptr_t) I.spill.back().va;
                I.spill.emplace_back();
                if (!spill_alloc(I.spill.back(), HK, max_context, vcell, I.kv_hot, err)) { I.spill.pop_back(); return false; }
                L.vc = (uint16_t*) (uintptr_t) I.spill.back().va;
            } else if (!I.alloc(&L.kc, kb, err, "K cache") || !I.alloc(&L.vc, vb, err, "V cache")) return false;
            kv_bytes_ += kb + vb;
            return true;
        };
        I.layers.assign((size_t) cfg_.n_slot(), Layer{});
        std::vector<int> first_slot((size_t) cfg_.n_layer, -1);
        for (int si = 0; si < cfg_.n_slot(); ++si) {
            const int l = cfg_.phys(si);
            Layer& L = I.layers[(size_t) si];
            if (first_slot[(size_t) l] >= 0) {
                L = I.layers[(size_t) first_slot[(size_t) l]];
                L.state = L.conv_state = nullptr;
                L.st_slots.clear();
                L.cv_slots.clear();
                L.kc = L.vc = nullptr;
                if (!alloc_state(L)) return false;
                continue;
            }
            first_slot[(size_t) l] = si;
            const std::string p = "blk." + std::to_string(l) + ".";
            const std::string at = "layer " + std::to_string(l) + ": ";
            const bool has_gdn = I.find(p + "attn_qkv.weight") != nullptr;
            const bool has_attn = I.find(p + "attn_q.weight") != nullptr;
            if (has_gdn == has_attn) { err = "dense model: " + at + "needs exactly one of attn_qkv.weight / attn_q.weight"; return false; }
            L.attn = has_attn;
            if (cfg_.has_hc()) {
                // The gated residual replaces BOTH layer norms: the mixer's two reads are the equivalent of
                // rms_norm(attn_norm) and rms_norm(post_attention_norm), with the streams mixed in.
                const int HD = cfg_.hc_dim();
                if (!I.upload_floats(I.find(p + "hc_attn_norm.weight"), p + "hc_attn_norm.weight", HD, &L.hc_attn_norm, err) ||
                    !I.upload_floats(I.find(p + "hc_ffn_norm.weight"), p + "hc_ffn_norm.weight", HD, &L.hc_ffn_norm, err) ||
                    !I.upload_bf16(I.find(p + "hc_attn_down.weight"), p + "hc_attn_down.weight", (uint64_t) HD * cfg_.hc_lr, &L.hc_attn_down, err) ||
                    !I.upload_bf16(I.find(p + "hc_attn_up.weight"), p + "hc_attn_up.weight", (uint64_t) HD * cfg_.hc_lr, &L.hc_attn_up, err) ||
                    !I.upload_bf16(I.find(p + "hc_attn_inject.weight"), p + "hc_attn_inject.weight", (uint64_t) HD * cfg_.hc, &L.hc_attn_inject, err) ||
                    !I.upload_bf16(I.find(p + "hc_ffn_down.weight"), p + "hc_ffn_down.weight", (uint64_t) HD * cfg_.hc_lr, &L.hc_ffn_down, err) ||
                    !I.upload_bf16(I.find(p + "hc_ffn_up.weight"), p + "hc_ffn_up.weight", (uint64_t) HD * cfg_.hc_lr, &L.hc_ffn_up, err) ||
                    !I.upload_bf16(I.find(p + "hc_ffn_inject.weight"), p + "hc_ffn_inject.weight", (uint64_t) HD * cfg_.hc, &L.hc_ffn_inject, err))
                    return false;
            } else {
                if (!I.upload_floats(I.find(p + "attn_norm.weight"), p + "attn_norm.weight", E, &L.attn_norm, err)) return false;
                if (!I.upload_floats(I.find_any({"post_attention_norm.weight", "ffn_norm.weight"}, p), p + "post_attention_norm.weight",
                                     E, &L.post_norm, err)) return false;
            }
            if (cfg_.mhc_layer(l)) {   // the two routers, F32 as the reference keeps them
                const uint64_t rows = (uint64_t) cfg_.mhc_rows(), wn = rows * cfg_.mhc_streams * (uint64_t) E;
                if (!I.upload_floats(I.find(p + "mhc_attn.router"), p + "mhc_attn.router", wn, &L.mhc_attn_w, err) ||
                    !I.upload_floats(I.find(p + "mhc_attn.bias"), p + "mhc_attn.bias", rows, &L.mhc_attn_b, err) ||
                    !I.upload_floats(I.find(p + "mhc_ffn.router"), p + "mhc_ffn.router", wn, &L.mhc_ffn_w, err) ||
                    !I.upload_floats(I.find(p + "mhc_ffn.bias"), p + "mhc_ffn.bias", rows, &L.mhc_ffn_b, err))
                    return false;
            }
            if (!I.upload_mat(I.find(p + "ffn_gate.weight"), p + "ffn_gate.weight", E, cfg_.n_ff, L.ffn_gate, total, err) ||
                !I.upload_mat(I.find(p + "ffn_up.weight"), p + "ffn_up.weight", E, cfg_.n_ff, L.ffn_up, total, err) ||
                !I.upload_mat(I.find(p + "ffn_down.weight"), p + "ffn_down.weight", cfg_.n_ff, E, L.ffn_down, total, err))
                return false;
            if (!L.attn) {
                if (!I.upload_mat(I.find(p + "attn_qkv.weight"), p + "attn_qkv.weight", E, C, L.qkv, total, err) ||
                    !I.upload_mat(I.find(p + "attn_gate.weight"), p + "attn_gate.weight", E, V, L.z, total, err) ||
                    !I.upload_mat(I.find(p + "ssm_out.weight"), p + "ssm_out.weight", V, E, L.ssm_out, total, err))
                    return false;
                if (!I.upload_floats(I.find(p + "ssm_conv1d.weight"), p + "ssm_conv1d.weight", (uint64_t) C * cfg_.ssm_d_conv, &L.conv_w, err) ||
                    !I.upload_floats(I.find_any({"ssm_dt.bias", "ssm_dt"}, p), p + "ssm_dt.bias", cfg_.ssm_v_heads, &L.dt, err) ||
                    !I.upload_floats(I.find_any({"ssm_a", "ssm_a.weight"}, p), p + "ssm_a", cfg_.ssm_v_heads, &L.ssm_a, err) ||
                    !I.upload_floats(I.find(p + "ssm_norm.weight"), p + "ssm_norm.weight", cfg_.ssm_state, &L.ssm_norm, err))
                    return false;
                {   // ssm_alpha / ssm_beta: floats in some files, Q8_0 (or another quant) in others - both are served
                    const Found* fa = I.find(p + "ssm_alpha.weight");
                    const Found* fb = I.find(p + "ssm_beta.weight");
                    if (!fa || !fb) { err = "dense model: " + at + "missing ssm_alpha.weight / ssm_beta.weight"; return false; }
                    auto is_float = [](uint32_t t) { return t == kF32 || t == kF16 || t == kBF16; };
                    if (is_float(fa->tensor->type) != is_float(fb->tensor->type)) {
                        err = "dense model: " + at + "ssm_alpha and ssm_beta are stored in different kinds of type";
                        return false;
                    }
                    L.ab_quant = !is_float(fa->tensor->type);
                    if (L.ab_quant) {
                        if (!I.upload_mat(fa, p + "ssm_alpha.weight", E, cfg_.ssm_v_heads, L.alpha_q, total, err) ||
                            !I.upload_mat(fb, p + "ssm_beta.weight", E, cfg_.ssm_v_heads, L.beta_q, total, err))
                            return false;
                    } else if (!I.upload_floats(fa, p + "ssm_alpha.weight", (uint64_t) E * cfg_.ssm_v_heads, &L.alpha_w, err) ||
                               !I.upload_floats(fb, p + "ssm_beta.weight", (uint64_t) E * cfg_.ssm_v_heads, &L.beta_w, err))
                        return false;
                }
            } else {
                if (!I.upload_mat(I.find(p + "attn_q.weight"), p + "attn_q.weight", E, H * 2 * D, L.q, total, err) ||
                    !I.upload_mat(I.find(p + "attn_k.weight"), p + "attn_k.weight", E, HK * D, L.k, total, err) ||
                    !I.upload_mat(I.find(p + "attn_v.weight"), p + "attn_v.weight", E, HK * D, L.v, total, err) ||
                    !I.upload_mat(I.find(p + "attn_output.weight"), p + "attn_output.weight", H * D, E, L.o, total, err))
                    return false;
                if (!I.upload_floats(I.find(p + "attn_q_norm.weight"), p + "attn_q_norm.weight", D, &L.q_norm, err) ||
                    !I.upload_floats(I.find(p + "attn_k_norm.weight"), p + "attn_k_norm.weight", D, &L.k_norm, err))
                    return false;
            }
            if (!alloc_state(L)) return false;
        }

        // ---- 7. the output side
        if (cfg_.has_hc()) {
            // The final mixer replaces output_norm: it collapses the residual stack to the one vector the head takes.
            const int HD = cfg_.hc_dim();
            I.gr_shape = strata::kernels::GrShapes{cfg_.n_embd, cfg_.hc, cfg_.hc_lr};
            if (!I.upload_floats(I.find("output_hc_norm.weight"), "output_hc_norm.weight", HD, &I.out_hc_norm, err) ||
                !I.upload_bf16(I.find("output_hc_down.weight"), "output_hc_down.weight",
                               (uint64_t) HD * cfg_.hc_lr, &I.out_hc_down, err) ||
                !I.upload_bf16(I.find("output_hc_up.weight"), "output_hc_up.weight",
                               (uint64_t) HD * cfg_.hc_lr, &I.out_hc_up, err))
                return false;
        } else if (!I.upload_floats(I.find("output_norm.weight"), "output_norm.weight", E, &I.output_norm, err)) {
            return false;
        }
        const Found* head = I.find("output.weight");
        if (!head) head = tok;                                   // tied embeddings
        if (!I.upload_mat(head, head == tok ? "token_embd.weight (tied head)" : "output.weight", E, cfg_.n_vocab,
                          I.head, total, err))
            return false;
        if (with_mtp && !I.mtp.head.dev) I.mtp.head = I.head;    // the MTP block shares the trunk's head
        if (with_mtp && !opt.draft_vocab.empty() && I.mtp.head.dev != I.head.dev)
            std::fprintf(stderr, "xolotl-dense: --draft-vocab ignored: this MTP block has its own head\n");
        else if (with_mtp && draft_bytes) {
            // Copy the shortlist's rows of the head (rows are whole blocks, contiguous) into one smaller matrix.
            const QMat& src = I.mtp.head;
            const Found* hf = I.find("output.weight") ? I.find("output.weight") : tok;
            const int n = (int) opt.draft_vocab.size(), cap = std::max(0, opt.draft_vocab_extra);
            const uint64_t row = native_mmvq_weight_bytes(src.type, E, 1);
            const uint8_t* base = (const uint8_t*) hf->file->tensor_data(*hf->tensor);
            std::vector<uint8_t> rows((size_t) row * (n + cap));
            for (int i = 0; i < n; ++i) {
                const int32_t id = opt.draft_vocab[i];
                if (id < 0 || id >= cfg_.n_vocab) { err = "dense model: --draft-vocab id " + std::to_string(id) + " is outside the vocabulary"; return false; }
                std::memcpy(rows.data() + (size_t) row * i, base + (size_t) row * id, row);
            }
            void* dev = nullptr;
            if (cudaMalloc(&dev, rows.size()) != cudaSuccess || cudaMemcpy(dev, rows.data(), rows.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dev) cudaFree(dev);
                cudaGetLastError();
                std::fprintf(stderr, "xolotl-dense: --draft-vocab: no VRAM for the %.0f MiB shortlist head, drafts use the full head\n",
                             rows.size() / 1048576.0);
            } else {
                I.allocations.push_back(dev);
                total += rows.size();
                I.draft_head = QMat{dev, src.type, E, n};
                I.draft_head.hr = src.hr;
                I.draft_ids = opt.draft_vocab;
                I.draft_base = n;
                I.draft_cap = cap;
                I.draft_in.assign((size_t) cfg_.n_vocab, 0);
                for (int32_t id : opt.draft_vocab) I.draft_in[(size_t) id] = 1;
                I.draft_src = base;
                I.draft_row = row;
                std::fprintf(stderr, "xolotl-dense: MTP drafts score a %d-token shortlist + up to %d of each prompt's own tokens "
                             "(%.0f MiB; verification keeps all %d)\n", n, cap, rows.size() / 1048576.0, cfg_.n_vocab);
            }
        }
        weight_bytes_ = total;
        host_bytes_ = I.host_bytes;
        if (I.host_tensors)
            std::fprintf(stderr, "xolotl-dense: %d tensors (%.2f GiB of %.2f) live in host memory and are read over PCIe "
                         "on every token - a shorter --context or a smaller quant puts more on the GPU\n",
                         I.host_tensors, I.host_bytes / 1073741824.0, total / 1073741824.0);

        // prism.hadamard: every folded weight must have been uploaded (an MTP-only one may stay unused without --mtp),
        // and the projections that share one quantized input must agree on its transform
        if (I.hadamard()) {
            for (const auto& [name, blk] : I.hd_weights)
                if (!I.hd_used.count(name) && !(name.rfind(mp, 0) == 0 && !with_mtp)) {
                    err = "dense model: prism.hadamard lists " + name + ", which this engine does not read through a transformed matmul";
                    return false;
                }
            for (const Layer& L : I.layers) {
                const bool ok_grp = L.attn ? (L.q.hr == L.k.hr && L.k.hr == L.v.hr) : (L.qkv.hr == L.z.hr && (!L.ab_quant || L.alpha_q.hr == L.beta_q.hr));
                if (!ok_grp || L.ffn_gate.hr != L.ffn_up.hr) { err = "dense model: prism.hadamard folds only part of a projection group"; return false; }
            }
            if (with_mtp && (I.mtp.q.hr != I.mtp.k.hr || I.mtp.k.hr != I.mtp.v.hr || I.mtp.ffn_gate.hr != I.mtp.ffn_up.hr)) {
                err = "dense model: prism.hadamard folds only part of the MTP block's projection group";
                return false;
            }
        }

        if (I.loop_file) {
            try {
                const int E = cfg_.n_embd, VH = cfg_.ssm_v_heads, NCORE = I.loop_ce - I.loop_cs;
                I.lp_E = E;
                I.loop_R = (int) I.loop_find("loop.ws.entry_b")->shape[0];   // numpy [E, R] -> ne {R, E}
                I.ws_norm_s = I.loop_tensor("loop.ws.norm_s", E);
                I.ws_norm_a = I.loop_tensor("loop.ws.norm_a", E);
                I.ws_ea = I.loop_tensor("loop.ws.entry_a", (uint64_t) I.loop_R * 2 * E);
                I.ws_eb = I.loop_tensor("loop.ws.entry_b", (uint64_t) E * I.loop_R);
                I.ws_tg.assign((size_t) I.loop_T, nullptr);
                I.ws_gm.assign((size_t) I.loop_T, nullptr);
                for (int p = 1; p < I.loop_T; ++p) {
                    I.ws_tg[(size_t) p] = I.loop_tensor("loop.ws.p" + std::to_string(p) + ".tg", E);
                    I.ws_gm[(size_t) p] = I.loop_tensor("loop.ws.p" + std::to_string(p) + ".gm", E);
                }
                I.loop_mix.resize((size_t) NCORE);
                for (int i = 0; i < NCORE; ++i) {
                    auto& m = I.loop_mix[(size_t) i];
                    const std::string mp = "loop.mix." + std::to_string(i) + ".";
                    m.norm = I.loop_tensor(mp + "norm", E);
                    m.a = I.loop_tensor(mp + "mix_a", (uint64_t) I.loop_R * E);
                    m.b = I.loop_tensor(mp + "mix_b", (uint64_t) E * I.loop_R);
                    m.g.assign((size_t) I.loop_T, nullptr);
                    m.dk.assign((size_t) I.loop_T, nullptr);
                    for (int p = 1; p < I.loop_T; ++p) {
                        m.g[(size_t) p] = I.loop_tensor(mp + "p" + std::to_string(p) + ".g", E);
                        m.dk[(size_t) p] = I.loop_tensor(mp + "p" + std::to_string(p) + ".dk", E);
                    }
                }
                I.loop_slots.assign((size_t) cfg_.n_slot(), Impl::LoopSlot{});
                std::vector<int> seen((size_t) cfg_.n_layer, 0);
                size_t attached = 0;
                for (int si = 0; si < cfg_.n_slot(); ++si) {
                    const int l = cfg_.phys(si);
                    const int occ = seen[(size_t) l]++;
                    Layer& L = I.layers[(size_t) si];
                    std::string tag;
                    if (l >= I.loop_cs && l < I.loop_ce) {
                        I.loop_slots[(size_t) si] = {occ, l - I.loop_cs};
                        if (occ == 0) continue;                       // pass 0 = the stock model
                        tag = "p" + std::to_string(occ);
                    } else if (l >= I.loop_ce) tag = "coda";
                    else continue;
                    const std::string p = "blk." + std::to_string(l) + ".";
                    if (!I.loop_find(p + "ffn_up.weight.lora_a")) continue;   // coda layers past the adapted ones
                    const bool has_coda = !I.loop_find(p + "ffn_up.weight." + tag + ".lora_b") ? false : true;
                    if (!has_coda) throw std::runtime_error("looped: no " + p + "ffn_up.weight." + tag + ".lora_b");
                    I.loop_attach(L.ffn_up, p + "ffn_up.weight", tag);
                    I.loop_attach(L.ffn_down, p + "ffn_down.weight", tag);
                    if (L.attn) {
                        I.loop_attach(L.q, p + "attn_q.weight", tag);
                        I.loop_attach(L.k, p + "attn_k.weight", tag);
                        I.loop_attach(L.v, p + "attn_v.weight", tag);
                        I.loop_attach(L.o, p + "attn_output.weight", tag);
                    } else {
                        I.loop_attach(L.qkv, p + "attn_qkv.weight", tag);
                        I.loop_attach(L.ssm_out, p + "ssm_out.weight", tag);
                        if (L.ab_quant) throw std::runtime_error("looped: quantized ssm_alpha/ssm_beta are not wired");
                        L.alpha_w = I.loop_fold(L.alpha_w, VH, E, p + "ssm_alpha.weight", tag);
                        L.beta_w = I.loop_fold(L.beta_w, VH, E, p + "ssm_beta.weight", tag);
                    }
                    ++attached;
                }
                I.loop_ensure(NC, I.stream);
                std::fprintf(stderr, "xolotl-dense: looped: %d executions, adapter on %zu layer executions, %zu LoRA sites, rank %d\n",
                             cfg_.n_slot(), attached, I.loop_loras.size(), I.loop_R);
            } catch (const std::exception& e) {
                err = std::string("dense model: ") + e.what();
                return false;
            }
        }

        for (const auto& ad : I.adapters) {
            size_t sites = 0;
            for (const auto& t : ad.file->tensors()) {
                if (!t.name.ends_with(".lora_a")) continue;
                const std::string w = t.name.substr(0, t.name.size() - 7);
                if (!ad.used.count(w) && !(w.rfind(mp, 0) == 0 && !with_mtp)) {
                    err = "dense model: the LoRA " + ad.path + " adapts " + w + ", which this engine does not load as a projection";
                    return false;
                }
                ++sites;
            }
            std::fprintf(stderr, "xolotl-dense: LoRA on %zu projections (%zu in the adapter %s)\n", ad.used.size(), sites,
                         ad.path.c_str());
        }
        if (I.adapters.size() > 1)
            std::fprintf(stderr, "xolotl-dense: %zu LoRA adapters stacked, %zu projections adapted\n", I.adapters.size(),
                         I.lora_used.size());

        // ---- 8. activations and scratch (NC columns each)
        const int max_in = std::max({2 * E, cfg_.n_ff, V, H * D});
        if (I.hadamard() && !I.alloc(&I.hbuf, (uint64_t) NC * max_in * 4, err, "hadamard scratch")) return false;
        const uint64_t f = 4, K = NC;
        bool ok = I.alloc(&I.q8_1, native_q8_1_bytes(max_in, NC), err, "q8_1 scratch") &&
                  I.alloc(&I.q8_il, native_q8_1_il_bytes(max_in, NC), err, "q8_1 interleaved scratch") &&
                  I.alloc(&I.x, K * E * f, err, "x") && I.alloc(&I.xn, K * E * f, err, "xn") &&
                  I.alloc(&I.mix, K * E * f, err, "mix") && I.alloc(&I.qkv, K * C * f, err, "qkv") &&
                  I.alloc(&I.h, K * C * f, err, "h") &&
                  I.alloc(&I.alpha, K * cfg_.ssm_v_heads * f, err, "alpha") && I.alloc(&I.beta, K * cfg_.ssm_v_heads * f, err, "beta") &&
                  I.alloc(&I.gate, K * cfg_.ssm_v_heads * f, err, "gate") &&
                  I.alloc(&I.z, K * V * f, err, "z") && I.alloc(&I.y, K * V * f, err, "y") &&
                  I.alloc(&I.q_full, K * H * 2 * D * f, err, "q_full") && I.alloc(&I.qcur, K * H * D * f, err, "qcur") &&
                  I.alloc(&I.kcur, K * HK * D * f, err, "kcur") && I.alloc(&I.vcur, K * HK * D * f, err, "vcur") &&
                  I.alloc(&I.attn, K * H * D * f, err, "attn") && I.alloc(&I.attn32, K * H * D * f, err, "attn32") &&
                  I.alloc(&I.ffn_g, K * cfg_.n_ff * f, err, "ffn_g") && I.alloc(&I.ffn_u, K * cfg_.n_ff * f, err, "ffn_u") &&
                  I.alloc(&I.ffn_h, K * cfg_.n_ff * f, err, "ffn_h") && I.alloc(&I.logits, K * cfg_.n_vocab * f, err, "logits") &&
                  I.alloc(&I.attn_scratch, (uint64_t) NC * dense_attn_scratch_bytes(H, D, (int) max_context), err, "attention scratch") &&
                  // one position per row of a full NC-column pass: the attention's RoPE is batched over the columns
                  I.alloc(&I.pos_dev, K * (uint64_t) std::max(H, HK) * 4, err, "positions") &&
                  I.alloc(&I.hid, K * E * f, err, "hidden") && I.alloc(&I.h_last, (uint64_t) E * f, err, "last hidden") &&
                  I.alloc(&I.d_tok, 16, err, "sampler output") && I.alloc(&I.d_prob, 16, err, "draft probability");
        if (ok && cfg_.has_hc()) {
            // The residual stack and gr_read's explicit scratch, NC columns each (gr_read_multi writes these
            // per token; the single-token path carves the same numbers out of gr_ws_mem).
            const uint64_t HD = (uint64_t) cfg_.hc_dim();
            ok = I.alloc(&I.R, K * HD * f, err, "residual stack") &&
                 I.alloc(&I.hc_xn, K * HD * f, err, "hyper-connection streams") &&
                 I.alloc(&I.hc_gated, K * HD * f, err, "hyper-connection gate") &&
                 I.alloc(&I.hc_lo, K * (uint64_t) cfg_.hc_lr * f, err, "hyper-connection bottleneck") &&
                 I.alloc(&I.hc_inject, K * (uint64_t) cfg_.hc * f, err, "hyper-connection injection") &&
                 I.alloc(&I.gr_ws_mem, strata::kernels::gr_workspace_bytes(I.gr_shape), err, "gr_read workspace");
            if (ok) {
                strata::kernels::gr_workspace_init(I.gr_shape, I.gr_ws_mem, I.gr_ws);
                std::fprintf(stderr, "xolotl-dense: hyper-connections: %d streams of %d, rank %d\n", cfg_.hc, cfg_.n_embd,
                             cfg_.hc_lr);
            }
        }
        if (ok && cfg_.has_mhc()) {
            const uint64_t S = (uint64_t) cfg_.mhc_streams;
            ok = I.alloc(&I.mhc_R, K * S * E * f, err, "mHC streams") && I.alloc(&I.mhc_br, K * E * f, err, "mHC branch") &&
                 I.alloc(&I.mhc_cf, K * (2 * S + S * S) * f, err, "mHC coefficients");
        }
        if (ok && with_mtp)
            ok = I.alloc(&I.m_e, K * E * f, err, "MTP embeddings") && I.alloc(&I.hin, K * E * f, err, "MTP hidden input") &&
                 I.alloc(&I.cat, K * 2 * E * f, err, "MTP concat") && I.alloc(&I.mtp_logits, (uint64_t) cfg_.n_vocab * f, err, "MTP logits") &&
                 I.alloc(&I.mtp_h, (uint64_t) E * f, err, "MTP output hidden");
        if (ok && !opt.taps.empty() && cfg_.has_hc()) {
            // A tap is one n_embd vector per layer; a hyper-connection layer holds hc of them.  The drafter would
            // have to be trained on the stack, so refuse rather than feed it a shape it was not built for.
            err = "dense model: drafter taps (--dflash2) are not wired for a hyper-connection model";
            return false;
        }
        if (ok && !opt.taps.empty()) {
            I.tap_slot.assign((size_t) cfg_.n_layer, -1);
            for (size_t t = 0; t < opt.taps.size(); ++t) {
                const int l = opt.taps[t];
                if (l < 0 || l >= cfg_.n_layer || I.tap_slot[(size_t) l] >= 0) {
                    err = "dense model: tap layer " + std::to_string(l) + " is outside the model's " + std::to_string(cfg_.n_layer) +
                          " layers or repeated";
                    return false;
                }
                I.tap_slot[(size_t) l] = (int) t;
            }
            I.n_taps = (int) opt.taps.size();
            const uint64_t row = (uint64_t) I.n_taps * E * f;
            ok = I.alloc(&I.taps_run, (uint64_t) NC * row, err, "drafter taps") &&
                 I.alloc(&I.taps_ring, (uint64_t) DenseModel::kTapRing * row, err, "drafter tap ring");
        }
        if (!ok) return false;

        native_gdn_set_enabled(true);
        has_mtp_ = with_mtp;
        draft_max_ = (with_mtp || opt.spec_snapshots) ? draft_max : 0;
        reset();
        std::string serr;
        if (!sync(serr)) { err = serr; return false; }
        return true;
    } catch (const std::exception& e) {
        err = std::string("dense model: ") + e.what();
        return false;
    }
}

void DenseModel::reset() {
    Impl& I = *impl_;
    const uint64_t sbytes = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4;
    const uint64_t cbytes = (uint64_t) cfg_.conv_channels() * (cfg_.ssm_d_conv - 1) * 4;
    for (Layer& L : I.layers) {
        if (L.state) cudaMemsetAsync(L.state, 0, sbytes, I.stream);
        if (L.conv_state) cudaMemsetAsync(L.conv_state, 0, cbytes, I.stream);
    }
    if (I.h_last) cudaMemsetAsync(I.h_last, 0, (size_t) cfg_.n_embd * 4, I.stream);
    pos_ = 0;
    snap_valid_ = false;
}

bool DenseModel::sync(std::string& err) {
    const cudaError_t s = cudaStreamSynchronize(impl_->stream);
    if (s != cudaSuccess) { err = std::string("dense model: ") + cudaGetErrorString(s); return false; }
    return true;
}
int64_t DenseModel::ckpt_pos(int slot) const { return slot >= 0 && slot < ckpt_n_ ? impl_->ckpt[(size_t) slot].pos : -1; }
void DenseModel::ckpt_drop(int slot) { if (slot >= 0 && slot < ckpt_n_) impl_->ckpt[(size_t) slot].pos = -1; }

bool DenseModel::ckpt_init(int slots, std::string& err) {
    Impl& I = *impl_;
    for (auto& c : I.ckpt) if (c.host) cudaFreeHost(c.host);
    I.ckpt.clear();
    ckpt_n_ = 0;
    if (slots <= 0) return true;
    const uint64_t sb = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4;
    const uint64_t cb = (uint64_t) cfg_.conv_channels() * (cfg_.ssm_d_conv - 1) * 4;
    uint64_t n_gdn = 0;
    for (const Layer& L : I.layers) if (!L.attn) ++n_gdn;
    I.ckpt_bytes = n_gdn * (sb + cb) + (uint64_t) cfg_.n_embd * 4;
    I.ckpt.resize((size_t) slots);
    for (int k = 0; k < slots; ++k) {
        void* p = nullptr;
        const cudaError_t s = cudaHostAlloc(&p, I.ckpt_bytes, cudaHostAllocDefault);
        if (s != cudaSuccess) {
            cudaGetLastError();
            err = "dense model: cannot pin " + std::to_string(I.ckpt_bytes >> 20) + " MiB for checkpoint " +
                  std::to_string(k + 1) + ": " + cudaGetErrorString(s);
            for (auto& c : I.ckpt) if (c.host) cudaFreeHost(c.host);
            I.ckpt.clear();
            return false;
        }
        I.ckpt[(size_t) k].host = (uint8_t*) p;
    }
    ckpt_n_ = slots;
    return true;
}

bool DenseModel::ckpt_save(int slot, std::string& err) {
    Impl& I = *impl_;
    if (slot < 0 || slot >= ckpt_n_) { err = "dense model: no such checkpoint slot"; return false; }
    const uint64_t sb = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4;
    const uint64_t cb = (uint64_t) cfg_.conv_channels() * (cfg_.ssm_d_conv - 1) * 4;
    uint8_t* at = I.ckpt[(size_t) slot].host;
    for (const Layer& L : I.layers) {
        if (L.attn) continue;
        cudaMemcpyAsync(at, L.state, sb, cudaMemcpyDeviceToHost, I.stream); at += sb;
        cudaMemcpyAsync(at, L.conv_state, cb, cudaMemcpyDeviceToHost, I.stream); at += cb;
    }
    cudaMemcpyAsync(at, I.h_last, (size_t) cfg_.n_embd * 4, cudaMemcpyDeviceToHost, I.stream);
    const cudaError_t s = cudaGetLastError();
    if (s != cudaSuccess) { err = std::string("dense model: checkpoint save: ") + cudaGetErrorString(s); return false; }
    I.ckpt[(size_t) slot].pos = pos_;
    return true;
}

bool DenseModel::ckpt_restore(int slot, std::string& err) {
    Impl& I = *impl_;
    if (slot < 0 || slot >= ckpt_n_ || I.ckpt[(size_t) slot].pos < 0) { err = "dense model: that checkpoint is empty"; return false; }
    const uint64_t sb = (uint64_t) cfg_.ssm_state * cfg_.ssm_v_heads * cfg_.ssm_state * 4;
    const uint64_t cb = (uint64_t) cfg_.conv_channels() * (cfg_.ssm_d_conv - 1) * 4;
    const uint8_t* at = I.ckpt[(size_t) slot].host;
    for (Layer& L : I.layers) {
        if (L.attn) continue;
        cudaMemcpyAsync(L.state, at, sb, cudaMemcpyHostToDevice, I.stream); at += sb;
        cudaMemcpyAsync(L.conv_state, at, cb, cudaMemcpyHostToDevice, I.stream); at += cb;
    }
    cudaMemcpyAsync(I.h_last, at, (size_t) cfg_.n_embd * 4, cudaMemcpyHostToDevice, I.stream);
    const cudaError_t s = cudaGetLastError();
    if (s != cudaSuccess) { err = std::string("dense model: checkpoint restore: ") + cudaGetErrorString(s); return false; }
    pos_ = I.ckpt[(size_t) slot].pos;
    snap_valid_ = false;
    return true;
}
void DenseModel::set_last_hidden(int col) {
    cudaMemcpyAsync(impl_->h_last, impl_->hid + (size_t) col * cfg_.n_embd, (size_t) cfg_.n_embd * 4,
                    cudaMemcpyDeviceToDevice, impl_->stream);
}

bool DenseModel::rollback(int keep_col, std::string& err) {
    if (!snap_valid_) { err = "dense model: rollback without a snapshot"; return false; }
    if (keep_col < 0 || keep_col >= snap_cols_ - 1) { err = "dense model: rollback column outside the snapshots"; return false; }
    for (Layer& L : impl_->layers) {
        if (L.attn) continue;
        std::swap(L.state, L.st_slots[(size_t) keep_col]);
        std::swap(L.conv_state, L.cv_slots[(size_t) keep_col]);
    }
    pos_ = snap_pos0_ + keep_col + 1;
    snap_valid_ = false;
    return true;
}

bool DenseModel::run(const int32_t* tokens, int n, Logits lg, bool keep_hidden, bool snapshot, std::string& err) {
    Impl& I = *impl_;
    if (n < 1 || n > NC) { err = "dense model: run() takes 1 to " + std::to_string(NC) + " tokens"; return false; }
    if (pos_ + n > max_context_) { err = "dense model: the context is full"; return false; }
    if (snapshot && (draft_max_ == 0 || n - 1 > draft_max_)) { err = "dense model: bad snapshot request (more columns than --draft-max + 1, or no drafter)"; return false; }
    void* s = I.stream;
    const int E = cfg_.n_embd;
    const int64_t pos0 = pos_;
    const bool dbg = I.dbg_from >= 0 && pos0 < I.dbg_to && pos0 + n > I.dbg_from;
    try {
        if (I.prof.enabled) I.prof.begin(s);
        if (!I.upload_embeddings(I.embd, tokens, n, E, cfg_.n_vocab, I.x, err, nullptr, pos0)) { I.prof.on = false; return false; }
        if (dbg) trace_vec("embed", pos0, -1, "", I.x, n * E, s);
        // A hyper-connection model starts as the embedding broadcast to every stream (the reference's own initial
        // condition); a plain one keeps the single vector in `x`.
        if (cfg_.has_hc()) strata::kernels::broadcast_streams(I.x, I.R, E, cfg_.hc, n, s);

        const int MS = cfg_.mhc_streams;
        for (int l = 0; l < cfg_.n_slot(); ++l) {     // l: the execution slot (= the layer on a plain file)
            Layer& L = I.layers[(size_t) l];
            const int pl = cfg_.phys(l);
            const bool mhc = L.mhc_attn_w != nullptr;
            if (I.loop_T) I.loop_pre(l, I.x, n, s);
            if (mhc) {
                // the reference's MHCDecoderLayer: the first layer of the block expands x into the streams, the router
                // reads one branch out of them, the layer's own norm and mixer run on it, and the write mixes the
                // streams and adds the mixer's output with the post weights
                PScope ps_mhc(&I.prof, Prof::MHC, s);
                if (pl == cfg_.mhc_start) dense_mhc_enter(I.x, I.mhc_R, MS, E, n, s);
                dense_mhc_read(I.mhc_R, L.mhc_attn_w, L.mhc_attn_b, MS, E, cfg_.mhc_iters, cfg_.mhc_fixed_identity,
                               cfg_.mhc_pre_scale, I.mhc_br, I.mhc_cf, n, s);
                dense_rms_norm(I.mhc_br, L.attn_norm, I.xn, n, E, cfg_.rms_eps, s);
            } else if (cfg_.has_hc()) I.hc_read(L, /*attn_mixer=*/true, cfg_.rms_eps, n, s);   // -> xn (the mixer's input)
            else dense_rms_norm(I.x, L.attn_norm, I.xn, n, E, cfg_.rms_eps, s);
            if (!L.attn) I.gdn_block(cfg_, L, n, snapshot, s);
            else I.attn_block(cfg_, L.q, L.k, L.v, L.o, L.q_norm, L.k_norm, L.kc, L.vc, n, (int) pos0, s);
            if (mhc) {
                {
                    PScope ps_mhc(&I.prof, Prof::MHC, s);
                    dense_mhc_write(I.mhc_R, I.mhc_cf, I.mix, MS, E, n, s);
                    dense_mhc_read(I.mhc_R, L.mhc_ffn_w, L.mhc_ffn_b, MS, E, cfg_.mhc_iters, cfg_.mhc_fixed_identity,
                                   cfg_.mhc_pre_scale, I.mhc_br, I.mhc_cf, n, s);
                    dense_rms_norm(I.mhc_br, L.post_norm, I.xn, n, E, cfg_.rms_eps, s);
                }
                I.ffn_matmul(cfg_, L.ffn_gate, L.ffn_up, L.ffn_down, n, s);            // -> mix
                {
                    PScope ps_mhc(&I.prof, Prof::MHC, s);
                    dense_mhc_write(I.mhc_R, I.mhc_cf, I.mix, MS, E, n, s);
                    if (pl == cfg_.mhc_end - 1) dense_mhc_leave(I.mhc_R, I.x, MS, E, n, s);
                }
            } else if (cfg_.has_hc()) {
                strata::kernels::gr_write_multi(I.R, I.mix, I.hc_inject, I.gr_shape, I.R, n, s);
                I.hc_read(L, /*attn_mixer=*/false, cfg_.rms_eps, n, s);                // -> xn again
                I.ffn_matmul(cfg_, L.ffn_gate, L.ffn_up, L.ffn_down, n, s);            // -> mix
                strata::kernels::gr_write_multi(I.R, I.mix, I.hc_inject, I.gr_shape, I.R, n, s);
            } else {
                add_inplace(I.x, I.mix, (int64_t) n * E, s);
                I.ffn_block(cfg_, L.ffn_gate, L.ffn_up, L.ffn_down, L.post_norm, n, s);
            }
            if (I.n_taps && I.tap_slot[(size_t) l] >= 0)   // this layer's output rows for the drafter
                cudaMemcpy2DAsync(I.taps_run + (size_t) I.tap_slot[(size_t) l] * E, (size_t) I.n_taps * E * 4, I.x, (size_t) E * 4,
                                  (size_t) E * 4, (size_t) n, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
            if (I.loop_T) I.loop_post(l, I.x, n, s);
            if (dbg) trace_vec("x", pos0, l, L.attn ? "attn" : "gdn", I.x, n * E, s);
        }
        pos_ += n;
        snap_valid_ = snapshot && n > 1;
        snap_pos0_ = pos0;
        snap_cols_ = n;

        if (lg != Logits::None || keep_hidden) {
            if (cfg_.has_hc()) {
                // The final mixer collapses the stack to the one vector the head takes (no output_norm: the
                // mixer's own norm plays that role, exactly as lm_head_mix does on the MoE path).
                strata::kernels::gr_read_multi(I.R, I.out_hc_norm, I.out_hc_down, I.out_hc_up, nullptr, cfg_.rms_eps,
                                               I.gr_shape, I.gr_ws, I.hc_xn, I.hc_lo, I.hc_gated, I.hid, nullptr, n, s);
            } else {
                dense_rms_norm(I.x, I.output_norm, I.hid, n, E, cfg_.rms_eps, s);     // h_nextn: the post-norm hidden
            }
            if (lg == Logits::Last) {
                I.quantize(I.hid + (size_t) (n - 1) * E, E, 1, s, I.head.hr);
                I.gemv(I.head, I.logits, 1, s);
            } else if (lg == Logits::All) {
                I.quantize(I.hid, E, n, s, I.head.hr);
                I.gemv(I.head, I.logits, n, s);
            }
            if (dbg && lg != Logits::None) trace_logits(pos0 + n - 1, I.logits, cfg_.n_vocab, s);
        }
        if (I.prof.on) I.prof.finish(s, n);
        return true;
    } catch (const std::exception& e) {
        I.prof.on = false;
        err = std::string("dense model: ") + e.what();
        return false;
    }
}

// ============================================================================ batched prompt processing
//
// run() serves at most kMaxCols columns, so a prompt reads every weight once per eight tokens.  prefill() walks the
// prompt in chunks of prefill_chunk() tokens instead: the projections go through MMQ (the weights stay in their GGUF
// blocks, the activations are rounded to q8_1, the products run on int8 tensor cores) and the order-dependent steps
// walk the chunk's tokens inside one launch.  The recurrent state, the KV cache and the position advance exactly as
// they do through run(), so the logits match.
bool DenseModel::prefill_ready() const { return pf_ready_; }
int64_t DenseModel::prefill_chunk() const { return pf_chunk_; }

bool DenseModel::prefill_setup(int64_t chunk, std::string& err) {
    pf_ready_ = false;
    pf_chunk_ = 0;
    if (cfg_.has_mhc()) {
        // xolotl: the chunked path runs the mHC block (same kernels as run(), T columns at a time).
        // STRATA_DENSE_MHC_PREFILL=0 = the old behaviour: run() serves the prompt, NC tokens per call.
        const char* ev = std::getenv("STRATA_DENSE_MHC_PREFILL");
        if (ev && ev[0] == '0') {
            err = "dense model: mHC prefill switched off (STRATA_DENSE_MHC_PREFILL=0); the prompt is fed NC tokens per call";
            return false;
        }
    }
    if (Impl::act_f32_on()) {
        err = "dense model: STRATA_DENSE_ACT_F32=1 keeps FP32 activations, which the MMQ prefill does not; the prompt is fed NC tokens per call";
        return false;
    }
    if (cfg_.has_hc()) {
        // The chunked path runs rms_norm over a single vector; a hyper-connection file mixes hc streams first.
        // run() serves the prompt instead - correct, NC tokens per call, and nothing else changes.
        err = "dense model: hyper-connections are served on the run() path; the prompt is fed NC tokens per call";
        return false;
    }
#ifdef STRATA_DENSE_MMQ
    Impl& I = *impl_;
    if (chunk <= 0) chunk = kPrefillDefaultCols;
    chunk = std::max<int64_t>(NC, std::min<int64_t>(chunk, kPrefillMaxCols));
    const int E = cfg_.n_embd, C = cfg_.conv_channels(), V = cfg_.value_dim();
    const int H = cfg_.n_head, HK = cfg_.n_head_kv, D = cfg_.head_dim;

    // Every projection the prompt path runs has to be a type MMQ covers; if one is not, the caller feeds the prompt
    // through run() and loses nothing.
    auto mat_ok = [&](const QMat& w, const char* what) {
        if (w.dev && !strata::prefill::mmq::supported(w.type == 143 ? 42 : w.type)) {   // PTQ1_0: via Q2_0
            err = std::string("dense model: prefill cannot multiply ") + what + " of GGUF type " +
                  std::to_string(w.type) + "; feed the prompt with run() instead";
            return false;
        }
        return true;
    };
    for (size_t l = 0; l < I.layers.size(); ++l) {
        const Layer& L = I.layers[l];
        const std::string p = "layer " + std::to_string(l);
        if (!L.attn) {
            if (!mat_ok(L.qkv, (p + " attn_qkv").c_str()) || !mat_ok(L.z, (p + " attn_gate").c_str()) ||
                !mat_ok(L.ssm_out, (p + " ssm_out").c_str()))
                return false;
            if (L.ab_quant && (!mat_ok(L.alpha_q, (p + " ssm_alpha").c_str()) ||
                               !mat_ok(L.beta_q, (p + " ssm_beta").c_str())))
                return false;
        } else if (!mat_ok(L.q, (p + " attn_q").c_str()) || !mat_ok(L.k, (p + " attn_k").c_str()) ||
                   !mat_ok(L.v, (p + " attn_v").c_str()) || !mat_ok(L.o, (p + " attn_output").c_str()))
            return false;
        if (!mat_ok(L.ffn_gate, (p + " ffn_gate").c_str()) || !mat_ok(L.ffn_up, (p + " ffn_up").c_str()) ||
            !mat_ok(L.ffn_down, (p + " ffn_down").c_str()))
            return false;
    }

    // Size the scratch for one chunk.  A bigger chunk reads every weight fewer times, so the caller halves the
    // chunk when the scratch does not fit rather than switching the path off: even 64 tokens at a time is many
    // times faster than run().
    auto size_scratch = [&](int64_t t) -> bool {
    I.pf.reset(new Impl::Pf);
    Impl::Pf& P = *I.pf;
    P.T = t;
    const uint64_t f = 4, T = (uint64_t) t;
    const int max_in = std::max({E, V, cfg_.n_ff, H * D});
    auto pf_alloc = [&](void** out, uint64_t bytes, const char* what) {
        void* p = nullptr;
        const cudaError_t s = cudaMalloc(&p, bytes ? bytes : 16);
        if (s != cudaSuccess) {
            err = std::string("dense model: cannot allocate the prefill scratch ") + what + " (" +
                  std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(s);
            return false;
        }
        P.allocs.push_back(p);
        *out = p;
        return true;
    };
    bool ok = pf_alloc((void**) &P.x, T * E * f, "x") && pf_alloc((void**) &P.xn, T * E * f, "xn") &&
              pf_alloc((void**) &P.mix, T * E * f, "mix") && pf_alloc((void**) &P.qkv, T * C * f, "qkv") &&
              pf_alloc((void**) &P.h, T * C * f, "h") && pf_alloc((void**) &P.alpha, T * cfg_.ssm_v_heads * f, "alpha") &&
              pf_alloc((void**) &P.beta, T * cfg_.ssm_v_heads * f, "beta") &&
              pf_alloc((void**) &P.gate, T * cfg_.ssm_v_heads * f, "gate") && pf_alloc((void**) &P.z, T * V * f, "z") &&
              pf_alloc((void**) &P.y, T * V * f, "y") && pf_alloc((void**) &P.q_full, T * H * 2 * D * f, "q_full") &&
              pf_alloc((void**) &P.qcur, T * H * D * f, "qcur") && pf_alloc((void**) &P.kcur, T * HK * D * f, "kcur") &&
              pf_alloc((void**) &P.vcur, T * HK * D * f, "vcur") && pf_alloc((void**) &P.attn, T * H * D * f, "attn") &&
              pf_alloc((void**) &P.attn32, T * H * D * f, "attn32") &&
              pf_alloc((void**) &P.ffn_g, T * cfg_.n_ff * f, "ffn_g") &&
              pf_alloc((void**) &P.ffn_u, T * cfg_.n_ff * f, "ffn_u") &&
              pf_alloc((void**) &P.ffn_h, T * cfg_.n_ff * f, "ffn_h") &&
              (!I.hadamard() || pf_alloc((void**) &P.hbuf, T * max_in * f, "hadamard scratch")) &&
              (I.ptq1_q2_bytes == 0 || pf_alloc(&P.q2, I.ptq1_q2_bytes, "PTQ1_0 -> Q2_0 matrix")) &&
              pf_alloc((void**) &P.xq, strata::prefill::mmq::q8_bytes(t, max_in), "q8_1") &&
              pf_alloc((void**) &P.ids, T * 4, "row ids") && pf_alloc((void**) &P.bounds, 2 * 4, "group bounds") &&
              pf_alloc((void**) &P.pos_dev, T * (uint64_t) std::max(H, HK) * 4, "positions");
    if (ok && cfg_.has_mhc()) {
        const uint64_t S = (uint64_t) cfg_.mhc_streams;
        ok = pf_alloc((void**) &P.mhc_R, T * S * E * f, "mHC streams") && pf_alloc((void**) &P.mhc_br, T * E * f, "mHC branch") &&
             pf_alloc((void**) &P.mhc_cf, T * (2 * S + S * S) * f, "mHC coefficients");
    }
    if (ok) {
        cudaError_t s = cudaHostAlloc((void**) &P.stage, T * E * 4, cudaHostAllocDefault);
        if (s != cudaSuccess)
            err = std::string("dense model: cannot pin the prefill embedding stage: ") + cudaGetErrorString(s);
        else s = cudaHostAlloc((void**) &P.bounds_host, Impl::Pf::kBoundsSlots * 2 * sizeof(int32_t),
                               cudaHostAllocDefault);
        if (s != cudaSuccess)
            err = std::string("dense model: cannot pin the prefill group bounds: ") + cudaGetErrorString(s);
        ok = s == cudaSuccess;
    }
    if (ok) {
        // row ids 0..t-1 by a plain copy: mmq::iota() goes through ck(), which exit()s on a launch error, so a card
        // filled to the last MiB killed the engine here instead of halving the chunk (DFlash2 at 200K, 14 Nov)
        std::vector<int32_t> ids((size_t) t);
        for (int64_t k = 0; k < t; ++k) ids[(size_t) k] = (int32_t) k;
        const cudaError_t si = cudaMemcpy(P.ids, ids.data(), (size_t) t * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (si != cudaSuccess) {
            cudaGetLastError();
            err = std::string("dense model: prefill row ids: ") + cudaGetErrorString(si);
            ok = false;
        }
    }
    if (ok) {
        for (int k = 0; k < Impl::Pf::kBoundsSlots; ++k) {
            P.bounds_host[2 * k] = 0;
            P.bounds_host[2 * k + 1] = (int32_t) t;
        }
        const cudaError_t s = cudaMemcpyAsync(P.bounds, P.bounds_host, 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                                              I.stream);
        if (s != cudaSuccess) err = std::string("dense model: prefill tables: ") + cudaGetErrorString(s);
        ok = s == cudaSuccess;
    }
    if (!ok) I.pf.reset();   // pf_alloc already named the buffer that did not fit
    return ok;
    };
    for (;;) {
        if (size_scratch(chunk)) break;
        if (chunk <= NC) return false;
        std::fprintf(stderr, "xolotl-dense: the prefill scratch for %lld tokens does not fit; trying %lld\n",
                     (long long) chunk, (long long) (chunk / 2));
        chunk /= 2;
    }
    pf_chunk_ = chunk;
    pf_ready_ = true;
    std::fprintf(stderr, "xolotl-dense: prompt prefill through MMQ, %lld tokens at a time\n", (long long) chunk);
    return true;
#else
    (void) chunk;
    err = "dense model: this build has no MMQ, so prefill() is unavailable; feed the prompt with run()";
    return false;
#endif
}

bool DenseModel::wsp_set(const int8_t* cat, int64_t n, std::string& err) {
    Impl& I = *impl_;
    const int E = cfg_.n_embd, S = cfg_.n_slot(), F = cfg_.n_ff;
    if (!I.wsp_res_think) {
        const size_t bytes[4] = {(size_t) S * E * 4, (size_t) S * E * 4, (size_t) S * F * 4, (size_t) S * 4};
        float** dst[4] = {&I.wsp_res_think, &I.wsp_res_pre, &I.wsp_ffn_in, &I.wsp_ffn_norm};
        for (int k = 0; k < 4; ++k) {
            if (cudaMalloc(dst[k], bytes[k]) != cudaSuccess) { err = "wsp: no VRAM for the accumulators"; return false; }
            cudaMemset(*dst[k], 0, bytes[k]);
        }
    }
    if (n > I.wsp_cap) {
        if (I.wsp_think) { cudaFree(I.wsp_think); cudaFree(I.wsp_pre); }
        if (cudaMalloc(&I.wsp_think, n * 4) != cudaSuccess || cudaMalloc(&I.wsp_pre, n * 4) != cudaSuccess) { err = "wsp: no VRAM for the masks"; return false; }
        I.wsp_cap = n;
    }
    std::vector<float> th((size_t) n), pr((size_t) n);
    for (int64_t k = 0; k < n; ++k) {
        th[(size_t) k] = cat[k] >= 1 ? 1.0f : 0.0f;
        pr[(size_t) k] = cat[k] == 2 ? 1.0f : 0.0f;
        I.wsp_n_think += th[(size_t) k];
        I.wsp_n_pre += pr[(size_t) k];
    }
    cudaMemcpy(I.wsp_think, th.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(I.wsp_pre, pr.data(), n * 4, cudaMemcpyHostToDevice);
    return true;
}

bool DenseModel::wsp_dump(const std::string& path, std::string& err) {
    Impl& I = *impl_;
    if (!I.wsp_res_think) { err = "wsp: nothing captured"; return false; }
    cudaDeviceSynchronize();
    const int E = cfg_.n_embd, S = cfg_.n_slot(), F = cfg_.n_ff;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "wsp: cannot write " + path; return false; }
    const int32_t hdr[4] = {S, E, F, 1};
    const double cnt[2] = {I.wsp_n_think, I.wsp_n_pre};
    std::fwrite(hdr, 4, 4, f);
    std::fwrite(cnt, 8, 2, f);
    const size_t n[4] = {(size_t) S * E, (size_t) S * E, (size_t) S * F, (size_t) S};
    float* src[4] = {I.wsp_res_think, I.wsp_res_pre, I.wsp_ffn_in, I.wsp_ffn_norm};
    for (int k = 0; k < 4; ++k) {
        std::vector<float> h(n[k]);
        cudaMemcpy(h.data(), src[k], n[k] * 4, cudaMemcpyDeviceToHost);
        std::fwrite(h.data(), 4, n[k], f);
        cudaMemset(src[k], 0, n[k] * 4);
    }
    std::fclose(f);
    I.wsp_n_think = I.wsp_n_pre = 0;
    return true;
}

bool DenseModel::prefill(const int32_t* tokens, int64_t n, Logits lg, std::string& err) {
#ifdef STRATA_DENSE_MMQ
    Impl& I = *impl_;
    if (!pf_ready_) { err = "dense model: prefill() without prefill_setup()"; return false; }
    if (n < 1) { err = "dense model: prefill() takes at least one token"; return false; }
    if (pos_ + n > max_context_) { err = "dense model: the context is full"; return false; }
    Impl::Pf& P = *I.pf;
    void* s = I.stream;
    const int E = cfg_.n_embd;
    int64_t last_rows = 0;
    try {
        if (I.prof.enabled) I.prof.begin(s);
        for (int64_t i = 0; i < n;) {
            const int64_t T = std::min(pf_chunk_, n - i);
            const int64_t pos0 = pos_;
            if (!I.upload_embeddings(I.embd, tokens + i, (int) T, E, cfg_.n_vocab, P.x, err, P.stage, pos0)) {
                I.prof.on = false;
                return false;
            }
            // One MMQ group: the whole chunk.  The bounds go into a fresh pinned slot every time, so the write can
            // never race a copy the stream has not made yet, and a short final chunk cannot leave stale bounds
            // behind for the next call.
            int32_t* slot = P.bounds_host + 2 * (P.bounds_slot++ % Impl::Pf::kBoundsSlots);
            slot[0] = 0;
            slot[1] = (int32_t) T;
            cudaMemcpyAsync(P.bounds, slot, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) s);
            for (int l = 0; l < cfg_.n_slot(); ++l) {   // l: the execution slot (a plain --layer-schedule comes here)
                Layer& L = I.layers[(size_t) l];
                const int pl = cfg_.phys(l);
                const bool mhc = L.mhc_attn_w != nullptr;
                const int MS = cfg_.mhc_streams, Tn = (int) T;
                if (I.loop_T) I.loop_pre(l, P.x, Tn, s);
                I.wsp_l = I.wsp_on() ? l : -1;
                I.wsp_off = i;
                if (mhc) {   // run()'s mHC sequence over the chunk's T columns (the kernels are per column)
                    if (pl == cfg_.mhc_start) dense_mhc_enter(P.x, P.mhc_R, MS, E, Tn, s);
                    dense_mhc_read(P.mhc_R, L.mhc_attn_w, L.mhc_attn_b, MS, E, cfg_.mhc_iters, cfg_.mhc_fixed_identity,
                                   cfg_.mhc_pre_scale, P.mhc_br, P.mhc_cf, Tn, s);
                    dense_rms_norm(P.mhc_br, L.attn_norm, P.xn, Tn, E, cfg_.rms_eps, s);
                } else dense_rms_norm(P.x, L.attn_norm, P.xn, Tn, E, cfg_.rms_eps, s);
                if (!L.attn) I.pf_gdn_block(cfg_, L, T, s);
                else I.pf_attn_block(cfg_, L.q, L.k, L.v, L.o, L.q_norm, L.k_norm, L.kc, L.vc, T, (int) pos0, s);
                if (mhc) {
                    dense_mhc_write(P.mhc_R, P.mhc_cf, P.mix, MS, E, Tn, s);
                    dense_mhc_read(P.mhc_R, L.mhc_ffn_w, L.mhc_ffn_b, MS, E, cfg_.mhc_iters, cfg_.mhc_fixed_identity,
                                   cfg_.mhc_pre_scale, P.mhc_br, P.mhc_cf, Tn, s);
                    dense_rms_norm(P.mhc_br, L.post_norm, P.xn, Tn, E, cfg_.rms_eps, s);
                    I.pf_ffn_matmul(cfg_, L.ffn_gate, L.ffn_up, L.ffn_down, T, s);   // -> mix
                    dense_mhc_write(P.mhc_R, P.mhc_cf, P.mix, MS, E, Tn, s);
                    if (pl == cfg_.mhc_end - 1) dense_mhc_leave(P.mhc_R, P.x, MS, E, Tn, s);
                } else {
                    add_inplace(P.x, P.mix, T * E, s);
                    I.pf_ffn_block(cfg_, L.ffn_gate, L.ffn_up, L.ffn_down, L.post_norm, T, s);
                }
                if (I.loop_T) I.loop_post(l, P.x, Tn, s);
                if (I.wsp_on()) {
                    strata::kernels::wsp_colsum(P.x, E, I.wsp_think + i, Tn, I.wsp_res_think + (size_t) l * E, s);
                    strata::kernels::wsp_colsum(P.x, E, I.wsp_pre + i, Tn, I.wsp_res_pre + (size_t) l * E, s);
                    I.wsp_l = -1;
                }
                if (I.n_taps && I.tap_slot[(size_t) l] >= 0) {   // the drafter's rows: the chunk's last kTapRing, at position % ring
                    const int64_t R = DenseModel::kTapRing;
                    for (int64_t r = std::max<int64_t>(0, T - R); r < T;) {
                        const int64_t slot = (pos0 + r) % R, len = std::min<int64_t>(T - r, R - slot);
                        cudaMemcpy2DAsync(I.taps_ring + ((size_t) slot * I.n_taps + I.tap_slot[(size_t) l]) * E, (size_t) I.n_taps * E * 4,
                                          P.x + (size_t) r * E, (size_t) E * 4, (size_t) E * 4, (size_t) len,
                                          cudaMemcpyDeviceToDevice, (cudaStream_t) s);
                        r += len;
                    }
                }
            }
            // The MTP block is fed in kMaxCols groups, exactly as the prompt loop does after a run(): each group's
            // column 0 pairs with the previous group's last hidden (h_last, which mtp_ingest leaves behind).
            if (has_mtp_) {
                for (int64_t off = 0; off < T; off += NC) {
                    const int m = (int) std::min<int64_t>(NC, T - off);
                    dense_rms_norm(P.x + (size_t) off * E, I.output_norm, I.hid, m, E, cfg_.rms_eps, s);
                    if (!mtp_ingest(tokens + i + off, m, (int) (pos0 + off), 0, err)) {
                        I.prof.on = false;
                        return false;
                    }
                }
            }
            last_rows = T;
            pos_ += T;
            i += T;
        }
        snap_valid_ = false;
        snap_cols_ = 0;
        if (lg == Logits::Last) {                       // the head runs once, over the last chunk's last row
            dense_rms_norm(P.x + (size_t) (last_rows - 1) * E, I.output_norm, I.xn, 1, E, cfg_.rms_eps, s);
            I.quantize(I.xn, E, 1, s, I.head.hr);
            I.gemv(I.head, I.logits, 1, s);
        }
        if (I.prof.on) I.prof.finish(s, (int) std::min<int64_t>(n, INT_MAX));
        return true;
    } catch (const std::exception& e) {
        I.prof.on = false;
        err = std::string("dense model: prefill: ") + e.what();
        return false;
    }
#else
    (void) tokens; (void) n; (void) lg;
    err = "dense model: prefill() is not available in this build";
    return false;
#endif
}

bool DenseModel::mtp_ingest(const int32_t* tokens, int n, int pos0, int start, std::string& err) {
    Impl& I = *impl_;
    if (!has_mtp_) { err = "dense model: no MTP block loaded"; return false; }
    const int m = n - start;
    if (start < 0 || m < 1 || n > NC) { err = "dense model: bad MTP ingest range"; return false; }
    if ((int64_t) pos0 + n > max_context_) { err = "dense model: the context is full"; return false; }
    void* s = I.stream;
    const int E = cfg_.n_embd;
    try {
        if (!I.upload_embeddings(I.embd_mtp, tokens + start, m, E, cfg_.n_vocab, I.m_e, err)) return false;
        for (int j = start; j < n; ++j) {            // hidden[j-1]; column 0 pairs with the hidden before this run
            const float* src = (j == 0) ? I.h_last : I.hid + (size_t) (j - 1) * E;
            cudaMemcpyAsync(I.hin + (size_t) (j - start) * E, src, (size_t) E * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
        }
        for (int jj = 0; jj < m; ++jj) {
            dense_rms_norm(I.m_e + (size_t) jj * E, I.mtp.enorm, I.cat + (size_t) jj * 2 * E, 1, E, cfg_.rms_eps, s);       // e first,
            dense_rms_norm(I.hin + (size_t) jj * E, I.mtp.hnorm, I.cat + (size_t) jj * 2 * E + E, 1, E, cfg_.rms_eps, s);   // then h
        }
        I.mtp_block(cfg_, m, pos0 + start, false, s);
        cudaMemcpyAsync(I.h_last, I.hid + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
        return true;
    } catch (const std::exception& e) {
        err = std::string("dense model: MTP: ") + e.what();
        return false;
    }
}

void DenseModel::draft_vocab_extend(const int32_t* tokens, int64_t n) {
    Impl& I = *impl_;
    if (!I.draft_head.dev || I.draft_cap == 0) return;
    std::vector<int32_t> extra;
    std::vector<uint8_t> seen = I.draft_in;
    for (int64_t i = n - 1; i >= 0 && (int) extra.size() < I.draft_cap; --i) {     // newest first
        const int32_t t = tokens[i];
        if (t < 0 || t >= cfg_.n_vocab || seen[(size_t) t]) continue;
        seen[(size_t) t] = 1;
        extra.push_back(t);
    }
    // pad to a multiple of 64 rows with copies of a shortlist token (a duplicate row has the same logit, so the
    // argmax maps to the same id) - the GEMV launchers then see the same row-count shapes as the shortlist itself
    while (!extra.empty() && (I.draft_base + extra.size()) % 64 && (int) extra.size() < I.draft_cap) extra.push_back(I.draft_ids[0]);
    if (extra == I.draft_extra) return;             // the same conversation: the rows are already there
    I.draft_stage.resize((size_t) I.draft_row * extra.size());
    for (size_t k = 0; k < extra.size(); ++k)
        std::memcpy(I.draft_stage.data() + I.draft_row * k, I.draft_src + I.draft_row * (size_t) extra[k], I.draft_row);
    if (!extra.empty())
        cudaMemcpyAsync((uint8_t*) I.draft_head.dev + I.draft_row * (size_t) I.draft_base, I.draft_stage.data(),
                        I.draft_stage.size(), cudaMemcpyHostToDevice, (cudaStream_t) I.stream);
    cudaStreamSynchronize((cudaStream_t) I.stream);
    I.draft_ids.resize((size_t) I.draft_base);
    I.draft_ids.insert(I.draft_ids.end(), extra.begin(), extra.end());
    I.draft_head.n_out = I.draft_base + (int) extra.size();
    I.draft_extra = std::move(extra);
}

bool DenseModel::mtp_draft(int32_t token, int pos, int max_n, float p_min, int32_t* out, int* n_out, std::string& err) {
    Impl& I = *impl_;
    *n_out = 0;
    if (!has_mtp_) { err = "dense model: no MTP block loaded"; return false; }
    void* s = I.stream;
    const int E = cfg_.n_embd;
    try {
        int32_t tok = token;
        for (int i = 0; i < max_n; ++i) {
            if ((int64_t) pos + i >= max_context_) break;
            // step 0 pairs the token with the trunk's last hidden; later steps chain on the block's own output
            if (!I.upload_embeddings(I.embd_mtp, &tok, 1, E, cfg_.n_vocab, I.m_e, err)) return false;
            dense_rms_norm(I.m_e, I.mtp.enorm, I.cat, 1, E, cfg_.rms_eps, s);
            dense_rms_norm(i == 0 ? I.h_last : I.mtp_h, I.mtp.hnorm, I.cat + E, 1, E, cfg_.rms_eps, s);
            I.mtp_block(cfg_, 1, pos + i, true, s);
            dense_argmax_prob(I.mtp_logits, I.draft_head.dev ? I.draft_head.n_out : cfg_.n_vocab, I.d_tok, I.d_prob, s);
            int id = -1;
            float prob = 0.0f;
            cudaMemcpyAsync(&id, I.d_tok, sizeof(int), cudaMemcpyDeviceToHost, (cudaStream_t) s);
            cudaMemcpyAsync(&prob, I.d_prob, sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) s);
            if (!sync(err)) return false;
            if (prob < p_min) break;                    // not sure enough: this token is not offered
            if (I.draft_head.dev) id = I.draft_ids[id]; // shortlist row -> token id (prob is over the shortlist)
            out[(*n_out)++] = id;
            tok = id;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("dense model: MTP: ") + e.what();
        return false;
    }
}

}  // namespace strata::core