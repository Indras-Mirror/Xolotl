// ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs on NVIDIA GPUs (nc-cuda lane).
//
// What it is: a thin engine over the kernel library of PR #10138 (nc_kernels.cu: GDP, sparse-MQA/DSA, wide residual,
// router, bf16 GEMM) with its own .strata loader (ncx_pack.*) and codec-aware routed experts (ncx_kernels.cu).
// The trunk is decoded once to BF16 on the GPU (S8_K / S6_K + inverse FWHT128); routed experts stay packed in VRAM and
// are decoded on the fly (S2_E8P / S3_K / MXFP4).
//
// Modes:
//   ncx s5check --model PACK                          decode the Section 5 golden vectors on the GPU and compare
//   ncx run     --model PACK --ids 1,2,3 [--gen N]    greedy decode from token ids
//   ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N]   teacher-forced top-64 + lse per position
//   ncx dumptaps --model PACK --ids ... --taps DIR    streams after every block (first 24 tokens), float32
#include "nc_kernels.cuh"
#include "ncx_arch.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_kvarena.hpp"
#include "ncx_pack.hpp"
#include "ncx_elastic_hip.hpp"
#include "ncx_peer.hpp"
#include "ncx_vision.hpp"
#include "nc_pdl.cuh"

#ifndef NCX_VERSION
#define NCX_VERSION "0.2.35-ncx"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>
// sp-mega 12-19: the early shared expert / parallel down projection default ON for NVIDIA; OFF for HIP (only a syntax compile ran there, and HIP had an early-path regression before)
#if defined(STRATA_USE_HIP)
#define NCX_MEGA_DEFAULT false
#else
#define NCX_MEGA_DEFAULT true
#endif
#include <thread>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

// --vram-reserve-mib N: VRAM left free for other programs (the app's "GPU memory for other apps"); < 0 = the arch table default (0.375 GiB)
static double g_vram_reserve_mib = -1;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// available host RAM in bytes (reclaimable page cache counts as available): /proc/meminfo MemAvailable on Linux, GlobalMemoryStatusEx on Windows
// (the Windows build used to read /proc/meminfo, got 0 and had no pinned RAM tier at all: every expert outside VRAM came from the file)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX  // std::min / std::max are used all over this file
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static double ncx_host_avail_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0.0;
    return (double)ms.ullAvailPhys;
}
#else
static double ncx_host_avail_bytes() {
    std::ifstream mi("/proc/meminfo");
    std::string k, unit;
    double v;
    while (mi >> k >> v >> unit)
        if (k == "MemAvailable:") return v * 1024.0;
    return 0.0;
}
#endif

// cudaMemGetInfo, made right for unified memory (nc-spark lane). On the GB10 (DGX Spark) the GPU's "free" memory is the system's
// MemFree: the page cache of the pack just read (47 GiB) counts as used, so the planner saw 54 of 122 GiB, picked a 20 GiB expert
// POOL and then read experts from SSD. The cache is reclaimable, so on an integrated GPU free = max(cudaMemGetInfo, MemAvailable).
static void ncx_mem_info(size_t* fb, size_t* tb) {
    CK(cudaMemGetInfo(fb, tb));
    static int integrated = -1;
    if (integrated < 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, 0);
        integrated = v;
    }
    if (!integrated || std::getenv("NCX_NO_UMA_AVAIL")) return;
#if defined(_WIN32)
    return;  // Windows UMA (Strix): cudaMemGetInfo follows the WDDM budget, left as it was
#endif
    const double avb = ncx_host_avail_bytes();
    if (avb > 0) {
        const size_t av = (size_t)avb;
        if (av > *fb) *fb = std::min(av, *tb);
    }
}

static inline float bf2f_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)(b >> 16);
    b += 0x7FFFu + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}

namespace {

constexpr int H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
constexpr int HIST_SLOTS = 8;  // nc-fastmtp: verify windows of up to 8 rows
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
constexpr int GDP_FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048, IDX_TILE = 32;
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f, ROUTED_SCALE = 3.16f;

// A trunk linear [N,K]: int8 + per-64 float scale (S8_K re-laid out on the GPU) or plain BF16
struct QLin {
    int N = 0, K = 0;
    bool fwht = false;
    int8_t* q = nullptr;
    float* sc = nullptr;
    bf16* bf = nullptr;
};

struct Gdp {
    QLin w_in, wo;
    bf16 *conv_w = nullptr, *o_norm = nullptr;
    float *A_log = nullptr, *dt_bias = nullptr;
    bf16 *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    float* ssm = nullptr;
    // speculative verify: state after each of the first HIST_SLOTS tokens of a verify pass (allocated on demand)
    bf16 *q_hist = nullptr, *k_hist = nullptr, *v_hist = nullptr;
    float* ssm_hist = nullptr;
};
struct Dsa {
    QLin wq, wo;
    bf16 *wk = nullptr, *wv = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    bf16 *kc = nullptr, *vc = nullptr, *ikc = nullptr;
};
struct Layer {
    int lid = 0, mixer = 0 /*0 none,1 gdp,2 dsa*/, ffn = 0 /*0 none,1 dense,2 moe*/, moe_slot = -1;
    bf16* attn_norm = nullptr;
    float *a_read = nullptr, *a_write = nullptr, *a_ret = nullptr;
    Gdp gdp;
    Dsa dsa;
    std::vector<std::pair<const void*, size_t>> pf;  // sp-trunk: weight ranges that the L2 warm-up of the previous layer reads
    bf16* ffn_norm = nullptr;
    float *f_read = nullptr, *f_write = nullptr, *f_ret = nullptr;
    QLin d_w1, d_w2;
    float* sc_read = nullptr;
    bf16* sc_norm = nullptr;
    bf16* gate = nullptr;
    float* router_bias = nullptr;
    bf16 *down = nullptr, *up = nullptr;
    QLin sh_w1, sh_w2;
};

// routed-expert storage: either every slab resident in one exact copy of Section 4 (FULL), or a slot pool in VRAM
// fed from pinned host RAM / the mmap'd pack (POOL) with a non-evicting scratch region for prefill batches
struct Tier {
    bool full = true;
    uint8_t* d_pool = nullptr;
    size_t slot_bytes = 0;
    int nslots = 0, nscratch = 0, nhot = 0;  // slots [0,nhot) exact-size hot slots, [nhot,nslots) uniform scratch slots
    std::vector<size_t> slot_off;   // slot -> byte offset in d_pool
    std::vector<uint32_t> slot_cap;  // slot -> capacity in bytes
    std::vector<int> slot_g;      // slot -> global expert (-1 free)
    std::vector<int> res;         // global expert -> slot (-1 not resident)
    std::vector<uint64_t> last;   // slot -> last use clock
    uint64_t clock = 1;
    uint8_t* h_pin = nullptr;     // pinned copy of the hottest slabs
    std::vector<int64_t> pin_off; // global expert -> offset in h_pin (-1 not pinned)
    uint64_t pin_bytes = 0;
    uint64_t hits = 0, misses = 0, fetch_bytes = 0, ssd_reads = 0, scratch_fetch = 0, cpu_expert_calls = 0;
    std::vector<float> heat;        // decayed use count per expert (seeded from the pack prior): admission into the pool (NCX_POOL_HEAT)
    std::vector<uint8_t> miss_heat;  // consecutive CPU-served misses per expert (promotion into VRAM at cpu_admit)
    static constexpr int NSTAGE = 16;  // pinned staging ring for slabs that are not in the pinned RAM tier
    uint8_t* h_stage = nullptr;
    cudaEvent_t stage_ev[NSTAGE] = {};
    bool stage_used[NSTAGE] = {};
    int stage_cur = 0;
};

struct Engine;
static Engine* g_prof_engine = nullptr;
struct Engine {
    ncx::Pack pack;
    ncx::Pack* P = &pack;  // pack the up_* loaders read from (swapped to the DMTP5 pack while it loads)
    int max_ctx = 8192, Tmax = 512;
    ncx::KvArena kv_arena;      // elastic KV (NCX_ELASTIC_KV=1): mapped as the context grows, unmapped by reset()
    bool kv_elastic = false;
    size_t kv_logged = 0;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;  // nc-fastmtp: second stream of a decode window (ShortcutMoE overlap)
    cudaStream_t st3 = nullptr;  // sp-mega: third stream of a decode window: the latent down projection runs beside the router gate + top-k
    cudaEvent_t ev_da = nullptr, ev_db = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<Layer> L;
    QLin lm_head;
    bf16 *final_norm = nullptr, *ones768 = nullptr;
    std::vector<uint8_t> emb_host;
    const ncx::Tensor* embed_t = nullptr;  // embedding rows are decoded on demand (host gather -> GPU decode)
    uint8_t *h_emb_raw = nullptr, *d_emb_raw = nullptr;
    size_t emb_row_bytes = 0;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    Tier tier;
    double vram_cap_gib = 0;        // 0 = whole GPU
    double ram_gib = -1;            // pinned host budget for cold experts, <0 = auto
    float* d_xh = nullptr;          // [8, 12288] activation scratch for the int8 GEMV
    bf16* d_wscratch = nullptr;     // dequant scratch for M > 8
    size_t wscratch_elems = 0;
    float* d_lm_tmp = nullptr;      // HIP: [Tmax, 32768] logits tile of the sliced head GEMM
    bf16* d_lm_scratch = nullptr;   // lm_head dequant scratch (only when more than 8 logit rows are asked)
    ncx::ExpDesc* d_tab = nullptr;  // [512] per-group table in POOL mode
    ncx::ExpDesc* h_tab_ring = nullptr;  // sp-moe: pinned staging rings of the decode-step table / pair list (see pool_group)
    int* h_pairs_ring = nullptr;
    int ring_i = 0;
    // sp-moe: per MoE layer table of the experts resident in the pool (base == nullptr: not resident). The decode kernels skip the pairs of absent experts, so the resident
    // experts of a layer are launched right after the router, BEFORE the host has the ids: the host round trip (D2H ids, classify, table / pair copies) is only on the path of the misses.
    ncx::ExpDesc* d_tab_all = nullptr;
    bool spec_on = std::getenv("NCX_SPEC_TAIL") != nullptr && std::atoi(std::getenv("NCX_SPEC_TAIL")) != 0;  // opt-in: queued-ahead routed tail (md5-identical, no measurable gain on a 5090: best runs 233.9 with and without, the step is GPU-throughput bound once the mixer and the experts overlap)
    // sp-moe: NCX_TL=1 timeline of the mixer / routed chains of a decode layer (GPU events: fork, mixer end on the 2nd stream, routed end, layer end)
    bool tl_on = std::getenv("NCX_TL") != nullptr;
    std::vector<cudaEvent_t> tl_ev;
    std::vector<char> tl_rec;
    double tl_acc[4] = {0, 0, 0, 0};
    long tl_n = 0;
    std::vector<ncx::ExpDesc> h_tab_all;
    std::vector<char> tab_dirty;
#if defined(STRATA_USE_HIP)
    // sp-hip 12-19: on the R9700 (Compact, bench 4096 + 128) the early launch costs decode 76.0 -> 27.5 tok/s (gen with short prompts 74 -> 72.7): off by default on HIP, NCX_EARLY=1 turns it on
    bool early_on = std::getenv("NCX_EARLY") != nullptr && std::atoi(std::getenv("NCX_EARLY")) != 0;
#else
    bool early_on = std::getenv("NCX_EARLY") == nullptr || std::atoi(std::getenv("NCX_EARLY")) != 0;
#endif
    bool miss_stc = std::getenv("NCX_MISS_STC") == nullptr || std::atoi(std::getenv("NCX_MISS_STC")) != 0;  // sp-moe: miss copies of the early path go to the copy stream
    void tab_build_layer(int slot) {
        for (int e = 0; e < NEXP; ++e) {
            const size_t g = (size_t)slot * NEXP + e;
            ncx::ExpDesc d = h_tab_meta[g];
            const int r = tier.res[g];
            d.base = (r >= 0 && r < tier.nhot) ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr;
            h_tab_all[g] = d;
        }
    }
    void tab_flush(int slot) {
        if (!d_tab_all || !tab_dirty[(size_t)slot]) return;
        tab_build_layer(slot);
        CK(cudaMemcpyAsync(d_tab_all + (size_t)slot * NEXP, h_tab_all.data() + (size_t)slot * NEXP, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
        tab_dirty[(size_t)slot] = 0;
    }
    int* d_pairs = nullptr;         // pair list scratch
    // ---- sp-pp-pool: prefill with a borrowed big chunk ----
    // A pool-mode card keeps its row scratch (activations, expert intermediates) sized for the decode-time chunk (Tmax). A prompt prefill runs in chunks of pp_max rows instead: the row scratch
    // for that chunk is carved from the tail of the hot expert slots (the coldest ones, evicted for the duration of the prefill), so every expert streamed over PCIe serves pp_max rows,
    // not Tmax. The first decode step (or pp_end) puts the evicted experts back into the very same slots, so decode sees the same pool.
#if defined(STRATA_USE_HIP)
    // measured on NVIDIA pool cards only (sp-pp-pool): the HIP builds keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER=1 ask for it
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 0; }();
#else
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 4096; }();  // 0 / <= Tmax: off
#endif
    bool pp_on = false;
#if defined(STRATA_USE_HIP)
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v != nullptr && std::atoi(v) != 0; }();
#else
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v == nullptr || std::atoi(v) != 0; }();
#endif  // prefill chunks of pool-mode cards: ids to the host before the mixer, copies start behind it
    int pp_T = 0, Tcap = 0;
    std::vector<void*> pp_saved;
    struct PPEvict { int slot; int g; uint64_t last; };
    std::vector<PPEvict> pp_ev;
    uint8_t* pp_arena = nullptr;
    double pp_t_begin = 0, pp_t_end = 0;
    size_t pp_arena_bytes = 0;
    int pp_evicted = 0, pp_old_nslots = 0, pp_old_nscratch = 0;
    size_t pp_fb0 = 0;
    long pp_miss0 = 0;
    template <class F> void row_ptrs(F f) {
        f(d_emb_raw); f(d_streams); f(d_ids); f(d_emb); f(d_normed); f(d_shortcut); f(d_mixer); f(d_ffn_in); f(d_ffn_out); f(d_shared_out); f(d_routed_out); f(d_shared_inter); f(d_dense_inter);
        f(d_gdp_fused); f(d_gdp_q); f(d_gdp_k); f(d_gdp_v); f(d_gdp_qc); f(d_gdp_kc); f(d_gdp_vc); f(d_gdp_gate); f(d_gdp_decay); f(d_gdp_beta); f(d_gdp_o); f(d_gdp_onorm);
        f(d_dsa_q); f(d_dsa_k); f(d_dsa_v); f(d_dsa_o); f(d_idx_qin); f(d_idx_q); f(d_idx_k); f(d_idx_kn); f(d_idx_w); f(d_idx_topk); f(d_split_o); f(d_split_ml);
        f(d_router); f(d_topk_ids); f(d_topk_wts); f(d_latent); f(d_zroute); f(d_znorm);
        f(xs.zp); f(xs.zh); f(xs.h); f(xs.a); f(xs.y); f(xs.aq); f(xs.as); f(d_final_h); f(d_pairs);
    }
    // sp-pp-pool: the borrowed prefill chunk + deferred prefill experts are measured on Ampere / Ada / Blackwell pool cards (5070, 3060); Turing / Volta / Pascal and the rest keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER ask
    bool pp_cls_ok(const char* env) const {
        if (std::getenv(env)) return true;
        return arch.cls == ncx::ArchClass::AMPERE || arch.cls == ncx::ArchClass::ADA || arch.cls == ncx::ArchClass::BW_SMALL || arch.cls == ncx::ArchClass::BW_BIG;
    }
    void alloc_row_scratch(size_t T);
    int pp_begin(int n_tokens, int tmax);  // returns the chunk size the caller should use for a prefill of n_tokens rows (Tmax when the borrow is not possible / not useful)
    void pp_end();
    int* h_cpidx_pin = nullptr;     // pinned CPU-expert pair indices (a pageable cudaMemcpyAsync is synchronous on HIP)
    int32_t* h_ids = nullptr;       // pinned [Tmax*10]
    size_t planned_bytes = 0, used_scratch = 0;
    double plan_total_gib = 0;
    double mtp_gib_plan = 0;     // DMTP-5 block weights + its caches (sp-draft): counted in the plan so the pool leaves room for --dmtp5
    double vision_gib_plan = 0;  // Vision pack VRAM counted in the plan when the encoder runs on the GPU (>= 22 GiB budget)
    bool want_golden = false;
    bool want_hist = false;
    std::vector<ncx::ExpDesc> h_tab_meta;  // per global expert: codecs, flags, w2 offset (base filled per use)
    uint8_t* d_stage = nullptr;
    size_t stage_cap = 0;
    size_t bytes_trunk = 0, bytes_experts = 0, bytes_state = 0;
    int pos = 0;
    std::string taps_dir;

    // scratch
    float* d_streams = nullptr;
    int* d_ids = nullptr;
    bf16 *d_emb = nullptr, *d_normed = nullptr, *d_shortcut = nullptr, *d_mixer = nullptr, *d_ffn_in = nullptr, *d_ffn_out = nullptr,
         *d_shared_out = nullptr, *d_routed_out = nullptr, *d_shared_inter = nullptr, *d_dense_inter = nullptr;
    bf16 *d_gdp_fused = nullptr, *d_gdp_q = nullptr, *d_gdp_k = nullptr, *d_gdp_v = nullptr, *d_gdp_qc = nullptr, *d_gdp_kc = nullptr,
         *d_gdp_vc = nullptr, *d_gdp_gate = nullptr, *d_gdp_decay = nullptr, *d_gdp_beta = nullptr, *d_gdp_o = nullptr, *d_gdp_onorm = nullptr;
    void* d_gdp_wy = nullptr;
    // sp-pp-trunk: tokens per WY-prefill call. The call costs ~0.15 ms of mostly launch / latency per 32-token chunk batch, so a 64-token workspace made a
    // 2048-token chunk 32 calls per GDP layer (20% of the 4090 prefill); a bigger workspace (9.3 MB per 32 tokens) cuts the calls. NCX_WY_SUB=<tokens> overrides.
    int wy_sub() const {
        static const int cap = std::getenv("NCX_WY_SUB") ? std::atoi(std::getenv("NCX_WY_SUB")) : 512;
        const int t = ((std::max(Tmax, 1) + 31) / 32) * 32;
        return std::max(64, std::min(t, ((cap + 31) / 32) * 32));
    }
    size_t gdp_wy_bytes = 0;
    bf16 *d_dsa_q = nullptr, *d_dsa_k = nullptr, *d_dsa_v = nullptr, *d_dsa_o = nullptr, *d_idx_qin = nullptr, *d_idx_q = nullptr,
         *d_idx_k = nullptr, *d_idx_kn = nullptr, *d_idx_w = nullptr;
    float *d_idx_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    uint32_t* d_idx_topk_scratch = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_router = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    bf16 *d_latent = nullptr, *d_zroute = nullptr, *d_znorm = nullptr;
    ncx::ExpertScratch xs;
    bf16* d_final_h = nullptr;
    float* d_logits = nullptr;
    int logit_rows = 0;

    // ---- optional per-phase GPU timing (NCX_PROF=1): intervals between event marks attributed to the tag of the later mark
    bool use_graph = std::getenv("NCX_NO_GRAPH") == nullptr;
    bool use_fused = std::getenv("NCX_NO_FUSED") == nullptr;
    bool use_pp = false;  // sp-pp-trunk: INT8 tensor-core prefill GEMM for the S8_K trunk (M >= 32 rows); NCX_PP_TRUNK=0 = the dequant + cuBLAS path
    // CPU compute of pool misses (decode): threads (-1 auto, 0 off), promotion threshold, host buffers
    // decode copy overlap (Ampere class and any pool run): the routed branch is split around the mixer + shared expert so the PCIe copies of the missed experts run on a second stream while the mixer computes
    bool pool_overlap = std::getenv("NCX_POOL_OVERLAP") == nullptr || std::atoi(std::getenv("NCX_POOL_OVERLAP")) != 0;
    bool pool_heat = std::getenv("NCX_POOL_HEAT") != nullptr && std::atoi(std::getenv("NCX_POOL_HEAT")) != 0;  // admit a missed expert into the pool only when it is hotter than the LRU victim, else compute it from a scratch slot
    int heat_rows = 0;
    bool pool_fuse = std::getenv("NCX_POOL_FUSE") == nullptr || std::atoi(std::getenv("NCX_POOL_FUSE")) != 0;
    cudaStream_t stc = nullptr;
    cudaEvent_t ev_copy = nullptr, ev_ids = nullptr;
    cudaEvent_t ev_cp[2] = {}, ev_comp[2] = {};  // prefill pipeline: copy of group i+1 overlaps the compute of group i
    struct PoolPending { std::vector<std::vector<int>> by_e; std::vector<int> touched, grp, cpair, res_list, tmp_scratch; std::vector<ncx::NcxCpuExpertJob> cjobs; int base_g = 0; bool active = false; bool early = false; bool redo = false; } pp;
    std::unique_ptr<ncx::NcxCpuExpertPool> cpool;
    // two-GPU expert parallelism (ncx_peer): peer_dev >= 0 splits the routed experts over device 0 and peer_dev
    std::unique_ptr<ncx::PeerExperts> peer;
    int peer_dev = -1;
    bool peer_staged = false;
    double peer_share0 = -1, vram_cap1_gib = 0;
    void setup_experts_peer();
    int cpu_threads = -1, cpu_admit = 3;
    double link_gbs = 0;  // measured pinned H2D bandwidth at load (CPU-expert policy, nc-vast)
    double cpu_calib_ratio = std::getenv("NCX_CPU_CALIB_RATIO") ? std::atof(std::getenv("NCX_CPU_CALIB_RATIO")) : 1.0;
    bool cpu_calib = false;  // sp-itl: fast link, CPU experts kept only if the timed CPU path beats the copy path
    std::vector<uint16_t> h_lat;
    std::vector<float> h_zf, h_ycpu;
    float* d_ycpu = nullptr;
    float* h_ycpu_m = nullptr;   // sp-moe: mapped pinned CPU-expert output / pair index of decode steps (T <= 6), read by the scatter kernel in place
    float* d_ycpu_m = nullptr;
    int* h_cpidx_m = nullptr;
    int* d_cpidx_m = nullptr;
    bool cpu_mapped = std::getenv("NCX_CPU_MAPPED") == nullptr || std::atoi(std::getenv("NCX_CPU_MAPPED")) != 0;
    int* d_cpidx = nullptr;
    ncx::ArchInfo arch;
    ncx::ArchConfig acfg;
    bool arch_ready = false;
    bool img_active = false;
    std::vector<uint16_t> img_emb;  // [img_count, 3072] bf16 rows from the vision encoder
    size_t img_count = 0, img_next = 0;
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> seg_graphs;
    int32_t* d_amax_id = nullptr;
    float* d_amax_val = nullptr;
    void* d_cublas_ws = nullptr;
    int argmax_row0() {
        nc_argmax_f32(d_logits, VOCAB, d_amax_id, d_amax_val, st);
        int32_t r = 0;
        CK(cudaMemcpyAsync(&r, d_amax_id, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return (int)r;
    }
    bool prof = false;
    long w_pairs = 0, w_uniq = 0;  // sp-moe: pairs and distinct experts of decode windows (T = 2..8)
    double ht_sync = 0, ht_host = 0;
    long ht_n = 0;
    std::vector<cudaEvent_t> pev;
    std::vector<std::string> ptag;
    size_t pn = 0;
    std::vector<std::pair<std::string, double>> pacc;
    bool err_trace = std::getenv("NCX_ERR_TRACE") != nullptr;
    double hp_sync = 0, hp_logic = 0;  // host seconds in the per-layer pool sync (GPU work + D2H wait) and in the pool bookkeeping/copy issue (NCX_PROF)
    void pmark(const char* tag) {
        if (err_trace) {
            // NCX_ERR_TRACE=1: name the first phase after which the runtime reports an error (launch configuration errors are sticky)
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) std::fprintf(stderr, "[ncx] runtime error before mark '%s' (pos %d): %s\n", tag, pos, cudaGetErrorString(e));
        }
        if (!prof) return;
        if (pev.size() <= pn) { cudaEvent_t e; CK(cudaEventCreate(&e)); pev.push_back(e); ptag.emplace_back(); }
        CK(cudaEventRecord(pev[pn], st));
        ptag[pn] = tag;
        ++pn;
    }
    void pflush() {
        if (!prof || pn == 0) return;
        CK(cudaStreamSynchronize(st));
        for (size_t i = 1; i < pn; ++i) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, pev[i - 1], pev[i]));
            bool f = false;
            for (auto& a : pacc) if (a.first == ptag[i]) { a.second += ms; f = true; break; }
            if (!f) pacc.emplace_back(ptag[i], (double)ms);
        }
        pn = 0;
    }
    void pprint(int ntok) {
        if (!prof) return;
        double tot = 0;
        for (auto& a : pacc) tot += a.second;
        for (auto& a : pacc) std::fprintf(stderr, "[prof] %-14s %8.3f ms/token (%4.1f%%)\n", a.first.c_str(), a.second / ntok, 100.0 * a.second / tot);
        std::fprintf(stderr, "[prof] total GPU-timed %.3f ms/token\n", tot / ntok);
        if (w_pairs) std::fprintf(stderr, "[prof] windows: %ld pairs, %ld distinct experts (%.1f%% shared)\n", w_pairs, w_uniq, 100.0 * (1.0 - (double)w_uniq / (double)w_pairs));
        if (ht_n) std::fprintf(stderr, "[prof] pool layer step: D2H + sync wait for the router %.1f us, host work after the sync %.1f us (%ld steps)\n", 1e6 * ht_sync / ht_n, 1e6 * ht_host / ht_n, ht_n);
    }

    // sp-pp-pool: dmode 1 = count the bytes of the allocations (arena_used), 2 = carve them from the borrowed arena (d_arena), 0 = cudaMalloc
    int dmode = 0;
    uint8_t* d_arena = nullptr;
    size_t arena_used = 0, arena_cap = 0;
    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        if (dmode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t)255;
            void* q = nullptr;
            if (dmode == 2) {
                if (arena_used + b > arena_cap) { std::fprintf(stderr, "[pp-pool] arena overflow (%zu + %zu > %zu)\n", arena_used, b, arena_cap); std::exit(2); }
                q = d_arena + arena_used;
            }
            arena_used += b;
            return (T*)q;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    // KV buffers: plain device memory, or (HIP, VMM available, NCX_ELASTIC_KV=1) a reserved address range whose physical memory follows the context
#if defined(STRATA_USE_HIP)
    std::vector<ncx::ElasticBuf> ekv;
    std::vector<size_t> ekv_bpt;  // bytes per token of each elastic buffer
    bool elastic_kv = false;
    size_t ekv_logged = 0;
#endif
    bf16* kv_alloc(size_t n, int per_token_elems, size_t* acct) {
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            ncx::ElasticBuf b;
            if (b.reserve(0, n * sizeof(bf16))) {
                *acct += n * sizeof(bf16);
                ekv_bpt.push_back((size_t)per_token_elems * sizeof(bf16));
                ekv.push_back(b);
                if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] buffer %zu base %p reserved %zu\n", ekv.size() - 1, (void*)b.base(), b.reserved_bytes());
                return reinterpret_cast<bf16*>(b.base());
            }
            std::fprintf(stderr, "[ncx] elastic KV reserve failed, falling back to plain allocations\n");
            elastic_kv = false;
        }
#endif
        (void)per_token_elems;
        bf16* pk = dalloc<bf16>(n, acct);
        if (const char* kf = std::getenv("NCX_KV_FILL")) CK(cudaMemset(pk, std::atoi(kf), n * sizeof(bf16)));  // debug: poison / zero the plain KV like the elastic path does
        return pk;
    }
    void kv_ensure(int upto) {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        // the attention / indexer kernels read whole split-KV tiles past the last valid position (masked): map a margin of rows (4096-row rounding + 8192), never past the reserved range
        const int upto_m = std::min(max_ctx, ((upto + 4095) / 4096) * 4096 + 8192);
        for (size_t i = 0; i < ekv.size(); ++i) {
            if (!ekv[i].ensure(std::min((size_t)upto_m * ekv_bpt[i], ekv[i].reserved_bytes()))) { std::fprintf(stderr, "elastic KV: cannot map memory for %d tokens\n", upto_m); std::exit(2); }
        }
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        if (tot >= ekv_logged + (256u << 20)) {
            ekv_logged = tot;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "[kv] ctx %d: KV mapped %.3f GiB, GPU used %.2f GiB\n", upto, tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
#else
        (void)upto;
#endif
    }
    void kv_trim() {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        for (auto& b : ekv) b.trim(0);
        if (tot) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: KV unmapped %.3f GiB, GPU used %.2f GiB\n", tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
        ekv_logged = 0;
#endif
    }

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = P->find(n)) return t;
        if (auto* t = P->find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    // CPU-expert pair indices -> device through a pinned ring slot (a pageable cudaMemcpyAsync is synchronous on HIP)
    void copy_cpidx(const std::vector<int>& v) {
        // the host waits for the router ids of every layer, so the previous layer's copy has run by now (same argument as the table ring in pool_group)
        std::memcpy(h_cpidx_pin, v.data(), v.size() * 4);
        CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, v.size() * 4, cudaMemcpyHostToDevice, st));
    }

    void ensure_stage(size_t n) {
        if (n <= stage_cap) return;
        if (d_stage) CK(cudaFree(d_stage));
        CK(cudaMalloc(&d_stage, n));
        stage_cap = n;
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, src, t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S8_K -> int8 + scales on the GPU (no BF16 expansion), anything else -> BF16
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (t->code != ncx::C_S8_K || (K % 512) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 512) {
            std::fprintf(stderr, "tensor %s: bad shape for the int8 path\n", name.c_str());
            std::exit(3);
        }
        w.fwht = t->fwht;
        w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
        w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
        ensure_stage(t->bytes);
        CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
        ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
        CK(cudaStreamSynchronize(st));
        if (name.find("layers.") == 0 || name == "output.weight") wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr) {
#if defined(STRATA_USE_HIP)
        (void)w; (void)x; (void)M; (void)yb; (void)yf; (void)wscr;
        return false;
#else
        if (!f16tc || !d_a16 || !d_c32 || !wscr || M > Tmax || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, d_a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_elems / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, d_a16, CUDA_R_16F, w.K, &zero,
                                                  d_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (yb) ncx::launch_slice_out_bf16(d_c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(d_c32, M, nn, w.N, n0, yf, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y) {
        if (w.bf) { nc_bf16_linear(cb, x, w.bf, y, M, w.N, w.K, st); return; }
        if (use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) {
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;  // f16 WMMA straight from the int8 weights (no bf16 copy of the matrix)
#endif
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            nc_bf16_linear(cb, x, d_wscratch, y, M, w.N, w.K, st);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (!w.bf && use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M >= 1 && M <= 8) {  // nc-fastmtp: window rows take the single-row GEMV's arithmetic (relu^2 in float, no bf16 round trip)
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin(w, x, M, y);
    }
    // sp-trunk: y = W [relu2] x, then the residual write of the wide streams (nc_wide_write). For one row the write is fused into the GEMV epilogue
    // (same per-element arithmetic, so the tokens are bit-identical); otherwise y goes to ybuf and nc_wide_write runs as before.
    // extra: optional second update row (the routed branch output), added to y in float.
    cudaStream_t stp = nullptr;  // sp-trunk: side stream of the L2 warm-up (next layer's weights are read while this layer's chain runs)
    cudaEvent_t ev_pf = nullptr, ev_pfj = nullptr;
    unsigned* d_pf_sink = nullptr;
    bool use_pf = false;
    int pf_blocks = 188;
    size_t pf_min = 0;
    int pf_mode = 0;
    bool pf_env_mode = false, pf_env_blocks = false;
    bool pf_pending = false;
    cudaEvent_t ev_rd = nullptr;  // the routed branch has read the wide streams (the mixer branch may update them)
    bool use_fuse2 = std::getenv("NCX_FUSE2") != nullptr && std::atoi(std::getenv("NCX_FUSE2")) != 0;  // fused route/up/epilogue kernels: off by default (tokens differ from the unfused path, gain < 1%)
    bool fuse_decode_ok(int T) const { return T == 1 && use_fuse2 && !sub_cb && !peer && !acfg.trunk_dp; }
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra) {
        if (!w.bf && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, false);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, false);
    }
    // y[M,N] (float) = W x[M,K]
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (w.bf) { nc_bf16_linear_f32(cb, x, w.bf, y, M, w.N, w.K, st); return; }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st); return; }
        static const bool head_split = std::getenv("NCX_HEAD_SPLIT") != nullptr && std::atoi(std::getenv("NCX_HEAD_SPLIT")) != 0;
        if (M == 1 && w.N >= 65536 && head_split) {  // sp-trunk: the LM head prepares x once (the fused kernel repeats the prologue in each of its 32768 blocks)
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else {
#if defined(STRATA_USE_HIP)
            // the whole dequantised head is 1.5 GiB: on a 20 GiB card that is a pool of experts. Do it in 32768-row slices (192 MiB scratch + a [M, 32768] float tile).
            constexpr int NCH = 32768;
            if (!d_lm_scratch) { CK(cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2)); CK(cudaMalloc(&d_lm_tmp, (size_t)Tmax * NCH * 4)); }
            for (int n0 = 0; n0 < w.N; n0 += NCH) {
                const int nn = std::min(NCH, w.N - n0);
                ncx::launch_dequant_q8(w.q + (size_t)n0 * w.K, w.sc + (size_t)n0 * (w.K / 64), nn, w.K, w.fwht, d_lm_scratch, st);
                nc_bf16_linear_f32(cb, x, d_lm_scratch, d_lm_tmp, M, nn, w.K, st);
                CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
            }
#else
            if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
            if (trunk_f16(w, x, M, nullptr, y, d_lm_scratch)) return;
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_lm_scratch, st);
            nc_bf16_linear_f32(cb, x, d_lm_scratch, y, M, w.N, w.K, st);
#endif
        }
    }

    void embed_rows(const int* ids, int T) {
        for (int t = 0; t < T; ++t) std::memcpy(h_emb_raw + (size_t)t * emb_row_bytes, emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
        ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
        if (img_active)  // [IMG] (id 10) positions take the next row of the vision encoder output
            for (int t = 0; t < T; ++t)
                if (ids[t] == 10 && img_next < img_count) { CK(cudaMemcpyAsync(d_emb + (size_t)t * H, img_emb.data() + img_next * H, (size_t)H * 2, cudaMemcpyHostToDevice, st)); ++img_next; }
    }

    // Metadata-only plan of the start VRAM (no GPU needed): trunk + state + scratch + expert tier + CUDA context.
    // Calibrated against the measured READY footprint on the PRO 6000 (see logs-nc-cuda/plan_vs_ready.txt).
    struct Plan { double ctx_gib = 0, trunk = 0, state = 0, scratch = 0, experts = 0, total = 0; bool full = true; int nslots = 0; double budget = 0; };
    Plan plan(double total_gib, double cap_gib) const {
        Plan p;
        constexpr double GIB = 1073741824.0;
        const double ctx_overhead = 0.78 * GIB;  // CUDA context + cuBLAS + loaded kernel modules (calibrated)
        double trunk = 2048;
        for (const auto& t : pack.tensors) {
            if (t.name.rfind("sq.", 0) == 0 || t.name == "tok_embeddings.weight") continue;
            const double n = (double)t.numel();
            if (t.code == ncx::C_S8_K) trunk += n * 17.0 / 16.0;
            else if (t.code == ncx::C_F32 && (t.name.find("read_logit") != std::string::npos || t.name.find("write_logit") != std::string::npos ||
                                               t.name.find("retention_logit") != std::string::npos || t.name.find("A_log") != std::string::npos ||
                                               t.name.find("dt_bias") != std::string::npos || t.name.find("router_biases") != std::string::npos))
                trunk += n * 4;
            else trunk += n * 2;
        }
        trunk += 768 * 2;  // ones768
        const ncx::Tensor* et = pack.find("tok_embeddings.weight");
        const double emb_rb = et ? (double)ncx::matrix_bytes(et->code, 1, H) : 0.0;
        double wsc_elems = 1;
        for (const auto& t : pack.tensors) if (t.code == ncx::C_S8_K && t.name != "output.weight" && t.name != "tok_embeddings.weight") wsc_elems = std::max(wsc_elems, (double)t.numel());
        double state = 0;
        int ngdp = 0, ndsa = 0;
        for (int lid : pack.layer_ids) {
            const std::string pre = "layers." + std::to_string(lid) + ".";
            if (pack.find(pre + "attention.w_gdp_in.weight")) ++ngdp;
            else if (pack.find(pre + "attention.wq.weight")) ++ndsa;
        }
        if (want_hist) state += ngdp * (double)HIST_SLOTS * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);  // nc-fastmtp: verify-window state history
        state += ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        if (!std::getenv("NCX_ELASTIC_KV")) state += ndsa * (double)max_ctx * (ATT_HD + ATT_HD + IDX_HD) * 2;  // elastic KV is mapped as the context grows
        const double T = Tmax;
        double sc = 0;
        sc += T * R * H * 4 + T * 4;
        sc += T * H * 2 * 8;                         // emb, normed, shortcut, mixer, ffn_in, ffn_out, shared_out, routed_out
        sc += T * (IDIM + 12288) * 2;                // shared_inter, dense_inter
        sc += T * (GDP_FUSED + DQ + DK + DV + DQ + DK + DV + DG + DD + DB + DG + DG) * 2;
        sc += (double)nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        sc += T * (ATT_HEADS * ATT_HD + ATT_HD + ATT_HD + ATT_HEADS * ATT_HD) * 2;
        sc += T * (H + IDX_HEADS * IDX_HD + IDX_HD + IDX_HD + IDX_HEADS) * 2;
        sc += (double)std::min(Tmax, IDX_TILE) * max_ctx * 4 + (2052.0 + max_ctx) * 4 + T * DSA_TOPK * 4;
        const double split = std::max<double>(T, 64);
        sc += split * ATT_HEADS * ATT_HD * 4 + split * ATT_HEADS * 2 * 4;
        sc += T * NEXP * 4 + T * TOPK * 8 + T * LAT * 2 * 3 + T * LAT * 4 * 2 + T * TOPK * IDIM * 4 * 2 + T * TOPK * LAT * 4;
        sc += T * H * 2;                              // final_h
        sc += (double)(want_golden ? std::min(Tmax, 128) : 1) * VOCAB * 4;
        sc += 8.0 * 12288 * 4 + (double)NEXP * 24 + (double)Tmax * TOPK * 4;
        sc += wsc_elems * (Tmax > 8 ? 2 : 0);
        sc += (double)Tmax * emb_rb;                  // device copy of the raw embedding rows
        sc += 64.0 * 1048576.0;                       // allocator slack / per-context buffers that grow with --ctx (measured +45..+105 MiB over 4K..256K)
        const double e_total = (double)pack.sec_len[4];
        p.ctx_gib = ctx_overhead / GIB;
        p.trunk = trunk / GIB;
        p.state = state / GIB;
        p.scratch = sc / GIB;
        const double budget = (cap_gib > 0 ? std::min(total_gib, cap_gib) : total_gib);
        p.budget = budget;
        const double fixed = p.ctx_gib + p.trunk + p.state + p.scratch + vision_gib_plan + mtp_gib_plan;
        const double avail = budget - fixed - acfg.reserve_gib;
        if (e_total / GIB + 0.0625 <= avail) { p.full = true; p.experts = e_total / GIB; }
        else {
            p.full = false;
            uint32_t mx = 0;
            for (auto& x : pack.experts) mx = std::max(mx, x.bytes);
            p.nslots = (int)std::min<double>((double)pack.experts.size(), std::max(0.0, avail) * GIB / (double)mx);
            p.experts = std::max(0.0, avail);  // exact-size slots: the whole budget is pool (see setup_experts)
        }
        p.total = fixed + p.experts;
        return p;
    }

    // ---- DMTP-5 speculative drafting (ncx_dmtp.inc) ----
    bool record_hist = false;
    std::function<void(int, int)> tap_cb;  // debug (ncx ident): called after each layer of an eager forward with (layer index, rows)
    bool overlap_in_graphs = false;  // the mixer on a 2nd stream inside the captured graphs of FULL mode: follows acfg.shortcut_overlap (sp-trunk: md5-identical to the 1-stream graphs); NCX_OVERLAP_GRAPH=0/1 overrides
    bool cpu_experts_on = true;  // false = pool misses are fetched and computed on the GPU only (bit-identical to a resident expert); set while drafting
    std::function<void(const char*, const void*, size_t)> sub_cb;  // debug (ncx ident): named intermediates of a layer, device pointer + bytes for all rows
    struct Mtp {
        bool loaded = false;
        ncx::Pack pack;
        Layer l;  // the MTP block: dsa, attn_norm, sc_norm, ffn_norm, gate, router_bias, down, up, shared experts
        bf16 *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
        QLin linear;
        uint8_t* d_sec4 = nullptr;
        ncx::ExpDesc* d_exp = nullptr;
        bf16 *slot_pos = nullptr, *lora_A = nullptr, *lora_B = nullptr, *w_tree = nullptr;
        std::vector<float> conf_w;
        float conf_b = 0.f;
        bf16* head = nullptr;  // [32768, 3072] bf16 (decoded MXFP4 draft head)
        std::vector<int32_t> ids32k;
        int mpos = 0;
        bf16 *pe = nullptr, *ph = nullptr, *pair = nullptr, *u0 = nullptr, *u1 = nullptr, *out = nullptr, *h_prev = nullptr, *hid4 = nullptr,
             *slot_off = nullptr, *pair1 = nullptr, *hlow = nullptr, *delta = nullptr, *qbuf = nullptr, *cproj = nullptr, *pall = nullptr;
        float* d_lg = nullptr;  // [4, 32768]
        int* d_tp = nullptr; float* d_tv = nullptr; float* d_pm = nullptr;
        int h_tp[32] = {}; float h_tv[32] = {}; float h_pm[4] = {};
        float dcut = 0.22f;
        uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
        double t_draft = 0, t_verify = 0, t_post = 0;
        NcRollbackDesc* d_rb = nullptr;
        int n_rb = 0;
        size_t rb_max = 0;
    } mtp;
    bool load_dmtp(const std::string& path);
    void mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit);
    void argmax_rows(int n, int* out);
    int spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec);

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T, bool skip_wo = false);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    double t0 = now_s();
    std::string err;
    if (std::getenv("NCX_ELASTIC_KV")) {
        CK(cudaSetDevice(0));
        kv_elastic = kv_arena.init(0, (size_t)ctx);
        std::fprintf(stderr, "[ncx] elastic KV %s (granule %.1f MiB)\n", kv_elastic ? "ON" : "unavailable: CUDA VMM not supported here, using a fixed allocation",
                     kv_arena.granule() / 1048576.0);
    }
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (!pack.have_e8p) {
        std::fprintf(stderr, "pack has no sq.e8p_tables\n");
        return false;
    }
    {
        const double ts = now_s();
        if (!pack.read_sec1(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        std::fprintf(stderr, "[ncx] Section 1 (%.2f GiB) read sequentially in %.1fs\n", pack.sec_len[1] / 1073741824.0, now_s() - ts);
    }
#if defined(STRATA_USE_HIP)
    // The pool path synchronizes the stream once per MoE layer (router ids to the host): spin-wait instead of the default blocking wait
    // (the wake-up latency of a blocking wait is paid 28 times per decoded token). NCX_SPIN=0 keeps the default.
    {
        const char* sp = std::getenv("NCX_SPIN");
        if (sp == nullptr || sp[0] != '0') (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    CK(cudaSetDevice(0));
#if defined(STRATA_USE_HIP)
    {
        const char* ek = std::getenv("NCX_ELASTIC_KV");
        elastic_kv = (ek != nullptr && ek[0] == '1') && ncx::ElasticBuf::supported(0);  // opt-in until the results match the plain allocation
        std::fprintf(stderr, "[ncx] KV cache: %s\n", elastic_kv ? "elastic (hipMemAddressReserve + 2 MiB chunks mapped as the context grows)" : "plain allocation");
    }
#endif
    {
        size_t fb0 = 0, tb0 = 0;
        ncx_mem_info(&fb0, &tb0);
        if (!arch_ready) { ncx::detect_arch(0, arch); acfg = ncx::arch_table(arch.cls); ncx::arch_vram_rules(acfg, arch); ncx::arch_apply_env(acfg); if (g_vram_reserve_mib >= 0 && vram_cap_gib <= 0) acfg.reserve_gib = g_vram_reserve_mib / 1024.0;  /* with --vram-gib the host has already taken the person's reserve out of the cap (card less reserve): counting it again cut the pool 61% on a 5070 (0 slots with vision + 128K) */ ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0); ncx::g_expert_i8 = acfg.expert_i8; ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
            ncx::set_gemm_wmma(acfg.wmma_gemm);
#endif
            ncx::set_grouped_prefill(acfg.grouped_prefill); ncx::set_bw_experts(acfg.bw_experts); ncx::set_grouped_f16(acfg.grouped_f16); ncx::set_grouped_i8(acfg.grouped_i8); ncx::arch_print(arch, acfg); arch_ready = true;
            overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
            ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0; }
        Plan p = plan(tb0 / 1073741824.0, vram_cap_gib);
        plan_total_gib = p.total;
        std::fprintf(stderr, "[ncx] PLAN: context %.2f + trunk %.2f + state %.2f + scratch %.2f + experts %.2f (%s%s) = %.2f GiB of budget %.2f GiB\n", p.ctx_gib, p.trunk,
                     p.state, p.scratch, p.experts, p.full ? "full" : "pool ", p.full ? "" : std::to_string(p.nslots).c_str(), p.total, p.budget);
    }
    CK(cudaStreamCreate(&st));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_da, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_db, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_rd, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&stp, cudaStreamNonBlocking));
    ncx::dm_init_slots(st2);
    ncx::dm_set_global(acfg.dm_global);
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pfj, cudaEventDisableTiming));
    CK(cudaMalloc(&d_pf_sink, 64));
    use_pf = std::getenv("NCX_PF") ? std::atoi(std::getenv("NCX_PF")) != 0 : (arch.cls == ncx::ArchClass::BW_BIG);
    if (use_pf && !std::getenv("NCX_PF_MODE")) pf_mode = 3;  // 1 = this layer's shared experts, 2 = the next GDP layer's w_in (PRO 6000, 400-token decode: PF off 198.2, mode 2 214.2, mode 3 217.6-221.9)
    if (use_pf && !std::getenv("NCX_PF_BLOCKS")) pf_blocks = std::max(8, arch.sm_count * 11 / 50);  // 0.22 blocks per SM: 188 SMs -> 41 (PRO 6000 sweep: b16 143, b24 175, b32 210, b40 221.9, b44 221.8, b48 217.6, b56 212.3, b64 204.5)
    if (const char* v = std::getenv("NCX_PF_BLOCKS")) { pf_blocks = std::max(1, std::atoi(v)); pf_env_blocks = true; }
    if (const char* v = std::getenv("NCX_PF_MIN_MB")) pf_min = (size_t)std::atoi(v) << 20;
    if (const char* v = std::getenv("NCX_PF_MODE")) { pf_mode = std::atoi(v); pf_env_mode = true; }
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return false; }
    cublasSetStream(cb, st);
    CK(cudaMalloc(&d_cublas_ws, 32u << 20));
    cublasSetWorkspace(cb, d_cublas_ws, 32u << 20);
    d_amax_id = dalloc<int32_t>(64);
    d_amax_val = dalloc<float>(64);
    d_e8p = dalloc<uint8_t>(2048);
    CK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));

    // ---------------- trunk ----------------
    size_t used0 = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used0 = tb - fb;  // CUDA context + cuBLAS handle
    }
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
    CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(tmax, pp_max) * emb_row_bytes));
    lm_head = up_q("output.weight", VOCAB, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    {
        std::vector<uint16_t> ones(LAT, f2bf(1.0f));
        ones768 = dalloc<bf16>(LAT);
        CK(cudaMemcpy(ones768, ones.data(), LAT * 2, cudaMemcpyHostToDevice));
    }
    int moe_slot = 0;
    for (int lid : pack.layer_ids) {
        Layer l;
        l.lid = lid;
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                g.wo = up_q(p + "attention.wo.weight", H, DG);
                g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                g.A_log = up_f32(p + "attention.decay.A_log", GDP_HEADS);
                g.dt_bias = up_f32(p + "attention.decay.dt_bias", GDP_HEADS);
                g.o_norm = up_bf16(p + "attention.o_norm.weight", 1, DG);
                g.q_conv = dalloc<bf16>((size_t)DQ * 3, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)DK * 3, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                g.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                if (kv_elastic) {
                    d.kc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    d.vc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    d.ikc = (bf16*)kv_arena.add((size_t)IDX_HD * 2);
                    if (!d.kc || !d.vc || !d.ikc) { std::fprintf(stderr, "elastic KV: address reservation failed\n"); return false; }
                } else {
                d.kc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                d.vc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                }
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_q(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_q(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
                l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        {   // L2 warm-up ranges (sp-trunk)
            auto addq = [&](const QLin& w) {
                if (w.q) { l.pf.emplace_back(w.q, (size_t)w.N * w.K); l.pf.emplace_back(w.sc, (size_t)w.N * w.K / 64 * 4); }
                else if (w.bf) l.pf.emplace_back(w.bf, (size_t)w.N * w.K * 2);
            };
            if (l.mixer == 1) { addq(l.gdp.w_in); addq(l.gdp.wo); }
            if (l.mixer == 2) { addq(l.dsa.wq); addq(l.dsa.wo); }
            if (l.ffn == 1) { addq(l.d_w1); addq(l.d_w2); }
            if (l.ffn == 2) {
                addq(l.sh_w1); addq(l.sh_w2);
                l.pf.emplace_back(l.gate, (size_t)NEXP * H * 2);
                l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    pack.release_sec1();
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- scratch ----------------
    alloc_row_scratch((size_t)Tmax);
    Tcap = Tmax;
    gdp_wy_bytes = nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
    CK(cudaMalloc(&d_gdp_wy, gdp_wy_bytes));
    d_idx_scores = dalloc<float>((size_t)std::min(Tmax, IDX_TILE) * (size_t)max_ctx);
    d_idx_topk_scratch = dalloc<uint32_t>((size_t)2052 + (size_t)max_ctx);
    logit_rows = want_golden ? std::min(Tmax, 128) : 8;
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    d_xh = dalloc<float>((size_t)8 * 12288);
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
    if (Tmax > 8) d_wscratch = dalloc<bf16>(wscratch_elems);
#if !defined(STRATA_USE_HIP)
    f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
    if (f16tc) {
        // no VRAM of its own (a pool slot is worth more on a 11-16 GB card; decode must not change): the expert activation buffers are idle while a trunk GEMM
        // runs (all on stream `st` for prefill rows; the second stream only exists for T <= 8), so the FP16 activation rows and the FP32 output tile live in them
        d_a16 = reinterpret_cast<__half*>(xs.a);  // [Tmax * TOPK * IDIM] floats >= [Tmax, 12288] halves
        c32_elems = (size_t)Tmax * TOPK * IDIM;
        d_c32 = xs.h;
    }
#endif
#if !defined(STRATA_USE_HIP)
    {
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const char* ppx = std::getenv("NCX_PP_X16");
        if (Tmax >= 32 && !(ppe && std::atoi(ppe) == 0)) use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : 1);
    }
#endif
    d_tab = dalloc<ncx::ExpDesc>(NEXP);
    CK(cudaMallocHost(&h_cpidx_pin, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_ids, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMallocHost(&h_pairs_ring, (size_t)16 * 128 * sizeof(int)));
    used_scratch = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used_scratch = tb - fb;
    }
    (void)used0;
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // upload staging is not part of the steady footprint
    setup_experts();
    reset();
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
#if defined(STRATA_USE_HIP)
    {
        // HIP leaves a sticky "invalid argument" from an unchecked probe during setup; the per-block cudaGetLastError() checks would report it as a
        // kernel failure. Report it once (NCX_STALE_ERR_TRACE=1) and clear it so the checks only see real launch errors.
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess && std::getenv("NCX_STALE_ERR_TRACE") != nullptr)
            std::fprintf(stderr, "[ncx] stale runtime error after load: %s\n", cudaGetErrorString(stale));
    }
#endif
    std::fprintf(stderr,
                 "[ncx] READY: trunk %.2f GiB + experts %.2f GiB (%s) + state %.2f GiB; GPU used %.2f GiB of %.2f GiB (plan %.2f GiB, delta %.0f MiB); load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, tier.full ? "full" : "pool", bytes_state / 1073741824.0,
                 (tb - fb) / 1073741824.0, tb / 1073741824.0, plan_total_gib, ((double)(tb - fb) / 1073741824.0 - plan_total_gib) * 1024.0,
                 now_s() - t0);
    return true;
}

void Engine::alloc_row_scratch(size_t T) {
    d_emb_raw = dalloc<uint8_t>(T * emb_row_bytes);
    d_streams = dalloc<float>(T * R * H);
    d_ids = dalloc<int>(T);
    d_emb = dalloc<bf16>(T * H);
    d_normed = dalloc<bf16>(T * H);
    d_shortcut = dalloc<bf16>(T * H);
    d_mixer = dalloc<bf16>(T * H);
    d_ffn_in = dalloc<bf16>(T * H);
    d_ffn_out = dalloc<bf16>(T * H);
    d_shared_out = dalloc<bf16>(T * H);
    d_routed_out = dalloc<bf16>(T * H);
    d_shared_inter = dalloc<bf16>(T * IDIM);
    d_dense_inter = dalloc<bf16>(T * 12288);
    d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
    d_gdp_q = dalloc<bf16>(T * DQ);
    d_gdp_k = dalloc<bf16>(T * DK);
    d_gdp_v = dalloc<bf16>(T * DV);
    d_gdp_qc = dalloc<bf16>(T * DQ);
    d_gdp_kc = dalloc<bf16>(T * DK);
    d_gdp_vc = dalloc<bf16>(T * DV);
    d_gdp_gate = dalloc<bf16>(T * DG);
    d_gdp_decay = dalloc<bf16>(T * DD);
    d_gdp_beta = dalloc<bf16>(T * DB);
    d_gdp_o = dalloc<bf16>(T * DG);
    d_gdp_onorm = dalloc<bf16>(T * DG);
    d_dsa_q = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_dsa_k = dalloc<bf16>(T * ATT_HD);
    d_dsa_v = dalloc<bf16>(T * ATT_HD);
    d_dsa_o = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_idx_qin = dalloc<bf16>(T * H);
    d_idx_q = dalloc<bf16>(T * IDX_HEADS * IDX_HD);
    d_idx_k = dalloc<bf16>(T * IDX_HD);
    d_idx_kn = dalloc<bf16>(T * IDX_HD);
    d_idx_w = dalloc<bf16>(T * IDX_HEADS);
    d_idx_topk = dalloc<int32_t>(T * DSA_TOPK);
    const size_t split_slots = std::max<size_t>(T, 256);  // nc-fastmtp: a decode window of up to 8 rows runs 32 splits each
    d_split_o = dalloc<float>(split_slots * ATT_HEADS * ATT_HD);
    d_split_ml = dalloc<float>(split_slots * ATT_HEADS * 2);
    d_router = dalloc<float>(T * NEXP);
    d_topk_ids = dalloc<int32_t>(T * TOPK);
    d_topk_wts = dalloc<float>(T * TOPK);
    d_latent = dalloc<bf16>(T * LAT);
    d_zroute = dalloc<bf16>(T * LAT);
    d_znorm = dalloc<bf16>(T * LAT);
    xs.zp = dalloc<float>(T * LAT);
    xs.zh = dalloc<float>(T * LAT);
    xs.h = dalloc<float>(T * TOPK * IDIM);
    xs.a = dalloc<float>(T * TOPK * IDIM);
    xs.y = dalloc<float>(T * TOPK * LAT);
    xs.aq = dalloc<int8_t>((size_t)T * TOPK * 8192);
    xs.as = dalloc<float>((size_t)T * TOPK * 32);
    d_final_h = dalloc<bf16>(T * H);
    d_pairs = dalloc<int>(T * TOPK);
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    if (peer_dev >= 0) { setup_experts_peer(); return; }
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    const uint64_t n4 = pack.sec_len[4];
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    const size_t reserve = (size_t)(acfg.reserve_gib * 1073741824.0) + (size_t)((vision_gib_plan + mtp_gib_plan) * 1073741824.0);
    const size_t avail = budget_total > used_now + reserve ? budget_total - used_now - reserve : 0;
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, x.bytes);
    tier.slot_bytes = max_slab;
    tier.full = (n4 + (64ull << 20) <= avail);
    // the table of every slab
    std::vector<ncx::ExpDesc> tab(total_experts);
    auto fix_flags = [&](const ncx::Expert& x) {
        // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
        // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
        // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    for (size_t i = 0; i < total_experts; ++i) {
        const ncx::Expert& x = pack.experts[i];
        tab[i].base = nullptr;
        tab[i].w2off = x.w2off;
        tab[i].c1 = x.c1;
        tab[i].c2 = x.c2;
        tab[i].flags = fix_flags(x);
    }
    h_tab_meta = tab;
    if (tier.full) {
        planned_bytes = used_now + n4;
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        // sequential large pread() into pinned buffers by 4 threads, each with its own stream (disk read overlaps the copy)
        {
            const size_t CH = 128ull << 20;
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<uint64_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
        }
        for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + (pack.experts[i].off - pack.sec_off[4]);
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
        return;
    }
    // ---- POOL ----
    // Exact-size packing: the hot slots are as large as the slab of the expert seeded into them (the pack mixes slab sizes from
    // 1680 to 3264 KiB), the scratch slots used by prefill batches stay uniform at the largest size.
    const size_t pool_bytes = avail & ~(size_t)16383;
    const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);  // slots of the largest size that would fit
    if (neq < 24) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots)\n", neq); std::exit(6); }
    tier.nscratch = std::min(std::max(acfg.scratch_min, neq / std::max(1, acfg.scratch_div)), acfg.scratch_max);
    tier.nscratch = std::min(tier.nscratch, neq / 2);
    std::vector<int> order(total_experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    const size_t hot_bytes = pool_bytes - (size_t)tier.nscratch * tier.slot_bytes;
    {
        size_t off = 0;
        int nh = 0;
        for (int g : order) {
            const uint32_t b = pack.experts[(size_t)g].bytes;
            if (off + b > hot_bytes) break;
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(b);
            off += b;
            ++nh;
        }
        tier.nhot = nh;
        for (int i = 0; i < tier.nscratch; ++i) {
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(tier.slot_bytes);
            off += tier.slot_bytes;
        }
        tier.nslots = nh + tier.nscratch;
    }
    planned_bytes = used_now + pool_bytes;
    tier.d_pool = dalloc<uint8_t>(pool_bytes, &bytes_experts);
    tier.slot_g.assign((size_t)tier.nslots, -1);
    tier.last.assign((size_t)tier.nslots, 0);
    tier.res.assign(total_experts, -1);
    tier.pin_off.assign(total_experts, -1);
    tier.miss_heat.assign(total_experts, 0);
    tier.heat.assign(total_experts, 0.f);
    for (size_t i = 0; i < total_experts; ++i) tier.heat[i] = std::max(0.25f, pack.experts[i].p_hit * 2560.0f);  // expected uses per 256 rows: 10 routed of 512 per row, p_hit normalised to 1 per layer
    CK(cudaStreamCreateWithFlags(&stc, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_cp[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming)); }
    {
        int thr = cpu_threads;
        if (thr < 0) thr = (std::thread::hardware_concurrency() >= 16) ? (int)std::min<unsigned>(16, std::thread::hardware_concurrency() / 2) : 0;
        if (cpu_threads < 0 && thr == 0 && acfg.cpu_on_pool_frac > 0 && (double)tier.nslots < acfg.cpu_on_pool_frac * (double)total_experts) thr = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));  // sp-fleet: Turing with a small pool
#if defined(STRATA_USE_HIP)
        // AMD / HIP: computing misses on the CPU only pays when the host link is slow. Measured on the R9700 (PCIe 5.0 x16, 28 GB/s pinned H2D):
        // decode 51.4 tok/s with the CPU pool off, 41.7 with 4 threads, 35.6 with 10 (a 3.2 MiB slab copy is ~0.12 ms, cheaper than a CPU expert).
        // Probe the pinned H2D bandwidth (3 x 32 MiB, host clock) and keep the CPU pool off at >= 20 GB/s. NCX_CPU_EXPERTS=<n> overrides.
        if (thr > 0 && std::getenv("NCX_CPU_EXPERTS") == nullptr && cpu_threads < 0) {
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t pb = 32u << 20;
            if (cudaMallocHost(&hp, pb) == cudaSuccess && cudaMalloc(&dp, pb) == cudaSuccess) {
                cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double t0 = now_s();
                for (int r = 0; r < 3; ++r) cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double gbs = 3.0 * pb / (now_s() - t0) / 1e9;
                std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s%s\n", gbs, gbs >= 20.0 ? " -> CPU expert pool off (copy the slab instead)" : "");
                if (gbs >= 20.0) thr = 0;
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
#endif
        // Ampere class: when the pool already holds a large share of the experts the PCIe copy path is faster than computing the misses on the CPU (3090: 90.7 vs 83.7-85.5 tok/s)
        if (cpu_threads < 0 && acfg.cpu_off_pool_frac > 0 && (double)tier.nslots >= acfg.cpu_off_pool_frac * (double)total_experts) thr = 0;
        if (cpu_threads < 0 && thr > 0 && !std::getenv("NCX_CPU_EXPERTS")) {
            // nc-vast: computing a miss on the CPU only pays when the host link is slow. On a fast link (PCIe 4 x16 / 5 x8 and up, measured
            // 22-57 GB/s: 5090, 5080, 5070 Ti, 5070, 4090, 3090 x16) copying the slab beats the CPU GEMV (4090: 93 vs 63 tok/s with the CPU path);
            // on PCIe 3 / x8 PCIe 4 (10-15 GB/s: 4070 Ti, 5060 Ti, 3090 x8) the CPU path wins by 7-13%.
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t nb = (size_t)256 << 20;
            if (acfg.cpu_off_link_gbs > 0 && cudaMallocHost(&hp, nb) == cudaSuccess && cudaMalloc(&dp, nb) == cudaSuccess) {
                cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                double best = 1e9;  // best of 5 copies: the link capability, not a momentary stall
                for (int r = 0; r < 5; ++r) {
                    const double tb = now_s();
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    best = std::min(best, now_s() - tb);
                }
                link_gbs = (double)nb / best / 1e9;
                const bool fast_link = link_gbs >= acfg.cpu_off_link_gbs;
                // sp-itl: a fast link no longer switches the CPU experts off by itself: the CPU path is timed against the copy path once the pinned RAM tier exists (below)
                if (fast_link && !(std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0)) cpu_calib = true;
                else if (fast_link) thr = 0;
                else cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
                std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts %s (off at >= %.0f GB/s)\n", link_gbs, cpu_calib ? "to be timed against the copy path" : thr > 0 ? "on" : "off", acfg.cpu_off_link_gbs);
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
        }
        if (const char* v = std::getenv("NCX_CPU_EXPERTS")) thr = std::atoi(v);
        if (const char* v = std::getenv("NCX_CPU_ADMIT")) cpu_admit = std::max(1, std::atoi(v));
        if (thr > 0) {
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign((size_t)Tmax * LAT, 0);
            h_zf.assign((size_t)Tmax * LAT, 0.f);
            h_ycpu.assign((size_t)Tmax * TOPK * LAT, 0.f);
#if defined(STRATA_USE_HIP)
            // pageable cudaMemcpyAsync is synchronous on HIP: the host would drain the stream at every CPU-expert copy. Pin the vectors (they are never resized).
            (void)cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable);
            (void)cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable);
#endif
            d_ycpu = dalloc<float>((size_t)Tmax * TOPK * LAT);
            d_cpidx = dalloc<int>((size_t)Tmax * TOPK);
            if (cpu_mapped) {
                const size_t nm = (size_t)6 * TOPK;
                if (cudaHostAlloc((void**)&h_ycpu_m, nm * LAT * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_ycpu_m, h_ycpu_m, 0) != cudaSuccess ||
                    cudaHostAlloc((void**)&h_cpidx_m, nm * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_cpidx_m, h_cpidx_m, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    cpu_mapped = false;
                }
            }
            std::fprintf(stderr, "[ncx] CPU experts: %d threads (%s), misses of decode steps are computed in place from RAM; promotion after %d misses\n", thr, cpool->isa(), cpu_admit);
        }
    }
    // pinned host copy of the hottest slabs (RAM tier); the rest is read from the mmap'd pack (page cache / SSD)
    {
        double ram_budget_gib = ram_gib;
        if (ram_budget_gib < 0) {
            const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
            // owner policy 12-19: "Full performance" keeps 2 GiB of RAM free (the host passes --ram-gib itself for "Leave room for my work", 20% of RAM free)
            const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : 2.0;
            ram_budget_gib = std::max(0.0, avail_gib - keep_gib);
#if defined(_WIN32)
            // Windows APU (Strix Halo, 890M): the GPU memory IS system RAM, a pinned tier next to the GPU's own share would starve the machine (it hung once).
            // Auto = no pinned tier there (the old behaviour); an explicit --ram-gib still wins.
            if (arch.integrated && !std::getenv("NCX_UMA_RAM_TIER")) ram_budget_gib = 0;
#endif
        }
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        uint64_t off = 0;
        std::vector<int> pinned;
        for (int g : order) {
            if (off + pack.experts[(size_t)g].bytes > budget) break;
            tier.pin_off[(size_t)g] = (int64_t)off;
            off += pack.experts[(size_t)g].bytes;
            pinned.push_back(g);
        }
        tier.pin_bytes = off;
        if (off > 0) {
            CK(cudaMallocHost(&tier.h_pin, (size_t)off));
            const int nth = 16;
            std::vector<std::thread> th;
            for (int t = 0; t < nth; ++t)
                th.emplace_back([&, t]() {
                    for (size_t i = (size_t)t; i < pinned.size(); i += nth) {
                        const ncx::Expert& x = pack.experts[(size_t)pinned[i]];
                        if (!pack.pread_all(tier.h_pin + tier.pin_off[(size_t)pinned[i]], x.off, x.bytes)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                    }
                });
            for (auto& x : th) x.join();
        }
    }
    if (cpu_calib && cpool) {
        // sp-itl: time the CPU path on real pinned slabs: a layer of a decode step misses ~2-4 experts; compare the wall time of NJ jobs (all threads, the same
        // submit/wait the layer step uses) with NJ slab copies over the measured link. The CPU path stays on if it is not slower than the copies it replaces.
        const int NJ = 3;
        std::vector<int> pick;
        for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;) if (tier.pin_off[(size_t)order[i]] >= 0 && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
        if ((int)pick.size() >= NJ) {
            std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
            for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
            std::vector<double> ts;
            double bytes = 0;
            for (int rep = 0; rep < 24; ++rep) {
                std::vector<ncx::NcxCpuExpertJob> js;
                bytes = 0;
                for (int k = 0; k < NJ; ++k) {
                    const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                    ncx::NcxCpuExpertJob j;
                    j.slab = tier.h_pin + tier.pin_off[(size_t)g];
                    j.w2off = h_tab_meta[(size_t)g].w2off;
                    j.c1 = h_tab_meta[(size_t)g].c1;
                    j.c2 = h_tab_meta[(size_t)g].c2;
                    j.flags = h_tab_meta[(size_t)g].flags;
                    j.z = zt.data() + (size_t)k * LAT;
                    j.zh = nullptr;
                    j.y = yt.data() + (size_t)k * LAT;
                    js.push_back(j);
                    bytes += pack.experts[(size_t)g].bytes;
                }
                const double t0c = now_s();
                cpool->run(js.data(), NJ);
                const double dtc = now_s() - t0c;
                if (rep >= 8) ts.push_back(dtc);  // the first reps wake the threads and touch the slabs
            }
            std::sort(ts.begin(), ts.end());
            const double t_cpu = ts[ts.size() / 2];
            const double t_copy = bytes / (link_gbs * 1e9);
            const bool keep = t_cpu <= cpu_calib_ratio * t_copy;
            std::fprintf(stderr, "[ncx] CPU expert timing: %d jobs %.0f us (median of %zu) vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): CPU experts %s (keep if <= %.2f x copy)\n", NJ, 1e6 * t_cpu, ts.size(), NJ,
                         1e6 * t_copy, bytes / 1048576.0, link_gbs, keep ? "ON" : "OFF", cpu_calib_ratio);
            if (!keep) cpool.reset();
        } else cpool.reset();
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    const int hot_slots = tier.nhot;
    for (int s = 0; s < hot_slots && s < (int)order.size(); ++s) fetch_expert(order[(size_t)s], s), tier.res[(size_t)order[(size_t)s]] = s, tier.slot_g[(size_t)s] = order[(size_t)s], tier.last[(size_t)s] = 1;
    CK(cudaStreamSynchronize(st));
    tab_dirty.assign(total_experts / NEXP, 0);
    if (early_on && !peer) {
        d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < total_experts / NEXP; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM), pinned RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, tier.pin_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

// sp-pp-pool: borrow the row scratch of a big prefill chunk from the coldest hot expert slots (see the members of Engine). Returns the chunk the caller should use.
int Engine::pp_begin(int n_tokens, int tmax) {
    if (pp_on) return pp_T;
    if (!std::getenv("NCX_PP_CHUNK") && (double)arch.vram_bytes < 10.5 * 1073741824.0) return tmax;  // sp-pp: the chunk-shrink logic was never run on an 8 GiB card (3070 etc.): cards under ~12 GB nominal keep the old prefill
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || pp_max <= tmax || n_tokens <= tmax || peer || !taps_dir.empty() || sub_cb || tier.nhot < 8) return tmax;
    static const double frac = std::getenv("NCX_PP_FRAC") ? std::atof(std::getenv("NCX_PP_FRAC")) : 0.8;  // at most this share of the hot region is borrowed
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot - 1] + tier.slot_cap[(size_t)tier.nhot - 1];
    static const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(std::getenv("NCX_PP_STAGE")) : 64;  // extra uniform staging slots for the missing experts of a layer
    const size_t extra = (size_t)std::max(0, stage_n) * tier.slot_bytes;
    int T = std::min(pp_max, n_tokens);
    size_t need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });  // the counting pass below assigns nullptr to the members: put the real ones back right after it
    for (;;) {
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)T);
        dmode = 0;
        need = arena_used + 512 + extra;
        if ((double)need <= frac * (double)hot_end || T <= 2 * tmax) break;
        T = std::max(2 * tmax, (T * 3 / 4) & ~63);
    }
    { size_t i = 0; row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; }); }
    if (T <= tmax || (double)need > frac * (double)hot_end) return tmax;
    int k = tier.nhot - 1;  // evict the tail slots [k, nhot): the largest k whose tail holds the arena
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    pp_ev.clear();
    for (int s = k; s < tier.nhot; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { pp_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    pp_evicted = tier.nhot - k;
    pp_old_nslots = tier.nslots;
    pp_old_nscratch = tier.nscratch;
    for (int i = 0; i < std::max(0, stage_n); ++i) {  // the staging slots are appended to the scratch region (uniform, never kept)
        tier.slot_off.push_back(start + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
    }
    tier.nslots += std::max(0, stage_n);
    tier.nscratch += std::max(0, stage_n);
    d_arena = tier.d_pool + start + extra;
    arena_cap = hot_end - start - extra;
    arena_used = 0;
    dmode = 2;
    alloc_row_scratch((size_t)T);
    dmode = 0;
    pp_arena_bytes = arena_used;
    pp_on = true;
    pp_T = T;
    Tcap = T;
    pp_t_begin = now_s();
    pp_fb0 = tier.fetch_bytes;
    pp_miss0 = (long)tier.misses;
    std::fprintf(stderr, "[pp-pool] prefill chunk %d (decode chunk %d): %.2f GiB of row scratch borrowed from %d hot slots (%d experts evicted, %.0f%% of the hot region), %.0f ms\n", T, tmax,
                 pp_arena_bytes / 1073741824.0, pp_evicted, (int)pp_ev.size(), 100.0 * (double)(hot_end - start) / (double)hot_end, 1e3 * (now_s() - t0));
    std::fprintf(stderr, "[pp-pool] + %d staging slots (%.2f GiB), scratch region now %d slots\n", std::max(0, stage_n), (double)extra / 1073741824.0, tier.nscratch);
    return T;
}

// give the slots back: the evicted experts are copied into the very same slots, the small row scratch is current again
void Engine::pp_end() {
    if (!pp_on) return;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    d_arena = nullptr;
    pp_on = false;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(stc));
    tier.slot_off.resize((size_t)pp_old_nslots);
    tier.slot_cap.resize((size_t)pp_old_nslots);
    tier.slot_g.resize((size_t)pp_old_nslots);
    tier.last.resize((size_t)pp_old_nslots);
    tier.nslots = pp_old_nslots;
    tier.nscratch = pp_old_nscratch;
    const size_t fb = tier.fetch_bytes;
    for (const PPEvict& v : pp_ev) {
        fetch_expert(v.g, v.slot, stc);
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
    }
    tier.fetch_bytes = fb;
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));  // everything queued on the compute stream from here on sees the restored slots
    pp_t_end = now_s();
    std::fprintf(stderr, "[pp-pool] restored %zu experts into their hot slots, %.0f ms issue (prefill %.2fs since begin)\n", pp_ev.size(), 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n", pf_gib, pf_s, pf_gib / pf_s, pf_gib * 1.073741824 / pf_s, (long)tier.misses - pp_miss0);
    pp_ev.clear();
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    const ncx::Expert& x = pack.experts[(size_t)g];
    const uint8_t* src;
    if (tier.pin_off[(size_t)g] >= 0) src = tier.h_pin + tier.pin_off[(size_t)g];
    else {
        // not in the pinned RAM tier: read the slab from the pack (page cache or SSD) through a pinned staging ring
        ++tier.ssd_reads;
        if (!tier.h_stage) {
            tier.h_stage = (uint8_t*)nullptr;
            CK(cudaMallocHost(&tier.h_stage, (size_t)Tier::NSTAGE * tier.slot_bytes));
            for (int i = 0; i < Tier::NSTAGE; ++i) CK(cudaEventCreateWithFlags(&tier.stage_ev[i], cudaEventDisableTiming));
        }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
        if (!pack.pread_all(hb, x.off, x.bytes)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], hb, x.bytes, cudaMemcpyHostToDevice, cs));
        CK(cudaEventRecord(tier.stage_ev[si], cs));
        tier.stage_used[si] = true;
        tier.fetch_bytes += x.bytes;
        return;
    }
    CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice, cs));
    tier.fetch_bytes += x.bytes;
}

// least recently used slot that is not protected (hot region only unless allow_scratch)
int Engine::pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need) {
    const int lo = hot_region ? 0 : tier.nhot;
    const int hi = hot_region ? tier.nhot : tier.nslots;
    // slots are exact-size: take the LRU slot of the same size class first, else the LRU of any slot that is large enough
    int best = -1, best_any = -1;
    uint64_t bl = ~0ull, bl_any = ~0ull;
    for (int s = lo; s < hi; ++s) {
        if (protect[(size_t)s]) continue;
        const uint32_t cap = tier.slot_cap[(size_t)s];
        if (cap < need) continue;
        const uint64_t lu = tier.last[(size_t)s];
        if (cap == need) { if (lu < bl) { bl = lu; best = s; } }
        else if (lu < bl_any) { bl_any = lu; best_any = s; }
    }
    return best >= 0 ? best : best_any;
}

// MoE routed branch in POOL mode: needs the router ids on the host
void Engine::pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    // sp-moe: a decode step (T <= 8) stages the table and the pair list in PINNED ring buffers: cudaMemcpyAsync from pageable memory is staged by the driver and
    // blocks the host for ~10-20 us each (2 per layer, 28 layers), while the GPU idles behind it. The ring is safe because the host waits for the router ids of every layer
    // (all earlier copies have run by then) and a layer makes at most 3 calls. Prefill groups keep the pageable path (several groups per layer, no wait between them).
    const bool ring = (T <= 8) && h_tab_ring != nullptr;
    std::vector<ncx::ExpDesc> tab_v;
    std::vector<int> pairs_v;
    ncx::ExpDesc* tab = nullptr;
    int* pairs = nullptr;
    int npairs = 0;
    if (ring) {
        ring_i = (ring_i + 1) & 15;
        tab = h_tab_ring + (size_t)ring_i * NEXP;
        pairs = h_pairs_ring + (size_t)ring_i * 128;
    } else {
        tab_v.assign((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        pairs_v.reserve((size_t)T * TOPK);
        tab = tab_v.data();
    }
    if (ring) for (int e = 0; e < NEXP; ++e) tab[e] = ncx::ExpDesc{nullptr, 0, 0, 0, 0};
    for (int e : experts) {
        const int g = base_g + e;
        ncx::ExpDesc d = h_tab_meta[(size_t)g];
        d.base = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]];
        tab[(size_t)e] = d;
        for (int p : by_e[(size_t)e]) { if (ring) pairs[npairs++] = p; else pairs_v.push_back(p); }
    }
    if (!ring) { pairs = pairs_v.data(); npairs = (int)pairs_v.size(); }
    CK(cudaMemcpyAsync(d_tab, tab, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pairs, pairs, (size_t)npairs * 4, cudaMemcpyHostToDevice, st));
    ncx::set_expert_rows(T);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
}

void Engine::run_moe_pool(Layer& l, int T, int phase) {
    if (phase == 2) {  // finish of a decode step whose copies were issued by phase 3: wait for them, run the experts, collect the CPU experts, combine
        if (!pp.grp.empty()) CK(cudaStreamWaitEvent(st, ev_copy, 0));
        if (!pp.res_list.empty() || !pp.grp.empty()) {
            std::vector<int> all(pp.res_list);
            all.insert(all.end(), pp.grp.begin(), pp.grp.end());
            pool_group(all, pp.by_e, pp.base_g, T);
            pp.res_list.clear();
        }
        for (int ss : pp.tmp_scratch) {  // scratch-served misses are not kept
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        pp.tmp_scratch.clear();
        if (!pp.cjobs.empty()) {
            cpool->wait();
            if (cpu_mapped && T <= 6) {  // sp-moe: the CPU experts wrote into mapped pinned memory; the scatter kernel reads it in place (no H2D behind a promotion on the copy engine)
                std::memcpy(h_cpidx_m, pp.cpair.data(), pp.cpair.size() * 4);
                ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)pp.cjobs.size(), xs.y, st);
            } else {
                CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), pp.cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
                copy_cpidx(pp.cpair);
                ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)pp.cjobs.size(), xs.y, st);
            }
        }
        ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
        pp.active = false;
        return;
    }
    const int P = T * TOPK;
    const bool decode_like = (T <= 8);
    const bool use_cpu = cpool && decode_like && cpu_experts_on;  // nc-fastmtp: off while drafting, so an expert is computed by the same kernel in a window and in a plain step
    const double ht_a = prof ? now_s() : 0;
    if (phase != 3 && phase != 5) {
        pp.early = early_on && d_tab_all && decode_like && !peer && !pool_heat && taps_dir.empty() && !sub_cb;
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu) CK(cudaMemcpyAsync(h_lat.data(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        ncx::launch_expert_prep(d_latent, T, xs, st);
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
            ncx::set_expert_rows(T);
            ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, P, TOPK, CLAMP, d_e8p, xs, st);
        }
        if (phase == 1) return;  // request only: the host waits for the ids in phase 3, after the mixer and the shared expert are queued
        if (phase == 4) {  // speculative first half (ov path): the combine is queued as if no expert missed; the host checks the ids in phase 5 and only a layer with a miss repeats it
            ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
            return;
        }
        if (pp.early) CK(cudaEventSynchronize(ev_ids));
        else CK(cudaStreamSynchronize(st));
    } else {
        CK(cudaEventSynchronize(ev_ids));
    }
    const double ht_b = prof ? now_s() : 0;
    const int base_g = l.moe_slot * NEXP;
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) { auto& v = by_e[(size_t)h_ids[p]]; if (v.empty()) pp.touched.push_back(h_ids[p]); v.push_back(p); }
    if (T > 1 && T <= 8) { w_pairs += P; w_uniq += (long)pp.touched.size(); }
    std::vector<int> resident, missing, cpu_list;
    for (int e = 0; e < NEXP; ++e) {
        if (by_e[(size_t)e].empty()) continue;
        if (tier.res[(size_t)(base_g + e)] >= 0) { resident.push_back(e); continue; }
        // a miss: computed in place on the CPU from the RAM slab; an expert that keeps missing is promoted into VRAM
        if (use_cpu && ++tier.miss_heat[(size_t)(base_g + e)] < cpu_admit) cpu_list.push_back(e);
        else { missing.push_back(e); if (use_cpu) tier.miss_heat[(size_t)(base_g + e)] = 0; }
    }
    auto run_group = [&](const std::vector<int>& experts) { pool_group(experts, by_e, base_g, T); };
    // sp-pp-pool: a prefill chunk issues the copies of its first two groups of missing experts BEFORE anything else is launched (they run on the copy engine while the mixer / the resident experts compute)
    const bool pf_pipe = !decode_like && pool_overlap && tier.nscratch >= 2 && !missing.empty();
    const int pf_half = pf_pipe ? tier.nscratch / 2 : 0, pf_sbase = tier.nslots - tier.nscratch;
    size_t pf_next = 0;
    int pf_gi = 0;
    std::vector<int> pf_grp[2];
    auto pf_issue = [&]() {  // copy group pf_gi (half pf_gi & 1 of the scratch region) on the copy stream
        const int h = pf_gi & 1;
        if (pf_next >= missing.size()) { pf_grp[h].clear(); ++pf_gi; return; }
        if (pf_gi >= 2) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));  // the compute of group pf_gi-2 has finished reading this half
        pf_grp[h].clear();
        for (int n = 0; pf_next < missing.size() && n < pf_half; ++n) {
            const int e = missing[pf_next++];
            const int g = base_g + e;
            const int s = pf_sbase + h * pf_half + n;
            static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;  // timing probe only (wrong tokens): the prefill expert uploads are skipped = the compute-only bound
            if (!nocopy) fetch_expert(g, s, stc);
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            ++tier.misses;
            ++tier.scratch_fetch;
            pf_grp[h].push_back(e);
        }
        CK(cudaEventRecord(ev_cp[h], stc));
        ++pf_gi;
    };
#if !defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }
#endif
    // resident experts first: no copies
    if (!resident.empty()) {
        for (int e : resident) { tier.last[(size_t)tier.res[(size_t)(base_g + e)]] = tier.clock++; ++tier.hits; }
        if (pp.early) {}  // already running (early launch)
        else if (phase == 3 && pool_fuse && decode_like) pp.res_list = resident;  // launched together with the promoted misses in phase 2 (one launch pair, no idle wait for the copies)
        else run_group(resident);
    }
#if defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }  // sp-hip: AMD launches the resident group first, then queues the first two copy groups (the E12 order, copies before the resident launch, cost the 7900 XT 21% of its 4K prefill)
#endif
    // CPU experts: start them now so they run while the GPU works on the resident group and the promoted misses
    std::vector<ncx::NcxCpuExpertJob>& cjobs = pp.cjobs;
    std::vector<int>& cpair = pp.cpair;
    cjobs.clear();
    cpair.clear();
    if (!cpu_list.empty()) {
        for (int i = 0; i < T * LAT; ++i) h_zf[(size_t)i] = bf2f_host(h_lat[(size_t)i]);
        for (int e : cpu_list) {
            const int g = base_g + e;
            const ncx::Expert& x = pack.experts[(size_t)g];
            const uint8_t* slab = tier.pin_off[(size_t)g] >= 0 ? tier.h_pin + tier.pin_off[(size_t)g] : pack.map + x.off;
            if (tier.pin_off[(size_t)g] < 0) ++tier.ssd_reads;
            for (int p : by_e[(size_t)e]) {
                ncx::NcxCpuExpertJob j;
                j.slab = slab;
                j.w2off = h_tab_meta[(size_t)g].w2off;
                j.c1 = h_tab_meta[(size_t)g].c1;
                j.c2 = h_tab_meta[(size_t)g].c2;
                j.flags = h_tab_meta[(size_t)g].flags;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 6) ? h_ycpu_m : h_ycpu.data()) + cjobs.size() * LAT;
                cjobs.push_back(j);
                cpair.push_back(p);
            }
            ++tier.cpu_expert_calls;
        }
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    if (phase == 3 && decode_like) {
        // decode with copy overlap: the missed experts are admitted into the hot region now and copied on the copy stream while the
        // mixer and the shared expert of this layer run; phase 2 launches them. Slots of the resident experts are protected (their
        // kernels are already queued on the compute stream and run concurrently with the copies).
        std::vector<char> protect((size_t)tier.nslots, 0);
        for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        pp.grp.clear();
        pp.tmp_scratch.clear();
        if (pool_heat) {  // decayed use counts: halve every 256 rows, +1 per use
            heat_rows += T;
            if (heat_rows >= 256) { for (float& h : tier.heat) h *= 0.5f; heat_rows = 0; }
            for (int e : resident) tier.heat[(size_t)(base_g + e)] += 1.f;
        }
        for (int e : missing) {
            const int g = base_g + e;
            const int s = pick_victim(protect, true, pack.experts[(size_t)g].bytes);
            if (s < 0) { std::fprintf(stderr, "expert pool deadlock (overlap)\n"); std::exit(7); }
            if (pool_heat) {
                tier.heat[(size_t)g] += 1.f;
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (gv >= 0 && tier.heat[(size_t)g] <= tier.heat[(size_t)gv] && ss < tier.nslots) {
                    // colder than the LRU victim: computed from a scratch slot, the pool keeps its experts
                    fetch_expert(g, ss, stc);
                    tier.res[(size_t)g] = ss;
                    tier.slot_g[(size_t)ss] = g;
                    pp.tmp_scratch.push_back(ss);
                    ++tier.misses;
                    pp.grp.push_back(e);
                    continue;
                }
            }
            protect[(size_t)s] = 1;
            if (tier.slot_g[(size_t)s] >= 0) tier.res[(size_t)tier.slot_g[(size_t)s]] = -1;
            fetch_expert(g, s, stc);
            tier.res[(size_t)g] = s;
            tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            ++tier.misses;
            pp.grp.push_back(e);
        }
        if (!pp.grp.empty()) CK(cudaEventRecord(ev_copy, stc));
        tab_flush(l.moe_slot);
        pp.base_g = base_g;
        pp.active = true;
        if (prof) { ht_sync += ht_b - ht_a; ht_host += now_s() - ht_b; ++ht_n; }
        return;
    }
    if (pf_pipe) {
        // prefill batch: the scratch region is two halves; the copy of group i+2 (copy stream) overlaps the expert compute of groups i / i+1
        int gdone = 0;
        while (gdone < pf_gi) {
            const int h = gdone & 1;
            if (!pf_grp[h].empty()) {
                CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
                run_group(pf_grp[h]);
                CK(cudaEventRecord(ev_comp[h], st));
                for (int e : pf_grp[h]) {  // scratch slots are not kept (the kernel already holds its table)
                    const int g = base_g + e;
                    const int s = tier.res[(size_t)g];
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)s] = -1;
                    tier.last[(size_t)s] = 0;
                }
            }
            ++gdone;
            if (pf_next < missing.size()) pf_issue();  // refills the half that group gdone-1 just released (the copy waits for its compute event)
        }
        missing.clear();
    }
    // missing experts: decode steps admit them into the hot region (LRU), prefill batches use the scratch region
    size_t i = 0;
    while (i < missing.size()) {
        std::vector<int> grp;
        std::vector<char> protect((size_t)tier.nslots, 0);
        const bool hot = decode_like;
        // sp-moe: with the early launch the resident experts already run on `st`; the miss copies go to the copy stream NOW (the copy engine at full rate beside the resident kernels and the
        // mixer) and the miss kernels wait for them by event. The slots of this layer's resident experts are protected (their kernels read them concurrently).
        const bool cc = hot && pp.early && miss_stc;
        if (cc) for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        const int cap = hot ? tier.nhot : tier.nscratch;
        while (i < missing.size() && (int)grp.size() < cap) {
            const int e = missing[i++];
            const int g = base_g + e;
            int s = pick_victim(protect, hot, pack.experts[(size_t)g].bytes);
            if (s < 0) { --i; break; }
            protect[(size_t)s] = 1;
            if (tier.slot_g[(size_t)s] >= 0) tier.res[(size_t)tier.slot_g[(size_t)s]] = -1;
            fetch_expert(g, s, cc ? stc : st);
            tier.res[(size_t)g] = s;
            if (hot) tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            ++tier.misses;
            if (!hot) ++tier.scratch_fetch;
            grp.push_back(e);
        }
        if (grp.empty()) { std::fprintf(stderr, "expert pool deadlock\n"); std::exit(7); }
        if (cc) {
            CK(cudaEventRecord(ev_copy, stc));
            CK(cudaStreamWaitEvent(st, ev_copy, 0));
        }
        run_group(grp);
        if (!hot) {  // scratch slots are not kept: forget them so the next batch may reuse them
            for (int e : grp) {
                const int g = base_g + e;
                const int s = tier.res[(size_t)g];
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
        }
    }
    if (!cjobs.empty()) {
        cpool->wait();
        if (cpu_mapped && T <= 6) {
            std::memcpy(h_cpidx_m, cpair.data(), cpair.size() * 4);
            ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)cjobs.size(), xs.y, st);
        } else {
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
            copy_cpidx(cpair);
            ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)cjobs.size(), xs.y, st);
        }
    }
    if (decode_like) tab_flush(l.moe_slot);
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty();
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

void Engine::reset() {
    pos = 0;
    for (auto& l : L) {
        if (l.mixer == 1) {
            CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
        }
    }
    CK(cudaStreamSynchronize(st));
    kv_trim();
    if (kv_elastic) {  // the context is empty again: give the KV memory back
        const size_t before = kv_arena.mapped_bytes();
        kv_arena.shrink(0);
        kv_logged = 0;
        if (before > 0) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: unmapped %.3f GiB (mapped now %.3f GiB); device used %.2f GiB\n", before / 1073741824.0,
                         kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
        }
    }
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo) {
    Gdp& g = l.gdp;
    pmark("g_pre");
    qlin(g.w_in, d_normed, T, d_gdp_fused);
    pmark("g_in");
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + DQ;
        pv = pk + DK;
        pg = pv + DV;
        pd = pg + DG;
        pb = pd + DD;
    } else {
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, T, st);
    }
    const bool rec = record_hist && T <= HIST_SLOTS && g.ssm_hist != nullptr;
#if !defined(STRATA_USE_HIP)
    // sp-mega: conv + recurrence + o-norm of a decode token in one launch (bit-identical; NCX_GDP_FUSE=0 = the three launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
    if (gdp_fuse && T == 1 && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)g.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, g.q_conv, g.conv_w, pk, g.k_conv, g.conv_w + (size_t)DQ * 4, pv, g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, pd, pb, g.A_log,
                        g.dt_bias, g.ssm, pg, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, g.q_conv, g.conv_w, DQ, pk, d_gdp_kc, g.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, d_gdp_vc,
                           g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                           rec ? g.v_hist : nullptr);
    pmark("g_conv");
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;  // nc-fastmtp: deterministic prefill for the identity tests
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy;
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm,
                                      d_gdp_o, T, GDP_HEADS, -1e30f, st, false, false)) {
        nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm, d_gdp_o, T, GDP_HEADS, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, rec ? g.ssm_hist : nullptr, false, false);
    }
    pmark("g_rec");
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, GDP_HEADS, GDP_V, EPS, st);
    pmark("g_onorm");
    if (skip_wo) return;
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
}

void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo) {
    qlin(d.wq, d_normed, T, d_dsa_q);
    nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H, st);
    nc_kv_cache_append(d_dsa_k, d_dsa_v, d.kc, d.vc, p0, T, ATT_HD, st, NcKvType::BF16);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    nc_idx_k_cache_append(d_idx_kn, d.ikc, p0, T, IDX_HD, st);
    const int32_t* sparse = nullptr;
    if (p0 + T > DSA_TOPK) {
        nc_bf16_linear(cb, d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H, st);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        nc_bf16_linear(cb, d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H, st);
        const bool det_topk = (p0 + T <= 8192);  // nc-fastmtp: tie-stable ordered selection (see k_topk_det); longer contexts keep the library selection + a sort
        for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
            const int tc = std::min(IDX_TILE, T - t0);
            nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                nc_device_sm_version(0) >= 80, det_topk);  // sm_80+ tensor-core indexer (the PR engine passes sm_version >= 80)
            if (det_topk) ncx::launch_topk_det(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
        }
        if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);  // nc-fastmtp: a fixed key order, so the bits do not depend on thread timing or the window
        sparse = d_idx_topk;
    }
    if (sub_cb) { sub_cb("dsa_q", d_dsa_q, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", d_idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }
    nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                     NcKvType::BF16, nc_device_sm_version(0) >= 80);  // tiled cp.async+mma MQA prefill is sm_80+ only
    if (sub_cb) sub_cb("dsa_o", d_dsa_o, (size_t)T * ATT_HEADS * ATT_HD * 2);
    if (skip_wo) return;
    qlin(d.wo, d_dsa_o, T, d_mixer);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && T <= 8) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", T, pos); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic) {
        if (!kv_arena.ensure((size_t)(pos + T))) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
        const size_t m = kv_arena.mapped_bytes();
        if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {  // one line per 128 MiB of growth
            kv_logged = m;
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] pos %d: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n", pos + T, m / 1073741824.0,
                         kv_arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
        }
    }
    pmark("start");
    kv_ensure(pos + T);
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    embed_rows(ids, T);
    nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    int bi = 0;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    bool rd_wait = false;
    auto mixer_body = [&](Layer& l) {
        if ((dbgp & 4) && l.mixer == 1) return;
        nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, false, nullptr);
        if (l.mixer == 1) run_gdp(l, T, true);
        else run_dsa(l.dsa, pos, T, true);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), T, false, l.a_write, l.a_ret, d_mixer, nullptr);
        pmark(l.mixer == 1 ? "mixer_gdp" : "mixer_dsa");
        if (sub_cb) { sub_cb("normed", d_normed, (size_t)T * H * 2); sub_cb("mixer", d_mixer, (size_t)T * H * 2); }
    };
    // sp-mega: the shared expert depends on the mixer only (it reads the POST-mixer stream); the routed output joins it in the final write.
    // With the mixer on the second stream, the shared expert chain runs there right behind it and beside the routed branch; the write
    // (routed + shared, the same nc_wide_write call the unfused qlin_write makes) follows the join. NCX_SH_EARLY=0 turns it off.
    static const bool sh_early_on = std::getenv("NCX_SH_EARLY") ? std::atoi(std::getenv("NCX_SH_EARLY")) != 0 : NCX_MEGA_DEFAULT;
    bool sh_early_done = false;
    static const bool down_par_on = std::getenv("NCX_DOWN_PAR") ? std::atoi(std::getenv("NCX_DOWN_PAR")) != 0 : NCX_MEGA_DEFAULT;
    auto shared_early = [&](Layer& l) {
        if (!sh_early_on || fuse_decode_ok(T) || (dbgp & 8)) return;
        nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
        qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
        qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out);
        sh_early_done = true;
    };
    static const bool ht_on = std::getenv("NCX_HT") != nullptr;
    static double ht_acc[8] = {};
    static long ht_cnt = 0;
    double ht_t[8] = {};
    auto hts = [&](int i) { if (ht_on && T == 1) ht_t[i] = now_s(); };
    auto tl = [&](const Layer& l, int i) {
        if (!tl_on || T != 1) return;
        const size_t li = (size_t)(&l - L.data());
        if (tl_ev.empty()) { tl_ev.resize(L.size() * 4); for (auto& e : tl_ev) CK(cudaEventCreate(&e)); tl_rec.assign(L.size(), 0); }
        CK(cudaEventRecord(tl_ev[li * 4 + (size_t)i], st));
        tl_rec[li] = 1;
    };
    auto moe_tail = [&](Layer& l, bool fr_) {
        if (fr_) nc_rmsnorm_up_fused(d_zroute, ones768, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
            nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
            nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
        }
    };
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && (!tier.full || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && pool_overlap && !ov && (T <= 8 || (pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 10.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool spec_tail = spec_on && ov && !tier.full && early_on && d_tab_all && !pool_heat && taps_dir.empty();
        // sp-trunk: L2 warm-up of the next layer's weights on a side stream (decode only), joined at the end of this layer
        const bool pfw = use_pf && T == 1 && !prof && !sub_cb && !peer;
        if (pfw) {
            CK(cudaEventRecord(ev_pf, st));
            CK(cudaStreamWaitEvent(stp, ev_pf, 0));
            const size_t li = (size_t)(&l - L.data());
            const int pfm = pf_mode;  // mode 3 / 0.22 blocks per SM in both memory modes (pool proxy, PRO 6000 at a 30 GiB cap: b32 195.2, b37 204.0, b41 203.7, b48 198.0, mode 2 b48 198.2, PF off 182.5)
            const int pfb = pf_blocks;
            // pf_mode bits: 1 = this layer's shared expert (needed after the mixer + routed chains, ~100 us from now, while the DRAM is idle),
            // 2 = the next GDP layer's input matrix + scales, 4 = the first 96 MiB of the LM head from the last layer, 16 = every range of the next layer
            // sp-mega: with the shared expert running right behind the mixer (NCX_SH_EARLY) the layer-start warm-up of its weights (bit 1) hurts: the DRAM is busy with the w_in GEMV and the routed experts (PRO 6000: all steps on 201.5 tok/s with mode 3, 233.5 with mode 2)
            const bool sh_will_early = sh_early_on && ov && !fuse_decode_ok(T);
            if ((pfm & 1) && l.ffn == 2 && !sh_will_early) {
                ncx::launch_l2_prefetch(l.sh_w1.q, (size_t)l.sh_w1.N * l.sh_w1.K, d_pf_sink, pfb, stp);
                ncx::launch_l2_prefetch(l.sh_w2.q, (size_t)l.sh_w2.N * l.sh_w2.K, d_pf_sink, pfb, stp);
            }
            if ((pfm & 2) && li + 1 < L.size() && L[li + 1].mixer == 1) {
                ncx::launch_l2_prefetch(L[li + 1].gdp.w_in.q, (size_t)L[li + 1].gdp.w_in.N * L[li + 1].gdp.w_in.K, d_pf_sink, pfb, stp);
                ncx::launch_l2_prefetch(L[li + 1].gdp.w_in.sc, (size_t)L[li + 1].gdp.w_in.N * L[li + 1].gdp.w_in.K / 64 * 4, d_pf_sink, pfb, stp);
            }
            if ((pfm & 4) && li + 1 == L.size() && lm_head.q) ncx::launch_l2_prefetch(lm_head.q, (size_t)96 << 20, d_pf_sink, pfb, stp);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            pmark("pre");
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            if (fr) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
                if (ov) { CK(cudaEventRecord(ev_fork, st)); tl(l, 0); }
                nc_route_down_fused(d_streams, l.sc_read, l.sc_norm, l.gate, l.down, d_router, d_latent, NEXP, LAT, EPS, st);
                if (ov) {
                    CK(cudaEventRecord(ev_rd, st));
                    if (!spec_tail) {  // spec_tail: the mixer is queued after the routed chain (below), so the GPU starts the routed chain without waiting for the host to launch the mixer
                        std::swap(st, st2);
                        CK(cudaStreamWaitEvent(st, ev_fork, 0));
                        rd_wait = true;
                        mixer_body(l); shared_early(l);
                        rd_wait = false;
                        CK(cudaEventRecord(ev_join, st));
                        tl(l, 1);
                        std::swap(st, st2);
                    }
                }
                nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            } else {
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, false, nullptr);
            if (ov && down_par_on && !(dbgp & 16)) {  // sp-mega: the latent down projection only needs the shortcut: run it beside the router gate + top-k
                dpar = true;
                CK(cudaEventRecord(ev_da, st));
                std::swap(st, st3);
                CK(cudaStreamWaitEvent(st, ev_da, 0));
                nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
                CK(cudaEventRecord(ev_db, st));
                std::swap(st, st3);
            }
            if (ov) {
                CK(cudaEventRecord(ev_fork, st));
                tl(l, 0);
                if (!spec_tail) {
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    mixer_body(l); shared_early(l);
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
            }
            if (!(dbgp & 16)) {
            nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, T, NEXP, H, st);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !(dbgp & 16)) nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
            if (peer) {
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
            } else if (tier.full) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1))
                ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                           d_zroute, st);
            } else if (defer_pool) {
                run_moe_pool(l, T, 1);
                hts(1);
            } else if (spec_tail) {
                // sp-moe: the routed tail (combine, norm, up projection) is queued right behind the early expert launch, BEFORE the host has looked at the ids; a layer whose ids
                // show a miss repeats combine + tail after the miss work. The mixer runs on the 2nd stream meanwhile, so the routed chain is no longer the critical path.
                run_moe_pool(l, T, 4);
                moe_tail(l, fr);
                {  // the mixer, on the 2nd stream, queued only now
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    if (fr) rd_wait = true;
                    mixer_body(l); shared_early(l);
                    rd_wait = false;
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
                run_moe_pool(l, T, 5);
                if (pp.redo) moe_tail(l, fr);
            } else {
                run_moe_pool(l, T);
            }
            if (!defer_pool) {
                pmark("moe_experts");
                if (sub_cb) { sub_cb("latent", d_latent, (size_t)T * LAT * 2); sub_cb("zroute", d_zroute, (size_t)T * LAT * 2); }
                if (!peer && !spec_tail) moe_tail(l, fr);  // peer mode joins GPU1 after the mixer and the shared expert (below) so the two overlap
                pmark("moe_norm_up");
                if (sub_cb) sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
            }
        }
        if (ov) tl(l, 2);
        if (ov) CK(cudaStreamWaitEvent(st, ev_join, 0));
        else if (l.mixer) mixer_body(l);
        hts(2);
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            qlin_write(l.d_w2, d_dense_inter, T, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
        } else if (l.ffn == 2 && sh_early_done) {
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
            hts(3);
        } else if (l.ffn == 2) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            if (sub_cb) { sub_cb("ffn_in", d_ffn_in, (size_t)T * H * 2); sub_cb("shared_inter", d_shared_inter, (size_t)T * IDIM * 2); }
            const bool late_write = defer_pool || peer;  // the routed output is produced after the shared expert: no epilogue fusion
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            hts(3);
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                pmark("moe_experts");
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
            }
            if (late_write) nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
        }
        pmark(l.ffn == 1 ? "ffn_dense" : (l.ffn == 2 ? "ffn_moe_rest" : "other"));
        hts(6);
        if (ht_on && T == 1 && l.ffn == 2 && defer_pool) {
            ht_acc[0] += ht_t[1] - ht_t[0]; ht_acc[1] += ht_t[2] - ht_t[1]; ht_acc[2] += ht_t[3] - ht_t[2]; ht_acc[3] += ht_t[4] - ht_t[3];
            ht_acc[4] += ht_t[5] - ht_t[4]; ht_acc[5] += ht_t[6] - ht_t[5]; ++ht_cnt;
            if (ht_cnt % 1792 == 0) std::fprintf(stderr, "[ht] per MoE layer (us, host clock): start->pool1 %.0f, mixer enqueue %.0f, shared enqueue %.0f, wait+classify %.0f, phase2 launch %.0f, tail %.0f\n", 1e6 * ht_acc[0] / ht_cnt, 1e6 * ht_acc[1] / ht_cnt, 1e6 * ht_acc[2] / ht_cnt, 1e6 * ht_acc[3] / ht_cnt, 1e6 * ht_acc[4] / ht_cnt, 1e6 * ht_acc[5] / ht_cnt);
        }
        if (sub_cb && l.ffn == 2) sub_cb("shared_out", d_shared_out, (size_t)T * H * 2);
        if (ov) tl(l, 3);
        if (pfw) pf_pending = true;
    };
    // T == 1 decode in FULL mode: the position-independent runs of layers (everything but the DSA layers, whose kernels take
    // the KV position as an argument) are captured once as CUDA graphs and replayed with one launch per run
    const bool graphs = use_graph && acfg.graphs && T <= acfg.graph_max_t && tier.full && (!peer || peer->use_direct(T)) && taps_dir.empty() && !prof;
    const int nl = (int)L.size();
    for (int i = 0; i < nl;) {
        if (graphs && L[(size_t)i].mixer != 2) {
            int j = i;
            while (j < nl && L[(size_t)j].mixer != 2) ++j;
            const uint64_t key = ((uint64_t)i * 1000 + (uint64_t)j) * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u);
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) run_layer(L[(size_t)k]);
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            CK(cudaGraphLaunch(ge, st));
            bi += j - i;
            i = j;
            continue;
        }
        run_layer(L[(size_t)i]);
        if (!taps_dir.empty() && pos == 0) {
            const int nt = std::min(T, 24);
            std::vector<float> h((size_t)nt * R * H);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), d_streams, h.size() * 4, cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/block_%02d.bin", taps_dir.c_str(), bi);
            FILE* f = std::fopen(fn, "wb");
            if (f) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
            if (L[(size_t)i].mixer == 2) {  // KV rows of the DSA layers (debug: elastic vs plain KV)
                const Dsa& dd = L[(size_t)i].dsa;
                const struct { const bf16* p; int w; const char* n; } kvs[] = {{dd.kc, ATT_HD, "k"}, {dd.vc, ATT_HD, "v"}, {dd.ikc, IDX_HD, "ik"}};
                for (const auto& kv : kvs) {
                    std::vector<uint16_t> hk((size_t)nt * kv.w);
                    CK(cudaMemcpy(hk.data(), kv.p, hk.size() * 2, cudaMemcpyDeviceToHost));
                    std::snprintf(fn, sizeof fn, "%s/kv_%02d_%s.bin", taps_dir.c_str(), bi, kv.n);
                    FILE* g = std::fopen(fn, "wb");
                    if (g) { std::fwrite(hk.data(), 2, hk.size(), g); std::fclose(g); }
                }
            }
        }
        if (tap_cb) tap_cb(bi, T);
        ++bi;
        cudaError_t e = cudaGetLastError();
#if defined(STRATA_USE_HIP)
        // hipBLASLt probes solutions it does not ship for the card ("Cannot find the function Cijk_...") and leaves hipErrorInvalidValue sticky in the
        // runtime; results are unaffected (checked by the golden run), so it is not a kernel failure. NCX_ERR_TRACE=1 names where it appears.
        if (e == cudaErrorInvalidValue) e = cudaSuccess;
#endif
        if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error after block %d (lid %d): %s\n", bi - 1, L[(size_t)i].lid, cudaGetErrorString(e)); std::exit(5); }
        ++i;
    }
    if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
    nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, false, nullptr);
    pmark("lastnorm");
    pflush();
    pos += T;
    if (tl_on && T == 1 && !tl_ev.empty()) {
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamSynchronize(st2));
        double mix = 0, rt = 0, tot = 0, mx = 0;
        int nlay = 0;
        for (size_t li = 0; li < L.size(); ++li) {
            if (!tl_rec[li]) continue;
            tl_rec[li] = 0;
            float a = 0, b = 0, c = 0;
            CK(cudaEventElapsedTime(&a, tl_ev[li * 4 + 0], tl_ev[li * 4 + 1]));
            CK(cudaEventElapsedTime(&b, tl_ev[li * 4 + 0], tl_ev[li * 4 + 2]));
            CK(cudaEventElapsedTime(&c, tl_ev[li * 4 + 0], tl_ev[li * 4 + 3]));
            mix += a; rt += b; tot += c; mx += std::max(a, b); ++nlay;
        }
        tl_acc[0] += mix; tl_acc[1] += rt; tl_acc[2] += tot; tl_acc[3] += mx; ++tl_n;
        if (tl_n % 64 == 0) std::fprintf(stderr, "[tl] per token over %d overlapped layers (ms): mixer chain %.3f, routed chain %.3f, max of the two %.3f, fork->layer end %.3f; the routed chain is exposed by %.3f ms (max - mixer)\n", nlay, tl_acc[0] / tl_n, tl_acc[1] / tl_n, tl_acc[3] / tl_n, tl_acc[2] / tl_n, (tl_acc[3] - tl_acc[0]) / tl_n);
    }
    if (fwd_time && T == 1) {
        static double acc = 0, gacc = 0;
        static int n = 0;
        cudaEventRecord(eb, st);
        const double th1 = now_s();
        cudaEventSynchronize(eb);
        float ms = 0;
        cudaEventElapsedTime(&ms, ea, eb);
        acc += th1 - th_fwd0;
        gacc += ms;
        if (++n % 64 == 0) std::fprintf(stderr, "[fwd-time] host enqueue %.3f ms, GPU0 forward span %.3f ms per T=1 step (%d steps)\n", 1e3 * acc / n, gacc / n, n);
    }
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
}

#include "ncx_dmtp.inc"
#include "ncx_fastmtp.inc"
#include "ncx_fastmtp_prof.inc"
#include "ncx_fastmtp_ident2.inc"
#include "ncx_spec2.inc"
#include "ncx_spec2_cmd.inc"
#include "ncx_serve.inc"
#include "ncx_tkbench.inc"
#include "ncx_peer_engine.inc"

// ---------------------------------------------------------------------------------------------
void top64(const float* row, int* ids, float* vals, float* lse) {
    static thread_local std::vector<int> idx;
    idx.resize(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::sort(idx.begin(), idx.begin() + 64, [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int i = 0; i < 64; ++i) { ids[i] = idx[i]; vals[i] = row[idx[i]]; }
    double m = vals[0], s = 0;
    for (int i = 0; i < VOCAB; ++i) s += std::exp((double)row[i] - m);
    *lse = (float)(m + std::log(s));
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), (unsigned)p.profile, p.size / 1073741824.0);
    for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

int cmd_s5check(const std::string& model) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CK(cudaSetDevice(0));
    uint8_t* d_e8p = nullptr;
    CK(cudaMalloc(&d_e8p, 2048));
    if (pk.have_e8p) CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    if (pk.s5.empty()) { std::printf("no Section 5 records\n"); return 1; }
    const float* x = (const float*)(pk.s5_blob + pk.s5_x_off);
    int bad = 0;
    for (auto& r : pk.s5) {
        const int n = r.n_elems;
        uint8_t* d_enc = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_enc, r.enc_bytes));
        CK(cudaMalloc(&d_out, (size_t)n * 4));
        CK(cudaMemcpy(d_enc, pk.s5_blob + r.enc_off, r.enc_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(r.code_id, d_enc, 1, n, false, d_e8p, d_out, 0);
        std::vector<float> dec((size_t)n);
        CK(cudaMemcpy(dec.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const uint16_t* ref16 = (const uint16_t*)(pk.s5_blob + r.dec_off);
        double maxd = 0, maxref = 0;
        for (int i = 0; i < n; ++i) {
            // fp16 -> float
            uint16_t h = ref16[i];
            uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
            if (e == 0) { float f = std::ldexp((float)m, -24); std::memcpy(&bits, &f, 4); bits |= sgn; }
            else bits = sgn | ((e + 112) << 23) | (m << 13);
            float rf;
            std::memcpy(&rf, &bits, 4);
            maxd = std::max(maxd, (double)std::fabs(rf - dec[(size_t)i]));
            maxref = std::max(maxref, (double)std::fabs(rf));
        }
        double dot = 0, doth = 0;
        std::vector<float> xh(x, x + n);
        for (int cb2 = 0; cb2 < n; cb2 += 128) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        float u = xh[cb2 + i + j], v = xh[cb2 + i + j + len];
                        xh[cb2 + i + j] = u + v;
                        xh[cb2 + i + j + len] = u - v;
                    }
            for (int i = 0; i < 128; ++i) xh[cb2 + i] *= 0.08838834764831845f;
        }
        for (int i = 0; i < n; ++i) { dot += (double)dec[(size_t)i] * x[i]; doth += (double)dec[(size_t)i] * xh[(size_t)i]; }
        const bool ok = maxd <= 2e-3 * std::max(1.0, maxref) && std::fabs(dot - r.dot_f32) < 5e-3 && std::fabs(doth - r.dot_fwht) < 5e-3;
        std::printf("%-7s code=%d n=%d max|dec-ref16|=%.3e (max|ref|=%.3f) dot=%.5f (want %.5f) dot_fwht=%.5f (want %.5f) %s\n", r.code.c_str(),
                    r.code_id, n, maxd, maxref, dot, r.dot_f32, doth, r.dot_fwht, ok ? "OK" : "MISMATCH");
        if (!ok) ++bad;
        cudaFree(d_enc);
        cudaFree(d_out);
    }
    std::printf("s5check: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

#if defined(STRATA_USE_HIP)
__global__ void k_vmm_fill(uint32_t* p, size_t n, uint32_t tag) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = tag ^ (uint32_t)(i * 2654435761u);
}
static int ncx_vmmtest() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t bytes = 2u << 20;
    constexpr int NB = 6;
    ncx::ElasticBuf eb[NB];
    for (int i = 0; i < NB; ++i) {
        if (!eb[i].reserve(0, bytes) || !eb[i].ensure(bytes)) { std::printf("buffer %d: reserve/ensure failed\n", i); return 1; }
        std::printf("buffer %d base %p\n", i, (void*)eb[i].base());
    }
    std::printf("mapped; launching fill kernels\n");
    for (int i = 0; i < NB; ++i) k_vmm_fill<<<256, 256>>>((uint32_t*)eb[i].base(), bytes / 4, 0x1000u * (i + 1));
    CK(cudaDeviceSynchronize());
    std::printf("kernels done\n");
    int bad = 0;
    for (int i = 0; i < NB; ++i) {
        std::vector<uint32_t> h(bytes / 4);
        CK(cudaMemcpy(h.data(), eb[i].base(), bytes, cudaMemcpyDeviceToHost));
        size_t nbad = 0;
        for (size_t k = 0; k < h.size(); ++k) if (h[k] != ((0x1000u * (i + 1)) ^ (uint32_t)(k * 2654435761u))) ++nbad;
        std::printf("buffer %d: %zu of %zu words wrong after kernel fill + D2H copy\n", i, nbad, h.size());
        bad += nbad != 0;
    }
    uint32_t* pa = nullptr;
    CK(cudaMalloc(&pa, bytes));
    k_vmm_fill<<<256, 256>>>(pa, bytes / 4, 0x77u);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(bytes / 4);
    CK(cudaMemcpy(h.data(), pa, bytes, cudaMemcpyDeviceToHost));
    size_t nbad = 0;
    for (size_t k = 0; k < h.size(); ++k) if (h[k] != (0x77u ^ (uint32_t)(k * 2654435761u))) ++nbad;
    std::printf("plain cudaMalloc: %zu wrong\n", nbad);
    std::printf(bad ? "VMMTEST FAIL\n" : "VMMTEST OK\n");
    return bad;
}
#endif

#include "ncx_pptest.inc"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n"); return 1; }
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    std::string predict_arg;
    int spec_arg = -1;
    bool no_mtp_arg = false, no_look_arg = false, no_pred_arg = false;
    // strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
    if (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v") {
        std::printf("xolotl-mistral-fast %s (Mistral 5 NemoChonk .strata v3.1 pack runtime, CUDA)\n", NCX_VERSION);
        return 0;
    }
    int arg_start = 2;
    std::string cmd = argv[1];
    if (cmd.rfind("--", 0) == 0) {
        arg_start = 1;
        cmd = "";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--serve") cmd = "serve";
            else if (std::string(argv[i]) == "--info" && cmd.empty()) cmd = "info";
        }
        if (cmd.empty()) { std::fprintf(stderr, "ncx: no command (use serve / --serve, --info FILE, --version)\n"); return 1; }
    }
    if (cmd == "pptest") return cmd_pptest();  // sp-pp-trunk: INT8 MMA trunk prefill GEMM unit test (no model)
    if (cmd == "gbench") return ncx::gemv_bench_main();  // trunk GEMV microbench (no model)
#if defined(STRATA_USE_HIP)
    if (cmd == "vmmtest") return ncx_vmmtest();  // elastic KV buffers: independence + kernel write / read-back
#endif
    std::string model, ids_s, prompts, out, taps, teacher_dir, dmtp_path, vision_pack, vision_mode = "auto", image_path, ids_file;
    bool info_kv = false;
    bool vision_gpu = false;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--model" || a == "--info") model = nx();
        else if (a == "--kv") info_kv = true;
        else if (a == "--ids") ids_s = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") out = nx();
        else if (a == "--teacher-dir") teacher_dir = nx();
        else if (a == "--dmtp5") dmtp_path = nx();
        else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(nx().c_str());
        else if (a == "--prefix-cache") prefix_cache_arg = std::atoi(nx().c_str());
        else if (a == "--max-ckpts") max_ckpts_arg = std::atoi(nx().c_str());
        else if (a == "--vision") vision_pack = nx();
        else if (a == "--vision-mode") vision_mode = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--taps") taps = nx();
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str());
        else if (a == "--tmax") tmax = std::atoi(nx().c_str());
        else if (a == "--vram-gib") vram_cap = std::atof(nx().c_str());
        else if (a == "--gpu-total-gib") plan_total = std::atof(nx().c_str());
        else if (a == "--ram-gib") ram_gib_arg = std::atof(nx().c_str());
        else if (a == "--vram-reserve-mib") g_vram_reserve_mib = std::atof(nx().c_str());
        else if (a == "--predict") predict_arg = nx();
        else if (a == "--spec") spec_arg = std::atoi(nx().c_str());
        else if (a == "--no-mtp") no_mtp_arg = true;
        else if (a == "--no-look") no_look_arg = true;
        else if (a == "--no-pred") no_pred_arg = true;
        else if (a == "--peer-device") peer_dev_arg = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_dev_arg = -2;
        else if (a == "--peer-staged") peer_staged_arg = true;
        else if (a == "--peer-share0") peer_share0_arg = std::atof(nx().c_str());
        else if (a == "--vram-gib1") vram_cap1 = std::atof(nx().c_str());
    }
    if (peer_dev_arg == -2) {  // --peer-auto: the next visible CUDA device (the primary is the first one CUDA lists = the fastest)
        int nd = 0;
        cudaGetDeviceCount(&nd);
        peer_dev_arg = nd >= 2 ? 1 : -1;
    }
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; if (!std::getenv("NCX_TMAX") && ai0.vram_bytes < (size_t)10 << 30) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "info") return cmd_info(model, info_kv);
    if (cmd == "plan") {
        Engine pe;
        std::string err;
        if (!pe.pack.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        pe.max_ctx = ctx;
        pe.Tmax = tmax;
        pe.want_golden = (taps == "golden");
        Engine::Plan p = pe.plan(plan_total > 0 ? plan_total : 94.97, vram_cap);
        std::printf("{\"context_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"scratch_gib\":%.3f,\"experts_gib\":%.3f,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_start_vram_gib\":%.3f,\"budget_gib\":%.2f}\n",
                    p.ctx_gib, p.trunk, p.state, p.scratch, p.experts, p.full ? "full" : "pool", p.nslots, p.total, p.budget);
        return 0;
    }
    Engine e;
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr;
    g_prof_engine = &e;
    if (e.prof) ncx::g_probe = [](const char* t) { g_prof_engine->pmark(t); };
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // Windows APU (Strix Halo / 890M): the GPU memory is system memory. A VRAM cap below what the pack needs sent the engine into POOL mode there and the first pool copy
    // failed ("unspecified launch failure", --vram-gib 30 on a 36 GiB pack); the engine takes the whole UMA budget instead (NCX_UMA_CAP=1 keeps the cap).
    if (vram_cap > 0 && !std::getenv("NCX_UMA_CAP")) {
        ncx::ArchInfo uai;
        if (ncx::detect_arch(0, uai) && uai.integrated) { std::fprintf(stderr, "[ncx] integrated GPU (unified memory): --vram-gib %.1f ignored (NCX_UMA_CAP=1 keeps it)\n", vram_cap); vram_cap = 0; }
    }
#endif
    e.vram_cap_gib = vram_cap;
    e.peer_dev = (cmd == "plan" ? -1 : peer_dev_arg);
    e.peer_staged = peer_staged_arg;
    e.peer_share0 = peer_share0_arg;
    e.vram_cap1_gib = vram_cap1;
    e.ram_gib = ram_gib_arg;
    e.want_golden = (cmd == "golden");
    e.want_hist = (cmd == "serve" && spec_arg != 0) || cmd == "spec2";  // the plan keeps room for the verify-window state history
    {
        // owner rule: the vision encoder runs on the CPU below 24 GB of VRAM (22 GiB cut: a 24 GB card reports ~23.5 GiB), on the GPU above
        size_t fb = 0, tb = 0;
        CK(cudaSetDevice(0));
        cudaMemGetInfo(&fb, &tb);
        const double budget = (vram_cap > 0 ? std::min(vram_cap, tb / 1073741824.0) : tb / 1073741824.0);
        vision_gpu = vision_mode == "gpu" || (vision_mode == "auto" && budget >= 22.0);
        if (!vision_pack.empty() && vision_gpu) e.vision_gib_plan = 1.9;
    }
    if (!dmtp_path.empty()) e.mtp_gib_plan = 1.25;
    if (!e.load(model, ctx, tmax)) return 1;
    if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) return 1;
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when at least 40% of the experts are in the VRAM pool (below that the CPU experts matter more and are kept); --spec 0|1 overrides
        const double covered = e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch) / (double)std::max<size_t>(1, e.pack.experts.size());
        g_serve_spec = spec_arg >= 0 ? spec_arg : ((covered >= 0.40 || (!e.cpool && e.acfg.spec_mtp)) ? 1 : 0);
        if (g_serve_spec) gdp_hist_setup(e);
        std::fprintf(stderr, "[ncx] serve: speculative decode %s (experts in VRAM %.0f%%)\n", g_serve_spec ? "on" : "off", 100.0 * covered);
        NcxVision vision_enc;
        NcxVision* vp = nullptr;
        if (!vision_pack.empty()) {
            std::string verr;
            const double tl = now_s();
            if (!vision_enc.load(vision_pack, vision_gpu, verr)) { std::fprintf(stderr, "vision load: %s\n", verr.c_str()); return 1; }
            std::fprintf(stderr, "[ncx] vision encoder on %s: VRAM %.2f GiB, RAM %.2f GiB (%.1fs)\n", vision_enc.on_gpu() ? "GPU" : "CPU", vision_enc.vram_bytes() / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, now_s() - tl);
            vp = &vision_enc;
        }
        return run_serve_ncx(e, tmax, prefix_cache_arg != 0, max_ckpts_arg, vp);
    }
    if (cmd == "image") {
        // image --vision VPACK [--vision-mode auto|gpu|cpu] --image PATH --ids-file F (prompt ids with the [IMG]=10 placeholders) --gen N
        if (vision_pack.empty() || image_path.empty() || ids_file.empty()) { std::fprintf(stderr, "image needs --vision, --image, --ids-file\n"); return 1; }
        std::ifstream f(ids_file);
        std::stringstream ss;
        ss << f.rdbuf();
        std::vector<int> ids = parse_ids(ss.str());
        NcxVision v;
        std::string err;
        double tl = now_s();
        if (!v.load(vision_pack, vision_gpu, err)) { std::fprintf(stderr, "vision load: %s\n", err.c_str()); return 1; }
        std::vector<float> chw;
        int ih = 0, iw = 0;
        if (!ncx_load_image_rgb(image_path, 0, 0, chw, &ih, &iw)) { std::fprintf(stderr, "cannot read image %s\n", image_path.c_str()); return 1; }
        int gh = 0, gw = 0;
        double te = now_s();
        if (!v.encode(chw.data(), ih, iw, e.img_emb, gh, gw, err)) { std::fprintf(stderr, "vision encode: %s\n", err.c_str()); return 1; }
        size_t n10 = 0;
        for (int t : ids) n10 += (t == 10);
        std::fprintf(stderr, "[ncx] vision %s: image %dx%d -> %dx%d merged grid = %d tokens in %.3fs (load %.1fs); vision VRAM %.2f GiB RAM %.2f GiB; prompt has %zu [IMG] tokens\n",
                     v.on_gpu() ? "GPU" : "CPU", ih, iw, gh, gw, gh * gw, now_s() - te, te - tl, v.vram_bytes() / 1073741824.0, v.ram_bytes() / 1073741824.0, n10);
        if (n10 != (size_t)gh * gw) { std::fprintf(stderr, "prompt [IMG] count %zu != %d image tokens\n", n10, gh * gw); return 1; }
        e.img_count = (size_t)gh * gw;
        e.img_next = 0;
        e.img_active = true;
        e.reset();
        std::vector<float> row(VOCAB);
        double t0 = now_s();
        for (size_t o = 0; o < ids.size(); o += (size_t)tmax) {
            int T = (int)std::min<size_t>((size_t)tmax, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) e.logits(T - 1, 1);
        }
        int last = e.argmax_row0();
        std::printf("prefill %zu tokens %.3fs\nIMGGEN:", ids.size(), now_s() - t0);
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            if (last == 2) break;
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        std::printf("\n");
        return 0;
    }
    if (cmd == "tkbench") return cmd_tkbench(e);
    if (cmd == "ident") return cmd_ident(e, prompts, first, gen > 0 ? gen : 4);
    if (cmd == "tprof") return cmd_tprof(e, prompts, gen > 0 ? gen : 1);
    if (cmd == "ident2") return cmd_ident2(e, prompts, first, gen > 0 ? gen : 60);
    if (cmd == "spec2") return cmd_spec2(e, prompts, first, max_prompts, gen > 0 ? gen : 128, predict_arg, no_mtp_arg, no_look_arg, no_pred_arg);
    if (cmd == "kbench") {
        // kbench: time launch_expert_pairs for T tokens x 10 experts of one codec pair class (all layers' slabs are resident in FULL mode)
        if (!e.tier.full) {
            // POOL mode (cards under the pack size): upload the 512 slabs of MoE slot 3 into a private buffer and point d_exp at them
            std::vector<ncx::ExpDesc> t3((size_t)NEXP);
            size_t tot = 0;
            std::vector<size_t> offs((size_t)NEXP);
            for (int ex = 0; ex < NEXP; ++ex) { offs[(size_t)ex] = tot; tot += (e.pack.expert(3, ex).bytes + 255) & ~(size_t)255; }
            uint8_t* dbuf = nullptr;
            CK(cudaMalloc(&dbuf, tot));
            std::vector<uint8_t> hb;
            for (int ex = 0; ex < NEXP; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                hb.resize(x.bytes);
                if (!e.pack.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "kbench: read failed\n"); return 1; }
                CK(cudaMemcpy(dbuf + offs[(size_t)ex], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                t3[(size_t)ex] = e.h_tab_meta[(size_t)(3 * NEXP + ex)];
                t3[(size_t)ex].base = dbuf + offs[(size_t)ex];
            }
            ncx::ExpDesc* dt = nullptr;
            CK(cudaMalloc(&dt, t3.size() * sizeof(ncx::ExpDesc)));
            CK(cudaMemcpy(dt, t3.data(), t3.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            e.d_exp = dt - 3 * NEXP;  // kbench indexes slot 3 only
            std::fprintf(stderr, "[kbench] pool mode: layer-3 slabs (%.2f GiB) uploaded privately\n", tot / 1073741824.0);
        }
        const int Tk = std::max(1, gen ? gen : 1);
        struct Cls { int c1, c2; const char* name; };
        const Cls classes[] = {{7, 7, "E8P/E8P"}, {7, 3, "E8P/S3"}, {3, 3, "S3/S3"}, {3, 9, "S3/MX"}, {9, 9, "MX/MX"}, {-1, -1, "mixed"}};
        for (const Cls& c : classes) {
            std::vector<int> pick;
            for (int ex = 0; ex < NEXP && (int)pick.size() < 10 * Tk; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                if (c.c1 < 0 || (x.c1 == c.c1 && x.c2 == c.c2)) pick.push_back(ex);
            }
            if ((int)pick.size() < 10 * Tk) {
                for (int ex = 0; (int)pick.size() < 10 * Tk; ++ex) pick.push_back(pick.empty() ? ex : pick[(size_t)ex % pick.size()]);
            }
            std::vector<int32_t> ids(pick.begin(), pick.begin() + 10 * Tk);
            CK(cudaMemcpy(e.d_topk_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<bf16> z((size_t)Tk * LAT);
            for (size_t i = 0; i < z.size(); ++i) { uint16_t b = f2bf(0.5f * std::sin(0.37f * (float)i)); std::memcpy(&z[i], &b, 2); }
            CK(cudaMemcpy(e.d_latent, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
            {   // int8 expert path vs the float path: relative L2 of the per-pair outputs
                const int saved = ncx::g_expert_i8;
                std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                ncx::g_expert_i8 = 0;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved > 0 ? saved : 1;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(yb.data(), e.xs.y, yb.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved;
                double worst = 0, mean = 0;
                for (size_t pi = 0; pi < ids.size(); ++pi) {
                    double nd = 0, nr = 0;
                    for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                    const double r = std::sqrt(nd / std::max(1e-30, nr));
                    worst = std::max(worst, r);
                    mean += r / (double)ids.size();
                }
                std::printf("      int8 path vs float path: per-pair relL2 mean %.4f worst %.4f\n", mean, worst);
            }
            if (Tk >= 32) {   // sp-pp: grouped prefill experts: TF32 mma (ncx_expert_grouped.inc) and INT8 mma (ncx_expert_grouped_i8.inc) vs the per-pair float kernels, plus timing
                const size_t ny = ids.size() * 768;
                std::vector<float> yref(ny), yv(ny);
                const int saved_i8 = ncx::g_expert_i8;
                ncx::set_expert_rows(Tk);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                auto run_mode = [&](int tf32_on, int i8mode, std::vector<float>& out, double* us) {
                    ncx::set_grouped_prefill(tf32_on != 0);
                    ncx::set_grouped_i8(i8mode);
                    ncx::g_expert_i8 = tf32_on ? saved_i8 : 0;
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaStreamSynchronize(e.st));
                    CK(cudaMemcpy(out.data(), e.xs.y, ny * 4, cudaMemcpyDeviceToHost));
                    cudaEvent_t g0, g1;
                    CK(cudaEventCreate(&g0)); CK(cudaEventCreate(&g1));
                    CK(cudaEventRecord(g0, e.st));
                    for (int w = 0; w < 20; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(g1, e.st));
                    CK(cudaEventSynchronize(g1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, g0, g1));
                    *us = 1000.0 * ms / 20;
                    CK(cudaEventDestroy(g0)); CK(cudaEventDestroy(g1));
                };
                double us_ref = 0;
                run_mode(0, 0, yref, &us_ref);
                std::printf("      grouped prefill T=%d per-pair float kernels: %.1f us/layer-call\n", Tk, us_ref);
                const char* nm[3] = {"TF32 grouped   ", "INT8 grouped x1 ", "INT8 grouped x16"};
                for (int m = 0; m < 3; ++m) {
                    double us = 0;
                    run_mode(1, m, yv, &us);
                    double nd = 0, nr = 0, worst = 0;
                    for (size_t pi = 0; pi < ids.size(); ++pi) {
                        double d1 = 0, r1 = 0;
                        for (int j = 0; j < 768; ++j) { const double a1 = yref[pi * 768 + j], b1 = yv[pi * 768 + j]; d1 += (a1 - b1) * (a1 - b1); r1 += a1 * a1; }
                        nd += d1; nr += r1;
                        worst = std::max(worst, std::sqrt(d1 / std::max(1e-30, r1)));
                    }
                    std::printf("      %s vs float: relL2 %.5f worst-pair %.5f, %.1f us/layer-call (%.2fx vs per-pair float)\n", nm[m], std::sqrt(nd / std::max(1e-30, nr)), worst, us, us_ref / us);
                }
                ncx::set_grouped_i8(0);
                ncx::set_grouped_prefill(true);
                ncx::g_expert_i8 = saved_i8;
            }
            if (std::getenv("NCX_KBENCH_BW") && Tk >= 32) {   // sp-pp-bw: grouped TF32 path vs the sm_120 block-scaled MXFP4 path (same pairs), relL2 and time per layer call
                ncx::set_grouped_prefill(true);
                ncx::set_expert_rows(Tk);
                std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                float tms[2] = {0, 0};
                for (int mode = 0; mode < 2; ++mode) {
                    ncx::set_bw_experts(mode == 1);
                    CK(cudaMemset(e.xs.y, 0, yb.size() * 4));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaStreamSynchronize(e.st));
                    CK(cudaMemcpy(mode ? yb.data() : ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                    cudaEvent_t t0, t1;
                    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
                    for (int w = 0; w < 3; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(t0, e.st));
                    for (int w = 0; w < 50; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(t1, e.st));
                    CK(cudaEventSynchronize(t1));
                    CK(cudaEventElapsedTime(&tms[mode], t0, t1));
                }
                double worst = 0, mean = 0;
                size_t nz = 0;
                for (size_t pi = 0; pi < ids.size(); ++pi) {
                    double nd = 0, nr = 0;
                    for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                    const double r = std::sqrt(nd / std::max(1e-30, nr));
                    worst = std::max(worst, r);
                    mean += r / (double)ids.size();
                    if (nr > 0) ++nz;
                }
                std::printf("      BW (mxf8f6f4) vs grouped TF32: per-pair relL2 mean %.4f worst %.4f (%zu/%zu pairs non-zero); time/layer-call TF32 %.1f us, BW %.1f us\n", mean, worst, nz, ids.size(), 1000.0 * tms[0] / 50, 1000.0 * tms[1] / 50);
                ncx::set_bw_experts(false);
                ncx::set_grouped_prefill(false);
            }
            uint64_t bytes = 0;
            for (int v : ids) bytes += e.pack.expert(3, v).bytes;
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            for (int w = 0; w < 5; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(a, e.st));
            const int it = 100;
            for (int w = 0; w < it; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(b, e.st));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            std::printf("kbench T=%d %-8s %zu pairs, %.2f MB of slabs: %.1f us/layer-call = %.0f GB/s\n", Tk, c.name, ids.size(), bytes / 1e6, 1000.0 * ms / it,
                        (double)bytes / (1e-3 * ms / it) / 1e9);
            {   // streaming upper bound: the same slabs read with plain 16-byte loads
                std::vector<uint32_t> nb(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) nb[i] = e.pack.expert(3, ids[i]).bytes;
                uint32_t* d_nb = nullptr;
                unsigned long long* d_sink = nullptr;
                CK(cudaMalloc(&d_nb, nb.size() * 4));
                CK(cudaMalloc(&d_sink, 8));
                CK(cudaMemcpy(d_nb, nb.data(), nb.size() * 4, cudaMemcpyHostToDevice));
                for (int bx : {8, 16, 32}) {
                    cudaEvent_t s0, s1;
                    CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
                    for (int w = 0; w < 5; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s0, e.st));
                    for (int w = 0; w < 100; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s1, e.st));
                    CK(cudaEventSynchronize(s1));
                    float sm = 0;
                    CK(cudaEventElapsedTime(&sm, s0, s1));
                    std::printf("      stream-only (16 B loads, %d blocks per slab): %.1f us = %.0f GB/s\n", bx, 10.0 * sm, (double)bytes / (1e-5 * sm) / 1e9);
                }
                CK(cudaFree(d_nb)); CK(cudaFree(d_sink));
            }
            cudaEvent_t e0, e1, e2, e3;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2)); CK(cudaEventCreate(&e3));
            float t_w1 = 0, t_w2 = 0, t_c = 0;
            const int it2 = 100;
            ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
            for (int mode = 1; mode <= 2; ++mode) {
                ncx::g_expert_mode = mode;
                float tm = 0;
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, Tk * TOPK, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    tm += a1;
                }
                (mode == 1 ? t_w1 : t_w2) = tm;
            }
            ncx::g_expert_mode = 0;
            {
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_combine(e.xs.y, e.d_topk_wts, Tk, TOPK, e.d_zroute, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    t_c += a1;
                }
            }
            std::printf("      w1 alone %.1f us, w2 alone %.1f us, combine alone %.1f us (event-timed one launch at a time)\n", 1000.0 * t_w1 / it2, 1000.0 * t_w2 / it2, 1000.0 * t_c / it2);
            (void)e2; (void)e3;
        }
        return 0;
    }
    if (cmd == "spec") {
        // spec --dmtp5 PACK --prompts prompts.json --first-prompt A --max-prompts N --gen G: plain vs DMTP-5 greedy on the same prompts
        if (!e.mtp.loaded) { std::fprintf(stderr, "spec needs --dmtp5\n"); return 1; }
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        int done = 0;
        double tp = 0, ts = 0;
        uint64_t ntp = 0, nts = 0, same = 0, cmp = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            std::vector<int> o1, o2;
            CK(cudaDeviceSynchronize());
            double t0 = now_s();
            e.spec_generate(ids, gen, o1, false);
            double t1 = now_s();
            e.mtp.cycles = e.mtp.drafted = e.mtp.accepted = e.mtp.emitted = 0;
            e.mtp.t_draft = e.mtp.t_verify = e.mtp.t_post = 0;
            e.pacc.clear();
            e.ht_sync = e.ht_host = 0; e.ht_n = 0;
            e.spec_generate(ids, gen, o2, true);
            if (e.prof) { std::fprintf(stderr, "[prof] DMTP5 run of %s: per cycle (%llu cycles)\n", id.c_str(), (unsigned long long)e.mtp.cycles); e.pprint((int)std::max<uint64_t>(1, e.mtp.cycles)); }
            double t2 = now_s();
            size_t k = 0;
            while (k < o1.size() && k < o2.size() && o1[k] == o2[k]) ++k;
            tp += t1 - t0; ts += t2 - t1; ntp += o1.size(); nts += o2.size(); same += k; cmp += std::min(o1.size(), o2.size());
            std::printf("SPEC %-18s plain %3zu tok %.3fs (%.1f t/s) | dmtp5 %3zu tok %.3fs (%.1f t/s) | same prefix %zu/%zu | cycles %llu drafted %llu accepted %llu tau %.2f\n", id.c_str(),
                        o1.size(), t1 - t0, o1.size() / (t1 - t0), o2.size(), t2 - t1, o2.size() / (t2 - t1), k, std::min(o1.size(), o2.size()),
                        (unsigned long long)e.mtp.cycles, (unsigned long long)e.mtp.drafted, (unsigned long long)e.mtp.accepted,
                        e.mtp.cycles ? (double)e.mtp.emitted / (double)e.mtp.cycles : 0.0);
            std::fflush(stdout);
        }
        std::printf("SPEC phases of the last prompt: draft %.1f ms, verify %.1f ms, post %.1f ms per cycle (%llu cycles)\n", 1e3 * e.mtp.t_draft / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_verify / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_post / std::max<uint64_t>(1, e.mtp.cycles), (unsigned long long)e.mtp.cycles);
        std::printf("SPEC TOTAL plain %.1f tok/s, dmtp5 %.1f tok/s (x%.2f), prefix agreement %.1f%%\n", ntp / tp, nts / ts, (nts / ts) / (ntp / tp), 100.0 * same / std::max<uint64_t>(1, cmp));
        return 0;
    }
    if (cmd == "longctx") {
        // longctx --prompts prompts.json --ids 131072,262144,524288,1048576 --gen 32 --ctx N [--out file.json] (nc-spark lane)
        // ONE prefill pass over a long context with checkpoints: at each size the prefill rate of the segment just done, the decode
        // rate at that depth, the elastic KV mapped (NCX_ELASTIC_KV=1) and the device's used memory; at the end reset() gives the KV back.
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "131072" : ids_s);
        auto kv_line = [&](const char* what, int at) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[long] %s at pos %d: KV mapped %.3f GiB (elastic %s), device used %.2f GiB of %.2f GiB\n", what, at,
                         e.kv_arena.mapped_bytes() / 1073741824.0, e.kv_elastic ? "on" : "off", (tb - fb) / 1073741824.0, tb / 1073741824.0);
        };
        std::string res = "[";
        e.reset();
        kv_line("start", 0);
        for (int sz : sizes) {
            if (sz > e.max_ctx) { std::fprintf(stderr, "[long] size %d exceeds --ctx %d, stopped\n", sz, e.max_ctx); break; }
            const int seg0 = e.pos;
            e.pacc.clear();
            CK(cudaDeviceSynchronize());
            const double t0 = now_s();
            double tp = t0;
            int pp = e.pos, last_t = 0;
            std::vector<int> ids((size_t)tmax);
            while (e.pos < sz) {
                const int T = std::min(tmax, sz - e.pos);
                for (int i = 0; i < T; ++i) ids[(size_t)i] = corpus[(size_t)(e.pos + i) % corpus.size()];
                e.forward(ids.data(), T);
                last_t = T;
                if (e.pos / 32768 != pp / 32768 && e.pos < sz) {
                    CK(cudaDeviceSynchronize());
                    const double tn = now_s();
                    std::fprintf(stderr, "[long] pos %d: last %d tokens at %.1f tok/s\n", e.pos, e.pos - pp, (e.pos - pp) / (tn - tp));
                    tp = tn;
                    pp = e.pos;
                }
            }
            e.logits(last_t - 1, 1);
            CK(cudaDeviceSynchronize());
            const double dt = now_s() - t0;
            const int seg_tokens = e.pos - seg0;
            std::fprintf(stderr, "[long] prefill to %d: %d tokens in %.1fs = %.1f tok/s\n", e.pos, seg_tokens, dt, seg_tokens / dt);
            if (e.prof) e.pprint(seg_tokens);
            kv_line("after prefill", e.pos);
            int last = e.argmax_row0();
            const int gen_n = gen > 0 ? gen : 32;
            const double d0 = now_s();
            for (int g = 0; g < gen_n; ++g) {
                e.forward(&last, 1);
                e.logits(0, 1);
                last = e.argmax_row0();
            }
            CK(cudaDeviceSynchronize());
            const double ddt = now_s() - d0;
            std::fprintf(stderr, "[long] decode %d tokens at depth %d: %.2f tok/s\n", gen_n, e.pos, gen_n / ddt);
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            char buf[512];
            std::snprintf(buf, sizeof buf, "%s{\"ctx\":%d,\"prefill_segment_tokens\":%d,\"prefill_s\":%.1f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"kv_mapped_gib\":%.3f,\"device_used_gib\":%.2f}",
                          res.size() > 1 ? "," : "", sz, seg_tokens, dt, seg_tokens / dt, gen_n / ddt, e.kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
            res += buf;
            if (!out.empty()) { std::ofstream o(out); o << res << "]\n"; }
        }
        res += "]";
        if (!out.empty()) { std::ofstream o(out); o << res << "\n"; }
        std::printf("%s\n", res.c_str());
        e.reset();
        kv_line("after reset", 0);
        return 0;
    }
    if (cmd == "bench") {
        // bench --prompts prompts.json --prefill 4096,32768 --gen 128 [--json out.json] : prefill tok/s at each size, decode tok/s
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "4096" : ids_s);
        const bool deep_decode = std::getenv("NCX_BENCH_DEEP") && std::atoi(std::getenv("NCX_BENCH_DEEP")) != 0;
        std::vector<float> row(VOCAB);
        std::string res = "{";
        char buf[512];
        auto stats_now = [&](double& hit) {
            const uint64_t tot = e.tier.hits + e.tier.misses;
            hit = e.tier.full ? 1.0 : (tot ? (double)e.tier.hits / (double)tot : 0.0);
        };
        std::vector<std::pair<int, double>> pf;
        for (int sz : sizes) {
            std::vector<int> ids((size_t)sz);
            for (int i = 0; i < sz; ++i) ids[(size_t)i] = corpus[(size_t)i % corpus.size()];
            e.reset();
            CK(cudaDeviceSynchronize());
            e.pacc.clear();
            double t0 = now_s();
            const int ppc = e.pp_begin(sz, tmax);
            for (int o = 0; o < sz; o += ppc) {
                int T = std::min(ppc, sz - o);
                e.forward(ids.data() + o, T);
                if (o + T == sz) { e.logits(T - 1, 1); }
            }
            e.pp_end();  // the restore of the borrowed slots is part of the prefill time
            CK(cudaDeviceSynchronize());
            double dt = now_s() - t0;
            pf.emplace_back(sz, sz / dt);
            std::fprintf(stderr, "[bench] prefill %d tokens: %.2fs = %.1f tok/s\n", sz, dt, sz / dt);
            if (e.prof) { e.pflush(); std::fprintf(stderr, "[prof] prefill %d tokens (per token):\n", sz); e.pprint(sz); e.pacc.clear(); }  // sp-pp-trunk: NCX_PROF=1 also reports the prefill phases
            if (deep_decode && sz == sizes.back()) {  // NCX_BENCH_DEEP=1: keep the cache of the last prefill and decode from its end
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        // decode: continue greedily from the first prompt (or, with NCX_BENCH_DEEP=1, from the end of the last prefill = decode at depth)
        if (!deep_decode) e.reset();
        if (!deep_decode) {
            std::vector<int> ids;
            for (auto& v : j.arr[0].get("ids")->arr) ids.push_back((int)v.i64());
            e.forward(ids.data(), (int)ids.size());
            e.logits((int)ids.size() - 1, 1);
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        }
        int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        e.tier.hits = e.tier.misses = e.tier.fetch_bytes = e.tier.ssd_reads = 0;
        e.pacc.clear();
        e.hp_sync = e.hp_logic = 0;
        double t0 = now_s();
        for (int g = 0; g < gen; ++g) {
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        double dt = now_s() - t0, hit = 0;
        e.pprint(gen);
        stats_now(hit);
        std::fprintf(stderr, "[bench] decode %d tokens: %.2fs = %.2f tok/s (expert hit rate %.3f, fetched %.2f GiB, SSD reads %llu)\n", gen, dt, gen / dt, hit,
                     e.tier.fetch_bytes / 1073741824.0, (unsigned long long)e.tier.ssd_reads);
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        double ram_used = 0;
        {
            std::ifstream st("/proc/self/status");
            std::string k;
            while (std::getline(st, k)) if (k.rfind("VmRSS:", 0) == 0) ram_used = std::atof(k.c_str() + 6) / 1048576.0;
        }
        res += "\"prefill_tok_s\":{";
        for (size_t i = 0; i < pf.size(); ++i) { std::snprintf(buf, sizeof buf, "%s\"%d\":%.1f", i ? "," : "", pf[i].first, pf[i].second); res += buf; }
        std::snprintf(buf, sizeof buf, "},\"decode_tok_s\":%.2f,\"decode_tokens\":%d,\"vram_used_gib\":%.2f,\"ram_used_gib\":%.2f,\"ssd_reads\":%s,\"ssd_read_count\":%llu,\"expert_hit_rate\":%.4f,\"expert_mode\":\"%s\",\"expert_bytes_fetched_decode_gib\":%.3f,\"max_ctx\":%d,\"tmax\":%d}",
                      gen / dt, gen, (tb - fb) / 1073741824.0, ram_used, e.tier.ssd_reads ? "true" : "false", (unsigned long long)e.tier.ssd_reads, hit,
                      e.tier.full ? "full" : "pool", e.tier.fetch_bytes / 1073741824.0, ctx, tmax);
        res += buf;
        std::printf("%s\n", res.c_str());
        if (!out.empty()) { std::ofstream fo(out); fo << res << "\n"; }
        return 0;
    }
    if (cmd == "gen") {
        // gen --prompts prompts.json --first-prompt A --max-prompts N --gen G : greedy continuation of the rendered prompts
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<float> row(VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            e.reset();
            double t0 = now_s();
            const int ppc = e.pp_begin((int)ids.size(), tmax);
            for (size_t o = 0; o < ids.size(); o += (size_t)ppc) {
                int T = (int)std::min<size_t>((size_t)ppc, ids.size() - o);
                e.forward(ids.data() + o, T);
                if (o + T == ids.size()) {
                    e.logits(T - 1, 1);
                    CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                }
            }
    double t1 = now_s();
            int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            std::vector<int> outv;
            for (int g = 0; g < gen; ++g) {
                outv.push_back(last);
                if (last == 2) break;  // </s>
                e.forward(&last, 1);
                e.logits(0, 1);
            last = e.argmax_row0();
            }
            double t2 = now_s();
            std::printf("GEN %s prefill %zu tok %.3fs | decode %zu tok %.3fs (%.1f tok/s) :", id.c_str(), ids.size(), t1 - t0, outv.size(), t2 - t1,
                        outv.size() / std::max(1e-9, t2 - t1));
            for (int t : outv) std::printf(" %d", t);
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    if (cmd == "run" || cmd == "dumptaps") {
        std::vector<int> ids = parse_ids(ids_s);
        double t0 = now_s();
        std::vector<float> row(VOCAB);
        int last = 0;
        const int ppc = e.pp_begin((int)ids.size(), tmax);
        for (size_t o = 0; o < ids.size(); o += (size_t)ppc) {
            int T = (int)std::min<size_t>((size_t)ppc, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) {
                e.logits(T - 1, 1);
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
    double t1 = now_s();
        std::printf("prefill %zu tokens: %.3fs (%.1f tok/s)\n", ids.size(), t1 - t0, ids.size() / (t1 - t0));
        std::printf("gen:");
        double tg = now_s();
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            std::fflush(stdout);
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", gen, now_s() - tg, gen / (now_s() - tg));
        else std::printf(" %d\n", last);
        return 0;
    }
    if (cmd == "golden") {
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        { std::error_code ec; std::filesystem::create_directories(out, ec); if (ec) { std::fprintf(stderr, "cannot create output dir: %s\n", ec.message().c_str()); return 1; } }
        std::vector<float> host((size_t)e.logit_rows * VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            std::vector<int> teach;  // teacher top-64 ids per position (teacher-forced KL)
            if (!teacher_dir.empty()) {
                FILE* ft = std::fopen((teacher_dir + "/" + id + ".tids.bin").c_str(), "rb");
                if (!ft) { std::fprintf(stderr, "no teacher file for %s, skipped\n", id.c_str()); continue; }
                int tn = 0;
                if (std::fread(&tn, 4, 1, ft) != 1) return 1;
                ids.assign((size_t)tn, 0);
                teach.assign((size_t)tn * 64, 0);
                if (std::fread(ids.data(), 4, (size_t)tn, ft) != (size_t)tn || std::fread(teach.data(), 4, (size_t)tn * 64, ft) != (size_t)tn * 64) return 1;
                std::fclose(ft);
            }
            double t0 = now_s();
            e.reset();
            const int n = (int)ids.size();
            std::vector<int> tids((size_t)n * 64);
            std::vector<float> tvals((size_t)n * 64), tlse((size_t)n), tat((size_t)n * 64, 0.f);
            const int ppc = e.pp_begin(n, tmax);
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                for (int r0 = 0; r0 < T; r0 += e.logit_rows) {
                    const int m = std::min(e.logit_rows, T - r0);
                    e.logits(r0, m);
                    CK(cudaMemcpy(host.data(), e.d_logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
                    std::vector<std::thread> th;
                    const int nth = 16;
                    for (int t = 0; t < nth; ++t)
                        th.emplace_back([&, t]() {
                            for (int r = t; r < m; r += nth) {
                                const int gi = o + r0 + r;
                                top64(host.data() + (size_t)r * VOCAB, &tids[(size_t)gi * 64], &tvals[(size_t)gi * 64], &tlse[(size_t)gi]);
                                if (!teach.empty())
                                    for (int k = 0; k < 64; ++k) tat[(size_t)gi * 64 + k] = host[(size_t)r * VOCAB + teach[(size_t)gi * 64 + k]];
                            }
                        });
                    for (auto& x : th) x.join();
                }
            }
            std::string fn = out + "/" + id + ".bin";
            FILE* fo = std::fopen(fn.c_str(), "wb");
            std::fwrite(&n, 4, 1, fo);
            for (int p = 0; p < n; ++p) {
                std::fwrite(&tlse[(size_t)p], 4, 1, fo);
                std::fwrite(&tids[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tvals[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tat[(size_t)p * 64], 4, 64, fo);
            }
            std::fclose(fo);
            std::fprintf(stderr, "[golden] %s: %d positions in %.1fs -> %s\n", id.c_str(), n, now_s() - t0, fn.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
