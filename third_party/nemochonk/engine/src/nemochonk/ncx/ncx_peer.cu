// ncx_peer.cu - two-GPU routed experts for ncx (see ncx_peer.hpp)
#include "ncx_peer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <thread>

namespace ncx {

namespace {

#define PCK(x)                                                                                         \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            char b_[512];                                                                              \
            std::snprintf(b_, sizeof b_, "CUDA %s at %s:%d: %s", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            err = b_;                                                                                  \
            return false;                                                                              \
        }                                                                                              \
    } while (0)
#define PCK_FATAL(x)                                                                                   \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "[ncx-peer] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

// Same arithmetic and order as k_expert_combine (ncx_kernels.cu): acc = fma(y[k], w[k], acc) for k = 0..9, rounded to bf16;
// the row of pair (t,k) comes from the peer landing buffer when the peer owns the expert, from this card's rows otherwise.
__global__ void k_combine_peer(const float* __restrict__ y0, const float* __restrict__ yp, const int32_t* __restrict__ ids,
                               const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float* src = own1[ids[p]] ? yp : y0;
            acc = fmaf(src[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

// ---- direct mode: mailbox in pinned host memory, flags polled inside kernels ----
struct Mailbox {
    uint32_t in_flag;  uint32_t pad0[31];   // written by the primary: call number whose inputs are ready
    uint32_t out_flag; uint32_t pad1[31];   // written by the peer: call number whose rows are ready
    int32_t ids[8 * 10];
    uint16_t lat[8 * 768];
    float y[8 * 10 * 768];
    unsigned long long dbg[64][8];  // NCX_PEER_TIME: globaltimer stamps per call (seq % 64), see the kernels below
};
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
// .acquire / .release need sm_70+ (PTX ISA); Pascal (sm_6x) falls back to volatile accesses + a system fence (nc-vast2)
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
// primary: publish ids + latent of this call
__global__ void k_pm_send(Mailbox* mb, const uint32_t* c0, const int32_t* ids, const uint16_t* lat, int T) {
    volatile int32_t* mi = mb->ids;
    volatile uint16_t* ml = mb->lat;
    const unsigned long long t0 = gtimer();
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) mi[i] = ids[i];
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_rel(&mb->in_flag, *c0 + 1);
        const unsigned s = (*c0 + 1) & 63;
        mb->dbg[s][0] = t0;
        mb->dbg[s][1] = gtimer();
    }
}
// peer: wait for the inputs of this call and copy them to local buffers
__global__ void k_pm_recv(Mailbox* mb, const uint32_t* c1, int32_t* ids, uint16_t* lat, int T) {
    __shared__ uint32_t want;
    if (threadIdx.x == 0) {
        want = *c1 + 1;
        mb->dbg[want & 63][4] = gtimer();
        while (ld_acq(&mb->in_flag) < want) {}
        __threadfence_system();
        mb->dbg[want & 63][5] = gtimer();
    }
    __syncthreads();
    const volatile int32_t* mi = mb->ids;
    const volatile uint16_t* ml = mb->lat;
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) ids[i] = mi[i];
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) lat[i] = ml[i];
    __syncthreads();
    if (threadIdx.x == 0) mb->dbg[want & 63][6] = gtimer();
}
// peer: publish the rows of the pairs it owns, then the flag; advance the call counter
__global__ void k_pm_store(Mailbox* mb, uint32_t* c1, const ExpDesc* tab, const int32_t* ids, const float* y, int T) {
    volatile float* my = mb->y;
    for (int p = 0; p < T * 10; ++p) {
        if (tab[ids[p]].base == nullptr) continue;
        for (int j = threadIdx.x; j < 768; j += blockDim.x) my[(size_t)p * 768 + j] = y[(size_t)p * 768 + j];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t w = *c1 + 1;
        st_rel(&mb->out_flag, w);
        mb->dbg[w & 63][7] = gtimer();
        *c1 = w;
    }
}
// primary: wait for the peer rows of this call, combine in k order exactly like k_expert_combine
__global__ void k_pm_combine(Mailbox* mb, const uint32_t* c0, const float* __restrict__ y0, const int32_t* __restrict__ ids,
                             const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10, __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) {
        const uint32_t want = *c0 + 1;
        const unsigned long long ts = gtimer();
        while (ld_acq(&mb->out_flag) < want) {}
        __threadfence_system();
        if (blockIdx.x == 0) { mb->dbg[want & 63][2] = ts; mb->dbg[want & 63][3] = gtimer(); }
    }
    __syncthreads();
    const volatile float* my = mb->y;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float v = own1[ids[p]] ? my[p * 768 + j] : y0[p * 768 + j];
            acc = fmaf(v, wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_pm_inc(uint32_t* c) { *c += 1; }

}  // namespace

// ---------------------------------------------------------------------------------------------
// planner
// ---------------------------------------------------------------------------------------------
bool peer_plan_owner(const Pack& pack, const uint64_t cap[2], double s0, PeerPlan& out, std::string& err) {
    const int n_moe = (int)pack.moe_ids.size(), n_exp = pack.n_experts;
    out.n_moe = n_moe;
    out.n_exp = n_exp;
    if (n_moe <= 0 || n_exp <= 0 || pack.experts.size() != (size_t)n_moe * (size_t)n_exp) { err = "peer plan: bad expert directory"; return false; }
    if (!(s0 > 0.0 && s0 < 1.0)) { err = "peer plan: share must be in (0,1)"; return false; }
    double total = 0;
    for (const auto& x : pack.experts) total += (double)x.bytes;
    if ((double)cap[0] + (double)cap[1] < total) { err = "peer plan: the two cards cannot hold all experts"; return false; }
    out.owner.assign((size_t)n_moe * n_exp, 0);
    const double w[2] = {s0, 1.0 - s0};
    double used[2] = {0, 0}, heat_sum[2] = {0, 0}, share_acc = 0, worst = 0;
    std::vector<int> order((size_t)n_exp);
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double B = 0, H = 0;
        std::vector<double> heat((size_t)n_exp);
        for (int e = 0; e < n_exp; ++e) { B += ex[e].bytes; heat[(size_t)e] = ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0; H += heat[(size_t)e]; }
        if (H <= 0.0) { for (auto& h : heat) h = 1.0; H = (double)n_exp; }
        const double quota[2] = {(double)cap[0] * B / total, (double)cap[1] * B / total};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (heat[(size_t)a] != heat[(size_t)b]) return heat[(size_t)a] > heat[(size_t)b];
            if (ex[a].bytes != ex[b].bytes) return ex[a].bytes > ex[b].bytes;
            return a < b;
        });
        double lh[2] = {0, 0}, lb[2] = {0, 0};
        for (int e : order) {
            const double b = ex[e].bytes, h = heat[(size_t)e];
            int best = -1;
            double bs = 1e300;
            for (int r = 0; r < 2; ++r) {
                if (lb[r] + b > quota[r] + 1e-6) continue;
                const double sc = (lh[r] + h) / (w[r] * H);
                if (sc < bs) { bs = sc; best = r; }
            }
            if (best < 0) best = (quota[0] - lb[0] >= quota[1] - lb[1]) ? 0 : 1;  // granularity: the card with more room left
            out.owner[(size_t)m * n_exp + e] = (uint8_t)best;
            lh[best] += h;
            lb[best] += b;
        }
        for (int r = 0; r < 2; ++r) { used[r] += lb[r]; heat_sum[r] += lh[r] / H; }
        share_acc += lh[0] / H;
        worst = std::max(worst, std::fabs(lh[0] / H - s0));
    }
    // repair: a card over its global capacity gives its coldest experts to the other one
    for (int r = 0; r < 2; ++r) {
        if (used[r] <= (double)cap[r]) continue;
        std::vector<int> mine;
        for (size_t g = 0; g < pack.experts.size(); ++g) if (out.owner[g] == r) mine.push_back((int)g);
        std::sort(mine.begin(), mine.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit < pack.experts[(size_t)b].p_hit; });
        for (int g : mine) {
            if (used[r] <= (double)cap[r]) break;
            const double b = pack.experts[(size_t)g].bytes;
            if (used[1 - r] + b > (double)cap[1 - r]) continue;
            out.owner[(size_t)g] = (uint8_t)(1 - r);
            used[r] -= b;
            used[1 - r] += b;
        }
        if (used[r] > (double)cap[r]) { err = "peer plan: capacity repair failed"; return false; }
    }
    out.bytes[0] = (uint64_t)used[0];
    out.bytes[1] = (uint64_t)used[1];
    out.heat[0] = heat_sum[0] / n_moe;
    out.heat[1] = heat_sum[1] / n_moe;
    out.share0 = share_acc / n_moe;
    out.worst_layer_share0_err = worst;
    return true;
}

// ---------------------------------------------------------------------------------------------
// PeerExperts
// ---------------------------------------------------------------------------------------------
PeerExperts::~PeerExperts() {
    if (!inited_) return;
    if (timing_) {  // NCX_PEER_TIME=1 (needs NCX_NO_GRAPH=1): send -> combine time of each layer of the last step
        cudaSetDevice(dev0_);
        cudaDeviceSynchronize();
        double tot = 0;
        for (int s = 0; s < n_moe_; ++s) {
            float ms = 0;
            if (tev_[0][s] && tev_[1][s] && cudaEventElapsedTime(&ms, tev_[0][s], tev_[1][s]) == cudaSuccess) tot += ms;
            float m1 = 0;
            if (tev1_[0][s] && tev1_[1][s]) cudaEventElapsedTime(&m1, tev1_[0][s], tev1_[1][s]);
            std::fprintf(stderr, "[peer-time] layer %2d send->combine %.3f ms, peer expert kernels %.3f ms\n", s, ms, m1);
        }
        std::fprintf(stderr, "[peer-time] sum %.3f ms\n", tot);
        if (mb_) {
            Mailbox* m = (Mailbox*)mb_;
            std::vector<int> ord(64);
            for (int i = 0; i < 64; ++i) ord[(size_t)i] = i;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return m->dbg[a][0] < m->dbg[b][0]; });
            std::fprintf(stderr, "[peer-time] direct handshake, us (GPU0: send, gap send->combine, wait in combine | GPU1: idle before in_flag, recv copy, experts+store | gap to previous send)\n");
            unsigned long long prev = 0;
            for (int i : ord) {
                const unsigned long long* d = (const unsigned long long*)m->dbg[i];
                if (!d[0]) continue;
                std::fprintf(stderr, "[peer-time]  %7.1f %8.1f %8.1f | %8.1f %6.1f %8.1f | %8.1f\n", (d[1] - d[0]) / 1e3, (d[2] - d[1]) / 1e3, (d[3] - d[2]) / 1e3,
                             (d[5] - d[4]) / 1e3, (d[6] - d[5]) / 1e3, (d[7] - d[6]) / 1e3, prev ? (d[0] - prev) / 1e3 : 0.0);
                prev = d[0];
            }
        }
    }
    cudaSetDevice(dev1_);
    cudaStreamSynchronize(s1_);
    cudaFree(d_sec1_); cudaFree(d_tab1_); cudaFree(d_e8p1_); cudaFree(d_ids1_); cudaFree(d_lat1_);
    cudaFree(xs1_.h); cudaFree(xs1_.y);
    cudaEventDestroy(ev_out_);
    cudaStreamDestroy(s1_);
    cudaSetDevice(dev0_);
    cudaFree(d_sec0_); cudaFree(d_tab0_); cudaFree(d_own1_); cudaFree(d_yp0_);
    if (h_disp_) cudaFreeHost(h_disp_);
    if (h_ret_) cudaFreeHost(h_ret_);
    cudaEventDestroy(ev_in_); cudaEventDestroy(ev_yp_); cudaEventDestroy(ev_merge_);
    cudaStreamDestroy(s0c_);
}

bool PeerExperts::init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err) {
    dev0_ = dev0;
    dev1_ = dev1;
    tmax_ = tmax;
    n_exp_ = pack.n_experts;
    n_moe_ = (int)pack.moe_ids.size();
    int ndev = 0;
    PCK(cudaGetDeviceCount(&ndev));
    if (dev1 < 0 || dev1 >= ndev || dev1 == dev0) { err = "peer device " + std::to_string(dev1) + " is not a second visible CUDA device"; return false; }
    int c01 = 0, c10 = 0;
    PCK(cudaDeviceCanAccessPeer(&c01, dev0, dev1));
    PCK(cudaDeviceCanAccessPeer(&c10, dev1, dev0));
    p2p_ = c01 && c10 && !force_staged;
    if (const char* v = std::getenv("NCX_PEER_STAGED")) if (std::atoi(v)) p2p_ = false;
    if (p2p_) {
        PCK(cudaSetDevice(dev0));
        cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        PCK(cudaSetDevice(dev1));
        e = cudaDeviceEnablePeerAccess(dev0, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        cudaGetLastError();
    }
    sz_ids_ = (size_t)tmax * 10 * 4;
    sz_lat_ = (size_t)tmax * 768 * 2;
    sz_y_ = (size_t)tmax * 10 * 768 * 4;
    // ---- peer card ----
    PCK(cudaSetDevice(dev1));
    PCK(cudaFree(0));
    PCK(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_out_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_e8p1_, 2048));
    PCK(cudaMemcpy(d_e8p1_, pack.e8p, 2048, cudaMemcpyHostToDevice));
    PCK(cudaMalloc(&d_ids1_, sz_ids_));
    PCK(cudaMalloc(&d_lat1_, sz_lat_));
    PCK(cudaMalloc(&xs1_.h, (size_t)tmax * 10 * 4096 * 4));
    PCK(cudaMalloc(&xs1_.y, sz_y_));
    // ---- primary ----
    PCK(cudaSetDevice(dev0));
    PCK(cudaStreamCreateWithFlags(&s0c_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_in_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_yp_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_merge_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_yp0_, sz_y_));
    if (!p2p_) {
        PCK(cudaHostAlloc((void**)&h_disp_, sz_ids_ + sz_lat_, cudaHostAllocPortable));
        PCK(cudaHostAlloc((void**)&h_ret_, sz_y_, cudaHostAllocPortable));
    }
    // direct-mode mailbox (pinned, mapped, visible to both cards) and the per-card call counters
    direct_ = true;
    if (const char* v = std::getenv("NCX_PEER_DIRECT")) if (!std::atoi(v)) direct_ = false;
    if (tmax < kDirectMaxT) direct_ = false;
    timing_ = std::getenv("NCX_PEER_TIME") != nullptr;
    if (direct_) {
        PCK(cudaHostAlloc(&mb_, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(mb_, 0, sizeof(Mailbox));
        PCK(cudaMalloc(&d_c0_, 4));
        PCK(cudaMemset(d_c0_, 0, 4));
        PCK(cudaSetDevice(dev1));
        PCK(cudaMalloc(&d_c1_, 4));
        PCK(cudaMemset(d_c1_, 0, 4));
        PCK(cudaSetDevice(dev0));
    }
    inited_ = true;
    return true;
}

void PeerExperts::begin_token(int T, float clamp) {
    if (!use_direct(T)) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    Mailbox* mb1 = nullptr;
    PCK_FATAL(cudaHostGetDevicePointer((void**)&mb1, mb_, 0));
    cudaGraphExec_t ge = (cudaGraphExec_t)gexec1_[T];
    if (!ge) {
        cudaGraph_t gr = nullptr;
        PCK_FATAL(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal));
        for (int slot = 0; slot < n_moe_; ++slot) {
            k_pm_recv<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_ids1_, (uint16_t*)d_lat1_, T);
            xs1_.z = d_lat1_;
            { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
              set_expert_rows(T);
              launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
              g_probe = pr_; }
            k_pm_store<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_tab1_ + (size_t)slot * n_exp_, d_ids1_, xs1_.y, T);
        }
        PCK_FATAL(cudaStreamEndCapture(s1_, &gr));
        PCK_FATAL(cudaGraphInstantiate(&ge, gr, 0));
        PCK_FATAL(cudaGraphDestroy(gr));
        gexec1_[T] = (void*)ge;
    }
    PCK_FATAL(cudaGraphLaunch(ge, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

size_t PeerExperts::peer_free_bytes() const {
    size_t fb = 0, tb = 0;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(dev1_);
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(cur);
    return fb;
}

bool PeerExperts::load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err) {
    const size_t total = pack.experts.size();
    // MXFP4 slabs are the untouched native checkpoint experts: the pack sets flags=3 on every slab but only the S*_K / S2_E8P
    // sides are rotated (same fix as Engine::setup_experts)
    auto fix_flags = [&](const Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    std::vector<int64_t> loff(total, -1);
    uint64_t bytes[2] = {0, 0};
    for (size_t g = 0; g < total; ++g) {
        const int r = plan.owner[g];
        loff[g] = (int64_t)bytes[r];
        bytes[r] += (pack.experts[g].bytes + 255u) & ~255u;  // 256-byte aligned slabs
    }
    shard_bytes_[0] = bytes[0];
    shard_bytes_[1] = bytes[1];
    uint8_t* d_sec[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        PCK(cudaSetDevice(r == 0 ? dev0_ : dev1_));
        PCK(cudaMalloc(&d_sec[r], std::max<uint64_t>(bytes[r], 256)));
    }
    d_sec0_ = d_sec[0];
    d_sec1_ = d_sec[1];
    // upload: blocks of ~64 MiB of local bytes per card, read with pread into pinned buffers by 4 threads per card
    struct Blk { int r; size_t first, last; uint64_t lo, hi; };
    std::vector<Blk> blks;
    for (int r = 0; r < 2; ++r) {
        size_t first = 0;
        bool open = false;
        uint64_t lo = 0;
        for (size_t g = 0; g < total; ++g) {
            if (plan.owner[g] != r) continue;
            if (!open) { first = g; lo = (uint64_t)loff[g]; open = true; }
            const uint64_t end = (uint64_t)loff[g] + pack.experts[g].bytes;
            if (end - lo >= (64ull << 20)) { blks.push_back({r, first, g, lo, end}); open = false; }
        }
        if (open) {
            size_t lastg = first;
            for (size_t g = first; g < total; ++g) if (plan.owner[g] == r) lastg = g;
            blks.push_back({r, first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
        }
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> th;
    const int NT = 6;
    for (int t = 0; t < NT; ++t)
        th.emplace_back([&, t]() {
            (void)t;
            uint8_t* hb[2] = {nullptr, nullptr};
            cudaStream_t s[2] = {nullptr, nullptr};
            const size_t HB = 192ull << 20;
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                if (cudaMallocHost(&hb[r], HB) != cudaSuccess) { failed = true; return; }
                cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking);
            }
            while (!failed) {
                const size_t i = next.fetch_add(1);
                if (i >= blks.size()) break;
                const Blk& b = blks[i];
                if (b.hi - b.lo > HB) { failed = true; break; }
                for (size_t g = b.first; g <= b.last; ++g) {
                    if (plan.owner[g] != b.r) continue;
                    if (!pack.pread_all(hb[b.r] + ((uint64_t)loff[g] - b.lo), pack.experts[g].off, pack.experts[g].bytes)) { failed = true; break; }
                }
                if (failed) break;
                cudaSetDevice(b.r == 0 ? dev0_ : dev1_);
                cudaMemcpyAsync(d_sec[b.r] + b.lo, hb[b.r], b.hi - b.lo, cudaMemcpyHostToDevice, s[b.r]);
                cudaStreamSynchronize(s[b.r]);
            }
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                cudaStreamDestroy(s[r]);
                cudaFreeHost(hb[r]);
            }
        });
    for (auto& x : th) x.join();
    if (failed) { err = "peer: expert upload failed"; return false; }
    // descriptor tables (index = moe_slot * n_exp + e; nullptr base = owned by the other card)
    std::vector<ExpDesc> tab[2];
    tab[0].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    tab[1].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total; ++g) {
        const Expert& x = pack.experts[g];
        const int r = plan.owner[g];
        ExpDesc d;
        d.base = d_sec[r] + loff[g];
        d.w2off = x.w2off;
        d.c1 = x.c1;
        d.c2 = x.c2;
        d.flags = fix_flags(x);
        tab[r][g] = d;
    }
    PCK(cudaSetDevice(dev0_));
    PCK(cudaMalloc(&d_tab0_, total * sizeof(ExpDesc)));
    PCK(cudaMemcpy(d_tab0_, tab[0].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    PCK(cudaMalloc(&d_own1_, total));
    PCK(cudaMemcpy(d_own1_, plan.owner.data(), total, cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev1_));
    PCK(cudaMalloc(&d_tab1_, total * sizeof(ExpDesc)));
    PCK(cudaMemcpy(d_tab1_, tab[1].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    d_tab0_out = d_tab0_;
    return true;
}

void PeerExperts::dispatch(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0) {
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2, ny = (size_t)T * 10 * 768 * 4;
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_send<<<1, 256, 0, st0>>>(mb0, d_c0_, d_ids0, (const uint16_t*)d_lat0, T);
        if (timing_) { if (!tev_[0][slot]) { cudaEventCreate(&tev_[0][slot]); cudaEventCreate(&tev_[1][slot]); } cudaEventRecord(tev_[0][slot], st0); }
        return;
    }
    // dev0: hand the inputs over
    if (!p2p_) {
        PCK_FATAL(cudaMemcpyAsync(h_disp_, d_ids0, nid, cudaMemcpyDeviceToHost, st0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_ + sz_ids_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_in_, st0));
    // dev1: wait, receive, compute the pairs it owns, send the rows back
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_in_, 0));
    if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_merge_, 0));  // the landing buffers of the previous layer are consumed
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_));
        PCK_FATAL(cudaMemcpyPeerAsync(d_lat1_, dev1_, d_lat0, dev0_, nlat, s1_));
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_ids1_, h_disp_, nid, cudaMemcpyHostToDevice, s1_));
        PCK_FATAL(cudaMemcpyAsync(d_lat1_, h_disp_ + sz_ids_, nlat, cudaMemcpyHostToDevice, s1_));
    }
    xs1_.z = d_lat1_;
    if (timing_) { if (!tev1_[0][slot]) { cudaEventCreate(&tev1_[0][slot]); cudaEventCreate(&tev1_[1][slot]); } cudaEventRecord(tev1_[0][slot], s1_); }
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
      g_probe = pr_; }
    if (timing_) cudaEventRecord(tev1_[1][slot], s1_);
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_, dev0_, xs1_.y, dev1_, ny, s1_));
    } else {
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_yp_, 0));  // h_ret_ of the previous layer has been uploaded
        PCK_FATAL(cudaMemcpyAsync(h_ret_, xs1_.y, ny, cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_out_, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    if (!p2p_) {  // dev0 copy stream: upload the rows as soon as the peer has sent them
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_merge_, 0));
        PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_out_, 0));
        PCK_FATAL(cudaMemcpyAsync(d_yp0_, h_ret_, ny, cudaMemcpyHostToDevice, s0c_));
        PCK_FATAL(cudaEventRecord(ev_yp_, s0c_));
    }
}

void PeerExperts::run_local(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                            ExpertScratch& xs0, cudaStream_t st0) {
    launch_expert_prep(d_lat0, T, xs0, st0);
    set_expert_rows(T);
    launch_expert_pairs(d_tab0_ + (size_t)slot * n_exp_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
}

void PeerExperts::finish(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                         cudaStream_t st0) {
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_combine<<<T, 256, 0, st0>>>(mb0, d_c0_, xs0.y, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
        k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
        if (timing_ && tev_[1][slot]) cudaEventRecord(tev_[1][slot], st0);
        return;
    }
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_ : ev_yp_, 0));
    k_combine_peer<<<T, 256, 0, st0>>>(xs0.y, d_yp0_, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

}  // namespace ncx
