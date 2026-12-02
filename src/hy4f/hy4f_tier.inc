// hy4f_tier.inc - HY4F_TIER_DEVICE=<cuda index>: the expert tier on a second card (inside Model::Impl).
//
// The main card runs the whole model as one shard (dense, attention, its VRAM experts).  The CPU lane carries every
// MoE layer's host-resident groups to a host thread (hy4f_lane.inc).  With a tier card, the host experts next in heat
// after the main card's VRAM residents - locals [n_res, n_res + n_t) of each layer - also live in the tier card's VRAM;
// the lane hands their groups to that card (the tokens' inputs are read from the host-mapped mail and the outputs are
// written straight into it) while its CPU crew computes the remaining host groups, then acks once.  The main card's
// kernels do not change: they see the same mail and the same answers, only sooner.
//
// The tier card runs the same grouped expert kernels as the main card's VRAM experts (hy4_iq_grouped / the native
// grouped kernels over the same [gate | up | down] records), so a tier expert's output is the main card's.  The tier
// takes no layer split and streams no weights over its link: each request moves T latent rows in and the slots' rows
// out.  Decode only (the prefill stages host experts on the main card as before).
//
// HY4F_TIER_RESERVE_MB (default 600) is left free on the tier card; HY4F_TIER_MB caps the expert bytes;
// HY4F_TIER_BLOCKS the grouped kernels' block count (default moe_blocks).  The adaptation (HY4F_EXPERT_ADAPT) keeps
// the tier's copies in step with its swaps.
struct TierMeta {
    int ng, ns;
    int goff[LANE_SLOTS + 1];
    int gslot[LANE_SLOTS];   // slot = token * K + pick (the row of xlq / dn)
    int ymap[LANE_SLOTS];    // the slot's row in the mail's y
    unsigned long long ptr[LANE_SLOTS];
};
struct TierLayer {
    uint8_t* slab = nullptr;   // n_t records, stride apart, on the tier card
    int n_res = 0, n_t = 0;
    size_t stride = 0, gu_bytes = 0;
    int gu_type = -1, dn_type = -1;
    kn::NativeExpertLayout layout{};
};
struct Tier {
    int dev = -1, blocks = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t done = nullptr;
    std::map<int, TierLayer> layers;
    TierMeta* hmeta = nullptr;   // pinned host
    TierMeta* dmeta = nullptr;   // the tier card
    Q81 *xlq = nullptr, *q16 = nullptr;
    float *ga = nullptr, *dn = nullptr;
    void* scratch = nullptr;
    const float* mail_x = nullptr;   // the mail's x / y as the tier card addresses them
    float* mail_y = nullptr;
    bool busy = false;
    // HY4F_TIER_CHECK=1: the tier writes into `shadow` (host-mapped) while the CPU lane still computes every group into
    // the mail; tier_compare then measures the tier rows against the lane's (relative L2 error a row)
    bool check = false;
    float* shadow = nullptr;   // host
    float* shadow_d = nullptr; // as the tier card addresses it
    double chk_max = 0, chk_sum = 0;
    uint64_t chk_rows = 0;
    size_t bytes = 0;
    uint64_t n_calls = 0, n_groups = 0, n_slots = 0;
    double t_wait = 0;
};
std::unique_ptr<Tier> tier;

bool tier_holds(int il, int e) const {
    if (!tier) return false;
    const auto it = tier->layers.find(il);
    return it != tier->layers.end() && e >= it->second.n_res && e < it->second.n_res + it->second.n_t;
}

void tier_start() {
    const char* e = std::getenv("HY4F_TIER_DEVICE");
    if (!e || !*e) return;
    const int dev = std::atoi(e);
    auto off = [&](const char* why) { std::fprintf(stderr, "hy4f: expert tier OFF: %s\n", why); };
    if (S != 1) return off("needs the main model on one card (--gpus <main>)");
    if (!offload || lanes.empty()) return off("needs the expert offload and the CPU lane (HY4F_EXPERT_VRAM_MB, HY4F_CPU_LANE=1)");
    if (hybrid) return off("not with hybrid experts (HY4F_HOT_VRAM_MB)");
    if (dev == sh[0].dev) return off("the tier card is the main card");
    int ndev = 0;
    HY_CK(cudaGetDeviceCount(&ndev));
    if (dev < 0 || dev >= ndev) return off("no such CUDA device");
    auto t = std::make_unique<Tier>();
    t->dev = dev;
    // the tier card's grouped kernels: moe_blocks by default.  Block count was measured a non-factor once the expert
    // budget is pinned (328 vs 656: 22.50 vs 22.29 tok/s on an identical stream; the tier's work is fully overlapped,
    // lane wait ~0.1 ms/step).  HY4F_TIER_BLOCKS overrides.
    t->blocks = std::getenv("HY4F_TIER_BLOCKS") ? std::max(1, std::atoi(std::getenv("HY4F_TIER_BLOCKS"))) : moe_blocks;
    HY_CK(cudaSetDevice(dev));
    HY_CK(cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking));
    HY_CK(cudaEventCreateWithFlags(&t->done, cudaEventDisableTiming));
    HY_CK(cudaHostAlloc((void**) &t->hmeta, sizeof(TierMeta), cudaHostAllocPortable));
    HY_CK(cudaMalloc(&t->dmeta, sizeof(TierMeta)));
    const size_t rows = (size_t) LANE_T * n_used;
    HY_CK(cudaMalloc(&t->xlq, rows * (latent / 32) * sizeof(Q81)));
    HY_CK(cudaMalloc(&t->q16, rows * (n_ffx / 32) * sizeof(Q81)));
    HY_CK(cudaMalloc(&t->ga, rows * 2 * n_ffx * sizeof(float)));
    HY_CK(cudaMalloc(&t->dn, rows * latent * sizeof(float)));
    HY_CK(cudaMalloc(&t->scratch, kn::native_expert_scratch_bytes((int64_t) rows, n_ffx)));
    LaneMail* mail = lanes[0]->mail;
    void* mx = nullptr;
    HY_CK(cudaHostGetDevicePointer(&mx, mail, 0));
    t->mail_x = &static_cast<LaneMail*>(mx)->x[0][0];
    t->mail_y = &static_cast<LaneMail*>(mx)->y[0][0];
    if (const char* c = std::getenv("HY4F_TIER_CHECK"); c && std::atoi(c)) {
        t->check = true;
        HY_CK(cudaHostAlloc((void**) &t->shadow, sizeof(float) * LANE_SLOTS * LANE_DIM, cudaHostAllocPortable | cudaHostAllocMapped));
        void* sd = nullptr;
        HY_CK(cudaHostGetDevicePointer(&sd, t->shadow, 0));
        t->shadow_d = static_cast<float*>(sd);
        std::fprintf(stderr, "hy4f: expert tier CHECK mode: the CPU lane computes every group too; the tier's rows are compared\n");
    }

    // the budget: the card's free memory less the reserve (HY4F_TIER_MB caps it)
    size_t fr = 0, tot = 0;
    HY_CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) (std::getenv("HY4F_TIER_RESERVE_MB") ? std::atoll(std::getenv("HY4F_TIER_RESERVE_MB")) : 600) << 20;
    size_t budget = fr > reserve ? fr - reserve : 0;
    if (const char* cap = std::getenv("HY4F_TIER_MB")) budget = std::min(budget, (size_t) std::atoll(cap) << 20);

    // which host experts: the hottest host locals over all layers (a layer's locals are in heat order, so each layer
    // takes a prefix [n_res, n_res + n_t) of its host experts)
    struct Cand { double score; int il, l; size_t stride; };
    std::vector<Cand> cand;
    const int last = L + (has_mtp ? 1 : 0);
    for (int il = dense_lead; il < last; ++il) {
        const auto it = sh[0].off.find(il);
        if (it == sh[0].off.end()) continue;
        const OffLayer& ol = it->second;
        const auto& score = off_score.at(il);
        for (int l = ol.n_res; l < ol.n; ++l) {
            if (ol.scratch_index.size() > (size_t) l && ol.scratch_index[l] >= 0) continue;
            cand.push_back({score[l], il, l, ol.stride});
        }
    }
    // (a stable order: the score, then the rank inside the layer - keeps every layer's pick a prefix)
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
        return a.score != b.score ? a.score > b.score : a.l < b.l;
    });
    std::map<int, int> want;
    std::map<int, int> next;   // the next local a layer may take (a prefix: no gaps)
    size_t used = 0;
    for (const Cand& c : cand) {
        const OffLayer& ol = sh[0].off.at(c.il);
        int& nx = next.emplace(c.il, ol.n_res).first->second;
        if (c.l != nx) continue;   // (scratch-held locals or a non-monotone score: stop the layer's prefix there)
        if (used + c.stride > budget) continue;
        used += c.stride;
        ++nx;
        ++want[c.il];
    }
    std::vector<uint8_t> bounce;
    for (const auto& [il, n_t] : want) {
        const OffLayer& ol = sh[0].off.at(il);
        TierLayer tl;
        tl.n_res = ol.n_res;
        tl.n_t = n_t;
        tl.stride = ol.stride;
        tl.gu_bytes = ol.gu_bytes;
        const ExpertSrc src = expert_src(il, false);
        tl.gu_type = src.gu_type;
        tl.dn_type = src.dn_type;
        tl.layout = kn::native_expert_layout(src.gu_type, src.dn_type, latent, n_ffx);
        tl.layout.swiglu_limit = clampv;
        HY_CK(cudaMalloc(&tl.slab, (size_t) n_t * tl.stride));
        for (int j = 0; j < n_t; ++j) {
            const int l = ol.n_res + j;
            HY_CK(cudaMemcpy(tl.slab + (size_t) j * tl.stride, ol.host + (size_t) ol.home[l] * ol.stride, ol.stride,
                             cudaMemcpyHostToDevice));
        }
        t->bytes += (size_t) n_t * tl.stride;
        t->layers[il] = tl;
    }
    HY_CK(cudaSetDevice(sh[0].dev));
    // the picks the tier now serves, by the profile's scores (what the main card's VRAM and the host keep)
    double s_res = 0, s_tier = 0, s_all = 0;
    for (int il = dense_lead; il < last; ++il) {
        const auto it = sh[0].off.find(il);
        if (it == sh[0].off.end()) continue;
        const auto& score = off_score.at(il);
        const int nt = t->layers.count(il) ? t->layers.at(il).n_t : 0;
        for (int l = 0; l < it->second.n; ++l) {
            s_all += score[l];
            if (l < it->second.n_res) s_res += score[l];
            else if (l < it->second.n_res + nt) s_tier += score[l];
        }
    }
    std::fprintf(stderr, "hy4f: expert tier ON: device %d, %zu layers, %.2f GiB of experts (%.1f per layer); scored picks: "
                         "main VRAM %.1f %%, tier %.1f %%, host %.1f %%\n",
                 dev, t->layers.size(), t->bytes / 1073741824.0,
                 t->layers.empty() ? 0.0 : (double) (t->bytes / sh[0].off.begin()->second.stride) / t->layers.size(),
                 s_all > 0 ? 100 * s_res / s_all : 0.0, s_all > 0 ? 100 * s_tier / s_all : 0.0,
                 s_all > 0 ? 100 * (s_all - s_res - s_tier) / s_all : 0.0);
    tier = std::move(t);
}

// lane thread: start the tier card on the request's groups marked in `mine` (async)
void tier_launch(int il, const LaneMail* mail, const bool* mine) {
    Tier& t = *tier;
    const TierLayer& tl = t.layers.at(il);
    TierMeta& m = *t.hmeta;
    const int K = n_used, T = mail->T;
    int ng = 0, ns = 0;
    for (int gi = 0; gi < mail->n_groups; ++gi) {
        if (!mine[gi]) continue;
        m.ptr[ng] = (unsigned long long) (tl.slab + (size_t) (mail->gexp[gi] - tl.n_res) * tl.stride);
        m.goff[ng++] = ns;
        for (int si = mail->goff[gi]; si < mail->goff[gi + 1]; ++si) {
            m.gslot[ns] = mail->gslot[si];
            m.ymap[ns++] = si;
        }
    }
    m.goff[ng] = ns;
    m.ng = ng, m.ns = ns;
    HY_CK(cudaSetDevice(t.dev));
    HY_CK(cudaMemcpyAsync(t.dmeta, t.hmeta, sizeof(TierMeta), cudaMemcpyHostToDevice, t.st));
    kd_q8_slots<<<dim3(nb(latent), T * K), 256, 0, t.st>>>(t.mail_x, LANE_DIM, latent, K, t.xlq);
    const int* g_n = &t.dmeta->ng;
    // (the main card's choice in d_ffn: the Hy4 IQ kernels when both types have them and T <= 4, else the native ones)
    if (kn::hy4_iq_supported(tl.gu_type) && kn::hy4_iq_supported(tl.dn_type) && latent == 1536 && n_ffx == 1536 && T <= 4 &&
        !std::getenv("HY4F_IQ_GENERIC")) {
        kn::hy4_iq_grouped(tl.gu_type, t.dmeta->ptr, 0, 2 * n_ffx, g_n, t.dmeta->goff, t.dmeta->gslot, t.xlq, t.ga, t.blocks, t.st);
        k_swiglu_gu_q8<<<nb(T * K * n_ffx), 256, 0, t.st>>>(t.ga, n_ffx, T * K * n_ffx, clampv, t.q16);
        kn::hy4_iq_grouped(tl.dn_type, t.dmeta->ptr, tl.gu_bytes, latent, g_n, t.dmeta->goff, t.dmeta->gslot, t.q16, t.dn, t.blocks,
                           t.st);
    } else {
        kn::native_expert_grouped(tl.layout, t.dmeta->ptr, t.dmeta->goff, g_n, t.dmeta->gslot, t.dmeta->gslot, T * K, T * K,
                                  t.xlq, t.scratch, t.dn, t.st);
    }
    k_tier_out<<<ns, 256, 0, t.st>>>(t.dn, &t.dmeta->ns, t.dmeta->gslot, t.dmeta->ymap, t.check ? t.shadow_d : t.mail_y);
    HY_CK(cudaGetLastError());
    HY_CK(cudaEventRecord(t.done, t.st));
    t.busy = true;
    ++t.n_calls, t.n_groups += ng, t.n_slots += ns;
}
// lane thread: wait for the tier card's answers (they are in the mail when this returns)
void tier_wait() {
    Tier& t = *tier;
    if (!t.busy) return;
    const auto a = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t r = cudaEventQuery(t.done);
        if (r == cudaSuccess) break;
        if (r != cudaErrorNotReady) HY_CK(r);
        _mm_pause();
    }
    t.busy = false;
    t.t_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}
// HY4F_TIER_CHECK: after the lane wrote every group into the mail, compare the tier's shadow rows with the lane's
void tier_compare(const LaneMail* mail) {
    Tier& t = *tier;
    const TierMeta& m = *t.hmeta;
    for (int i = 0; i < m.ns; ++i) {
        const float* a = t.shadow + (size_t) m.ymap[i] * LANE_DIM;
        const float* b = mail->y[m.ymap[i]];
        double num = 0, den = 0;
        for (int r = 0; r < LANE_DIM; ++r) num += (double) (a[r] - b[r]) * (a[r] - b[r]), den += (double) b[r] * b[r];
        const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        t.chk_max = std::max(t.chk_max, rel), t.chk_sum += rel, ++t.chk_rows;
    }
}
// the adaptation moved an expert into the tier's local `l` of layer il: refresh the card's copy (between steps)
void tier_refresh(int il, int l) {
    if (!tier_holds(il, l)) return;
    const TierLayer& tl = tier->layers.at(il);
    const OffLayer& ol = sh[0].off.at(il);
    HY_CK(cudaSetDevice(tier->dev));
    HY_CK(cudaMemcpy(tl.slab + (size_t) (l - tl.n_res) * tl.stride, ol.host + (size_t) ol.home[l] * ol.stride, ol.stride,
                     cudaMemcpyHostToDevice));
    HY_CK(cudaSetDevice(sh[0].dev));
}
void tier_stop() {
    if (!tier) return;
    if (tier->chk_rows)
        std::fprintf(stderr, "hy4f: expert tier CHECK: %llu rows, relative L2 error tier vs CPU lane: mean %.3e max %.3e\n",
                     (unsigned long long) tier->chk_rows, tier->chk_sum / tier->chk_rows, tier->chk_max);
    if (tier->n_calls)
        std::fprintf(stderr, "hy4f: expert tier: %llu requests, %llu groups, %llu slots (%.2f a request); lane waited %.3f s on it\n",
                     (unsigned long long) tier->n_calls, (unsigned long long) tier->n_groups,
                     (unsigned long long) tier->n_slots, (double) tier->n_slots / tier->n_calls, tier->t_wait);
}
