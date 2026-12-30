// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"

namespace xolotl::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
        armed.peer = peer;
    }
    await_ids(st, T * K);
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false;
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        put_words(&pl, dev_plan, (int) (sizeof(WindowPlan) / 4), stream);
        WindowPlan* dp = (WindowPlan*) dev_plan;
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                               dp->tok, ng, ne, per_expert ? ex_xq_ : act_buf, ex_scr_, ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            if (!is_exl3_type(gt)) continue;   // a mixed layer: dispatch_v8 runs these
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = 32;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_exl3(el) && !dispatch_v8_exl3(fetched, dev_plan_base)) return false;
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            if (is_exl3_type(gu_t)) continue;
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            tier_->await_fetch(st);
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            tier_->await_fetch(st);
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    copy_ahead(tl, T);
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r)
        rp.p[r] = lk.dev[uidx[r]] ? ex_rows_ + (size_t) r * n : lk.dropped[uidx[r]] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
    // CUDA loads a kernel at its first launch and may wait for the card to finish first. A card that waits for this thread
    // never does, so a window size's first sum and first overlap work go out once the rows are here, with nothing to wait for
    const bool waits = cpu || reading || on_peer;
    const bool cold = waits && first_launches(T, overlap_fn_ != nullptr);
    bool overlap_ok = true;
    const auto sum_and_overlap = [&] {
        weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
        // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            overlap_ok = fn(ctx);
        }
    };
    if (waits && !cold) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    if (!cold) sum_and_overlap();
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (cpu) join.now();
    if (reading) {
        {
            const core::window_clock::WaitSpan span(core::window_clock::drive);
            if (!tier_->await_reads(err)) return false;
        }
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_, /*reading=*/true);
        join.tier = tier_.get();
        join.now();
    }
    if (cpu || reading) tier_->promote(tl, lk);
    if (peer) {
        const core::window_clock::WaitSpan span(core::window_clock::second_card);
        if (!peer->finish(nullptr, err)) return false;
    }
    jw.raise();
    if (cold) sum_and_overlap();
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    tier_->pump(-1, 2 + T);
    for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

// The next layer's guessed experts that no card holds start over the link now, behind what this layer waits for. The guess
// lands about when the ids do; one that is late is left out.
void KernelOps::copy_ahead(int tl, int T) {
    const int n = T * g_.n_used;
    if (sc_->guess_rows != T || !tier_->copies_ahead() || tl + 1 >= tier_->layers()) return;
    sc_->guess_rows = 0;
    const volatile int32_t* g = sc_->h_guess;
    int k = 0;
    for (int s = 0; s < 2000 && k < n; ++s) {
        while (k < n && g[k] != kIdPending) ++k;
        if (k < n) platform::cpu_relax();
    }
    if (k < n) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    tier_->fetch_ahead(tl + 1, sc_->h_guess, T, g_.n_used);
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::await_ids(cudaStream_t st, int n_ids) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    PeerArm armed;
    if (peer && !peer->prepare_for_copy_pump(err)) return false;
    tier_->pump(tl, 0);
    if (peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
        armed.peer = peer;
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        if (!peer->raise(tl, lk.experts, kind, err)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    bool cpu = false, reading = false, on_peer = false;
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        on_peer = on_peer || lk.peer[k];
    }
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            const auto run_exl3 = [&] {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    if (!is_exl3_type(gt)) continue;   // a mixed layer: the ggml formats run below
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il]);
            };
            if (layer_is_exl3(el)) run_exl3();
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                if (is_exl3_type(gu_t)) continue;
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                    kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, ex_xq_, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            tier_->await_fetch(st);
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
        const auto gpu_share = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            if (core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            tier_->await_fetch(st);
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            tier_->release_fetch(st);
        }
    }
    copy_ahead(tl, 1);
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !peer->run_fetched(err)) return false;
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    RowPtrs rp{};
    for (int k = 0; k < K; ++k)
        rp.p[k] = lk.dev[k] ? ex_rows_ + (size_t) k * g_.n_embd : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
    // CUDA loads a kernel at its first launch and may wait for the card to finish first. A card that waits for this thread
    // never does, so a window size's first sum and first overlap work go out once the rows are here, with nothing to wait for
    const bool waits = cpu || reading || on_peer;
    const bool cold = waits && first_launches(1, overlap_fn_ != nullptr);
    bool overlap_ok = true;
    const auto sum_and_overlap = [&] {
        weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);
        // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            overlap_ok = fn(ctx);
        }
    };
    if (waits && !cold) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    if (!cold) sum_and_overlap();
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (cpu) join.now();
    if (reading) {
        {
            const core::window_clock::WaitSpan span(core::window_clock::drive);
            if (!tier_->await_reads(err)) return false;
        }
        tier_->start_cpu(tl, h_x_, lk, h_rows_, /*reading=*/true);
        join.tier = tier_.get();
        join.now();
    }
    if (cpu || reading) tier_->promote(tl, lk);
    if (peer) {
        const core::window_clock::WaitSpan span(core::window_clock::second_card);
        if (!peer->finish(nullptr, err)) return false;
    }
    jw.raise();
    if (cold) sum_and_overlap();
    tier_->mark_gap(st);
    tier_->pump(-1, 3);
    for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    if (gt->type == 46 && up->type == 46) {
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    }
    kernels::lora_add(sh_g_, x, T, 1, kAttnEmbd, nf, m_.lora(il, LoraSite::Gate), stream);
    kernels::lora_add(sh_u_, x, T, 1, kAttnEmbd, nf, m_.lora(il, LoraSite::Up), stream);
    kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, 1, nf * T, nf * T, stream);
    kernels::native_quantize_q8_1(sh_h_, sh_q2_, nf, T, stream);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    kernels::lora_add(out, sh_h_, T, 1, nf, kAttnEmbd, m_.lora(il, LoraSite::Down), stream);
    if (const kernels::Abl a = m_.abl(il); a.q) kernels::abl_project(out, nullptr, T, kAttnEmbd, a.q, a.k, a.s1, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace xolotl::models::deepseek41
