// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, the STQ/EXL3 routed path.
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace xolotl::models::deepseek41 {

// STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
// ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                std::string& err) {
    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;
    // --gpu-mode peer / split: a long chunk hands the second card its own experts and/or a priced share of RAM or
    // offloadable experts; under ~64 tokens the per-layer x-copy and return cost more than parallel products save
    StqPeerPrefill* sp = T >= 64 ? stq_peer_for(tl) : nullptr;
    if (sp && T > sp->max_tokens()) sp = nullptr;
    const bool is_split_peer = (sp != nullptr && sp == split_stq_);
    const bool can_reduce = (sp != nullptr && sp->has_reduce());
    bool x_pre_staged = false;
    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        x_pre_staged = ids_x_f16_ready_;
        ids_staged_layer_ = -1;
        ids_x_f16_ready_ = false;
    } else {
        cudaStreamSynchronize(st);
        xolotl::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
    }
    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    bool unique_tok = true;
    for (int p = 0; p < T * K; ++p) {
        if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        auto& v = by[(size_t) h_ids_[p]];
        if (!v.empty() && v.back() / K == p / K) unique_tok = false;
        v.push_back(p);
    }
    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
        const uint8_t* peer_blob = nullptr;
        bool peer_on_main = false;
        bool from_ram = true;
        bool small = false;   // few enough rows for the fused trellis kernel, and in its formats
    };
    std::vector<ActiveExp> res_small, other, peer_list, ram_list;
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        ae.L = expert_layout_of(el.gu_type_of(e), el.d_type_of(e), n, ff);
        ae.small = ae.ne <= kStqFusedRows && fuses(ae.L);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) ae.src = tier_->locate(tl, e);
        if (sp) {
            if (ae.src.peer) {   // the second card's own experts
                peer_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {   // RAM-only experts: the second card may take a priced share
                ae.from_ram = true;
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.small && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            if (is_split_peer && ae.src.dev && !ae.small) {
                // Split mode: main VRAM experts can also be offloaded to the idle partner GPU; prefer the pinned RAM
                // copy (uses partner's own PCIe RX without contending with main) and fall back to P2P from main VRAM.
                const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                ae.peer_blob = pb ? pb : ae.src.dev;
                ae.peer_on_main = (pb == nullptr);
                ae.from_ram = false;
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the main card's link reads them from the file
            other.push_back(ae);
            continue;
        }
        if (ae.src.dev && ae.small && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }
    int32_t tok_n = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
    };
    int64_t peer_pos = 0;
    const bool use_reduce = (sp != nullptr && can_reduce && unique_tok && peer_list.empty());
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy
        // only when the FP16 x_copy byte savings strictly outweigh the extra peer blob copies.
        bool peer_f16_ok = false;
        if (x_f16_ != nullptr) {
            uint64_t fused_peer_bytes = 0;
            for (const ActiveExp& ae : peer_list)
                if (ae.small) fused_peer_bytes += ae.ebytes;
            const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
            if (fused_peer_bytes == 0) {
                peer_f16_ok = true;
            } else if (sp->fp16_x_only() || fused_peer_bytes * 2 < x_f16_bytes) {
                size_t w = 0;
                for (size_t i = 0; i < peer_list.size(); ++i) {
                    if (peer_list[i].small) {
                        main_bytes += (double) peer_list[i].ebytes;
                        other.push_back(peer_list[i]);
                    } else {
                        peer_list[w++] = peer_list[i];
                    }
                }
                peer_list.resize(w);
                peer_f16_ok = true;
            }
        }
        if (const prefill::ShareRates* rates = stq_share_rates_for(tl)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.small) {
                    if (ae.from_ram) main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
            if (use_reduce) {
                // With peer-side reduction, output P2P volume is fixed at [T], so offload RAM-only experts first and
                // largest-row experts first to maximize peer compute per transferred blob.
                std::sort(ram_elig.begin(), ram_elig.end(), [](const ActiveExp& a, const ActiveExp& b) {
                    if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                    return a.ne > b.ne;
                });
            } else {
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });
            }

            auto exp_work = [](int64_t ne) -> double {
                return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
            };
            double main_work = 0.0;
            for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

            std::vector<prefillp::StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes, false});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

            const prefillp::StqPeerSplit split = prefillp::plan_stq_peer_split(
                rates->link0, rates->link1, rates->rows0, rates->rows1, T, n, kStqFusedRows, peer_f16_ok,
                main_work, main_bytes, p_items, r_items, use_reduce);
            if (split.pull_from_peer > 0) {
                other.insert(other.end(), peer_list.begin(),
                             peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (ptrdiff_t) split.give_from_ram);
            other.insert(other.end(), ram_elig.begin() + (ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            other.insert(other.end(), ram_list.begin(), ram_list.end());
        }
    }
    // the experts only the file has go last, their reads start now: the card runs the others meanwhile
    const auto in_file = [](const ActiveExp& a) { return !a.src.dev && !a.src.pinned && !a.src.peer; };
    const size_t file_at = (size_t) (std::stable_partition(other.begin(), other.end(), [&](const ActiveExp& a) { return !in_file(a); }) - other.begin());
    std::vector<FileAhead::Blob> file_blobs;
    size_t file_end = 0;   // file_blobs up to here are in the ring or on their way
    if (file_at < other.size() && m_.cards() == 1 && m_.prompt_host().ring != nullptr) {
        const PromptHost& host = m_.prompt_host();
        if (!file_ahead_.is_open())
            file_ahead_.open(m_.pack().experts_range.path, m_.experts_fd(), host.ring, (uint64_t) host.ring_pieces * host.slot);
        for (size_t i = file_at; i < other.size(); ++i)
            file_blobs.push_back({m_.pack().experts_range.offset + el.blob_offset(other[i].e), other[i].ebytes});
        cudaStreamSynchronize(copy_);   // the last layer's copies out of the ring
        file_end = file_ahead_.start(file_blobs, 0);
    }
    assign_rows(res_small);
    assign_rows(other);
    int64_t peer_rows = 0;
    for (const ActiveExp& ae : peer_list) peer_rows += ae.ne;
    const bool reduce_out = (use_reduce && !peer_list.empty() && peer_rows > T);
    std::vector<int32_t> peer_tok, peer_pair;
    if (sp) {
        peer_pos = tok_n;
        if (reduce_out) {
            peer_tok.reserve((size_t) peer_rows);
            peer_pair.reserve((size_t) peer_rows);
            for (ActiveExp& ae : peer_list) {
                ae.pos = (int64_t) peer_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = -1;
                    peer_tok.push_back(p / K);
                    peer_pair.push_back(p);
                }
            }
        } else {
            assign_rows(peer_list);
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    if (T * K > 0) cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "deepseek41: cublasSetStream failed in STQ prefill";
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const float limit = g_.clamp_exp[(size_t) il];
    auto* const x_f16 = (uint16_t*) xq1_;
    auto* const h_f16 = (uint16_t*) xq2_;
    if (x_f16_ && !x_pre_staged && (!other.empty() || !peer_list.empty()))
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

    // The second card starts on its experts before the main card's phases queue, so its copies and products run
    // beside them; when x_f16_ was pre-staged before shared(), pass x_f16_ev_ so the peer starts during shared().
    StqPeerGuard pj;
    float* const peer_acc_dev = reduce_out ? (rows_ + (size_t) peer_pos * (size_t) n) : nullptr;
    if (sp && !peer_list.empty()) {
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_list.size());
        for (const ActiveExp& ae : peer_list) {
            StqPeerPrefill::Expert pe;
            if (ae.src.peer) {
                pe.blob = ae.src.peer;
                pe.on_peer = true;
            } else if (ae.src.pinned) {
                pe.blob = ae.src.pinned;
            } else {
                pe.blob = ae.peer_blob;
                pe.on_main = ae.peer_on_main;
            }
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = reduce_out ? (peer_tok.data() + ae.pos) : (tok_h + ae.pos);
            pe.pair = reduce_out ? (peer_pair.data() + ae.pos) : nullptr;
            pe.n = (int) ae.ne;
            pe.out_off = reduce_out ? 0 : (ae.pos - peer_pos);
            peer_ex.push_back(pe);
        }
        if (!sp->run(x, T, limit, peer_ex, rows_ + (size_t) peer_pos * (size_t) n, st, err, x_f16_,
                     reduce_out ? w : nullptr, reduce_out ? T * K : 0, x_pre_staged ? (void*) x_f16_ev_ : nullptr))
            return false;
        pj.sp = sp;
        pj.stream = st;
        pj.armed = true;
    }

    // Phase 1: batch all VRAM-resident small experts (ne <= kStqFusedRows) into chunked exl3_expert_grouped_v8
    // launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2 touches `gu_`).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            kernels::Exl3RateBucket gu_b[32], d_b[32];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= 32) {
                        err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= 32) {
                        err = "deepseek41: too many distinct STQ down rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            uint32_t* const hp = h_base + plan_off;
            uint32_t* const dp = d_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            ident_ + batch_pos, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_, rows_, st,
                                            limit);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (double-buffered FP16 dequant + GEMM).
    for (size_t i = 0; i < other.size(); ++i) {
        const ActiveExp& ae = other[i];
        const int e = ae.e;
        const int64_t pos = ae.pos;
        const int64_t ne = ae.ne;
        const kernels::NativeExpertLayout& L = ae.L;
        const uint64_t ebytes = ae.ebytes;
        const core::ExpertTier::Source& src = ae.src;
        const void* blob_dev = nullptr;
        Stage* staged = nullptr;
        if (src.dev) {
            blob_dev = src.dev;
        } else {
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_ && tier_->peer_for(tl)) {
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                const cudaError_t pe =
                    cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, tier_->peer_for(tl)->device(), (size_t) ebytes, copy_);
                if (pe != cudaSuccess) {
                    err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else if (const size_t fi = i - file_at; i >= file_at && !file_blobs.empty() && (fi < file_end || [&] {
                           cudaStreamSynchronize(copy_);
                           file_end = file_ahead_.start(file_blobs, fi);
                           return fi < file_end;
                       }())) {
                const uint8_t* const read = file_ahead_.wait(fi);
                if (read == nullptr) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, read, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else {
                cudaEventSynchronize(B.copied);
                const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            blob_dev = B.blobs;
        }
        // Small-row fast path: run fused exl3_expert_grouped directly on the compressed PAIR1 blob
        // instead of writing and re-reading 70.8 MiB of FP16 weights for a handful of tokens.
        if (ae.small) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const size_t pslot = (size_t) buf * (size_t) NE + i;
            StqFusedPlan& hp = h_fused_plan_[pslot];
            hp.ptr = (unsigned long long) blob_dev;
            hp.start[0] = 0;
            hp.start[1] = (int32_t) ne;
            hp.ng = 1;
            StqFusedPlan* dp = stq_fused_plan_ + pslot;
            cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_ + pos, tok_all_ + pos, 1, ne, x,
                                         stq_fused_scr_, rows_, st, 1, limit);
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        expert_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
        expert_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (staged) cudaEventRecord(staged->done, dq_st_);

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        const int64_t chunk_rows = std::min<int64_t>(kStqChunkRows, max_rows_);
        for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
            const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
            if (x_f16_)
                gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
            else
                gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d], CUDA_R_16F, n,
                             x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill gate/up GEMM failed";
                return false;
            }
            swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d], CUDA_R_16F, ff,
                             h_f16, CUDA_R_16F, ff, &zero, rows_ + (size_t) (pos + r0) * (size_t) n, CUDA_R_32F, n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill down GEMM failed";
                return false;
            }
        }
        cudaEventRecord(dq_free_[d], st);
    }
    if (pj.armed) {
        // the peer's rows must land before the weighted sum reads them
        if (!sp->join(st, err)) return false;
        pj.disarm();
    }
    cudaEventRecord(h_done_[buf], st);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        cudaStreamSynchronize(copy_);
        cudaStreamSynchronize(dq_st_);
    }
    weighted_sum_tokens(rows_, map_, w, T, K, n, out, st, peer_acc_dev);
    return true;
}

}  // namespace xolotl::models::deepseek41
