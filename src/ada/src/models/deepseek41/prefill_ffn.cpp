// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "models/deepseek41/prefill_ffn_internal.hpp"

namespace xolotl::models::deepseek41 {

PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
    for (auto& p : stq_peers_)
        if (p) p->close();
    stop_prefetch();
    if (copy_) cudaStreamSynchronize(copy_);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
    }
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) cublasDestroy(blas_);
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    for (const auto& o : pf_out_) cudaEventDestroy(o.first);
    for (const auto& o : file_out_) {
        cudaEventSynchronize(o.first);   // the ring may be the model's window, which the next prompt fills again
        cudaEventDestroy(o.first);
    }
    for (Stage& b : stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (StqStage& b : stq_stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (cudaEvent_t e : stq_host_used_)
        if (e) cudaEventDestroy(e);
    for (Stage& b : dstage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventDestroy(h_done_[i]);
    if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
    if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
    if (x_f16_ev_) cudaEventDestroy(x_f16_ev_);
    if (ids_st_) cudaStreamDestroy(ids_st_);
    if (copy_) cudaStreamDestroy(copy_);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = xolotl::prefill::mmq;
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
        if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_.expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
    max_rows_ = prefillp::stage_rows(K, cap_);
    side_ = all_stq_ && cap_ > prefillp::kTierChunk && n % 4 == 0;
    const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For STQ/EXL3 packs xq1_/xq2_ also double as the FP16 activation buffers for kStqChunkRows rows.
    const size_t xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                              has_stq_ ? (size_t) kStqChunkRows * n * 2 : 0);
    const size_t xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                              has_stq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
    bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    const size_t gu_bytes = R * 2 * ff * 4;
    ok = ok && dev(gu_, gu_bytes);
    ok = ok && dev(ident_, E * 4) && dev(rows_, (side_ ? (size_t) prefillp::kSideRows : E) * n * 4) && (!side_ || dev(pair_all_, E * 4)) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
    if (has_stq_) {
        stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
        // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
        int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
            else hi = mid - 1;
        }
        stq_v8_max_rows_ = lo;
        ok = ok && dev(tok_all_, E * 4) &&
             dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
             dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
             dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
             pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
        for (int i = 0; i < 2; ++i) {
            ok = ok && dev(dq_gu_[i], 2 * ff * n * sizeof(uint16_t)) &&
                 dev(dq_dn_[i], n * ff * sizeof(uint16_t)) &&
                 cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        for (StqStage& b : stq_stage_)
            ok = ok && dev(b.blob, slot_) && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        for (cudaEvent_t& e : stq_host_used_) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
    }
    ok = ok && pin(h_ids_, E * 4);
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && (!side_ || pin(h_pair_[i], E * 4)) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    const size_t stage_cap = all_stq_ ? 1 : (size_t) kStageExperts;
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && dev(b.blobs, slot_ * stage_cap) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&x_f16_ev_, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "out of memory for the prefill expert buffers";
        return false;
    }
    mmq::iota(ident_, (int64_t) E, nullptr);
    cudaDeviceSynchronize();
    // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
    // for the expert copies queued on the card
    std::vector<std::pair<int, int64_t>> routed, all, pointers;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
        add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
        add(routed, e.d_type, g_.n_embd);
        if (mmq::read_past_bytes(e.gu_type, g_.n_embd) == 0 && mmq::read_past_bytes(e.d_type, g_.n_ff_exp) == 0) {
            add(pointers, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(pointers, e.d_type, g_.n_embd);
        }
    }
    all = routed;
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
    auto pointer_weights = [&](int t, int64_t rows) {
        return std::find(pointers.begin(), pointers.end(), std::make_pair(t, rows)) != pointers.end();
    };
    for (const auto& [t, rows] : all) mmq::load(t, rows, pointer_weights(t, rows));
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows, pointer_weights(t, rows));
        }
    // --gpu-mode peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the main
    // card. In --gpu-mode split the tier has no peer card, so this stays empty and the single-card path is
    // untouched; a card whose buffers do not fit falls back to the main card staging its experts.
    if (has_stq_ && tier_ && tier_->peer()) {
        uint64_t max_blob = 0;
        for (const ExpertLayer& e : m_.pack().experts) {
            if (!layer_is_exl3(e)) continue;
            for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
        }
        stq_peers_.resize(tier_->peers().size());
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            StqPeerPrefill::Dims dims;
            dims.main_device = device_;
            dims.peer_device = tier_->peers()[c]->device();
#ifdef XOLOTL_PEER_VOLTA
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dims.peer_device) != cudaSuccess) {
                err = "cannot determine peer compute capability";
                return false;
            }
            if (major < 8) {
                xolotl::log::info("xolotl deepseek41", "card %d serves decode only, main card stages prompt experts", dims.peer_device);
                continue;
            }
#endif
            dims.n_embd = g_.n_embd;
            dims.n_ff = g_.n_ff_exp;
            // a wider chunk is the main card's alone; the last layers of a prompt, whose chunks are short, still share
            dims.max_tokens = std::min(cap_, prefillp::kTierChunk);
            dims.max_rows = (int64_t) dims.max_tokens * g_.n_used;
            dims.max_blob_bytes = max_blob;
            dims.window = m_.card_window(dims.peer_device);
            dims.peer_reserve_bytes = tier_->peer_reserve_bytes(c);
            dims.enable_reduce = (tier_->peer_homes() == 0);
            dims.allow_fp16_x = (x_f16_ != nullptr);
            auto sp = std::make_unique<StqPeerPrefill>();
            std::string pe;
            if (!sp->open(dims, pe)) {
                xolotl::log::warn("xolotl deepseek41",
                                  "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                  dims.peer_device, pe.c_str());
                continue;
            }
            if (sp->fp16_x_only()) {
                xolotl::log::info("xolotl deepseek41",
                                  "peer STQ prefill on card %d opened in FP16-activation mode (tight peer VRAM)",
                                  dims.peer_device);
            }
            stq_peers_[c] = std::move(sp);
        }
    }
    return true;
}

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens) {
    core::OnDevice here(device_);
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
}

void PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
    ids_x_f16_ready_ = false;
    cudaEventRecord(ids_ev_in_, st);
    cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
    cudaMemcpyAsync(h_ids_, ids, (size_t) T * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
    cudaEventRecord(ids_ev_out_, ids_st_);
    if (x && has_stq_ && x_f16_ && T >= 64 && layer_is_exl3(m_.pack().experts[(size_t) il]) &&
        stq_peer_for(il - tier_lo_) != nullptr) {
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) g_.n_embd, st);
        cudaEventRecord(x_f16_ev_, st);
        ids_x_f16_ready_ = true;
    }
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    if (il == tier_lo_) {
        stop_prefetch();
        ahead_ = false;
        ahead_primed_ = true;
        if (!has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs) {
            ahead_ = start_ahead();
            if (ahead_) {
                const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                std::string ignored;
                while (issued_ < target) {
                    if (!issue_next(ignored)) break;
                }
            }
        }
    }
}

bool PrefillFfnImpl::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
            std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = xolotl::prefill::mmq;
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_.expert_tier(terr);
        if (!tier_ && !terr.empty()) xolotl::log::warn("xolotl deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    if (layer_is_exl3(el)) {
        ahead_primed_ = false;
        return routed_stq(il, T, x, ids, w, out, st, err);
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
        stop_prefetch();
        ahead_ = false;
        if (tier_ && (int64_t) T * K >= prefillp::kAheadPairs) ahead_ = start_ahead();
    }
    ahead_primed_ = false;
    if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
    bool has_pre_ev = false;
    if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
        has_pre_ev = true;
    } else {
        cudaStreamSynchronize(st);
        xolotl::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
    }
    const int buf = il & 1;
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = h_map_[buf];
    std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    std::vector<int> used;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!by[(size_t) e].empty()) used.push_back(e);
    Share share;
    if (tier_ && !plan_share(il, T, x, w, by, used, share, map_h, stream, err, has_pre_ev ? (void*) ids_ev_in_ : nullptr))
        return false;

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
    int64_t pos = 0;
    size_t bnd_off = 0;
    for (size_t b0 = 0; b0 < used.size();) {
        // experts of this launch: up to kStageExperts, up to max_rows_ rows
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
            if (nb > 0 && rows + c > max_rows_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ & 1];
        cudaEventSynchronize(B.copied);                  // the pinned staging of the launch before last is free
        cudaStreamWaitEvent(copy_, B.done, 0);           // so is its device buffer
        std::vector<int> from_file;
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = B.blobs + staged_stride(el) * (size_t) q;
            core::ExpertTier::Source src;
            if (tier_) src = tier_->locate(il - tier_lo_, e);
            if (src.dev && zero_copy) {
                B.h_w_gu[q] = src.dev;
                B.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            } else if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, L.bytes, cudaMemcpyHostToDevice, copy_);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            } else {
                from_file.push_back(q);
                B.h_w_gu[q] = dst;
                B.h_w_dn[q] = dst + L.down_off;
            }
        }
        if (!from_file.empty()) {
            std::atomic<bool> read_ok{true};
            std::atomic<size_t> next{0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                    const int q = from_file[i];
                    const int e = used[b0 + (size_t) q];
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            if (!read_ok) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            for (int q : from_file)
                cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) q, B.host + slot_ * (size_t) q, L.bytes,
                                cudaMemcpyHostToDevice, copy_);
        }
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(B.copied, copy_);
        int32_t* const tok_h = h_tok_[buf] + pos;
        int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
        int32_t tok_n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
        bnd_off += (size_t) (nb + 1);
        cudaStreamWaitEvent(st, B.copied, 0);
        mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        mmq::Product p;
        p.w = zero_copy ? nullptr : B.blobs;
        p.w_ptrs = zero_copy ? B.w_gu : nullptr;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) g_.n_ff_exp;
        p.w_cols = g_.n_embd;
        p.expert_bytes = staged_stride(el);
        p.n = nb;
        p.xq = xq1_;
        p.bounds = bnd_d;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        ctx_.run(p, st);
        const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
        mmq::Product d;
        d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
        d.w_ptrs = zero_copy ? B.w_dn : nullptr;
        d.type = el.d_type;
        d.w_rows = g_.n_embd;
        d.w_cols = g_.n_ff_exp;
        d.expert_bytes = staged_stride(el);
        d.n = nb;
        d.xq = xq2_;
        d.bounds = bnd_d;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = g_.n_embd;
        ctx_.run(d, st);
        cudaEventRecord(B.done, st);
        b0 += (size_t) nb;
        pos += rows;
    }
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
        cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
    if (!finish_share(share, stream, err)) return false;
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
    return true;
}

bool PrefillFfnImpl::shared(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    auto Tn = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    namespace mmq = xolotl::prefill::mmq;
    if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
        err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
        return false;
    }
    float* sg = gu_;
    float* su = gu_ + (size_t) kSharedRows * nf;
    // the three dense products over sub-chunks of kSharedRows tokens
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
        dense(gt, nf, n, xq1_, nc, sg, stream);
        if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
        dense(up, nf, n, xq1_, nc, su, stream);
        const float* xs = x + (size_t) t0 * n;
        kernels::lora_add(sg, xs, nc, 1, n, nf, m_.lora(il, LoraSite::Gate), stream);
        kernels::lora_add(su, xs, nc, 1, n, nf, m_.lora(il, LoraSite::Up), stream);
        mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
        dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        if (const kernels::Lora ld = m_.lora(il, LoraSite::Down)) {   // its input as floats: over the gate's rows, read above
            kernels::swiglu_clamped(sg, su, g_.clamp_shexp[(size_t) il], sg, 1, (int64_t) nf * nc, (int64_t) nf * nc, stream);
            kernels::lora_add(out + (size_t) t0 * n, sg, nc, 1, nf, n, ld, stream);
        }
        if (const kernels::Abl a = m_.abl(il); a.q) kernels::abl_project(out + (size_t) t0 * n, nullptr, nc, n, a.q, a.k, a.s1, stream);
    }
    return true;
}

void PrefillFfnImpl::set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
    split_share_ = share;
    split_rates_ = rates;
}

void PrefillFfnImpl::set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) {
    split_stq_ = peer;
    split_stq_rates_ = rates;
}

bool PrefillFfnImpl::dense_rows_bf16(const uint16_t* w, int rows, int cols, const float* x, int T, float* out, void* stream) {
    // one BF16 product, its input rounded to BF16: faster, the answers move a little more than between two runs. XOLOTL_ENGRAM_CUBLAS=0: without the rounding
    static const bool on = [] { const char* e = std::getenv("XOLOTL_ENGRAM_CUBLAS"); return !e || std::atoi(e) != 0; }();
    if (!on || !blas_ || !gu_) return false;
    core::OnDevice here(device_);
    const cudaStream_t st = (cudaStream_t) stream;
    if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) return false;
    // gu_ is the layer's scratch and free before its experts run: the rows it holds as BF16 go at once
    const int64_t piece = std::min<int64_t>(T, max_rows_ * g_.n_ff_exp * 4 / (int64_t) cols);
    const float one = 1.0f, zero = 0.0f;
    if (piece < 1) return false;
    for (int64_t t0 = 0; t0 < T; t0 += piece) {
        const int nc = (int) std::min<int64_t>(piece, T - t0);
        auto* const xb = reinterpret_cast<uint16_t*>(gu_);
        cast_f32_to_bf16(x + (size_t) t0 * cols, xb, (int64_t) nc * cols, st);
        // a piece that fails leaves nothing behind that the caller's own product does not write again
        if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, rows, nc, cols, &one, w, CUDA_R_16BF, cols, xb, CUDA_R_16BF, cols, &zero,
                         out + (size_t) t0 * rows, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            return false;
    }
    return true;
}

bool PrefillFfnImpl::dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) {
    core::OnDevice here(device_);
    namespace mmq = xolotl::prefill::mmq;
    if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
        xolotl::prefill::mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
        p.n = 1;
        p.xq = xq1_;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = out + (size_t) t0 * rows;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }
    return true;
}

// y[nc][rows] = x . W^T over bounds {0, nc}
void PrefillFfnImpl::dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
    xolotl::prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = xolotl::prefill::mmq::matrix_bytes(w->type, rows, cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = sbnd_;
    p.ids = ident_;
    p.total_rows = nc;
    p.max_rows = nc;
    p.dst = dst;
    p.ld_dst = rows;
    ctx_.run(p, stream);
}

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace xolotl::models::deepseek41
