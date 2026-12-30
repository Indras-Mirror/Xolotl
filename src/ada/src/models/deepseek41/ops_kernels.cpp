// src/models/deepseek41/ops_kernels.cpp - KernelOps setup, cache save and restore, batch opening and position staging.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "xolotl/core/alloc_granule.hpp"
#include "xolotl/core/vmm.hpp"

namespace xolotl::models::deepseek41 {

KernelOps::~KernelOps() {
    core::OnDevice here(dev_);
    batch_.reset();
    for (cudaEvent_t e : br_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : br_)
        if (s) cudaStreamDestroy(s);
    for (void* p : allocs_) cudaFree(p);
}

bool KernelOps::init(uint64_t extra_fixed, std::string& err) {
    core::OnDevice here(dev_);
    const int nl = g_.n_layers;
    int least = 0, greatest = 0;   // the branches can hold the chain up (the compressor, the selection): the top priority
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    for (cudaStream_t& s : br_)
        if (cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's streams";
            return false;
        }
    for (cudaEvent_t& e : br_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create the attention's events";
            return false;
        }
    // the conversation's region: every own layer's ring, the kv-source layers' compressor state, the positions and the
    // session's own bytes, carved from one fixed region of the pool (a region maps whole allocation granules)
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint8_t* fixed = static_cast<uint8_t*>(fixed_.add_fixed(fixed_bytes(m_, card_, extra_fixed), err));
    if (!fixed) return false;
    const auto carve = [&](uint64_t b) {
        uint8_t* p = fixed;
        fixed += aligned(b);
        return p;
    };
    dpos_ = (int32_t*) carve((uint64_t) nl * kPosStride * 4);
    extra_ = extra_fixed ? carve(extra_fixed) : nullptr;
    ring_.assign((size_t) nl, nullptr);
    comp_kv_.assign((size_t) nl, nullptr);
    comp_ik_.assign((size_t) nl, nullptr);
    pk_.resize((size_t) nl);
    st_kv_.assign((size_t) nl, nullptr);
    st_sc_.assign((size_t) nl, nullptr);
    cws_l_.assign((size_t) nl, nullptr);
    for (int il = 0; il < nl; ++il) {
        if (m_.card_of(il) != card_) continue;   // a card allocates only the layers it runs (and its streams above)
        // the ring and the compressor's state live with the conversation (fixed regions of the pool)
        ring_[il] = carve((uint64_t) kWindowSlots * win_row_bytes(fmt_));
        if (g_.compress_ratio[(size_t) il] && kv_source(il) == il) {
            const int ratio = g_.compress_ratio[(size_t) il];
            // the caches reserve the address range of the whole context and are backed from the model's KV pool as
            // positions arrive, a row at a time (a layer's PooledKv counts its rows)
            const int64_t cap = (int64_t) ctx_ / ratio + 1;
            comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err));
            comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
            if (!comp_ik_[il]) return false;
            st_kv_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
            st_sc_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
            cws_l_[il] = carve(compress_workspace_bytes());
        }
    }
    float tab[kRopePairs];
    rope_freq_table(RopeParams{}, tab);
    if (!alloc((void**) &freq_[0], sizeof(tab))) return oom(err);
    xolotl::core::device_copy(freq_[0], tab, sizeof(tab), cudaMemcpyHostToDevice);
    rope_freq_table(RopeParams{g_.comp_rope_base, 1.f / g_.yarn_factor, 1.f, g_.yarn_beta_fast, g_.yarn_beta_slow,
                               g_.yarn_orig_ctx}, tab);
    if (!alloc((void**) &freq_[1], sizeof(tab))) return oom(err);
    xolotl::core::device_copy(freq_[1], tab, sizeof(tab), cudaMemcpyHostToDevice);
    if (m_.steers()) {
        if (!alloc((void**) &steer_k_, sizeof(float))) return oom(err);
        steer_ = m_.steer_scale();
        xolotl::core::device_copy(steer_k_, &steer_, sizeof(float), cudaMemcpyHostToDevice);
        if (m_.steer_skips()) {
            if (!alloc((void**) &steer_rows_, kMaxT * sizeof(float))) return oom(err);
            if (cudaHostAlloc((void**) &h_steer_, kMaxT * sizeof(float), cudaHostAllocPortable) != cudaSuccess) return oom(err);
        }
    }
    rope_[0] = rope_table_window();
    rope_[1] = rope_table_compressed(g_.comp_rope_base, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow, g_.yarn_orig_ctx);

    const size_t max_rows = (size_t) ctx_ + 1;
    if (!shared_scratch() || !shared_iws(indexer_workspace_bytes((int) max_rows))) return oom(err);
    if (cudaHostAlloc((void**) &h_pos_, (size_t) nl * kPosStride * 4, cudaHostAllocPortable) != cudaSuccess) return oom(err);
    return true;
}

// The card's shared scratch (CardScratch), made by the first session's ops on the card.
bool KernelOps::shared_scratch() {
    std::shared_ptr<void>& w = m_.ops_scratch(card_);
    if (!w) {
        auto c = std::make_shared<CardScratch>();
        c->dev = dev_;
        const int R = m_.batch_rows();
        const size_t xq = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, R), attn_out_scratch_bytes(R), 1 << 16});
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        if (!c->alloc(&c->xq, xq) || !c->alloc(&c->xq2, std::max<size_t>(q_path_scratch_bytes(R), 1 << 16)) ||
            !c->alloc((void**) &c->kvraw, (size_t) R * kLatent * 4) || !c->alloc((void**) &c->qr, (size_t) R * kAttnQRank * 4) ||
            !c->alloc((void**) &c->q, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
            !c->alloc((void**) &c->attn, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
            !c->alloc((void**) &c->oa, attn_out_scratch_floats(R) * 4) ||
            !c->alloc((void**) &c->mws, (sparse_mqa_workspace_floats(kMaxT, kTopK) + 64) * 4) ||
            !c->alloc(&c->cws, compress_workspace_bytes()) || !c->alloc((void**) &c->ids, (size_t) R * kTopK * 4) ||
            !c->alloc((void**) &c->idn, (size_t) R * 4) || !c->alloc((void**) &c->cand, (size_t) R * kMaxCandBlocks * 4) ||
            !c->alloc((void**) &c->cand_n, (size_t) R * 4) || !c->alloc((void**) &c->wpos, (size_t) R * 4) ||
            !c->alloc((void**) &c->sh_g, (size_t) nf * R * 4) || !c->alloc((void**) &c->sh_u, (size_t) nf * R * 4) ||
            !c->alloc((void**) &c->sh_h, (size_t) nf * R * 4) || !c->alloc(&c->sh_q1, kernels::native_q8_1_bytes(kAttnEmbd, R)) ||
            !c->alloc(&c->sh_q2, kernels::native_q8_1_bytes(nf, R)))
            return false;
        cudaMemset(c->ids, 0xff, (size_t) R * kTopK * 4);
        w = c;
    }
    sc_ = std::static_pointer_cast<CardScratch>(w);
    xq_ = sc_->xq;
    xq2_ = sc_->xq2;
    cws_ = sc_->cws;
    kvraw_ = sc_->kvraw;
    qr_ = sc_->qr;
    q_ = sc_->q;
    attn_ = sc_->attn;
    oa_ = sc_->oa;
    mws_ = sc_->mws;
    ids_ = sc_->ids;
    idn_ = sc_->idn;
    cand_ = sc_->cand;
    cand_n_ = sc_->cand_n;
    sh_g_ = sc_->sh_g;
    sh_u_ = sc_->sh_u;
    sh_h_ = sc_->sh_h;
    sh_q1_ = sc_->sh_q1;
    sh_q2_ = sc_->sh_q2;
    return true;
}

size_t KernelOps::cache_bytes(int64_t positions) const {
    size_t total = 0;
    each_cache(positions, [&](uint8_t*, uint64_t bytes) { total += bytes; });
    return total;
}

// Each kv-source layer as a K/V entry: its latents and index keys by row, a row being `ratio` cells, tagged with
// the rows' format.
bool KernelOps::save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    cudaStreamSynchronize((cudaStream_t) stream);
    kv.clear();
    for (int il = 0; il < g_.n_layers; ++il) {
        if (pk_[(size_t) il].empty()) continue;
        const int64_t ratio = g_.compress_ratio[(size_t) il];
        if (lat_b_ % (uint64_t) ratio || idx_b_ % (uint64_t) ratio) {
            err = "deepseek41: compress ratio " + std::to_string(ratio) + " does not divide a cache row";
            return false;
        }
        const uint64_t rows = ctxp::cache_rows(positions, (int) ratio);
        core::ConversationKv k;
        k.format = ctxp::cell_format(fmt_);
        k.page_size = ratio;
        k.cells = (int64_t) rows * ratio;
        k.k.resize_for_overwrite(rows * lat_b_);
        k.v.resize_for_overwrite(rows * idx_b_);
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return xolotl::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(comp_kv_[(size_t) il], k.k) || !down(comp_ik_[(size_t) il], k.v)) {
            err = "deepseek41: reading a cache back failed";
            return false;
        }
        kv.push_back(std::move(k));
    }
    return true;
}

bool KernelOps::restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) {
    core::OnDevice here(dev_);
    cudaStreamSynchronize((cudaStream_t) stream);
    size_t i = 0;
    for (int il = 0; il < g_.n_layers; ++il) {
        if (pk_[(size_t) il].empty()) continue;
        if (i >= kv.size() || kv[i].page_size != g_.compress_ratio[(size_t) il] || kv[i].format != ctxp::cell_format(fmt_)) {
            err = "deepseek41: a parked conversation has other caches";
            return false;
        }
        const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from) {
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                return xolotl::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        if (!up(comp_kv_[(size_t) il], kv[i].k) || !up(comp_ik_[(size_t) il], kv[i].v)) {
            err = "deepseek41: writing a cache back failed";
            return false;
        }
        ++i;
    }
    return true;
}

size_t KernelOps::turn_bytes() const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    size_t total = 0;
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) total += ring_b;
        if (st_kv_[il]) total += 2 * (size_t) g_.compress_ratio[il] * kLatent * 4;
    }
    return total;
}

void KernelOps::turn_regions(std::vector<core::DeviceRegion>& out) const {
    const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
    for (size_t il = 0; il < ring_.size(); ++il) {
        if (ring_[il]) out.push_back({ring_[il], ring_b});
        if (st_kv_[il]) {
            const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
            out.push_back({st_kv_[il], n});
            out.push_back({st_sc_[il], n});
        }
    }
}

void KernelOps::reset() {
    win_n_ = 0;
    if (fixed_.backed() < 1) return;   // unmapped: its first position maps it zeroed
    core::OnDevice here(dev_);   // the memsets name no device: they stand where the card's state lives
    for (size_t il = 0; il < st_kv_.size(); ++il) {
        if (!st_kv_[il]) continue;
        const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
        cudaMemset(st_kv_[il], 0, n);
        cudaMemset(st_sc_[il], 0, n);
    }
}

bool KernelOps::attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                     void* stream, std::string& err) {
    if (!ensure_positions(pos0 + n_tokens, err) || !batch_open(err)) return false;
    return batch_->run(il, pos0, n_tokens, x, out, stream, err);
}

bool KernelOps::open_batch(int max_tokens, std::string& err) {
    core::OnDevice here(dev_);   // the batch attention's workspaces live on this card
    batch_.reset();
    AttnCaches c;
    c.ring = &ring_;
    c.comp_kv = &comp_kv_;
    c.comp_ik = &comp_ik_;
    c.st_kv = &st_kv_;
    c.st_sc = &st_sc_;
    c.format = fmt_;
    c.freq[0] = freq_[0];
    c.freq[1] = freq_[1];
    c.rope = rope_;
    c.steer_k = steer_k_;
    batch_ = make_attn_batch(m_, c, max_tokens, ctx_, err);
    return batch_ != nullptr;
}

bool KernelOps::set_steering(float scale, void* stream) {
    if (!steer_k_ || scale == steer_) return true;
    core::OnDevice here(dev_);
    // behind the windows queued so far: they ran with the strength they were asked for
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpy(steer_k_, &scale, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    steer_ = scale;
    return true;
}

void KernelOps::stage_steer(int32_t before, const int32_t* tokens, int T, void* stream) {
    if (!steer_rows_) return;
    for (int t = 0; t < kMaxT; ++t) h_steer_[t] = t < T && m_.steer_skip(tokens[t], t ? tokens[t - 1] : before) ? 0.0f : steer_;
    cudaMemcpyAsync(steer_rows_, h_steer_, kMaxT * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t) stream);
}

void KernelOps::close_batch() {
    core::OnDevice here(dev_);
    batch_.reset();
}

bool KernelOps::batch_open(std::string& err) const {
    if (!batch_) err = "deepseek41: the batched attention runs only inside a prompt read";
    return batch_ != nullptr;
}

bool KernelOps::stage_token(int64_t pos, int T, void* stream, std::string& err) {
    core::OnDevice here(dev_);   // the sync and the tier's reclaim below stand on this card
    if (pos + T > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    if (!ensure_positions(pos + T, err)) return false;
    if (lent_here_) {
        // the caches took the tier's slots: what is left above the reserve goes back to it now, as no prompt path
        // closes after a short read
        lent_here_ = false;
        std::string e;
        cudaDeviceSynchronize();
        if (!tier_->reclaim(e, true)) xolotl::log::warn("xolotl deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tier_->grow();
    }
    if (!ensure_tier(err)) return false;
    commit_window(pos, stream);
    if (T > 1) {
        win_pos0_ = pos;
        win_n_ = T;
    }
    return stage_positions(pos, T, stream);
}

void KernelOps::commit_window(int64_t next_pos, void* stream) {
    if (!win_n_) return;
    const int q = (int) std::clamp<int64_t>(next_pos - win_pos0_, 0, win_n_);
    win_n_ = 0;
    for (int il = 0; il < g_.n_layers; ++il)
        if (m_.card_of(il) == card_ && g_.compress_ratio[(size_t) il] && kv_source(il) == il)
            compress_window_commit(compress_args(il), dpos_ + il * kPosStride, q, cws_l_[il], stream);
}

bool KernelOps::attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    if (T > staged_T_) {
        err = "deepseek41: window attention called for a window that was not staged";
        return false;
    }
    return attn_impl(il, T, x, out, stream, err);
}

// Backs the compressed caches up to `positions` from the model's KV pool: refused, with nothing changed, when the pool
// is short (kv_pool_short). When the card is full the expert tier gives back its loan of spare slots and the mapping is
// tried again; when that is not enough (a step maps a granule on every layer at once) it lends all its slots, as a long
// prompt read does, and stage_token takes back what is left.
bool KernelOps::ensure_positions(int64_t positions, std::string& err) {
    pool_short_ = false;
    if (positions <= backed_positions_) return true;
    if (positions > ctx_) {
        err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
        return false;
    }
    core::OnDevice here(dev_);   // the mappings and the tier's slots are the card's own
    core::SharedKvPool& pool = m_.kv_pool(card_);
    uint64_t need = 0;
    {
        need = fixed_.growth(1);
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty()) need += pk_[(size_t) il].growth(rows_of(il, positions));
        const std::lock_guard<std::mutex> lk(pool.mu);
        if (need > pool.pool.free()) {
            pool_short_ = true;
            err = "deepseek41: the KV pool has no room for " + std::to_string(positions) + " positions in this session (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::string e;
        bool ok = true;
        const uint64_t keep = tier_ ? tier_->free_floor() : 0;
        if (fixed_.backed() < 1) {
            bool refused = false;
            ok = fixed_.back(1, pool, nullptr, refused, e, keep);
        }
        for (int il = 0; il < g_.n_layers && ok; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            bool refused = false;
            ok = pk_[(size_t) il].back(rows_of(il, positions), pool, nullptr, refused, e, keep);
        }
        if (ok) {
            backed_positions_ = positions;
            return true;
        }
        if (attempt == 0 && tier_) {
            cudaDeviceSynchronize();
            tier_->shrink();
            continue;
        }
        if (attempt == 1 && tier_ && tier_->partial_lend() && need > 0) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            if (tier_->lend(need)) {
                if (tier_->slots() < before) {
                    lent_here_ = true;
                    xolotl::log::warn("xolotl deepseek41", "the compressed caches borrowed VRAM tier slots at %lld positions",
                                      (long long) positions);
                }
                continue;
            }
        }
        if (attempt <= 2 && tier_) {
            const int64_t before = tier_->slots();
            cudaDeviceSynchronize();
            tier_->lend_all();
            if (tier_->slots() < before) {   // a prompt path that lent the tier on purpose keeps it
                lent_here_ = true;
                xolotl::log::warn("xolotl deepseek41", "the compressed caches took the VRAM tier's slots at %lld positions",
                                  (long long) positions);
            }
            attempt = 2;
            continue;
        }
        err = "deepseek41: not enough free device memory for a context of " + std::to_string(positions) +
              " tokens (" + e + "); a smaller --max-context leaves more for the expert tier";
        return false;
    }
    return false;
}

uint64_t KernelOps::fixed_bytes(const DsModel& m, int card, uint64_t extra_fixed) {
    const Geometry& g = m.geo();
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t b = aligned((uint64_t) g.n_layers * kPosStride * 4) + aligned(extra_fixed);
    for (int il = 0; il < g.n_layers; ++il) {
        if (m.card_of(il) != card) continue;
        b += aligned((uint64_t) kWindowSlots * win_row_bytes(m.cache_format()));
        if (g.compress_ratio[(size_t) il] && kv_source(il) == il)
            b += 2 * aligned((uint64_t) g.compress_ratio[(size_t) il] * kLatent * 4) + aligned(compress_workspace_bytes());
    }
    return b;
}

core::KvFloorShape DsModel::kv_floor_shape(int card) const {
    const Geometry& g = geo();
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t fixed = KernelOps::fixed_bytes(*this, card, session_rows_bytes(card));
    const uint64_t lat_b = ctxp::latent_row_bytes(cache_format()), idx_b = ctxp::index_row_bytes(cache_format());
    std::vector<int> ratios;   // the card's kv-source layers: their caches' rows over the whole context
    for (int il = 0; il < g.n_layers; ++il)
        if (card_of(il) == card && g.compress_ratio[(size_t) il] && kv_source(il) == il) ratios.push_back(g.compress_ratio[(size_t) il]);
    const int64_t ctx = context();
    core::KvFloorShape s;
    s.label = cards() > 1 ? "CUDA" + std::to_string(card_device(card)) : std::string();
    s.plan.slots = sessions();
    s.plan.context = ctx;
    s.plan.conv = [=](int64_t p) {
        uint64_t n = core::kv_pages(fixed, gran);
        for (const int r : ratios) {
            const uint64_t rows = std::min<uint64_t>(ctxp::cache_rows(p, r), (uint64_t) (ctx / r + 1));
            n += core::kv_pages(rows * lat_b, gran) + core::kv_pages(rows * idx_b, gran);
        }
        return n;
    };
    // the expert tier, opened after the floor, keeps its least placement beside the staging the session makes first
    s.after = session_bytes() + core::ExpertTier::least_free(tier_spec(card), tier_reserve(card));
    return s;
}

void KernelOps::trim_to(int64_t keep) {
    if (keep >= backed_positions_) return;
    core::OnDevice here(dev_);
    for (int il = 0; il < g_.n_layers; ++il)
        if (!pk_[(size_t) il].empty()) pk_[(size_t) il].trim(keep > 0 ? rows_of(il, keep) : 0, m_.kv_pool(card_));
    if (keep <= 0) fixed_.trim(0, m_.kv_pool(card_));
    backed_positions_ = keep;
}

uint64_t KernelOps::kv_backing() const {
    uint64_t n = fixed_.backing();
    for (const core::PooledKv& p : pk_) n += p.backing();
    return n;
}

bool KernelOps::stage_positions(int64_t pos0, int T, void* stream) {
    for (int il = 0; il < g_.n_layers; ++il) {
        const int ratio = g_.compress_ratio[(size_t) il];
        int32_t* h = h_pos_ + il * kPosStride;
        for (int t = 0; t < T; ++t) {
            const int32_t p32 = (int32_t) (pos0 + t);
            const int32_t start = std::max<int32_t>(0, p32 - (kWindow - 1));
            h[t] = p32;
            h[kMaxT + t] = start;
            h[2 * kMaxT + t] = p32 - start + 1;
            h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
        }
    }
    cudaMemcpyAsync(dpos_, h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    staged_pos_ = pos0;
    staged_T_ = T;
    return true;
}

bool KernelOps::attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
               std::string& err) {
    (void) token;
    if (staged_pos_ != pos || staged_T_ != 1) {
        err = "deepseek41: attention called for a position that was not staged";
        return false;
    }
    return attn_impl(il, 1, x, out, stream, err);
}

std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card, uint64_t extra_fixed) {
    auto o = std::make_unique<KernelOps>(model, card);
    if (!o->init(extra_fixed, err)) return nullptr;
    return o;
}

uint64_t DsModel::session_bytes() const { return staged_bytes(expert_staging(*this)); }

uint64_t DsModel::slot_buffer_bytes(int) const { return 2 * core::cuda_malloc_bytes(sizeof(float) * kRopePairs); }   // KernelOps::init's freq_

core::ExpertTier::Reserve DsModel::tier_reserve(int card) const {
    const prefillp::Dims d = prompt_dims();
    const uint64_t mod_room = d.stq_dq_bytes > 0 ? kStqModuleRoom : kModuleRoom;
    const uint64_t caches = context_bytes(card);
    core::ExpertTier::Reserve r;
    // the caches of one full-context conversation grow into the reserve beside the copies (the slots' caches beside it
    // come from the KV pool as they grow, the tier giving its copies way); a prompt borrows the copies; a card of a
    // split counts only its own layers' caches, and the image encoder opens with the first card's tier alone
    r.copies = caches + mod_room;
    r.caches = caches;
    // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
    // caches are small) the largest chunk the context allows
    const uint64_t prompt_room = std::max(caches + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                          prefillp::workspace_bytes(d, (int) std::min<int64_t>(prefillp::kTierChunk, context())));
    // (a pack with EXL3 / STQ experts stages no groups ahead: prefillp::chunk_bytes)
    r.homes = prompt_room + (d.stq_dq_bytes > 0 ? 0 : prefillp::ahead_bytes(d)) + prefillp::kMargin + mod_room + (card == 0 && pack_.vision.bytes ? kVisionRoom : 0);
    r.beside_homes = prefillp::workspace_bytes(d, prefillp::kShortChunk) + prefillp::kShortMargin;
    r.modules = mod_room;
    return r;
}

}  // namespace xolotl::models::deepseek41
