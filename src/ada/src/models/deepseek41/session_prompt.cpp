// src/models/deepseek41/session_prompt.cpp - Session prompt prefill: chunks, images, embeddings, the prompt path open and close, and the feature taps.
#include "models/deepseek41/session_internal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace xolotl::models::deepseek41 {

// XOLOTL_WINDOW_TAIL=N (a measurement): the last N tokens of a one-shot prompt run as decode windows of 4, routed as an answer's
// are, and timed. The text is given, so two builds or settings do the same work, which two answers never do.
// XOLOTL_WINDOW_LOGITS=FILE writes every row's logits (floats) instead: what two settings answer, row by row.
static int window_tail() {
    static const int n = [] { const char* e = std::getenv("XOLOTL_WINDOW_TAIL"); return e ? std::atoi(e) : 0; }();
    return n;
}

model::Result Session::timed_windows(const model::PrefillRequest& r) {
    const int tail = window_tail();
    model::PrefillRequest head = r;
    head.n_tokens = head.total_tokens = r.n_tokens - tail;
    head.rows_after = 0;
    if (model::Result h = prefill_chunk(head); h.status != model::Status::Ok) return h;
    release_short_prompt();
    close_prompt_path();
    LossyWindow lossy(*this);   // routed as an answer's windows are
    const char* const lp = std::getenv("XOLOTL_WINDOW_LOGITS");
    const std::unique_ptr<FILE, int (*)(FILE*)> lfile(lp ? std::fopen(lp, "wb") : nullptr, [](FILE* f) { return f ? std::fclose(f) : 0; });
    FILE* const lf = lfile.get();
    std::vector<float> rows(lf ? (size_t) 4 * (size_t) g_.n_vocab : 0);
    std::string err, line;
    auto t0 = std::chrono::steady_clock::now();
    double all = 0;
    int windows = 0, part = 0;
    for (int i = 0; i < tail; i += 4) {
        const int w = std::min(4, tail - i);
        if (lf) {   // every row's logits for a comparison of what two settings answer (not timed)
            int32_t next[4];
            if (!step(r.tokens + head.n_tokens + i, w, head.n_tokens + i, true, next, rows.data(), err)) return {model::Status::Error, err};
            std::fwrite(rows.data(), 4, (size_t) w * (size_t) g_.n_vocab, lf);
        } else if (!step(r.tokens + head.n_tokens + i, w, head.n_tokens + i, false, nullptr, nullptr, err)) {
            return {model::Status::Error, err};
        }
        ++windows, ++part;
        if (part < 25 && i + 4 < tail) continue;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "the timed windows failed"};
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        line += " " + std::to_string((int) (ms / part * 10) / 10.0).substr(0, 4);
        all += ms;
        part = 0;
        t0 = now;
    }
    xolotl::log::info("xolotl deepseek41", "WINDOW TAIL: %d windows, %.2f ms each; by 25:%s", windows, all / windows, line.c_str());
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (static bool timed = false; !timed && window_tail() > 0 && !r.more && r.pos == 0 && r.n_images == 0 && r.n_tokens > window_tail() + 256) {
        timed = true;
        return timed_windows(r);
    }
    if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(r.pos);
    settle_tier();
    {
        std::string fe;
        if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
    }
    if (!in_prompt_ || r.pos == 0) {
        m_.refresh_steering();
        m_.refresh_lora();
        m_.refresh_expert_bias();
        forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
    }
    in_prompt_ = r.more;
    const bool pictures = r.n_images > 0;   // the decode windows below read text only
    if (pictures || (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt)) {
        std::string err;
        const int batched = r.n_tokens;
        // a read closed between chunks for the windows reopens for its remaining tokens, so a short
        // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
        const int prev_plan = reopen_plan_;
        const int plan_tokens = prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more);
        reopen_plan_ = 0;
        // a final short tail after a yield boundary runs decode windows on the whole tier
        // instead of reopening a prompt workspace just for a handful of tokens
        const int step_tail = m_.prompt_dims().stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
        if (!prefill_ && !pictures && !r.more && r.n_tokens < step_tail && std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
            if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            return {};
        }
        {
            if (plan_tokens > prefillp::short_prompt(m_.prompt_dims())) release_short_prompt();
            open_prompt_path(plan_tokens);
            if (plan_tokens >= kLendTierTokens) lend_tiers(prefill_lend_bytes(plan_tokens));
            // the caches take their memory before the prompt workspaces do
            if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
            if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                // a long context's caches left no room: a short prompt/tail runs decode windows
                // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                if (!pictures && r.n_tokens < step_tail) {
                    if (short_prompt_) {
                        short_prompt_ = false;
                        if (!r.more) in_prompt_ = false;
                    } else {
                        close_prompt_path(/*reset_prompt=*/!r.more);
                    }
                    if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                        in_prompt_ = false;
                        return {model::Status::Error, err};
                    }
                    return {};
                }
                err.clear();
                short_prompt_ = false;
                lend_tiers(prefill_lend_bytes(plan_tokens));
                if (!make_prefill_fit(plan_tokens, err)) {
                    err.clear();
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                }
            }
            if (split_) prefill_->open_split_shares(plan_tokens, /*allow_skip=*/r.rows_after >= 0);
            tap_features();
            if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r, r.next_tokens, r.next_n, r.images, r.n_images))
                return prompt_failed(err);
            kv_valid_ = (int64_t) hist_.size();
            if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
            if (!r.more) {
                close_prompt_path();
            } else if (r.between) {   // the windows run on the whole tier between the chunks
                reopen_plan_ = plan_tokens;
                close_prompt_path(/*reset_prompt=*/false);
            }
        }
        return {};
    }
    // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
    if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
    {
        std::string err;
        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
            in_prompt_ = false;
            return {model::Status::Error, err};
        }
    }
    return {};
}

model::Result Session::prepare() {
    std::string e;
    // Allocate small pinned staging (CardScratch, h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->ensure_staging(e)) return {model::Status::Error, e};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
    return {};
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
    return n;
}

void Session::end_prompt() {
    in_prompt_ = false;
    reopen_plan_ = 0;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (prefill_) {
        prefill_->cancel_ahead();
        close_prompt_path();
    }
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (bias == nullptr) {   // no bias to upload, so no card to reach
        draws_.set_bias(nullptr, nullptr, e);
        return {};
    }
    ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, e};
    return {};
}

model::Result Session::set_steering(const float* scale) {
    if (!m_.steers()) return BatchSession::set_steering(scale);
    const float k = scale ? *scale : m_.steer_scale();
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->set_steering(k, stream_on(c))) return {model::Status::Error, "the steering strength could not be copied to the card"};
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) {
    std::string err;
    core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
    core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
    if (!image_) {   // this slot's image buffers, filled per request
        image_ = t0 ? m_.prompt_host().take_image() : nullptr;
        if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
    }
    vision::Image& img = image_->picture;
    if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
    // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
    // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
    const auto above_floor = [&] {
        size_t free_b = 0, total_b = 0;
        if (xolotl::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return !t0 || free_b >= t0->free_floor();
    };
    const auto lend = [&] {
        if (!t0) return false;
        cudaStreamSynchronize(stream_on(0));
        t0->lend_all();
        return true;
    };
    // A driver that pages device memory (Windows, WSL2) refuses no allocation by default: past the card's end it moves memory
    // to the host, and the encoder then runs over the bus for a minute. There the room is made before the allocation, from as
    // few of the tier's copies as it takes; elsewhere the refusals below ask for it.
    const auto make_room = [&](uint64_t bytes) {
        if (!t0 || !platform::gpu_memory_pages()) return;
        const uint64_t want = bytes + std::max<uint64_t>(t0->free_floor(), core::kPagedRuntimeFloor);
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= want) return;
        cudaStreamSynchronize(stream_on(0));
        if (!t0->lend(want - t0->free_floor())) t0->lend_all();
    };
    if (!vis_) {
        release_short_prompt();
        cudaStreamSynchronize(stream_on(0));
        vis_borrowed_ = true;
        if (t0) t0->shrink();
        vision::Mmproj mp;
        if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
        vis_merge_ = mp.hp().merge;
        vis_min_pixels_ = mp.hp().min_pixels;
        make_room(mp.tensor_bytes() +
                  VisionEncoder::work_bytes(plan_image(img.w, img.h, vis_merge_, vis_min_pixels_), mp.hp().proj));
        vis_ = std::make_unique<VisionEncoder>();
        bool loaded = vis_->init(mp, m_.vision_blas(), err);
        if (!loaded && lend()) {
            vis_ = std::make_unique<VisionEncoder>();
            err.clear();
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded) { images_done(); return {model::Status::Error, err}; }
    }
    const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
    if (!vis_->holds(pl)) make_room(VisionEncoder::work_bytes(pl, vis_->width()));   // a larger picture, or what the upload rounded up
    bool room = vis_->reserve(pl, err) && above_floor();
    if (!room && lend()) {
        err.clear();
        room = vis_->reserve(pl, err) && above_floor();
    }
    if (!room) {
        if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
        images_done();
        return {model::Status::Error, err};
    }
    std::vector<float>& patches = image_->patches;
    image_patches(img, pl, patches);
    if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
    n_rows = pl.n_tokens();
    return {};
}

void Session::images_done() {
    if (image_) {   // the picture's decode and patch rows leave with the request
        std::vector<uint8_t>().swap(image_->picture.rgb);
        std::vector<float>().swap(image_->patches);
    }
    if (!vis_borrowed_) return;
    vis_borrowed_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    vis_.reset();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
            if (!t->reclaim(e, true)) xolotl::log::warn("xolotl deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow_start();
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->grow_finish();
    }
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks& callbacks) {
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(pos);
    settle_tier();
    std::string err;
    if (n_rows > prefillp::short_prompt(m_.prompt_dims())) release_short_prompt();
    if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
    reopen_plan_ = 0;
    in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
    open_prompt_path(n_rows);
    if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(n_rows, err)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(n_rows));
        if (!make_prefill_fit(n_rows, err)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(n_rows, err)) return prompt_no_room(err);
        }
    }
    if (split_) prefill_->open_split_shares(n_rows, /*allow_skip=*/false);
    tap_features();
    if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err, callbacks)) return prompt_failed(err);
    kv_valid_ = (int64_t) hist_.size();
    close_prompt_path(/*reset_prompt=*/false);
    return {};
}

// ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
    std::string e;
    if (ensure_positions(positions, e)) return {};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
    return {model::Status::Error, e};
}

// The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
// the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
// which it gives back before the next prompt allocates them again.
// The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
// the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
bool Session::make_prefill_fit(int tokens, std::string& err) {
    // one session at a time keeps a short read's workspaces (the tier plans for one set): the holder's go first
    void*& holder = m_.short_prompt_holder();
    if (holder && holder != this) static_cast<Session*>(holder)->release_short_prompt();
    const prefillp::Dims d = prompt_dims();
    // what every card holds is what the chunk gets: a split sizes to the tighter card
    uint64_t free_b = ~0ull, total_b = 0;
    std::string why;
    for (int c = 0; c < nc_; ++c) {
        uint64_t f = 0;
        if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
            err = "deepseek41: cannot read the free device memory: " + why;
            return false;
        }
        free_b = std::min(free_b, f);
    }
    // the reserve stays free through the read: the chunk halves to fit above it
    std::string te;
    uint64_t floor_b = 0;
    for (int c = 0; c < nc_; ++c)
        if (core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) {
            const core::OnDevice here(m_.card_device(c));
            tier->follow_others();
            floor_b = std::max(floor_b, tier->free_floor());
        }
    const bool beside = short_prompt_;
    const uint64_t margin = std::max(beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
    // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
    // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
    // reads it without lending the VRAM expert tier
    int plan_t = beside ? prefillp::kShortChunk : tokens;   // the token count the standing plan was made for
    prefillp::Fit fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
    if (beside && !fit.chunk && tokens < plan_t) {
        plan_t = tokens;
        fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
    }
    if (!beside)
        xolotl::log::info("xolotl deepseek41", "a prompt of %d tokens reads in chunks of %d: %llu MiB of workspaces (%llu bytes a token), %llu MiB free, %llu of them kept\n",
                          tokens, fit.chunk, (unsigned long long) (prefillp::workspace_bytes(d, fit.chunk) >> 20),
                          (unsigned long long) prefillp::per_token_bytes(d), (unsigned long long) (free_b >> 20), (unsigned long long) (margin >> 20));
    if (!fit.chunk) {
        err = "deepseek41: " + fit.error;
        return false;
    }
    for (int cap = fit.chunk; cap >= prefillp::kMinChunk; cap = prefillp::smaller_chunk(cap)) {
        std::string e;
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, e) : make_prefill(m_, *op_[0], stream_on(0), cap, e);
        const uint64_t after = prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap) + margin;
        bool fits = prefill_ != nullptr;
        for (int c = 0; fits && c < nc_; ++c) {
            uint64_t f = 0;
            std::string w;
            fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
        }
        if (fits) {
            cudaGetLastError();   // a larger size that did not fit left its error behind
            if (short_prompt_) holder = this;
            return true;
        }
        prefill_.reset();
        if (!e.empty()) err = e;
    }
    if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
    return false;
}

// The model's, with the chunk no wider than a second card on a fast link shares: such a card computes its part of a chunk.
prefillp::Dims Session::prompt_dims() const {
    prefillp::Dims d = m_.prompt_dims();
    std::string e;
    if (d.max_chunk > prefillp::kTierChunk && op_[0])
        if (const core::ExpertTier* t = op_[0]->expert_tier(e))
            for (int l = 0; l < m_.geo().n_layers; ++l)
                if (const prefill::ShareRates* r = t->share_rates_for(l); r && r->link1 * 2 >= r->link0) d.max_chunk = prefillp::kTierChunk;
    return d;
}

uint64_t Session::prefill_lend_bytes(int tokens) const {
    const prefillp::Dims d = prompt_dims();
    int c = d.max_chunk;
    while (prefillp::smaller_does(c, tokens)) c = prefillp::smaller_chunk(c);
    return prefillp::chunk_bytes(d, c, tokens) + prefillp::kMargin + (256ull << 20);
}

// Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
// When need_bytes > 0 and segmented VMM lending is active, unmap only enough tail segments for the prompt
// workspaces so the remaining hottest experts stay resident in VRAM; fall back to lend_all() otherwise.
void Session::lend_tiers(uint64_t need_bytes) {
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) {
            if (need_bytes > 0 && t->partial_lend() && t->lend(need_bytes)) continue;
            t->lend_all();
        }
    }
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
    return true;
}

// A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
// nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
// for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
model::Result Session::prompt_failed(const std::string& err, model::Status status) {
    in_prompt_ = false;
    reopen_plan_ = 0;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    short_prompt_ = false;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t) continue;
        if (!t->reclaim(e, true)) xolotl::log::warn("xolotl deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->grow_finish();
    }
    return {status, err};
}

model::Result Session::positions_failed(const std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
    return prompt_failed(err);
}

void Session::open_prompt_path(int n_tokens) {
    std::string e;
    // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t || prefill_) return;
    const bool window = t->tail_in_use();   // the drive writes where experts lie now: they leave first
    short_prompt_ = !window && n_tokens <= prefillp::short_prompt(m_.prompt_dims());   // its workspaces fit beside the copies
    if (short_prompt_) return;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->shrink();
    }
    if (window) lend_tiers(prefill_lend_bytes(n_tokens));
}

void Session::settle_tier() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
    }
}

// A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
// again (core::ExpertTier::forget_use; the slots keep their experts).
void Session::forget_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
    }
}

void Session::release_short_prompt() {
    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
    if (!short_prompt_) return;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    short_prompt_ = false;
}

// A short read's workspaces stay for the next one: the tier planned for them.
void Session::close_prompt_path(bool reset_prompt) {
    if (reset_prompt) in_prompt_ = false;
    std::string e;
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t) return;
    if (short_prompt_) {
        if (prefill_) prefill_->close_split_shares();
        for (int c = 0; c < nc_; ++c) {
            if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->release_peer_reduce();
        }
        return;
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->release_peer_reduce();
        if (!tc->reclaim(e, true)) xolotl::log::warn("xolotl deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->grow_finish();
    }
}

// A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
// taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
// the card whose layer tapped, where the resolver stands for that card's rows).
void Session::tap_features() {
    if (!drafter_) return;
    prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
        const int card = m_.card_of(il);
        if (il == feat_first_on_[(size_t) card] && card == drafter_card_) drafter_->after_staging(st);
        const int slot = drafter_->feature_slot(il);
        if (slot < 0) return;
        tap_rows_ = std::min(T, kDsparkWindow);
        const size_t n = (size_t) g_.n_embd;
        dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                       dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
    };
    prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
        staged_ = false;
        feat_pos0_ = pos0 + T - tap_rows_;
        feat_n_ = tap_rows_;
        tap_rows_ = 0;
        return flush_features(pos0 + T, err);
    };
}

// The features of the last rows before `upto` (the accepted ones) go to the drafter: on a single card holding the
// drafter, project directly from device memory without a host roundtrip; otherwise read each card's slots to host.
bool Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0;
    if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
        staged_ = false;
        if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
        if (!err.empty()) return false;
    }
    if (!q) return true;
    if (!split_ && drafter_->device() == cs_[0].dev) {
        return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_, stream_, err);
    }
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    if (!split_) {
        if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        const float* src = dfeat_on(c);
        const cudaStream_t st = stream_on(c);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
            for (int r = 0; r < q; ++r)
                if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    err = "deepseek41: cannot read the drafter's features";
                    return false;
                }
        }
        if (core::window_sync::host_sync(st) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
    }
    return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
}

}  // namespace xolotl::models::deepseek41
