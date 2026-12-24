// src/models/qwen4exp/serve/prompt_split.cpp - request prompt_split operations.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "prompt_read.hpp"
#include "slot_read.hpp"

namespace xolotl::models::qwen4exp::serve {

PromptRead::SplitPlan PromptRead::split_plan(int64_t a0, int64_t b0, const char* no_split) {
    SplitPlan plan;
    if (!rt_.split_ready) return plan;   // (the start line said why)
    // every part longer than a chunk that is not read across says why, with its numbers
    auto decline = [&](const std::string& why) {
        xolotl::log::info("xolotl serve", "prompt split: %lld tokens read on CUDA0 (%s)", (long long) (b0 - a0),
                          why.c_str());
    };
    const char* skip = no_split != nullptr ? no_split : nullptr;
    if (skip != nullptr) {
        if (b0 - a0 > rt_.read_cap()) decline(skip);
        return plan;
    }
    const engine_local::SplitPart pr = rt_.split_part(a0, b0, last);
    if (!pr.why.empty()) decline(pr.why);
    if (pr.chunk <= 0) return plan;   // (no reason: the part is one chunk, not longer than one)
    if (pr.chunk > rt_.split_chunk_max) {
        decline("chunks of " + std::to_string(pr.chunk) + " tokens, above the stages' " +
                std::to_string(rt_.split_chunk_max));
        return plan;
    }
    std::vector<int> cuts = rt_.split_cuts;
    const int stages = rt_.split_stages;
    if (stages == 2) cuts[0] = rt_.split_tuner.cut();   // the stage may read fewer layers than the shares gave it
    if (stages == 2 && cuts[0] >= rt_.g.n_layers) {
        decline("the stage card is slower than CUDA0");
        return plan;
    }
    for (int k = 1; k < stages; ++k) {
        PromptStage& st = *rt_.pstages[(size_t) (stages - 1 - k)];
        const int64_t l1 = k + 1 < stages ? cuts[(size_t) k] : rt_.g.n_layers;
        const xolotl::core::OnDevice on(st.dev);
        uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
        if (!rt_.split_region(st, b0 + 64, pr.chunk, cuts[(size_t) k - 1], l1, w_at, s_at, b_at)) {
            xolotl::log::info("xolotl serve", "prompt split: %lld tokens do not fit CUDA%d's slots; read on CUDA0",
                              (long long) (b0 - a0), st.dev);
            return plan;
        }
    }
    xolotl::log::info("xolotl serve", "prompt split: %lld tokens read across, %s", (long long) (b0 - a0),
                      rt_.split_layers_text(stages, cuts).c_str());
    plan.chunk = pr.chunk;
    plan.head = pr.head;
    plan.stages = stages;
    plan.cuts = cuts;
    return plan;
}

// [a0, b0) across the cards in chunks of `chunk` tokens: the main card reads layers [0, cuts[0]) of each chunk
// and hands it on, each stage reads its layers of it and hands it on while the cards before read the next; the
// main card keeps the last chunk and reads its later layers once the stages' state is back.  Main's loan is
// made by `lend`.
// `ran` stays false when it stopped before reading anything (the caller reads the part on the main card)
bool PromptRead::read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e) {
    ran = false;
    const auto t0 = Clock::now();
    const int64_t n_tok = b0 - a0, chunk = plan.chunk, head = plan.head;
    const int64_t lb = plan.cuts[0];
    // the last chunk's first cell, from the chunks the main card reads (the one it keeps)
    const std::vector<int64_t> part_chunks = serve_loans::chunk_list(n_tok, chunk, head);
    const int64_t c_last = b0 - (part_chunks.empty() ? 0 : part_chunks.back());
    if (rt_.sp.chunk() != chunk) {
        e = "prompt split: the main card's prompt buffers are not laid out for the split's chunk";
        return false;
    }
    // the stages in pipeline order, each with its layers
    std::vector<PromptStage*> run;
    for (int k = 1; k < plan.stages; ++k) {
        PromptStage* st = rt_.pstages[(size_t) (plan.stages - 1 - k)].get();
        st->l0 = plan.cuts[(size_t) k - 1];
        st->l1 = k + 1 < plan.stages ? plan.cuts[(size_t) k] : rt_.g.n_layers;
        run.push_back(st);
    }
    PromptStage& last = *run.back();
    std::vector<xolotl::prefill::PrefillStats> st0;
    for (PromptStage* st : run) st0.push_back(st->sp.stats());
    const xolotl::prefill::PrefillStats sm0 = rt_.sp.stats();
    // the tiers' swaps land first: no copy may still write a slot a stage takes
    for (PromptStage* st : run) {
        st->tier->apply_pending(true);
        if (st->tier_at == 0) rt_.peer_landing = false;
        else rt_.xlanding[st->tier_at - 1] = 0;
    }
    auto give_back_now = [&](PromptStage& st) {
        std::string ge;
        const xolotl::core::OnDevice on(st.dev);
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        (void) (st.tier->give_back(st.lent, ge) && st.tier->give_back_wait(st.lent, ge));
    };
    auto give_back_all = [&]() {
        for (PromptStage* st : run) give_back_now(*st);
    };
    for (PromptStage* stp : run) {
        PromptStage& st = *stp;
        const xolotl::core::OnDevice on(st.dev);
        const xolotl::core::ExpertCache& pc = st.tier->cache();
        uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
        if (st.l0 >= st.l1 || !rt_.split_region(st, b0 + 64, chunk, st.l0, st.l1, w_at, s_at, b_at)) {
            e = "prompt split: too few tier slots for the prompt";
            give_back_all();
            return false;
        }
        uint8_t* base = const_cast<uint8_t*>(pc.device_slot(0));
        st.lent_slots = serve_loans::cache_slots_for(pc, (uint64_t) (base + pc.bytes() - b_at));
        const int32_t first = (int32_t) (pc.slots() - st.lent_slots);
        if (!st.tier->lend(first, st.lent, e)) {
            give_back_all();
            return false;
        }
        if (st.tier_at == 0) rt_.peer_due_lent(st.lent);
        st.buf = base + (pc.slot_offsets() ? (size_t) pc.slot_offsets()[first]
                                           : (size_t) first * xolotl::kernels::cpu::expert_layout().max_blob);
        st.buf_bytes = (uint64_t) (s_at - st.buf);
        // the stage's experts in the tier: its layers' that kept their slots
        const std::vector<int32_t>& r = st.tier->residency();
        std::fill(st.res.begin(), st.res.end(), xolotl::core::kNotResident);
        std::copy(r.begin() + (std::ptrdiff_t) (st.l0 * rt_.g.n_expert), r.begin() + (std::ptrdiff_t) (st.l1 * rt_.g.n_expert),
                  st.res.begin() + (std::ptrdiff_t) (st.l0 * rt_.g.n_expert));
        if (cudaMemcpyAsync(w_at, st.image, (size_t) st.image_bytes, cudaMemcpyHostToDevice, st.stream) !=
            cudaSuccess) {
            e = std::string("prompt split: the weights' upload: ") + cudaGetErrorString(cudaGetLastError());
            give_back_all();
            return false;
        }
        xolotl::core::prompt_session_clear(st.ss, rt_.g, (void*) st.stream);
    }
    // a part after the start of the context: each stage's layers' state so far, every cell (after the clear),
    // all cards at once
    if (a0 > 0) {
        bool ok = true;
        for (PromptStage* st : run) {
            const xolotl::core::OnDevice on(st->dev);
            ok = ok && cudaStreamSynchronize(st->stream) == cudaSuccess &&
                 xolotl::core::session_copy_state(st->ss, *view, rt_.g, st->l0, st->l1, 0, a0,
                                                  [&](void* d, const void* sr, uint64_t nb) {
                                                      return st->state_in.copy(d, sr, nb, e);
                                                  }, e,
                                                  [&](void* d, size_t dp, const void* sr, size_t sp, size_t w, size_t r) {
                                                      return st->state_in.copy_2d(d, dp, sr, sp, w, r, e);
                                                  });
        }
        for (PromptStage* st : run) ok = ok && st->state_in.wait(e);
        if (!ok) {
            if (e.empty()) e = "prompt split: a stage's state from the main session";
            give_back_all();
            return false;
        }
    }
    // (relayout waits for the stream: the weights and the session are in place after it); each stage runs alone
    // until the chain is set below
    for (PromptStage* st : run) {
        const xolotl::core::OnDevice on(st->dev);
        st->sp.set_stage(st->l0, st == &last ? -1 : st->l1, nullptr);
        if (!st->sp.relayout(chunk, st->buf, st->buf_bytes, e)) {
            give_back_all();
            return false;
        }
    }
    const double ms_setup = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    ran = true;
    // the main card: layers [0, lb) of every chunk, handing each but the last on; the tier cards compute no
    // rows of the main card's layers meanwhile
    rt_.sp.set_peer_share(false);
    rt_.sp.set_stage(0, lb, &run[0]->sp);
    rt_.sp.set_keep_last(true);
    for (PromptStage* st : run) {
        st->sp.should_stop = rt_.sp.should_stop;
        if (!rt_.drive.d.usage.empty()) st->sp.route_hist_reset();   // its layers' routed entries, counted apart
    }
    // `BYIELD <slot>` (a shorter request waits): at the end of a chunk's first layers the main card keeps that
    // chunk as the last one and reads its later layers once the stages' state is back; the slot then holds
    // the part read up to that chunk's end.  `c_cut`: the kept chunk's first cell.
    std::atomic<int64_t> c_cut{c_last};
    std::atomic<int64_t> last_end{a0};   // the end of the last chunk the last stage read
    for (size_t k = 0; k + 1 < run.size(); ++k) run[k]->sp.set_stage(run[k]->l0, run[k]->l1, &run[k + 1]->sp);
    // the last stage, after each chunk: the rows the draft layer reads, back into the hand-off buffer the chunk
    // came in (the card before writes it again two chunks later, and not at all for the last); after its last
    // chunk, every stage's state to the main session and the slots' experts back, while the main card reads
    // its own last chunk
    const int owner = rt_.mtp_store_for_slot(slot_);
    const int64_t first_needed = rt_.mtp.prompt_first_needed(this->last + 1);
    const int64_t first_cell = rt_.mtp_on ? std::max<int64_t>(0, first_needed) : INT64_MAX;
    bool given = false;
    int64_t given_at = -1;   // the cell the stages' state came back up to
    double ms_copy = 0;
    std::future<bool> refill_issue;   // the tier slots' copies, queued on a thread of their own
    std::string refill_err;
    // the final rows of the last stage's chunks the draft layer reads, in the hand-off buffers they came in
    struct Relay { int64_t cell0, n; const float* rows; };
    std::vector<Relay> relays;
    // those of the last two chunks handed on stay where they came in; an earlier chunk's go past `chunk` rows
    // in the card before's two hand-off buffers, which no chunk of this read writes
    int64_t in_place_from = a0;
    {
        const std::vector<int64_t> cl = serve_loans::chunk_list(n_tok, chunk, head);
        int64_t at = a0;
        for (size_t i = 0; i + 1 < cl.size(); ++i) {
            if (i + 3 == cl.size()) in_place_from = at;
            at += cl[i];
        }
    }
    const xolotl::prefill::Prefill& before_last = run.size() >= 2 ? run[run.size() - 2]->sp : rt_.sp;
    const int64_t aside_rows = std::max<int64_t>(0, before_last.hand_rows() - chunk);
    int aside_buf = 0;
    int64_t aside_at = 0;
    std::mutex relay_mu;
    // (the engine takes a conversation's checkpoints at its parts' ends, from the session's running state)
    rt_.sp.on_stage_chunk = [&](int64_t done, std::string&) -> bool {
        (void) done;
        return true;
    };
    // every stage done with its chunks before the kept one at `c_end`: their state to the main session, and
    // the slots' experts back on a thread while the main card reads the kept chunk
    auto state_back = [&](int64_t c_end, std::string& ce) -> bool {
        const auto tc = Clock::now();
        bool ok = true;
        for (PromptStage* st : run)
            ok = ok && xolotl::core::session_copy_state(*view, st->ss, rt_.g, st->l0, st->l1, a0, c_end,
                                                        [&](void* d, const void* sr, uint64_t nb) {
                                                            return st->state_back.copy(d, sr, nb, ce);
                                                        }, ce,
                                                        [&](void* d, size_t dp, const void* sr, size_t sp, size_t w, size_t r) {
                                                            return st->state_back.copy_2d(d, dp, sr, sp, w, r, ce);
                                                        });
        for (PromptStage* st : run) ok = ok && st->state_back.wait(ce);
        if (!ok) {
            if (ce.empty()) ce = "prompt split: a stage's state back to the main session";
            return false;
        }
        given = true;
        given_at = c_end;
        ms_copy = std::chrono::duration<double, std::milli>(Clock::now() - tc).count();
        refill_issue = std::async(std::launch::async, [&] {
            bool issued = true;
            for (PromptStage* st : run) issued = st->tier->give_back(st->lent, refill_err) && issued;
            return issued;
        });
        return true;
    };
    last.sp.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
        const int64_t HCN = rt_.g.hc * rt_.g.n_embd;
        const int64_t r0 = std::max<int64_t>(0, first_cell - p0);
        for (int64_t r = r0; r < T && p0 < in_place_from;) {
            if (aside_at >= aside_rows) {
                if (++aside_buf > 1) {
                    ce = "prompt split: the draft layer's rows do not fit the hand-off buffers";
                    return false;
                }
                aside_at = 0;
                continue;
            }
            float* h = before_last.hand_buffer(aside_buf);
            const int64_t nr = std::min(aside_rows - aside_at, T - r);
            float* dst = h == nullptr ? nullptr : h + (size_t) (chunk + aside_at) * HCN;
            if (dst == nullptr || xolotl::core::device_copy(dst, R_rows + (size_t) r * HCN, (size_t) nr * HCN * sizeof(float),
                                             cudaMemcpyDeviceToHost) != cudaSuccess) {
                ce = "prompt split: reading the draft layer's rows back failed";
                return false;
            }
            std::lock_guard<std::mutex> lk(relay_mu);
            relays.push_back({p0 + r, nr, dst});
            aside_at += nr;
            r += nr;
        }
        if (r0 < T && p0 >= in_place_from) {
            float* h = const_cast<float*>(last.sp.hand_in());
            if (h == nullptr || xolotl::core::device_copy(h + (size_t) r0 * HCN, R_rows + (size_t) r0 * HCN,
                                           (size_t) (T - r0) * HCN * sizeof(float),
                                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                ce = "prompt split: reading the draft layer's rows back failed";
                return false;
            }
            std::lock_guard<std::mutex> lk(relay_mu);
            relays.push_back({p0 + r0, T - r0, h + (size_t) r0 * HCN});
        }
        // its last chunk before the kept one: every stage is done with its own
        if (p0 + T >= c_cut.load() && !state_back(p0 + T, ce)) return false;
        const int64_t done = p0 + T;
        last_end.store(done);
        if (progress_) progress_(done);
        xolotl::core::progress_at("reading the prompt (batched), done up to token", done);
        xolotl::core::progress_beat();
        return true;
    };
    bool ok = rt_.sp.run(ids + a0, n_tok, a0, e);   // (waits for every stage's chunks)
    rt_.sp.keep_here = nullptr;
    // the kept chunk [c_end, b_end): the last one, or the one a read that gives way ends with (the stages may
    // have been done before the cut)
    const int64_t c_end = c_cut.load();
    const int64_t b_end = b0;
    // the stages' state must come back exactly at the main card's kept chunk: anything else is an error
    if (ok && (!given || (given_at != c_end))) {
        ok = false;
        e = "prompt split: the stages' state did not come back at the kept chunk (planned at " +
            std::to_string(c_end) + ", the stages ended at " + std::to_string(last_end.load()) +
            (given ? ", it came back at " + std::to_string(given_at) : std::string(", it never came back")) +
            "; " + std::to_string(n_tok) + " tokens in chunks of " + std::to_string(chunk) + ", head " +
            std::to_string(head) + ")";
    }
    // KV streaming: the stages wrote their layers' host copies, so a block resident before may be stale
    if (given && rt_.g.n_qsa_layers() > 0 && view->qsa_states[view->qsa_primary()].kv_mode == 1) {
        const xolotl::core::OnDevice on0(0);
        const int64_t I = std::max<int64_t>(rt_.g.qsa_interval, 1);
        for (PromptStage* st : run)
            for (int64_t q = st->l0 / I; q < st->l1 / I; ++q)
                xolotl::kernels::kv_stream_reset(view->qsa_states[q].map, nullptr);
        if (cudaStreamSynchronize(nullptr) != cudaSuccess && ok) {
            ok = false;
            e = "prompt split: resetting the streamed K/V's residency";
        }
    }
    rt_.sp.set_keep_last(false);
    rt_.sp.on_stage_chunk = nullptr;
    for (PromptStage* st : run) {
        st->sp.on_stage_chunk = nullptr;
        st->sp.on_chunk = nullptr;
        st->sp.set_stage(st->l0, -1, nullptr);   // alone again: its routed entries are taken on their own
    }
    const double ms_stages = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // the draft layer's K/V of the last stage's rows, through this card's prompt path; then the last chunk's
    // layers [lb, n_layers) here
    const auto td = Clock::now();
    for (const Relay& rl : relays) {
        if (!ok || !rt_.mtp_on) break;
        std::vector<int32_t> nxt((size_t) rl.n);
        for (int64_t t = 0; t < rl.n; ++t) nxt[(size_t) t] = (int32_t) ids[(size_t) (rl.cell0 + t + 1)];
        ok = prompt_draft_kv_write(rt_.sp, rt_.mtp, owner, first_needed, rl.rows, nxt.data(), rl.n, rl.cell0, e,
                                   rt_.vis_sel_off_, [&](int32_t off) { rt_.vis_table_shift(off); });
    }
    relays.clear();
    const double ms_draft = std::chrono::duration<double, std::milli>(Clock::now() - td).count();
    rt_.sp.set_stage(lb, -1, nullptr);
    if (ok) {
        rt_.sp.continue_in_place();
        ok = rt_.sp.run(ids + c_end, b_end - c_end, c_end, e);
    }
    rt_.sp.set_stage(0, -1, nullptr);
    rt_.sp.set_peer_share(true);
    {
        const bool issued = refill_issue.valid() && refill_issue.get();
        for (PromptStage* st : run) {
            const xolotl::core::OnDevice on(st->dev);
            std::string ge;
            if (!st->lent.empty() && !(ok && issued && st->tier->give_back_wait(st->lent, ge)))
                give_back_now(*st);   // stopped early: nothing of the stage may still write the slots
        }
    }
    rt_.split_hist.clear();
    rt_.split_hist_tokens = 0;
    if (!rt_.drive.d.usage.empty())
        for (PromptStage* st : run) st->sp.route_hist_take(rt_.split_hist, rt_.split_hist_tokens);
    if (!ok) return false;
    const xolotl::prefill::PrefillStats& sm1 = rt_.sp.stats();
    std::string where, cards;
    for (size_t k = 0; k < run.size(); ++k) {
        const PromptStage& st = *run[k];
        const xolotl::prefill::PrefillStats& st1 = st.sp.stats();
        size_t pfree = 0, ptotal = 0;
        {
            const xolotl::core::OnDevice on(st.dev);
            if (xolotl::core::gpu_mem_info(&pfree, &ptotal) != cudaSuccess) (void) cudaGetLastError();
        }
        char b[256];
        std::snprintf(b, sizeof b, "%s%lld on CUDA%d, layers %lld-%lld", k ? ", " : "",
                      (long long) (st1.chunks - st0[k].chunks), st.dev, (long long) st.l0, (long long) st.l1 - 1);
        where += b;
        std::snprintf(b, sizeof b, "CUDA%d %lld lent slots, its stage %.0f ms, %lld experts streamed, %zu MiB free "
                      "after; ", st.dev, (long long) st.lent_slots, st1.ms_total - st0[k].ms_total,
                      (long long) (st1.experts_streamed - st0[k].experts_streamed), pfree >> 20);
        cards += b;
    }
    xolotl::log::info("xolotl serve", "prompt split: %lld tokens in chunks of %lld (%s), %.0f ms (setup %.1f, stages "
                         "%.0f, state back %.0f, draft rows %.0f); %sCUDA0 %.0f ms, %lld streamed",
                      (long long) n_tok, (long long) chunk, where.c_str(),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), ms_setup, ms_stages,
                      ms_copy, ms_draft, cards.c_str(), sm1.ms_total - sm0.ms_total,
                      (long long) (sm1.experts_streamed - sm0.experts_streamed));
    // the read's own timings move the next read's cut: the stage's chunks and work against the whole read
    if (run.size() == 1) {
        const PromptStage& st = *run[0];
        const int from = (int) st.l0;
        if (rt_.split_tuner.observe(from, (int) (st.sp.stats().chunks - st0[0].chunks),
                                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                                         st.sp.stats().ms_total - st0[0].ms_total)) {
            if (rt_.split_tuner.cut() >= rt_.g.n_layers)
                xolotl::log::info("xolotl serve", "prompt split: off for subsequent reads (was layer %d; CUDA0 alone is faster)",
                                  from);
            else
                xolotl::log::info("xolotl serve", "prompt split: the next read's stage starts at layer %d (was %d)",
                                  rt_.split_tuner.cut(), from);
        }
    }
    return true;
}

}  // namespace xolotl::models::qwen4exp::serve
