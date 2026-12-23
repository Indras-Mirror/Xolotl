// src/program/serve/request_finish.cpp - request complete operations.
#include "prompt_parts.hpp"
#include "request.hpp"

namespace xolotl::program::serve {

// the VRAM share of the experts looked up while decoding; experts a bus copy or another GPU served are in neither
// count, so that share is said beside it
void Runtime::log_expert_counts(int64_t hits, int64_t lookups, int64_t offloaded) {
    if (lookups <= 0) return;
    char off[160] = "";
    if (offloaded > 0)
        std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                      "all %lld routed)", (long long) offloaded, 100.0 * (double) offloaded / (double) (lookups + offloaded),
                      (long long) (lookups + offloaded));
    xolotl::log::info("xolotl serve", "decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s",
                      100.0 * (double) hits / (double) lookups, (long long) hits, (long long) lookups, off);
}

void Request::report_expert_counts(const DoneCounts& dc) const { Runtime::log_expert_counts(dc.hits, dc.lookups, dc.offloaded); }

bool Request::leave_in_slot() {
    if (!slot_swapped && !slot_bound) return true;
    bool ok = true;
    if (slot_bound) {
        slot_bound = false;
        ok = slot_leave();
    }
    if (slot_swapped) {
        runtime_.ckd_finish();   // a checkpoint save of this request may still be landing in the chain about to be replaced
        slot_swapped = false;
        runtime_.solo_out = nullptr;
        runtime_.live = std::move(solo_book.live);
        runtime_.live_imgs = std::move(solo_book.live_imgs);
        runtime_.live_ok = solo_book.live_ok;
        runtime_.cvec_cached = solo_book.cvec;
        runtime_.checks = std::move(solo_book.checks);
        if (solo_moved) {   // its cells went to this request (hold_slot)
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.live_ok = false;
            runtime_.checks.clear();
        }
        runtime_.solo_draft_back(!solo_moved);
    }
    return ok;
}

Flow Request::complete() {
    decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (const Flow flow = complete_begin(); flow != Flow::proceed) return flow;
    if (!cancelled) {
        // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
        // (the checkpoints taken while reading it are still good)
        runtime_.live.swap(consumed);
        runtime_.live_imgs = runtime_.imgs_below(runtime_.req_imgs, (int64_t) runtime_.live.size());
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
    }
    runtime_.ckd_finish();
    // A stopped read still owns the cells before its completed checkpoints. Rewind its running state before its
    // slot keeps them, rather than holding those checkpoints with an invalid live conversation (which no park moves out).
    if (cancelled && yielded_at < 0 && runtime_.o.prompt_cache > 0) {
        if (const ConvCheckpoint* c = stopped_prompt_checkpoint(runtime_.checks)) {
            if (!checkpoint_mount(*c)) {
                xolotl::log::warn("xolotl serve", "restoring a stopped prompt checkpoint failed (%s); the slot's prefix is dropped",
                                  runtime_.err.c_str());
                runtime_.err.clear();
                runtime_.live.clear();
                runtime_.live_imgs.clear();
                runtime_.live_ok = false;
                runtime_.checks.clear();
            } else {
                runtime_.live = c->ids;
                runtime_.live_imgs = c->imgs;
                runtime_.live_ok = true;
            }
        }
    }
    const DoneCounts dc = done_counts();
    // the prompt tokens this request read - all the fresh ones, or as far as the prompt pass got when a cancel
    // stopped it part-way
    fresh = n - resume;
    read_n = cancelled ? std::clamp<int64_t>(runtime_.pp_reached - resume, 0, fresh) : fresh;
    // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
    //      [RAM blobs] [file blobs] [file MB]   (file tiers; appended, so an older server reads the rest)
    //      [prompt tokens read]   (fewer than <prompt> - <reused> when a cancel stopped the read)
    //      [offloaded]   (the decode's routed experts the GPU read over PCIe or another GPU computed;
    //                    not in [lookups])
    //      [windows]   (the decode windows of this run; a window's tokens are the server's tokens per window)
    //      [read ms]   (the net prompt read: from the RESUME to the read's end, without the restore's time)
    //      [main card ms] [CPU ms] [second card ms] [drive ms]   (what the decode windows waited for)
    std::string ram_msg;
    {
        std::lock_guard<std::mutex> lock(runtime_.ram_stop_mu);
        ram_msg = runtime_.ram_stop_reason;
    }
    ram_out = !ram_msg.empty() || !kv_stop.empty();
    if (!kv_stop.empty()) {
        xolotl::log::warn("xolotl serve", "request stopped after %lld tokens: %s", (long long) produced_n,
                          kv_stop.c_str());
        std::printf("ERR %s\n", kv_stop.c_str());
    } else if (ram_out) {
        // the client gets the reason as the request's error; the engine stays up for the next request
        xolotl::log::error("xolotl", "%s", ram_msg.c_str());
        std::printf("ERR %s\n", ram_msg.c_str());
    }
    const xolotl::core::window_clock::Waits waited = xolotl::core::window_clock::waits().since(waits0);
    runtime_.stats_tick(true);   // the request's last counts, ahead of its end
    for (const std::string& l : runtime_.gaps.take_lines()) xolotl::log::raw_text(l);   // the last gap warning lines first
    // a request that yields or goes on in a batch slot: its slot prints the summary when the slot ends
    if (yielded_at < 0 && runtime_.admit_slot < 0)
        if (const std::string sum = runtime_.gaps.take_request_summary(slot_b < 0 ? 0 : slot_b); !sum.empty()) xolotl::log::raw_text(sum);
    if (!ram_out && yielded_at >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
    if (!ram_out) std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld %lld %.1f %.1f %.1f %.1f %.1f\n",
                (long long) produced_n,
                (long long) n, prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                (long long) resume, (long long) dc.hits, (long long) dc.lookups,
                (long long) dc.ram_blobs, (long long) dc.file_blobs, dc.file_mb, (long long) read_n,
                (long long) dc.offloaded, (long long) windows, read_ms,
                waited.gpu, waited.cpu, waited.second, waited.drive);
    std::fflush(stdout);
    // Drain the main adaptive pipeline once the reply is out. A peer refill can still own an unpublished slot.
    if (!tiers_settle()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }
    if (!runtime_.batch_on()) runtime_.stats_peer_slots();
    if (cancelled)
        std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
    else
        std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
    char prompt_txt[256];
    std::snprintf(prompt_txt, sizeof prompt_txt,
                  "prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), net read in %.0f ms (%.1f tok/s)",
                  (long long) n, (long long) resume, read_txt, prompt_ms, prompt_ms > 0 ? 1000.0 * read_n / prompt_ms : 0.0,
                  read_ms, read_ms > 0 ? 1000.0 * read_n / read_ms : 0.0);
    bool in_batch = false;
    if (runtime_.admit_slot >= 0) {   // the slots: BADM <slot> <1 = continues in the batch windows | 0 = done>
        bool cont = ram_out ? false : batch_first ? !cancelled && (int64_t) runtime_.live.size() == p
                            : !cancelled && produced_n == 1 && runtime_.admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                              (int64_t) runtime_.live.size() == p;
        const auto tc0 = Clock::now();
        // the draft layer's cell for the prompt's last token (it pairs with the first generated one), then its K/V
        if (cont && !batch_first && !admit_draft()) {
            xolotl::log::error("xolotl serve", "batch admission failed: %s", runtime_.err.c_str());
            cont = false;
        }
        if (cont && in_slot) {   // the slot holds the prompt already; only its draft K/V is staged
            slot_state_back(runtime_.admit_slot);
            if (!slot_draft_keep(runtime_.admit_slot)) {
                xolotl::log::error("xolotl serve", "batch admission failed: %s", runtime_.err.c_str());
                cont = false;
            }
        } else if (cont && !runtime_.copy_to_slot(runtime_.admit_slot, runtime_.live, runtime_.err)) {
            xolotl::log::error("xolotl serve", "batch admission failed: %s", runtime_.err.c_str());
            runtime_.bs[(size_t) runtime_.admit_slot].cached = false;   // its sessions may be half written
            cont = false;
        }
        if (cont) {
            if (runtime_.slot0_solo() && runtime_.admit_slot == 0) runtime_.live_ok = false;   // the batch windows move the state on
            slot_set_sampling(runtime_.admit_slot);   // the request's own sampling, row by row
            BSlot& sl = runtime_.bs[(size_t) runtime_.admit_slot];
            auto sfx = std::move(sl.sfx);
            sl = BSlot{};
            sl.sfx = std::move(sfx);
            sl.active = true;
            sl.pen_n = req_sp.penalty_last_n;
            slot_init(sl);
            sl.x = x;
            sl.p = p;
            if (defer_read >= 0) {   // the slot takes any turn checkpoint still ahead of the deferred read
                sl.pend.assign(ids32.begin() + defer_read + 1, ids32.begin() + n);
                if (turn_at > defer_read) sl.pend_check = turn_at;
                sl.pend_anchor = sl.pend_check >= 0 && turn_anchor;
            }
            sl.produced = batch_first ? 0 : 1;
            sl.drawn0 = reply_drawn();
            sl.max_new = runtime_.admit_max_new;
            sl.t0 = Clock::now();
            sl.waits0 = xolotl::core::window_clock::waits();
            if (xolotl::core::diagnostics().decode_timing) {
                sl.decode_timing.emplace();
                sl.decode_timing->adapt0 = runtime_.slot_session(runtime_.admit_slot).decode_adapt_stats();
                sl.decode_timing->first_tokens = sl.produced;
            }
            // a token the slot writes first ends this pass's first-token clock
            sl.first_token_timing = std::move(first_token_timing);
            first_token_timing.reset();
            if (sl.first_token_timing && !sl.first_token_timing->emitted)
                sl.first_token_timing->mark(FirstTokenTiming::Setup, sl.t0);
            sl.sum_prompt = prompt_txt;
            sl.sum_ms = decode_ms;
            sl.sum_drafts_accepted = draft_accepted;
            sl.sum_drafts_offered = draft_offered;
            sl.sum_hits = dc.hits;
            sl.sum_lookups = dc.lookups;
            sl.sum_offloaded = dc.offloaded;
            in_batch = true;
            sl.ids = runtime_.live;
            sl.cvec = runtime_.cvec_cached;
            sl.imgs = runtime_.live_imgs;
            sl.lp_top = req_logprobs;
                            sl.guard = std::move(gguard);   // the request's grammar, already past the tokens the request decoded here
                            sl.grammar_resamples = grammar_resamples;
                            sl.script_guard = script_guard;
                            sl.bias = req_bias_present ? req_bias : std::vector<float>{};
            // the slot keeps its conversation's shortest checkpoint (the system prompt, which other requests may
            // share) and its longest ones (its next turn, and the turn before it for a turn after a side request)
            select_slot_checkpoints(runtime_.checks, runtime_.live,
                                    [](const int32_t* a, size_t n_ids, const int32_t* b) {
                                        return xolotl::core::conversation_ids_equal(a, n_ids, b);
                                    },
                                    sl.checks, runtime_.req_imgs.size() > 1 ? runtime_.req_imgs.back().start : -1,
                                    media_end_boundary(runtime_.req_imgs, ids, runtime_.o.image_pad_id, runtime_.o.video_pad_id));
            xolotl::log::info("xolotl batch", "slot %d takes %lld tokens (copied in %.1f ms)", runtime_.admit_slot,
                         (long long) runtime_.live.size(), std::chrono::duration<double, std::milli>(Clock::now() - tc0).count());
        }
        if (!cont) {   // the request ends here, not in the batch: its summary now (slot_b == admit_slot for an admitted request)
            if (const std::string sum = runtime_.gaps.take_request_summary(runtime_.admit_slot); !sum.empty()) xolotl::log::raw_text(sum);
        }
        if (!ram_out)   // (after ERR the server reads no BADM)
            std::printf("BADM %d %d\n", runtime_.admit_slot, cont ? (batch_first ? 2 : 1) : 0);   // 2: no token yet
        std::fflush(stdout);
        runtime_.admit_slot = -1;
    }
    if (in_slot && !in_batch) {   // the conversation stays in the slot it ran in (a batch admission's too, ended here)
        slot_state_back(slot_b);
        if (yielded_at < 0) {   // (a read that gave way was parked in the slot already)
            BSlot& sb = runtime_.bs[(size_t) slot_b];
            auto sfx = std::move(sb.sfx);
            sb = BSlot{};
            sb.sfx = std::move(sfx);
            sb.ids = runtime_.live;
            sb.cvec = runtime_.cvec_cached;
            sb.imgs = runtime_.live_imgs;
            sb.cached = runtime_.live_ok && runtime_.o.prompt_cache > 0;
            sb.idle_busy = runtime_.busy_now();
            sb.idle_wall = Clock::now();
            if (sb.cached) sb.checks = std::move(runtime_.checks);
            if (sb.cached && !slot_draft_keep(slot_b)) {
                runtime_.err.clear();
                sb.cached = false;
            }
        }
    }
    if (in_slot) {   // the solo session and its bookkeeping again
        if (!leave_in_slot()) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
    } else {
        runtime_.solo_idle_busy = runtime_.busy_now();
        runtime_.solo_idle_wall = Clock::now();
    }
    if (!in_batch) {   // a request that goes on in a batch slot: the slot's end prints its summary
        if (gguard != nullptr) Runtime::log_grammar_counts(*gguard, grammar_resamples);
        if (first_token_timing && first_token_timing->emitted)
            xolotl::log::info("xolotl serve", "%s", first_token_timing->line().c_str());
        xolotl::log::info("xolotl serve", "%s, %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                          prompt_txt, (long long) produced_n, decode_ms, decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0,
                          (long long) draft_accepted, (long long) draft_offered, runtime_.checks.size(), cancelled ? " (cancelled)" : "");
        report_request(dc);
    }

    return Flow::next;
}

}  // namespace xolotl::program::serve
