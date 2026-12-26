// src/program/serve/request_restore.cpp - request restore operations.
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "request.hpp"

namespace xolotl::program::serve {

// ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are
// exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
bool Request::starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
    const int64_t L = (int64_t) pre.size();
    if (L < 1 || L > n - 1) return false;
    if (!xolotl::core::conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs;
}

// ---- a reply the model wrote in other pieces than the tokenizer cuts it into: the client sends it back unchanged,
// the prompt is tokenized canonically, and the ids stop matching inside the reply. Where a conversation this request
// can continue (the live one or one of its checkpoints, an idle slot's, or one parked in the RAM cache or on disk)
// holds ids that spell exactly the bytes of the prompt's next tokens, ending on a prompt token boundary, the held ids
// stand for those tokens: the request continues them instead of reading the reply again from a checkpoint (and
// leaving a copy of the conversation behind in another slot).  A parked conversation and a fork need it most: the
// cache tiers and the checkpoints match a prompt by ids, so unrespelled they are reached only through a checkpoint
// before the first respelled reply - often just the root.
// Pictures inside the respelled span cannot be matched; ones after its end stay in the prompt tail.
void Request::respell_prompt() {
    if (geni || ppl != nullptr || !runtime_.text_tokenizer_note.empty()) return;
    const auto bytes = [this](int32_t id) { return runtime_.token_bytes(id); };
    const std::vector<int32_t>* best = nullptr;
    HeldMeet meet;
    std::string from;
    const int64_t first_image = runtime_.req_imgs.empty() ? -1 : runtime_.req_imgs.front().start;
    const int64_t ctx = runtime_.admit_slot >= 0 ? runtime_.slot_context(runtime_.admit_slot) : runtime_.o.max_context;
    long long& want = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : max_new;
    int64_t best_cap = 0;
    HeldMeet left;            // the longest spelling the cells alone left
    std::string left_from;
    const auto offer = [&](const std::vector<int32_t>& held, const auto& name) {
        if ((int64_t) held.size() <= meet.held) return false;
        const HeldMeet m = meet_held(ids32.data(), n, held.data(), (int64_t) held.size(), true, bytes);
        const RespellRefusal refusal = respell_refusal(m, meet, n, want, ctx, req_clip, first_image, runtime_.admit_backed);
        if (refusal == RespellRefusal::PastCells && m.held > left.held) {
            left = m;
            left_from = name();
        }
        if (refusal != RespellRefusal::Eligible) return false;
        respell_offer(m, n, want, ctx, req_clip, first_image, runtime_.admit_backed, meet, best_cap);   // Eligible past the check above: commits meet and best_cap
        best = &held;
        from = name();
        return true;
    };
    const auto slot_name = [](int slot) {
        return [slot] { return slot < 0 ? std::string("the live conversation") : "slot " + std::to_string(slot); };
    };
    if (runtime_.live_ok && runtime_.live_imgs.empty() && runtime_.cvec_cached == want_cvec)
        offer(runtime_.live, slot_name(own_slot));
    // the live chain's checkpoints: a prompt that leaves the conversation at an earlier turn (a client's fork that
    // shares its history up to there) meets one of them, not the live end
    if (runtime_.cvec_cached == want_cvec)
        for (const ConvCheckpoint& c : runtime_.checks)
            if (c.imgs.empty()) offer(c.ids, [&] { return "a checkpoint of " + slot_name(own_slot)(); });
    if (!in_slot && runtime_.slots_share_cells())
        for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
            const BSlot& sl = runtime_.bs[(size_t) b];
            if (b != own_slot && !sl.active && sl.cached && sl.cvec == want_cvec && sl.imgs.empty()) offer(sl.ids, slot_name(b));
        }
    // the parked tiers: the RAM cache's entries stay put until the restore below takes one; a stored conversation's
    // ids live under the disk store's lock, so the one that meets the prompt is copied out
    runtime_.conversations->each_live_ids(want_cvec, [&](const std::vector<int32_t>& held) {
        offer(held, [] { return std::string("a conversation parked in RAM"); });
    });
    std::vector<int32_t> stored;
    if (runtime_.disk.enabled())
        runtime_.disk.each_live_ids(want_cvec, [&](const std::vector<int32_t>& held) {
            if (offer(held, [] { return std::string("a conversation on disk"); })) {
                stored = held;
                best = &stored;
            }
        });
    if (left.held > meet.held)
        xolotl::log::info("xolotl serve",
                          "a held spelling of %s was left: the respell grows the prompt to %lld tokens, "
                          "past the %lld the admission backed",
                          left_from.c_str(), (long long) respell_grown(left, n), (long long) runtime_.admit_backed);
    if (best == nullptr || !respell_before_media(meet, first_image)) return;
    const int64_t grown = respell_grown(meet, n);
    want = best_cap;
    const int64_t at = std::mismatch(best->begin(), best->begin() + std::min<int64_t>((int64_t) best->size(), n), ids32.begin()).first - best->begin();
    splice_held(best->data(), meet, ids32.data(), n, ids);
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    runtime_.cur = ids;
    xolotl::log::info("xolotl serve", "prompt kept the ids of %s from token %lld on: the same bytes in other pieces "
                      "(%+lld tokens)", from.c_str(), (long long) at, (long long) (grown - n));
    n = grown;
}

Flow Request::restore() {
    mark_first_phase(FirstTokenTiming::Other);
    runtime_.ckd_finish();   // a save that a request left behind (an error, a cancel) lands before anything moves
    runtime_.cur = ids;
    // The conversation cache's keys are int32: one narrow view per request, so a parked entry or a checkpoint
    // is matched by one bulk compare over the slice instead of a per-token scan.
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    r0 = Clock::now();
    want_cvec = cvec_wanted();
    if (!restore_begin()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Wait);
    // A request for a slot other than 0 reads its prompt in that slot: the request path works on a view of the
    // solo session that carries the slot's state, with the slot's own conversation bookkeeping swapped in
    // for the request (the solo one is put back after it)
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    in_slot = runtime_.slot0_solo() && slot_b > 0;
    solo_req = in_slot && runtime_.solo_slot > 0;   // decoded here, solo-style, on the slot's own state
    batch_first = in_slot && !solo_req;
    runtime_.stats.start(slot_b);   // the slot's figures (BDONE's expert counts, the console's XSLOT) are this request's from here
    runtime_.stats_tick(true);
    runtime_.gaps.request_begin(slot_b < 0 ? 0 : slot_b);   // and so is the gap warning tally of its decode gaps
    select_view();

    solo_moved = false;   // the solo session gave its cells to this request (hold_slot): it holds nothing after
    own_partial = false;
    own_partial_from0 = false;   // the slot holds a read that gave way (BYIELD)
    own_partial_chunk = 0;
    const auto same_partial = [&](const BSlot& slot) {
        return slot.partial && (slot.partial_prompt.empty() ||
                                (slot.partial_prompt == ids32 && slot.partial_imgs == runtime_.req_imgs));
    };
    if (in_slot) {
        slot_draft_out();
        solo_book = {std::move(runtime_.live), std::move(runtime_.live_imgs), runtime_.live_ok, runtime_.cvec_cached, std::move(runtime_.checks)};
        runtime_.solo_out = &solo_book;   // idle while this request works in its slot
        slot_swapped = true;
        BSlot& sb = runtime_.bs[(size_t) slot_b];
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
        runtime_.cvec_cached = sb.cvec;
        if (sb.cached) {
            runtime_.live = sb.ids;
            runtime_.live_imgs = sb.imgs;
            runtime_.live_ok = runtime_.o.prompt_cache > 0;
            runtime_.checks = std::move(sb.checks);
            if (!slot_draft_in(slot_b)) runtime_.live_ok = false;
            own_partial = same_partial(sb);
            own_partial_from0 = sb.partial_from0;
            own_partial_chunk = sb.partial_chunk;
        }
        sb.cached = false;
        sb.partial = false;
        sb.partial_prompt.clear();
        sb.partial_imgs.clear();
        sb.checks.clear();
        if (const Flow flow = slot_bind(); flow != Flow::proceed) return flow;
        slot_bound = true;
    }
    if (!in_slot) runtime_.solo_draft_back(true);   // when a request in another slot ended before it gave them back
    runtime_.solo_busy = !in_slot;
    // slot 0 is the solo session: what an idle slot 0 holds is the live conversation, in place
    if (runtime_.slot0_solo() && !in_slot && !runtime_.bs.empty() && runtime_.bs[0].cached && !runtime_.bs[0].active) {
        BSlot& s0 = runtime_.bs[0];
        own_partial = same_partial(s0);
        own_partial_from0 = s0.partial_from0;
        own_partial_chunk = s0.partial_chunk;
        runtime_.live = std::move(s0.ids);
        runtime_.live_imgs = std::move(s0.imgs);
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
        runtime_.cvec_cached = s0.cvec;
        merge_slot_checkpoints(s0.checks, runtime_.checks,
                               [](const int32_t* a, size_t n_ids, const int32_t* b) {
                                   return xolotl::core::conversation_ids_equal(a, n_ids, b);
                               });
        s0.cached = false;
        s0.partial = false;
        s0.partial_prompt.clear();
        s0.partial_imgs.clear();
        if (!slot_draft_in(0)) runtime_.live_ok = false;   // the draft K/V with it
    }
    resume = 0;
    from_live = false;
    // the slot this request reads into: its own conversation is `live` already
    own_slot = in_slot ? slot_b : runtime_.slot0_solo() ? 0 : -1;
    // every source checks its own control-vector state: a parked conversation may hold the wanted one when the live
    // conversation does not
    if (runtime_.o.prompt_cache > 0) respell_prompt();
    if (runtime_.o.prompt_cache > 0 && want_cvec == runtime_.cvec_cached) {
        if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs)) { resume = (int64_t) runtime_.live.size(); from_live = true; }
        for (const ConvCheckpoint& c : runtime_.checks)
            if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                resume = (int64_t) c.ids.size();
                from_live = false;
            }
    }
    // the slots: an idle slot that holds the start of this prompt (the conversation it served last) is a
    // source too - its sessions are copied back below, so only the new part is read
    slot_source = -1;
    slot_tokens = 0;
    resumed_partial = false;
    resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
    resumed_chunk = 0;    // its chunk, if it was read beside decoding slots: its first part's plan
    slot_ck = nullptr;   // the slot's checkpoint the prompt continues from (else its end)
    // A decoding slot's checkpoints are sources too: the K/V before a checkpoint never changes, so requests that
    // share a start (a system prompt, a conversation that goes on in another slot) read it once, whichever slot holds it.
    // Slots with sessions of their own copy only a checkpoint.
    const auto eligible = [&](int slot, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) {
        return starts_with(ids, imgs) && runtime_.slot_copy_possible(slot, (int64_t) ids.size());
    };
    SlotStart<ConvCheckpoint> from;
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_copy_checkpoints()) {
        from = slot_start(runtime_.bs, own_slot, want_cvec, resume, runtime_.slots_share_cells() && !in_slot, eligible);
        // The solo session's chain is slot 0's conversation, a source for requests in another slot.
        if (in_slot && runtime_.slot0_solo() && solo_book.cvec == want_cvec)
            from = chain_or_slot(from, 0, solo_book.checks, resume, eligible);
    }
    // Do not replace a better local or tiered match. Retain the original checkpoint and root on the new branch.
    slot_source = from.slot;
    slot_tokens = from.tokens;
    slot_ck = from.at;
    slot_chain = from.chain;
    parked = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);

    in_tokens = parked.tokens;   // where the incoming image continues: the RAM tier's match or the disk's
    in_live = parked.live;
    // the disk tier, when it holds a longer start than every other source: read back cut at its match, after the
    // RAM guard's wait below (the read takes RAM)
    on_disk = runtime_.disk.enabled() ? runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec)
                       : xolotl::core::ConversationStore::Match{};
    from_disk = on_disk.tokens > std::max({resume, slot_tokens, parked.tokens});
    incoming_lent = false;
    if (!from_disk && parked.tokens > std::max(resume, slot_tokens)) {
        incoming_lent = runtime_.conversations->shares_start_only(parked);
        runtime_.conversations->note_hit(parked.index);
        incoming.emplace(runtime_.conversations->take(parked.index));
    }
    // RAM below the guard's floor (another program's peak): shed (after the conversation this request
    // continues is taken out of the cache), then let it come back before the request starts; a STOP ends the
    // wait, and the request then ends as cancelled.  A request that only continues the live conversation by a
    // few tokens (the server's wrap-up after a thinking budget) is part of a reply already streaming: no wait.
    // A small prompt adds little RAM and waits only when RAM is really short.
    // RAM that stayed low through a whole wait sits there (the machine's steady state): the requests after it start
    // at once, until the guard reads RAM clearly back above its floor.
    mark_first_phase(FirstTokenTiming::Match);
    uint64_t avail_at_start = 0, floor_at_start = 0;
    const xolotl::platform::RamLevel ram_at_start = xolotl::platform::ram_guard_level(&avail_at_start, &floor_at_start);
    if (ram_at_start == xolotl::platform::RamLevel::Ok && xolotl::platform::ram_low_over(avail_at_start, floor_at_start))
        runtime_.ram_low_steady = false;
    if (!runtime_.batch_on() && ram_at_start != xolotl::platform::RamLevel::Ok) {
        runtime_.shed_if_low();
        if (runtime_.ram_low_steady) {
            xolotl::log::info("xolotl serve", "RAM low (%llu MiB free < %llu MiB guard), as through the last wait: "
                              "the request starts without waiting", (unsigned long long) (avail_at_start >> 20),
                              (unsigned long long) (floor_at_start >> 20));
        } else if (!from_disk && xolotl::platform::ram_small_request(n - std::max({resume, slot_tokens, in_tokens}),
                                                                     avail_at_start, floor_at_start)) {
            xolotl::log::info("xolotl serve", "RAM low (%llu MiB free < %llu MiB guard): a small request, it starts "
                              "without waiting", (unsigned long long) (avail_at_start >> 20),
                              (unsigned long long) (floor_at_start >> 20));
        } else if (!xolotl::platform::ram_continues_live(from_live && !incoming && !from_disk && slot_source < 0,
                                                          n - resume)) {
            uint64_t avail = 0, floor = 0;
            (void) xolotl::platform::ram_guard_level(&avail, &floor);
            xolotl::log::info("xolotl serve", "RAM low (%llu MiB free < %llu MiB guard): the request waits up "
                              "to %llu s", (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20),
                              (unsigned long long) (xolotl::platform::kRamAdmitWaitMs / 1000));
            xolotl::core::progress_at("RAM wait");
            const auto w0 = Clock::now();
            auto waited = [&] {
                return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w0).count();
            };
            while (!runtime_.stop_req.load() && !runtime_.stdin_lost.load() &&
                   xolotl::platform::ram_admit_waits(xolotl::platform::ram_guard_level(), waited())) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                xolotl::core::progress_beat();
            }
            // a STOP during the wait ends the request here, before anything moves for it: the conversation it
            // would continue goes back to the cache, the live one stays as it is (a batch slot's request ends
            // in its prompt read, which hands the slot back)
            if ((runtime_.stop_req.load() || runtime_.stdin_lost.load()) && !in_slot && runtime_.admit_slot < 0) {
                if (incoming && incoming->from_slot) runtime_.conversations->put_slot(std::move(*incoming), runtime_.bs.size());
                else if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
                runtime_.release_park_heap();
                xolotl::log::info("xolotl serve", "RAM wait: the request was stopped after %.1f s",
                                  waited() / 1000.0);
                xolotl::log::info("xolotl serve", "prompt %lld tokens = 0 reused + 0 of %lld read in 0 ms "
                                  "(0.0 tok/s), net read in 0 ms (0.0 tok/s), 0 generated in 0 ms (0.0 tok/s), "
                                  "drafts accepted 0 of 0, %zu checkpoints (cancelled)",
                                  (long long) n, (long long) n, runtime_.checks.size());
                std::printf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0 0.0 0.0 0.0 0.0 0.0\n", (long long) n);
                std::fflush(stdout);
                return Flow::next;
            }
            const xolotl::platform::RamLevel level = xolotl::platform::ram_guard_level(&avail, &floor);
            if (level == xolotl::platform::RamLevel::Ok)
                xolotl::log::info("xolotl serve", "RAM back after %.1f s (%llu MiB free): the request starts",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20));
            else if (!runtime_.stop_req.load() && !runtime_.stdin_lost.load()) {
                runtime_.ram_low_steady = true;
                xolotl::log::warn("xolotl serve", "RAM still low after %.1f s (%llu MiB free < %llu MiB guard): "
                                  "the request starts, and the next ones start without waiting while it stays low",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20));
            }
            xolotl::core::progress_at("request");
        }
    }
    mark_first_phase(FirstTokenTiming::Ram);
    if (from_disk) {
        // The read is part of the restore: the `CONV restored_ms` figure, and the server's restore seconds, start here
        // rather than after the file has been read, or a restore from disk looks as quick as one from RAM.
        restore_t0 = Clock::now();
        uint64_t need = runtime_.disk.load_bytes(on_disk);
        // the image is held only until its cells are on the card: the RAM guard's floor, as for a park to disk. The same
        // floor admits the read that leaves the K/V in its files, which holds less still.
        const uint64_t floor = std::max<uint64_t>(runtime_.guard_floor, xolotl::platform::ram_reserve());
        const auto t0 = Clock::now();
        xolotl::core::SavedConversation image;
        std::string de;
        // Short of RAM for the image: give the mapped experts view back and read the RAM again before the request is
        // sent back to a re-read. Windows keeps a mapped view's read pages in the process and does not count them as
        // available, although the OS can reclaim them, and the RAM guard gives that view back only within 1 GiB of its
        // floor, far below what a long conversation's image needs.
        xolotl::core::Admission why;
        bool admitted = runtime_.capture_admit(need, floor, &why);
        if (!admitted) {
            xolotl::platform::ram_guard_reclaim_now();
            xolotl::platform::release_free_heap();
            admitted = runtime_.capture_admit(need, floor, &why);
            if (admitted)
                xolotl::log::info("xolotl serve", "conversation cache: RAM short for a %lld-token image; the mapped "
                                  "experts view given back, and it fits", (long long) on_disk.tokens);
        }
        const bool in_files = disk_kv_in_files(admitted);
        const int64_t wanted = on_disk.tokens;
        if (in_files) {   // only the running states come to RAM
            need = runtime_.disk.load_bytes(on_disk, false);
            runtime_.disk.touch(on_disk);   // the writes that make room for it evict it last
            admitted = runtime_.admit_streamed(need, floor, &why);
            // what left RAM for it went into the disk tier's index: the match is looked up again
            on_disk = runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec);
            admitted = admitted && on_disk.tokens == wanted;
        }
        if (!admitted) {
            xolotl::log::warn("xolotl serve", "conversation cache: %lld tokens on disk not read: %s", (long long) wanted,
                              why ? "the match left the disk tier while RAM was made for it"
                                  : xolotl::core::conversation_refusal(why).c_str());
        } else if (!runtime_.disk.load(on_disk, image, de, in_files ? &incoming_kv : nullptr)) {
            incoming_kv.reset();
            xolotl::log::warn("xolotl serve", "conversation cache: reading from disk failed (%s); the file is "
                              "dropped", de.c_str());
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (incoming_kv) {
                uint64_t kv_bytes = 0;
                for (size_t i = 0; i < incoming_kv->layers(); ++i)
                    for (int b = 0; b < 5; ++b) kv_bytes += incoming_kv->bytes(i, b);
                xolotl::log::info("xolotl serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                                  "(%.2f GB of running state; %.2f GB of K/V go from the files into the session at "
                                  "the restore)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9,
                                  (double) kv_bytes / 1e9);
            } else {
                xolotl::log::info("xolotl serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                                  "(%.2f GB of state)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9);
            }
            incoming.emplace(std::move(image));
            in_tokens = on_disk.tokens;
            in_live = true;
        }
        if (!incoming) {   // not read: the RAM tier's match, when the shed left one
            const auto again = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);
            if (again.tokens > std::max(resume, slot_tokens)) {
                incoming_lent = runtime_.conversations->shares_start_only(again);
                runtime_.conversations->note_hit(again.index);
                incoming.emplace(runtime_.conversations->take(again.index));
                in_tokens = again.tokens;
                in_live = again.live;
            }
        }
    }
    mark_first_phase(FirstTokenTiming::Disk);
    if (incoming) slot_source = -1;
    // a read that gave way in this slot, the same request again: on with it as if it had not stopped
    if (own_partial && from_live && !incoming && slot_source < 0) {
        resumed_partial = true;
        resumed_from0 = own_partial_from0;
        resumed_chunk = own_partial_chunk;
    }
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    validate_incoming();
    mark_first_phase(FirstTokenTiming::Other);
    // Preserve the outgoing branch before any checkpoint rewind, reset,
    // or incoming restore overwrites the positional state it requires.
    if (const Flow flow = make_room(); flow != Flow::proceed) return flow;
    const bool untiered = runtime_.bs.size() == 1 && !runtime_.conversations->enabled() && !runtime_.disk.enabled();
    const bool skip_untiered = untiered && incoming && runtime_.live_ok && incoming->cvec == runtime_.cvec_cached &&
        xolotl::core::untiered_shares_turn(runtime_.checks, incoming->checkpoints, ids32, runtime_.req_imgs, in_tokens);
    if (!skip_untiered && (!from_live || incoming || slot_source >= 0) &&
        !runtime_.park_current(incoming ? incoming->bytes() : 0, incoming || slot_source >= 0 ? 0 : resume)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Park);
    if (slot_source >= 0) {
        const auto t0 = Clock::now();
        bool held = true;
        if (slot_ck != nullptr) {   // a window beside the park may have moved or dropped its chain's checkpoints
            const std::vector<ConvCheckpoint>& chain = slot_chain != nullptr ? *slot_chain : runtime_.bs[(size_t) slot_source].checks;
            const auto ck = std::find_if(chain.begin(), chain.end(), [&](const ConvCheckpoint& c) {
                return (int64_t) c.ids.size() == slot_tokens && starts_with(c.ids, c.imgs);
            });
            held = ck != chain.end();
            slot_ck = held ? &*ck : nullptr;
            if (!held) runtime_.err = "its checkpoint is gone";
        }
        const BSlot& source = runtime_.bs[(size_t) slot_source];
        const bool copied_tail = held && slot_ck && slot_chain == &source.checks && !geni && ppl == nullptr && runtime_.req_imgs.empty() &&
                      idle_tail(source, slot_source, slot_tokens, ids32, runtime_.idle_copy_limit(), eligible);
        if (!held || !runtime_.copy_from_slot(slot_source, copied_tail ? nullptr : slot_ck, runtime_.err)) {
            // the main session may be half written: read this prompt from the start
            xolotl::log::warn("xolotl batch", "restoring slot %d failed (%s); reading the prompt",
                         slot_source, runtime_.err.c_str());
            runtime_.err.clear();
            runtime_.slot_held = SlotHeld{};
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        } else {
            runtime_.checks.clear();   // the main session's checkpoints were of the conversation it held before
            runtime_.conversations->limit_reuse(0);   // its cells now hold the slot's conversation, not the retained buffers'
            // a read that gave way, the same request again (into its own slot): on with it - its segments and
            // checkpoints as if it had not stopped
            if (slot_ck == nullptr && runtime_.bs[(size_t) slot_source].partial && runtime_.admit_slot == slot_source) {
                resumed_from0 = runtime_.bs[(size_t) slot_source].partial_from0;
                resumed_chunk = runtime_.bs[(size_t) slot_source].partial_chunk;
                for (const ConvCheckpoint& c : runtime_.bs[(size_t) slot_source].checks) runtime_.checks.push_back(c);
                runtime_.bs[(size_t) slot_source].partial = false;
            }
            // the slot's root comes along (slot_root_checkpoint), ahead of the point the resume starts at; a read
            // that gave way, above, brought the slot's whole chain already
            if (runtime_.checks.empty()) {
                const BSlot& src = runtime_.bs[(size_t) slot_source];
                const std::vector<ConvCheckpoint>& chain = slot_chain != nullptr ? *slot_chain : src.checks;
                const size_t root = slot_root_checkpoint(
                    chain, slot_ck, slot_ck != nullptr ? slot_ck->ids : src.ids,
                    slot_ck != nullptr ? slot_ck->imgs : src.imgs,
                    [this](const std::vector<ImgKey>& m, int64_t l) { return runtime_.imgs_below(m, l); },
                    [](const int32_t* a, size_t n_ids, const int32_t* b) {
                        return xolotl::core::conversation_ids_equal(a, n_ids, b);
                    });
                if (root < chain.size()) {
                    runtime_.checks.push_back(chain[root]);
                    runtime_.checks.back().used = ++runtime_.check_clock;
                }
            }
            if (slot_ck != nullptr) {
                runtime_.live = slot_ck->ids;
                runtime_.checks.push_back(*slot_ck);   // the main session's chain has it now
                runtime_.checks.back().used = ++runtime_.check_clock;
            } else {
                runtime_.live = runtime_.bs[(size_t) slot_source].ids;
            }
            if (copied_tail) {
                runtime_.live = source.ids;
                slot_tokens = (int64_t) source.ids.size();
            }
            runtime_.live_imgs = slot_ck != nullptr ? slot_ck->imgs : runtime_.bs[(size_t) slot_source].imgs;
            resume = slot_tokens;
            from_live = true;
            xolotl::log::info("xolotl batch", "slot %d gave back %lld tokens of this conversation (%s) in "
                         "%.1f ms", slot_source, (long long) slot_tokens,
                         slot_ck != nullptr && !copied_tail ? "its turn checkpoint" : "all it holds",
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    runtime_.park_keep = -1;
    // already set when a disk tier was read: that read is part of what the restore's time covers
    if (restore_t0.time_since_epoch().count() == 0) restore_t0 = Clock::now();
    if (incoming) {
        if (const Flow flow = restore_image(); flow != Flow::proceed) return flow;
    }
    if (incoming && incoming_lent) {
        // another conversation that shares this prompt's start: the request takes copies of the checkpoints up to
        // where it leaves, and the conversation goes back to the cache if it has room
        runtime_.live = incoming->live.ids;
        runtime_.live_imgs = incoming->live.imgs;
        runtime_.checks.clear();
        for (const ConvCheckpoint& c : incoming->checkpoints)
            if ((int64_t) c.ids.size() <= in_tokens) runtime_.checks.push_back(c);
        runtime_.cvec_cached = incoming->cvec;
        resume = in_tokens;
        from_live = in_live;
        if (incoming->from_slot) {
            // Keep the displaced conversation in the sole untiered slot if it was parked successfully.
            if (!untiered || runtime_.conversations->slot_size() == 0) {
                const size_t recycle_limit = runtime_.conversations->has_recyclable_slot()
                    ? runtime_.park_recycle_limit(runtime_.park_prefault_segments((int64_t) runtime_.live.size())) : 0;
                runtime_.conversations->put_slot(std::move(*incoming), runtime_.bs.size(), recycle_limit);
            }
        } else (void) runtime_.conversations->put(std::move(*incoming));
    } else if (incoming) {
        runtime_.live = std::move(incoming->live.ids);
        runtime_.live_imgs = std::move(incoming->live.imgs);
        adopt_checkpoints();
        runtime_.cvec_cached = incoming->cvec;
        resume = in_tokens;
        from_live = in_live;
        retain_image();
        if (incoming->recycle_segments)
            runtime_.conversations->recycle_slot(std::move(*incoming),
                runtime_.park_recycle_limit(runtime_.park_prefault_segments((int64_t) runtime_.live.size())));
    }
    if (incoming) {
        drop_incoming();   // its running state and checkpoints are in the session now
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - restore_t0).count();
        xolotl::log::info("xolotl serve", "conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu",
                     (long long) resume, from_live ? "live" : "checkpoint", restore_ms,
                     runtime_.conversations->size(), runtime_.conversations->bytes());
        runtime_.report_conversations((long long) resume, restore_ms);
    }
    runtime_.release_park_heap();
    runtime_.ckd_finish();
    if (want_cvec != runtime_.cvec_cached) {
        runtime_.live_ok = false;
        runtime_.checks.clear();
        runtime_.cvec_cached = want_cvec;
    }
    set_cvec();
    // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
    // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
    runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(), [&](const ConvCheckpoint& c) {
                     return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                 }), runtime_.checks.end());
    runtime_.live_ok = false;   // until this request has finished, the session is in between
    if (resume > 0 && !from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : runtime_.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++runtime_.check_clock;   // mounting through it is the use LRU counts
        if (c == nullptr || !checkpoint_mount(*c)) {
            // Nothing mounts at the resume point: no checkpoint was taken at that extent - which is what a match that
            // leaves the conversation it matched part-way (a shared-start one, or a client that rewrote its own
            // history) resumes at - or the pool recycled the checkpoint and its bytes are gone.  The request then
            // reads its prompt from the start: a cache miss costs a re-read, and treating it as an engine error took
            // the process down with every other conversation on the box.  request_finish.cpp drops a prefix the same
            // way when a stopped prompt's checkpoint will not mount.
            xolotl::log::warn("xolotl serve", "conversation cache: no running state to mount at %lld tokens (%s); "
                              "reading the prompt from the start", (long long) resume,
                              c == nullptr ? "no checkpoint at that extent" : runtime_.err.c_str());
            runtime_.err.clear();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            resume = 0;
            from_live = false;   // the reset below clears the checkpoints with it
        }
    }
    if (resume == 0) {
        if (!session_reset()) return Flow::error;
        runtime_.checks.clear();
    }
    draft_begin();
    mark_first_phase(FirstTokenTiming::Restore);
    // a request that continues the conversation it found exactly (tool calls: the client sends every reply back as it
    // came, reasoning and all) leaves the anchor where the run began; any other starts a run at its own turn end
    turn_anchor = !from_live || resume == 0 || (slot_source >= 0 && slot_ck != nullptr);
    read_from = resume;
    drop_stale_reuse();   // another session may have overwritten the cells since
    runtime_.conversations->limit_reuse(read_from);
    runtime_.pp_total = n;
    runtime_.pp_from = read_from;
    runtime_.pp_reached = read_from;
    runtime_.pp_t0 = r0;
    prompt_parts_reset();
    // the cells past this request's room hold nothing it reads (the outgoing conversation is parked by now):
    // a longer one before it gives them back to the expert cache
    mark_first_phase(FirstTokenTiming::Other);
    if (!release_room()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    mark_first_phase(FirstTokenTiming::Kv);
    const long long eff_cap = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new;
    read_t0 = Clock::now();   // the net prompt read runs from here: the RESUME says the read starts
    std::printf("RESUME %lld %lld %lld\n", (long long) resume, (long long) n, eff_cap);   // reused, effective prompt, effective cap
    xolotl::core::progress_at("reading the prompt, from token", read_from);
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace xolotl::program::serve
