// src/models/qwen4exp/serve/prompt.cpp - prompt operations for the persistent engine.
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/prefill/chunk_plan.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../load/split_budget.hpp"
#include "engine.hpp"

namespace xolotl::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

int64_t Engine::part_slots(const PfPart& p, int64_t c) {
    return serve_loans::cache_slots_for(*p.cache, xolotl::prefill::Prefill::bytes_needed(g, *p.ses, c));
}

uint64_t Engine::part_bytes(const PfPart& p, int32_t first) {
    xolotl::core::ExpertCache& xc = *p.cache;
    return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                             : (uint64_t) (xc.slots() - first) *
                                   (uint64_t) xolotl::kernels::cpu::expert_layout().max_blob;
}

// A layer split's prompt paths, one per stage, each handing its chunk's rows to the next.  A stage's cache is sized
// before its prompt path's own buffers are priced, so a chunk that does not fit is tried one size smaller, down to
// 256 tokens, instead of stopping the start.
int Engine::init_prompt_paths() {   // 0: ready; 1: failed (err set); 2: failed with "do not fit"
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
        const xolotl::core::OnDevice on(st.dev);
        void* sb = nullptr;              // this stage's own loan, out of its own cache
        uint64_t sbb = 0;
        // `first < 0`: no loan was taken (nothing was lendable), so this stage allocates its own buffers
        if (i + 1 < pf_parts.size() && pf_parts[i + 1].first >= 0) {
            sb = st.cache.device_slot(pf_parts[i + 1].first);
            sbb = part_bytes(pf_parts[i + 1], pf_parts[i + 1].first);
        }
        if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream,
                        err, sb, sbb)) {
            err = "layer split, CUDA" + std::to_string(st.dev) + " prompt path: " + err;
            return err.find("do not fit") != std::string::npos ? 2 : 1;
        }
    }
    if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
    if (!multi_gpu && o.batch <= 0 && !o.no_pool) { sp.set_cpu_pool(&pool); sp.set_cpu_share(o.prefill_cpu_share); }   // the pool is idle while a prompt is read
    if (!sp.init(wt, g, ss, srcp, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes))
        return err.find("do not fit") != std::string::npos ? 2 : 1;
    return 0;
}

// ---- the prompt-time split's stages on the tier cards.  A stage's place, from the end of its tier's slots: the
// weights, the session (for the whole context here; for its prompt's cells and layers at each read), then the
// prompt buffers.  The layout is made over live slots and writes nothing until a read lends them.
bool Engine::split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at) {
    const xolotl::core::ExpertCache& pc = st.tier->cache();
    uint8_t* base = const_cast<uint8_t*>(pc.device_slot(0));
    auto down = [](uint8_t* p) { return (uint8_t*) ((uintptr_t) p & ~(uintptr_t) 255); };
    w_at = down(base + pc.bytes() - st.image_bytes);
    s_at = down(w_at - xolotl::core::prompt_session_bytes(g, cells, l0, l1));
    xolotl::core::prompt_session_carve(g, cells, K, s_at, st.ss, l0, l1);
    b_at = down(s_at - xolotl::prefill::Prefill::bytes_needed(g, st.ss, chunk));
    // the loan leaves the tier a tenth of its slots, as the main card's
    return b_at >= base + pc.bytes() / 10;
}

int Engine::init_prompt() {
    if ((!no_spec && (o.spec < 2 || (o.mtp.empty() && o.dflash2.empty()))) || o.prefill_chunk <= 0 ||
        (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
        xolotl::log::error("xolotl serve", "needs --spec T (0 for none; T >= 2 also needs the model's draft layer) "
                             "and --prefill CHUNK (and a fillable "
                             "--expert-cache; the graphed hit path additionally needs an expert profile)");
        return 2;
    }

    borrow = nullptr;
    borrow_bytes = 0;
    lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)

    // a layer split reads long prompts faster in smaller chunks: each chunk borrows fewer expert-cache slots.
    // cap = 16896 tokens (66 x 256): a 16K prompt plus the chat template stays in one chunk
    constexpr int64_t kSplitChunkCap = 16896;

    // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card
    // whose cache already filled its reserve, that is the over-subscription the auto sizing avoids - so the
    // chunk is the largest one every participant can lend (a smaller chunk only reads slower)
    if (pf_borrow && d_res != nullptr) {
        pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}});
        for (auto& st : stages)
            pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}});
        // The two tests plan_lend makes for CUDA0 alone, one participant at a time: a loan must leave the
        // 128-slot floor.  The percentage cap is an auto-chunk rule and only the auto scan applies it - an
        // explicit --prefill is the operator's number, and a loan of it only has to fit.  With one participant
        // (no split) this reduces to plan_lend exactly, so the single-GPU loan is unchanged from main.
        auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
            const int64_t k = part_slots(p, c);
            if (k <= 0 || k + 128 > p.cache->slots()) return false;
            return !(cap && k * 100 > auto_lend_pct * p.cache->slots());
        };
        // `only`: CUDA0's cache alone (what one GPU would choose, for the log below); null: every one
        auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
            if (only != nullptr) return fits_one(*only, c, cap);
            for (const PfPart& p : pf_parts)
                if (!fits_one(p, c, cap)) return false;
            return true;
        };
        auto scan = [&](const PfPart* only) -> int64_t {
            if (!o.prefill_auto) {   // an explicit --prefill is the operator's number, and a loan of it only has to fit
                const int64_t floor_c = generate::explicit_loan_floor(o.prefill_chunk);
                for (int64_t c = o.prefill_chunk; c >= floor_c; c /= 2)
                    if (fits(c, false, only)) return c;
                return 0;
            }
            // the largest chunk on the 256-token grid that `only` - or, with null, every stage - can lend, under
            // the operator's ceiling (auto_ceiling keeps a bare `auto` at 8192)
            const int64_t ceiling = pf_parts.size() > 1 ? std::min<int64_t>(auto_ceiling, kSplitChunkCap) : auto_ceiling;
            return engine_local::biggest_chunk(ceiling, [&](int64_t t) -> bool { return fits(t, true, only); });
        };
        const int64_t chunk = scan(nullptr);
        // A small card in a layer split caps every stage's chunk.  Named when it bites, so the regression is one
        // log line: each stage that cannot fund the chunk CUDA0 alone would read in.
        const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;
        if (chunk > 0 && alone > chunk) {
            for (size_t i = 1; i < pf_parts.size(); ++i) {
                const PfPart& p = pf_parts[i];
                if (fits_one(p, alone, o.prefill_auto)) continue;
                const int dev = p.dev < 0 ? 0 : p.dev;
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    prop.name[0] = 0;
                }
                const std::string pct =
                    o.prefill_auto ? ", and lend at most " + std::to_string(auto_lend_pct) + "%" : "";
                xolotl::log::warn("xolotl serve", "prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                     "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                     "(it must keep 128%s) - prompts read slower than on CUDA0 alone",
                             (long long) chunk, (long long) alone, dev, prop.name,
                             (long long) p.cache->slots(), (long long) alone,
                             (long long) part_slots(p, alone), pct.c_str());
            }
        }
        if (chunk > 0) {
            if (o.prefill_auto)
                // the resolved ring: a chunk under stream_all_min() gets the staging slots and those for copies
                // ahead of its routing.  This is what `init` lays out, and what the INFO line reports to the Monitor tab.
                xolotl::log::info("xolotl serve", "prompt chunk auto: %lld tokens, a %lld-slot ring",
                             (long long) chunk,
                             (long long) xolotl::prefill::Prefill::ring_slots_for(chunk));
            else if (chunk != o.prefill_chunk)
                xolotl::log::info("xolotl serve", "prompt chunk %lld -> %lld tokens so its buffers fit in "
                                     "every expert cache", (long long) o.prefill_chunk, (long long) chunk);
            o.prefill_chunk = chunk;
            for (PfPart& p : pf_parts) {
                p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
                p.first_now = p.first;
            }
            // a split stage whose card still has room for the chunk's buffers (its cache already holds every
            // expert of its layers, so auto stopped short of its VRAM) keeps them as its own instead of borrowing
            // cache slots: nothing of it is lent, streamed during the prompt or refilled after it.  Room = the
            // buffers + 1.5 GiB (the verify windows, the draft head, cuBLAS workspaces made after this).  Layer
            // splits only - one GPU keeps its loan.
            if (pf_parts.size() > 1) {
                for (PfPart& p : pf_parts) {
                    const xolotl::core::OnDevice on(p.dev);
                    size_t fb = 0, tb = 0;
                    if (xolotl::core::gpu_mem_info(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                    const uint64_t need = xolotl::prefill::Prefill::bytes_needed(g, *p.ses, chunk);
                    if ((uint64_t) fb >= need + generate::split_own_prompt_keep(o.vram_reserve_mib)) {
                        xolotl::log::info("xolotl serve", "  CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                             "%.2f GiB free): no loan", p.dev < 0 ? 0 : p.dev,
                                     (double) need / 1073741824.0, (double) fb / 1073741824.0);
                        p.first = -1;
                        p.first_now = -1;
                    }
                }
            }
            lend_first = pf_parts[0].first;
            borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
            borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
        } else if (o.prefill_auto) {
            o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
        } else if (pf_parts.size() > 1) {
            // An explicit chunk no stage can lend in full.  main falls back to the prompt path's own buffers
            // here and so do we, rather than refusing to start - but say what every stage has, because a split
            // stage that has to allocate these on top of a cache that already filled its VRAM will not fit,
            // and `init` would otherwise report only that the buffers do not fit.
            xolotl::log::info("xolotl serve", "no stage can lend the prompt path its %lld-token buffers, so "
                                 "each stage allocates its own:", (long long) o.prefill_chunk);
            for (const PfPart& p : pf_parts)
                xolotl::log::info("xolotl serve", "  CUDA%d has %lld slots, and a %lld-token chunk needs "
                                     "the last %lld of them", p.dev < 0 ? 0 : p.dev,
                             (long long) p.cache->slots(), (long long) o.prefill_chunk,
                             (long long) part_slots(p, o.prefill_chunk));
        }
    } else if (o.prefill_auto && d_res == nullptr) {
        o.prefill_chunk = 1024;   // no expert cache at all: small buffers of its own
    }
    any_loan = borrow != nullptr;
    for (size_t i = 1; i < pf_parts.size(); ++i) any_loan = any_loan || pf_parts[i].first >= 0;
    if (any_loan) {
        if (borrow != nullptr)
            xolotl::log::info("xolotl serve", "the prompt path borrows %lld CUDA0 cache slots (%.2f GiB)",
                         (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
        for (size_t i = 1; i < pf_parts.size(); ++i)   // one loan per stage, from that stage's own cache
            if (pf_parts[i].first >= 0) xolotl::log::info("xolotl serve", "  CUDA%d prompt path borrows %lld of its %lld slots (%.2f GiB)",
                         pf_parts[i].dev, (long long) (pf_parts[i].cache->slots() - pf_parts[i].first),
                         (long long) pf_parts[i].cache->slots(),
                         (double) part_bytes(pf_parts[i], pf_parts[i].first) / 1073741824.0);
    } else {
        xolotl::log::info("xolotl serve", "the prompt path allocates its own buffers (too few cache slots to borrow)");
    }

    {
        // First by arithmetic: a prompt path without a loan allocates its buffers, so the chunk must leave headroom
        // on that device (a chunk that fits to the last MiB leaves the GEMM library nothing: its GEMMs would then
        // fail to launch).  `bytes_needed` is the same count `init` makes.
        const int64_t kHeadroom = 512ll << 20;
        auto own_fits = [&](int64_t c, int& dev_out, int64_t& need_out, int64_t& free_out) -> bool {
            for (size_t i = 0; i <= stages.size(); ++i) {
                const bool loan = i == 0 ? borrow != nullptr : (i < pf_parts.size() && pf_parts[i].first >= 0);
                if (loan) continue;
                const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                const xolotl::core::OnDevice on(dev);
                size_t fb = 0, tb = 0;
                xolotl::core::gpu_mem_info(&fb, &tb);
                const int64_t need = (int64_t) xolotl::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[i - 1]->ss, c);
                if (need + kHeadroom > (int64_t) fb) {
                    dev_out = dev < 0 ? 0 : dev; need_out = need; free_out = (int64_t) fb;
                    return false;
                }
            }
            return true;
        };
        int dev = 0;
        int64_t need = 0, fb = 0;
        if (!own_fits(o.prefill_chunk, dev, need, fb)) {
            int64_t c = 0;
            for (const int64_t s : kStepChunks) {
                int d2 = 0;
                int64_t n2 = 0, f2 = 0;
                if (s < o.prefill_chunk && own_fits(s, d2, n2, f2)) { c = s; break; }
            }
            if (c > 0) {
                xolotl::log::warn("xolotl serve", "a %lld-token chunk's prompt buffers need %lld MiB on CUDA%d, "
                                     "%lld MiB free: %lld-token chunks", (long long) o.prefill_chunk,
                             (long long) (need >> 20), dev, (long long) (fb >> 20), (long long) c);
                o.prefill_chunk = c;
            }
        }
    }
    for (;;) {
        const int r = init_prompt_paths();
        if (r == 0) break;
        int64_t next = 0;
        for (const int64_t c : kStepChunks)
            if (c < o.prefill_chunk) { next = c; break; }
        if (r == 2 && next > 0) {
            xolotl::log::warn("xolotl serve", "%s: trying a %lld-token chunk", err.c_str(), (long long) next);
            // start the prompt paths over (a failed init may hold buffers), and consume the failed allocation's
            // error: it is sticky, and the next launch check would report "out of memory" for a kernel
            for (auto& stp : stages) {
                const xolotl::core::OnDevice on(stp->dev);
                stp->sp.reset();
                (void) cudaGetLastError();
            }
            sp.reset();
            (void) cudaGetLastError();
            o.prefill_chunk = next;
            if (any_loan) {                  // smaller loans for the smaller chunk
                for (PfPart& p : pf_parts)
                    if (p.first >= 0) {
                        p.first = (int32_t) (p.cache->slots() - part_slots(p, next));
                        p.first_now = p.first;
                    }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            }
            err.clear();
            continue;
        }
        xolotl::log::error("xolotl serve", "%s", err.c_str());
        if (err.find("fit") != std::string::npos)   // say what frees VRAM
            xolotl::log::error("xolotl serve", "%s",
                               generate::prompt_oom_advice(o.prefill_chunk, !stages.empty(), o.batch, o.vision_in_engine).c_str());
        return 1;
    }
    if (peer.valid() && o.peer_exclusive) sp.set_ring_peer(&peer);
    if (peer.valid()) {
        if (!sp.set_peer(&peer, err)) {   // the routed-only chunks' rows, up to kPeerSlowRows
            xolotl::log::warn("xolotl serve", "%s - the prompt path stays on the primary GPU", err.c_str());
            err.clear();
        }
        split_peer_rows = sp.peer_routed_rows_max();
    }

    // its buffers' and the hand-off buffers' size; a larger chunk reads on CUDA0
    split_chunk_max = read_cap();
    split_ready = split_stages >= 2 && !pstages.empty();
    // --no-prompt-split: a rig whose stage card costs more than the layers it takes reads every long prompt
    // entirely on the main card.  The peer still holds and computes its experts, rows of each chunk included;
    // only the prompt layers stay on CUDA0.
    if (split_ready && o.no_prompt_split) {
        xolotl::log::info("xolotl serve", "prompt split: off (--no-prompt-split); long prompts read on CUDA0");
        split_ready = false;
    }
    // the longest chunk every stage's lent slots hold beside its weights and session: the prompt buffers of a chunk grow
    // with the expert format, so a card may take only a shorter chunk than the main card reads
    if (split_ready && split_chunk_max >= 4096) {
        const int64_t cells = std::min<int64_t>(o.max_context, kSplitRefCells);
        int64_t fit = 0;
        for (const int64_t c : {split_chunk_max, int64_t{24576}, int64_t{16384}, int64_t{12288}, int64_t{8192}, int64_t{6144},
                                int64_t{4096}}) {
            if (c > split_chunk_max) continue;
            bool all = true;
            for (const auto& stp : pstages) {
                uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
                all = all && split_region(*stp, cells, c, stp->lo, stp->hi, w_at, s_at, b_at);
            }
            if (all) { fit = c; break; }
        }
        if (fit > 0 && fit < split_chunk_max) {
            xolotl::log::info("xolotl serve", "prompt split: chunks of at most %lld tokens fit the tier cards' slots",
                              (long long) fit);
            split_chunk_max = fit;
        }
        split_chunk_cap = split_chunk_max;
    }
    const int64_t hand_rows = xolotl::prefill::split_hand_rows(
        split_chunk_max, o.prompt_split_finite_draft_rows());
    for (size_t j = 0; split_ready && j < pstages.size(); ++j) {
        PromptStage& st = *pstages[j];
        const xolotl::core::OnDevice on(st.dev);
        size_t fb0 = 0, tb0 = 0;
        xolotl::core::gpu_mem_info(&fb0, &tb0);
        uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
        // (a read of the longest prompt the start sizes the regions for must fit; a longer one checks its own fit)
        bool ok = split_chunk_max >= 1024 &&
                  split_region(st, std::min<int64_t>(o.max_context, kSplitRefCells), split_chunk_max, st.lo, st.hi,
                               w_at, s_at, b_at);
        ok = ok && cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) == cudaSuccess &&
             st.state_in.init(0, st.dev, 8u << 20, err) && st.state_back.init(st.dev, 0, 8u << 20, err);
        if (ok) {
            st.res.assign((size_t) (g.n_layers * g.n_expert), xolotl::core::kNotResident);
            st.sp.set_stage(st.lo, -1, nullptr);
            ok = st.sp.init(st.wt, g, st.ss, srcp, &st.tier->cache(), st.res.data(), split_chunk_max,
                            (void*) st.stream, err, b_at, (uint64_t) (s_at - b_at));
        }
        // Intermediate stages retain the draft window in the same two pinned buffers as the main card.
        ok = ok && (j == 0 || st.sp.reserve_hand_off(hand_rows, err));
        // a read's kernels and small buffers load on the card outside the lent slots: a card without room for them
        // beside its stage declines here, before a read could fail on them
        constexpr size_t kStageFreeMin = 256ull << 20;
        size_t fb = 0, tb = 0;
        if (ok && xolotl::core::gpu_mem_info(&fb, &tb) == cudaSuccess && fb < kStageFreeMin) {
            ok = false;
            err = std::to_string(fb >> 20) + " MiB free beside its stage, a read needs " +
                  std::to_string(kStageFreeMin >> 20) + "; --peer-reserve-mib";
        }
        if (ok) {
            st.sp.set_ring_remote(host_res.data(), &xcache, 0);
            xolotl::log::info("xolotl serve", "prompt split: CUDA%d can take layers %lld-%lld of a long prompt (chunks up "
                                 "to %lld tokens, links %.1f/%.1f GB/s); %zu MiB free on it (%zu before)", st.dev,
                              (long long) st.lo, (long long) st.hi - 1, (long long) split_chunk_max,
                              main_link_gbps, st.link_gbps, fb >> 20, fb0 >> 20);
        } else {
            xolotl::log::warn("xolotl serve", "prompt split: off (CUDA%d: %s)", st.dev,
                              err.empty() ? "too few tier slots" : err.c_str());
            err.clear();
            (void) cudaGetLastError();
            split_ready = false;
        }
    }
    // Both buffers also retain rows needed by the draft layer when its window spans more than two chunks.
    if (split_ready) split_hand_rows = hand_rows;
    if (split_ready && !sp.reserve_hand_off(hand_rows, err)) {
        xolotl::log::warn("xolotl serve", "prompt split: off (%s)", err.c_str());
        err.clear();
        split_ready = false;
    }
    split_hist_tokens = 0;
    if (split_ready && pstages.size() >= 2)
        xolotl::log::info("xolotl serve", "prompt split: up to %d stages over CUDA0 and %zu tier cards", split_stages,
                          pstages.size());
    return 0;
}

}  // namespace xolotl::models::qwen4exp::serve
