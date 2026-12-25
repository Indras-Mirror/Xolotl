// src/models/qwen4exp/serve/slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "xolotl/models/qwen4exp/serve/kv_line.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "pool_floor_room.hpp"
#include "prompt_read.hpp"
#include "regrow_refill.hpp"
#include "session.hpp"
#include "slot_read.hpp"

#include <vector>

namespace xolotl::models::qwen4exp::serve {

using xolotl::model::Result;
using xolotl::model::Status;

// slot b's state on stage k of a layer split (0: the main card); a start without slots (a KV format whose windows cannot
// batch) has one conversation: each card's own session
xolotl::core::SessionState& Engine::stage_state(size_t k, int b) {
    if (bslot_ss.empty()) return k == 0 ? ss : stages[k - 1]->ss;
    return *bslot_ss[k][(size_t) b];
}

xolotl::core::SessionState& Engine::slot_state(int b) { return stage_state(0, b); }

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void Engine::make_view(xolotl::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const xolotl::core::SessionState& t = stage_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool Engine::zero_slot(int b, std::string& e) {
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        xolotl::core::SessionState& u = stage_state(k, b);
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == (k == 0 ? &ss : &stages[k - 1]->ss) || bslot_ss.empty()) xolotl::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else xolotl::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// ---- the elastic KV

int64_t Engine::cells_needed(const xolotl::core::SessionState& u, int64_t positions) {
    return cells_for_positions(positions, u.max_cells, xolotl::kernels::kVerifySegMaxT);   // a slot's window
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t Engine::slot_cells(const xolotl::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = xolotl::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result Engine::slot_kv_back(int b, int64_t positions) {
    // the slot backs cells again: a trim still held back for it would take them; the others' free room first
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    trims_due_apply();
    // a slot's first request brings its drafter ring set at admission: short of room it waits or is refused like its KV
    if (std::string re; !df_rings(b, re)) return {kv_short ? Status::Refused : Status::Error, re};
    if (kv_floor <= 0) return {};
    const int n_sides = (int) stages.size() + 1;   // side 0 is CUDA0, k >= 1 the stages
    if (stages.empty()) {   // one card: no side to agree with, so no vectors unless a grow is due
        xolotl::core::SessionState& u = stage_state((size_t) 0, b);
        if (!u.kv_remap_due && cells_needed(u, positions) <= xolotl::core::session_kv_cells(u)) return {};
    }
    std::vector<int64_t> before((size_t) n_sides, -1);   // cells each side's slot held before its fit; -1: no grow due there
    std::vector<bool> fresh((size_t) n_sides, false);
    for (int k = 0; k < n_sides; ++k) {
        xolotl::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t need = cells_needed(u, positions);
        if (need <= xolotl::core::session_kv_cells(u)) {
            fresh[(size_t) k] = u.kv_remap_due;
            continue;
        }
        fresh[(size_t) k] = u.kv_remap_due || (!u.kv_extra.empty() && xolotl::core::session_kv_cells(u) == 0);   // a slot's state backed from nothing
        before[(size_t) k] = xolotl::core::session_kv_cells(u);
        std::string ke;
        if (!kv_fit_side(kv_side(k), u, slot_cells(u, positions), ke, true, need)) {
            const bool short_now = kv_short;
            // a side grown from zero may keep its cells after a failed rollback: its remap stays due
            for (int j = 0; j < k; ++j)
                if (fresh[(size_t) j]) stage_state((size_t) j, b).kv_remap_due = true;
            // all-or-rollback: the sides before k give back the cells they took
            for (int j = 0; j < k; ++j) {
                if (before[(size_t) j] < 0) continue;
                std::string re;
                if (!kv_release_side(kv_side(j), stage_state((size_t) j, b), before[(size_t) j], re, false))
                    xolotl::log::warn("xolotl serve", "elastic KV: %s", re.c_str());
            }
            if (!stages.empty()) regrow_due_ = true;   // a split side that fell short is mapped again later
            kv_short = short_now;
            return {short_now ? Status::Refused : Status::Error, ke};
        }
    }
    // kv_fit_side may trim a side to min_cells, so the sides can hold different cells: give the extra back on the larger
    // ones so every side holds the least one granted (no regrow here: room_take maps the freed room later)
    int64_t agreed = -1;
    for (int k = 0; k < n_sides; ++k) {
        const int64_t c = xolotl::core::session_kv_cells(stage_state((size_t) k, b));
        if (agreed < 0 || c < agreed) agreed = c;
    }
    for (int k = 0; k < n_sides; ++k) {
        xolotl::core::SessionState& u = stage_state((size_t) k, b);
        if (xolotl::core::session_kv_cells(u) <= agreed) continue;
        std::string re;
        const uint64_t was = xolotl::core::session_kv_mapped_bytes(u);
        // a failed give-back only leaves that side more cells than it needs: said, not refused
        if (!kv_release_side(kv_side(k), u, agreed, re, false))
            xolotl::log::warn("xolotl serve", "slot %d, KV side %d keeps its extra cells: %s", b, k, re.c_str());
        if (xolotl::core::session_kv_mapped_bytes(u) != was) regrow_due_ = true;
    }
    for (int k = 0; k < n_sides; ++k)
        if (fresh[(size_t) k]) stage_state((size_t) k, b).kv_remap_due = true;
    for (int k = 0; k < n_sides; ++k) {
        if (!fresh[(size_t) k]) continue;
        xolotl::core::SessionState& u = stage_state((size_t) k, b);
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        std::string re;
        if (!xolotl::core::slot_state_remap(u, re)) {
            for (int j = 0; j < n_sides; ++j) {
                if (before[(size_t) j] < 0) continue;
                std::string ue;
                if (kv_release_side(kv_side(j), stage_state((size_t) j, b), before[(size_t) j], ue, false,
                                    before[(size_t) j] == 0)) {
                    if (before[(size_t) j] == 0) stage_state((size_t) j, b).kv_remap_due = false;
                } else {
                    xolotl::log::warn("xolotl serve", "elastic KV: %s", ue.c_str());
                }
            }
            regrow_due_ = true;
            return {Status::Error, re};
        }
    }
    return {};
}

void Engine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    if (kv_floor <= 0) return;
    // A prompt's loan is out (a read between its batched part and its window part, which parks idle conversations for
    // it): the KV cannot move until the loan is back. The trim waits for it (trims_due_apply), so a parked conversation's
    // cells go back to the expert cache then instead of staying backed for a conversation the slot no longer holds.
    bool lent = false;
    for (const PfPart& p : pf_parts) lent = lent || !p.lent.empty();
    if (b >= 0 && lent) {
        if (trim_due_.size() <= (size_t) b) trim_due_.resize((size_t) b + 1, -1);
        trim_due_[(size_t) b] = positions;
        return;
    }
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        e.clear();
        xolotl::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
        if (!kv_release_side(kv_side(k), u, keep, e, false, positions <= 0 && b > 0)) {
            // the string carries its own "elastic KV: " prefix when it has one; errors that never had it - an
            // "expert loan residency:" refusal, say - keep the wrapper's context
            if (e.rfind("elastic KV:", 0) != 0) e.insert(0, "elastic KV: ");
            xolotl::log::warn("xolotl serve", "%s", e.c_str());
        }
    }
    regrow_due_ = true;
}

// the cache maps its tail again where the cells left room, on every side (best effort: a side that fails is logged, the others still map)
// the trims a loan held back, once it is back (between rounds and before a slot backs cells)
void Engine::trims_due_apply() {
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return;
    for (size_t b = 0; b < trim_due_.size(); ++b) {
        if (trim_due_[b] < 0) continue;
        const int64_t keep = trim_due_[b];
        trim_due_[b] = -1;
        slot_kv_trim((int) b, keep);
    }
}

void Engine::room_take() {
    if (loan_return_.state.active()) return;   // keep the return's slot addresses fixed until it lands
    if (!stages.empty() && !pending.empty()) return;   // a swap in flight owns its slot: regrow after it lands (regrow_due_ stays set)
    if (!regrow_due_) {
        // one card: an earlier regrow fell short of the evicted experts (no room then). Try again now and then, and only
        // with no read open and no loan out, so the retry never moves the cache under a prompt's layout.
        if (!regrow_short_ || --regrow_wait_ > 0) return;
        regrow_wait_ = kRegrowRetryRounds;
        if (!reading_claims.empty()) return;
        for (const PfPart& p : pf_parts)
            if (!p.lent.empty()) return;
    }
    // a prompt's loan is out between its parts: its experts are not home yet, so regrow waits (regrow_due_ stays set)
    for (const PfPart& p : pf_parts)
        if (!stages.empty() && !p.lent.empty()) return;
    bool all = true;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        std::string e;
        if (!cache_regrow_side(kv_side(k), e)) {
            all = false;
            xolotl::log::warn("xolotl serve", "%s", e.c_str());
        }
    }
    regrow_due_ = !stages.empty() && !all;   // a split side that failed stays due, so the next room_take retries it
    // A single card retries while its slots still need their experts, including failed refills after a successful map.
    const bool was_short = regrow_short_;
    regrow_short_ = stages.empty() && xcache.segmented() && !vram_evicted.empty() &&
                    (xcache.mapped_bytes() < xcache.full_bytes() || regrow_refill_due(vram_evicted, xcache.slots()));
    if (regrow_short_ && (!was_short || regrow_wait_ <= 0)) regrow_wait_ = kRegrowRetryRounds;
    if (was_short && !regrow_short_)
        xolotl::log::info("xolotl serve", "elastic KV: the expert cache is whole again after a deferred regrow (%lld slots)",
                          (long long) xcache.slots());
}

// the most VRAM any one side's device is short of for slot b's grow and any evicted expert-cache tail
// (each device has its own room, so the sides do not add up)
uint64_t Engine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    uint64_t want = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        xolotl::core::SessionState& u = stage_state((size_t) k, b);
        int64_t add = 0;
        if (o.batch <= 0 || cells_needed(u, positions) > xolotl::core::session_kv_cells(u)) {
            const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
            add = std::max<int64_t>(0, kv_fresh_bytes(sd, u, cells));   // (a held floor's free pages need no room)
        }
        const int64_t unmapped =
            sd.cache->segmented() && sd.cache->mapped_bytes() < sd.cache->full_bytes() && !sd.evicted->empty()
                ? (int64_t) (sd.cache->full_bytes() - sd.cache->mapped_bytes())
                : 0;
        const int64_t need = add + unmapped;
        if (need <= 0) continue;
        const xolotl::core::OnDevice on(sd.dev);
        const int64_t room = room_above_reserve(k);
        if (need > room) want = std::max<uint64_t>(want, (uint64_t) (need - room));
    }
    return want;
}

int64_t Engine::room_above_reserve(int side) const {
    return std::max<int64_t>(0, read_kv_vram_room(side, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom()));
}

std::vector<xolotl::model::ModelSession::CardKv> Engine::slot_kv_by_card(int b) {
    // each side's share on its own card: CUDA0's and a layer split's later stages'
    std::vector<xolotl::model::ModelSession::CardKv> out;
    for (size_t k = 0; k <= stages.size(); ++k) {
        xolotl::core::SessionState& u = stage_state(k, b);
        out.push_back({k == 0 ? home_dev() : stages[k - 1]->dev,
                       xolotl::core::session_kv_mapped_bytes(u) + xolotl::core::session_kv_bytes_for(u, 0)});
    }
    return out;
}

std::string Engine::kv_line(int b) {
    if (kv_floor <= 0) return "KV: whole";
    // the cells the slot backs on every side: the least over the sides
    int64_t cells = -1;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t c = xolotl::core::session_kv_cells(stage_state(k, b));
        cells = cells < 0 ? c : std::min(cells, c);
    }
    std::vector<KvLineStage> later;
    for (const auto& st : stages) later.push_back({st->dev, st->cache.slots(), st->cache.full_slots()});
    return kv_line_text(cells, b, xcache.slots(), xcache.full_slots(), later);
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// stage k's part of slot b's running state: its GDN rows, the PLE's history (on the main card, where the PLE block runs)
// and each of its layers' indexer tail
bool Engine::stage_regions(size_t k, int b, std::vector<xolotl::core::DeviceRegion>& out, std::string& e) {
    xolotl::core::SessionState& u = stage_state(k, b);
    xolotl::core::ConversationStateSizes z;
    if (!xolotl::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    out.push_back({u.gdn_state, z.gdn});
    if (k == 0 && u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        xolotl::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

size_t Engine::running_bytes(int b) {
    size_t n = kHeadBytes;
    std::vector<xolotl::core::DeviceRegion> r;
    std::string err;
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_regions(k, b, r, err)) return 0;
        n += xolotl::core::RunningState::sum(r);
    }
    return n;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool Engine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

// the head holds the PLE hash's last two tokens; the regions: the main card's part, then each later stage's on its card
bool Engine::slot_running_state(int b, int64_t pos, bool save, xolotl::core::RunningState& s, std::string& e) {
    solo_leave(e);
    // the last window's commit lands before a restore too, not only before a save: with a drafter decode_kept leaves it open,
    // and on a layer split the later stages commit at the settle.  Left to the next read, the old window's last rows went
    // into the state the checkpoint had just put back on those cards
    if (!pipe_land(e) || !commit_settle(e)) return false;
    xolotl::core::SessionState& u = slot_state(b);
    if (save && (!ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("running state", e)))
        return false;   // every stream is idle
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
        const int32_t n = (int32_t) imgs.size();
        std::memcpy(s.head.data() + 2 * sizeof(int32_t), &n, sizeof n);
        if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
    }
    if (!stage_regions(0, b, s.regions, e)) return false;
    s.stream = nullptr;
    s.peer_regions.clear();
    s.further.clear();
    for (size_t k = 1; k <= stages.size(); ++k) {
        xolotl::core::RunningState::LaterCard later;
        if (!stage_regions(k, b, later.regions, e)) return false;
        later.stream = stages[k - 1]->stream;
        later.device = stages[k - 1]->dev;
        if (k == 1) {
            s.peer_regions = std::move(later.regions);
            s.peer_stream = later.stream;
            s.peer_device = later.device;
        } else {
            s.further.push_back(std::move(later));
        }
    }
    return true;
}

bool Engine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    solo_leave(e);
    xolotl::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    // the indexer's spare pooled row is a copy of the partial block's dead keys, on every stage
    const size_t row = (size_t) pos / (size_t) xolotl::kernels::qsa_real_shapes().idx_block;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const xolotl::core::SessionState& t = stage_state(k, b);
        xolotl::core::ConversationStateSizes z;
        if (!xolotl::core::conversation_session_sizes(g, t, z, e)) return false;
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const xolotl::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                k == 0 ? nullptr : stages[k - 1]->stream) != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    return cards_idle("running state", e);
}

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t Engine::slot_cells_bytes(int b, int64_t positions, size_t* full_segments, std::vector<size_t>* segments) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const xolotl::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += xolotl::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments, segments);
    }
    // The draft snapshot is saved afresh without the warm pool: count its bytes, never credit warm segments.
    if (draft_cells()) n += xolotl::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool Engine::slot_save_cells(int b, std::vector<xolotl::core::ConversationKv>& kv, int64_t positions, std::string& e,
                               xolotl::core::ConversationSegmentPool* pool,
                               xolotl::core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("saving cells", e))
        return false;
    if (reused_bytes) *reused_bytes = 0;
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += size_t(stage_state(k, b).qsa_alloc);
    // Validate geometry before moving storage. The draft window is always saved afresh.
    bool keep = reuse && reuse->kv.size() == layers + (draft_cells() ? 1 : 0) &&
                reuse->unchanged_tokens > 0 && reuse->unchanged_tokens <= reuse->captured_tokens &&
                reuse->unchanged_tokens <= positions;
    size_t i = 0;
    if (keep) for (size_t k = 0; k <= stages.size(); ++k) {
        const auto& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
            std::string why;
            if (!xolotl::core::conversation_kv_validate(reuse->kv[i], u.qsa_states[u.qsa_ord0 + j], g,
                                                       reuse->captured_tokens, true, why)) keep = false;
        }
    }
    kv.clear();
    if (keep) kv = std::move(reuse->kv);
    kv.resize(layers);
    i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        xolotl::core::SessionState& u = stage_state(k, b);
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            if (!xolotl::core::conversation_kv_save(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   keep ? reuse->unchanged_tokens : 0, reused_bytes, pool, keep)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !xolotl::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool Engine::slot_restore_cells(int b, const std::vector<xolotl::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;   // as slot_running_state: an open commit writes the indexer's rows
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    size_t i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        xolotl::core::SessionState& u = stage_state(k, b);
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!xolotl::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !xolotl::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        mtp.restored_main(positions, kv.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// slot `from`'s cells below `positions` into slot `to`, device to device: the target K/V below a position the slot has
// passed never changes, so the source may be decoding on.  The pages past `positions` and the indexer's spare row come
// along with later contents; the checkpoint's running state, mounted after, rewrites the spare row.  The draft layer's
// store keeps only its last pages: its copy is refused once the source has run past the window (copy_store `held`).
bool Engine::slot_copy_cells(int from, int to, int64_t positions, std::string& e) {
    if (from == to) { e = "a slot copies no cells into itself"; return false; }
    if (draft_cells() && !batch_spec) { e = "the draft layer's cells have no slot stores"; return false; }
    if (draft_cells() && !mtp.can_copy_store(from, positions)) {
        e = "mtp: the source sequence's draft window has left its store";
        return false;
    }
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("copying cells", e))
        return false;
    if (const Result r = slot_kv_back(to, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (draft_cells() && !mtp.copy_store(from, to, positions, e, true)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const xolotl::core::SessionState& s = stage_state(k, from);
        const xolotl::core::SessionState& t = stage_state(k, to);
        if (s.qsa_alloc != t.qsa_alloc) { e = "cells of another layout"; return false; }
        const xolotl::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!xolotl::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return false;
    }
    if (!cards_idle("copying cells", e)) return false;
    if (df_on) dflash2.forget_before(to, positions);
    return true;
}

// As slot_save_cells, with readers of the slot's buffers in place of copies.
bool Engine::slot_cells_source(int b, std::vector<xolotl::core::ConversationKvSource>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    xolotl::core::SessionState& u = slot_state(b);
    if (!ver.wait_commit(e) || cudaDeviceSynchronize() != cudaSuccess) {
        if (e.empty()) e = std::string("reading cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    kv.clear();
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        kv.emplace_back();
        if (!xolotl::core::conversation_kv_source(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.store_source(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !xolotl::core::conversation_kv_source(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
        kv.back().shared = kv.back().shared || !batch_spec;   // the main sequence's working state, which any session drafts in
    }
    return true;
}

// As slot_restore_cells, each layer's bytes copied in as the read delivers them.
bool Engine::slot_restore_cells_read(int b, const std::vector<xolotl::core::ConversationKv>& shapes,
                                        xolotl::core::ConversationKvRead& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;   // as slot_restore_cells
    xolotl::core::SessionState& u = slot_state(b);
    const size_t layers = (size_t) u.qsa_alloc + (draft_cells() ? 1 : 0);
    if (shapes.size() != layers || kv.layers() != layers) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {
        e = r.message;
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::vector<xolotl::core::ConversationKvTarget> to;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) to.push_back({&u.qsa_states[u.qsa_ord0 + j], true});
    // the draft layer's cells come in through the main sequence, then into the slot's store
    if (draft_cells()) {
        if (!mtp.use_main(e)) return false;
        to.push_back({&mtp.kv_state(), false});
    }
    for (size_t j = 0; j < layers; ++j) {
        std::array<uint64_t, 5> payload{};
        for (int p = 0; p < 5; ++p) payload[(size_t) p] = kv.bytes(j, p);
        if (!xolotl::core::conversation_kv_validate(shapes[j], payload, *to[j].state, g, positions, to[j].include_index, e))
            return false;
    }
    if (!xolotl::core::conversation_kv_restore(kv, to, g, positions, e)) return false;
    if (draft_cells()) {   // as slot_restore_cells: the main sequence holds the image's cells from its held_from
        mtp.restored_main(positions, shapes.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

void Engine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    xolotl::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
}

// ---- the prompt

int Engine::mtp_store_for_slot(int b) const {
    return prompt_store(batch_spec, b, mtp.main_store());
}

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t Engine::slot_read(int b, const xolotl::model::PrefillRequest& r, std::string& e, Session* self) {
    solo_leave(e);
    // claim the slot before anything the read can touch: the serving round reclaims the kept regions only while no read
    // is open, and a failure on the way down rolls the claim back (the Guard leaves it to read_finish on success)
    const bool claimed = reading_claims.claim(b);
    ReadingClaims::Guard claim_guard{reading_claims, b, claimed};
    if (!finish_loan_return(true, e)) return 1;   // the new read may reuse the same slots
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        xolotl::log::warn("xolotl serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    xolotl::core::SessionState& slot = slot_state(b);
    xolotl::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    // The residency invariant, log-only and one host pass per chunk (a split read re-enters slot_read per chunk):
    // every entry is home (a slot below its card's live count) or kNotResident, each side's rows checked against
    // its own card's live count (host_res is one table; a side holds rows [lb, le) x n_expert).  Below
    // apply_pending/xq_drain: pending adaptive swaps publish into host_res, and the check must see what they
    // write.  One summary line, not one per entry.
    size_t bad = 0, first_bad = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const int64_t live = sd.cache->slots();
        for (size_t i = (size_t) (sd.lb * g.n_expert), hi = std::min<size_t>((size_t) (sd.le * g.n_expert), host_res.size()); i < hi; ++i)
            if (host_res[i] != xolotl::core::kNotResident && host_res[i] >= live) {
                if (bad == 0) first_bad = i;
                ++bad;
            }
    }
    if (bad > 0)
        xolotl::log::warn("xolotl serve", "residency: %zu entries at or past their side's live count, first is entry %zu (%d)",
                          bad, first_bad, (int) host_res[first_bad]);
    const bool has_mixed_images = r.images != nullptr && r.n_images > 0;
    if (has_mixed_images && mrope_host.empty()) {
        e = "qwen4exp: started without --vision";
        return 1;
    }
    std::vector<VisImg> prev_imgs;
    bool prev_rows = false;
    bool restore_vis = false;
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) {
            return im.start >= r.pos && !(embedding_read_ && im.start == r.pos);
        }), imgs.end());
        if (has_mixed_images) {
            prev_imgs = imgs;
            prev_rows = vis_slot[(size_t) b].range != 0;
            if ((int64_t) imgs.size() + r.n_images > kVisMaxImages) {
                e = "the conversation holds " + std::to_string(kVisMaxImages) + " pictures already";
                return 2;
            }
            for (int k = 0; k < r.n_images; ++k) {
                const xolotl::model::PrefillImageSpan& spn = r.images[k];
                if (spn.n_rows <= 0) continue;
                if (spn.pos < r.pos || spn.pos + spn.n_rows > r.pos + r.n_tokens || spn.pos + spn.n_rows > o.max_context) {
                    e = "qwen4exp: the picture passes the context";
                    return 1;
                }
                imgs.push_back({(int32_t) spn.pos, spn.n_rows, spn.grid.nx, spn.grid.ny});
            }
            if (!vis_set(b, std::move(imgs), true, e)) return 2;
            restore_vis = true;
        } else if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) {
            return 2;
        }
    }
    bool committed = false;
    struct VisRollback {
        Engine& eng;
        int slot;
        bool& active;
        bool& done;
        std::vector<VisImg>& imgs;
        bool rows;
        std::string& err;
        ~VisRollback() {
            if (active && !done) {
                std::string restore_error;
                if (!eng.vis_set(slot, std::move(imgs), rows, restore_error))
                    err += "; restoring image state failed: " + restore_error;
            }
        }
    } vis_rollback{*this, b, restore_vis, committed, prev_imgs, prev_rows, e};
    if (has_mixed_images) {
        const int64_t need_rows = r.pos + r.n_tokens;
        if ((int64_t) row_ptr.size() < need_rows) row_ptr.resize((size_t) need_rows, nullptr);
        for (int k = 0; k < r.n_images; ++k) {
            const xolotl::model::PrefillImageSpan& spn = r.images[k];
            for (int j = 0; j < spn.n_rows; ++j)
                row_ptr[(size_t) (spn.pos + j)] = spn.rows + (size_t) j * (size_t) g.n_embd;
        }
        sp.embd_rows = row_ptr.data();
    }
    struct MixedRowsGuard {
        Engine& eng;
        const xolotl::model::PrefillRequest& req;
        bool active;
        ~MixedRowsGuard() {
            if (!active) return;
            for (int k = 0; k < req.n_images; ++k) {
                const xolotl::model::PrefillImageSpan& spn = req.images[k];
                for (int j = 0; j < spn.n_rows; ++j)
                    eng.row_ptr[(size_t) (spn.pos + j)] = nullptr;
            }
            eng.sp.embd_rows = nullptr;
        }
    } mixed_rows_guard{*this, r, has_mixed_images};
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // vis_set sets the slot store's offset
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    sp.fine = read_no_split_;   // a conversation with pictures: FP32 rows
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        const bool mtp_first = claimed;   // the slot's first admission is this read's part
        if (mtp_first) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && claimed) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    if (dm_on && claimed) dmtp.note_prompt(ids32, last + 1);
    if (!df_rings(b, e)) return 1;
    df_read_sess = b;
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        std::atomic<bool>& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && !has_mixed_images && r.n_tokens <= o.short_read &&
                        read_windows_ok(r.pos, r.pos + r.n_tokens);
    if (!mrope_host.empty() && vis_slot[(size_t) b].range != 0 &&
        !vis_ensure(b, r.pos + r.n_tokens, window, e)) {
        sp.should_stop = nullptr;
        read_no_split_ = false;
        return 1;
    }
    const auto read_window = [&] {
        // The last batched part is done: hand its loan back before these forced verifier windows. The
        // CPU-backed path can use the cache a batch at a time as the returned slots become resident.
        // The prompt's routes stay with the read for its usage seed, so this return goes in profile order.
        PromptRead back(*this, nullptr, nullptr, 0, b);
        return back.finish({}, e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        PromptRead rd(*this, &view, ids, last, b);
        loan_part_complete_ = false;
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        loan_part_complete_ = ok;
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    committed = ok;
    claim_guard.set_keep(ok);   // a completed read's claim stays for read_finish; a failed read rolls it back
    return ok ? 0 : 1;
}

bool Engine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool Engine::read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const xolotl::model::PrefillRequest& r, std::string& e) {
    xolotl::model::ModelSession* ms = &self;
    // without a drafter S is 1, so a read alone would take one token a window: it takes the solo windows' full width, whose
    // graphs warm_graphs captured. A row's bits do not depend on its window's width.
    const int W = mtp_on || df_on || read_others_ ? S : std::max(S, ver.solo_max_t());
    std::vector<int32_t> win((size_t) W), nxt((size_t) W);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(W, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        xolotl::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        drive.d.prompt = true;   // the pool's tuning counts decode windows only
        xolotl::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        drive.d.prompt = false;
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // The slot owns its draft K/V even when its short read runs alone. Only a batch window switches the PLE session.
            const bool own = !self.solo_now();
            if (own) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill_store(mtp_store_for_slot(self.slot()), ver.final_R_all(), nxt.data(), T, q, e,
                                              batch_spec ? 0 : mtp.first_needed());
            if (own) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool Engine::read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e) {
    reading_claims.finish(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    if (!drive.d.usage.empty() && stages.empty() && !sp.route_hist_take(hist, hist_tokens)) hist.clear();
    return read_release(hist, true, e);
}

// Between two chunks of a read with other slots' windows between them: the chunk's loan goes back and the prompt path lets go
// of the slot's view, as at the read's end, but the read stays open: the next chunk's slot_read takes the view again, the
// drafters keep the prompt they learned at its first part, and the read keeps its buffers of its own for that chunk.
bool Engine::read_pause(std::string& e) {
    sp.set_ple_warm(nullptr, 0, 0, 0);
    return read_release({}, false, e);
}

bool Engine::read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e) {
    PromptRead rd(*this, nullptr, nullptr, 0, -1);
    const bool ok = rd.finish(hist, e, release_own);
    // A failed serving read already ends the engine through the error path; this check is the loan-return path's
    // own: a failed loan return with a device error still latched after every card's sync ends the engine too
    // (the first chunk's checkpoint exits the same way, run.cpp) - the context is poisoned and the server
    // restarts it on the next request.  A clean sync leaves the ordinary failure to its caller.
    // cudaDeviceSynchronize covers the current device only: each stage card is synchronised under its own
    // device, and CUDA0 - a -1 part's card, not a stage - is made current and synchronised too (the thread may
    // sit on a stage's device, kv_drain's note), so no card a read's parts can run on is missed.
    if (!ok) {
        cudaError_t dev = cudaDeviceSynchronize();
        const xolotl::core::OnDevice on_home(home_dev());
        if (dev == cudaSuccess) dev = cudaDeviceSynchronize();
        for (auto& st : stages) {
            if (dev != cudaSuccess) break;
            const xolotl::core::OnDevice on(st->dev);
            dev = cudaDeviceSynchronize();
        }
        if (dev != cudaSuccess) {
            xolotl::log::error("xolotl serve", "the loan return failed (%s) and the sync surfaces a device error: %s",
                               e.c_str(), cudaGetErrorString(dev));
            xolotl::core::end_engine(1);
        }
    }
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace xolotl::models::qwen4exp::serve
