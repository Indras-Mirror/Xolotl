// include/xolotl/models/qwen4exp/decode/mtp.hpp - the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer.  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (the converter quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once

#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/decode/kv_arena.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/core/draft_cum.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/models/qwen4exp/decode/session.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xolotl::core {
class LoadPlan;

class NativeHead;
struct ConversationKv;
struct ConversationKvSource;

/// The longest draft chain (the drafter's `max_t`): a verify window holds at most kVerifyMaxT rows, a chain may run on
/// past it so a window launched ahead has drafts.
constexpr int kMtpChainMax = 16;

/// The drafter's files: the `mtp/...` sections of a .xolotl.
struct MtpFiles {
    FileRange dense, index, experts, draft_vocab;   ///< dense, dense.index, experts, draft_vocab (optional)
    static MtpFiles from(const ModelSources& s) {
        MtpFiles f;
        f.dense = s.mtp_dense;
        f.index = s.mtp_dense_index;
        f.experts = s.mtp_experts;
        f.draft_vocab = s.mtp_draft_vocab;
        return f;
    }
};

/// The first row of a chunk (its rows start at cell p0, T of them) that a bounce must copy: the drafter reads from its
/// window's first row on, so the rows before it are skipped, cut to whole prefill groups of G rows.
constexpr int64_t split_bounce_first_row(int64_t first_needed, int64_t p0, int64_t T, int64_t G) {
    const int64_t r0 = std::max<int64_t>(0, std::min<int64_t>(first_needed - p0, T));
    return r0 - r0 % G;
}

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Allocates the draft layer's weights (their reads queued in `reads`, the caller's pass places them), its K/V and
    /// buffers for up to `max_t` rows.  Call before the VRAM expert tier is sized.
    bool load(const MtpFiles& files, const ModelGeometry& g, SessionState& ss, int max_t, LoadPlan& reads, std::string& err,
              int64_t window = 32768);
    /// The bytes `load` places on the device (the dense weights and the experts; the K/V and buffers are working
    /// memory), from the section sizes and the dense index.
    static bool plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err);
    /// The draft layer's geometry: the model's widths with the drafter's own expert count (the experts section's blobs; a pruned
    /// target keeps the canonical drafter).
    static ModelGeometry draft_geometry(const MtpFiles& files, const ModelGeometry& g);
    /// A store's ring (set_stores) from the draft geometry `g` alone: one page holds every pool array's rows of
    /// `page_cells` cells (`page_bytes`), at most `pages` are backed, `ahead` cells past a sequence's end are backed too.
    /// `cells`: the slot's context, -1 for the main store (the whole state of `max_cells`); `window`, `max_t` as `load`.
    /// The pool arrays are the drafter's format: the layers' with --kv set now, INT8 for K8V4 and K8V5. 0 page bytes: none.
    struct StoreLayout { uint64_t page_bytes = 0; int64_t pages = 0, page_cells = 0, ahead = 0; };
    static StoreLayout store_layout(const ModelGeometry& g, int64_t max_cells, int64_t cells, int max_t, int64_t window);
    static bool view_stores_possible(int64_t max_cells, int64_t window, int stores);
    /// What store `cells`'s ring maps to back `positions` cells (KvArena::array_bytes, granules of `gran` bytes).
    static uint64_t store_floor_bytes(const ModelGeometry& g, int64_t max_cells, int64_t cells, int max_t, int64_t window, uint64_t gran,
                                      int64_t positions, bool view = false);
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// A new request: the draft head's extra rows are cleared, and the tokens of the prompt that the
    /// draft subset lacks queue for them.
    void begin_request(const int64_t* prompt, int64_t n);
    /// The target's candidates at a window's committed rows (`n` ids, -1 skipped): the ones the subset lacks queue for
    /// context rows, while some stay free for the reply's own picks.
    void note_candidates(const int32_t* ids, int n);
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    /// With one draft a round, its forward also copies the draft row's pre-head hidden (the row that proposed T1)
    /// into the buffer `draft_hidden` reads; set before `prewarm`, so the copy is in the captured graphs.
    void set_capture_hidden(bool on) { capture_h_ = on; }
    /// The captured row, device [n_embd]; null while the capture is off.
    const float* draft_hidden() const { return capture_h_ ? draft_h_ : nullptr; }
    /// Captures every conditional draft graph (each draft-head tier, each window width) now rather than at its first
    /// use. After `bind` and `set_max_drafts`.
    bool prewarm(std::string& err);
    /// The cumulative draft rule's threshold for the next draft() chain (default: the rule's own): the device stops the
    /// chain where the rule fails with it.
    void set_cum_th(float th) { cum_th_ = th; }
    /// At most this many drafts in the next draft() chain (0: as many as the rule keeps), on the device as on the host.
    void set_draft_cap(int n) { draft_cap_ = n; }
    /// The threshold the host waits by: draft() returns after the drafts this rule keeps while the device (a lower
    /// `set_cum_th`) goes on with the chain; `draft_more` collects those.  Negative: the same as set_cum_th's.
    void set_host_th(float th) { host_th_ = th; }
    float host_th() const { return host_th_; }
    /// The cost-aware rule for the next chains in place of the cumulative threshold (nullptr: the threshold again).
    void set_rule(const DraftRule* r) { rule_ = r != nullptr ? *r : DraftRule{}; }
    /// Fire-and-forget rounds (the DMTP round): draft() launches the round and returns before it runs; the caller
    /// orders its work behind done_event().  The host reads nothing (the first draft's id and chance are read on
    /// the device, see draft_tok_dev / draft_prob_dev).
    void set_async(bool on) { async_ = on; }
    /// The first draft's token id on the device (the round's step end leaves it here): fixed location, read by
    /// whoever waits for done_event().
    const int32_t* draft_tok_dev() const { return tok_; }
    /// The first draft's chance on the device (the mapped staging the round's step end writes).
    const float* draft_prob_dev() const { return m_prob_; }
    /// An event behind everything queued on the drafter's stream so far (a window on this card waits for it: the chain's
    /// kernels and a window's co-resident kernels must not share the card's SMs).
    cudaEvent_t done_event();
    /// After draft(): the chain's later drafts (indices from `have`) that have arrived, and how many there are in all.
    /// It never waits: the host may be holding up a window on the same card.
    int draft_more(int have, int32_t* drafts, float* probs);
    uint64_t vram_bytes() const { return vram_; }
    /// The draft layer's K/V state (read-only: the serve state check hashes it)
    const QsaState& kv_state() const { return st_; }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.  With batch stores it is the
    /// main sequence's, and only the blocks the ring does not hold for it come from the host copy.
    void kv_restore(int64_t upto);
    /// The VRAM bind() allocates for a drafter of these files and windows of `max_t` rows (load's) beside a native head
    /// of this form and `n_vocab` rows: the draft logits and the draft head over the draft vocabulary's subset. From the
    /// pack and the flags alone: the start sizes its expert cache beside it, and --gpu-plan counts it.
    static uint64_t bind_bytes(const MtpFiles& files, int64_t n_embd, int max_t, const NativeHead::Form& head, int64_t n_vocab);
    /// The device memory load() takes beyond plan_bytes for the draft geometry `g`, `k` routed experts, a session of
    /// `max_cells` cells, windows of `max_t` rows, load's `window` and set_stores' `stores` count: the K/V state, the
    /// working buffers and, with stores, the rows they stage. From the pack and the flags alone (--gpu-plan counts it).
    static uint64_t working_bytes(const ModelGeometry& g, int64_t k, int64_t max_cells, int max_t, int64_t window, int stores);
    /// What load maps for set_stores' `stores` stores of `cells` cells each and the main sequence's when they are not lazy:
    /// every page of each store's ring (store_layout), in the granules of KvArena::map_granularity. 0 without stores.
    static uint64_t stores_bytes(const ModelGeometry& g, int64_t max_cells, int64_t cells, int stores, int max_t, int64_t window);
    /// The page-locked host memory load's K/V state takes (qsa_state_host_bytes in the drafter's format), as working_bytes.
    static uint64_t host_bytes(const ModelGeometry& g, int64_t max_cells, int max_t, int64_t window, int stores);
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err);

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.  The cells are the main sequence's.
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
    /// As prefill, into sequence `id`'s K/V. Only prompt reads trim groups before `first_needed`.
    bool prefill_store(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, int64_t first_needed = 0);

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, int* n_drafts = nullptr);

    /// Rows on another GPU brought to the drafter's card now (at most `kRelayRows`): `*staged` is what `prefill` then
    /// takes in their place, with no copy from the other card left to do.
    bool stage_rows(const float* R_rows, int n, const float** staged, std::string& err);

    /// `draft` from rows that live elsewhere on the drafter's device: copied into the buffer the graphs read first.
    bool draft_from(const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                    float* probs = nullptr, int* n_drafts = nullptr);

    void set_ple_session(SessionState* s) { ple_ss_ = s; }

    /// BATCH WINDOWS: one draft K/V per sequence.  `n` stores for the slots (set before `load`); the working state
    /// `st_` the graphs address holds one sequence at a time, `use_store` swaps another in (the old one's written
    /// cells go to its store).  Store `n` is the main sequence, so `use_main`
    /// must precede anything that reads or writes it.  The working K/V is whole in VRAM or, with a finite window, a ring
    /// as long as a store's over a host copy that every sequence's appends share.
    /// `cells[i]` (optional) is slot i's context, the main store's the full state's.  With a draft window a store
    /// keeps only its sequence's last cells (the window and a turn's roll-back), as a ring.
    /// `lazy`: a store's ring is backed from its owner's pool as the sequence grows (`store_arena`, which the slot's session
    /// maps and gives back with its cells), instead of whole at load.
    void set_stores(int n, std::vector<int64_t> cells = {}, bool lazy = false) { n_stores_ = n; store_cells_ = std::move(cells); lazy_stores_ = lazy; }
    /// store_floor_bytes of store `id` (a slot's, or main_store()) as load laid it out: 0 for a store it did not make.
    uint64_t store_floor_bytes(int id, uint64_t gran, int64_t positions) const;
    /// The elastic working K/V without stores, sized from the flags before load (0 for a nonelastic ring).
    static uint64_t working_floor_bytes(const ModelGeometry& g, int64_t max_cells, int max_t, int64_t window, uint64_t gran,
                                        int64_t positions);
    /// The corresponding bytes from the loaded state (0 without an elastic working K/V).
    uint64_t working_floor_bytes(uint64_t gran, int64_t positions) const;
    KvArena* store_arena(int id) const { return id >= 0 && (size_t) id < store_arena_.size() ? store_arena_[(size_t) id] : nullptr; }
    int main_store() const { return n_stores_; }
    bool use_store(int id, std::string& err);
    /// Store `id`'s (a slot's) rotary position offset: the rows of the image position table its conversation reads
    /// (range * cells, as Verifier::set_slot_rope_offset); every draft cell's rope position is cell + offset.
    void set_rope_offset(int id, int32_t offset) {
        if ((size_t) id >= rope_off_.size()) rope_off_.resize((size_t) id + 1, 0);
        rope_off_[(size_t) id] = offset;
    }
    bool use_main(std::string& err) { return use_store(n_stores_, err); }
    /// Cells [0, cells) of sequence `from` into sequence `to`.  `held`: `from` may have run past `cells` (another slot
    /// decoding on): only the pages it still keeps are copied, and the copy is refused when they miss the draft window
    /// at `cells` (store_span).
    bool copy_store(int from, int to, int64_t cells, std::string& err, bool held = false);
    /// Host-only check of the source's draft window, including the rows copy_store would flush.
    bool can_copy_store(int from, int64_t cells) const;
    static int64_t prompt_first_needed(int64_t prompt_len, int64_t window) {
        return window > 0 ? std::max<int64_t>(0, prompt_len - window - 64) : 0;
    }
    /// The pages copy_store takes from a sequence that holds its own cells from `low` on (held_from): from `first` up
    /// to the page of `cells`, `keep` pages at most, not below the page of `low`.  `ok` is false when the window of
    /// `window` cells (and the 64 a draft reads past it) before `cells` starts below `low`; with no window (`window`
    /// <= 0) when any cell is not held.
    struct StoreSpan { int64_t first = 0; bool ok = true; };
    static StoreSpan store_span(int64_t cells, int64_t low, int64_t ps, int64_t window, int64_t keep) {
        StoreSpan s;
        s.first = std::max<int64_t>(0, (cells + ps - 1) / ps - keep);
        if (window <= 0) {   // no window: drafts read every cell, so every one below `cells` must be held
            s.ok = low <= 0;
            return s;
        }
        s.ok = prompt_first_needed(cells, window) >= low;
        s.first = std::max(s.first, low / ps);
        return s;
    }
    /// The first cell a sequence holds as its own after a write of cells [lo, hi), when it held them from `low`
    /// before.  A write below `low` makes its cells the sequence's again from `lo`; a buffer of `ring` pages that cannot
    /// hold the sequence's `pages` keeps only the last `ring` pages written, so it never holds a cell below them.  A
    /// rolled-back end does not lower it: the pages the ring gave away stay gone until they are written again.
    static int64_t held_from(int64_t low, int64_t lo, int64_t hi, int64_t ring, int64_t pages, int64_t ps) {
        if (hi <= lo) return low;
        low = std::min(low, lo);
        if (ring > 0 && ring < pages) low = std::max(low, ((hi + ps - 1) / ps - ring) * ps);
        return low;
    }
    /// The first cell an image of a sequence holds as written: the sequence's own, and from a store not in the working
    /// state, not below the store's last `ring` pages up to `n1`
    static int64_t image_held_from(int64_t low, bool from_store, int64_t n1, int64_t ring, int64_t ps) {
        return from_store ? std::max(low, std::max<int64_t>(0, n1 - ring) * ps) : low;
    }
    /// The first cell a sequence restored from an image's cells [0, cells) holds: the image's, or none below `cells`
    /// when the image does not know it
    static int64_t restored_held_from(int64_t held, int64_t cells) { return held >= 0 ? held : cells; }
    /// The main sequence's cells [0, cells) came in from a conversation image whose pages hold its own cells from
    /// `held` on (ConversationKv::held_from).
    void restored_main(int64_t cells, int64_t held);
    /// Cells [0, cells) of sequence `id` as a conversation image of the working state's layout (the pages its store
    /// keeps; the others are the working state's bytes), leaving the working state on the sequence it holds.
    /// The device is idle.
    bool save_store(int id, int64_t cells, ConversationKv& out, std::string& err);
    /// The same image as readers of the K/V where it is (no copy now), for a write a buffer at a time: the pages the
    /// sequence's store keeps, read there with the working state moved off it first, and zeros below them (past the
    /// drafter's window).  `out.shared` when a tail the store has not mapped is read from the working state instead,
    /// which other sequences' windows change.  The drafter stays as this leaves it while `out` is read, apart from other
    /// sequences' windows when it is not shared.
    bool store_source(int id, int64_t cells, ConversationKvSource& out, std::string& err);
    /// Before a conversation snapshot reads `kv_state()` as the main sequence's draft K/V: with KV streaming beside
    /// stores, the main sequence in the working state and its pages from the ring over the host copy the snapshot
    /// reads.  A no-op otherwise.
    bool snapshot_main(std::string& err) {
        if (dead_) { err = kDeadMsg; return false; }
        return n_stores_ == 0 || (use_main(err) && (st_.kv_mode != 2 || ring_to_host(err)));
    }
    /// `draft` for sequence `id` from the window rows `R_rows` (device, row 0 of the sequence's segment).
    /// Copies a verify window's rows (all slots) out of the buffer the draft graphs also use, so each slot's
    /// `draft_seq` / `defer_rows` reads its own rows intact; null on failure.
    const float* keep_rows(const float* R_rows, int rows, std::string& err);
    bool draft_seq(int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                   std::string& err, float* probs, int* n_drafts);
    /// One slot of `draft_slots`: draft_seq's arguments, the drafts it may take (`cap`), its cumulative threshold
    /// (set_cum_th's) and its PLE session.
    struct SlotDraft {
        int id = 0;
        const float* R_rows = nullptr;
        int T = 0;
        const int32_t* tokens = nullptr;
        int64_t p = 0;
        int a = 0;
        int cap = 0;
        float cum_th = -1.0f;
        SessionState* ple = nullptr;
        int32_t* drafts = nullptr;
        float* probs = nullptr;
        int* n_drafts = nullptr;
    };
    /// Whether `draft_slots` takes slots s[0..n): two to kPassSlots distinct slots, each drafting in its own store in
    /// place, the layer on the kernels the pass repeats, and every slot that may chain on the threshold rule within the
    /// chain buffers.  A refusal is counted by its reason.
    bool slots_ok(const SlotDraft* s, int n);
    /// The drafts of slots s[0..n), with the drafts, probabilities, K/V, drafter state and published outputs that
    /// draft_seq gives slot by slot in that order (not its timing, stream scheduling or private scratch): every slot's
    /// first draft from one pass whose weight reads serve up to eight rows, then each further chain step in one pass
    /// over the slots still drafting, a lone slot on its own step graphs.  Each chain runs as far as draft_rows' device
    /// runs it (by the slot's threshold on its chain graph, by the host's on the step graphs) and the slot takes the
    /// drafts draft_rows' host takes (by `set_host_th`'s threshold, up to the device's last).  The outputs are equal
    /// once draft_seq's stream has completed: right after this call `draft_more` can find more of the last slot's chain
    /// than right after draft_seq, whose device may still be running it.  A failure after the slots' host steps (in a
    /// pass, a step, the publication or the check, an exception included) stops the drafter and fails the call, which
    /// ends the engine run (the session's draft error); the drafter's entry points refuse later calls, its raw output
    /// and state accessors do not.
    /// `check` 1: the passes and then draft_seq slot by slot from the same start, compared and counted, the run going
    /// on from draft_seq's; 2: every other checked round on the head's tier 1 (both paths, so the run goes on from the
    /// forced tier); 3-5: a planted fault (a slot's K/V appends left out; a slot's context limit 0; a slot's first chain
    /// step fed another slot's residual, judged on the step's hidden input against the reference step's) that the check
    /// must count; 6: a planted failure after the first chain depth run in a pass, then a check that later calls are
    /// refused.  5 and 6 set every slot's threshold to 0, the host's to the slots' and every cap to the chain's limit on
    /// both paths, so every slot reaches the first chain step; a round where the fault cannot be planted is counted and
    /// said, and a 5 round without the reference's step input or whose control differs is counted as an error, not a
    /// catch.
    bool draft_slots(const SlotDraft* s, int n, std::string& err, int check = 0);
    /// The K/V cells [cell0, cell0 + n) of sequence `id` from window rows, no draft (`prefill` on that sequence).
    bool catch_up(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
    /// The same, later: the rows are kept and their cells are computed by the next `draft_seq` (or `flush`) of the
    /// sequence, in one pass.  The copy runs on the drafter's stream: `idle` before the rows' buffer is reused.
    bool defer_rows(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
    bool flush(int id, std::string& err);
    /// Whether `defer_rows` has its buffers (the drafter keeps K/V stores).
    bool can_defer() const { return !pend_R_.empty(); }
    /// The cell after store `id`'s kept rows (-1: none kept); `drop_rows` forgets them.
    int64_t kept_end(int id) const {
        return id >= 0 && (size_t) id < pend_tok_.size() && !pend_tok_[(size_t) id].empty()
                   ? pend_cell0_[(size_t) id] + (int64_t) pend_tok_[(size_t) id].size() : -1;
    }
    void drop_rows(int id) { if (id >= 0 && (size_t) id < pend_tok_.size()) pend_tok_[(size_t) id].clear(); }
    /// Called once by the next draft() right after its graphs are launched (the host's own work in their shadow).
    void set_launch_hook(std::function<void()> fn) { launch_hook_ = std::move(fn); }

    double ms_draft = 0, ms_prefill = 0;
    int64_t rounds = 0;

    /// the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its tensors, its K/V
    /// state, the first cell a round can still read, its device, and a wait for its own stream.  The caller
    /// reports the cells it wrote with `wrote`.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    const uint16_t* tensor_hc(const char* name) const { return hc(name); }
    bool kv_state_for_store(int id, QsaState*& out, std::string& err);
    void wrote(int64_t lo, int64_t hi) { if (!dead_) note_cells(lo, hi); }
    int64_t prompt_first_needed(int64_t prompt_len) const { return prompt_first_needed(prompt_len, window_); }
    int64_t first_needed() const { return prompt_first_needed(prompt_len_); }
    /// the rows one prefill group takes (prefill_cur splits a call into groups of this many rows)
    int prefill_group() const { return (int) std::min<int64_t>(max_t_, xolotl::kernels::kVerifySegMaxT); }
    int device() const { return device_; }
    bool idle(std::string& err) {
        if (dead_) { err = kDeadMsg; return false; }
        const OnDevice on_device(device_);
        cs_busy_ = false;
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }

private:
    /// reuse_row: the full layer's row 0 from the catch-up's row *row_ (full, T == 1)
    bool record_forward(int T, int step_row0, cudaStream_t cs, std::string& err, bool reuse_row = false);
    void record_hidden(const float* R, int T, uint8_t* xq, cudaStream_t cs);
    void end_branches();
    bool capture_prefill_dev(int T, std::string& err);   ///< without the mapped staging (inputs copied on device)
    /// all_rows: copy every step / position record (the chain's too) and the threshold bits, for a graph without per-step
    /// copies
    bool record_round(int T, bool all_rows, std::string& err);
    bool record_step(int j, bool copy_records, std::string& err);
    bool capture_round(int T, std::string& err);
    bool capture_step(int j, std::string& err);
    cudaGraphExec_t step_exec_[2][kMtpChainMax + 1] = {};   ///< [tier_][chain step]
    /// The round and `steps - 1` chain steps in one graph, step j an IF node on draft j-1's
    /// probability passing the cumulative rule; false (with the per-step path from then on) where it cannot be built
    bool capture_cond(int T, int steps);
    cudaGraphExec_t cond_exec_[2][9] = {};   ///< [tier_]
    int cond_steps_[2][9] = {};
    bool cond_off_ = false;
    int chain_j_ = 0;   ///< record_forward: the chain step being recorded (the diagnostic logits' slot)
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    /// A hyper-connection matrix as its reads take it: the FP8 rows' codes (the 2048-wide shape's hc_fp8 copies, keyed
    /// for hc_fp8), else the bf16 tensor (whose 8-bit copy the reads look up)
    const uint16_t* hc(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    SessionState* ple_ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    std::function<void()> launch_hook_;
    void run_launch_hook() { if (launch_hook_) { auto f = std::move(launch_hook_); launch_hook_ = nullptr; f(); } }
    int max_t_ = 0;
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    int draft_cap_ = 0;   ///< set_draft_cap
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    cudaStream_t cs_ = nullptr;
    bool cs_busy_ = false;   ///< draft_rows returned early while trailing conditional nodes finish on cs_
    cudaEvent_t ev_done_ = nullptr;
    // the branch stream of the round and chain graphs, its fork / join events, its Q8_1 input;
    // par_ while those graphs are recorded, pre_next_ / have_pre_ for the next step's hidden input computed beside the
    // head, fork_open_ while that branch is not joined yet
    cudaStream_t cs2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    uint8_t* xq2_ = nullptr;
    bool par_ = false, pre_next_ = false, have_pre_ = false, fork_open_ = false;
    struct CondTail { unsigned long long h[kMtpChainMax]; int n; };
    const CondTail* ctail_ = nullptr;   ///< the conditional handles the step being recorded ends with
    bool ctail_done_ = false;           ///< that step's end already set them
    bool step_end(int j);
    cudaStream_t cs3_ = nullptr;          ///< the weight prefetch stream of the round and chain graphs
    cudaEvent_t ev_pf_ = nullptr, ev_pfj_ = nullptr;
    bool pf_open_ = false;
    void pf_fork(cudaStream_t from);
    void prefetch_end(cudaStream_t cs);
    void fork(cudaStream_t cs) { cudaEventRecord(ev_fork_, cs); cudaStreamWaitEvent(cs2_, ev_fork_, 0); }
    void join(cudaStream_t cs) { cudaEventRecord(ev_join_, cs2_); cudaStreamWaitEvent(cs, ev_join_, 0); }
    /// the round: the catch-up's K/V append runs on the second stream while the draft row's query projection runs (its
    /// q8_1 row in xqr_); joined before the draft row's attention
    bool kv_defer_ = false, kv_open_ = false;
    uint8_t* xqr_ = nullptr;
    cudaGraphExec_t prefill_dev_exec_[9] = {};
    int32_t* pf_dev_ = nullptr;   ///< a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    cudaGraphExec_t round_exec_[2][9] = {};   ///< [tier_]

    struct Tensor {
        std::string name, kind;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
        const void* dev = nullptr;   ///< set: the tensor lives here instead of in dense_ (an 8-bit or FP8 copy)
    };
    std::vector<Tensor> tensors_;
    static bool parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err);
    static bool is_hc8_matrix(const Tensor& t);
    uint8_t* dense_ = nullptr;
    uint64_t dense_bytes_ = 0;
    uint8_t* experts_ = nullptr;
    int64_t mtp_n_expert_ = 0;   // MTP draft layer's own expert count (may be 512 when grafted onto a 256-expert pruned trunk)
    // RAM-backed MTP experts with a hot VRAM LRU cache on <=16 GiB GPUs (reclaims ~590 MiB VRAM for trunk experts)
    static constexpr int kMtpVramSlots = 64;
    static int vram_slots_for_device(int64_t n_expert);
    uint8_t* experts_host_ = nullptr;
    uint64_t experts_host_dev_ = 0;
    int mtp_vram_slots_ = 0;
    unsigned long long* expert_ptrs_ = nullptr;
    std::vector<unsigned long long> h_eptr_;
    uint32_t *h_ehits_ = nullptr, *m_ehits_ = nullptr;
    std::vector<uint32_t> prev_ehits_;
    std::vector<float> mtp_score_;
    std::vector<int> mtp_slot_of_;
    std::vector<int> mtp_slot_exp_;
    void adapt_experts();
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;
    // per-sequence K/V (set_stores): the stores' pool arrays, the sequence st_ holds, the cells each sequence has
    // written, and the range of st_ not yet saved to its store
    struct KvArr { void* p = nullptr; uint64_t page_bytes = 0; };
    int kv_layout(KvArr* out) const;
    /// A store's pages: `store_ps_` bytes a page, array i at `store_off_[i]` into it (page p of the ring at p % ring); a
    /// store in place (in_place) has array i's pages `view_pb_[i]` apart in its segment of that array's range
    uint8_t* store_at(int id, int i, int64_t page) const {
        if (in_place(id)) return view_base(i) + (uint64_t) (view_at(id) + page) * view_pb_[i];
        return store_arena_[(size_t) id]->array(0) + (uint64_t) page * store_ps_ + store_off_[i];
    }
    uint64_t store_pitch(int id, int i) const { return in_place(id) ? view_pb_[i] : store_ps_; }
    // In place (INT8 K/V whole in VRAM, two or more slots): the working K/V (the first `view_pages_` pages) and each
    // slot's store (`view_pages_` pages from view_at(id)) are pages of one range per array, so the draft graphs read and
    // write a slot's store through st_'s page table (view_tabs_: the working K/V's table, then each store's) instead of a
    // copy into the working K/V. Every code and scale segment starts on an allocation granule. The main store keeps its
    // own range and goes through the working K/V.
    KvArena* view_ranges_ = nullptr;   ///< K/V code and scale ranges, backed by the arenas borrowing their segments
    KvArena* view_work_ = nullptr;     ///< segment 0: the working K/V's, backed whole
    int32_t* view_tabs_ = nullptr;     ///< per segment, st_'s page table holding it
    int32_t* view_live_ = nullptr;     ///< st_'s own page table (a copy of one of view_tabs_)
    int64_t view_pages_ = 0;           ///< pages a segment, whole granules of codes and scales; 0: none in place
    int64_t view_at(int id) const { return (int64_t) (id + 1) * view_pages_; }
    uint64_t view_pb_[4] = {};
    bool view_ = false;                ///< st_'s table holds store cur_ in place; the working K/V holds no sequence
    uint64_t view_count_[4] = {};      ///< draft_seq calls: in place; through the working K/V holding the sequence, the
                                       ///< store lacking cells the round reads, or its pages not backed for its writes
    uint8_t* view_base(int i) const { return view_ranges_->array((size_t) i); }
    bool in_place(int id) const { return view_pages_ > 0 && id >= 0 && id < n_stores_; }
    /// the working K/V holds sequence `id` (its bytes there are the sequence's latest)
    bool work_holds(int id) const { return !view_ && id == cur_; }
    /// store `id` holds every cell below `lo`
    bool view_holds(int id, int64_t lo) const;
    /// ... and has cells [lo, hi) backed: reads below `hi` and writes in [lo, hi) can go to it in place
    bool view_ok(int id, int64_t lo, int64_t hi) const;
    /// st_'s table to store `id` in place, its working pages put back first
    bool enter_view(int id, std::string& err);
    /// the working K/V's written pages back to the sequence it holds
    bool spill();
    std::vector<KvArena*> store_arena_;
    /// the pages a store has backed now (a lazy store's range maps with its slot's cells); every page when all are
    int64_t store_mapped(int id) const;
    uint64_t store_ps_ = 0, store_off_[4] = {};
    bool lazy_stores_ = false;
    int n_stores_ = 0, cur_ = 0;
    std::vector<int32_t> rope_off_;   ///< per store: the rotary position offset (set_rope_offset)
    int32_t rope_off() const { return (size_t) cur_ < rope_off_.size() ? rope_off_[(size_t) cur_] : 0; }
    std::vector<int64_t> store_hi_;
    std::vector<int64_t> store_cells_;   ///< set_stores: the slots' contexts
    std::vector<int64_t> store_pages_;   ///< pages each sequence can reach (the main store: all of st_'s)
    std::vector<int64_t> store_ring_;    ///< pages each store's buffer keeps: the sequence's last ones, page p at p % ring
    std::vector<int64_t> store_lo_;      ///< per sequence: the first cell its pages hold as written (held_from)
    /// cells below a sequence's end that a turn may roll back to and still find its draft window in the store
    static constexpr int64_t kStoreRollback = 16384;
    /// pages [a, b) of one sequence's K/V into another's; `*_work`: that side is the working state (all pages in place,
    /// or its ring)
    bool copy_pages(int to, bool to_work, int from, bool from_work, int64_t a, int64_t b, const KvArr* lay, int na);
    /// KV streaming beside stores: the ring's pages of the sequence it holds, as far as its store keeps them, over the
    /// host copy (which every sequence appends to), so a conversation image read from that copy has the sequence's
    /// own window.  Waits for the drafter's stream; a no-op without a ring or stores.
    bool ring_to_host(std::string& err);
    int64_t dirty_lo_ = 0, dirty_hi_ = 0;   // empty when hi <= lo
    float* rkeep_ = nullptr;    ///< a batch window's rows (kVerifyMaxT), kept while its slots draft one after another
    float* rstage_ = nullptr;   ///< draft_seq's copy of the rows
    // the window rows live on another GPU than the drafter (a layer split's last stage): `relay_src_` is where
    // they are, `own_R_` takes the rows a round reads and `relay_` the blocks of a prompt's rows
    const float* relay_src_ = nullptr;
    float* own_R_ = nullptr;
    float* relay_ = nullptr;
    static constexpr int kRelayRows = 256;
    bool draft_rows(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs,
                    int* n_drafts);   ///< `draft` with the rows already in the window buffer
    static constexpr int kPendRows = 32;
    std::vector<float*> pend_R_;                  ///< per sequence: the deferred rows
    std::vector<std::vector<int32_t>> pend_tok_;  ///< their next tokens
    std::vector<int64_t> pend_cell0_;              ///< the first one's cell
    /// Cells [lo, hi) of the current sequence changed in the working state; `wrote` false: they only go back to its
    /// store, nothing new was written there
    void note_cells(int64_t lo, int64_t hi, bool wrote = true);
    bool prefill_cur(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                     std::string& err, int64_t first_needed = 0);

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float cum_th_ = -1.0f;   // < 0: the rule's own threshold
    float host_th_ = -1.0f;  // < 0: cum_th_
    DraftRule rule_{};       // on: the chain's rule (set_rule)
    bool async_ = false;     ///< set_async: the round goes out without a host wait (the DMTP round)
    int chain_steps_ = 0;    ///< the steps the last draft() launched (its graph's)
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    float* diag_ = nullptr;                         ///< spec_log: the draft head's logits per chain step (pinned)
    int64_t diag_stride_ = 0;
    std::vector<int32_t> diag_map_;                 ///< spec_log: the draft head's row -> token id
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), or the whole head.  A Q6_K head
    // reads its rows from the main head through dvocab_ (rows_mapped_); other formats keep a copy in dhead_.
    uint8_t* dhead_ = nullptr;
    // --exp mtp_q4head: the draft head scored from a Q4_0 copy (NInfer's optimized proposal head): 1 the subset's
    // rows (dhead_ requantized, context rows as they fill), 2 the whole vocabulary (no subset)
    int q4_mode_ = -1;   // read at the first bind_bytes or bind
    uint8_t* q4_ = nullptr;
    int q4_mode() const;
    // mtp_q4head=3: the whole vocabulary's argmax and its probability through the head's 2-bit screen (q80_screen.hpp),
    // the near-best rows rescored from the main head's Q8_0 rows
    void* screen_ = nullptr;
    void* screen_scr_ = nullptr;
    bool rows_mapped_ = false;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    // the subset's leading base rows (n_tier1_) serve the argmax drafts unless the text just held a
    // token of the added rows; tier_ 0 = base rows only, 1 = every row (the graphs are captured per tier)
    int64_t n_tier1_ = 0;
    int tier_ = 1;
    int tier2_recent_ = 0;
    std::vector<uint8_t> tier2_;   ///< token id -> 1 when only the added rows hold it
    // context rows: n_xcap_ spare rows after the base rows, filled per request with the head rows of
    // tokens the subset lacks that the prompt or the text so far holds; an unused row has id -1 (never drafted)
    int64_t n_xcap_ = 0, xbase_ = 0, n_xused_ = 0;
    std::vector<uint8_t> in_sub_;   ///< token id -> 1 when the subset holds it or a context row does
    std::vector<int32_t> xpend_;    ///< tokens waiting for a context row
    std::vector<int32_t> xlist_;    ///< the tokens of the used context rows
    int32_t* dxids_ = nullptr;      ///< staging for a fill (n_xcap_ ids)
    void ctx_note(int64_t t);
    void ctx_flush(cudaStream_t cs);
    void* top_scratch_ = nullptr;   ///< the head's fused argmax partials
    uint8_t* proxy_ = nullptr;      ///< a 2-bit copy of the draft head's leading rows (n_tier1_), for the two-stage argmax
    void* proxy_scratch_ = nullptr;
    unsigned long long* gstamp_ = nullptr;   ///< --profile: the round's first and the draft's last GPU time
    FileRange draft_vocab_;   ///< the draft head's token subset, when the files have one
    int64_t window_ = 0;        // attention over the last window_ cells (0 = every cell)
    int64_t prompt_len_ = 0;
    float* probs_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    float* draft_h_ = nullptr;   ///< set_capture_hidden: the draft row's pre-head hidden, one row
    bool capture_h_ = false;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;

    // draft_slots: a pass takes up to kPassSlots slots and kPassRows of their window rows; its own row buffers (the
    // layer's scratch and the experts' per-pass buffers are the drafter's, reused in turn)
    static constexpr int kPassSlots = 32, kPassRows = 64;
    struct PassBufs {
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *out = nullptr;
        float *Rin = nullptr, *R = nullptr, *emb = nullptr, *en = nullptr, *e2 = nullptr, *hn = nullptr, *h2 = nullptr;
        float *mixed = nullptr, *inj = nullptr, *lo = nullptr, *rs = nullptr, *kcur = nullptr, *vcur = nullptr;
        uint8_t* xq = nullptr;   ///< q8_1 columns of the widest input
        // the draft rows, one a slot
        float *inj2 = nullptr, *mixedf = nullptr, *qfull = nullptr, *qcur = nullptr;
        float *attn = nullptr, *attn32 = nullptr, *bo = nullptr, *shared = nullptr, *y = nullptr, *sample = nullptr;
        float *hs = nullptr, *prob = nullptr;
        uint8_t* xqf = nullptr;
        float* carry = nullptr;   ///< per slot of the round: its last row's final residual, the next chain step's input
    };
    void* pass_arena_ = nullptr;
    PassBufs pb_;
    int32_t* neg_ids_ = nullptr;   ///< kDraftCtxRows ids -1: the context rows filled after a slot's turn, unseen by it
    int32_t* h_pout_ = nullptr;    ///< pinned: a pass's drafts, then their probabilities
    bool pass_alloc(std::string& err);
    uint64_t carve_pass_buffers(uint8_t* base, const ModelGeometry& g);
    /// The drafter state a round of draft_seq calls advances (with what it stands for on the device: the context rows'
    /// ids, st_'s page table), taken before draft_slots and put back when it fails or when the check reruns the round.
    struct RoundState {
        bool view = false;
        int cur = 0, tier = 0, tier2_recent = 0;
        int64_t dirty_lo = 0, dirty_hi = 0, n_xused = 0, rounds = 0;
        std::vector<int64_t> store_hi, store_lo, pend_cell0;
        std::vector<std::vector<int32_t>> pend_tok;
        std::vector<int32_t> xlist, xpend;
        uint64_t view_count[4] = {};
        double ms_draft = 0, ms_prefill = 0;
    };
    void round_take(RoundState& r) const;
    /// false: a device step of the put-back failed (the host state is put back regardless)
    bool round_put(const RoundState& r);
    /// a slot pass failed after its host steps: an error line, the drafter stopped; returns false
    bool die(const std::string& err);
    bool dead_ = false;   ///< a slot pass failed: no MTP store is read or written again
    static constexpr const char* kDeadMsg = "mtp: the drafter stopped after a failed slot pass";
    static bool round_same(const RoundState& a, const RoundState& b);
    /// draft_slots' host steps, first-draft passes and chain passes: each slot's context limit and tier to lim[i],
    /// tier[i], its drafts and probabilities to outs[i * kMtpChainMax + j], probs[...], the count its device makes to
    /// nd[i] and the count its host takes to nh[i] (draft_rows' host may stop the chain before its graph does).
    /// `fault` (check only): 3 slot 0's K/V appends left out, 4 its context limit 0, 5 its first chain step's input
    /// residual another slot's, 6 a failure after the first chain depth.  `shadow`: the check's run, which leaves the
    /// launch hook to the reference.
    bool slots_run(const SlotDraft* s, int n, int32_t* outs, float* probs, int* nd, int* nh, int64_t* lim, int* tier,
                   std::string& err, int fault, bool shadow);
    /// slot s[i]'s chain from step j on its captured step graphs, the drafter set up as its own chain leaves it after
    /// step j - 1 (the hidden input from its carried residual, its last draft, its store, its tier, the context rows it
    /// sees), going on by the host's threshold (`by_host`) or the slot's; its drafts and probabilities from index j
    /// into dr, pr, its count to nd
    bool chain_on_steps(const SlotDraft& d, int i, int j, int cap, int tier, int64_t lim, bool by_host, int32_t* dr,
                        float* pr, int& nd, std::string& err);
    /// whether the passes reproduce the chains of slots s[0..n): the threshold rule, each cap within the chain buffers
    bool chains_ok(const SlotDraft* s, int n) const;
    /// the check's after-failure line: whether a later draft, store use, store copy and prefill of slot d are refused
    void refusal_line(const SlotDraft& d);
    /// whether draft j of a chain with probabilities pr[0..j] stays, by the host's threshold (`host`) or the device's
    /// (the slot's cum_th)
    bool keep_draft(const float* pr, int j, float cum_th, bool host) const;
    /// draft_seq per slot, with each slot's threshold, cap and PLE session set as the session's loop sets them; with
    /// `made`, each slot's device chain is waited for and the drafts it made counted to made[i]; with `host_mode`, slot
    /// i drafts on the per-step graphs when host_mode[i] (cond_off_ set) and on the chain graph otherwise
    bool slots_one_by_one(const SlotDraft* s, int n, int64_t* lim, int* tier, int* made, const uint8_t* host_mode,
                          std::string& err);
    /// The last slot's outputs where a reader of the drafter finds them, its device's nd[n - 1] drafts (the device
    /// copies first, nothing else unless they land), then each slot's nh[i] drafts and PLE rows (none when `shadow`).
    bool slots_publish(const SlotDraft* s, int n, const int32_t* outs, const float* probs, const int* nd, const int* nh,
                       std::string& err, bool shadow);
    /// the pass over s[0..n): slot i's head row sees the first lim[i] context rows and tier[i]'s rows; its draft and
    /// probability to out[i], prob[i]; its draft row's final residual to pb_.carry row orig[i]
    bool slot_pass(const SlotDraft* s, int n, const int* orig, const int64_t* lim, const int* tier, int32_t* out,
                   float* prob, std::string& err, int fault);
    bool slot_check(const SlotDraft* s, int n, std::string& err, int mode);
    void slot_check_line() const;
    /// rounds in one pass, drafts; rounds slot by slot: the layer's paths, a slot's route, a chain the passes do not
    /// take (the cost rule, a host threshold not the device's, a cap past the chain buffers), more slots than a pass
    /// takes
    uint64_t pass_count_[6] = {};
    /// rounds in passes where a slot's host took fewer drafts than its device made; the drafts not taken
    uint64_t pass_host_[2] = {};
    /// chain passes by slots in them: 2, 3-4, 5-8, 9+; then chains finished on the step graphs
    uint64_t chain_count_[5] = {};
    int pass_slots_ = kPassSlots;    ///< slots a pass takes (the check varies it)
    /// the last slots_run: chain passes, chains on the step graphs, depths of more than one pass, a chain on the step
    /// graphs of a slot before the last
    int run_shape_[4] = {};
    bool fault_planted_ = false;     ///< the last slots_run planted its fault
    bool planted_failure_ = false;   ///< the last slot_check failed by its planted failure (fault 6), not otherwise
    /// the check's fault 5: slot 0's own step-input projection, the one its batched step consumed, the reference
    /// step's (read by draft_rows for store probe_id_ when probe_id_ >= 0; probe_ok_ once read)
    std::vector<float> probe_own_, probe_used_, probe_ref_;
    int probe_id_ = -1;
    bool probe_ok_ = false;
    /// checked rounds whose fault was not planted; fault 5 rounds without the reference's step input or whose control
    /// differs
    uint64_t check_fault_[2] = {};
    int check_mode_ = 0;   ///< the last slot_check's mode
    uint64_t check_short_ = 0;   ///< checked rounds where a slot's reference host took fewer drafts than its device made
    uint64_t check_nochain_ = 0;   ///< reference chains whose device made no draft (a check error)
    std::vector<uint8_t> run_host_;   ///< the last slots_run: per slot, its chain on the per-step graphs (the host's rule)
    /// checked rounds, slot drafts; differing: drafts, probabilities, K/V cells, drafter state, published outputs; rounds
    /// with a chain; planted faults, the ones caught
    uint64_t check_count_[10] = {};
    /// checked rounds with: chain passes, a chain on the step graphs, a depth in several passes, a chain on the step
    /// graphs of a slot before the last
    uint64_t check_shape_[4] = {};
    double ms_put_back_ = 0;         ///< draft and prefill time of rounds put back
    uint64_t check_rows_[4] = {};    ///< checked rounds by window rows: 1-4, 5-16, 17-31, 32+
    uint64_t check_tier_[2] = {};    ///< checked slot drafts by tier
    // the K/V state's ring for these windows (-1: whole), the buffers' widths, and their carve over `base` (null: counted)
    static int64_t state_ring(const ModelGeometry& g, int64_t max_cells, int max_t, int64_t window, int stores);
    void size_buffers(const ModelGeometry& g, int64_t max_cells, int64_t window);
    uint64_t carve_buffers(uint8_t* base, const ModelGeometry& g, uint64_t T, uint64_t K);
};

}  // namespace xolotl::core
