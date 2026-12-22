// include/xolotl/core/peer_experts.hpp - multi-GPU: a second expert tier on another GPU.
//
// The primary GPU (device 0) keeps everything it had: the dense weights, the KV cache, the MTP layer, its own
// adaptive expert tier and the captured verify graph.  This class adds an expert tier on a SECOND card.  From
// the verify graph's point of view nothing changes: for each layer the pool thread decides which routed experts
// the primary computes (its VRAM tier, the PCIe share), and every remaining expert is a "CPU row" the graph reads
// from mapped host memory after the pool raises its flag.  The peer takes the rows whose experts it holds: the
// pool thread launches them on the peer right after publishing the primary's plan, the CPU computes the rest at
// the same time, and the peer's rows are written into the same mapped rows before the pool returns.
//
// The peer computes with the SAME kernels as the primary's hit path, from the same activation values, so an expert gives
// bit-identical rows on either card: a layer of NVFP4 or MXFP8 experts at a width moe::tile_layout_ok names runs the
// tensor-core tiles on 16-bit activations (moe_ffn.hpp), any other layer q8_1 activations + native_expert_grouped.
//
// The tier follows the conversation like the primary's: `adapt` swaps the most-routed experts that neither card
// holds into the peer's least-used slots (per layer, so a slot keeps its layer's blob size).
#pragma once

#include "xolotl/core/expert_cache.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/core/expert_source.hpp"
#include "xolotl/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xolotl::core {

class LoadPlan;

/// multi-GPU: set once at startup when a peer device is configured (--peer-device N).  The mapped host buffers
/// the peer card writes into are then allocated with cudaHostAllocPortable; without a peer the flag stays off.
void set_peer_portable(bool on);
bool peer_portable();

class PeerExperts {
public:
    PeerExperts() = default;
    ~PeerExperts();
    PeerExperts(const PeerExperts&) = delete;
    PeerExperts& operator=(const PeerExperts&) = delete;

    /// Opens the tier on `device` with the first pairs of `ranked` that `primary` does not hold, as many as fit in the
    /// card's free memory minus `reserve_mib` (`max_slots` > 0 caps the count); their copies are queued in `reads`.
    bool open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
              ExpertSource& src, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, int reserve_mib,
              int64_t max_slots, LoadPlan& reads, std::string& err);
    /// `open` in two steps, for several peers sharing out one ranking: `prepare` takes the card's buffers (no slots),
    /// `fill` sizes the slots for exactly `pick` and queues those experts' copies in `reads`.
    bool prepare(int device, ExpertSource& src, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, std::string& err);
    bool fill(const std::vector<std::pair<int32_t, int32_t>>& pick, LoadPlan& reads, std::string& err);
    /// Once the queued copies have landed: the first slot read back and compared with its expert's bytes.
    bool verify_fill(std::string& err);
    /// A tier whose owner keeps the experts' places and fills the slots itself: no expert source, no adaptation.
    /// `rows`: the pinned, portable, mapped host rows a share lands in; a share's activations are pinned, portable
    /// and mapped too. A null `rows`: the card writes into the `out` of each launch, never into an armed share's rows.
    bool open_plain(int device, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, float* rows, std::string& err);
    /// The device bytes free for expert slots.
    uint64_t room() const;
    /// Slots of the given sizes; `admit` says which expert each holds and the loader writes it at `slot_ptr`.
    bool open_slots(const std::vector<int64_t>& slot_bytes, std::string& err);
    void admit(int64_t layer, int64_t expert, int32_t slot) { res_[(size_t) (layer * n_expert_ + expert)] = slot; }
    uint8_t* slot_ptr(int32_t slot) { return cache_.device_slot(slot); }
    /// Queues, in this order, a copy of a slot's blob into `out` and of `in` into the slot (both pinned, portable host
    /// memory); `read_wait` waits for those queued.
    void exchange_slot(int32_t slot, uint8_t* out, const uint8_t* in, uint64_t bytes);
    /// One piece of an exchange, queued on the same stream: bytes [off, off + n) of the slot out to `out + off`, or of
    /// `in + off` into the slot.
    void slot_out(int32_t slot, uint8_t* out, uint64_t off, uint64_t n);
    void slot_in(int32_t slot, const uint8_t* in, uint64_t off, uint64_t n);
    /// The copies queued from now on start after `ev` (an event of any card).
    void copies_after(cudaEvent_t ev);
    bool read_wait(std::string& err);
    /// A mark behind the pieces queued so far; `read_until` waits until they landed.
    int64_t mark_in();
    bool read_until(int64_t mark, std::string& err);
    /// open_plain: a share queued on the card before its plan is known, so it starts when the plan does, not a launch
    /// later.  `arm` queues a wait for a word in mapped memory and behind it the quantize of the pinned activations `x`
    /// [n_tok][n_embd] with the plan's copy to the card, the grouped kernels (`L`) over at most n_tok * k entries,
    /// `grid_groups` of them side by side, and the scatter of the rows into open_plain's rows, each reading the plan's
    /// counts on the card.  `raise` writes the plan, entry t * k + j computing ids[t * k + j] of `layer` over row t
    /// where kind says so (kind null: nothing to do), then the word.  An armed share is raised before the card is
    /// waited for (finish, close).
    bool arm(const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups,
             std::string& err);
    bool preload_kernels(std::string& err);  // load launch() kernels on this device while no window runs
    bool raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err);
    /// open_plain: `n` scratch slots of `bytes` each, for experts the card computes for one share without holding them.
    bool open_scratch(int n, uint64_t bytes, std::string& err);
    /// Scratch slots still free for the armed share (all of them again once the next one is armed).
    int scratch_free() const { return (int) scratch_.size() - scratch_used_; }
    /// Wait for the previous share before submitting peer copies.
    bool prepare_for_copy_pump(std::string& err);
    /// Whether a share is armed and not raised yet.
    bool armed() const { return armed_; }
    /// Whether the armed share holds `expert` in a scratch slot (fetch).
    bool fetched(int64_t expert) const;
    /// Non-blocking check whether the armed share's peer PCIe fetch copies are still in flight.
    bool fetch_busy() const;
    /// Copies `bytes` at `src` (pinned host memory) into a free scratch slot for `expert`, over this card's own link on a
    /// stream of its own; null if full or submission failed, leaving the expert on CPU and scratch unchanged.
    /// The armed share's next `raise` plans the expert's entries
    /// where kind is 3, and `run_fetched` queues them behind the copies.
    const uint8_t* fetch(int64_t expert, const uint8_t* src, uint64_t bytes);
    /// Whether `bytes` still fit flat-packed into the scratch buffer (256B-aligned) with a free metadata slot.
    bool scratch_fits(uint64_t bytes) const;
    /// Queues the entries the last `raise` planned in scratch slots behind their copies and the share: the grouped kernels
    /// over the share's activations, the scatter into open_plain's rows.  `finish` waits for them too.
    bool run_fetched(std::string& err);
    /// A slot's bytes for an expert of `layer`.
    static uint64_t slot_bytes(int64_t layer);
    void close();
    /// The device bytes `open` allocates besides the expert slots (buffers and kernel scratch), taken before the
    /// slots are sized from what is left.
    static uint64_t device_overhead_bytes(int64_t n_embd, int64_t n_ff);
    /// The least scratch a tier opens with, for a model whose experts need more than the native kernels (before any open).
    static void set_min_scratch(size_t bytes);
    /// The most entries (rows x routed experts) a launch takes, for a model whose wide windows use the tier (before any open); never less than the default.
    static void set_capacity(int64_t entries);
    static int64_t capacity();
    bool valid() const { return device_ >= 0; }
    int device() const { return device_; }

    /// Whether the peer holds (layer, expert) right now.
    bool has(int64_t layer, int64_t expert) const { return res_[(size_t) (layer * n_expert_ + expert)] >= 0; }

    /// The device address of (layer, expert)'s blob on the peer, or null when it is not resident.
    const uint8_t* slot_ptr(int64_t layer, int64_t expert) {
        const int32_t sl = res_[(size_t) (layer * n_expert_ + expert)];
        return sl >= 0 ? cache_.device_slot(sl) : nullptr;
    }
    /// DEC_MOE: the residency table ([n_layers * n_expert] slot or -1) and a slot's device address.
    const std::vector<int32_t>& residency() const { return res_; }
    const uint8_t* slot_address(int32_t slot) { return cache_.device_slot(slot); }
    /// The tier's slots: a prompt-time stage on this card reads its experts there and lends the last ones.
    const ExpertCache& cache() const { return cache_; }

    /// A prompt-time stage on this card takes slots `first` and up for one prompt: their experts stop being resident,
    /// and `lent` gets each one's residency index and slot.  No swap may be in flight (apply_pending first).
    bool lend(int32_t first, std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err);
    /// Queues the copies that put the lent slots' experts back, from the expert source, on the refill stream.
    bool give_back(const std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err);
    /// Waits for `give_back`'s copies and makes the experts resident again; `lent` is cleared.
    bool give_back_wait(std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err);
    /// Between requests: every expert leaves its slot (the RAM copy keeps it) and the slots' VRAM goes back to the
    /// driver; `wake` maps it again and copies each expert back into the slot it left.  Not with an exclusive tier (no
    /// RAM copy to come back from).
    bool sleep(std::string& err);
    /// `wake` queues the copies; `wake_wait` waits for them and makes the experts resident again.  With `ready` (the
    /// RAM copy being registered again) the copies run in source address order on a thread of their own, each once
    /// `ready(src, bytes)` says its source is registered, while the caller refills the main card's cache.
    bool wake(std::string& err, std::function<bool(const void*, uint64_t)> ready = nullptr);
    bool wake_wait(std::string& err);
    bool asleep() const { return !asleep_.empty(); }

    /// Sets per-expert STQ/EXL3 v8 types for `layer` (empty vectors for a uniform STQ/EXL3 layer) and grows
    /// the peer scratch buffer for EXL3/STQ grouped dispatch if needed (before `room()` is queried).
    bool set_stq_layer(int64_t layer, std::vector<int> gu_types, std::vector<int> d_types, std::string& err);

    /// Starts the peer's share of one layer: the entries i with kind[i] == 2 (x: n_tok rows of n_embd floats).
    /// multi-GPU: with `out` (pinned, portable host rows) the peer writes its rows straight into
    /// out[entry] with a scatter kernel (no D2H copy + host memcpy in finish).
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                std::string& err, float* out = nullptr);
    /// `launch` for a model that states its own layout: the entries i with kind[i] == 2 of `layer`, whose blobs the layout describes.
    bool launch_layout(int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids, int64_t n_tok,
                       int64_t k, const int32_t* kind, std::string& err, float* out);
    /// Waits for the launched share and writes its rows into `out` (row i = entry i, n_embd floats).
    bool finish(float* out, std::string& err);

    /// Adaptive tier: swap up to `max_swaps` experts routed at least twice that neither the primary (`res0`, slot
    /// or -1) nor the peer holds into the peer's least-used slots.  Copies run on the peer's refill stream; a
    /// swapped-in expert becomes resident at `apply_pending`.  Call only between verify windows.
    bool adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err);
    void apply_pending(bool wait);
    /// The first half of `apply_pending`: once the evictions' copies landed, queue the incoming experts' copies and
    /// return without waiting for them (`apply_pending` then lands them).  False when `wait` is off and they are not done.
    bool issue_pending(bool wait);
    bool has_pending() const { return !pending_.empty() || !evicting_.empty(); }
    /// The residency indices (layer * n_expert + expert) of the experts the peer is taking in: the last round's picks
    /// and any refill still landing.
    std::vector<size_t> incoming() const;
    /// --peer-exclusive, once the RAM copy is built: the peer's experts have no RAM place.  Swaps then keep every
    /// expert somewhere: an evicted one goes to a free RAM place before its slot is reused, and a RAM place is freed
    /// once its expert is resident on the peer.  Nothing is read from the file for them.
    void set_exclusive(FileExpertSource* fsrc) { fsrc_ = fsrc; }
    bool exclusive() const { return fsrc_ != nullptr; }
    /// Keeps (layer, expert) in its slot (adapt does not evict it) until `reassign` takes the slot: its bytes are
    /// being copied out.
    void hold(int64_t layer, int64_t expert) { hold_[(size_t) (layer * n_expert_ + expert)] = 1; }
    void unhold(int64_t layer, int64_t expert) { hold_[(size_t) (layer * n_expert_ + expert)] = 0; }
    /// Copies (layer, expert)'s bytes from the peer's slot into `dst` on device 0 (queued on `stream`).
    bool copy_to(int64_t layer, int64_t expert, uint8_t* dst, cudaStream_t stream, std::string& err);
    /// PEER_PROMOTE: `in` of `layer` moved to the primary, which gave up `out` of `lout` (`blob`: its bytes in host
    /// memory, a blob of the same size).  The slot `in` held takes `out`, resident at `apply_pending`.  Call only
    /// between verify windows.
    bool reassign(int64_t layer, int32_t in, int64_t lout, int32_t out, const uint8_t* blob, std::string& err);
    /// Between requests: each (slot, residency index) of `want` holds that expert afterwards, copied from the expert
    /// source; the slots it does not name keep theirs.  Lands any swap in flight first.  `moved` gets the slots
    /// rewritten.  Not with an exclusive tier.
    bool place(const std::vector<std::pair<int32_t, int32_t>>& want, int64_t& moved, std::string& err);

    int64_t resident() const { return resident_; }
    /// the last launch writes its rows into the host rows itself (the caller must not touch them)
    bool launched_direct() const { return launched_direct_; }
    double gib() const { return cache_.gib(); }
    int64_t entries() const { return entries_; }      ///< routed entries the peer computed
    int64_t experts() const { return experts_; }      ///< distinct (layer, expert) the peer computed
    int64_t swaps() const { return swaps_; }
    struct RefillSkips {
        uint64_t no_source_mapping = 0;
        uint64_t source_in_flight = 0;
        uint64_t destination_mapped = 0;
        uint64_t missing_host_copy = 0;
        uint64_t destination_in_flight = 0;
    };
    struct SlotStats {
        size_t allocated = 0;
        size_t mapped = 0;
        size_t in_flight = 0;   ///< includes evictions whose source is still mapped
        size_t loaned = 0;      ///< until the borrowed slots have been refilled and remapped
        int64_t unaccounted = 0;
        RefillSkips skipped_refills;
    };
    /// Read on the tier's owning thread, outside the decode loop.
    SlotStats slot_stats() const;
    double ms_wait = 0;                               ///< host time spent in finish() waiting for the peer

private:
    int device_ = -1;
    int64_t n_layers_ = 0, n_expert_ = 0;
    ExpertCache cache_;
    ExpertSource* src_ = nullptr;
    std::vector<int32_t> res_;                        ///< [n_layers * n_expert] -> peer slot or -1
    size_t loaned_ = 0;
    RefillSkips refill_skips_;
    std::vector<std::pair<int32_t, int32_t>> pending_;   ///< (residency index, slot) once the copies land
    FileExpertSource* fsrc_ = nullptr;                ///< set with --peer-exclusive
    std::vector<std::pair<int32_t, int32_t>> asleep_; ///< (residency index, slot) that `sleep` took out
    std::thread wake_thread_;                          ///< `wake` with `ready`: its copies
    bool wake_failed_ = false;
    std::vector<uint8_t> hold_;                       ///< [n_layers * n_expert]: not to be evicted
    /// `off` is the RAM place the victim is copied to, or `kHasPlace` when the victim already has one
    static constexpr uint64_t kHasPlace = ~0ull;
    struct Evict { int32_t layer, in, out, slot; uint64_t off; };
    std::vector<Evict> evicting_;                     ///< exclusive swaps whose victim is still being copied to RAM
    cudaEvent_t evict_ev_ = nullptr;
    int64_t resident_ = 0, entries_ = 0, experts_ = 0, swaps_ = 0;
    std::pair<int32_t, int32_t> first_{0, 0};   ///< the fill's first pair, which verify_fill checks
    cudaStream_t stream_ = nullptr, refill_ = nullptr;
    cudaEvent_t refill_ev_ = nullptr;
    std::vector<cudaEvent_t> marks_;                  ///< open_plain: mark_in's marks, reused in turn
    int64_t marks_made_ = 0;
    float* h_x_ = nullptr;   float* d_x_ = nullptr;   // n_tok x n_embd
    float* h_out_ = nullptr; float* d_out_ = nullptr; // compact rows
    void* h_meta_ = nullptr; void* d_meta_ = nullptr; // groups: ptr | start | dst | tok | count
    uint8_t* d_q8_ = nullptr;                         ///< activation rows: q8_1 blocks, or the tiles' f16 / bf16 rows
    void* d_scratch_ = nullptr;
    size_t d_scratch_bytes_ = 0;
    std::vector<int32_t> row_of_;                     ///< compact row -> original entry
    int64_t launched_rows_ = 0;
    bool launched_direct_ = false;
    int64_t n_embd_ = 0;                              ///< activation width of the launched shares
    int64_t n_ff_ = 0;                                ///< expert intermediate width of the launched shares
    float* rows_map_ = nullptr;                       ///< open_plain's rows as this card addresses them
    void* meta_map_ = nullptr;                        ///< open_plain: the plan staging as this card addresses it
    const float* x_host_ = nullptr;                   ///< open_plain: the last activations armed, and as this card
    const float* x_map_ = nullptr;                    ///< addresses them
    uint32_t* go_ = nullptr;                          ///< open_plain: the word an armed share waits for (mapped)
    uint32_t* go_map_ = nullptr;                      ///< ... as this card addresses it
    uint32_t go_seq_ = 0;                             ///< the value the last share was armed with
    bool armed_ = false;                              ///< a share waits for its plan
    bool armed_stq_ = false;                          ///< the armed share runs the STQ/EXL3 v8 float-activation path
    int64_t armed_layer_ = 0;                         ///< the layer passed to the last raise (for run_fetched)
    bool queued_ = false;                             ///< a share was armed since the stream was last seen idle
    int64_t armed_tok_ = 0, armed_k_ = 0;
    kernels::NativeExpertLayout armed_L_{};           ///< the armed share's kernels, which its fetched entries run too
    std::vector<int32_t> plan_experts_;               ///< [group] expert id for h_meta_
    std::vector<int32_t> fplan_experts_;              ///< [group] expert id for h_fplan_
    std::vector<std::vector<int>> stq_gu_types_;      ///< [layer][expert] per-expert STQ gate/up type (empty = uniform)
    std::vector<std::vector<int>> stq_d_types_;       ///< [layer][expert] per-expert STQ down type (empty = uniform)
    std::vector<uint8_t> stq_layer_;                  ///< [layer] 1 if `layer` runs EXL3/STQ dispatch
    bool has_stq_layers_ = false;
    bool is_stq_layer(int64_t layer) const {
        return layer >= 0 && (size_t) layer < stq_layer_.size() && stq_layer_[(size_t) layer] != 0;
    }
    bool ensure_stq_scratch(std::string& err);
    /// launch_layout's share of a gateless layer that mixes MXFP4 and EXL3 experts: the plan's MXFP4 groups first, then the
    /// EXL3 ones, a grouped call each, the rows into `out` (mapped host rows).
    bool launch_gateless(int64_t layer, const kernels::NativeExpertLayout& L, int groups, int rows, int64_t n_tok, float* out,
                         std::string& err);
    std::vector<kernels::Exl3ExpertDesc*> gateless_descs_;   ///< [layer] the EXL3 experts' descriptors on this card
    bool launch_stq_v8(int64_t layer, void* h_meta, const void* meta_map, void* d_meta,
                       const std::vector<int32_t>& experts, int groups, int rows, cudaStream_t s, std::string& err,
                       float* out_override = nullptr);
    uint8_t* scratch_base_ = nullptr;                 ///< open_scratch: the scratch buffer, flat-packed in 256B-aligned bytes
    uint64_t scratch_bytes_ = 0;                      ///< the largest blob the buffer was opened for (the old stride)
    uint64_t scratch_total_bytes_ = 0;                ///< the whole buffer's bytes (stride * n)
    uint64_t scratch_off_ = 0;                        ///< the next free byte in scratch_base_
    std::vector<int64_t> scratch_;                    ///< [scratch slot] the expert fetched into it, or -1
    std::vector<const uint8_t*> scratch_ptr_;         ///< [scratch slot] the flat-packed destination of its copy
    int scratch_used_ = 0;
    cudaStream_t fetch_ = nullptr;                    ///< the scratch slots' copies
    cudaEvent_t fetch_ev_ = nullptr;                  ///< behind the last of them
    void* h_fplan_ = nullptr;                         ///< the fetched entries' plan: staging (mapped), as this card
    void* fplan_map_ = nullptr;                       ///< addresses it, and on the card
    void* d_fplan_ = nullptr;
    int fetched_groups_ = 0, fetched_rows_ = 0;       ///< what the last raise planned in scratch slots, not yet queued
    /// The entries of `kind` 3 into h_fplan_: each fetched expert's slot and the entries that use it.
    bool plan_fetched(const int32_t* ids, int64_t n, const int32_t* kind, std::string& err);
    /// The layouts whose kernels have run on this card: the first share of a layout runs them with an empty plan first
    std::vector<kernels::NativeExpertLayout> loaded_;
    /// Spins until the stream has run what was queued.
    bool idle(std::string& err);
    /// The plan of a share in h_meta_ (and row_of_): its groups and entries, or false when an entry is not resident.
    bool plan(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, int& groups, int& rows,
              std::string& err);
};

}  // namespace xolotl::core
