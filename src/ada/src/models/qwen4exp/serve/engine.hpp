// src/models/qwen4exp/serve/engine.hpp - Flash-Next's serving state, ordered by resource lifetime.
#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "runtime_figures.hpp"
#include "xolotl/model/adapter.hpp"
#include "../../../program/cli/tokens.hpp"
#include "loans.hpp"
#include "loan_moves.hpp"
#include "pipe_gate.hpp"
#include "reading_claims.hpp"
#include "tier_rank.hpp"
#include "adaptive_swap.hpp"
#include "xolotl/models/qwen4exp/options.hpp"
#include "xolotl/program/community_row.hpp"
#include "xolotl/models/qwen4exp/kernels/cvec.hpp"
#include "xolotl/core/window_parts.hpp"
#include "xolotl/program/grammar/guard.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/draft_cum.hpp"
#include "xolotl/core/expert_cache.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "xolotl/core/conversation_memory.hpp"
#include "xolotl/core/conversation_store.hpp"
#include "xolotl/core/expert_source.hpp"
#include "xolotl/core/pinned.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/platform/process.hpp"
#include "xolotl/platform/system.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/decode/session.hpp"
#include "xolotl/core/staged_copy.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/core/weights.hpp"
#include "xolotl/core/model_file.hpp"
#include "xolotl/kernels/cpu/expert.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/kernels/cpu/cpu_quota.hpp"
#include "xolotl/program/image_loan.hpp"
#include "xolotl/program/tokenizer.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/mrope.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/native_dense.hpp"
#include "xolotl/program/conv_cache.hpp"
#include "xolotl/program/ppl_gate.hpp"
#include "xolotl/model/batch_driver.hpp"
#include "xolotl/spec/draft_policy.hpp"
#include "xolotl/spec/suffix_drafter.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/vision/encoder_cuda.hpp"
#include "xolotl/vision/mmproj.hpp"
#include "xolotl/vision/preprocess.hpp"
#include <cerrno>
#include <cstddef>   // std::ptrdiff_t

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include "xolotl/log.hpp"

namespace xolotl::models::qwen4exp::serve {
namespace serve_loans = xolotl::models::qwen4exp::serve;
using engine_local::Drive;
using engine_local::GpuStage;
using engine_local::JobRunner;
using engine_local::PromptStage;
using engine_local::SplitDrive;
using engine_local::biggest_chunk;
using engine_local::drive_pool_multi;
using engine_local::drive_pool_split;
using engine_local::kSatBoost;
using engine_local::peer_hot_share_order;

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again would make a long session wait for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * positional state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * running state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold its tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ConvStateSizes = xolotl::core::ConversationStateSizes;

// A round that found at least kSatRatio times --adapt-swaps misses to swap (the pipeline is saturated) lets the next
// round swap kSatBoost times --adapt-swaps into the main card; the free RAM places are sized for it.  Fewer misses than
// that are not worth the extra copies.
inline constexpr int kSatRatio = 2;
/// Pipelined windows: the least chance (the cumulative draft rule's product up to the guess) a window's successor is
/// launched on, and how far below the window threshold the chain runs on past its window so there are drafts for it.
inline constexpr float kPairTheta = 0.50f;
inline constexpr float kPairChainScale = 0.25f;
inline constexpr double kPairFull = 0.70;   ///< the share of windows accepted whole from which the chain runs on

ConvStateSizes conv_state_sizes(const xolotl::core::ModelGeometry& g, const xolotl::core::SessionState& ss);
bool checkpoint_save(ConvCheckpoint& c, const xolotl::core::SessionState& ss, const xolotl::core::ModelGeometry& g);
bool checkpoint_restore(const ConvCheckpoint& c, xolotl::core::SessionState& ss, const xolotl::core::ModelGeometry& g);
uint64_t conversation_identity(const Options& o, const xolotl::core::ModelGeometry& g);
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, const std::vector<uint8_t>& loan_experts,
                            int64_t n_expert, const xolotl::core::PeerExperts& peer);


class Session;
class Engine;

// Flash-Next's engine: the verifier, the expert tiers, the elastic KV, the prompt path and the drafter over the objects
// startup loaded.  The shared server (program/serve/session_engine.cpp) schedules; Session (session.cpp) is the
// model's side of its hooks, one per slot, over this.
class Engine final : private Context {
public:
    explicit Engine(Context& context) : Context(context) {}
    ~Engine();
    /// The draft-length rule's bins: those of the drafter the pack carries (the block drafter in place of the MTP).
    xolotl::core::DraftCumTable draft_table() const {
        return (df_on || dm_on) ? xolotl::core::DraftCumTable::Dflash2 : xolotl::core::DraftCumTable::Mtp;
    }
    int init_before_input();
    int init_after_input();
    /// The experts every card's cache and tier hold now: the engine's expert slots.
    int64_t gpu_slots() const;
    std::string peer_slots_sent;
    void at_exit();
    xolotl::program::serve::LookupCounts lookup_counts();
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
    std::vector<uint32_t> tally_now_, tally_prev_;   ///< expert_map: the zero-doorbell windows' routed counts, now and at the last map
    int serve();
    int init();
    int init_slots();
    int batch_check(xolotl::model::Started& started);

private:
    friend class Session;
    friend class PromptRead;
    using Context::o;
    using Context::model_file;
    using Context::err;
    using Context::n_vocab;
    using Context::grammar_vocab;
    xolotl::prefill::Prefill sp{};
    void* borrow{};
    uint64_t borrow_bytes{};
    int32_t lend_first{};
    // ---- who borrows, and from whose cache.  One entry per prompt path: CUDA0's (layers [0, split_at[0]), which is
    // the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage borrowing the tail
    // of its own cache.  A loan is sized by the exact `Prefill::bytes_needed` for the chunk, is laid out by
    // `Prefill::relayout`. An expert stays nonresident until its slot is refilled. A stage may only lend the rows
    // for its own layers: `host_res` is one table whose slot values
    // are indices into whichever cache owns the layer, so a loan that marked rows by slot number alone would hand
    // CUDA0 a slot belonging to another stage's cache.
    struct PfPart {
        xolotl::core::ExpertCache* cache = nullptr;
        const xolotl::core::SessionState* ses = nullptr;
        xolotl::prefill::Prefill* sp = nullptr;
        int dev = -1;                  // -1: leave the device alone (CUDA0)
        int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
        int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
        int32_t first_now = -1;        // where its buffers are laid out now
        int64_t lent_chunk = 0;
        std::vector<std::pair<int32_t, int32_t>> lent;
        // A read beside the decoding slots lays its buffers in memory of its own when the card has room for them:
        // then no cache slot is lent, no table entry changes, and every window computes the experts where they lie.
        void* own = nullptr;             // the buffers of a read beside decoding slots, null when the card had no room
        uint64_t own_bytes = 0;          // the bytes `own` holds
        bool own_now = false;            // the prompt path's layout sits in `own` now
    };
    std::vector<PfPart> pf_parts{};
    // The worker feeds copies; the serving thread alone publishes residency.
    struct LoanReturn {
        serve_loans::LoanReturnState state;
        std::vector<cudaEvent_t> events;
        std::atomic<size_t> recorded{0};
        std::atomic<bool> done{false};
        size_t windows = 0;
        std::string copy_error;
        cudaStream_t stream = nullptr;
        cudaEvent_t tail = nullptr;   // drain fence for an incompletely submitted batch
        bool residency_pending = false;   // reload from the host table before the next consumer
        std::thread worker;

        bool reserves(size_t expert) const { return state.reserves(expert); }
    } loan_return_;
    struct LoanEvents;
    bool loan_return_ready_ = false;
    bool loan_part_complete_ = false;   // the batched read and its side consumers drained
    bool begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist);
    void copy_loan_batches(const std::vector<const uint8_t*>& blobs);
    bool finish_loan_return(bool wait, std::string& e);
    // A prompt read beside decoding slots lends at most this many cache slots, so their experts stay in the
    // cache, and its streamed ring is this deep (the loan shrinks with it); otherwise the ring is full depth.
    static constexpr int64_t kLendCapDecoding = 1216;
    static constexpr int kRingDecoding = 64;
    // The free VRAM a read beside the decoding slots leaves above the reserve when it takes memory of its own: the
    // cells the slots back while it runs (beside a read the elastic KV grows only out of free memory) and whatever
    // else allocates meanwhile.
    static constexpr uint64_t kOwnHeadroom = 1ull << 30;
    // A read of at most this many tokens runs alone even while slots decode: they wait for it (a few seconds at
    // most) and it lends and reads as on an idle engine.  A longer read goes beside them, within the limits above,
    // and so does the rest of one that gave way to a shorter request (in its chunk).
    static constexpr int64_t kReadAlone = 16384;
    // A read beside the slots whose loan holds fewer tokens than this streams a chunk's experts again for too few
    // tokens, slower than the slots' own windows: it runs alone instead, in the full ring, and they wait for the
    // whole part.
    static constexpr int64_t kBesideChunkFloor = 4096;
    bool any_loan{};
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512, 256};
    int64_t split_chunk_max{};
    bool split_ready{};
    std::vector<uint32_t> split_hist{};   // the routed entries the stages counted in the last split read
    int64_t split_hist_tokens{};
    // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last `penalty_last_n`
    // tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for the widest window; a
    // request without penalties gets a null buffer and takes the byte-for-byte neutral path (no upload, no buffer
    // handed to the sampler).
    static constexpr int kPenaltyWindowCap = xolotl::program::serve::Runtime::kPenaltyWindowCap;
    int32_t* d_hist{};
    int32_t* d_hist_b{};   ///< chain B's penalty histories (pipe_batch_on): chain B's sampler reads them while chain A's next window stages its own
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    xolotl::core::Verifier ver{};
    xolotl::core::VerifyHits vh{};
    // --diag-fixed-experts: the windows' residency tables, no expert in VRAM (the host's, and one per card), so the CPU
    // pool computes every row of a window whatever the cards hold
    std::vector<int32_t> fixed_res{};
    std::vector<std::pair<int, int32_t*>> fixed_res_d{};
    // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
    // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
    xolotl::core::Verifier ver_same{};
    SplitDrive split_drive{};
    SplitDrive split_drive_b{};
    xolotl::core::Verifier ver_b{};   // pipelined windows: the second chain over the same sessions (stage 0)
    std::vector<float*> hand_hosts{};
    float* hb_host{};
    std::vector<float*> df_tap_hosts{};
    float* df_tap_dev[2]{};
    std::vector<float*> df_pf_tap_dev{};
    int n_stages{};
    bool pipe_batch_on{};   ///< chain B for batch windows: ver_b and stages[0]->ver_b, no pair (the batch excludes the solo pipe)
    bool pipe_reserve_held_{};   ///< true while o.vram_reserve_mib still holds the startup kPipeReserveMib bump
    xolotl::core::PoolMultiFn win_pool_fn{};
    void* win_pool_user{};
    std::vector<xolotl::core::SessionState> rviews{};
    std::vector<std::vector<xolotl::core::SessionState>> sviews{};   ///< a layer split's later stages' views of a slot's state, per stage and slot
    xolotl::core::SessionState* rsp{};
    // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
    // the next, so each stage saves its own part when it reaches a checkpoint position (the same rule as the main card's:
    // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
    std::mutex part_mu{};
    std::map<int64_t, std::vector<ConvCheckpoint>> part_at{};   // position -> one part per stage
    std::vector<int64_t> part_next{};
    bool all_experts_resident{};
    // --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays empty
    // and nothing below runs).  It needs the adaptive tier's counts and the residency table.
    std::vector<double> heat{};
    Clock::time_point profile_saved_at{};
    cudaStream_t adapt_stream{};
    // swaps in flight - (residency index, slot) admitted when adapt_ev has completed
    std::vector<std::pair<int32_t, int32_t>> pending{};
    std::vector<std::array<int32_t, 3>> promoted{};   // (layer, in, out) of swaps from the peer
    cudaEvent_t adapt_ev{};
    bool peer_landing{};
    std::vector<uint8_t> xlanding{};
    std::vector<std::pair<int32_t, int32_t>> pending_spare{};   // the RAM places the incoming experts free once resident
    // a layer whose peer experts take more than this share of its 10 routed entries per token promotes them without
    // the margin (a layer's peer share, not the step's, sets how late the peer is)
    static constexpr float promote_load = 0.0f;
    std::vector<int32_t> prof_rank{};
    SwapRanker swap_ranker_;
    std::vector<int64_t> rank_bytes_, rank_room_;   // SwapRanker::sized: the experts' bytes, the slots' (empty: not used)
    std::vector<Swap> ranked_swaps_;
    // the next round's ranking, made while the lone slot's drafts run, with what it read and its arguments
    SwapRankSnapshot ahead_in_;
    std::vector<Swap> ahead_swaps_;
    bool ahead_ready_{}, ahead_across_{}, ahead_sat_{};
    size_t ahead_base_{}, ahead_cap_{}, ahead_satn_{};
    std::vector<uint8_t> xq_taken_;
    bool adapt_fast{};
    float fast_decay{};
    bool peer_excl{};
    bool xq_across{};
    std::vector<XSwap> xq{};
    int xq_stage{};
    bool xq_saturated{};
    // since the start: the swaps the rounds queued, and those a round left for a later one (no free RAM place)
    std::atomic<uint64_t> adapt_in_bytes{}, adapt_out_bytes{}, adapt_worker_ns{};
    int64_t xq_swapped{};
    int64_t xq_noplace{};
    // The landed words (Verifier::landed_words): a round's incoming copies are queued in layer order, each layer's
    // followed by a 4-byte copy of the round's number into the layer's word.  The copies' sources are a pinned
    // ring of rounds (every layer's word, then the round's number).
    static constexpr int kXqPinRounds = 4;
    uint32_t xq_no{};
    bool xq_words{};
    uint32_t* xq_pin{};
    cudaEvent_t p2p_ev{};
    bool xq_unsettled{};
    std::vector<std::pair<int32_t, int32_t>> xq_released{};
    std::vector<std::pair<int32_t, int32_t>> xq_spare_released{};
    std::vector<uint8_t> xq_copy_ok{};
    std::vector<uint8_t> xq_evict_ok{};
    bool xq_word_failed{};
    int S{};
    int S_mtp{};
    int64_t rounds{};
    std::optional<xolotl::spec::SuffixDrafter> sfx;
    std::optional<xolotl::spec::DraftPolicy> policy;
    bool mrope_identity{};
    std::vector<const float*> row_ptr{};   ///< the prompt path's rows of a picture, by position

    // ---- the vision path: pictures' rows, and each slot's rows of the image position table
    struct VisImg {   ///< a picture's rows [start, start + n) and their grid
        int32_t start = 0, n = 0, nx = 0, ny = 0;
        bool grid() const { return nx > 0 && ny > 0 && (int64_t) nx * ny == n; }
    };
    struct SlotVision {
        int range = 0;                 ///< the table's rows this slot's rotary positions read (0: the identity rows)
        int32_t off = 0;               ///< its rotary offset: range * cells with a range, else its pictures' shift
        std::vector<VisImg> imgs;      ///< the pictures in its conversation, by position
        int64_t dirty_from = 0;        ///< earliest cell in [0, cells) needing host fill and upload for `range`
        int64_t uploaded_to = 0;       ///< cells [0, uploaded_to) of `range` are already valid on device (up to dirty_from)
        bool needs_sync = false;       ///< true after acquiring or rewinding `range`: sync once before overwriting device rows
    };
    static constexpr int kVisMaxImages = xolotl::core::kRunningMaxImages;   ///< pictures a slot's running state names
    static constexpr size_t kHeadBytes = xolotl::core::kRunningHeadBytes;
    static_assert(kHeadBytes == 3 * sizeof(int32_t) + (size_t) kVisMaxImages * sizeof(VisImg), "the running state's head");
    std::vector<SlotVision> vis_slot{};
    bool embedding_read_ = false;      ///< the read in hand is a picture's rows (its picture is already in the slot's list)
    void release_kept_own();
    bool keep_own_ = false;            ///< another admission's read follows at once: a read keeps its own buffers for it (round_begin gives them back)
    bool read_no_split_ = false;       ///< the read in hand needs the main card alone (pictures, a slot's own table rows)
    int64_t mrope_cells() const { return o.max_context + 64; }
    /// slot b's rotary offset into the image position table (SlotVision::off; 0: the identity rows)
    int32_t vis_rope_offset(int b) const { return mrope_host.empty() ? 0 : vis_slot[(size_t) b].off; }
    /// The slot's pictures as given. `rows`: a read of picture rows is ahead, so the slot takes a range of the table; else
    /// it gives its range back and reads the identity rows shifted by its pictures (the rows of every text cell past them).
    bool vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e);
    /// Fill and upload [min(dirty_from, uploaded_to), need_end) of slot b's M-RoPE range.
    bool vis_ensure(int b, int64_t need_end, bool sync_upload, std::string& e);
    void vis_select(int b);            ///< the prompt path reads the table rows of slot b (the current device and every stage's)
    void vis_unselect();
    /// Moves every device's table pointer by `off` rows: the body of vis_select/vis_unselect, and the way the drafter's
    /// prefill puts the base back while it captures (a capture bakes the pointer the kernels are given).
    void vis_table_shift(int32_t off);
    int32_t vis_sel_off_ = 0;          ///< the rows vis_select has moved the table by (0: the identity rows)
    std::vector<VisImg> vis_head_imgs(int b, int64_t pos) const;
    bool vis_attach(int64_t tokens, std::string& e);
    void vis_detach();
    bool vis_encode(const std::vector<float>& patches, xolotl::vision::Size sz, std::vector<float>& rows, std::string& e);
    xolotl::model::Result slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, xolotl::model::ImageGrid grid);
    int64_t vis_attached_tokens = 0;
    std::vector<xolotl::model::ModelSession::ImageKvHold> vis_kv_holds;
    std::vector<std::pair<int32_t, int32_t>> vram_evicted{};   // (residency index, slot) the shrinks took
    // the stage sides' counterpart of vram_evicted, one per stage (stages[k - 1]); sized in init_verify (kv_side() guards it)
    std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_evicted{};
    // CUDA0's ordinal (the engine's own card, which need not be 0), read once on the engine's thread
    int home_dev_ = -1;
    void* rows_host_ = nullptr;      // a layer split: pinned host bounce of the last stage's rows to the MTP drafter on CUDA0
    size_t rows_host_bytes_ = 0;
    int home_dev() { if (home_dev_ < 0 && cudaGetDevice(&home_dev_) != cudaSuccess) home_dev_ = -1; return home_dev_; }
    int64_t chunk_full{};
    int64_t kKvGrowCells{};
    static constexpr int64_t kKvWindowCells = 2* xolotl::kernels::kVerifySegMaxT + 64;   // a decoding session's next window
    static constexpr int64_t kReadCells = 32768;   // a fit backing this many new cells is a prompt read's, not a window's growth
    int64_t kv_moves{};
    std::optional<int64_t> repro_kv_budget_;
    std::atomic<uint64_t> repro_prompt_bytes_{0};   // own scratch can be allocated by a prompt worker
    // a layer split: each stage's card has its own plan (side k is index k - 1), set once by init_repro_stage_budgets
    // before the first request
    std::vector<std::optional<int64_t>> stage_repro_kv_budget_;
    std::unique_ptr<std::atomic<uint64_t>[]> stage_repro_prompt_bytes_;
    mutable std::atomic<bool> repro_kv_pressure_noted_{false};
    void init_repro_kv_budget();
    void init_repro_stage_budgets();
    /// side: 0 is CUDA0, k >= 1 is stages[k - 1] (KvSide::idx)
    std::optional<int64_t> repro_budget(int side) const;
    void repro_prompt_note(const xolotl::core::ExpertCache* cache, uint64_t bytes);
    int64_t tracked_kv_vram(int side = 0) const;
    int64_t kv_vram_room(int side, int64_t live_free, int64_t reserve) const;
    int64_t read_kv_vram_room(int side, int64_t reserve) const;
    std::chrono::steady_clock::time_point kv_mapped_at{};   // last session_kv_map timestamp (paged-driver telemetry settles after)
    int64_t kv_ceiling_sent = -1;   // the elastic KV's ceiling the server was last told (INFO elastic_kv_ceiling)
    std::string kv_room_info;       // the elastic KV's ceiling as the start stated it (state_kv_ceiling), for the INFO facts
    /// the last kv_fit, graph_room or df_rings refused for want of room (it waits or is refused), not for an error
    bool kv_short{};
    bool kv_keep_routed{};   // an admission while slots decode: a shrink keeps their routed experts
    // a solo request's fits before its prompt read leave their handoffs to the peer to that read: (peer slot, its
    // expert, the expert it takes), done by the split's loan of the slot or else before the first window
    bool peer_defer{};
    std::vector<std::array<int32_t, 3>> peer_due{};
    int64_t peer_due_off{}, peer_due_lent_n{};
    bool batch_spec{};
    /// the solo conversation's draft K/V waits in slot 0's store while a request in another slot holds the main one
    bool solo_draft_in0{};
    int S_all{};
    // the batch slots' sessions (the shared rounds run them), their driver state, the last window's picks and rows, its
    // commit while it runs beside the drafts, and the slots whose next cells wait for a prompt read beside them
    xolotl::model::BatchShared slot_shared{};
    /// One window chain: its verifier pair (v0 runs the window, v1 its stage-1 partner), the last window's picks and rows,
    /// and its commit while it runs beside the other chain's drafts.
    struct Chain {
        xolotl::core::Verifier* v0{nullptr};
        xolotl::core::Verifier* v1{nullptr};
        int32_t out[xolotl::kernels::kVerifyMaxT] = {};
        int rows{};
        int segs{};
        bool commit_open{};
        bool unkept{};   ///< a staged window of this chain is not kept yet (decode_kept): its verifiers and picks are still read
    };
    Chain chains_[2]{};
    Chain& chain(int c) { return chains_[c & 1]; }
    int64_t stage_calls_{};
    bool stage_alt_{};   ///< the staged batch windows alternate the two chains (staged call k runs chain k%2)
    /// The chain the next staged batch window takes (batch_reserve_stage0 and batch_forward_stage0 agree on it).
    int stage_chain() const { return stage_alt_ ? (int) (stage_calls_ & 1) : 0; }
    // serve's two-group pipeline (chain B on, pipe_batch_on): the standing conditions as round_begin last found them, the pipelined
    // jobs since that round_begin, and the counters of the `xolotl batch:` line. The windows' thread owns all of them but
    // bt_s1, which the stage-1 thread adds to and round_begin reads with nothing in flight. The upkeep (round_begin: the
    // batch line, room_take, the adaptive round, the gate check) runs once per kPipeUpkeepJobs pipelined jobs, and at once
    // after a KV move, which clears pipe_ok_.
    static constexpr int kPipeUpkeepJobs = 256;
    /// Waits for the open stage-1 work (a KV move needs the pipe quiet); the limit breaks the gate, see PipeGate::land.
    static constexpr int kPipeLandMs = 30000;
    PipeGate pipe_gate_;
    bool pipe_ok_{};
    int pipe_why_{-1};
    int pipe_since_upkeep_{};
    double bt_s0{}, bt_s1{};
    int64_t bt_pipe{};
    int64_t bt_drain{}, bt_drain_upkeep{};   ///< pipeline drains since the last batch line, and those that ran the upkeep
    int64_t bt_chain[2]{};
    std::vector<uint8_t> kv_wait{};
    /// One batch window's arguments, handed from slot_windows_s0 to slot_windows_s1.
    struct WinArgs {
        int slots[xolotl::kernels::kVerifyMaxT] = {}, lens[xolotl::kernels::kVerifyMaxT] = {};
        int64_t pos[xolotl::kernels::kVerifyMaxT] = {};
        int32_t tok[xolotl::kernels::kVerifyMaxT] = {};
        int R = 0, n = 0;
        int chain = 0;
        bool piped = false;   ///< a staged window (stage 0 and stage 1 may run on two threads): it leaves the host dispatch's state alone
        Clock::time_point w0{};
    };
    bool slot_windows(Session* const* ss, const xolotl::model::DecodeRequest* reqs, int n, std::string& e);
    bool slot_windows_s0(Session* const* ss, const xolotl::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e);
    bool slot_windows_s1(WinArgs& w, std::string& e);
    WinArgs split_w_[2]{};   ///< the staged windows' arguments, one per chain (batch_forward_stage0 -> batch_forward_stage1)
    bool commit_settle(std::string& e);
    bool commit_settle(int c, std::string& e);
    /// After a batch window: the rate the staged copies reached beside the pool (the GPU's own stamps and the host planner's copy counts),
    /// a running mean that sets the bus share of both planners.
    void measure_link(int c);
    double link_gbps_ = 0.0;
    int64_t link_n_ = 0;
    double bt_draft{};
    int64_t bt_slotwin{};
    int64_t bt_dr_off{};
    int64_t bt_dr_acc{};
    bool logit_hash{};
    std::vector<float> lh_buf{};
    bool batch_adapt{};
    int64_t ba_win{};
    int64_t ba_swaps{};
    int64_t ba_rounds{};
    int64_t ba_swaps_l{};
    int64_t ba_rounds_l{};
    int64_t ba_ahead{};     // the batch rounds that took the ranking made during the drafts
    int64_t ba_ahead_l{};
    int64_t ba_h_l{};
    int64_t ba_m_l{};
    int64_t ba_noplace{};   // the batch rounds' swaps deferred for want of a free RAM place
    double ba_ms{};
    JobRunner ba_thr{};   // queues the adaptive copies beside the windows
    bool ba_job{};
    bool round_ran_{};   ///< the session hook ran a round since the last solo window: a window without slots runs no other
    /// waits for the adaptive copies the worker is queuing: they read the round (xq) and write its results (xq_copy_ok)
    void ba_join() {
        if (ba_job) ba_thr.join();
        ba_job = false;
    }
    // Lazy double-buffered pinned staging for pageable adaptive swaps so ba_thr never issues pageable DMA beside live windows.
    static constexpr int kAdaptStageSlots = 32;
    uint8_t* adapt_stage_{};
    size_t adapt_stage_stride_{};
    int adapt_stage_slots_{};
    bool adapt_stage_tried_{};
    cudaEvent_t adapt_stage_ev_[2]{};
    bool adapt_stage_busy_[2]{};
    bool ensure_adapt_stage();
    void release_adapt_stage();
    void wait_adapt_stage_bank(int bank);
    void record_adapt_stage_bank(int bank);
    double bt_run{};
    double bt_commit{};
    double bt_wait0{};
    double bt_pool0{};
    int64_t bt_miss0{};
    int64_t bt_hits0{};
    int64_t bt_pcie0{};
    int64_t bt_windows{};
    int64_t bt_rows{};
    int64_t bt_tokens{};
    Clock::time_point bt_start{};
    bool ov_active{};
    std::function<bool ()> ov_post{};   // what the overlapped read's thread does right after its last chunk

    int64_t part_slots(const PfPart& p, int64_t c);
    uint64_t part_bytes(const PfPart& p, int32_t first);
    int init_prompt_paths();
    bool split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at);
    xolotl::core::Verifier& stage_ver(int st);
    int pcie_num_of(double f);
    xolotl::core::Verifier& stage_verb(int st);
    bool fixed_experts(xolotl::core::VerifyHits& h, int dev);
    void res_upload();
    bool adapt_peers(const std::vector<int32_t>& r0, std::string& perr);
    void apply_pending(bool wait, bool exchanges = true);
    SwapRankInput rank_input();
    bool rank_swaps(const SwapRankInput& input, bool across, size_t base, size_t cap, size_t saturation,
                    std::vector<Swap>& swaps);
    void rank_ahead();
    bool adapt();
    void xq_settle();
    bool xq_round(bool defer_copies = false);
    bool xq_advance(bool wait, bool defer_copies = false);
    bool xq_drain();
    void save_profile(const char* why);
    void make_view(xolotl::core::SessionState& v, int b, size_t stage = 0);
    int32_t loan_plan(const PfPart& p, int64_t live, int64_t& chunk);
    void relend();
    bool home_given_up(int64_t live, std::string& e);
    bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr,
                      const std::function<bool(std::string&)>& before_reclaim = {});
    int64_t min_loan_chunk() const;   // the smallest chunk a prompt loan is planned for
    int64_t cache_floor_slots();
    int64_t lend_floor_slots(const PfPart& p, int64_t chunk, const xolotl::core::ExpertCache& cache);
    int64_t split_floor_slots();
    xolotl::program::KvCeiling kv_ceiling_fit();
    int64_t kv_ceiling();
    void kv_ceiling_note();
    void vram_commit_sweep();
    size_t vram_sweep_used = 0;   // the device's used memory at the last commit sweep
    bool move_routed_below(int64_t first, const char* why, std::string& e,
                           const std::vector<serve_loans::LentEntry>* lent_out = nullptr);
    bool kv_drain(std::string& e);
    /// Waits until no staged window is open (see pipe_gate_). On the serving thread it also clears pipe_ok_.
    bool pipe_land(std::string& e);
    /// Releases the startup kPipeReserveMib headroom bump once chain B's buffers and graphs are allocated (or given back).
    void release_pipe_reserve();
    /// The batch's second chain gives its device memory and its reserve back, so the elastic KV takes it (one-way: the
    /// pipeline stays off until a restart). False, changing nothing, when there is no chain B to give or the KV cannot drain.
    bool pipe_give_back(std::string& e);
    /// The device the batch windows of a card with host-planned experts take at the start (see warm_host_planned_graphs).
    static constexpr uint64_t kHostPlannedWarmBytes = 64ull << 20;
    void warm_host_planned_graphs();
    void warm_solo_graphs();
    /// The block drafter's commit kernels' first launch inside a live window wedges a turns/solo start: under the
    /// default lazy module loading (cli/startup.cpp) that launch loads the window_gemm module — the commit's kernels
    /// are the commit's — this engine's first use of the module on a turns/solo start — and a first launch synchronizes with the context behind the window just launched (the
    /// hazard startup.cpp works around with EAGER for the batch reader, mtp/graphs.cpp with explicit uploads at
    /// capture), while the window waits for this same host to serve it.  One throwaway commit at startup, on an idle
    /// device, makes the first in-window launch an ordinary one.
    void warm_dflash2_commit();
    /// Set when the warm above failed: the taps early-commit would then be the commit kernels' first launch
    /// beside a live window - the wedge this warm exists to prevent - so solo_window leaves it unset and every
    /// commit takes the post-window fallback instead.
    bool df_early_off = false;
    /// `self`: the slot whose own allocation this is; beside slots that keep every expert resident it is refused (kv_short)
    /// instead of shrinking the cache
    bool graph_room(uint64_t bytes, std::string& e, const char* what = "batch window graphs",
                    const xolotl::core::SessionState* self = nullptr);
    /// Slots running together keep every expert resident (several slots on the zero-doorbell windows, every expert in
    /// VRAM): then the slots other than `self` that hold cells, else 0
    int resident_peers(const xolotl::core::SessionState& self);
    /// Slot b's drafter ring set, on its first use (its admission, else a read or a window): room for it out of the expert
    /// cache's budget first, at the bytes the allocation takes on the device.
    bool df_rings(int b, std::string& e);
    /// The batch windows' bucketed graphs captured at the start (Verifier::batch_graph_bucket: 1..32, step 8 to 64,
    /// step 16 past 64), while the VRAM left stays above the reserve.
    bool batch_graphs_warm = false;
    void warm_batch_graphs();
    void warm_pipe_graphs();
    /// Slot 0 reads two prompts through the real read path to warm the prompt kernels before READY.
    /// Oversized auto chunks are bounded, so their larger shapes may still need first-use setup. The slot, its cells and the
    /// loan end as after any request.
    void warm_prompt_path(Session& s);
    /// The start states the elastic KV's ceiling once everything is loaded, warmed and reserved: the log line, and the word
    /// the INFO facts carry for the server's KV line.
    void state_kv_ceiling();
    bool cache_regrow(std::string& e);
    bool peer_take(const std::vector<int32_t>& off, std::string& e);
    void peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent);
    bool peer_due_apply(std::string& e);
    // ---- elastic KV per side.  A side is one expert cache whose tail the KV takes: its device (-1: CUDA0, left alone),
    // the layers whose rows it holds (`host_res` is one table, so a side only touches rows [lb, le) x n_expert), and the
    // entries its shrinks evicted.  Side 0 is the CUDA0 cache, the whole model without a split; the stage sides follow.
    struct KvSide {
        xolotl::core::ExpertCache* cache = nullptr;
        int dev = -1;
        int64_t lb = 0, le = 0;
        std::vector<std::pair<int32_t, int32_t>>* evicted = nullptr;
        int idx = 0;   ///< the side's number: 0 is CUDA0, k >= 1 is stages[k - 1]
    };
    KvSide kv_side(int k);
    int64_t cache_floor_slots_side(const KvSide& sd);
    /// the side's own version: its cache holds every expert of its layers and its verifier runs the zero-doorbell windows
    bool side_all_resident(const KvSide& sd);
    /// every expert of every side's layers is in a slot of its cache (the pipeline's gate, see batch.cpp round_begin)
    bool pipe_experts_home();
    int resident_peers_side(const KvSide& sd, const xolotl::core::SessionState& self);
    int peers_with_cells(const KvSide& sd, const xolotl::core::SessionState& self);
    bool kv_fit_side(const KvSide& sd, xolotl::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release_side(const KvSide& sd, xolotl::core::SessionState& s, int64_t cells, std::string& e, bool regrow = true, bool to_zero = false);
    bool cache_regrow_side(const KvSide& sd, std::string& e);
    /// `keep_free`: device bytes that stay free beside `bytes` above the reserve (a KV grow's headroom for window graphs).
    /// `cut`: where the cache is cut when this reading of the free memory lacks `bytes`, as the caller planned it from its
    /// own reading (the KV floor's cut, pool_floor_cut); -1: at the bytes this reading lacks.
    bool graph_room_side(const KvSide& sd, uint64_t bytes, std::string& e, const char* what = "batch window graphs",
                         const xolotl::core::SessionState* self = nullptr, int64_t keep_free = 0, int64_t cut = -1);
    xolotl::program::KvCeiling kv_ceiling_side(const KvSide& sd, int64_t cap = -1);
    bool kv_fit(xolotl::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1);
    bool kv_release(xolotl::core::SessionState& s, int64_t cells, std::string& e, bool regrow = true, bool to_zero = false);
    int64_t slot_cells(const xolotl::core::SessionState& u, int64_t positions) const;
    /// The cells slot state `u` needs for `positions`: the positions and the next window.
    static int64_t cells_needed(const xolotl::core::SessionState& u, int64_t positions);
    // ---- the KV floor (--kv-pool full|N; kv_pool_floor.cpp): each side's sessions take their pages from that card's pool
    // (kv_pools[side]), which holds the floor from the end of the start
    /// Holds the floor on every side once the start has placed everything else: the pages it lacks beyond the cells backed
    /// by then come out of the side's free memory and, past that, its expert cache's tail, as a conversation's would.
    /// False with `e` when a side cannot hold it: the refusal, with the largest count of tokens every side holds.
    bool hold_pool_floor(std::string& e);
    /// The device bytes of the side's floor no session backs now: a grow takes them before any new device memory.
    int64_t pool_floor_free(int side) const;
    /// The new device memory that backing `cells` cells of `s` takes on the side: its grow less the floor's free pages.
    int64_t kv_fresh_bytes(const KvSide& sd, const xolotl::core::SessionState& s, int64_t cells) const;
    /// Whether an idle conversation that leaves VRAM gives the side's card memory back. With a floor held and no page
    /// out above it, its cells go back to the floor: the card gets nothing.
    bool park_frees_vram(int side) const;
    uint64_t row_hash(int c, int t);
    void enc_command(const std::string& cmd);
    // ---- the solo path: a start without slots runs the verifier's solo windows (solo.cpp)
    int64_t pool_headroom() const { return (int64_t) pool_graph_headroom(!bslot_ss.empty(), !turns); }   ///< device memory a pool keeps free for window graphs
    bool turns{};   ///< the slots exist but their K/V has no batch kernels: each slot's window is a solo window, in turn
    bool solo() const { return bslot_ss.empty(); }
    bool draft_cells() const { return mtp_on && (batch_spec || solo()); }
    int mtp_store_for_slot(int b) const;
    int df_read_sess = 0;   ///< the block drafter's session a prompt read commits to (its slot)
    xolotl::model::Result solo_window(const Session& slot, const xolotl::model::DecodeRequest& r);
    /// A lone running slot's window on the solo path: binds the slot's view, its draft K/V; false: take a batch window
    const std::function<void()>* solo_hook_ = nullptr;   ///< run once the lone slot's draft kernels are launched
    bool solo_enter(int b, int64_t pos);
    void solo_leave(std::string& e);
    xolotl::core::SessionState* solo_bound_ = nullptr;
    int solo_b_ = -1;
    std::atomic<bool> read_others_{false};   ///< the prompt read now is a slot's while other slots decode: its windows are batch windows
    bool solo_off_ = false;
    bool solo_short_noted_ = false;   ///< the first solo graph set found no room, said once
    xolotl::model::Result solo_kept(int keep);
    xolotl::model::Result solo_draft(int32_t anchor, int64_t pos, int n);
    xolotl::model::Result solo_draft_block(int32_t anchor, int64_t pos);
    xolotl::model::Result solo_draft_dmtp(int32_t anchor, int64_t pos);
    xolotl::model::Result solo_draft_end(int32_t* ids, float* conf, int max_n, int& n);
    int32_t solo_out[xolotl::kernels::kVerifySegMaxT] = {};
    int solo_rows_ = 0, solo_T_ = 0;
    int64_t solo_pos_ = 0;
    int32_t solo_draft_[xolotl::core::kMtpChainMax + 16] = {};
    float solo_conf_[xolotl::core::kMtpChainMax + 16] = {};
    int solo_n_ = 0, solo_chain_ = 0, solo_kept_ = 1;
    bool solo_early_ = false;   // the block drafter committed the window's rows from its taps (Dflash2Drafter::commit_after)
    std::string solo_early_err_;
    bool solo_own_ = false;
    xolotl::kernels::SamplerParams solo_sp_{};
    int64_t solo_drawn_pos_ = -1;
    int32_t solo_drawn_anchor_ = -1;
    int solo_drawn_n_ = 0, solo_drawn_slot_ = -1;
    uint64_t df_settle_failed_gen_ = 0;
    void clear_solo_proposal() {
        solo_n_ = solo_drawn_n_ = 0;
        solo_drawn_slot_ = solo_drawn_anchor_ = -1;
        solo_drawn_pos_ = -1;
    }
    xolotl::core::DraftCumAdapt solo_cum_{draft_table()};
    // --exp mtp_rule=1: the cost-aware draft rule (DraftRule) for the solo windows' chains and windows
    bool solo_rule_on_ = false;
    bool solo_skip_on_ = false;   // mtp_skip: a round makes no drafts when the rule expects none to pay
    bool solo_skipped_ = false;   // the last solo round made none (its rows wait in the drafter's store)
    xolotl::core::DraftRuleAdapt solo_rule_{};
    xolotl::core::DraftRule solo_rule_now_{};   // the rule the last chain ran by
    std::chrono::steady_clock::time_point solo_w0_{};
    int64_t solo_dpos_ = -1;   // where the last timed draft started (the window after it starts there)
    // ---- what a slot's session asks of the engine (slots.cpp)
    xolotl::core::SessionState& slot_state(int b);
    xolotl::core::SessionState& stage_state(size_t k, int b);   ///< slot b's state on stage k of a layer split (0: the main card)
    bool stage_regions(size_t k, int b, std::vector<xolotl::core::DeviceRegion>& out, std::string& e);
    bool cards_idle(const char* what, std::string& e);
    bool zero_slot(int b, std::string& e);
    xolotl::model::Result slot_kv_back(int b, int64_t positions);
    void slot_kv_trim(int b, int64_t positions);
    void trims_due_apply();
    void room_take();
    uint64_t slot_room_wanted(int b, int64_t positions);
    uint64_t read_room_wanted(int64_t tokens);   ///< prompt_read.cpp: what a read of `tokens` lacks for buffers of its own
    std::optional<uint64_t> own_chunk_shortfall(int64_t chunk);   ///< no result if the prompt cannot use owned buffers
    int64_t room_above_reserve(int side = 0) const;   ///< side's free device memory past the reserve and the window graphs' room
    std::vector<xolotl::model::ModelSession::CardKv> slot_kv_by_card(int b);
    /// each card's KV floor pages no session maps (its reservoir's free pages)
    std::vector<xolotl::model::ModelSession::CardKv> kv_unmapped_by_card();
    std::string kv_line(int b);
    size_t running_bytes(int b);
    bool slot_running_state(int b, int64_t pos, bool save, xolotl::core::RunningState& s, std::string& e);
    bool slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e);
    size_t slot_cells_bytes(int b, int64_t positions, size_t* full_segments = nullptr, std::vector<size_t>* segments = nullptr);
    bool slot_save_cells(int b, std::vector<xolotl::core::ConversationKv>& kv, int64_t positions, std::string& e,
                         xolotl::core::ConversationSegmentPool* pool,
                         xolotl::core::ConversationKvReuse* reuse = nullptr, size_t* reused_bytes = nullptr);
    bool slot_restore_cells(int b, const std::vector<xolotl::core::ConversationKv>& kv, int64_t positions, std::string& e);
    bool slot_copy_cells(int from, int to, int64_t positions, std::string& e);
    bool slot_cells_source(int b, std::vector<xolotl::core::ConversationKvSource>& kv, int64_t positions, std::string& e);
    bool slot_restore_cells_read(int b, const std::vector<xolotl::core::ConversationKv>& shapes,
                                 xolotl::core::ConversationKvRead& kv, int64_t positions, std::string& e);
    void slot_set_history(int b, const int32_t* tokens, int64_t n);
    /// `self`: the slot's session (a short part is read through its windows: solo when the slot runs alone, else a one-segment batch window); null: the prompt path only
    int64_t slot_read(int b, const xolotl::model::PrefillRequest& r, std::string& e, Session* self = nullptr);
    bool read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e);
    bool read_pause(std::string& e);   // between two chunks: the loan back and the slot's view let go, the read still open
    bool read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e);
    bool read_windows_ok(int64_t a, int64_t b) const;
    bool read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const xolotl::model::PrefillRequest& r, std::string& e);
    bool round_begin(int running, std::string& e);
    /// The running totals behind a window's time (core/window_parts.hpp), over both verifier chains.
    bool window_parts(xolotl::core::WindowParts& p) const;
    bool sleep_cache(bool down, int64_t& slots, std::string& e);
    bool vram_reserve(int64_t mib, int64_t& slots, std::string& e);
    xolotl::program::serve::LookupCounts lookup_counts_now() { return lookup_counts(); }
    std::vector<xolotl::model::ModelSession::CardExperts> cards_experts();
    std::string info_words();
    std::vector<int64_t> read_ids_{};   ///< the prompt being read (the PLE warm-up thread reads it)
    ReadingClaims reading_claims{};    ///< the slots whose prompt read is open: a read claims its slot, the serving round reclaims the kept regions only when none is open
    std::string vram_line_;            ///< the last VRAM, SLEEP or WAKE reply line, for the session to write once
    bool regrow_due_ = false;          ///< the cells gave room back that the expert cache has not mapped again
    // Retry a single card's incomplete cache regrow periodically while evicted experts wait for slots.
    static constexpr int kRegrowRetryRounds = 256;
    bool regrow_short_ = false;        ///< one card: the last regrow left evicted experts without their slots
    int regrow_wait_ = 0;              ///< rounds left until room_take tries that regrow again
    /// per slot: the positions a trim refused while a prompt's loan was out keeps (-1: none); applied once the loan is
    /// back, dropped when the slot backs cells again
    std::vector<int64_t> trim_due_;
    bool give_back_due_ = false;   ///< chain B's give-back waits for round_begin (a window of it was not kept)
    Clock::time_point last_window_end_{};
    double bt_gap{}, bt_up{};
    struct DispSnap { double wait = 0, pool = 0, host = 0, plan = 0, actq = 0, jobs = 0, run = 0; int64_t misses = 0, entries = 0, hits = 0, pcie = 0, peer = 0; } bt_ds{};   ///< the dispatch counters at the last window report
    int slots_running_ = 1;            ///< the slots of the last round

    int init_prompt();
    int init_verify();
    int init_tiers();
    int init_memory();
    int capture_windows();
};


}  // namespace xolotl::models::qwen4exp::serve
