// include/xolotl/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "xolotl/core/checkpoint_regions.hpp"
#include "xolotl/core/window_clock.hpp"
#include "xolotl/core/decode_host_timing.hpp"
#include "xolotl/core/window_parts.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/model/kv_formats.hpp"
#include "xolotl/model/multi_gpu.hpp"
#include "xolotl/model/peer_hooks.hpp"
#include "xolotl/model/prefill_yield.hpp"
#include "xolotl/model/rope_flags.hpp"
#include "xolotl/model/route_flags.hpp"
#include "xolotl/program/gpu_select.hpp"
#include "xolotl/program/grammar/reply_form.hpp"
#include "xolotl/program/grammar/tool_form.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace xolotl {
class GgufFile;
}
namespace xolotl::core {
struct ConversationKv;
struct ConversationKvReuse;
class ConversationSegmentPool;
struct ConversationKvSource;
class ConversationKvRead;
struct Json;
class LoadPlan;
class ModelFile;
}
namespace xolotl::program {
struct CommonOptions;
}

namespace xolotl::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
/// Refused: the request cannot run (no room for its positions or its prompt's workspaces) and the session holds what it
/// held before it; the engine serves on: a batch admission beside running slots waits for room (BWAIT), any other request
/// ends with ERR. Error: the session cannot go on.
enum class Status { Ok, NotImplemented, Error, Refused };

struct Result {
    Status status = Status::Ok;
    std::string message;
    bool ok() const { return status == Status::Ok; }
};

struct LoadRequest {
    std::vector<std::string> paths;   ///< pack or GGUF shards
    std::string diag_dump;            ///< diagnostic: directory for per-layer tensor dumps (empty = off)
    int diag_tier_ram = -1;           ///< diagnostic: fixed RAM-tier experts per layer (-1 = sized from free memory)
    int diag_tier_vram = -1;          ///< diagnostic: fixed VRAM-tier experts per layer (-1 = sized from free memory)
    GpuCards gpus;                    ///< the cards, main first, their mode and shares (multi_gpu.hpp)
    int64_t max_context = 0;          ///< --max-context, or the default every model shares
    int sessions = 1;                 ///< sessions the model will be asked for (its slots)
    bool vision = false;              ///< --vision: requests may carry images (each slot keeps buffers for one)
    std::string expert_profile;       ///< the routing order of the experts (empty: the file's own order)
    int expert_cache = 0;             ///< VRAM expert slots over all layers (0 or -1: from the free memory)
    uint64_t resident_budget = 0;     ///< bytes the RAM tier may take (0: from the free memory)
    int pool_workers = 0;             ///< CPU pool workers (0: the start-up pick, program::auto_pool_workers)
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    int peer_reserve_mib = 600;       ///< default reserve per peer
    bool peer_reserve_given = false;  // honour an explicit reserve even when it equals the default
    std::vector<int> peer_reserves_mib; ///< reserves in peer order
    bool prompt_skip = true;          ///< a prompt's far rows may stop at the layer a model says is the last they matter to
    int vram_reserve_mib = 0;         ///< VRAM the main card leaves free beyond what the model needs (0: none)
    bool vram_reserve_given = false;  ///< --vram-reserve-mib passed on the command line (honour even below a model's default floor)
    int spec = 0;                     ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;               ///< run the drafter the pack carries, if any
    int drafter_device = -1;          ///< diagnostic: the CUDA device it runs on (-1: the main card)
    std::string profile_dir;          ///< the engine's data/profiles, where a model finds the files its name keys
    int draft_experts = 32;           ///< the drafter's routed experts each stage keeps (0: all)
    bool diag_tier_frozen = false;    ///< diagnostic: the VRAM tier keeps what it holds, no bus copy and no promotion
    std::string kv;                   ///< --kv: the KV storage as the model names it, checked by its flags (empty: default)
    std::string ablate_file;          ///< --ablate FILE: an external direction bank
    std::string ple_io = "direct";    ///< --ple-io: n-gram table read mode ("direct" or "ram")
    RopeFlags rope;                   ///< the rope scaling flags, for a model that takes them (rope_flags.hpp)
    RouteFlags route;                 ///< the lossy routing flags, for a model that takes them (route_flags.hpp)
    int64_t kv_resident = 0;          ///< --kv-resident: K/V cells per attention layer kept in VRAM (0: all)
    int64_t last_context = 0;         ///< the last session's own context, when it never needs more (--live-context; 0: max_context)
    int64_t kv_floor = 0;             ///< --kv-pool: the KV held from start as a floor, in tokens (core::kKvFloorFull: all of it); 0: none, the pool is elastic
    int diag_rows = 0;                ///< diagnostic: rows of one forward call of a prompt (0: the model's own chunk)
    bool keep_hidden = false;         ///< decode windows hand out the rows under the head (DecodeRequest::hidden), for a model that takes them
    std::vector<int32_t> sheet_marks; ///< the tokens between the parts of a picture that is read in parts (ImageSheet::Mark), for a model that takes such
    bool diag_mtp_drafter = false;    ///< diagnostic: a dense pack's MTP layer drafts even where it also has a block drafter
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    float* hidden = nullptr;          ///< the normed rows the head reads, [n_tokens][n_embd] (optional; needs LoadOptions::keep_hidden)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
    /// Rows 1 .. n_tokens-1 are the drafts the session's own drafter left last (draft_end), in order. A sampled window may
    /// then keep each by the drafter's proposal (speculative sampling) instead of comparing it with its own draw.
    bool drawn_drafts = false;
    /// Optional: if non-null and the session verified a draft tree, written with the accepted draft count (0..n_tokens-1),
    /// and row_tokens[0..*tree_accepted] holds the accepted tokens followed by the bonus token.
    int* tree_accepted = nullptr;
};

/// The merged tokens of an encoded picture or video group: `nx` across, `ny` down (0: placed as a sequence; nx below 0: an ImageSheet, image_sheet.hpp).
struct ImageGrid {
    int nx = 0, ny = 0;
    int32_t pad_id = -1;   ///< the prompt token that stands for the rows (a video group's own), -1 for the picture's
};

/// One encoded picture or video block embedded inside a mixed text + image PrefillRequest.
struct PrefillImageSpan {
    int64_t pos = 0;                      ///< absolute token position where this image's rows start
    const float* rows = nullptr;          ///< n_rows * n_embd host FP32 embedding rows
    int n_rows = 0;
    ImageGrid grid{};
};

/// Counts are relative to the current text or image span. Callbacks live only for that call.
struct PrefillCallbacks {
    std::function<void(int)> progress;   ///< called at the end of each chunk
    std::function<void(int)> live;       ///< an estimate from a driver thread inside a chunk
    std::function<bool()> stop;          ///< true ends the read at a chunk's end
};

struct PrefillRequest : PrefillCallbacks {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. State is saved or resumed only at that stop: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
    PrefillYield* yield = nullptr;       ///< optional cooperative return, only when prefill_yieldable() is true
    int chunk_rows = 0;                  ///< the original chunk partition of a cooperatively resumed part
    bool beside = false;                 ///< other sessions' decode windows run while this reads (read_beside): the read may
                                         ///< leave them part of the card
    bool between = false;                ///< other sessions' decode windows run between this read's chunks (on the same thread)
    bool others = false;                 ///< other sessions are decoding: their windows go on after this read
    const int32_t* next_tokens = nullptr;///< optional: tokens of the next grid chunk right after tokens[0..n_tokens) for prefetch
    int next_n = 0;                      ///< count of tokens at next_tokens (0: none)
    const PrefillImageSpan* images = nullptr; ///< optional: sorted image blocks inside [pos, pos + n_tokens)
    int n_images = 0;                    ///< count of image blocks in `images`
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// The canonical prompt chunk: a batch admission reads its prompt in chunks that end at multiples of it (absolute
    /// positions) or at the read's end, each on a worker thread beside the other sessions' decode windows, so the model's
    /// prefill_chunk makes its card current itself and shares no scratch with decode windows; 0: reads stay exclusive.
    virtual int prefill_window_rows() const { return 0; }
    /// Chunk grid of a batch admission while no other slot is actively decoding (still bounded for BYIELD). Defaults to
    /// prefill_window_rows(); streaming-MoE models can return a wider chunk here so solo reads on slots >= 1 do not
    /// stream their RAM expert tier twice as often.
    virtual int prefill_alone_rows() const { return prefill_window_rows(); }
    /// The fewest rows a chunk of that grid holds; a shorter first or last one is read with its neighbor (a model whose
    /// prompt path computes a short chunk in another precision). 0: the first and last chunks are what the grid leaves.
    virtual int prefill_alone_min_rows() const { return 0; }
    /// The fewest rows of such a chunk that read beside the windows; a shorter chunk is read on the serving thread between
    /// rounds (a model that reads it as decode windows on the windows' scratch).
    virtual int prefill_beside_rows() const { return 1; }
    /// The fewest rows of a read beside running slots that goes in chunks between their rounds; a shorter read is one
    /// part (it stalls the running slots about as long as a chunk and its windows would). 0: every read follows the grid.
    virtual int64_t prefill_between_min_rows() const { return 0; }
    /// A text read can return at a committed boundary, keeping the session's KV, running state and draft context.
    virtual bool prefill_yieldable() const { return false; }
    /// True when prefill_chunk accepts mixed text + PrefillImageSpan blocks in a single call.
    virtual bool prefill_mixed_images() const { return false; }
    /// False: every part of a read costs a pass over experts in RAM or in the file, seconds however few tokens it has, so a prompt with
    /// pictures does not stop at its last picture for a checkpoint of its own; the turn's checkpoint is the one the chat goes on from.
    virtual bool prefill_media_stops() const { return true; }
    /// Preferred token span when coalescing mixed text + image blocks (0: engine default).
    virtual int prefill_mixed_chunk_rows() const { return 0; }
    /// The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows.
    virtual int batch_rows() const { return 0; }
    /// The rows one batch window may hold: what decode_batch accepts. A model whose packing cap (batch_rows) can move between
    /// a round's planning and its window returns the larger one here.
    virtual int batch_capacity() const { return batch_rows(); }
    /// The rows a round of `slots` running windows fills at most: a model whose rows cost more than drafts return when many
    /// slots run returns fewer (with one row a slot, no slot drafts). Past batch_rows() the round runs several windows of at
    /// most batch_rows() rows each.
    virtual int round_rows(int slots) const {
        (void) slots;
        return batch_rows();
    }
    /// The most rows at or below `rows` a window of this model runs from a graph captured ahead (at least the slots' one
    /// row each when `rows` holds them): the planner trims draft rows down to it, so a round never captures. `rows` itself:
    /// every row count is captured ahead, or captures on first use.
    virtual int window_rows_class(int rows) const { return rows; }
    /// False: the draft policies price a window's rows by a fixed model, not by the wall-clock time rounds took, so the window
    /// widths a request runs (and with them everything counted in windows) do not vary with timing. True: measured.
    virtual bool timed_windows() const { return true; }
    /// True: the engine shapes this model's rounds by what they measured (serve's batch_plan.hpp). When routed_experts() is
    /// non-zero, DraftCost prices each draft row against a fitted single-window cost model (superseding group splitting and
    /// whole-round draft switching); otherwise GroupPolicy cuts rounds into groups and SpecPolicy toggles drafts per round.
    /// False keeps main's rounds: one group up to batch_rows(), the cheapest a row where one wide window reads the weights
    /// once, and drafts every round (a model whose windows' bits depend on its drafter having seen every window keeps false).
    virtual bool measured_rounds() const { return false; }
    /// A model whose batch rounds of `slots` running slots always draft and give every slot its whole draft window within
    /// round_rows(): no round without drafts, no per-slot or per-round draft share below what round_rows() holds.
    virtual bool full_draft_windows(int slots) const {
        (void) slots;
        return false;
    }
    /// The routed experts a layer has and a token picks (0, 0: a dense model), for the round's draft cost model.
    virtual std::pair<int, int> routed_experts() const { return {0, 0}; }
    /// The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the
    /// model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows total at most
    /// batch_rows().
    virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        for (int i = 0; i < n; ++i)
            if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    /// True when this session's decode_batch can overlap two disjoint microbatches across a 2-card layer split:
    /// decode_batch_stage0 runs on card 0 (main thread) while decode_batch_stage1 of an earlier microbatch runs
    /// concurrently on card 1 (worker thread). Default false: standard serial decode_batch.
    virtual bool split_pipeline_capable() const { return false; }
    /// True when the drafter lives on card 1 (head card) rather than card 0,
    /// so draft_batch runs while card 1 is idle before launching the next microbatch's stage 1.
    virtual bool split_pipeline_draft_on_stage1() const { return false; }
    /// True when the batch check may run its overlapped pass on these sessions: decode_batch_stage0 of one call on the
    /// calling thread while decode_batch_stage1 of the call before it (other sessions) runs on a second thread.
    virtual bool split_pipeline_overlap_check() const { return false; }
    /// Stage 0 of a 2-card split-pipelined batch (card 0: reserve, stage, layers [0, cut), hand-off out) over n >= 1
    /// distinct sessions of this model (this one first).
    virtual Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        (void) sessions; (void) reqs; (void) n;
        return {Status::NotImplemented, "split pipeline not supported"};
    }
    /// Stage 1 of a 2-card split-pipelined batch (card 1: hand-off in, layers [cut, L), head, take, draw, sync) for
    /// the group that just finished decode_batch_stage0. May run on a dedicated worker thread concurrently with
    /// decode_batch_stage0 or card-0 drafting of a disjoint microbatch.
    virtual Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        (void) sessions; (void) reqs; (void) n;
        return {Status::NotImplemented, "split pipeline not supported"};
    }
    /// Marks whether another microbatch's card-1 stage 1 is concurrently in flight, so card-0 drafting skips
    /// card-1 work that stage 1 owns.
    virtual void set_split_pipeline_overlap(bool) {}
    /// Before each batch round, with the `running` slots about to run (this one among them, the first): the model's upkeep
    /// between rounds (an expert tier that follows what the slots route); a failure ends the round.
    virtual Result round_begin(int running) {
        (void) running;
        return {};
    }
    /// After the batch rounds' last decode_batch over sessions[0..n) (this one first; a lone decode_window, n = 1) and before
    /// any of them drafts: the rows each window keeps (its accepted drafts and the pick after them, fewer where its request
    /// ended). A model that settles a window's state at once (a verifier that rolls the rejected rows back) does it here;
    /// the default leaves it to the next window's position.
    virtual Result decode_kept(ModelSession* const* sessions, const int* kept, int n) {
        (void) sessions; (void) kept; (void) n;
        return {};
    }
    /// Takes the memory the session will hold (expert tiers), so the first request does not wait for it.
    virtual Result prepare() { return {}; }
    /// Called once on the first session when a request finishes with no slot still decoding.
    virtual void between_requests() {}
    /// The prompt is read: workspaces a part kept with `more` go back.
    virtual void end_prompt() {}
    /// Another admission's prompt read follows at once (until the next end_prompt): buffers the read holds may stay for it.
    virtual void admissions_follow(bool more) { (void) more; }
    /// A logit bias (device copy, n_vocab floats) for the next draws; null clears it.
    virtual Result set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }
    /// The control vector the engine loaded (`--control-vector-scaled`): the requests from here run with it (`on`) or
    /// as the stock model. Called between requests, before the prompt is read; a model without one ignores it.
    virtual void set_control_vector(bool on) { (void) on; }
    /// Whether the control vector is a switch the engine sets per prompt: a prompt is read without it, prompt_switch_score at
    /// its last token decides (above 0: read again with it), and the conversation keeps what was decided.
    virtual bool has_prompt_switch() const { return false; }
    /// The switch's score for a prompt that ends in `token` at `pos`, everything before it read without the vector. The
    /// session stays as it was: the first window runs `token` again.
    virtual Result prompt_switch_score(int32_t token, int64_t pos, float& score) {
        (void) token; (void) pos; (void) score;
        return {Status::NotImplemented, "this model has no per-prompt switch"};
    }
    /// The strength of the loaded steering vectors for the requests from here on; null: the one the engine started with.
    /// Called between requests, before the prompt is read. A model without any refuses every strength but 0.
    virtual Result set_steering(const float* scale) {
        if (scale == nullptr || *scale == 0.0f) return {};
        return {Status::NotImplemented, "focus: the engine was started without a steering file (XOLOTL_STEER)"};
    }
    /// Whether a slot's request may carry a logit bias beside other slots' windows (each slot's own bias applies to its windows).
    virtual bool slot_logit_bias() const { return false; }
    /// Draws the token of row `row` of the last decoded window again under optional packed bitmask `allow_mask`
    /// (`(n_vocab + 31) / 32` words; bit 0 bans) and optional per-token `bias` (`n_vocab` floats, overriding the
    /// session's active logit bias for this draw; pass `nullptr` to keep it).
    virtual Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) { (void) row; (void) allow_mask; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows a decode window may hold; 1 when the session drafts nothing.
    virtual int max_window() const { return 1; }
    /// The rows a teacher-forced verify window (ppl= / score=) may hold, including all rows copy_logits() can read;
    /// defaults to max_window().
    virtual int max_verify_window() const { return max_window(); }
    /// True when the last decode_window ran uncaptured: its time is not what a window of its shape costs.
    virtual bool window_cold() const { return false; }
    /// The running totals behind a window's time (core/window_parts.hpp); false when the model keeps none.  The
    /// default reports the shared window clock (core/window_clock.hpp), so every model reports its window's parts.
    virtual bool window_parts(core::WindowParts& parts) const { core::window_clock::fill(parts); return true; }
    /// Host milliseconds the last decode_window spent capturing and instantiating CUDA graphs; its time less these is what
    /// a window of its shape costs once captured.
    virtual double window_capture_ms() const { return 0.0; }
    /// Totals for adaptive copies into the devices that run layers, evictions to RAM, and the copy worker.
    virtual core::DecodeHostTiming::AdaptStats decode_adapt_stats() const { return {}; }
    virtual int prompt_fold_window() const { return 1; }
    /// With prompt folding on, how many rows before a fresh turn checkpoint already use the same verify windows.
    virtual int64_t prompt_fold_turn_limit() const { return 0; }
    /// The most rows a decode window starting at `pos` may hold, so that it ends at a position where the session changes
    /// state between windows (0: no limit). Only drafted windows are shortened; a row gives the same bits in any window.
    virtual int window_limit(int64_t pos) const { (void) pos; return 0; }
    /// For a drafter that sets its windows' length itself (a stop rule in its chain): the rows of the next window over its
    /// drafts `chance[0..n)` (one plus the drafts it keeps); the draft policy then only weighs a lookup proposal against
    /// them. 0: the policy picks the length from the drafts' stated chances.
    virtual int own_window(const float* chance, int n) const { (void) chance; (void) n; return 0; }
    /// Whether the engine may fill a window with host-supplied drafts (prompt-lookup via CommonOptions::suffix_draft,
    /// or grammar-forced continuations via Guard::refine_drafts) in place of or after the drafter's: any window's rows
    /// are verified the same way, so only speed changes. Sessions returning false receive grammar draft pruning only
    /// by design, never forced appends.
    virtual bool copy_drafts() const { return false; }
    /// Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window
    /// before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// A hook the next draft_begin may run once its kernels are launched, before it waits for them (the engine's commit
    /// bookkeeping and the tokens' output then run in the drafter's shadow); null clears it. The engine runs the hook
    /// itself after draft_begin when the session did not.
    virtual void set_draft_launch_hook(const std::function<void()>* hook) { (void) hook; }
    /// draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where
    /// the model can; each session's draft_end then reads its own.  The default starts each in turn.
    virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        for (int i = 0; i < count; ++i)
            if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    /// Whether draft `j` (from 0) of `n` can be in the next window, from the chances of drafts 0..j (the later ones not
    /// known yet).
    using DraftNeed = std::function<bool(const float* chance, int j, int n)>;
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`. A
    /// session that makes its drafts in turn may stop before the first draft `need` rules out (when set): no window
    /// would verify it, so only its time is at stake.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) { (void) ids; (void) conf; (void) max_n; (void) n; (void) need; return {Status::NotImplemented, "this model has no drafter"}; }
    /// Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to the host `out` (xolotl/kernels/logprobs.hpp).
    virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The logits of row `row` of the last decoded window (n_vocab floats).
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now,
    /// left at -1 by a session with no cache to lend (it answers ok and SLEEP goes on to the driver). Without this the
    /// model cannot sleep.
    virtual Result set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and
    /// images too; its VRAM use is resized to that now. The slots it holds now.
    virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which
    /// a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the checkpoint's
    /// bytes, the same list whatever the position) with the stream the session works on: the shared engine copies them
    /// (xolotl/core/checkpoint_transfer.hpp).  `save`: a checkpoint is about to be taken at `pos`; the session brings its
    /// state to `pos` first, or refuses.
    virtual size_t running_bytes() const { return 0; }
    virtual Result running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    /// The regions of running_state() hold a checkpoint's bytes again, `head` (its size as running_state gave it) the host
    /// part saved with them: the session's own record of them follows.
    virtual Result running_restored(int64_t pos, const uint8_t* head) { (void) pos; (void) head; return {}; }
    /// The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's
    /// `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked
    /// out of VRAM takes along; a store cuts it at any position, so restore takes what a cut left.
    virtual size_t cells_bytes(int64_t positions) const { (void) positions; return 0; }
    virtual size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse*) const {
        return cells_bytes(positions);
    }
    virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// An untiered park can fund its fresh capture with this many interchangeable full segments.
    virtual size_t park_cells_bytes(int64_t positions, size_t& full_segments) const {
        full_segments = 0;
        return cells_bytes(positions);
    }
    virtual std::vector<size_t> park_prefault_sizes(int64_t) const { return {}; }
    virtual Result save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool*) {
        return save_cells(kv, positions);
    }
    virtual bool reuses_restored_cells() const { return false; }
    /// Reuse only buffers physically restored into this session, bounded by the first subsequent rewrite.
    virtual Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                     core::ConversationKvReuse&, size_t* reused_bytes) {
        if (reused_bytes) *reused_bytes = 0;
        return save_cells(kv, positions);
    }
    virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The positional state below `positions` copied device to device from `from`, another session of this model whose
    /// cells below `positions` hold the conversation to continue; copies_cells() says whether the model does.
    virtual bool copies_cells() const { return false; }
    /// Check source eligibility without changing either session or issuing device work.
    virtual bool can_copy_cells_from(const ModelSession&, int64_t) const { return copies_cells(); }
    virtual Result copy_cells_from(ModelSession& from, int64_t positions) { (void) from; (void) positions; return {Status::NotImplemented, "this model copies no cells"}; }
    /// Copy an idle conversation's committed end, including its running state. Never used for a decoding source.
    virtual int64_t idle_copy_limit() const { return 0; }   ///< largest suffix the normal read takes through decode windows
    virtual Result copy_idle_end(ModelSession&, int64_t) { return {Status::NotImplemented, "this model copies only checkpoints"}; }
    /// Whether the session gives its cells where they are (cells_source) and takes them from a disk read that left them
    /// in its files (restore_cells_read): a conversation RAM does not admit whole then goes to and from the disk tier a
    /// buffer at a time.
    virtual bool streams_cells() const { return false; }
    /// What save_cells would copy, as readers of the session's own buffers (no copy now); the session stays as this
    /// leaves it while `kv` is read, on the thread of this call.  A layer whose readers reach a buffer other sessions
    /// write as they decode says so (ConversationKvSource::shared): the others' windows wait for such a read.
    virtual Result cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// restore_cells from a disk read that left the cells in its files (`shapes`: the layers as restore_cells takes them,
    /// with empty buffers), each piece copied into the session as it arrives.
    virtual Result restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv, int64_t positions) { (void) shapes; (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The tokens the session holds from now on, position by position (a restored conversation's).
    virtual Result set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }
    /// Conversations shorter than this are cheaper to read again than to keep on disk.
    virtual int64_t disk_min_tokens() const { return 8192; }
    /// Positions per pooled indexer row in the conversation disk store (1 when the model has no pooled rows).
    virtual int64_t disk_row_cells() const { return 1; }
    /// Names what the start mixed into the model file's weights (0: nothing).  A saved conversation's state is that of
    /// these weights, so the disk cache of one mix is never read under another.
    virtual uint64_t weights_identity() const { return 0; }
    /// The routed experts of decode so far: `lookups` the main card or the CPU served, `hits` the main card's share of
    /// those, `offloaded` what a bus copy or another card served, `files` those of `lookups`
    /// read from the file.
    struct ExpertCounts { int64_t hits = 0, lookups = 0, offloaded = 0, files = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    /// The experts each GPU holds now (CUDA ordinal, slots, their VRAM bytes); empty without routed experts.
    struct CardExperts { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    virtual std::vector<CardExperts> experts_by_card() const { return {}; }
    /// Share of routed experts currently off all GPUs (0 when every expert is on a card).
    virtual double off_card_expert_share() const { return 0.0; }
    /// The VRAM the session's KV cache maps now on each card it uses (CUDA ordinal, bytes); empty when the session does
    /// not say.
    struct CardKv { int device = 0; uint64_t bytes = 0; };
    virtual std::vector<CardKv> kv_by_card() const { return {}; }
    /// The KV pages each card holds that no session maps: a --kv-pool floor's free pages (core::KvReservoir::free_bytes).
    /// The model's whole count, the same from any of its sessions; empty without a floor.
    virtual std::vector<CardKv> kv_unmapped_by_card() const { return {}; }
    /// The server's expert map (core/expert_map.hpp): the 576 cells over `total` pairs (core/expert_map.hpp), each one's home (core::ExpertHome) and its
    /// decode lookups since the last call; the first call starts the counting. False without routed experts.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// A dense model's weights as the server's map (core::weight_map_build): `total` bytes of its layers, kExpertMapCells
    /// cells each with its home (core::ExpertHome) and a count of 0. False for a model with routed experts.
    virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Facts for the engine's INFO lines once the session is prepared: `key=value` words.
    virtual std::string info_words() const { return {}; }
    /// The shared KV pool (core/kv_pool.hpp): a session that backs its per-position cells from one pool as its conversation
    /// grows reaches the whole context while the pool has room. Backs the cells of `positions` positions: Refused, with
    /// nothing changed, when the pool is short. A session whose caches are its own, sized at start, has them already.
    virtual Result kv_back(int64_t positions) { (void) positions; return {}; }
    /// Gives the pool back the cells past `positions` (0: the conversation left the card).
    virtual void kv_trim(int64_t positions) { (void) positions; }
    /// The pool's figures for the log, empty without a pool: its bytes, what is free and what this session backs.
    virtual std::string kv_pool_line() const { return {}; }
    /// The device bytes the model's experts want beyond what the cards have free once this session's cells back
    /// `positions` positions: experts (an expert tier's slots, expert copies) that gave their room to caches, or that the
    /// grow would send back; 0 when none. While it is above 0, idle conversations leave VRAM before the session backs
    /// them (kv_back): cached KV gives way to experts.
    virtual uint64_t kv_room_wanted(int64_t positions) { (void) positions; return 0; }
    /// The device bytes a prompt read of `tokens` tokens wants beyond what the cards have free for buffers of its own; 0
    /// when none. Without them the read borrows from the experts (and gives them back after it), so while it is above 0
    /// idle conversations leave VRAM before the read starts, as for kv_room_wanted.
    virtual uint64_t prompt_room_wanted(int64_t tokens) { (void) tokens; return 0; }
    /// Between windows, once caches gave room back: the experts take what is free.
    virtual void kv_room_take() {}
    /// An elastic KV's ceiling (core/elastic_kv.hpp): the positions the session can back before the expert cache would go below
    /// the slots a prompt chunk needs; -1 without an elastic KV.
    virtual int64_t kv_ceiling() { return -1; }
    /// True when an elastic-KV session backs cells past its start base.
    virtual bool kv_above_base() const { return false; }
    /// Trim an elastic KV down to at least `keep` positions (0: down to its start base) and return freed VRAM to the expert
    /// tier. Returns the positions given back (0 without an elastic KV or when already at or below the target).
    virtual int64_t trim_kv(int64_t keep) { (void) keep; return 0; }
    /// The VRAM reply line of the last set_vram_reserve or set_low_memory when the model writes its own (with what it
    /// lent and could lend); empty: the shared server writes its short line.  Taken once.
    virtual std::string take_vram_line() { return {}; }

    /// Windows: between requests, give back the commit WDDM charged for the GPU allocations made since the last sweep.
    virtual void vram_commit_sweep() {}
    /// An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block), and its grid of
    /// merged tokens when the model places rows by it (else {0, 0}). Rows with no vision support leave the default.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// For a model whose encoder reads the shared preprocessor's patches (xolotl/vision/preprocess.hpp and video.hpp):
    /// one picture's [n][768] or one two-frame video group's [n][1536] patch rows, in merge order, of a w x h canvas,
    /// to n / 4 embedding rows.  What lets the server send it video.
    virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
        (void) patches; (void) w; (void) h; (void) rows;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_patches() const { return false; }
    /// For a model that reads video through its own processor instead (reads_video): the video file at `path` sampled
    /// at `fps` frames a second (0: the rate the model's processor names), at most `max_frames`, encoded a two-frame group at a time: `group(rows, n)` takes each
    /// group's `n` rows (false: stop, with the writer's error); `groups`, `grid` and `times` (each group's time in
    /// seconds, as the model's prompt writes it) describe what was given.
    virtual Result encode_video(const std::string& path, double fps, int max_frames,
                                const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                ImageGrid& grid, std::vector<double>& times) {
        (void) path; (void) fps; (void) max_frames; (void) group; (void) groups; (void) grid; (void) times;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_video() const { return false; }
    /// The sessions' positions to keep while encoding pictures, indexed by slot. The encoder may borrow spare KV
    /// backing; active sessions also keep room for their next window.
    struct ImageKvHold { int64_t positions = 0; bool active = false; };
    virtual void images_begin(const std::vector<ImageKvHold>& holds) { (void) holds; }
    /// A request's pictures are encoded: the encoder gives its memory back.
    virtual void images_done() {}
    /// Feeds `n_rows` embedding rows (from encode_image) at positions pos.. instead of token embeddings; `grid` as
    /// encode_image gave it.
    virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid,
                                      const PrefillCallbacks& = {}) {
        (void) rows; (void) n_rows; (void) pos; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// Rows that are given their places: `tokens` [n], -1 where `rows` [n][n_embd] holds the row itself (null: no such row), and `places`
    /// [n][3], the rope position of each (time, down, across). Text after them goes on from rope position `next`.
    virtual Result prefill_placed(const int32_t* tokens, const float* rows, int n, int64_t pos, const int32_t* places, int64_t next) {
        (void) tokens; (void) rows; (void) n; (void) pos; (void) places; (void) next;
        return {Status::NotImplemented, "this model takes no placed rows"};
    }
};

/// A model and its sessions.  Its start runs in three steps (ModelAdapter::start): the model's plan, the one pass that
/// places every byte the plan queued (core::place_start), and the model's attach.
class LoadedModel {
public:
    virtual ~LoadedModel() = default;
    virtual const ModelDesc& desc() const = 0;
    /// The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands).
    virtual int64_t context() const { return 0; }
    /// Everything the model will hold is decided and allocated, in the order its sizing depends on (its weights, then what
    /// is sized from the memory left: caches, tiers, prompt stages), and every byte it reads is queued in `reads`; no byte
    /// is placed.  The model makes its req.sessions sessions here, into `sessions`, when what it sizes from the memory left
    /// must see their state; else in attach().
    virtual Result plan(const LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
    /// Once every queued byte has landed: the model connects what the reads filled (prompt stages, copies made from the
    /// weights, checks of what was placed) and makes its sessions if plan() did not; they are then ready to run.
    virtual Result attach(const LoadRequest& req, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;
    /// The model's gpu-mode peer (model/peer_hooks.hpp); null for a model that runs no peer.
    virtual PeerHooks* peer() const { return nullptr; }
    /// Card `card`'s part of a several-card run once loaded (0 = the main card), for the start line after the load
    /// (model/multi_gpu.hpp gpu_parts_line): the peer's report when the model has one; empty: nothing to say.
    virtual std::string gpu_report(int card) const { return peer() ? peer()->peer_report((size_t) card) : std::string(); }
};

/// A started model and its sessions.
struct Started {
    std::unique_ptr<LoadedModel> model;
    std::vector<std::unique_ptr<ModelSession>> sessions;
};

/// The texts of the model's own tokens in the pack's vocabulary (a name may hold one `*` for a suffix that differs between files): the defaults of --eos-ids, --turn-token, --image-pad-id,
/// and a video group's pad ("" for a model that reads no video).
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role word after `turn` that opens the model's own reply (empty: the turn token opens no reply).
    std::string reply_role;
    /// The role word after `turn` that opens a system turn (empty: none known): leading system turns are one system prompt.
    std::string system_role;
};

class FlagArgs;
struct FlagRow;     // flag_table.hpp
struct MemoryAsk;   // memory_plan.hpp
struct MemoryPlan;
struct FlagValue;

class Live;            // model/live.hpp
struct LiveRequest;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    /// The model a start runs, before its plan; null for a model with its own start (run()).
    virtual std::unique_ptr<LoadedModel> make_model() const { return nullptr; }
    /// The start: the model's plan, the bytes it queued announced as the start's total and placed in one pass, its attach;
    /// then the load bar ends.
    Result start(const LoadRequest& req, Started& out) const;
    /// The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the
    /// start refuses when one is missing. Empty for a pack the engine ships no profile for.
    virtual std::vector<std::string> shipped_profiles(const std::string& /*key*/) const { return {}; }
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs start()'s sessions.
    virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
        (void) o; (void) cards;
        return std::nullopt;
    }
    /// The KV cache formats --kv takes, default first, experimental ones marked: the one list the model's flag check, the
    /// plan answer and the bench read. Empty for a model that takes no --kv.
    virtual KvFormats kv_formats() const { return {}; }
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    /// The most slots the model batches: each slot's window takes at least one row of a batch window. A start asking for
    /// more (--max-running) is refused; a model of one slot takes no slot flag.
    virtual int max_slots() const = 0;
    /// Whether a served start with these flags backs its slots from the model's KV pool (continuous.md): it then runs every
    /// request in a slot, --max-running of them (vLLM's max_num_seqs, 1 when unset). False: a start whose sessions hold
    /// their own cells (--kv-resident, a layer split), which serves one request at a time in its solo
    /// session unless --max-running asks for more slots.
    virtual bool pooled_slots(const program::CommonOptions& o) const {
        (void) o;
        return false;
    }
    /// Whether a start with these flags may read a prompt on a worker thread beside other slots' windows (its sessions'
    /// prefill_window_rows above 0 and prefill_beside_rows within it). Batched serving then loads every kernel at start
    /// (a lazy load on that thread can wait on a window kernel that waits on the load); a model that reads between
    /// windows or alone keeps lazy loading, so its start loads what one slot's start loads.
    virtual bool reads_beside(const program::CommonOptions& o) const {
        (void) o;
        return true;
    }
    /// Whether every cuBLAS handle the model makes runs on a workspace of its own: cublasSetWorkspace after the handle's
    /// last cublasSetStream, which resets a handle to the default pool. The start then shrinks the default pool each
    /// handle allocates at creation, which such a model never uses.
    virtual bool blas_own_workspaces() const { return false; }
    /// Requested CUDA stack bytes per thread; zero leaves the driver default alone.
    virtual size_t kernel_stack_limit_bytes() const { return 0; }
    /// What the model runs with several cards: the most cards each mode takes, 0 for a mode it does not run.
    virtual program::GpuModes gpu_modes() const = 0;
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule. `ignore_merges`: a piece that is itself a
    /// vocabulary entry is that token, not merged from its bytes (Hugging Face BPE's ignore_merges; llama.cpp ties it to
    /// the pre-tokenizer too).
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
        bool ignore_merges = false;
        /// SentencePiece's BPE with byte fallback (program::Tokenizer::set_sentencepiece).
        bool sentencepiece = false;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    /// Every pre-tokenizer the model's packs may name (the pack's tokenizer.json says which); the first one is `pretokenizer()`.
    virtual std::vector<PreTokenizer> pretokenizers() const { return {pretokenizer()}; }
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// Pack-aware tool form (for models whose special tags carry a pack-specific suffix); defaults to tool_form().
    virtual program::grammar::ToolForm tool_form(const core::ModelFile& /*file*/) const { return tool_form(); }
    /// Where the model's reply holds its thinking, for the grammar guard (the default: a <think> block).
    virtual program::grammar::ReplyForm reply_form() const { return {}; }
    /// Pack-aware reply form; defaults to reply_form().
    virtual program::grammar::ReplyForm reply_form(const core::ModelFile& /*file*/) const { return reply_form(); }
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Stores a flag of this model's own (the flag table says which models take a flag; the program stores the ones the
    /// common options hold). `value` is what the table read for it; a Custom flag reads its own from `args`. False
    /// when the flag is not this model's to store. `code`: an exit code for a bad value.
    virtual bool apply_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) row; (void) value; (void) args; (void) o; (void) code;
        return false;
    }
    /// --live: the small models around this one, made before it is loaded (model/live.hpp). Null with `err`.
    virtual std::unique_ptr<Live> make_live(const LiveRequest& ask, std::string& err) const;
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
    /// The dry run of the start `ask` describes (memory_plan.hpp): every byte it would place on each card and in host RAM,
    /// sized by the rules the start sizes by, from the pack's meta and index sections alone. A model without one sets
    /// `out.reason` (the default).
    virtual void plan_memory(const MemoryAsk& ask, MemoryPlan& out) const;
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists. `file_arch`: the name the adapter is found
/// by when it is not its own arch() - a pack converted from another tool's file keeps that file's architecture name;
/// the adapter still reports its own, which the flag table, the plans and the start key by.
void register_adapter(std::unique_ptr<ModelAdapter> a, const char* file_arch = nullptr);
/// Null when no adapter has that architecture.
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// Why no adapter serves `arch`: a Xolotl model this build left out (what the build holds and the option that adds
/// it), or an architecture Xolotl does not have.
std::string unavailable_architecture(const std::string& arch);
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace xolotl::model
