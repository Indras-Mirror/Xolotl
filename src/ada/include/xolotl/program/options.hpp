// xolotl/program/options.hpp - the `xolotl generate` flag set, resolved into one struct.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/model/flag_defaults.hpp"
#include "xolotl/model/multi_gpu.hpp"
#include "xolotl/model/rope_flags.hpp"
#include "xolotl/model/route_flags.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/program/gpu_select.hpp"

namespace xolotl::program {

/// The context of every model without --max-context.
inline constexpr int64_t kDefaultContext = model::flag_default::max_context;
static_assert((uint64_t) model::flag_default::ram_reserve_mib << 20 == xolotl::platform::kDefaultRamReserveBytes,
              "--ram-reserve-mib starts at the platform's own reserve");

/// The flags every model takes.
struct CommonOptions {
    virtual ~CommonOptions() = default;
    std::string model;                ///< --model: the .xolotl file every loader reads from
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = model::flag_default::max_new;
    int64_t max_context = kDefaultContext;
    /// `--stall-seconds N`: how long a served request's heartbeat (tokens, prompt chunks, verify windows) may stand
    /// still before the engine is ended so the server starts it again, instead of a spin kernel holding the GPU
    /// forever.  A prompt layer that reads its experts from the pack can take longer than a decode step, so a pack
    /// that spills raises it (#1076).  0 = never.
    int stall_seconds = model::flag_default::stall_seconds;
    bool greedy = true;
    uint64_t seed = (uint64_t) model::flag_default::seed;
    int top_k = model::flag_default::top_k;
    float top_p = (float) model::flag_default::top_p;
    float temperature = (float) model::flag_default::temperature;
    /// The files the source tensors are read from: the model file, which serves them as a GGUF.
    std::vector<std::string> native_shards;
    int pool_workers = model::flag_default::pool_workers;   ///< >0 = the user's worker count; otherwise the start-up pick
    /// The pool's core layout; the start-up pick unless given
    xolotl::kernels::cpu::PoolAffinity pool_affinity = xolotl::kernels::cpu::PoolAffinity::Auto;
    /// CS-T `--resident-budget-gib N`: the resident mode with a RAM budget - the N GiB of experts the GPU cache does
    /// not hold that the expert profile ranks hottest are copied into RAM, the rest are read from the files in place
    /// (the GGUF shards when the model file has no experts section).  0 = the whole complement (--resident-experts).
    uint64_t resident_budget = 0;
    /// Slots of VRAM-resident experts.  **0 = off, and off is the default.**  Switching the cache on moves work off the
    /// CPU pool (the model's hit kernel).
    int expert_cache = model::flag_default::expert_cache;
    /// Multi-GPU: the VRAM a card after the main one leaves free
    int peer_reserve_mib = model::flag_default::peer_reserve_mib;
    bool peer_reserve_given = false;  // honour an explicit reserve even when it equals the default
    std::vector<int> peer_reserves_mib; ///< --gpu order, excluding the main card
    int peer_reserve_for(size_t peer) const {
        return peer < peer_reserves_mib.size() ? peer_reserves_mib[peer] : peer_reserve_mib;
    }
    bool no_prompt_skip = false;  ///< --no-prompt-skip: every prompt row through every layer
    std::string kv;               ///< --kv: the KV storage, as each model names it (empty: the model's default)
    /// --ablate FILE: an external direction bank applied at inference time by the models that take it.
    std::string ablate_file;
    /// --live: the small models of a live conversation in sound and pictures beside the text requests (model/live.hpp).
    std::string live_senses, live_voice;
    int live_gpu = -1;                ///< --live-gpu: the card they stand on, as --gpu numbers them (-1: the last one of --gpu)
    int64_t live_context = 32768;     ///< --live-context: that conversation's positions
    /// --rope-scaling, --rope-scale, --yarn-* ...: taken by the models that extend their context (xolotl/model/rope_flags.hpp)
    xolotl::model::RopeFlags rope;
    /// --route-tail-skip, --route-prior: taken by the mixture-of-experts models (xolotl/model/route_flags.hpp)
    xolotl::model::RouteFlags route;
    /// --kv-resident N: K/V streaming, N cells of each attention layer in VRAM and the rest in page-locked RAM (0: all in
    /// VRAM), for the models that take it
    int64_t kv_resident = model::flag_default::kv_resident;
    /// --ple-io direct|ram: how the n-gram table is read (direct = unbuffered SSD reads, ram = memory-mapped in RAM),
    /// for the models with an n-gram table
    std::string ple_io = model::flag_default::ple_io;
    int diag_rows = model::flag_default::diag_rows;
    /// --diag-gpu-cut N: diagnostic, a two-card split's second card from layer N on, whatever the shares give (0: off)
    int diag_gpu_cut = model::flag_default::diag_gpu_cut;
    /// The engine's expert profile for the model (--expert-profile, else data/profiles/<key>.prof, cli::profile_key),
    /// or the --expert-profile-save file a start places from; empty means none.  A profile decides residency by routing
    /// frequency instead of by first use.
    std::string expert_profile;
    /// --vram-reserve-mib: the VRAM the main card leaves free, read once --vram-reserve-mib is given; unset, each model
    /// takes its own default (models/vram_reserve.hpp).
    int vram_reserve_mib = model::flag_default::vram_reserve_mib;
    bool vram_reserve_given = false;   // --vram-reserve-mib on the command line (no smaller automatic reserve)
    /// --grammar on|off: a request's "grammar" key is enforced on the sampled tokens (the vocabulary is read from the
    /// pack at start).  Off: the key is ignored and the decode loop pays one pointer test per window.
    bool grammar = false;
    /// --script-filter off|auto|ban-cjk: suppress cross-lingual script leakage (CJK, Hangul, Kana, Cyrillic, Thai,
    /// Arabic) in replies without touching the hot path. off (default, exact): disabled; auto: -10.0 logit penalty on
    /// scripts absent from the prompt with adaptive unlock; ban-cjk: hard -inf ban on CJK/Hangul;
    /// ban-latin: -10.0 penalty on Latin letters when the last user turn has none, with Latin allowed
    /// inside inline code and fenced code.
    enum class ScriptFilter : uint8_t { off = 0, auto_mode = 1, ban_cjk = 2, ban_latin = 3 };
    ScriptFilter script_filter = ScriptFilter::off;
    /// --more-samplers on|off: --serve takes a request's tfs, typ, top_a, xtc, dyna and sm keys.  Off (the default)
    /// a request that sets one of them to more than off is refused, naming the flag.
    bool more_samplers = false;
    int64_t kv_floor = 0;              ///< --kv-pool: 0 (on) the KV pool grows and shrinks with its conversations; N tokens (or core::kKvFloorFull) of it are held from start and never trimmed
    /// --serve runs up to this many sequences at once, one token each per batch window (0 = off).  A request
    /// sent as `BGEN <slot> <max_new> ...` reads its prompt and its first token through the usual path, then
    /// continues in slot <slot> of the batch windows (`BT <slot> <id> [<id> ...]` lines, then `BDONE <slot> ...`).
    /// A served start runs --max-running slots, 1 when unset (ModelAdapter::pooled_slots).
    int batch = 0;
    /// --max-running N: the most requests a model that batches runs at once (vLLM's max_num_seqs; 0: unset, one). The
    /// model sizes its batch windows and slot buffers from it (model::batch_window_rows).
    int max_running = model::flag_default::max_running;
    bool resident_budget_given = false;  // --resident-budget-gib on the command line
    bool pool_affinity_given = false;    // --pool-affinity on the command line
    bool pool_workers_given = false;     // --pool-workers on the command line
    /// Stop when the model emits an end-of-turn token (the pack's own, or --eos-ids).
    bool stop_eos = false;
    /// --ram-reserve-mib: the RAM left free for the rest of the system (platform::ram_reserve); 0 turns the guard off.
    int64_t ram_reserve_mib = model::flag_default::ram_reserve_mib;
    std::vector<int64_t> eos_ids;
    /// --gpu, --gpu-mode, --gpu-share: the cards this run uses, what they do together and their shares (gpu_select.hpp);
    /// empty = GPU 0 alone.  --gpu-plan prints the choice and exits.
    std::string gpu, gpu_mode, gpu_share;
    xolotl::model::GpuCards gpus;      ///< the cards chosen, main first, with their mode and shares (set by cli::select_gpus)
    bool gpu_plan = false;
    /// --plan-reclaim-mib: memory --gpu-plan counts as free on top of the driver's figure, per card (a running server the
    /// planned start replaces holds it now)
    std::vector<GpuReclaim> plan_reclaim;
    std::string arch;                  ///< the --model file's architecture
    std::string ppl_base, ppl_out;     ///< --ppl-base, --ppl-out
    std::string model_name;            ///< the pack's community-row name from the model registry (empty when unknown), for --gpu-plan
    std::string quality_flags;         ///< the flags the quality gate starts this model with, for --gpu-plan
    std::string community_kv;          ///< the model registry's KV format for community rows, for --gpu-plan
    int quality_window = 1;            ///< the widest window the gate scores on this model (0: as the request asks)
    int plan_spec = 0;                 ///< the verify window this start would run, for --gpu-plan (0: plain decode)
    /// Speculative decoding with a verify window of this many tokens (the last accepted token and spec-1 drafts);
    /// 0 = plain decode.  `spec_oracle` drafts from a token file (the expected continuation, for the exactness test).
    int spec = model::flag_default::spec;
    bool spec_given = false;           ///< --spec on the command line
    /// The suffix drafter (prompt lookup): when the text being written repeats an earlier stretch of the context (code
    /// edits, quoted input, tool-call JSON) by at least this many tokens, a window may hold what followed it there instead
    /// of the drafter's drafts, where the draft policy expects it to pay (xolotl/spec/draft_policy.hpp).  Read by the models
    /// that take --suffix-draft; 0 = the drafter only.
    int suffix_draft = model::flag_default::suffix_draft;
    /// The MTP's own window cap (0 = --spec): with --spec 6 --mtp-max-t 4 the long windows come from suffix matches.
    /// Read by the models with an MTP; the serve INFO line reports it for every model.
    int mtp_max_t = model::flag_default::mtp_max_t;
    /// --reproducible: the decisions that otherwise follow measured times (the draft policy's window costs, the batch
    /// rounds' arms, the adaptive tier's steps, the prompt split's cut, the link speed the expert split plans with) use
    /// fixed costs, so greedy requests replayed one at a time repeat their text and expert placement.  For benchmarks.
    bool reproducible = false;
    std::string spec_oracle;
    int draft_experts = model::flag_default::draft_experts;   ///< --draft-experts N: the drafter's routed experts each stage keeps (0: all)
    int drafter_device = model::flag_default::diag_drafter_gpu;   ///< --diag-drafter-gpu N: the CUDA device it runs on (-1: the main card)
    bool diag_teacher = false;         ///< --diag-teacher: --spec-oracle's tokens go on whatever the picks
    bool diag_tier_frozen = false;     ///< --diag-tier-frozen: the VRAM tier keeps what it holds
    bool diag_sleep_refuse = false;    ///< --diag-sleep-refuse: a SLEEP is refused after the peer tiers sleep
    std::string diag_dump;                 ///< --diag-dump DIR: a model's per-layer tensors, off by default
    /// --diag-tier-ram / --diag-tier-vram: fixed expert-tier sizes
    int diag_tier_ram = model::flag_default::diag_tier_ram, diag_tier_vram = model::flag_default::diag_tier_vram;
    bool diag_serial_prompt = false;       ///< --diag-serial-prompt: an adapter model reads its prompt one decode step at a time
    std::string diag_logits;               ///< --diag-logits FILE: an adapter model writes the logits of each decoded row
    bool diag_batch_check = false;         ///< --diag-batch-check: the batch conformance check over --max-running N sessions (model/batch_check.hpp)
    bool diag_gpu_check = false;           ///< --diag-gpu-check: the several-GPUs conformance check over --tokens-file (model/gpu_check.hpp)
    bool diag_gpu_same = false;            ///< --diag-gpu-same: gpu-mode split with both stages on one GPU (split_same), the split's bitwise reference
    std::string diag_gpu_trace;            ///< --diag-gpu-trace FILE: the check writes its logits and picks there
    std::string diag_gpu_ref;              ///< --diag-gpu-ref FILE: the check compares its run with that trace
    std::vector<std::string> images;       ///< --image FILE ... with --image-at N: the picture's block goes before token N
    std::vector<int64_t> image_at;
    bool image_pad_given = false;
    int64_t image_pad_id = model::flag_default::image_pad_id;   ///< --image-pad-id: the prompt token that stands for a picture's rows (--serve)
    int64_t video_pad_id = -1;             ///< the token that stands for a video group's rows: the pack's own, -1 for none
    /// Stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    bool generates = true;             ///< false: this run produces no tokens (a model flag says so)
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests (--vision and
    /// --vision-external).
    bool vision = false;
    /// --vision (not --vision-external): the image encoder runs in this process on the model's GPU.  It reads the
    /// model file's `vision/mmproj` section in place; its weights stay in pinned host memory; each ENC command borrows
    /// expert-cache slots, encodes in them and refills them.
    bool vision_in_engine = false;
    /// --serve: how many conversation checkpoints to keep between requests (0 = every request reads its whole prompt
    /// again).  One is the GDN recurrence of the 36 layers, the QSA indexer tails and the PLE history (~118 MB of host
    /// RAM); the KV cache itself is positional and stays where it is.
    int prompt_cache = model::flag_default::prompt_cache;
    /// --serve: the page-locked RAM, in MiB, the checkpoints of every chain share (the solo session's and every batch
    /// slot's).  Held from the start; when the chains hold more than it fits, the least recently used checkpoint leaves.
    int64_t checkpoint_pool_mib = model::flag_default::checkpoint_pool_mib;
    int64_t conversation_cache_prefault_mib = model::flag_default::conversation_cache_prefault_mib;   // diagnostic bounded background park allocation
    int64_t conversation_cache_mib = model::flag_default::conversation_cache_mib;   // opt-in host RAM for independent conversations
    int conversation_cache_slots = model::flag_default::conversation_cache_slots;
    int64_t conversation_cache_min_free_mib = model::flag_default::conversation_cache_min_free_mib;
    /// --serve: park only conversations of at least N tokens (0 = park every one)
    int conversation_cache_min_tokens = model::flag_default::conversation_cache_min_tokens;
    int conversation_idle_seconds = model::flag_default::conversation_idle_seconds;   // 0: an idle conversation never expires
    /// --serve: the disk tier stores only conversations of at least N tokens (-1 = the model's own floor)
    int conversation_cache_disk_min_tokens = model::flag_default::conversation_cache_disk_min_tokens;
    /// --serve: the folder of the disk tier (the server names one inside the model cache folder): a conversation
    /// that leaves the session or the RAM cache, and every one the process holds when it ends, is written there and
    /// read back when a prompt starts with it, after a restart too (conversation_store.hpp)
    std::string conversation_cache_dir;
    /// byte budget of the disk tier, least recently used first; above 0 turns it on
    int64_t conversation_cache_disk_mib = model::flag_default::conversation_cache_disk_mib;
    /// --serve: the RAM, in MiB, the conversations on their way to the disk hold at one time (each is whole in RAM from
    /// its copy off the card until its files are written).  A conversation whose image is larger is not written.
    int64_t conversation_cache_disk_queue_mib = model::flag_default::conversation_cache_disk_queue_mib;
    /// --serve: which parked conversation leaves the RAM cache first when it is under pressure: Lru (the default,
    /// the oldest) or Value (the one expected to save the least prefill per MiB of RAM it keeps, weighted by how
    /// often it was reused and how long it has sat idle since)
    enum class ConversationEviction { Lru, Value };
    ConversationEviction conversation_cache_eviction = ConversationEviction::Lru;
    /// --serve: a prompt read from token 0 is also checkpointed at its first turn boundary - the end of the system
    /// prompt, which every chat of the same client shares - when that is at least N tokens (0 = never)
    int64_t prompt_cache_root = model::flag_default::prompt_cache_root;
    /// --serve: the token that opens a chat turn (the pack's own, or --turn-token).  The last one in a prompt is where the chat's
    /// history ends and the new assistant turn begins, which is the checkpoint the next request can reuse.
    int64_t turn_token = model::flag_default::turn_token;
    bool turn_token_given = false;
    /// The token of the role that opens the model's reply after turn_token (the template's TokenNames::reply_role; -1:
    /// none): a boundary that opens the reply is the new turn's header, never the chain's root.
    int64_t reply_role_token = -1;
    /// The token of the role that opens a system turn after turn_token (TokenNames::system_role; -1: none): the chain's
    /// root goes past a run of leading system turns, to the end of the last.
    int64_t system_role_token = -1;
    /// --serve (opt-in): the role token of a short turn the server puts right before the new assistant turn (the
    /// "system" of a trailing reasoning-effort turn).  When the turn before the last <|im_start|> opens with it,
    /// the checkpoint goes in front of that turn instead, so it holds the conversation and not the effort text.
    /// -1 = off (the checkpoint at the last <|im_start|>).
    int64_t tail_role_token = model::flag_default::tail_role_token;
    /// A flag on in this start that changes the model's output: the flag as typed and the warning line that says how.
    struct LossyFlag {
        std::string flag, effect;
    };
    /// Filled by the model's finish_flags; the start warns about each and --serve reports them (INFO lossy=).
    std::vector<LossyFlag> lossy;
};

}  // namespace xolotl::program
