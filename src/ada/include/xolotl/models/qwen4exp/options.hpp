// xolotl/models/qwen4exp/options.hpp - Flash-Next's flags on top of the common ones.
#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/program/options.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"

namespace xolotl::models::qwen4exp {

struct Options : CommonOptions {
    /// The forms the pack's weights are in, from its sections and its tensors' types (engine_run): the prompt path's
    /// readers and buffers follow them.
    bool native_dense = false;   ///< the dense projections are native GGUF blocks (no int8 copy)
    bool hc_bf16 = false;        ///< the hyper-connection matrices are BF16 (no int8 or FP8 copy)
    bool bf16_dense = false;     ///< a dense projection is a BF16 matrix (the prompt path's BF16 products need their buffer)
    /// The verifier's window rows, decided when the expert cache is sized (cache_size): the batch slots' whole draft
    /// windows (kernels::verify_window_rows) when that leaves every expert resident, else the most rows that do; 0
    /// before the decision.
    int window_rows = 0;
    /// The VRAM the start's batch-window graphs may take (Engine::warm_batch_graphs), decided with window_rows from what
    /// is left once every expert and the slots' context are placed; 0: none captured at the start.
    int64_t window_graph_bytes = 0;
    /// The VRAM the start's plan left free beside the reserve for what the first requests allocate (cache_size); 0 when
    /// the expert cache's size was given.
    int64_t first_request_bytes = 0;
    int64_t ple_row_cache = model::flag_default::ple_row_cache;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = model::flag_default::ple_inflight;   // the prompt path reads a chunk's rows at once, so the SSD stays busy
    double ple_delay_us = model::flag_default::ple_delay_us;   ///< fault injection: every row read completes no earlier than this
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the large GEMV does not.
    std::string dump_mixed;
    /// The routing trace: one record per layer per position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is
    /// what a hit-rate curve for a candidate VRAM expert cache is computed from, and it needs no new kernels - the
    /// doorbell already publishes exactly this much to pinned memory.
    std::string dump_routing;
    bool no_capture = false;          // run the layers directly instead of replaying graphs
    bool no_pool = false;             // skip the CPU expert pool: the GPU-only floor
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< pre + post + head, the true per-token GPU floor
    bool mmap_experts = false;    ///< opt OUT of the resident arena, back to a file mapping
    std::string shared_expert_arena; ///< optional file backing for the resident arena shared by processes
    bool resident_cpu_experts = false; ///< mmap-backed static-cache misses copied into ordinary RAM
    /// `--resident-experts` (the low-RAM resident mode): `--resident-cpu-experts` with the copy
    /// page-locked when the driver allows (else locked in the working set), the RAM reserve as headroom, and plain mmap
    /// (with a warning) when even the experts no slot holds do not fit.
    bool resident_pin = false;
    uint64_t resident_headroom = 8ull << 30;
    bool resident_soft = false;
    bool resident_cpu_explicit = false;   // --resident-cpu-experts given by itself (not only implied)
    int peer_adapt_swaps = model::flag_default::peer_adapt_swaps;
    /// The peer's experts are held only on the peer, not also in the RAM complement (needs --resident-experts).
    bool peer_exclusive = false;
    /// The peer takes no prompt layers: long prompts are read entirely on the main card (--no-prompt-split).
    bool no_prompt_split = false;
    /// --serve (opt-in): where to save what the adaptive tier learned, as a profile (the resident experts first,
    /// then the routing counted since the start; the format of data/profiles); on QUIT and every
    /// `expert_profile_save_min` minutes between requests.  Empty (the default): nothing is counted or written.
    std::string expert_profile_save;
    double expert_profile_save_min = model::flag_default::expert_profile_save_every;
    /// Capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    /// Opt-in: the expert cache in physical segments (CUDA virtual memory management), so the serve loop's
    /// `VRAM <reserve_mib>` command can give part of it back to other programs and take it again.  Off: one cudaMalloc.
    bool vram_elastic = false;
    /// --release-vram-commit, Windows: decommit the eviction backing WDDM charges to the commit for every GPU allocation,
    /// once loaded and between requests (platform/vram_backing.hpp says what it risks).
    bool release_vram_commit = false;
    int64_t vram_segment_mib = model::flag_default::vram_segment_mib;
    /// Batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    /// `--prefill auto`: the largest chunk (up to 8192) whose buffers the expert cache can lend.  Every expert a chunk
    /// routes to is streamed once per chunk, so a bigger chunk streams fewer bytes per token (the "ubatch" effect).
    bool prefill_auto = false;
    bool prefill_given = false;   // --prefill on the command line
    /// Opt-in: the largest chunk `--prefill auto` may take - 8192 by default; `--prefill auto:16384` or
    /// `auto:32768` lets it go further, never past the context
    int64_t prefill_auto_max = 8192;
    bool prefill_auto_fit = false;   // a bare `auto`: the ceiling is what the lend can fund (see auto_ceiling)
    /// Validation: batch only positions [0, P) and run the rest of the prompt through the token path (teacher-forced),
    /// so the logits of positions >= P - which depend on the batched state - can be scored against the oracle at many
    /// positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = model::flag_default::prefill_until;
    /// After every processed position, append the residual after the last layer (hc x n_embd floats, the MTP draft
    /// head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// --relaxed-drafting [P]: under sampling, a draft the target gives probability >= P is kept even when the target's
    /// own draw differs (0 = exact; the flag alone = kRelaxedDraftingDefault).  This changes the output distribution:
    /// docs/precision/qwen38-flash-next.md#relaxed-drafting.  Solo decode only; a request's relax=P key overrides it.
    float relaxed_drafting = 0.0f;
    /// Never relaxed: the added tokens (control and tool tags, ids from relax_special_from on) and every token
    /// between the tool-call tags, so tool calls are sampled exactly.
    int64_t relax_special_from = 248044;
    int64_t relax_call_open = 248058, relax_call_close = 248059;
    int spec_corrupt = model::flag_default::spec_corrupt;   // --spec-corrupt N > 0 replaces every Nth draft with a wrong token
    /// Names the model's draft layer when it has one (the file); empty means no drafter.
    std::string mtp;
    std::string dflash2;          ///< the pack whose `dflash2` section is the drafter (set instead of `mtp`)
    std::string dmtp;             ///< the pack whose `dmtp` section drafts T2..T7 behind the MTP's T1 (set beside `mtp`)
    std::string drafter;          ///< --drafter: mtp, dflash2 or dmtp (empty: the dmtp drafter on one card when the pack has it, else the block drafter, else the MTP)
    std::string dmtp_weights = "nvfp4";   ///< --dmtp-weights (A/B): bf16 or nvfp4, the DMTP drafter's projections
    std::string draft_vocab;      ///< --draft-vocab FILE: the drafters' token list in place of the pack's mtp/draft_vocab
    int64_t mtp_window = model::flag_default::mtp_window;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// The finite draft window with the prompt split's 64-cell slack; zero when there is no finite window.
    int64_t prompt_split_finite_draft_rows() const {
        return !mtp.empty() && mtp_window > 0 ? mtp_window + 64 : 0;
    }
    /// The share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the pinned arena while the
    /// CPU computes the rest (host-planned verify windows).  Set from the startup link probe.
    double pcie_frac = -1.0;
    /// Every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into the VRAM tier in
    /// place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = model::flag_default::adapt_every;
    bool adapt_every_given = false;   // --adapt-every on the command line
    bool peer_exclusive_given = false;   // --peer-exclusive on the command line
    float adapt_decay = (float) model::flag_default::adapt_decay;   ///< the usage counts are multiplied by this after each adaptation (--adapt-decay)
    bool adapt_decay_set = false;
    /// the share of the streamed prompt experts the CPU computes (--prefill-cpu-share)
    double prefill_cpu_share = model::flag_default::prefill_cpu_share;
    /// --diag-fixed-experts: every expert row runs the same way whatever the cards hold: a prompt's on the GPU (the
    /// missed experts read over PCIe, no CPU share), a window's on the CPU pool (the windows see no expert in VRAM), so
    /// placements that differ (a split and its reference on one card) compute the same rows
    bool diag_fixed_experts = false;
    /// gpu-mode peer: the expert tier's cards after the main one (the first is `peer_device`; -1 and empty: none), from
    /// the run's cards (CommonOptions::gpus)
    int peer_device = -1;
    std::vector<int> peer_devices;
    /// The most experts one adaptive round swaps into the main card's tier; a saturated pipeline (see `kSatBoost`) may
    /// swap `kSatBoost` times as many.
    int adapt_swaps = model::flag_default::adapt_swaps;
    bool adapt_swaps_given = false;   // --adapt-swaps on the command line
    /// --serve: a text part of the prompt of at most N tokens (a chat message, the assistant header, a short tool
    /// result) goes through the verify windows, S tokens at a time, instead of the batched prompt path (0 = always
    /// the batched path)
    int64_t short_read = model::flag_default::short_read;
    /// A control vector on the residual stream (xolotl/kernels/cvec.hpp), with llama.cpp's flags: the
    /// `experimental-speed-projection` profile passes `--control-vector-scaled FILE:1.0 --control-vector-layer-range
    /// 4 44 --cvec-mode project --cvec-dir per-layer`.  None by default; --serve switches a loaded one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
    /// --serve: also keep a checkpoint every N freshly read prompt tokens (0 = only at the last turn boundary)
    int64_t prompt_cache_every = model::flag_default::prompt_cache_every;
};

/// The verifier's window rows (Options::window_rows once decided).
inline int window_rows(const Options& o) {
    return o.window_rows > 0 ? o.window_rows : xolotl::kernels::verify_window_rows(o.batch, o.spec);
}

}  // namespace xolotl::models::qwen4exp
