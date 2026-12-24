// src/models/deepseek41/prefill_plan.hpp - how big a prompt chunk the free device memory can carry, and when the
// compressed caches give memory back. Free of CUDA so a CPU test can drive it.
#pragma once

#include "models/deepseek41/context_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::models::deepseek41::prefillp {

constexpr int kMaxChunk = 24576;
constexpr int kTierChunk = 16384;                  // the largest chunk the expert tier and the second card's buffers are planned for; a longer
                                                   // one borrows the rest while it reads
constexpr int kSideRows = 16384;                   // (token, slot) expert rows a chunk past kTierChunk keeps; its other experts add theirs to the output
constexpr int kHomeChunk = 8192;                   // the chunk a prompt keeps at the full context beside a tier's homes
constexpr int kMinChunk = 256;
constexpr int kGridChunk = 4096;                   // the canonical grid of a slot's prompt reads: its chunks end at multiples of it
constexpr uint64_t kMargin = 1ull << 30;           // left free after a long prompt's workspaces
constexpr uint64_t kShortMargin = 1ull << 28;      // ... and after a short one's, whose memory the tier plans for
constexpr int64_t kKeepPositions = 32768;          // a new sequence keeps the caches of this many positions
constexpr uint64_t kTrimBytes = 256ull << 20;      // ... and gives back the rest only when it is at least this much
constexpr int64_t kStageRows = 16384;              // (token, slot) rows one expert launch handles
constexpr int kStageExperts = 32;                  // experts staged per launch, two launches in flight
constexpr int kRing = 5;                           // layers of file experts read ahead
constexpr int kRingPieces = kRing * 48;            // most experts the pinned ring of those reads holds
constexpr int kStqStages = 12;                     // experts of a pack with EXL3 / STQ experts on their way to the card at once, one a buffer
constexpr uint64_t kPeerAheadBytes = 640ull << 20;  // pinned RAM a second card's experts wait in, a layer ahead: two layers of 24 to 28
constexpr int kPeerAheadTokens = 2048;             // ... in chunks from this many tokens: below, their rows are the smaller load
constexpr int kStqRingPieces = 64;                 // ... of a pack with EXL3 / STQ experts, whose layers read their own (FileAhead)
constexpr int kEmbedRows = 512;                    // token embeddings a chunk stages in host RAM at a time
constexpr int kEngramRows = 2048;                  // tokens of Engram rows a chunk dequantizes in host RAM at a time
constexpr int kAheadSlots = 6;                     // staged groups of experts in flight in a long chunk
constexpr int kShareRows = 2048;                   // rows a layer of a short read may compute on the CPU
constexpr int kStqShareRows = 1024;                // the same for an EXL3 pack
constexpr int kStepPrompt = 12;                    // a prompt this short reads one decode step at a time, faster than a chunk's bus copies
constexpr int kShortPrompt = 2048;                 // a prompt this short takes no staged groups and reads beside a tier's copies
constexpr int kShortChunk = 1024;                  // ... in chunks of this many tokens
constexpr double kPreRouteCycles = 4.3e6;           // main card SM-cycles a token takes in a layer before its routing (MMQ dense)
constexpr double kPreRouteCyclesMxfp8 = 1.5e6;      // main card SM-cycles a token takes before routing (MXFP8 dense, measured)
constexpr int64_t kAheadPairs = 50000;              // (token, slot) pairs from which a chunk stages its groups ahead: past a short chunk

/// The first position that stops a read's rows short of the last layers. Each layer past `skip_layer` looks one window further
/// back through its own window rows, and every row reaches the compressed rows of `skip_layer` anyway.
inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window) {
    return stop - (int64_t) (n_layers - skip_layer) * (window - 1) - window;
}
/// Rows from here on hold what a full read would at every layer's window, for any token from here on: the state is saved or
/// resumed only at a read's stop, and one window back from it at most.
inline int64_t whole_from(int64_t stop, int window) { return stop > window ? stop - window : 0; }
inline bool may_save(int64_t pos, int64_t whole) { return pos >= whole; }
/// `held`: the positions read. Forward and the start need nothing behind them.
inline bool may_resume(int64_t pos, int64_t held, int64_t whole) { return pos == 0 || pos >= held || pos >= whole; }

/// The model sizes the prompt workspaces depend on.
struct Dims {
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0;   // the largest expert
    uint64_t engram_row_bytes = 0;    // one token's raw Engram rows, staged for the card to expand
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0;   // the batched attention's workspaces
    int max_chunk = kTierChunk;       // the largest chunk of this pack on these cards
    uint64_t stq_dq_bytes = 0;        // double-buffered FP16 dequant weights + cuBLAS room for STQ/EXL3 packs (0 otherwise)
};

/// Device bytes that grow with the chunk: streams and scratch rows, router outputs, the expert inputs, the experts' rows
/// with their row map, the chunk's q8 input buffer, and the attention's positions and selected rows.
inline uint64_t per_token_bytes(const Dims& d) {
    const uint64_t n = (uint64_t) d.n_embd;
    // 11*n = x (4n) + kv_dev/x2/attn/moe (5n) + cur/sh (1n) + normed/sum (1n), matching prefill.cpp's aliased scratch.
    // STQ/EXL3 packs pre-convert x to FP16 (2*n) instead of MMQ's q8_1 buffer (n*36/32).
    const uint64_t tok_act = d.stq_dq_bytes > 0 ? 2 * n : n * 36 / 32;
    return 4 * (11 * n + (uint64_t) d.hc_coef * 3 + (uint64_t) d.n_expert + 16 + (uint64_t) d.engram_cols +
                (uint64_t) d.n_used * (n + 2) + (uint64_t) d.hc_splits * (uint64_t) (d.hc_coef + 1)) +
           tok_act + d.attn_token_bytes + d.engram_row_bytes;
}

/// (token, slot) rows one expert launch of a chunk handles.
inline int64_t stage_rows(int64_t n_used, int chunk) {
    const int64_t rows = (int64_t) chunk * n_used, least = (int64_t) kShortChunk * n_used;
    return rows < least ? least : rows > kStageRows ? kStageRows : rows;
}

/// Device bytes that do not: the expert launch buffers and the staged blobs, the attention's sub-chunk buffers.
inline uint64_t fixed_bytes(const Dims& d, int chunk) {
    const uint64_t R = (uint64_t) stage_rows(d.n_used, chunk);
    const uint64_t q8 = (uint64_t) d.n_embd * R * 36 / 32 + (uint64_t) d.n_ff_exp * R * 36 / 32;
    // STQ/EXL3 prefill stages one expert per ring slot (not kStageExperts=32 for MMQ), freeing ~960 MiB/card.
    const uint64_t stage_exp = d.stq_dq_bytes > 0 ? 1ull : (uint64_t) kStageExperts;
    return q8 + R * (uint64_t) d.n_ff_exp * 8 + 2 * (d.expert_blob_bytes * stage_exp + R * 4) + d.attn_fixed_bytes +
           d.stq_dq_bytes + (d.stq_dq_bytes > 0 ? kStqStages * d.expert_blob_bytes : 0);
}

inline uint64_t workspace_bytes(const Dims& d, int chunk) {
    const uint64_t all = fixed_bytes(d, chunk) + per_token_bytes(d) * (uint64_t) chunk;
    if (chunk <= kTierChunk) return all;
    const uint64_t pairs = (uint64_t) chunk * (uint64_t) d.n_used;   // kSideRows of their rows, and each one's pair index
    return all - (pairs - (uint64_t) kSideRows) * (uint64_t) d.n_embd * 4 + pairs * 4;
}

/// Device bytes of the long chunks' staged groups of experts, ahead of their products.
inline uint64_t ahead_bytes(const Dims& d) { return kAheadSlots * d.expert_blob_bytes * kStageExperts; }

struct Fit {
    int chunk = 0;       ///< tokens per chunk; 0 when even the least does not fit
    std::string error;
};

/// What a chunk of `chunk` tokens takes on the device for a prompt of `tokens`: its workspaces and, in a long one, the staged groups.
inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens) {
    const int64_t pairs = (int64_t) (chunk < tokens ? chunk : tokens) * d.n_used;
    // STQ/EXL3 packs do not run the MMQ read-ahead ring, so they do not allocate ahead_bytes(d).
    return workspace_bytes(d, chunk) + (d.stq_dq_bytes == 0 && pairs >= kAheadPairs ? ahead_bytes(d) : 0);
}

/// Prompts up to this many tokens read beside a tier's copies. A pass over a pack with EXL3 / STQ experts takes seconds of expert
/// reads however few tokens it has, so there a prompt past one short chunk goes the long way, which reads it in one pass.
inline int short_prompt(const Dims& d) { return d.stq_dq_bytes > 0 ? kShortChunk : kShortPrompt; }

/// The next smaller chunk (24576, 16384, 8192, ...).
inline int smaller_chunk(int c) { return c > kTierChunk ? kTierChunk : c / 2; }

/// Whether a prompt of `tokens` takes no more chunks of the next smaller size than of `c`: every chunk crosses the link with nearly all
/// the experts again, so only their number counts and the smaller one leaves the tier more.
inline bool smaller_does(int c, int tokens, int min_chunk = kMinChunk) {
    const int s = smaller_chunk(c);
    return s >= min_chunk && (tokens + s - 1) / s <= (tokens + c - 1) / c;
}

/// The largest chunk a prompt of `tokens` can use (from `max_chunk` down, 0 = the pack's largest, never below `min_chunk`) that leaves `margin` free.
inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = 0, int min_chunk = kMinChunk) {
    Fit f;
    for (int c = max_chunk > 0 ? max_chunk : d.max_chunk; c >= min_chunk; c = smaller_chunk(c)) {
        if (smaller_does(c, tokens, min_chunk)) continue;
        if (chunk_bytes(d, c, tokens) + margin <= free_bytes) {
            f.chunk = c;
            return f;
        }
    }
    f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
              " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, min_chunk, tokens) + margin) >> 20) +
              " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
    return f;
}

/// Positions the caches keep when a new sequence starts with `backed` positions mapped: all of them when giving the
/// rest back would free little, else `kKeepPositions`.
inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f) {
    if (backed <= kKeepPositions) return backed;
    return ctxp::cache_bytes(backed, ratios, f) - ctxp::cache_bytes(kKeepPositions, ratios, f) >= kTrimBytes ? kKeepPositions : backed;
}

/// Indices into `layers` of the Engram layers a chunk running layers 0..n_run-1 applies, in layer order.
/// Picture rows (`picture_rows == true`) skip Engram completely, so none are staged or timed.
inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
    std::vector<size_t> order;
    if (picture_rows) return order;
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < n_run) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    return order;
}

/// Tokens to plan a chunk's workspaces and tier-loan policy for. When the caller supplies remaining `total_tokens`,
/// plan for `max(total_tokens, n_tokens)` so trailing remainders stay on the short-prompt path instead of lending
/// and reclaiming the VRAM tier again; fall back to `reopen_plan` only on intermediate chunks with no `total_tokens`.
inline int plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more) {
    if (total_tokens > 0) return std::max(total_tokens, n_tokens);
    return (more && reopen_plan > 0) ? std::max(reopen_plan, n_tokens) : n_tokens;
}

/// Active STQ/EXL3 expert descriptor for peer-prefill load balancing (free of CUDA so unit tests drive it directly).
struct StqPeerItem {
    int64_t rows = 0;
    uint64_t bytes = 0;
    bool from_ram = true;  ///< false when offloading a main-VRAM expert to an idle split partner
};

struct StqPeerSplit {
    bool peer_f16_ok = false;      ///< true when peer receives zero fused (<= fused_rows) experts and can copy FP16 x
    size_t pull_from_peer = 0;     ///< largest-row peer experts pulled to main (after descending-row sort)
    size_t give_from_ram = 0;      ///< eligible RAM/offload experts handed to peer (prefix of `ram_items`)
};

/// Prices the main-vs-peer split of one STQ/EXL3 prefill layer from measured link/compute rates (`link0`, `link1`,
/// `rows0`, `rows1`). `peer_items` must be sorted descending by `rows` (only large experts when `peer_f16_ok` pulled
/// fused ones out); `ram_items` is sorted ascending by `rows` when `!peer_reduce` (or descending by `rows` with
/// `from_ram` items first when `peer_reduce`, maximizing compute per transferred blob). `main_work` and `main_bytes`
/// cover experts already committed to main (VRAM-resident, file-backed, or fused experts kept on main).
inline StqPeerSplit plan_stq_peer_split(double link0, double link1, double rows0, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItem>& peer_items,
                                        const std::vector<StqPeerItem>& ram_items, bool peer_reduce = false) {
    StqPeerSplit out;
    out.peer_f16_ok = peer_f16_ok;
    if (link0 <= 0.0 || link1 <= 0.0 || rows0 <= 0.0 || rows1 <= 0.0) return out;

    // Large STQ experts pay a fixed FP16 dequant + weight-read cost (~320 MMQ-equiv rows) plus Tensor-Core
    // FP16 GEMM per row (~0.70 MMQ-equiv rows); small fused experts read only their compressed blob.
    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = 4.0 * (double) n_embd;
    const double inv_r0 = 1.0 / rows0, inv_r1 = 1.0 / rows1;
    const double p2p_raw = std::min(link0, link1);
    const double inv_l0 = 1.0 / (0.70 * link0);
    const double inv_l1_rx = 1.0 / (0.55 * link1);
    const double inv_p2p_out = 1.0 / (0.35 * p2p_raw);
    const double inv_l0_red = 1.0 / (0.80 * link0);
    const double inv_l1_red = 1.0 / (0.80 * link1);
    const double inv_p2p_red = 1.0 / (0.80 * p2p_raw);
    const double x_bytes = (double) n_tokens * (double) n_embd * (peer_f16_ok ? 2.0 : 4.0);
    const double t_x_base = x_bytes / (0.70 * p2p_raw);
    const double t_x_red = x_bytes * inv_p2p_red;
    const double t_out_red = (double) n_tokens * out_row * inv_p2p_red;

    double m_work0 = main_work, m_ram_b0 = main_bytes;
    for (const StqPeerItem& it : ram_items) {
        m_work0 += exp_work(it.rows);
        if (it.from_ram) m_ram_b0 += (double) it.bytes;
    }
    double p_work0 = 0.0;
    int64_t p_rows0 = 0;
    for (const StqPeerItem& it : peer_items) {
        p_work0 += exp_work(it.rows);
        p_rows0 += it.rows;
    }
    auto eval_times = [&](double mw, double mb, double pw, double prb, int64_t pr, bool has_peer,
                          double& tm, double& tp) {
        if (!has_peer) {
            tm = std::max(mw * inv_r0, mb * (peer_reduce ? inv_l0_red : inv_l0));
            tp = 0.0;
            return;
        }
        if (peer_reduce && pr > n_tokens) {
            // Peer accumulates weighted outputs locally while H2D blobs stream uncontended, then copies [n_tokens] once.
            tm = std::max(mw * inv_r0, mb * inv_l0_red);
            tp = t_x_red + std::max(pw * inv_r1, prb * inv_l1_red) + t_out_red;
            return;
        }
        const double p_out = (double) pr * out_row;
        tm = std::max(mw * inv_r0, (mb + p_out) * inv_l0);
        tp = std::max({t_x_base + pw * inv_r1, t_x_base + p_out * inv_p2p_out, (x_bytes + prb) * inv_l1_rx});
    };

    double tm0 = 0.0, tp0 = 0.0;
    eval_times(m_work0, m_ram_b0, p_work0, 0.0, p_rows0, !peer_items.empty(), tm0, tp0);
    double best_t = std::max(tm0, tp0);

    if (tp0 > tm0 && !peer_items.empty()) {
        // Peer is heavier (compute or P2P return rows): pull largest-row peer experts to main.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0;
        int64_t pr = p_rows0;
        for (size_t s = 1; s <= peer_items.size(); ++s) {
            const StqPeerItem& it = peer_items[s - 1];
            const double w = exp_work(it.rows);
            mw += w;
            mb += (double) it.bytes;
            pw -= w;
            pr -= it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, 0.0, pr, s < peer_items.size(), tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.pull_from_peer = s;
            }
            if (tm >= tp) break;
        }
    } else if (tm0 > tp0 && !ram_items.empty()) {
        // Main is heavier: hand RAM / offload experts to peer.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0, prb = 0.0;
        int64_t pr = p_rows0;
        for (size_t k = 1; k <= ram_items.size(); ++k) {
            const StqPeerItem& it = ram_items[k - 1];
            const double w = exp_work(it.rows);
            mw -= w;
            if (it.from_ram) mb -= (double) it.bytes;
            pw += w;
            prb += (double) it.bytes;
            pr += it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, prb, pr, true, tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.give_from_ram = k;
            }
            if (tp >= tm) break;
        }
    }
    return out;
}

constexpr int kStqPeerFusedRows = 24;
constexpr int64_t kStqPeerMinChunkRows = 512;
constexpr int64_t kStqPeerChunkCandidates[3] = {2048, 1024, kStqPeerMinChunkRows};
constexpr uint64_t kStqPeerSlackBytes = 64ull << 20;       // streams, events and driver headroom checked in open()
constexpr uint64_t kStqPeerTierSlackBytes = 64ull << 20;   // peer slot/scratch allocation granularity between plan and open()

struct StqPeerDims {
    int64_t n_embd = 0, n_ff = 0;
    int64_t max_tokens = 0, max_rows = 0;
    uint64_t max_blob_bytes = 0;
    uint64_t fused_scratch_bytes = 0;
    uint64_t fused_plan_bytes = 0;
};

struct StqPeerConfig {
    int64_t chunk_rows = 0;
    bool with_acc = false;
    bool fp16_x = false;
};

/// Exact peer-device buffer footprint of StqPeerPrefill for one `chunk_rows` candidate (clamped to `max_rows`).
/// When `with_acc` is true, adds the optional peer-side weighted-sum reduction buffers (`d_acc_`, `d_w_`, `d_pair_`).
/// When `fp16_x` is true, allocates `d_x_` in FP16 (half size) and omits the FP32-only fused-kernel scratch/plan.
inline uint64_t stq_peer_footprint(const StqPeerDims& d, int64_t chunk_rows, bool with_acc = false,
                                   bool fp16_x = false) {
    if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) return 0;
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, d.max_rows));
    const uint64_t n = (uint64_t) d.n_embd, ff = (uint64_t) d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * n * (fp16_x ? 2 : 4);   // d_x_
    b += (uint64_t) d.max_rows * 4;                         // d_tok_
    b += (uint64_t) cr * 4;                                 // d_ident_
    b += (uint64_t) cr * n * 2;                             // d_xq1_
    b += (uint64_t) cr * ff * 2;                            // d_xq2_
    b += (uint64_t) cr * 2 * ff * 4;                        // d_gu_
    b += 2 * d.max_blob_bytes;                              // d_blob_[2]
    b += 2 * 2 * ff * n * 2;                                // dq_gu_[2]
    b += 2 * n * ff * 2;                                    // dq_dn_[2]
    b += 2 * (uint64_t) cr * n * 4;                         // d_out_[2]
    if (!fp16_x) {
        b += d.fused_scratch_bytes;                         // d_fused_scr_
        b += d.fused_plan_bytes;                            // d_fused_plan_[2]
    }
    if (with_acc) {
        b += (uint64_t) d.max_tokens * n * 4;               // d_acc_
        b += (uint64_t) d.max_rows * 4;                     // d_w_
        b += (uint64_t) d.max_rows * 4;                     // d_pair_
    }
    return b;
}

/// Picks the best StqPeerPrefill buffer configuration whose footprint + `kStqPeerSlackBytes` fits in `avail`.
/// Prefers peer-side reduction (when enabled) and full FP32 `d_x_`, falling back to half-size FP16 `d_x_` when
/// `allow_fp16_x` is true and tight peer VRAM leaves less than the FP32 footprint (e.g. post-plan driver overhead).
inline StqPeerConfig stq_peer_pick_config(const StqPeerDims& d, uint64_t avail, bool enable_reduce,
                                          bool allow_fp16_x) {
    StqPeerConfig cfg;
    for (const bool try_acc : {true, false}) {
        if (try_acc && (!enable_reduce || (d.n_embd & 3) != 0)) continue;
        for (const bool try_fp16 : {false, true}) {
            if (try_fp16 && !allow_fp16_x) continue;
            for (const int64_t c : kStqPeerChunkCandidates) {
                const uint64_t need = stq_peer_footprint(d, c, try_acc, try_fp16);
                if (need > 0 && need + kStqPeerSlackBytes <= avail) {
                    cfg.chunk_rows = std::min<int64_t>(c, d.max_rows);
                    cfg.with_acc = try_acc;
                    cfg.fp16_x = try_fp16;
                    return cfg;
                }
            }
        }
    }
    return cfg;
}

/// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so StqPeerPrefill::open() fits at least its smallest
/// chunk candidate (`kStqPeerMinChunkRows`) plus runtime slack after peer slot and scratch allocations.
inline uint64_t stq_peer_reserve_bytes(const StqPeerDims& d) {
    const uint64_t fp = stq_peer_footprint(d, kStqPeerMinChunkRows);
    return fp > 0 ? fp + kStqPeerSlackBytes + kStqPeerTierSlackBytes : 0;
}

}  // namespace xolotl::models::deepseek41::prefillp
