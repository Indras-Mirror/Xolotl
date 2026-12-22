// include/basalt/kernels/sampler.hpp - the sampler chain, host-callable.
//
//     penalties -> top_k -> top_a -> tfs -> typical -> top_p -> min_p -> temperature -> xtc -> pick
//
// koboldcpp's default chain (SampleLogits): ONE penalties stage, first; top_a, tfs and typical over the
// top_k survivors; top_p cuts before min_p; the temperature stage; xtc last, reading that stage's
// probabilities (llama_sample_xtc_apply: it drops the tokens at or above the threshold but the least likely
// of them).  The temperature stage is temperature, or koboldcpp's dynatemp + smoothing when their keys are
// set (the temperature-0 greedy path never reaches the tail).  tfs/typical/top_a/xtc are list-scoped
// like koboldcpp's: they run on the top_k survivors, so they need top_k <= 64 (the narrow path) and are
// refused wider.  `src/kernels/cuda/sampler.cu` has the details; `sampler_parity` pins the chain and
// `tools/koboldcpp_sampler_reference.py` measures its distributions against koboldcpp's definitions.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// The sampled list: top_k as given, 0 (off) or more than the vocabulary the whole vocabulary.  The top_k kernels keep
// lists up to kSamplerNarrowMax; a longer one takes the wide path (sorted rows), which needs sampler_wide_reserve.
constexpr int kSamplerNarrowMax = 64;
inline int sampler_list_len(int top_k, int n_vocab) { return (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab; }

struct SamplerParams {
    int top_k = 20;              // sampled path: as given; 0 (off), or more than the vocabulary, keeps every token
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    // Per-phase sampling (serve's `thinking_temperature`): while the reply is inside its thinking block the
    // sampler draws at think_temperature, and think_close_id - the `</think>` token - ends it, after which
    // `temperature` applies.  A negative value disables the phase (the plain single-temperature path).
    float think_temperature = -1.0f;
    int32_t think_close_id = -1;   // a single-token closing tag (a special token), when the vocabulary has one
    int32_t think_close_seq[4] = {-1, -1, -1, -1};   // or the closing tag spelled as ordinary tokens
    int32_t think_close_seq_n = 0;                   // (e.g. "</", "think", ">"); 0 disables the sequence

    int min_keep = 1;            // top_p keeps at least this many
    // The horde/koboldcpp truncation filters, list-scoped (the top_k survivors, in selection order).  All off
    // at 0 (or typical at >= 1, tfs at >= 1).  xtc runs after the temperature stage, as in koboldcpp: with
    // chance xtc_prob it drops the tokens whose probability is at least xtc_thresh but the least likely of
    // them (llama_sample_xtc_apply), its draw from a Philox stream tagged apart from the pick's.  typical
    // keeps the tokens nearest the list's entropy; they need the narrow path (k <= 64).
    float tfs_z = 0.0f;          // tail-free sampling's z: cut where the normalized second-derivative mass passes z
                                // (koboldcpp's default 1 is off; 0 too)
    float typical_p = 0.0f;      // locally typical: keep the smallest shifted-score set holding this much mass
    float top_a = 0.0f;          // keep p >= top_a * p_max^2
    float xtc_prob = 0.0f;       // chance of dropping the top tokens at/above xtc_thresh (0..0.5)
    float xtc_thresh = 0.1f;
    // The temperature stage, koboldcpp's dynamic temperature and smoothing (sample_entropy/sample_temperature):
    // dynatemp off when dyna_low == dyna_high; else temp' = low + (high-low) * (normalized list entropy)^exp.
    // smoothing then reshapes the divided logits: l' = -(k*sf*(l-h)^2) + (s*sf*(l-h)^3) + h, h their max,
    // k = (3-curve)/2, s = (curve-1)/2, and the pick softmaxes those.  temperature 0 (greedy) never reaches here.
    float dyna_low = 0.0f;
    float dyna_high = 0.0f;
    float dyna_exp = 1.0f;
    float smooth_factor = 0.0f;  // 0 disables the smoothing transform
    float smooth_curve = 1.0f;
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    const int32_t* row_offsets = nullptr;   // optional device array [n_tokens] of draw offsets (tree depth) instead of row index
    // The wide path only (a list longer than 64): optional device arrays [n_tokens] giving each row its own Philox seed and
    // absolute draw index, so rows of different requests sample in one call. A row t then draws Philox(row_seeds[t],
    // row_counters[t]) exactly as the one-row call with that seed and counter does; null (the default) leaves `seed`, `counter`
    // and `row_offsets` as before. Give both or neither; every other field is shared by the rows.
    const uint64_t* row_seeds = nullptr;
    const uint64_t* row_counters = nullptr;
    bool greedy = false;
    const float* logit_bias = nullptr;   // optional device array [n_vocab] added to the logits first; -inf bans
    const uint32_t* allow_mask = nullptr;   // optional device bitmask [(n_vocab + 31) / 32]: bit (v & 31) of word (v >> 5) == 0 bans (-inf)
    int* top_ids = nullptr;      // optional device array [n_tokens][n_top]: the sampled path's kept list, best first,
    int n_top = 0;               // -1 after it (0..32 ids per row; the greedy path leaves it unwritten)
    // Drawn drafts (speculative sampling), device arrays: rows t < n_drawn carry the draft drafts[t] (the token after
    // row t), drawn from the proposal q_p[t][j] over the ids q_ids[t][j], j < q_n.  Such a row keeps its draft with
    // probability min(1, p(d) / q(d)) and otherwise draws from max(p - q, 0) renormalized: its token has the row's
    // distribution p exactly and is the draft whenever the draft is kept.  Supported on both narrow and wide lists;
    // the greedy path ignores them.
    // The request lets its drafter draw drafts for the rows above.  The reply then has the model's distribution, but which
    // tokens come out depends on the windows the draft policy picked, so a request that fixes its seed (a reproducible
    // reply) leaves this off and its drafts are kept only where the row's own draw is the draft.
    bool draw_drafts = false;
    const int* drafts = nullptr;
    const int* q_ids = nullptr;
    const float* q_p = nullptr;
    int q_n = 0;
    int n_drawn = 0;
};

// Rows of different requests can go in one wide-path call (`row_seeds`, `row_counters`) when each is a plain sampled row and
// they all draw the same way but for their seed and draw index.  `sampler_rows_batchable`: no greedy, no penalty window, no
// thinking phase, no bias, mask, kept-list output, drawn drafts or per-row array of its own (those are per request).
// `sampler_rows_share`: the two rows' sampler settings are equal.  Both are host checks on the params the call would get.
inline bool sampler_rows_batchable(const SamplerParams& p) {
    return !p.greedy && p.temperature > 0.0f && p.penalty_last_n <= 0 && p.think_temperature < 0.0f && p.logit_bias == nullptr &&
           p.allow_mask == nullptr && p.top_ids == nullptr && p.n_top == 0 && p.drafts == nullptr && p.q_ids == nullptr &&
           p.q_p == nullptr && p.n_drawn == 0 && !p.draw_drafts && p.xtc_prob <= 0.0f && p.row_offsets == nullptr &&
           p.row_seeds == nullptr && p.row_counters == nullptr;
}
inline bool sampler_rows_share(const SamplerParams& a, const SamplerParams& b) {
    return a.top_k == b.top_k && a.top_p == b.top_p && a.min_p == b.min_p && a.temperature == b.temperature &&
           a.min_keep == b.min_keep && a.tfs_z == b.tfs_z && a.typical_p == b.typical_p && a.top_a == b.top_a &&
           a.xtc_prob == b.xtc_prob && a.xtc_thresh == b.xtc_thresh && a.dyna_low == b.dyna_low && a.dyna_high == b.dyna_high &&
           a.dyna_exp == b.dyna_exp && a.smooth_factor == b.smooth_factor && a.smooth_curve == b.smooth_curve;
}

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

// sample_tokens, and on the sampled path also qprob[t] (t < n_query) = the probability of token query[t] under row
// t's final distribution (the chain's survivors after temperature; 0 outside them).  The picks are sample_tokens'
// own.  On the greedy path qprob is not written.  `query` and `qprob` are device (or mapped) pointers.
void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream);

// sample_tokens_probe on a chosen implementation of the sampled path's split, for sampler_parity: 0 the two-launch
// split, 1 the one-launch split with argmax rounds, 2 the one-launch split with bitonic networks (the engine's), 3 the
// wide path (sorted rows; the engine's for a list longer than 64).  All pick the same token and give the same
// probabilities, bit for bit.
void sample_tokens_split(int split, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, const SamplerParams& p, int* out, const int* query, int n_query, float* qprob,
                         void* stream);

// One launch for the sampled rows of a batch window, each row its own SamplerParams (seed, draw counter, top_k, penalties
// ..) and so bit for bit the one-row sample_tokens call of that row: `host_params` (copied to the stream; it must stay readable until the call returns) is one entry per row, row t
// reads logits[t], history[t] (a row whose params carry penalty_last_n 0 ignores it) and writes out[t].  A greedy row (or
// temperature <= 0) is left to the caller.  sample_rows_supported says (from the host copy of the params) whether the
// launch can take these rows: no more than the split's rows, a list of 32 or fewer, no drawn drafts, the stream not
// capturing; when false the caller samples row by row.
bool sample_rows_supported(const SamplerParams* host, int n_rows, int n_vocab, void* stream);
void sample_rows_sorted(const float* logits, int n_rows, int n_vocab, const int* history, int history_len,
                        const SamplerParams* host_params, int* out, void* stream);

// The wide path's buffers on `stream` (about 16 bytes per vocabulary entry plus the sort's), made now: false when the
// memory cannot be had.  A request that samples a list longer than 64 entries reserves them before its first window.
bool sampler_wide_reserve(int n_vocab, void* stream);
// The device bytes sampler_wide_reserve takes for `n_vocab` entries (a plan counts them); 0 when the sort cannot size itself.
size_t sampler_wide_bytes(int n_vocab);

// The greedy pick (no penalties) on a thread-block cluster of 8 CTAs per row (needs thread-block clusters): the same token as
// sample_tokens' one-block argmax.  False (nothing launched) where it
// cannot run: a device without thread-block clusters.  Device pointers; capturable.
bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream);

// The draft head's tail in one launch (MTP_FUSE_TOP): sample_greedy_cluster's pick, its probability summed as
// row_top_prob sums it (verify_kernels.hpp), then map_ids through `map` (nullptr: none).  Bitwise those three calls;
// false (nothing launched) where sample_greedy_cluster cannot run.  Device pointers; capturable.
bool sample_greedy_top_prob(const float* logits, int n_tokens, int n_vocab, const int32_t* map, int* out, float* probs,
                            void* stream);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised. 
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

}  // namespace basalt::kernels
