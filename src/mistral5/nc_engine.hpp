// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string abl_proj;               // --abl-proj FILE[:SCALE]: runtime uncensor sidecar (nc_abl.hpp)
    bool abl_capture = false;           // --abl-capture: stage each forward's last-token wide reads (abl_capture_append)
    std::string logits_dump;            // --logits-dump OUT: append f32 [vocab] logits at every position p % stride == stride-1
    int logits_stride = 32;             // --logits-stride N
    std::string exl3_dir;               // --exl3 DIR: XQ-EXL3 routed-expert sidecar (nc_exl3.hpp); unlisted experts keep MXFP4
    std::string capture_moe_dir;        // --capture-moe DIR: append every MoE block's routed-expert inputs (XQ calibration)
    std::string trunk_x3_dir;           // --trunk-x3 DIR: XQ-EXL3 dense trunk overlay (dense.exl3 + exl3_dense.txt); unlisted linears as-is
    std::string trunk_manifest;         // --trunk-manifest OUT: write "key N K" for every trunk linear the loader sees (XQ trunk tool)
    std::string capture_h_dir;          // --capture-h DIR: accumulate H = sum A^T A per trunk linear input, written at capture_h_flush
    std::string capture_h_keys;         // --capture-h-keys REGEX: only keys matching (ECMAScript, search) - all H at once may not fit
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // --abl-capture: append the last forward's staged wide reads, one f32 [n_blocks][2][dim] record, to `path`.
    bool abl_capture_append(const std::string& path, std::string& err);
    /// --capture-h: write DIR/<key>.h (f32 [K][K], "|" and "/" -> "@") + DIR/h_rows.txt "key K rows"; resets nothing.
    bool capture_h_flush(std::string& err);

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
