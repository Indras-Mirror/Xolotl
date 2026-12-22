// src/models/deepseek41/dspark.hpp - the DSpark drafter: three DeepSeek-V4.1 stages (window-only attention, 128 routed
// MXFP4 experts with top-3 and a shared expert, single-pass hyper-connections), a block-parallel pass over
// [anchor, mask x4], and the Markov and confidence heads. It shares the main model's token embedding and output matrix.
//
// The main model hands it, for every committed position, the mean over the four hyper-connection streams of the inputs
// of its target layers; `inject` turns them into each stage's window latent. `draft_begin` runs the block for the next
// position on a stream of its own and `draft_end` waits for it, so host work can overlap the block.
//
// One drafter serves every session: each holds a window of its own (`open_window`), the rows of its conversation.
// The stages read one set of rings; a call for another window first moves the rings out to their owner's store and
// that window's rows in.
#pragma once

#include "models/deepseek41/dspark_kernels.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xolotl::models::deepseek41 {

class DsModel;

constexpr int kDsparkBlock = 5;     ///< rows of a block: the anchor and four mask tokens
constexpr int kDsparkWindow = 128;  ///< positions before the block a stage attends
constexpr int kDsparkStages = 3;    ///< DeepSeek-V4.1 stages the drafter runs
constexpr int kDsparkExperts = 128; ///< routed experts of each stage

/// The file in data/profiles that ranks each stage's experts, most routed first. It ranks the drafter's own experts, so
/// every pack reads the same file whatever its own expert count, a pack with experts removed included.
inline std::string dspark_ranking_file() {
    return "deepseek41-dspark-" + std::to_string(kDsparkStages) + "x" + std::to_string(kDsparkExperts) + ".prof";
}

/// That file under `profile_dir`; empty when there is no folder.
inline std::string dspark_ranking_path(const std::string& profile_dir) {
    return profile_dir.empty() ? std::string() : profile_dir + "/" + dspark_ranking_file();
}

struct DsparkDraft {
    int n = 0;                                   ///< the drafts the block made
    bool drawn = false;                          ///< true when drawn stochastically (q_ids/q_p populated)
    int64_t pos = -1;                            ///< anchor position this block was drafted from
    int32_t anchor = -1;                         ///< anchor token id this block was drafted from
    int32_t token[kDsparkBlock];                 ///< token[i] proposes the position i + 1 after the anchor
    float conf[kDsparkBlock];                    ///< the confidence head's estimate that token[i] is accepted
    int32_t q_ids[kDsparkBlock][kDsparkQMax];    ///< proposal support token ids per draft (-1 padded)
    float q_p[kDsparkBlock][kDsparkQMax];        ///< normalized proposal probabilities per draft (0.0f padded)
};

struct DsparkBatchItem {
    int window = -1;
    int32_t anchor = -1;
    int64_t pos = 0;
    int n_out = kDsparkBlock;
    const DsparkDrawMeta* draw = nullptr;        ///< null or temperature <= 0: greedy
};

/// The experts each of `stages` stages keeps: its first `keep` in the ranked (stage, expert) pairs, topped up in index order
/// when the ranking names fewer, in ascending order.
std::vector<std::vector<int>> dspark_kept_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked, int stages, int experts,
                                                  int keep);

class DsparkDrafter {
public:
    ~DsparkDrafter();

    /// Loads the pack's dspark/gguf section onto `device` (weights, a window ring per stage, scratch). Null with `err` set
    /// on failure.
    /// `ranking` (the format of data/profiles, a pair per stage and expert, most routed first): each stage keeps its `keep`
    /// most routed experts (0: all) and the router picks among them; without the file every expert loads.
    /// `windows`: the sessions that will draft, each with a window of its own.
    static std::unique_ptr<DsparkDrafter> create(const DsModel& main, int device, const std::string& ranking, int keep,
                                                 int windows, std::string& err);

    /// The next of the `windows` the drafter was made for; -1 when all are taken.
    int open_window();
    /// Allocates and packs the drafter's Q6_K verify-head buffers after ExpertTier::attach(). When `!head_on_main`,
    /// allocates `owned_vproxy` only if `allow_owned` is true (zero expert slots displaced on the drafter card).
    void attach_vhead_proxy(bool allow_owned);

    /// Slot (0..n_target_layers) the main model's layer `il` fills in the feature rows, or -1.
    int feature_slot(int il) const;
    int feature_floats() const;   ///< n_target_layers * n_embd
    int device() const;
    uint64_t device_bytes() const;   ///< what it took on its card
    const std::string& kept() const;   ///< how many experts each stage kept, and why all when that was not asked

    /// Window `w`'s latents of positions pos0.. from `n_rows` rows of target features (host, feature_floats() each).
    bool inject(int w, int64_t pos0, int n_rows, const float* features, std::string& err);
    /// Window `w`'s latents from `n_rows` target feature rows already on `device()`, ordered after `ready_stream`.
    bool inject_device(int w, int64_t pos0, int n_rows, const float* dev_features, void* ready_stream,
                       std::string& err);
    /// The latents of a verify window's `n_rows` rows (at most 8, positions pos0..) made from their target features
    /// `features` (device, on the drafter's card, feature_floats() a row) once `ready` (an event of the stream that
    /// writes them) has passed, at low priority beside the window; `commit` then moves the accepted ones into window
    /// `w`. False when they cannot be staged here (another card), with nothing started.
    bool stage(int w, int64_t pos0, int n_rows, const float* features, void* ready, std::string& err);
    /// The first `n_rows` staged rows of window `w` from position pos0 into its rings, as `inject` of their features
    /// would leave them. False (nothing done) when those rows were not staged.
    bool commit(int w, int64_t pos0, int n_rows, std::string& err);
    /// Makes `stream` wait until the staged rows' features were read.
    void after_staging(void* stream);
    /// Starts the block over window `w` for the anchor token `anchor` at position `pos`; its first `n_out` rows become drafts.
    /// When `draw != nullptr && draw->temperature > 0.0f`, draws stochastically and exports proposal (q_ids, q_p).
    bool draft_begin(int w, int32_t anchor, int64_t pos, int n_out, std::string& err,
                     const DsparkDrawMeta* draw = nullptr);
    /// Waits for the block.
    bool draft_end(DsparkDraft& out, std::string& err);
    /// Runs `count` blocks in batched GPU passes (chunked internally), producing outputs bitwise identical to calling
    /// `draft_begin` + `draft_end` for each item in turn.
    bool draft_batch(const DsparkBatchItem* items, int count, DsparkDraft* out, std::string& err);
    /// Forgets window `w`'s rows at or above `pos`: another conversation's rows are not to be read.
    void forget_from(int w, int64_t pos);
    /// Forgets the whole of window `w`.
    void reset(int w);

private:
    struct Impl;
    explicit DsparkDrafter(std::unique_ptr<Impl> i);
    std::unique_ptr<Impl> p_;
};

}  // namespace xolotl::models::deepseek41
