// include/xolotl/models/qwen4exp/decode/dmtp.hpp - the DMTP block drafter on the GPU (the pack's `dmtp` section, meta.dmtp;
// tools/convert/dmtp_attach.py).
//
// A DFlash 2 draft over hyper-connections that proposes T2..T7 behind the MTP's T1: one block `[A, T1, MASK+1 .. MASK+6]`
// of `block` rows at the positions pos .. pos + block - 1, bidirectional over its own rows.  Its state is `hc` streams a
// row; every sublayer (attention with an output gate, then a SwiGLU MLP, each between the two halves of a two-tap grouped
// dynamic convolution) reads the streams through a low-rank mix (a grouped zero-centered RMS norm, a sigmoid gate), and
// writes each stream back through its own gate (2 sigmoid(B xhat / hc)).  The MLP sublayer's output is clamped.  There is
// no block norm and no final norm: the final mixer's rows go to the target's head as they are.
// The T1 conditioner: the MTP's hidden h_mtp (the row that proposed T1), RMS-normed and passed through a low-rank pair,
// gives a delta added to T1's embedding before the streams replicate.
//
// Its context is the target's, as decode/dflash2.hpp describes it (taps, fc, hidden_norm, per layer k / v rings): the
// sliding layers keep `window` positions, the full-attention layers the whole context (`ctx_cells`).  Rows
// scored_first .. scored_last (each predicting the successor of the row before it) are scored by the target's head and the
// selector's walk, which starts from T1.  Without a bound head the block forward still runs (`draft_core`) and only the
// scoring is skipped.
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2_vocab_map.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::core {


/// The drafter's projections on the device.  Rounding changes the drafts; the target verifies each one.  Nvfp4: the
/// interleaved q/gate, k, v, o, gate, up and down in NVFP4 planes rounded from their Q8_0 (an fp16 scale per 32 values),
/// fc, the convolutions, the hc mixers and the conditioner in Q8 planes of that Q8_0.  The selector, the block-inject
/// rows and the norms stay as they are.
enum class DmtpWeights { Bf16, Nvfp4 };
/// --dmtp-weights' value (bf16 or nvfp4).
inline DmtpWeights dmtp_weights_of(const std::string& v) {
    return v == "nvfp4" ? DmtpWeights::Nvfp4 : DmtpWeights::Bf16;
}

struct DmtpConfig {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, rotary = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0, hc = 0, hc_lowrank = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f, clip = 0.0f;   // clip: the MLP sublayer's output clamp (0: off)
    std::vector<int> targets;       ///< zero-based ids of the target layers it taps, in the fc's order (the last layer allowed)
    std::vector<int> full_layers;   ///< drafter layers whose attention reads the whole context
    int t1_slot = 1;                ///< the block row that holds T1
    int scored_first = 1, scored_last = 6;   ///< the scored query rows, inclusive (each predicts its row's successor)
    int cond_rank = 256;
    float cond_eps = 1e-6f;
    /// meta.dmtp of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, DmtpConfig& out, std::string& err);
};

class DmtpDrafter {
public:
    DmtpDrafter() = default;
    ~DmtpDrafter();
    DmtpDrafter(const DmtpDrafter&) = delete;
    DmtpDrafter& operator=(const DmtpDrafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` ring sets (weights, rings, scratch, the head's 2-bit
    /// copy for a Q8_0 head of `head_bytes`).  The full-attention layers' rings hold `ctx_cells` positions each.
    static uint64_t plan_bytes(const DmtpConfig& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes, int64_t ctx_cells, DmtpWeights wf);
    /// Reads the section's weights to the current device (rounded as `wf` says) and allocates `sessions` ring sets; the
    /// full-attention layers' rings hold `ctx_cells` positions; `vocab`: the draft vocabulary (int32 ids), empty for none.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              int64_t ctx_cells, DmtpWeights wf, std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// The device bytes `bind` allocates after a `load` of this config and draft vocabulary, for a head of this form and
    /// `n_vocab` rows: the int8 head's top-k scratch (and map), the Q8_0 2-bit screen, or the logits and their log-prob
    /// scratch. From the pack and the flags alone: the start sizes its expert cache beside it, and --gpu-plan counts it.
    static uint64_t bind_bytes(const DmtpConfig& c, const FileRange& vocab, int64_t n_embd, const NativeHead::Form& head, int64_t n_vocab);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return loaded_; }
    const DmtpConfig& config() const { return c_; }
    int drafts() const { return c_.block - 2; }   // T1 comes from the MTP, not this drafter

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads'.  Row r's tap of target slot k is at taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// Lane 0's commit on an auxiliary stream behind `after`, joined back onto `s`.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i] (one pass of the projections over the window's rows, then each slot's rows into its rings).
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// One block [A, T1, mask+1..mask+6] at pos .. pos + block - 1 for session `sess`: the round is one captured
    /// graph launch (the staging copies, the MTP's T1, the gather, the block, the head and the selector, and the
    /// outputs are its nodes; `prewarm` captures it).  The drafts (T1 first, then ids and chances) land in pinned
    /// memory, read by `take`.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    /// The block forward on given embedding rows (the test's entry: no embedding table, no head): the same graph,
    /// captured once on its first call.  emb, device [block][n_embd], the tokens' rows (no delta); h_mtp, device
    /// [n_embd], the conditioner's input (its delta lands on row t1_slot).
    bool draft_core(int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, std::string& err);
    /// The last round's tokens and chances (T1 first, then drafts() of them; at most max_n; none without a head);
    /// syncs `s` — the round's one read.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);
    /// The MTP's device outputs the draft graph reads beside the MTP's captured hidden: the first draft's id, its
    /// chance, and the hidden the conditioner starts from.  Fixed locations; set once before `prewarm`.
    void set_draft_sources(const int32_t* t1_tok, const float* t1_prob, const float* h_mtp);
    /// Captures every session's draft graph now rather than at its first round (the rings' pointers bake in). After
    /// `bind` and `set_draft_sources`.
    bool prewarm(std::string& err);

    // Tests only: the last `draft_core`'s rows before the head, device [drafts()][n_embd] (the scored rows of the final
    // mixer's output), and its conditioner delta, device [n_embd].
    const float* debug_hidden() const { return hidden_ + (size_t) c_.scored_first * n_embd_; }
    const float* debug_delta() const { return delta_; }

    /// --exp dmtp_case=PATH (diagnostic): the commits from here on are shadowed on the host (at most 3000 context rows),
    /// and the first draft round at or past 50 rounds writes its case to PATH in the format
    /// tests/models/qwen4exp/dmtp_forward_test.cpp reads.  Call after `load`.
    void set_case_dump(std::string path);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;   // NVFP4: the matrix's FP32 multiplier
    };
    struct Mixer {   // a sublayer's read of the streams, or the final mixer's
        Mat down, up;
        float* norm = nullptr;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f, inject_a, inject_m;
        Mixer mix_a, mix_m;
        float *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
        bool full = false;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; int64_t cap = 0; };
    void gemm(const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;   // BF16 matrices, one call
    /// One call of up to three matrices of format `fmt`: w[i] ([rows[i]][K]) into y[i].
    void gemm(kernels::wgemm::Format fmt, const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K,
              const void* act, int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    /// One read of the streams: the normed rows xhat_, the low-rank gate, the mixed rows mixed_.
    void mix(const Mixer& m, const Mat& inject, int T, cudaStream_t s, float* out, int row0 = 0);
    /// The block's launch sequence, conditioner to selector (the draft graph's body, capture or replay).
    void block_seq(int sess, const float* emb, const float* h_mtp, cudaStream_t s);
    /// Captures session `sess`'s draft graph on the drafter's own stream.  `staged`: the serving round (the tokens'
    /// staging copies, the MTP's T1, the gather and the outputs are nodes); else the bare block (the test's entry).
    bool capture(int sess, bool staged, const float* emb, const float* h_mtp, std::string& err);
    /// One round: the staging writes, the graph's capture on its first use, its launch.
    bool draft_launch(int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, bool staged,
                      std::string& err);
    void* dev(size_t bytes, bool& ok);

    DmtpConfig c_;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int sliding_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // BF16 weights: the section's bytes on the device
    bool loaded_ = false;
    kernels::wgemm::Format big_ = kernels::wgemm::Format::Bf16;    // the interleaved q/gate, k, v, o, gate, up, down
    kernels::wgemm::Format small_ = kernels::wgemm::Format::Bf16;  // fc, the convolutions, the hc mixers, the conditioner
    Mat fc_;
    Mixer final_;
    Mat sel_h_;
    Mat cond_down_, cond_up_;
    float *hidden_norm_ = nullptr, *cond_norm_ = nullptr;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    static constexpr int kCaseRows = 3000;   ///< the case dump's context cap (the harness runs the same rows)
    Lane lane_[2];
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    void* act_ = nullptr;
    void* act_h_ = nullptr;   // NVFP4: the SwiGLU pair's bf16 rows for down
    float *kb_ = nullptr, *vb_ = nullptr;
    float *emb_ = nullptr, *mask_x_ = nullptr, *delta_ = nullptr, *hn_ = nullptr, *cd_ = nullptr;
    bool mask_x_set_ = false;
    float *x_ = nullptr, *xhat_ = nullptr, *z_ = nullptr, *gate_ = nullptr, *mixw_ = nullptr, *mixed_ = nullptr;
    float* inject_ = nullptr;
    float *bh_ = nullptr, *dyn_ = nullptr, *qfull_ = nullptr, *qo_ = nullptr, *ao_ = nullptr;
    float *ga_ = nullptr, *out_ = nullptr, *y_ = nullptr, *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *hidden_ = nullptr;
    float *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr, *selh_ = nullptr;
    void* hq_ = nullptr;
    void *screen_ = nullptr, *screen_scr_ = nullptr;   // the head's 2-bit copy and its scratch (a Q8_0 head)
    void* topk_scr_ = nullptr;   // head_i8 top-k scratch
    const uint8_t* i8_planes_ = nullptr;   // the int8 head as bit planes (NativeHead::i8p)
    const float* i8_scales_ = nullptr;
    FileRange vocab_;
    Dflash2VocabMap vocab_map_;
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    float* t1p_ = nullptr;   ///< the round's T1 chance, landed from the MTP's staging for the outputs
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned, mapped: m_meta_ / m_ids_ are their device twins
    float* h_conf_ = nullptr;
    int32_t* m_meta_ = nullptr;
    int32_t* m_ids_ = nullptr;
    float* m_conf_ = nullptr;
    const int32_t* t1_tok_ = nullptr;   ///< set_draft_sources: the MTP's first draft's id, device
    const float* t1_prob_ = nullptr;    ///< its chance, device
    const float* h_mtp_src_ = nullptr;  ///< the MTP's captured pre-head hidden (the conditioner's input)
    std::vector<cudaGraphExec_t> gexec_;   ///< per session: the captured draft round (the rings bake in)
    int64_t att_cells_ = 0;
    // the case dump (--exp dmtp_case=PATH): the context rows' taps and positions shadowed on the host while it waits
    // for the trigger round, then that round's rows beside them, written once
    std::string case_path_;
    float* case_hist_ = nullptr;      // pinned [kCaseRows][tap_ld()]
    std::vector<int64_t> case_pos_;
    float *case_emb_ = nullptr, *case_h_ = nullptr;   // pinned, the trigger round's block rows and h_mtp
    int32_t* case_tok_ = nullptr;    // pinned, the trigger round's tokens (T1 comes from the device)
    int64_t case_n_ = 0;
    int64_t case_at_pos_ = 0;   ///< the trigger round's block position
    bool case_dumped_ = false;
    void case_note(int lane, int row0, int n, int64_t pos, cudaStream_t s);
    void case_write(int64_t pos);
};

}  // namespace xolotl::core
