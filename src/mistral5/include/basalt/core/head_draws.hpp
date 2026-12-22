// include/basalt/core/head_draws.hpp - the requests on a window's head rows that every model answers the same way: a
// request's logit bias on the card, a row drawn again under a grammar mask, and the rows' log probabilities.
//
// A session holds one HeadDraws and forwards the engine's calls to it (model::ModelSession::set_logit_bias, resample_row,
// row_logprobs). The session says where its head rows stand at each call (HeadRows) and keeps what is its own: the card
// it makes current, its range checks and the wording of its errors. The window's own draw stays with the session; it
// reads the request's bias through bias().
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::core {

/// Where a window left its head rows, as the session states it at each call.
struct HeadRows {
    const float* logits = nullptr;      ///< [rows][n_vocab] on the current card
    cudaStream_t stream = nullptr;      ///< the stream the window's draws ran on
    const int32_t* history = nullptr;   ///< [rows][history_len] on the card, the penalties' tokens of each row; null: none
    int history_len = 0;
    const int* row_of = nullptr;        ///< a request's row -> its row of `logits` and `history`; null: the same row
};

class HeadDraws {
public:
    /// Device memory the session owns from then on (it frees it with its other buffers); null when there is none.
    using Take = std::function<void*(size_t bytes)>;

    /// Before the first request: the vocabulary, and how the buffers below are taken (each once, at its first use).
    void init(int n_vocab, Take take) {
        n_vocab_ = n_vocab;
        take_ = std::move(take);
    }

    /// The request's bias for the draws that follow (null: none), uploaded on `stream` so a draw queued after it reads it.
    bool set_bias(const float* host, cudaStream_t stream, std::string& err);
    /// The device copy of the request's bias while one is set, else null: what a window's draw adds to its logits.
    const float* bias() const { return bias_on_ ? d_bias_ : nullptr; }
    bool bias_on() const { return bias_on_; }

    /// Row `row` of the last window drawn again with the window's sampler `sp` at draw `sp.counter + row`, under `mask`
    /// (packed, (n_vocab + 31) / 32 words; null: none) and `bias` (n_vocab floats, in place of the request's; null: the
    /// request's). The pick lands in `h_pick[0]` through the device word `d_pick`, synced. `reserve_wide`: the wide
    /// sampler's buffers are made here when `sp` samples a list past the narrow path.
    bool redraw(const HeadRows& h, int row, kernels::SamplerParams sp, const uint32_t* mask, const float* bias,
                bool reserve_wide, int32_t* d_pick, int32_t* h_pick, std::string& err);

    /// What failed in logprobs(): the picks' upload, or the kernel, the rows' copy back or the sync.
    enum class Logprobs { ok, picks, rows };
    /// Rows row0 .. row0 + n of the last window: kernels::kLogprobStride floats a row to the host `out`, synced. `d_scratch`
    /// (kernels::row_logprobs_scratch_floats), `d_out` (n rows) and `d_picks` (n) are the session's device buffers.
    Logprobs logprobs(const HeadRows& h, int row0, int n, const int32_t* picks, int top, float* d_scratch, float* d_out,
                      int32_t* d_picks, float* out);

private:
    bool device_bias(float*& dev, const float* host, cudaStream_t stream, std::string& err);
    bool device_mask(const uint32_t* host, cudaStream_t stream, std::string& err);

    int n_vocab_ = 0;
    Take take_;
    float* d_bias_ = nullptr;            // the request's bias
    float* d_resample_bias_ = nullptr;   // one redraw's own bias
    uint32_t* d_mask_ = nullptr;         // one redraw's grammar mask
    bool bias_on_ = false;
};

}  // namespace basalt::core
