// src/core/head_draws.cpp - a request's logit bias, the masked redraw of a row and the rows' log probabilities.
#include "basalt/core/head_draws.hpp"

#include "basalt/kernels/logprobs.hpp"

namespace basalt::core {

bool HeadDraws::device_bias(float*& dev, const float* host, cudaStream_t stream, std::string& err) {
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (dev == nullptr) {
        dev = (float*) take_(bytes);
        if (dev == nullptr) {
            err = "out of device memory for a logit bias";
            return false;
        }
    }
    // on the sampling stream itself: a plain cudaMemcpy does not order against it, so a draw could read the previous bias
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "the logit bias upload failed";
        return false;
    }
    return true;
}

bool HeadDraws::device_mask(const uint32_t* host, cudaStream_t stream, std::string& err) {
    const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
    if (d_mask_ == nullptr) {
        d_mask_ = (uint32_t*) take_(bytes);
        if (d_mask_ == nullptr) {
            err = "out of device memory for a grammar mask";
            return false;
        }
    }
    if (cudaMemcpyAsync(d_mask_, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "the grammar mask upload failed";
        return false;
    }
    return true;
}

bool HeadDraws::set_bias(const float* host, cudaStream_t stream, std::string& err) {
    bias_on_ = host != nullptr;
    if (!bias_on_) return true;
    return device_bias(d_bias_, host, stream, err);
}

bool HeadDraws::redraw(const HeadRows& h, int row, kernels::SamplerParams sp, const uint32_t* mask, const float* bias,
                       bool reserve_wide, int32_t* d_pick, int32_t* h_pick, std::string& err) {
    if (mask && !device_mask(mask, h.stream, err)) return false;
    if (bias && !device_bias(d_resample_bias_, bias, h.stream, err)) return false;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = mask ? d_mask_ : nullptr;
    sp.counter += (uint64_t) row;
    if (reserve_wide && !sp.greedy && sp.temperature > 0.f &&
        kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
        !kernels::sampler_wide_reserve(n_vocab_, h.stream)) {
        err = "out of device memory for the sampler";
        return false;
    }
    const size_t at = (size_t) (h.row_of ? h.row_of[row] : row);
    kernels::sample_tokens(h.logits + at * (size_t) n_vocab_, 1, n_vocab_,
                           h.history_len > 0 ? h.history + at * (size_t) h.history_len : nullptr, h.history_len, sp, d_pick,
                           h.stream);
    if (cudaMemcpyAsync(h_pick, d_pick, sizeof(int32_t), cudaMemcpyDeviceToHost, h.stream) != cudaSuccess ||
        cudaStreamSynchronize(h.stream) != cudaSuccess) {
        err = "the masked draw failed";
        return false;
    }
    return true;
}

HeadDraws::Logprobs HeadDraws::logprobs(const HeadRows& h, int row0, int n, const int32_t* picks, int top, float* d_scratch,
                                        float* d_out, int32_t* d_picks, float* out) {
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, h.stream) != cudaSuccess)
        return Logprobs::picks;
    bool contiguous = true;   // rows that follow each other in `logits` go in one launch
    if (h.row_of)
        for (int i = 1; i < n; ++i) contiguous = contiguous && h.row_of[row0 + i] == h.row_of[row0] + i;
    if (contiguous) {
        const size_t at = (size_t) (h.row_of ? h.row_of[row0] : row0);
        kernels::row_logprobs(h.logits + at * (size_t) n_vocab_, n, n_vocab_, d_picks, top, d_out, d_scratch, h.stream);
    } else {
        for (int i = 0; i < n; ++i)
            kernels::row_logprobs(h.logits + (size_t) h.row_of[row0 + i] * (size_t) n_vocab_, 1, n_vocab_, d_picks + i, top,
                                  d_out + (size_t) i * kernels::kLogprobStride, d_scratch, h.stream);
    }
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                        h.stream) != cudaSuccess ||
        cudaStreamSynchronize(h.stream) != cudaSuccess)
        return Logprobs::rows;
    return Logprobs::ok;
}

}  // namespace basalt::core
