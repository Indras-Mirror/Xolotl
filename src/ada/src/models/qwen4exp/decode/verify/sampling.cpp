#include "xolotl/core/device_copy.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/platform/compiler.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/models/qwen4exp/kernels/i8p_head.hpp"
#include "xolotl/models/qwen4exp/kernels/q6k_head.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/sampler.hpp"
#include <exception>
#include <string>
#include <vector>

namespace xolotl::core {
using namespace verify_detail;

int Verifier::head_keep() const {
    using namespace xolotl::kernels;
    if (!head_sampling_) return 1;   // the recorded greedy pick only
    if (sampling_.logit_bias != nullptr) return 0;
    if (hist_d_ != nullptr && sampling_.penalty_last_n > 0 &&
        (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f || sampling_.penalty_present != 0.0f))
        return 0;
    if (phase_.active() ? sampling_.think_temperature <= 0.0f : (sampling_.greedy || sampling_.temperature <= 0.0f))
        return 1;
    const int n = sampler_list_len(sampling_.top_k, (int) n_vocab_);
    static_assert(kQ80pKeepMax == kI8pKeepMax, "both screened heads keep up to 64 rows a column");
    return n <= kQ80pKeepMax ? n : 0;
}

void Verifier::set_head_keep(int keep) {
    // the window records the two-stage head only where it ends the model, without the head split
    const bool on = head_keep_d_ != nullptr && le_ >= g_->n_layers && (hs_rows_ == 0 || hs_two_);
    head_screened_ = on && keep > 0;
    if (!on || keep == head_keep_set_) return;
    cudaMemsetAsync(head_keep_d_, keep, 1, cs_);   // the low byte: the value is 0..64, the rest of the word is 0
    head_keep_set_ = keep;
}

// on cs_, behind the window: whatever follows on the stream reads exact logits
bool Verifier::head_exact_again() const {
    if (!head_screened_) return true;
    const OnDevice on_device(device_);
    if (head_->i8p() != nullptr) {
        // a replayed window leaves the plane's host record at the last capture's: round it again from the head input
        xolotl::kernels::w8a8_quantize(head_mixed_, xq_, (int) g_->n_embd, last_t_, cs_);
        xolotl::kernels::i8p_head(head_->i8p(), (int) g_->n_embd, (int) n_vocab_, xq_, last_t_, head_logits_, cs_);
    } else
        xolotl::kernels::q80p_mmvq(head_->weights(), xq_, head_logits_, (int) g_->n_embd, (int) n_vocab_, last_t_, cs_);
    head_screened_ = false;
    return cudaPeekAtLastError() == cudaSuccess;
}

bool Verifier::exact_head_rows(int T, std::string& err) {
    using namespace xolotl::kernels;
    if (head_screened_) {
        if (head_exact_again()) return true;
        err = "verify head: the exact pass failed";
        return false;
    }
    if (head_ == nullptr || !head_->loaded() || head_->type() != 14 || vhead_scratch_ == nullptr || hs_rows_ > 0 ||
        g_ == nullptr || !q6k_vhead_supported((int) g_->n_embd, (int) n_vocab_, T))
        return true;                         // this window's head was exact
    const OnDevice on_device(device_);
    const int N = (int) g_->n_embd;
    try {
        if (q6k_head_supported(N, T))
            q6k_head_mmvq(head_->weights(), xq_, head_logits_, N, (int) n_vocab_, T, cs_);
        else
            native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, N, (int) n_vocab_, T, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify head: ") + e.what();
        return false;
    }
    return true;
}

bool Verifier::reserve_wide_sampler(std::string& err) {
    if (next_ != nullptr) return next_->reserve_wide_sampler(err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    if (xolotl::kernels::sampler_wide_reserve((int) n_vocab_, cs_)) return true;
    err = "the sampler has no VRAM for a list longer than 64 entries (top_k 0 or above 64): about " +
          std::to_string((16 * (int64_t) n_vocab_ >> 20) + 1) + " MiB plus the sort's own";
    return false;
}

bool Verifier::resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias,
                            int32_t& token, std::string& err) {
    if (next_ != nullptr) return next_->resample_row(t, pos0, allow_mask, n_words, bias, token, err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    const size_t want_words = ((size_t) n_vocab_ + 31u) / 32u;
    if (head_logits_ == nullptr || t < 0 || (allow_mask != nullptr && n_words != want_words)) {
        err = "resample_row: no such row or a bad mask";
        return false;
    }
    if (!head_exact_again()) { err = "resample_row: the exact head failed"; return false; }   // the mask reads every row
    if (allow_mask != nullptr) {
        const size_t bytes = want_words * sizeof(uint32_t);
        // on cs_ itself: the stream does not order against a plain cudaMemcpy, so the draw could read the previous mask
        if ((!row_mask_device_ && cudaMalloc((void**) &row_mask_device_, bytes) != cudaSuccess) ||
            cudaMemcpyAsync(row_mask_device_, allow_mask, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "resample_row: the mask upload failed";
            return false;
        }
    }
    if (bias != nullptr) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if ((!row_bias_device_ && cudaMalloc((void**) &row_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpyAsync(row_bias_device_, bias, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "resample_row: the bias upload failed";
            return false;
        }
    }
    // a batch window's row draws with its own slot's sampling and position, as the window drew it
    xolotl::kernels::SamplerParams sp;
    const int32_t* hist = nullptr;
    int hist_n = 0;
    if (last_batch_ && t < last_t_) {
        sp = slot_sp_[(size_t) last_rows_[t]];
        sp.counter = (uint64_t) last_pos_b_[t];
        if (bh_d_ != nullptr && sp.penalty_last_n > 0) { hist = bh_d_ + (size_t) t * (size_t) bh_len_; hist_n = bh_len_; }
        else sp.penalty_last_n = 0;
    } else {
        sp = sampling_;
        sp.counter = (uint64_t) pos0 + (uint64_t) t;
        if (hist_d_ != nullptr) { hist = hist_d_ + (size_t) t * (size_t) hist_len_; hist_n = (int) hist_len_; }
    }
    sp.allow_mask = allow_mask != nullptr ? row_mask_device_ : nullptr;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    if (bias != nullptr) sp.logit_bias = row_bias_device_;
    xolotl::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hist_n, sp,
                  m_out_, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "resample_row: the sampling failed"; return false; }
    token = ((volatile int32_t*) h_out_)[0];
    return true;
}

bool Verifier::row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded) {
    using xolotl::kernels::kLogprobStride;
    if (next_ != nullptr) return next_->row_logprobs(t0, n, picks, top, host, bounded);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || picks == nullptr || t0 < 0 || n <= 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && !bounded && !head_exact_again()) return false;
    if (lp_cap_ < (size_t) n) {
        if (lp_buf_ != nullptr) cudaFree(lp_buf_);
        lp_buf_ = nullptr;
        lp_cap_ = 0;
        const size_t floats = xolotl::kernels::row_logprobs_scratch_floats(n, (int) n_vocab_) + (size_t) n * (kLogprobStride + 1);
        if (cudaMalloc((void**) &lp_buf_, floats * sizeof(float)) != cudaSuccess) return false;
        lp_cap_ = (size_t) n;
    }
    float* d_out = lp_buf_ + xolotl::kernels::row_logprobs_scratch_floats((int) lp_cap_, (int) n_vocab_);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + lp_cap_ * kLogprobStride);
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) return false;
    xolotl::kernels::row_logprobs(head_logits_ + (size_t) t0 * (size_t) n_vocab_, n, (int) n_vocab_, d_picks, top, d_out,
                                  lp_buf_, cs_);
    return cudaMemcpyAsync(host, d_out, (size_t) n * kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, cs_) ==
               cudaSuccess && cudaStreamSynchronize(cs_) == cudaSuccess;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && (!head_exact_again() || cudaStreamSynchronize(cs_) != cudaSuccess)) return false;
    return xolotl::core::device_copy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace xolotl::core
