// include/xolotl/spec/draft_ctx.hpp - a subset draft head's context rows: the tokens a conversation uses that its draft
// vocabulary lacks (its prompt's, then the target's picks), queued for spare rows after the subset's own.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xolotl::spec {

/// Host bookkeeping only: which tokens hold a row (the subset's, the ones given rows), the queue of tokens waiting for
/// one. The model gathers the queued tokens' head rows into its spare rows (take) and reads the rows through its map.
class DraftCtx {
public:
    /// `base`: the subset's tokens; `cap` spare rows, of which a prompt may take `prompt_cap`.
    void init(int64_t n_vocab, const int32_t* base, int64_t n_base, int64_t cap, int64_t prompt_cap) {
        in_.assign((size_t) n_vocab, 0);
        for (int64_t i = 0; i < n_base; ++i)
            if (base[i] >= 0 && base[i] < n_vocab) in_[(size_t) base[i]] = 1;
        cap_ = cap, prompt_cap_ = std::min(prompt_cap, cap);
        used_.clear(), queued_.clear();
    }
    bool on() const { return cap_ > 0; }
    int64_t rows() const { return (int64_t) used_.size(); }   ///< spare rows given out
    int64_t cap() const { return cap_; }

    /// A new prompt: when the rows cannot also hold its share, they are given back (the caller's map then shows none) and
    /// the prompt's tokens the subset lacks are queued, its latest ones first up to its share (the reply is likelier to
    /// repeat them), in the order of their last use.
    void prompt(const int32_t* t, int64_t n) {
        if (!on()) return;
        if (rows() + (int64_t) queued_.size() + prompt_cap_ > cap_) clear();
        std::vector<int32_t> pick;
        for (int64_t i = n - 1; i >= 0 && (int64_t) pick.size() < prompt_cap_; --i)
            if (lacks(t[i])) {
                in_[(size_t) t[i]] = 2;   // queued
                pick.push_back(t[i]);
            }
        queued_.insert(queued_.end(), pick.rbegin(), pick.rend());
    }
    /// A token the target picked (or a draft it accepted): queued when the subset lacks it and a row is left.
    void note(int32_t t) {
        if (!on() || !lacks(t) || rows() + (int64_t) queued_.size() >= cap_) return;
        in_[(size_t) t] = 2;
        queued_.push_back(t);
    }
    /// The queued tokens when at least `min` wait (`min` 0: any), padded to a multiple of `align` with the first of them
    /// (a repeated row scores as its first); they hold rows rows() .. after the call.
    std::vector<int32_t> take(int64_t min, int64_t align) {
        std::vector<int32_t> out;
        if (queued_.empty() || (int64_t) queued_.size() < min) return out;
        out.swap(queued_);
        while ((int64_t) out.size() % align != 0) out.push_back(out[0]);
        if (rows() + (int64_t) out.size() > cap_) {
            const size_t keep = (size_t) std::max<int64_t>(0, (cap_ - rows()) / align * align);
            for (size_t i = keep; i < out.size(); ++i) in_[(size_t) out[i]] = 0;
            out.resize(keep);
        }
        for (int32_t t : out) in_[(size_t) t] = 3;
        used_.insert(used_.end(), out.begin(), out.end());
        return out;
    }

private:
    bool lacks(int32_t t) const { return t >= 0 && t < (int64_t) in_.size() && in_[(size_t) t] == 0; }
    void clear() {
        for (int32_t t : used_) in_[(size_t) t] = 0;
        for (int32_t t : queued_) in_[(size_t) t] = 0;
        used_.clear(), queued_.clear();
    }
    std::vector<uint8_t> in_;   // 1 the subset's, 2 queued, 3 in a spare row
    std::vector<int32_t> used_, queued_;
    int64_t cap_ = 0, prompt_cap_ = 0;
};

}  // namespace xolotl::spec
