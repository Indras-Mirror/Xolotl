// include/strata/core/tap_plan.hpp - Xolotl: which tensor a DFlash2 tap row is read from (header-only, no GPU).
//
// A drafter pack lists the target layers whose hidden state it reads (the pack's `taps`, tools/dflash2_pack.py). Two tap styles
// exist (--draft-tap):
//
//   output       the layer's completed output: the residual after its FFN write, mean of the hyper-connection streams
//                (kernels::df2_tap_gr). Every Qwen3.8-Flash-Next pack was trained and measured on this; it stays the default.
//   block-input  the input of the NEXT layer's attention: after that layer's hyper-connection mix and norm (the verifier's and the
//                prefill's `mixed` row of the attention half), shape [tokens, n_embd]. The RadixArk Qwen4-35B-A3B DFlash2 drafter
//                (and SGLang / vLLM, which hook it at layer + 1) is trained on this tensor.
//
// With a loop adapter the core layers run more than once; both capture points sit inside the per-step schedule, so the last pass
// writes the tap last and the drafter reads the final pass (what the drafter saw in training: one pass of the full model).
#pragma once

#include <vector>

namespace strata::core::tap_plan {

/// The layer whose tensor answers target id `t`: itself (output) or the layer after it (block-input).
inline int layer_of(int t, bool block_input) { return block_input ? t + 1 : t; }

/// A target id the model can serve in either style: not the last layer (output: nothing follows it; block-input: no layer t + 1).
inline bool usable(int t, int n_layers) { return t >= 0 && t < n_layers - 1; }

/// The tapped layers (in the pack's order = the slot order of the landing buffer [rows][taps][n_embd]) that fall in [lb, le).
inline std::vector<int> layers_in(const std::vector<int>& targets, bool block_input, int lb, int le, int n_layers) {
    std::vector<int> out;
    for (int t : targets) {
        if (!usable(t, n_layers)) continue;
        const int l = layer_of(t, block_input);
        if (l >= lb && l < le) out.push_back(l);
    }
    return out;
}

/// Xolotl layer split: the slot of a stage's first tap among all of them (the usable targets whose tapped layer lies below
/// `lb`, in the pack's order). A stage's taps are contiguous in the landing row because the pack lists its targets ascending.
inline int slot0(const std::vector<int>& targets, bool block_input, int lb, int n_layers) {
    int n = 0;
    for (int t : targets) n += usable(t, n_layers) && layer_of(t, block_input) < lb ? 1 : 0;
    return n;
}

/// How many of the pack's targets are usable (the drafter allocates one landing row per tap; a short count means stale rows).
inline int usable_count(const std::vector<int>& targets, int n_layers) {
    int n = 0;
    for (int t : targets) n += usable(t, n_layers) ? 1 : 0;
    return n;
}

}  // namespace strata::core::tap_plan
