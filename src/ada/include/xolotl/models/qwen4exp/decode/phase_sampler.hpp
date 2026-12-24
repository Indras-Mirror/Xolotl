// include/xolotl/models/qwen4exp/decode/phase_sampler.hpp - per-phase sampling for the verify window's head.
//
// A request may run its thinking block at one temperature and its answer at another (`thinking_temperature`,
// serve/configuration/sampling.md).  The closing tag arrives either as one added special token or as the
// ordinary tokens that spell it (`</`, `think`, `>`), so the engine takes both forms.  While the reply is inside
// its thinking block the head samples at the thinking temperature; the tag ends that block and `temperature`
// applies from then on.  The state is per reply: reset() takes a request's settings, observe() sees each
// window's picks in order, so a window's picks never depend on an earlier request's phase.
#pragma once

#include <cstdint>

namespace xolotl::models::qwen4exp {

struct PhaseSampler {
    bool enabled = false;             // think_temperature >= 0 and a closing tag is known
    bool answer = false;              // the closing tag has been seen: `temperature` applies
    float think_temperature = -1.0f;  // the thinking block's temperature
    int32_t close_id = -1;            // a single-token `</think>`, when the vocabulary has one
    int32_t seq[4] = {-1, -1, -1, -1};// or the tag spelled as ordinary tokens
    int seq_n = 0;
    int matched = 0;                  // the seq prefix matched so far

    /// A request's phase settings; a negative temperature or no closing tag disables the phase.
    void reset(float think, int32_t id, const int32_t* sequence = nullptr, int n = 0) {
        think_temperature = think;
        close_id = id;
        seq_n = n > 0 && n <= 4 ? n : 0;
        for (int i = 0; i < 4; ++i) seq[i] = i < seq_n ? sequence[i] : -1;
        matched = 0;
        enabled = think >= 0.0f && (id >= 0 || seq_n > 0);
        answer = false;
    }
    /// The phase whose temperature applies now: thinking until the closing tag has been seen.
    bool active() const { return enabled && !answer; }
    /// The temperature the head samples at: the thinking one inside the block, `answer_temperature` after.
    float effective(float answer_temperature) const { return active() ? think_temperature : answer_temperature; }
    /// Feed the window's picks in order; true when this call ended the thinking block.
    bool observe(const int32_t* tokens, int n) {
        if (!active() || tokens == nullptr) return false;
        for (int t = 0; t < n; ++t) {
            bool hit = tokens[t] == close_id;
            if (!hit && seq_n > 0) {
                if (tokens[t] == seq[matched]) {
                    if (++matched == seq_n) hit = true;
                } else {
                    matched = tokens[t] == seq[0] ? 1 : 0;
                }
            }
            if (hit) {
                answer = true;
                return true;
            }
        }
        return false;
    }
};

}  // namespace xolotl::models::qwen4exp
