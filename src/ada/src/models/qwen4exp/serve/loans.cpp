// xolotl/program/serve/loans.cpp - see loans.hpp.
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "loans.hpp"

#include <algorithm>
#include <limits>

#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/prefill/chunk_plan.hpp"

#include "../load/engine_local.hpp"   // biggest_chunk
#include "../load/pin_plan.hpp"       // lend_slots_most
#include "../load/split_budget.hpp"   // explicit_loan_floor

namespace xolotl::models::qwen4exp::serve {

int64_t cache_slots_for(const xolotl::core::ExpertCache& xc, uint64_t need) {
    if (need == 0) return 0;
    if (xc.slot_offsets() != nullptr) {   // sized slots: from the end until they hold `need`
        if (xc.slots() <= 0 || xc.bytes() <= 0 || need > (uint64_t) xc.bytes()) return xc.slots() + 1;
        int64_t k = 0;
        while (k < xc.slots() &&
               (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[xc.slots() - k]) < need) ++k;
        return k;
    }
    const int64_t blob = (int64_t) xolotl::kernels::cpu::expert_layout().max_blob;
    if (blob <= 0) return xc.slots() + 1;
    return (int64_t) ((need - 1) / (uint64_t) blob + 1);
}

int64_t lend_slots(const xolotl::core::ExpertCache& xc, const xolotl::core::ModelGeometry& g,
                   const xolotl::core::SessionState& ss, int64_t cells) {
    return cache_slots_for(xc, xolotl::prefill::Prefill::bytes_needed(g, ss, cells));
}

int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
    if (tokens <= 0 || max_chunk <= 0) return 0;
    const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                ? tokens
                                : ((tokens + 255) / 256) * 256;
    return std::min(max_chunk, rounded);
}

std::pair<int64_t, int64_t> one_card_chunks(int64_t tokens, int64_t cap, bool head_ok, bool auto_fit) {
    constexpr int64_t kHeadChunk = 16384;   // the first chunk of a prompt above the chunk cap
    return xolotl::prefill::one_card_chunks(tokens, cap, head_ok && auto_fit, kHeadChunk);
}

std::vector<int64_t> chunk_list(int64_t tokens, int64_t chunk, int64_t head) {
    return xolotl::prefill::chunk_list(tokens, chunk, head);
}

int64_t plan_lend(int64_t& chunk, const xolotl::core::ExpertCache& xc, const xolotl::core::ModelGeometry& g,
                  const xolotl::core::SessionState& ss, bool prefill_auto, int64_t auto_ceiling, int auto_lend_pct) {
    const auto slots_for = [&](int64_t cells) { return lend_slots(xc, g, ss, cells); };
    if (prefill_auto) {
        // The scan bisects on the 256-token grid `request_chunk` rounds to: `bytes_needed` is a sum of (T x positive
        // constant) terms plus a max of such sums, so it rises monotonically with T and so does every test below.

        // The ceiling rounds up to the grid the scan works on: a chunk is read in whole grid steps, so a ceiling a few
        // tokens under a prompt's length would split that prompt in two, and the tail chunk streams every expert of
        // every layer again for a few dozen tokens.
        const int64_t ceiling = (auto_ceiling + 255) / 256 * 256;
        const int64_t c = xolotl::models::qwen4exp::engine_local::biggest_chunk(ceiling, [&](int64_t t) -> bool {
            const int64_t k = slots_for(t);
            return k <= generate::lend_slots_most(xc.slots(), auto_lend_pct);
        });
        if (c > 0) { chunk = c; return slots_for(c); }
        return 0;
    }
    const int64_t floor_c = generate::explicit_loan_floor(chunk);
    for (int64_t c = chunk; c >= floor_c; c /= 2) {
        const int64_t k = slots_for(c);
        if (k <= generate::lend_slots_most(xc.slots(), 100)) { chunk = c; return k; }
    }
    return 0;
}

}  // namespace xolotl::models::qwen4exp::serve
