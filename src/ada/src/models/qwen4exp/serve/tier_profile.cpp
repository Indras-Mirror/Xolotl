// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

namespace xolotl::models::qwen4exp::serve {

void Session::between_requests() {
    if (!profile_save_due(!e_.heat.empty(), e_.o.expert_profile_save_min, e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic");
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    if (heat.empty()) return;
    const std::vector<uint8_t> resident =
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    std::string e;
    const auto ranked = xolotl::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (xolotl::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        xolotl::log::info("xolotl serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        xolotl::log::warn("xolotl serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

}  // namespace xolotl::models::qwen4exp::serve
