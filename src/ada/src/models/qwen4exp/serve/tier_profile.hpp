// src/models/qwen4exp/serve/tier_profile.hpp - periodic-save timing and in-flight residency helpers (CPU only).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

inline bool profile_save_due(bool enabled, double interval_min,
                             std::chrono::steady_clock::time_point saved_at,
                             std::chrono::steady_clock::time_point now) {
    if (!enabled || interval_min <= 0.0) return false;
    return now - saved_at >= std::chrono::duration<double, std::ratio<60>>(interval_min);
}

template <class Swap>
std::vector<uint8_t> profile_residency(int64_t n_expert, const std::vector<int32_t>& host_res,
                                       const std::vector<std::pair<int32_t, int32_t>>& pending,
                                       int xq_stage, const std::vector<Swap>& xq,
                                       const std::vector<uint8_t>& xq_copy_ok,
                                       const std::vector<std::pair<int32_t, int32_t>>& loan_entries,
                                       size_t loan_published) {
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    if (xq_stage != 0) {
        if (xq_stage == 1) {
            for (const Swap& x : xq)
                resident[(size_t) x.lout * (size_t) n_expert + (size_t) x.out] = 0;
        }
        for (size_t i = 0; i < xq.size(); ++i) {
            if (xq_stage == 2 && i < xq_copy_ok.size() && xq_copy_ok[i] == 0) continue;
            resident[(size_t) xq[i].layer * (size_t) n_expert + (size_t) xq[i].in] = 1;
        }
    }
    for (size_t i = loan_published; i < loan_entries.size(); ++i)
        resident[(size_t) loan_entries[i].first] = 1;
    return resident;
}

}  // namespace xolotl::models::qwen4exp::serve
