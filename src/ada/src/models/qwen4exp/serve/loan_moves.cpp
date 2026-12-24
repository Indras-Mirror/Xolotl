// xolotl/program/serve/loan_moves.cpp - see loan_moves.hpp.
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "loan_moves.hpp"

#include <algorithm>

namespace xolotl::models::qwen4exp::serve {

LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first) {
    LoanSplit s;
    for (const LentEntry& x : lent) (x.second >= first ? s.again : s.back).push_back(x);
    return s;
}

size_t loan_return_batch_end(size_t first, size_t count) {
    return first + std::min(kLoanReturnBatch, count - first);
}

void order_loan_return(std::vector<LentEntry>& entries, const std::vector<uint32_t>& hist,
                       const std::vector<int32_t>& profile) {
    std::sort(entries.begin(), entries.end(), [&](const LentEntry& a, const LentEntry& b) {
        const size_t ai = (size_t) a.first, bi = (size_t) b.first;
        const uint32_t au = ai < hist.size() ? hist[ai] : 0, bu = bi < hist.size() ? hist[bi] : 0;
        if (au != bu) return au > bu;
        const int32_t ar = ai < profile.size() ? profile[ai] : INT32_MAX;
        const int32_t br = bi < profile.size() ? profile[bi] : INT32_MAX;
        return ar != br ? ar < br : a.first < b.first;
    });
}

void LoanReturnState::begin(std::vector<LentEntry> lent, size_t n_experts) {
    entries = std::move(lent);
    protected_experts.assign(n_experts, 0);
    for (const LentEntry& entry : entries) protected_experts[(size_t) entry.first] = 1;
    landed = published = 0;
}

void LoanReturnState::clear() {
    entries.clear();
    protected_experts.clear();
    landed = published = 0;
}

void publish_loan_return(const std::vector<LentEntry>& entries, size_t published, size_t landed,
                         std::vector<int32_t>& residency) {
    for (size_t i = published; i < landed; ++i) {
        const auto& [expert, slot] = entries[i];
        residency[(size_t) expert] = slot;
    }
}

int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out) {
    int64_t routed = 0;
    std::vector<int32_t> hot, cold;
    for (int32_t ex = 0; ex < n; ++ex) {
        if (slot[ex] >= first) {
            if (use[ex] <= 0.0f) continue;
            ++routed;
            if (lent_out == nullptr || lent_out[ex] == 0 || in_ram[ex] != 0) hot.push_back(ex);
        } else if (slot[ex] >= 0 && in_ram[ex] != 0) {
            cold.push_back(ex);
        }
    }
    if (hot.empty() || cold.empty()) return routed;
    std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
    std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
        return use[a] != use[b] ? use[a] < use[b] : slot[a] > slot[b];   // then the profile's coldest
    });
    for (size_t k = 0; k < hot.size() && k < cold.size() && use[hot[k]] > use[cold[k]]; ++k)
        out.push_back({hot[k], cold[k], slot[hot[k]], slot[cold[k]], lent_out != nullptr && lent_out[hot[k]] != 0});
    return routed;
}

bool own_buffers_fit(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t need_bytes) {
    return need_bytes > 0 && free_bytes > reserve_bytes && need_bytes <= free_bytes - reserve_bytes;
}

}  // namespace xolotl::models::qwen4exp::serve
