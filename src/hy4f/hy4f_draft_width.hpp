// Choose the greedy verify width. Only the target's exact verification emits tokens.
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "hy4f.hpp"

namespace strata::hy4f {

class DraftWidth {
    struct Bin {
        int seen = 0;
        int kept = 0;
    };
    std::array<std::array<Bin, 4>, 3> bins_{};
    std::array<int, 3> bin_{};
    std::array<double, 3> probabilities_{};
    bool enabled_;
    double prefix_ = 1.0;

public:
    explicit DraftWidth(bool allow) : enabled_(allow && std::getenv("HY4F_DYNAMIC_SPEC")) {}
    bool enabled() const { return enabled_; }
    void begin() { prefix_ = 1.0; }

    // Given a draft already computed, decide if adding its verify row is worthwhile.
    bool offer(int depth, const Model& model, int token) {
        if (!enabled()) return true;
        const float margin = model.draft_margin(token);
        int b = (margin >= 0.5f) + (margin >= 1.5f) + (margin >= 3.0f);
        const Bin& obs = bins_[depth][b];
        constexpr double prior[3][4] = {{0.60, 0.75, 0.87, 0.96},
                                         {0.48, 0.67, 0.84, 0.94},
                                         {0.44, 0.63, 0.80, 0.92}};
        const double p = (obs.kept + 12.0 * prior[depth][b]) / (obs.seen + 12.0);
        bin_[depth] = b;
        probabilities_[depth] = p;
        prefix_ *= p;
        // Delta verify time 2.0 / 2.7 / 3.1 ms per row at ~145 tok/s.  HY4F_SPEC_POLICY=1 replaces this table with the
        // measured per-T EMA (hy4f_spec_policy.hpp), so serve's draft loop does not use DraftWidth then.
        constexpr double verify_cost[3] = {0.29, 0.39, 0.45};
        return depth == 0 || prefix_ >= verify_cost[depth];
    }
    bool extend(int depth) const {
        if (!enabled()) return true;
        // The next draft costs a forward through the MTP layer as well as a
        // verify row. The current draft is known; the next one's margin is not.
        const double next_p = 0.55 + 0.32 * probabilities_[depth];
        return prefix_ * next_p > (depth == 0 ? 0.50 : 0.57);
    }
    void observe(int offered, int kept) {
        if (!enabled()) return;
        for (int i = 0; i < offered && i <= kept; ++i) {
            Bin& b = bins_[i][bin_[i]];
            ++b.seen;
            b.kept += i < kept;
        }
    }
    // The bins as telemetry (HY4F_SPEC_STATS): depth:kept/seen, the last margin bin and the acceptance it gave.
    std::string state() const {
        std::string out;
        char b[96];
        for (int d = 0; d < 3; ++d) {
            int seen = 0, kept = 0;
            for (const Bin& x : bins_[d]) {
                seen += x.seen;
                kept += x.kept;
            }
            std::snprintf(b, sizeof b, "%sd%d=%d/%d(b%d,%.2f)", d ? "," : "", d, kept, seen, bin_[d],
                          probabilities_[d]);
            out += b;
        }
        return out;
    }
};

}  // namespace strata::hy4f
