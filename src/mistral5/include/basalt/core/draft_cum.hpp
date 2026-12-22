// include/basalt/core/draft_cum.hpp - the cumulative draft-length rule.
//
// The MTP chain keeps draft j while the estimated chance that drafts 0..j are ALL accepted stays at or above the
// threshold: the product over i <= j of acc(p_i), where acc maps a draft probability to the acceptance rate the drafter's table
// (draft_cum_acc) gives that probability bin.  A middling first draft is cheap to verify and still often right, so it is proposed; a long
// run of merely high probabilities stops once the joint chance decays.  The host (the window size, the draft loop)
// and the device (the conditional draft graph) evaluate the same products in the same order, so they agree exactly.
// Only what is proposed changes: acceptance and outputs stay exact.
#pragma once

#include "basalt/core/diag.hpp"

#include <cmath>

#if defined(__CUDACC__)
#define DRAFT_CUM_HD __host__ __device__
#else
#define DRAFT_CUM_HD
#endif

namespace basalt::core {

/// The drafter whose bin table the rule reads: the one the pack carries and the engine runs.  Each table is set for its
/// own drafter, since a deeper window costs each drafter's model a different amount.
enum class DraftCumTable : int {
    Mtp,       ///< the MTP chain (draft head + MTP layer, one token a step)
    Dflash2,   ///< the DFlash2 block drafter
};

/// The acceptance rate the rule assigns a sampled draft by its probability bin.
///  - DFlash2: the acceptance measured over 76,100 verified DFlash2 windows (the bin below 0.30 was never observed).
///  - MTP: the bins the rule was tuned with before the DFlash2 calibration.  The MTP chain on a pack that streams
///    experts from RAM pays for every extra verified token in expert reads, so the lower values (shorter windows)
///    give more tokens a second there.
DRAFT_CUM_HD inline float draft_cum_acc(DraftCumTable t, float p) {
    if (t == DraftCumTable::Dflash2)
        return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
             : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.26f : p < 0.70f ? 0.43f : p < 0.80f ? 0.51f
         : p < 0.90f ? 0.59f : p < 0.95f ? 0.66f : p < 0.99f ? 0.79f : 0.96f;
}

/// Whether draft j stays in the window: prod_{i <= j} acc(probs[i]) >= th.
DRAFT_CUM_HD inline bool draft_keep(DraftCumTable t, const float* probs, int j, float th) {
    float c = 1.0f;
    for (int i = 0; i <= j; ++i) c = c * draft_cum_acc(t, probs[i]);
    return c >= th;
}

/// The rule's base threshold: what a request starts from and the device graph's default.
constexpr float kDraftCumBase0 = 0.35f;

/// The CPU-served expert bytes per expert slot, in MB, set once when the expert tiers are final.  Each extra verified
/// token adds distinct experts the CPU must read from RAM, so a pack that leaves more bytes in RAM pays more per extra
/// token; the rule's threshold rises with it.  Fixed by the pack and its placement, never by timing.
inline float& draft_cum_cpu_mb() { static float v = 0.0f; return v; }
inline float draft_cum_scale() {
    constexpr float kLoMb = 1.1f, kHiMb = 3.5f, kMax = 1.5f;
    const float t = (draft_cum_cpu_mb() - kLoMb) / (kHiMb - kLoMb);
    return 1.0f + (kMax - 1.0f) * (t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t);
}
inline float draft_cum_base() { return kDraftCumBase0 * draft_cum_scale() * (float) exp_flag("cum_scale", 1.0); }

/// Per-request threshold.  The threshold falls from the base toward kLo as the
/// request's drafts are accepted more often than the bin table predicts: when they run well, longer windows pay.  The
/// observed and expected accepted counts decay per window; the ratio sets the threshold along a linear ramp.  The
/// window's value is fixed before its drafts are made and shared by the host rule and the device graph.
struct DraftCumAdapt {
    DraftCumTable table;             ///< the drafter's bins
    float base = draft_cum_base();   ///< the threshold while nothing is known
    double obs = 0.0, exp = 0.0;
    float cur = base;

    explicit DraftCumAdapt(DraftCumTable t) : table(t) {}
    float th() const { return cur; }
    bool keep(const float* probs, int j) const { return draft_keep(table, probs, j, cur); }

    /// One verified window of the MTP chain: `n` drafts were offered with probabilities probs[0..n), `acc` accepted.
    void observe(const float* probs, int n, int acc) {
        if (n <= 0) return;
        double c = 1.0, e = 0.0;
        for (int j = 0; j < n; ++j) { c *= (double) draft_cum_acc(table, probs[j]); e += c; }
        observe_expected(e, acc);
    }
    /// A window in which `e` drafts were expected accepted and `acc` were.
    void observe_expected(double e, int acc) {
        constexpr double kDecay = 0.97, kRlo = 0.9, kRhi = 1.1;
        const float kLo = 0.25f * draft_cum_scale() * (float) exp_flag("cum_scale", 1.0);
        obs = obs * kDecay + (double) acc;
        exp = exp * kDecay + e;
        if (exp < 0.5) return;
        const double t = std::fmin(std::fmax((obs / exp - kRlo) / (kRhi - kRlo), 0.0), 1.0);
        cur = base + (float) t * (std::fmin(kLo, base) - base);
    }
};

/// The cost-aware draft rule (NInfer's speculative controller, models/common/speculative/controller.cpp, Apache-2.0):
/// draft j's chance of acceptance given its prefix blends the request's measured survival at depth j with the draft's
/// own probability in log-odds (0.35 / 0.65), and a draft stays in the chain while it raises the expected tokens per ms
/// of the window: c_j * cost(j + 1) >= E_j * (cost(j + 2) - cost(j + 1)), where c_j is the chance that drafts 0..j are
/// all accepted, E_j = 1 + c_0 + ... + c_{j-1} the window's expected tokens without draft j, and cost(t) the measured
/// round time of a window of t rows.  The host fills it before each chain; the device's conditional graph and the
/// host's wait apply the same arithmetic in the same order.
constexpr int kDraftRuleMax = 16;
struct DraftRule {
    float on = 0.0f;                     ///< > 0.5: this rule; else the cumulative threshold
    float cost[kDraftRuleMax + 2] = {};  ///< round ms by window rows (index 0: a round that made no drafts)
    float hist[kDraftRuleMax] = {};      ///< measured survival by depth
};
constexpr int kDraftRuleWords = (int) (sizeof(DraftRule) / 4);

DRAFT_CUM_HD inline float draft_rule_chance(float hist, float p) {
    const float pc = p < 0.01f ? 0.01f : p > 0.99f ? 0.99f : p;
    const float x = 0.35f * logf(hist / (1.0f - hist)) + 0.65f * logf(pc / (1.0f - pc));
    return 1.0f / (1.0f + expf(-x));
}

/// Whether draft j stays: probs[0..j] are the drafts' own probabilities.
DRAFT_CUM_HD inline bool draft_rule_keep(const float* probs, int j, const DraftRule& r) {
    if (j + 2 > kDraftRuleMax + 1) return false;
    float c = 1.0f, e = 1.0f;
    for (int i = 0; i < j; ++i) {
        c = c * draft_rule_chance(r.hist[i], probs[i]);
        e = e + c;
    }
    c = c * draft_rule_chance(r.hist[j], probs[j]);
    return c * r.cost[j + 1] >= e * (r.cost[j + 2] - r.cost[j + 1]);
}

#if !defined(__CUDA_ARCH__)
/// One request stream's state for DraftRule: NInfer's SequenceSpeculativeState (decayed attempts and accepts by depth
/// under a Beta(2.4, 1) prior; deeper depths take a weaker prior when the first is weak) and the measured round time by
/// window size (an EMA per size, read through a weighted line over the sizes).
struct DraftRuleAdapt {
    static constexpr float kPriorAlpha = 2.4f, kPriorMass = 3.4f;
    float attempts[kDraftRuleMax] = {}, accepts[kDraftRuleMax] = {};
    double ms[kDraftRuleMax + 2] = {}, n[kDraftRuleMax + 2] = {};
    int warm[kDraftRuleMax + 2] = {};
    float top1 = -1.0f;   ///< the target's probability of its own pick after a window without drafts (< 0: none)
    bool use_top1 = false;

    void observe(int drafts, int accepted) {   // a window of `drafts` drafts of which `accepted` were kept
        if (drafts > 0) top1 = -1.0f;
        const float d = drafts > 0 ? 0.92f : 0.95f;
        for (int j = 0; j < kDraftRuleMax; ++j) { attempts[j] *= d; accepts[j] *= d; }
        const int tested = drafts < accepted + 1 ? drafts : accepted + 1;
        for (int j = 0; j < tested && j < kDraftRuleMax; ++j) {
            attempts[j] += 1.0f;
            accepts[j] += j < accepted ? 1.0f : 0.0f;
        }
    }
    void observe_ms(int t, double round_ms) {
        if (t < 0 || t > kDraftRuleMax + 1 || !(round_ms > 0.0)) return;   // t 0: a round that made no drafts
        if (warm[t] < 2) { ++warm[t]; return; }   // a size's first rounds capture its graphs
        constexpr double kA = 0.1, kDecay = 0.995;
        for (int k = 0; k <= kDraftRuleMax + 1; ++k) n[k] *= kDecay;   // sizes not taken lately weigh less
        ms[t] = n[t] < 0.5 ? round_ms : (1.0 - kA) * ms[t] + kA * round_ms;
        n[t] += 1.0;
    }
    /// A weighted line through the sizes' measured times: the round time is close to linear in the rows, and a size
    /// measured dear once (or long ago) moves with the others instead of ruling itself out.
    double cost(int t) const {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int k = 1; k <= kDraftRuleMax + 1; ++k) {
            if (n[k] < 0.5) continue;
            const double w = n[k] < 16.0 ? n[k] : 16.0;
            sw += w; sx += w * k; sy += w * ms[k]; sxx += w * k * k; sxy += w * k * ms[k];
        }
        if (sw <= 0.0) return 1.0 + 0.17 * (t - 1);   // the shape of a resident window before any round
        const double my = sy / sw, mx = sx / sw, vx = sxx / sw - mx * mx;
        const double b = vx > 0.05 ? (sxy / sw - mx * my) / vx : 0.17 * my / (1.0 + 0.17 * (mx - 1.0));
        const double slope = b > 0.02 * my ? b : 0.02 * my;
        const double c = my + slope * ((double) t - mx);
        return c > 0.05 * my ? c : 0.05 * my;
    }
    void fill(DraftRule& r) const {
        r.on = 1.0f;
        for (int t = 1; t <= kDraftRuleMax + 1; ++t) r.cost[t] = (float) cost(t);
        r.cost[0] = n[0] >= 0.5 ? (float) ms[0] : r.cost[1];   // a round without drafts (until one is measured: one row's)
        const float emp0 = (kPriorAlpha + accepts[0]) / (kPriorMass + attempts[0]);
        const float deeper = emp0 < kPriorAlpha / kPriorMass ? kPriorMass * emp0 : kPriorAlpha;
        // after a window without drafts, the target's confidence in its pick moves the first depth's log-odds halfway
        // to it, the deeper ones by 0.85 a depth less (NInfer's predict_conditional_survival)
        const auto lg = [](float p) { p = p < 0.02f ? 0.02f : p > 0.98f ? 0.98f : p; return logf(p / (1.0f - p)); };
        float corr = use_top1 && top1 >= 0.0f ? 0.5f * (lg(top1) - lg(emp0)) : 0.0f;
        for (int j = 0; j < kDraftRuleMax; ++j) {
            float e = j == 0 ? emp0 : (deeper + accepts[j]) / (kPriorMass + attempts[j]);
            if (corr != 0.0f) { e = 1.0f / (1.0f + expf(-(lg(e) + corr))); corr *= 0.85f; }
            r.hist[j] = e < 0.02f ? 0.02f : e > 0.98f ? 0.98f : e;
        }
    }
    /// Whether a window without drafts pays best before any draft is made: the survival by depth alone (no draft's
    /// own probability yet), against the measured round times, up to `cap` rows.
    static bool skip_drafts(const DraftRule& r, int cap) {
        double c = 1.0, e = 1.0;
        const double one = 1.0 / r.cost[0];
        for (int t = 2; t <= cap && t <= kDraftRuleMax + 1; ++t) {
            c *= r.hist[t - 2];
            e += c;
            if (e / r.cost[t] > one) return false;
        }
        return true;
    }
    /// The window (1 + up to n drafts) with the most expected tokens per ms.
    static int window(const DraftRule& r, const float* probs, int n, int cap) {
        double c = 1.0, e = 1.0, best = 1.0 / r.cost[1];
        int best_t = 1;
        for (int t = 2; t <= n + 1 && t <= cap && t <= kDraftRuleMax + 1; ++t) {
            c *= draft_rule_chance(r.hist[t - 2], probs[t - 2]);
            e += c;
            if (e / r.cost[t] > best) { best = e / r.cost[t]; best_t = t; }
        }
        return best_t;
    }
};
#endif

}  // namespace basalt::core
