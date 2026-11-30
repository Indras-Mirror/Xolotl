// src/hy4f/hy4f_spec_policy.hpp - measured per-width cost/acceptance telemetry (HY4F_SPEC_STATS=1) and the
// cost-gated verify width (HY4F_SPEC_POLICY=1).  Both opt-in: with the env unset every caller keeps today's code path
// byte for byte.  The policy only chooses how many rows to verify; the tokens come from the target's exact verify, so
// greedy output is unchanged.
//
// Ported from **Strata draft_policy (Xolotl)** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors):
//   src/spec/draft_policy.cpp   cost_ms()/clamp_sample()/observe(): the per-width cost EMA (a running mean for its
//                               first samples, kCostAlpha after), the clamp_sample guard so one slow stretch is not
//                               taken as the cost, and choose()'s probe rule (kProbes / kStaleRounds,
//                               draft_policy.cpp:141-150, #1252) so a width is never priced out forever.
//   src/spec/controller.cpp     Controller::expected()/observe(): (1 + expected accepted) / cost(T), the per-position
//                               acceptance EMA with priors, and the pull-down of positions past a fully accepted
//                               window so the window can grow.
// hy4f already computes a greedy draft logit margin (hy4f.cu draft_margin, used by hy4f_draft_width.hpp); it enters
// position 0's estimate as a prior through the same margin bins as that file.
//
// CUDA-free on purpose: tests/hy4f/hy4f_spec_policy_test.cpp compiles it with plain g++.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::hy4f {

/// A knob is on unless the variable is unset or literally "0" (the engine's other env switches also test presence).
inline bool spec_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

inline constexpr int kSpecMaxT = 8;   // the widest verify any caller reports (the DT6 build verifies up to 6 rows)

/// Per-width telemetry, one entry per verify width T (rows).  Collected per request and for the session.
struct SpecStats {
    struct Width {
        long long rounds = 0;
        double ms_sum = 0.0;
        long long acc_sum = 0;
        std::array<long long, kSpecMaxT> reached{};   // draft position p (0-based) reached with its prefix kept
        std::array<long long, kSpecMaxT> kept{};      // ... and the draft at p was kept
        double ms() const { return rounds ? ms_sum / static_cast<double>(rounds) : 0.0; }
        double acc() const { return rounds ? static_cast<double>(acc_sum) / static_cast<double>(rounds) : 0.0; }
    };

    explicit SpecStats(bool on) : enabled(on) {}
    bool enabled = false;
    bool on() const { return enabled; }

    /// One verify round of T rows, the host-timed launch+sync (ms) and the number of drafts kept.
    void add(int t, double ms, int accepted) {
        if (!enabled || t < 1 || t > kSpecMaxT) return;
        Width& w = width[static_cast<size_t>(t)];
        ++w.rounds;
        w.ms_sum += ms;
        w.acc_sum += accepted;
        for (int p = 0; p + 1 < t; ++p) {
            if (accepted >= p) ++w.reached[static_cast<size_t>(p)];
            if (accepted > p) ++w.kept[static_cast<size_t>(p)];
        }
    }

    /// The parsable line for width T: rounds, mean verify ms, accepted drafts per round, and kept/reached per draft
    /// position (1-based; position 1 is the first draft).
    std::string line(int t) const {
        const Width& w = width[static_cast<size_t>(t)];
        char b[512];
        std::snprintf(b, sizeof b, "hy4f-spec T=%d rounds=%lld ms=%.2f acc=%.2f pos=", t, w.rounds, w.ms(), w.acc());
        std::string out = b;
        if (t <= 1) {
            out += "-";
        } else {
            for (int p = 0; p + 1 < t; ++p) {
                std::snprintf(b, sizeof b, "%s%lld/%lld", p ? "," : "", w.kept[static_cast<size_t>(p)],
                              w.reached[static_cast<size_t>(p)]);
                out += b;
            }
        }
        return out;
    }

    /// The DraftWidth / policy state for the same round, printed on its own line (a parser keys on T= for widths).
    void set_bins(const std::string& text) { bins = text; }

    void print(const char* tag) const {
        if (!enabled) return;
        for (int t = 1; t <= kSpecMaxT; ++t)
            if (width[static_cast<size_t>(t)].rounds > 0) std::printf("%s\n", line(t).c_str());
        if (!bins.empty())
            std::printf("hy4f-spec-src tag=%s %s\n", tag ? tag : "", bins.c_str());
        std::fflush(stdout);
    }

    std::array<Width, kSpecMaxT + 1> width{};
    std::string bins;
};

/// Cost-gated verify width.  Keeps a per-width EMA of the measured verify ms, the per-position acceptance EMA, and
/// picks the width maximising (1 + expected accepted tokens) / cost(T); unmeasured widths probe up, measured widths
/// not used for a while are re-probed.
class SpecPolicy {
public:
    static constexpr int kMaxT = 6;   // the DT6 build's widest verify (Vt[6]); callers clamp to their kernel width

    explicit SpecPolicy(bool on) : enabled_(on) {
        p_.fill(0.86);   // Strata controller.cpp's MTP per-position prior
    }
    bool enabled() const { return enabled_; }
    int max_width() const { return kMaxT; }
    int chosen() const { return chosen_; }

    /// The draft's greedy logit margin for the upcoming window's first position (Model::draft_margin).
    void hint_margin(float margin) {
        if (!enabled_ || !std::isfinite(margin)) return;
        hint_ = static_cast<double>(margin);
        has_hint_ = true;
    }

    /// The next verify width in rows (1..max_t).  Only widths already measured compete for the best rate; a width
    /// past the current pick that is unmeasured is probed while its expected rate at the guessed cost stays
    /// competitive (as in Strata's draft_policy.cpp choose()), and a stale measured width is re-probed: the initial
    /// guess or one slow stretch cannot veto a width for good.
    int choose(int max_t) {
        max_t = std::clamp(max_t, 1, kMaxT);
        if (!enabled_) {
            chosen_ = max_t;
            return max_t;
        }
        int best = 1;
        double best_rate = expected_tokens(1) / rel_cost(1);   // 1.0: one row, one token
        for (int t = 2; t <= max_t; ++t)
            if (n_[static_cast<size_t>(t)] > 0.0) {
                const double r = expected_tokens(t) / rel_cost(t);
                if (r > best_rate * (1.0 + kGain)) best = t, best_rate = r;
            }
        // Probe: an unmeasured width is tried while it still looks competitive at the guessed cost (at most kProbes
        // times), so a guess cannot veto it; a measured width unused for kStaleRounds is re-measured, so one slow
        // stretch cannot price it out forever (draft_policy.cpp:141-150).
        int probe = 0;
        for (int t = best + 1; t <= max_t && !probe; ++t)
            if (n_[static_cast<size_t>(t)] == 0.0 && tried_[static_cast<size_t>(t)] < kProbes &&
                expected_tokens(t) / rel_cost(t) > best_rate * (1.0 - kProbeSlack))
                probe = t;
        if (!probe)
            for (int t = 2; t <= max_t && !probe; ++t)
                if (n_[static_cast<size_t>(t)] > 0.0 && rounds_ - last_[static_cast<size_t>(t)] > kStaleRounds)
                    probe = t;
        if (probe) best = probe;
        chosen_ = best;
        return best;
    }

    /// One verify round: t rows, `accepted` drafts kept, the host-timed launch+sync in ms (<= 0: not timed).
    void observe(int t, int accepted, double ms) {
        if (!enabled_) return;
        t = std::clamp(t, 1, kMaxT);
        accepted = std::clamp(accepted, 0, t - 1);
        if (ms > 0.0) {
            double m = ms;
            if (n_[static_cast<size_t>(t)] > 0.0) m = std::min(m, 2.0 * cost_[static_cast<size_t>(t)]);   // clamp_sample
            const double a = std::max(kCostAlpha, 1.0 / (n_[static_cast<size_t>(t)] + 1.0));   // running mean first
            cost_[static_cast<size_t>(t)] = n_[static_cast<size_t>(t)] > 0.0
                                                ? (1.0 - a) * cost_[static_cast<size_t>(t)] + a * m
                                                : m;
            n_[static_cast<size_t>(t)] += 1.0;
            last_[static_cast<size_t>(t)] = rounds_;
        }
        tried_[static_cast<size_t>(t)] += 1.0;
        if (t >= 2) n0_ += 1.0;
        const int seen = std::min(t - 1, accepted + 1);
        for (int i = 0; i < seen; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            p_[static_cast<size_t>(i)] += kTokAlpha * (hit - p_[static_cast<size_t>(i)]);
        }
        // Everything drafted was accepted: the positions past the window were never tested and would keep their
        // prior forever, so the window could not grow (controller.cpp Controller::observe).
        if (t >= 2 && accepted == t - 1 && t - 1 < kMaxT)
            for (int i = t - 1; i < kMaxT; ++i)
                p_[static_cast<size_t>(i)] += kTokAlpha * (p_[static_cast<size_t>(t - 2)] - p_[static_cast<size_t>(i)]);
        rounds_ += 1.0;
        has_hint_ = false;
    }

    /// The measured (or guessed) verify time of T rows, relative to T=1.  1.0 at T=1 by definition.
    double rel_cost(int t) const { return cost_ms(t) / cost_ms(1); }
    /// 1 + the expected accepted drafts of a T-row verify, from the per-position acceptance.
    double expected_tokens(int t) const {
        t = std::clamp(t, 1, kMaxT);
        double e = 1.0, run = 1.0;
        for (int i = 0; i + 1 < t; ++i) {
            run *= i == 0 ? p0() : p_[static_cast<size_t>(i)];
            e += run;
        }
        return e;
    }
    double position_rate(int i) const { return p_[static_cast<size_t>(std::clamp(i, 0, kMaxT - 1))]; }
    double measured_ms(int t) const {
        t = std::clamp(t, 1, kMaxT);
        return n_[static_cast<size_t>(t)] > 0.0 ? cost_[static_cast<size_t>(t)] : 0.0;
    }
    double samples(int t) const { return n_[static_cast<size_t>(std::clamp(t, 1, kMaxT))]; }

    std::string state() const {
        char b[96];
        std::string out;
        std::snprintf(b, sizeof b, "chosen=T%d", chosen_);
        out += b;
        for (int t = 1; t <= kMaxT; ++t)
            if (n_[static_cast<size_t>(t)] > 0.0) {
                std::snprintf(b, sizeof b, " T%d=%.2fms(n=%.0f)", t, cost_[static_cast<size_t>(t)],
                              n_[static_cast<size_t>(t)]);
                out += b;
            }
        out += " p=";
        for (int i = 0; i < kMaxT; ++i) {
            std::snprintf(b, sizeof b, "%s%.2f", i ? "," : "", p_[static_cast<size_t>(i)]);
            out += b;
        }
        return out;
    }

private:
    // The shape used only for widths not measured yet: Strata's kShape, between its measured curves.
    static constexpr double kShape[kMaxT + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85};
    static constexpr double kCostAlpha = 0.1;    // EMA weight of a new verify time (draft_policy.cpp)
    static constexpr double kTokAlpha = 0.05;    // EMA weight of a new window outcome (controller.cpp)
    static constexpr double kGain = 0.05;        // a wider width must win by this much to displace the narrower
    static constexpr int kProbes = 3;            // an unmeasured width is tried this often before a guess vetoes it
    static constexpr double kStaleRounds = 300.0;   // ... and a measured width is re-measured after this many rounds
    static constexpr double kProbeSlack = 0.10;  // a guessed width must reach this share of the best measured rate

    double cost_ms(int t) const {
        t = std::clamp(t, 1, kMaxT);
        const size_t i = static_cast<size_t>(t);
        if (n_[i] > 0.0) return cost_[i];
        // Scale a guess from the measured widths, weighting each by how often it was seen (draft_policy.cpp).
        double num = 0.0, den = 0.0;
        for (int u = 1; u <= kMaxT; ++u) {
            const double nu = n_[static_cast<size_t>(u)];
            if (nu > 0.0) {
                const double w = std::min(nu, 20.0);
                num += w * cost_[static_cast<size_t>(u)] * kShape[t] / kShape[u];
                den += w;
            }
        }
        return den > 0.0 ? num / den : kShape[t];
    }

    // Position 0's estimate: the measured EMA blended with a margin-bin prior; the prior weighs 12 observations
    // (the same count hy4f_draft_width.hpp gives its bins), so a few real rounds take over.
    double p0() const {
        if (!has_hint_) return p_[0];
        const double prior = hint_ >= 3.0 ? 0.96 : hint_ >= 1.5 ? 0.87 : hint_ >= 0.5 ? 0.75 : 0.60;
        const double w = n0_ / (n0_ + 12.0);
        return w * p_[0] + (1.0 - w) * prior;
    }

    bool enabled_;
    std::array<double, kMaxT + 1> cost_{}, n_{}, last_{}, tried_{};
    std::array<double, kMaxT> p_{};
    double rounds_ = 0.0, n0_ = 0.0, hint_ = 0.0;
    bool has_hint_ = false;
    int chosen_ = 1;
};

}  // namespace strata::hy4f
