// src/spec/draft_policy.cpp - see include/xolotl/spec/draft_policy.hpp.
#include "xolotl/spec/draft_policy.hpp"

#include <algorithm>

namespace xolotl::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only below the smallest measured size or
// while a single size is measured (two measured sizes give the cost of a row; measured round times replace both).
// `kShape` sits on the CPU-spilled MoE curve; `kResidentRow` is the flatter Tensor Core slope when all weights stay on card.
constexpr double kShape[] = {0.0,  1.0,  1.35, 1.7,  2.05, 2.45, 2.85, 3.25, 3.6,  3.95, 4.3,
                             4.65, 5.0,  5.35, 5.7,  6.05, 6.4,  6.75, 7.1,  7.45, 7.8,  8.15,
                             8.5,  8.85, 9.2,  9.55, 9.9,  10.25, 10.6, 10.95, 11.3, 11.65, 12.0};
static_assert(sizeof(kShape) / sizeof(kShape[0]) == DraftPolicy::kMaxT + 1, "kShape must cover 0..kMaxT");
constexpr double kResidentRow = 0.14;
// A round's cost is scale x base(size): the scale follows every round fast (the context grows, the tiers move, a
// request's first windows run cold), each size's base follows its own rounds slowly, so the costs of sizes not taken
// lately move with the ones taken
constexpr double kScaleAlpha = 0.2;
constexpr double kCostAlpha = 0.1;    // EMA weight of a size's new base
// A size's first rounds start from the base the other sizes imply, worth this many rounds: one cold round (a
// request's first windows run with the tiers still settling) cannot rule a size out
constexpr double kBasePrior = 3.0;
// Rounds after which a size's base is from another time (a cold start's, a past fixture's): the sizes measured since
// stand in for it until it is measured again, so a size measured dear once is not ruled out for good
constexpr long kStale = 64;
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// Stated chances: the bins' upper edges. A confidence head is best near 1, where long windows are decided, so the bins
// are finest there. Each bin starts from the stated chance, worth kChancePriorN tested drafts.
constexpr float kChanceEdge[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
constexpr double kChanceDecay = 0.98;
constexpr double kChancePriorN = 10.0;
constexpr double kProbeChance = 0.85;   // the joint chance at which a drafter window one row past the best is probed
// Drafting against plain rounds: the EMA weight of a round, the rounds a phase measures before it is judged, and the
// plain stretch's length (doubling from the first while drafting keeps losing). Plain rounds are measured again after
// kPlainStale rounds unless drafting returns kPlainSure times their rate.
constexpr double kRoundAlpha = 0.2;
constexpr int kProbeRounds = 8;
constexpr int kDraftStretch = 64;
constexpr int kPauseFirst = 16, kPauseMost = 256;
constexpr long kPlainStale = 512;
constexpr double kPlainSure = 1.5;

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed) {
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * (double) (t - 1);
        shape_[t] = (1.0 - w) * res + w * kShape[t];
    }
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

// measured fewer than kProbes times since it was new, or not for a long while
bool DraftPolicy::unmeasured(int t) const { return base_n_[t] < kBasePrior + kProbes || !recent(t); }

int DraftPolicy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) ++b;
    return b;
}

double DraftPolicy::chance_rate(float chance) const {
    const int b = chance_bin(chance);
    const double c = std::clamp((double) chance, 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
}

// each bin's rate at its top edge (a chance of 1 in the last bin): no stated chance gets more
double DraftPolicy::best_rate() const {
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
        const double top = b < kChanceBins - 1 ? (double) kChanceEdge[b] : 1.0;
        hi = std::max(hi, (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN));
    }
    return hi;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

bool DraftPolicy::recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }

double DraftPolicy::base(int t) const {
    if (recent(t)) return base_[t];
    // sizes measured lately (else any measured) stand in for t: interpolated, extrapolated by the cost of a row, or
    // scaled by the prior shape
    for (const bool lately : {true, false}) {
        const double b = base_from(t, lately);
        if (b > 0) return b;
    }
    return shape_[t];
}

double DraftPolicy::base_from(int t, bool lately) const {
    // the measured sizes next to t: between two, the line through them; above the largest, its line on from the two
    // largest (the cost of a row on this machine); below the smallest, or with one, the prior shape scales it
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) continue;
        if (u < t) { below = lo; lo = u; }
        else if (hi == 0) hi = u;
    }
    if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
    if (lo > 0 && below > 0)
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
    if (lo > 0) return base_[lo] * shape_[t] / shape_[lo];
    if (hi > 0) return base_[hi] * shape_[t] / shape_[hi];
    return -1.0;
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);       // before any round: the prior shape
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    const int t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) {
        Pick p;
        p.t = t;
        return p;
    }
    return lookup_over(t, mtp_tokens(t) / cost_ms(t), lookup_k, match);
}

DraftPolicy::Pick DraftPolicy::choose_window(const float* chance, int n, int lookup_k, int match) const {
    Pick p;
    p.t = window(chance, n);
    if (lookup_k <= 0) return p;
    return lookup_over(p.t, drafter_tokens(chance, p.t) / cost_ms(p.t), lookup_k, match);
}

double DraftPolicy::drafter_tokens(const float* chance, int t) const {
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e += all;
    }
    return e;
}

// `base`: the expected tokens per ms of the window of t the drafter would run
DraftPolicy::Pick DraftPolicy::lookup_over(int t, double base, int lookup_k, int match) const {
    Pick p;
    p.t = t;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet (or not for long), it is tried (verification keeps the output; only the one
    // round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

int DraftPolicy::window(const float* chance, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    // as for lookup windows: a size whose cost is only guessed (or old) is tried a few times when its drafts are
    // likely accepted, so a guessed or stale cost cannot keep the window from ever growing
    if (best_t < most && unmeasured(best_t + 1)) {
        double joint = 1.0;
        for (int i = 0; i < best_t; ++i) joint *= chance_rate(chance[i]);
        if (joint >= kProbeChance) ++best_t;
    }
    return best_t;
}

// window()'s choice with draft j's chance known and the later ones at best_rate(): the windows without draft j are
// priced exactly; one with it wins only above them (E grows with every chance), or by the probe one row past t = j + 1
bool DraftPolicy::may_verify(const float* chance, int j, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    if (j < 0 || j + 2 > most) return false;
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= j + 1; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    const double hi = best_rate();
    double joint = all * chance_rate(chance[j]);
    for (int t = j + 2; t <= most; ++t) {
        all *= t == j + 2 ? chance_rate(chance[j]) : hi;
        e += all;
        if (e / cost_ms(t) > best) return true;
    }
    return best_t == j + 1 && unmeasured(j + 2) && joint >= kProbeChance;
}

void DraftPolicy::observe_window(const float* chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe(false, t, accepted, 0, round_ms);
}

void DraftPolicy::observe_chances(const float* chance, int t, int accepted) {
    // drafts 0..accepted-1 were accepted given their prefix and draft `accepted` (if the window had it) was not; the
    // drafts after it were never tested
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
        const int b = chance_bin(chance[i]);
        c_ok_[b] = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
        c_n_[b] = kChanceDecay * c_n_[b] + 1.0;
    }
}

void DraftPolicy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) round_ms = shape_[t];
    if (round_ms > 0) {
        if (scale_ <= 0) scale_ = round_ms / shape_[t];          // the first round sets the scale
        if (!recent(t)) {                                        // new, or measured too long ago: start over from
            base_[t] = base(t);                                  // what the other sizes imply
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t] = (1.0 - w) * base_[t] + w * round_ms / scale_;
        base_n_[t] += 1.0;
        seen_[t] = round_;
    }
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    observe_cost(t, round_ms);
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

bool DraftPolicy::draft_next() {
    if (!timed_) return true;
    ++regime_round_;
    if (left_ > 0) {
        --left_;
        return drafting_;
    }
    // a phase ended: judge it
    const bool d_known = d_n_ >= kProbeRounds / 2, p_known = p_n_ >= kProbeRounds / 2;
    const double d = drafting_rate(), pl = plain_rate();
    if (!drafting_ && !probing_plain_) {   // a plain stretch ended: draft a probe to measure drafting again
        drafting_ = true;
        d_n_ = 0;
        left_ = kProbeRounds;
    } else if (!d_known) {
        drafting_ = true;
        left_ = kProbeRounds;
    } else if (!p_known || (regime_round_ - p_at_ > kPlainStale && d < kPlainSure * pl)) {   // measure plain rounds
        drafting_ = false;
        probing_plain_ = true;
        p_n_ = 0;
        left_ = kProbeRounds;
    } else if (d >= pl) {
        drafting_ = true;
        probing_plain_ = false;
        pause_ = 0;
        left_ = kDraftStretch;
    } else {
        drafting_ = false;
        probing_plain_ = false;
        pause_ = pause_ == 0 ? kPauseFirst : std::min(2 * pause_, kPauseMost);
        left_ = pause_;
    }
    if (left_ > 0) --left_;
    return drafting_;
}

void DraftPolicy::observe_round(bool verified, bool drafted, int t, int tokens, double round_ms) {
    if (!timed_ || round_ms <= 0.0) return;
    const auto ema = [](double& v, int n, double x) { v = n == 0 ? x : v + kRoundAlpha * (x - v); };
    if (verified && drafted) {
        ema(d_tok_, d_n_, (double) tokens);
        ema(d_ms_, d_n_, round_ms);
        ++d_n_;
    } else if (!verified && !drafted && t == 1) {
        ema(p_ms_, p_n_, round_ms);
        ++p_n_;
        p_at_ = regime_round_;
    }
}

}  // namespace xolotl::spec
