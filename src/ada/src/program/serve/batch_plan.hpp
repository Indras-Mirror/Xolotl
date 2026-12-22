// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
#pragma once

#include "xolotl/kernels/window_segs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <functional>
#include <utility>
#include <vector>

namespace xolotl::program::serve {

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). After ingine-batch's
/// batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 4;

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                               int active_slots = 0) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, (size_t) active_slots) : n;
    const double theta = std::max(0.05, kConfident * (double) busy / (double) std::max<size_t>(busy, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < kSpecMin)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kSpecMin && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    return rows;
}

/// The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an
/// even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then fitted to the
/// round by batch_fair_shares. A split of one row a slot stays one row: a round where only some slots draft pays the
/// drafting slots' wider window for a few slots' drafts.
inline int full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}

/// The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model
/// gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), not over the
/// round's. Other models share the batch's rows over the round's slots.
inline int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft) {
    if (full_draft) return batch_rows;
    return std::max(job_slots, (batch_rows * job_slots + total_slots - 1) / total_slots);
}

/// The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full
/// draft model, else all the round's slots.
inline int pipeline_share_slots(int job_slots, int total_slots, bool full_draft) {
    return full_draft ? job_slots : total_slots;
}

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                                     size_t max_segs = xolotl::kernels::kWindowSegsMax) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
    }
    return out;
}

/// How a round's windows are cut into groups, by what the rounds measured: a model's cost a row is not smooth in the group's
/// rows (a device-planned tail that holds a few rows, an attention tile, a kernel that runs a wide window in tiles), and the
/// engine does not know where it bends. For each class of a round's total rows (see klass) every number
/// of near-equal groups (1..4) keeps a running mean of the rows a millisecond of the round's windows took; a round takes the
/// number that has run fastest (a split only when it beats one group by kClear), a number never run is tried now and then, and every 24th round of the class tries the next number
/// so the means follow the state (the experts' placement, the slots' lengths) the measurements were made in. A retry that leaves
/// the number it tried clearly behind (kClear) waits twice as long before the class's next one, up to kBackoffMax times; a retry
/// that does not starts the wait over. A model whose wide window is cheapest a row keeps one group; a model whose narrow groups
/// are cheaper splits.
class GroupPolicy {
public:
    static constexpr int kClasses = 15, kArms = 4;
    GroupPolicy() {
        for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
    }
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp,
    /// its slots joining, passes through the classes its steady rounds do not share).
    static int klass(int rows) {
        static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256};
        int k = 0;
        while (k < kClasses - 1 && rows > up[k]) ++k;
        return k;
    }
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs) {
        auto one = batch_groups(rows, cap, max_segs);
        ++round_;
        last_arms_ = 0;
        if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
        int total = 0;
        for (const int r : rows) total += r;
        const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
        int k = 1;
        const int64_t r = ++rounds_[key];
        last_retry_ = false;
        if (probe_left_ > 0 && probe_key_ == key) {   // a probe of a number whose mean was old: it holds for a few rounds
            k = probe_k_;
            last_retry_ = --probe_left_ == 0;
        } else {
            probe_left_ = 0;
            probe_stale_ = false;
            if (n_[key][1] >= kMinSamples) {
                // one window unless a split measured clearly faster: every window repeats its fixed costs (the drafter's
                // screen, the plan, the commit, the launches), which a near tie leaves unmeasured
                double best = value_[key][1] * (1.0 + kClear);
                for (int a = 2; a <= kmax; ++a)
                    if (n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
                int unmeasured = 0;
                for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                    if (n_[key][a] < 2) unmeasured = a;
                if (unmeasured != 0 && round_ % 8 == 0) {
                    k = unmeasured;
                } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                    last_best_ = k;
                    // every other number in turn (the retry after the best's is not always the same one: a number the retries
                    // skipped keeps a mean from a past state, a transient one included, and is never measured again)
                    int a = probe_[key];
                    do { a = a % kmax + 1; } while (a == k);
                    probe_[key] = a;
                    k = a;
                    last_retry_ = true;
                    // a number last measured long ago is measured again over a few rounds, which replace its old mean (one
                    // round at a rate of kRate would take a dozen retries, each waiting longer, to move it)
                    if (rounds_[key] - seen_[key][a] > 3 * kRefreshEvery && n_[key][a] > 0) {
                        probe_stale_ = true;
                        probe_key_ = key;
                        probe_k_ = a;
                        probe_left_ = kProbeRounds - 1;
                        probe_seen_ = 0;
                        last_retry_ = probe_left_ == 0;
                    }
                }
            }
        }
        auto g = k == 1 ? std::move(one) : batch_groups(rows, (total + k - 1) / k, max_segs);
        last_key_ = key;
        last_arms_ = (int) std::min<size_t>(g.size(), kArms);
        ++taken_[last_arms_];
        return g;
    }
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms) {
        if (last_arms_ == 0 || rows < 1 || ms <= 0.0) return;
        const double v = (double) rows / ms;
        double& val = value_[last_key_][last_arms_];
        int& n = n_[last_key_][last_arms_];
        if (probe_stale_) {
            val = ++probe_seen_ == 1 ? v : val + (v - val) / (double) probe_seen_;
            if (probe_left_ == 0) probe_stale_ = false;
        } else {
            val = n == 0 ? v : val + kRate * (v - val);
        }
        seen_[last_key_][last_arms_] = rounds_[last_key_];
        if (n < 1 << 20) ++n;
        if (last_retry_) {   // a number clearly behind the fastest waits longer for its next retry
            const double best = value_[last_key_][last_best_];
            wait_[last_key_] = best > 0.0 && val < best * (1.0 - kClear) ? std::min(2 * wait_[last_key_], kRefreshEvery * kBackoffMax)
                                                                         : kRefreshEvery;
            due_[last_key_] = rounds_[last_key_] + wait_[last_key_];
            last_retry_ = false;
        }
        last_arms_ = 0;
    }
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe() {
        std::string out;
        char b[96];
        for (int a = 1; a <= kArms; ++a) {
            std::snprintf(b, sizeof b, "%s%d groups x%lld", a > 1 ? ", " : "", a, (long long) taken_[a]);
            out += b;
            taken_[a] = 0;
        }
        out += "; rows a ms by round class (4,8,12,16,24,32,48,64,96,128,160,192,224,256) and groups:";
        for (int k = 0; k < kClasses; ++k) {
            bool any = false;
            for (int a = 1; a <= kArms; ++a) any = any || n_[k][a] > 0;
            if (!any) continue;
            std::snprintf(b, sizeof b, " [%d:", k);
            out += b;
            for (int a = 1; a <= kArms; ++a) {
                std::snprintf(b, sizeof b, " %.2f", n_[k][a] > 0 ? value_[k][a] : 0.0);
                out += b;
            }
            out += "]";
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    static constexpr int kMinSamples = 3, kProbeRounds = 2;
    static constexpr int64_t kRefreshEvery = 24, kBackoffMax = 16;
    double value_[kClasses][kArms + 1] = {};
    int n_[kClasses][kArms + 1] = {};
    int64_t round_ = 0;
    int64_t rounds_[kClasses] = {};   ///< the class's rounds, its next retry and the wait before the one after
    int64_t due_[kClasses], wait_[kClasses];
    int probe_[kClasses] = {};   ///< the class's last retried number
    int64_t seen_[kClasses][kArms + 1] = {};   ///< the class's round of each number's last measurement
    int probe_left_ = 0, probe_key_ = 0, probe_k_ = 1, probe_seen_ = 0;   ///< a probe of an old mean in progress
    bool probe_stale_ = false;
    int64_t taken_[kArms + 1] = {};
    int last_key_ = 0, last_arms_ = 0, last_best_ = 1;
    bool last_retry_ = false;
};

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    RoundArms() {
        for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
    }
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots) {
        if (slots < 2) {
            finish_retry();
            key_ = -1;
            return true;
        }
        const int key = GroupPolicy::klass(slots);
        if (key != key_ || ++run_ >= kRun) {
            finish_retry();
            if (key != key_) key_ = key;
            run_ = 0;
            ++runs_[key];
            arm_ = pick(key);
        }
        return arm_ == 0;
    }
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms) {
        if (key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
        const double v = (double) tokens / ms;
        double& val = value_[key_][arm_];
        int& n = n_[key_][arm_];
        val = n == 0 ? v : val + kRate * (v - val);
        if (n < 1 << 20) ++n;
    }
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const {
        std::string out;
        char b[64];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (n_[k][0] + n_[k][1] == 0) continue;
            std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
            out += b;
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    void finish_retry() {
        if (!retry_) return;
        if (key_ >= 0) {   // the retried arm's run ended: clearly behind, the next retry waits longer
            const double best = value_[key_][1 - arm_];
            wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear) ? std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax)
                                                                                   : kRefreshRuns;
            due_[key_] = runs_[key_] + wait_[key_];
        }
        retry_ = false;
    }
    int pick(int key) {
        if (n_[key][0] < kMinSamples) return 0;
        if (n_[key][1] < kMinSamples) return 1;
        const int best = value_[key][1] > value_[key][0] ? 1 : 0;
        if (runs_[key] < due_[key]) return best;
        retry_ = true;
        return 1 - best;
    }
    double value_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false;
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    bool draft(int slots) { return first(slots); }
};

/// How many draft rows a batch round takes (for full_draft_windows or measured MoE models), from a calibrated cost of a
/// window of R rows: t(R) = a + b R + c U(R), U(R) = E (1 - (1 - k / E)^R) the experts R rows of different sequences
/// route to (E experts, k a row). Past a few slots U saturates, so a draft row costs little more than its dense share
/// and the round keeps drafting. a, b, c are fitted (non-negative, relative error) over the windows measured, older ones
/// fading; the drafter's pass is a measured constant a round. Until the fit holds, rounds take full windows, every fourth
/// one a random share so the fit sees several widths at each concurrency.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
class DraftCost {
public:
    void set_experts(int n_expert, int k) {
        e_ = n_expert;
        k_ = k;
    }
    double uniq(int rows) const {
        if (e_ <= 0 || k_ <= 0) return 0.0;
        return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, (double) rows));
    }
    /// A window of `rows` rows took `ms`.
    void observe(int rows, double ms) {
        if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        // relative rows (features / ms against 1): every window weighs the same whatever its cost
        const double f[3] = {1.0 / ms, (double) rows / ms, uniq(rows) / ms};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m_[i][j] = kKeep * m_[i][j] + f[i] * f[j];
            v_[i] = kKeep * v_[i] + f[i];
        }
        w_ = kKeep * w_ + 1.0;
        ++n_;
        fit();
    }
    /// The drafter's pass of a round took `ms`.
    void observe_draft(double ms) {
        if (ms <= 0.0) return;
        draft_ms_ = nd_ == 0 ? ms : draft_ms_ + 0.1 * (ms - draft_ms_);
        ++nd_;
    }
    bool ready() const { return ok_; }
    double predict(int rows) const { return std::max(1e-3, p_[0] + p_[1] * rows + p_[2] * uniq(rows)); }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// rounds_: the calls so far, for the exploration rounds before the fit holds.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap) {
        const int n = (int) joint.size();
        std::vector<int> out((size_t) n, 1);
        ++rounds_;
        std::vector<std::pair<double, int>> marg;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < (int) joint[(size_t) i].size() && j + 1 < most; ++j) marg.push_back({joint[(size_t) i][(size_t) j], i});
        std::stable_sort(marg.begin(), marg.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        const int room = std::max(0, std::min((int) marg.size(), cap - n));
        int take = room;
        if (!ok_) {
            if (rounds_ % 4 == 0 && room > 0) take = (int) (rng() % (uint32_t) (room + 1));
        } else {
            double tok = n, best = n / (predict(n) + draft_ms_);
            take = 0;
            for (int m = 1; m <= room; ++m) {
                tok += marg[(size_t) m - 1].first;
                const double v = tok / (predict(n + m) + draft_ms_);
                if (v > best) {
                    best = v;
                    take = m;
                }
            }
        }
        for (int m = 0; m < take; ++m) ++out[(size_t) marg[(size_t) m].second];
        return out;
    }
    std::string describe() const {
        char b[160];
        std::snprintf(b, sizeof b, "t(R) = %.3f + %.4f R + %.4f U(R) ms, drafter %.3f ms (%s, %lld windows)", p_[0], p_[1], p_[2],
                      draft_ms_, ok_ ? "fitted" : "calibrating", (long long) n_);
        return b;
    }
private:
    static constexpr double kKeep = 0.995;   // an old window's weight fades by this a window
    uint32_t rng() { return seed_ = seed_ * 1664525u + 1013904223u; }
    // Non-negative least squares by coordinate descent on the columns scaled to unit RMS, a small ridge on the scaled
    // coefficients (NInfer's SpeculativeCostModel::fit)
    void fit() {
        if (n_ < kMinWindows || w_ <= 0.0) return;
        double norm[3], g[3][3], r[3], x[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) norm[i] = std::sqrt(m_[i][i] / w_);
        for (int i = 0; i < 3; ++i) {
            r[i] = norm[i] > 0.0 ? v_[i] / norm[i] : 0.0;
            for (int j = 0; j < 3; ++j) g[i][j] = norm[i] > 0.0 && norm[j] > 0.0 ? m_[i][j] / (norm[i] * norm[j]) : 0.0;
        }
        for (int sweep = 0; sweep < 400; ++sweep) {
            double change = 0.0;
            for (int j = 0; j < 3; ++j) {
                if (norm[j] <= 0.0) continue;
                double off = 0.0;
                for (int k = 0; k < 3; ++k)
                    if (k != j) off += g[j][k] * x[k];
                const double ridge = j == 0 ? 1e-6 : 0.015;
                const double nx = std::max(0.0, (r[j] - off) / (g[j][j] + ridge));
                change = std::max(change, std::fabs(nx - x[j]));
                x[j] = nx;
            }
            if (change <= 1e-10) break;
        }
        double p[3];
        for (int i = 0; i < 3; ++i) p[i] = norm[i] > 0.0 ? x[i] / norm[i] : 0.0;
        if (!(p[0] + p[1] + p[2] * uniq(1) > 0.0)) return;
        for (int i = 0; i < 3; ++i) p_[i] = p[i];
        ok_ = true;
    }
    static constexpr int64_t kMinWindows = 24;
    int e_ = 0, k_ = 0;
    double m_[3][3] = {}, v_[3] = {}, p_[3] = {}, w_ = 0.0;
    double draft_ms_ = 0.0;
    int64_t n_ = 0, nd_ = 0, rounds_ = 0;
    bool ok_ = false;
    uint32_t seed_ = 12345u;
};

/// Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of
/// different sequences share little (each conversation routes its own experts) a lone slot's window with its full drafts
/// can give more tokens a ms than a batch of all, so a batched round is never slower than serving its slots in turn.
/// Splits `rows` (with >= 2 windows) into two row-balanced microbatches of at most `cap` rows and `max_segs` segments
/// each for 2-card split pipelining, keeping slot order inside each microbatch. Falls back to `batch_groups` when
/// fewer than 2 windows exist or the windows do not fit into two groups.
inline std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                              size_t max_segs = xolotl::kernels::kWindowSegsMax) {
    if (rows.size() < 2) return batch_groups(rows, cap, max_segs);
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<size_t> ord(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rows[a] > rows[b]; });
    std::vector<size_t> g[2];
    int sum[2] = {0, 0};
    for (const size_t idx : ord) {
        const int r = rows[idx];
        const int first = (sum[0] <= sum[1]) ? 0 : 1;
        const int second = 1 - first;
        if (g[first].size() < seg_cap && sum[first] + r <= cap) {
            g[first].push_back(idx);
            sum[first] += r;
        } else if (g[second].size() < seg_cap && sum[second] + r <= cap) {
            g[second].push_back(idx);
            sum[second] += r;
        } else {
            return batch_groups(rows, cap, max_segs);
        }
    }
    if (g[0].empty() || g[1].empty()) return batch_groups(rows, cap, max_segs);
    std::sort(g[0].begin(), g[0].end());
    std::sort(g[1].begin(), g[1].end());
    return {std::move(g[0]), std::move(g[1])};
}

}  // namespace xolotl::program::serve
