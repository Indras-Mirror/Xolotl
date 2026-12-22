// src/model/stage_tuner.cpp - see include/basalt/model/stage_tuner.hpp.
#include "basalt/model/stage_tuner.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::model {

namespace {
constexpr int kMinChunks = 4;        // fewer chunks are mostly fill and drain
constexpr double kMinGain = 0.03;    // a move needs the pipeline this much shorter
constexpr double kMinLinkPeerLayers = 2.0;   // a link-capped peer needs at least this many layers to pay for pipeline overhead
}  // namespace

double StageTuner::read_ms(int n1, double a, double b, int chunks) const {
    const double n0 = (double) (end_ - n1);
    double done = 0;
    for (int j = 1; j <= chunks; ++j) done = std::max((double) j * n0 * a, done) + (double) n1 * b;
    return done + (double) n1 * a;
}

bool StageTuner::observe(int cut, int chunks, double total_ms, double stage_ms) {
    const int n1 = end_ - cut;
    if (!active_ || chunks < kMinChunks || n1 < 1 || cut < 1 || total_ms <= 0 || stage_ms <= 0) return false;
    // the stage's cost per layer and chunk is what it did; the main card's is the one that makes the pipeline take
    // as long as the read did (the read is longer for a larger cost, so the cost is found by bisection)
    const double b = stage_ms / ((double) chunks * (double) n1);
    double lo = 0, hi = total_ms / (double) cut;
    for (int i = 0; i < 48; ++i) {
        const double mid = 0.5 * (lo + hi);
        (read_ms(n1, mid, b, chunks) < total_ms ? lo : hi) = mid;
    }
    const double a = 0.5 * (lo + hi);
    int best = end_ - cut_;
    double best_ms = read_ms(best, a, b, chunks);
    const double keep_ms = best_ms;
    for (int n = 0; n <= end_ - widest_; ++n) {
        const double ms = read_ms(n, a, b, chunks);
        if (ms < best_ms) {
            best_ms = ms;
            best = n;
        }
    }
    if (best == end_ - cut_ || !(best_ms < (1.0 - kMinGain) * keep_ms)) return false;
    cut_ = end_ - best;
    return true;
}

std::vector<int> link_stage_cuts(const std::vector<int>& bw_first, const std::vector<double>& bw_shares,
                                 const std::vector<double>& link_gbps, int n_layers, int lo) {
    const size_t n = bw_first.size();
    const int min_main = std::max(lo, 1);
    if (n < 2 || bw_shares.size() != n || link_gbps.size() != n || n_layers <= min_main) return bw_first;
    if (bw_shares[0] <= 0.0 || link_gbps[0] <= 0.0) return bw_first;

    std::vector<double> w(n, 0.0);
    std::vector<bool> link_capped(n, false);
    w[0] = 1.0;
    bool any_capped = false;
    for (size_t i = 1; i < n; ++i) {
        if (link_gbps[i] <= 0.0) return bw_first;
        const double r_bw = bw_shares[i] / bw_shares[0];
        const double r_link = link_gbps[i] / link_gbps[0];
        if (r_link < r_bw) {
            w[i] = r_link;
            link_capped[i] = true;
            any_capped = true;
        } else {
            w[i] = r_bw;
        }
    }
    if (!any_capped) return bw_first;

    for (;;) {
        double sum = 0.0;
        for (double x : w) sum += x;
        if (sum <= 0.0) break;
        bool dropped = false;
        for (size_t i = 1; i < n; ++i) {
            if (w[i] > 0.0 && link_capped[i] && (w[i] / sum) * (double) n_layers < kMinLinkPeerLayers) {
                w[i] = 0.0;
                dropped = true;
            }
        }
        if (!dropped) break;
    }

    double sum = 0.0;
    for (double x : w) sum += x;
    const int max_peer_layers = n_layers - min_main;
    std::vector<int> peer_layers(n, 0);
    int total_peer = 0;
    for (size_t i = 1; i < n; ++i) {
        if (w[i] <= 0.0) continue;
        const int bw_end = i + 1 < n ? bw_first[i + 1] : n_layers;
        const int bw_cnt = std::max(0, bw_end - bw_first[i]);
        const int want = std::max(1, (int) std::lround((w[i] / sum) * (double) n_layers));
        peer_layers[i] = link_capped[i] ? std::min(bw_cnt, want) : want;
        total_peer += peer_layers[i];
    }
    while (total_peer > max_peer_layers) {
        size_t best = 0;
        for (size_t i = 1; i < n; ++i)
            if (peer_layers[i] > peer_layers[best]) best = i;
        if (best == 0 || peer_layers[best] <= 0) break;
        --peer_layers[best];
        --total_peer;
    }

    std::vector<int> first(n, 0);
    int at = n_layers;
    for (size_t i = n; i-- > 1;) {
        at -= peer_layers[i];
        first[i] = at;
    }
    return first;
}

}  // namespace basalt::model
