// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    // Max over the vocab: four independent accumulators break the compare dependency chain (a single
    // `if (x > m) m = x` loop compiled to a serial cmov chain and ran ~10x slower on the 262k vocab).
    float m0 = logits[0], m1 = m0, m2 = m0, m3 = m0;
    int i = 0;
    for (; i + 4 <= V; i += 4) {
        const float* p = logits + i;
        if (p[0] > m0) m0 = p[0];
        if (p[1] > m1) m1 = p[1];
        if (p[2] > m2) m2 = p[2];
        if (p[3] > m3) m3 = p[3];
    }
    for (; i < V; ++i) if (logits[i] > m0) m0 = logits[i];
    const float max_l = std::max(std::max(m0, m1), std::max(m2, m3));
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over the 262k vocab.  The
    // 8-wide "any of these passes" skip keeps the common case (a handful of candidates) branch-cheap.
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    thread_local std::vector<std::pair<float, int>> cands;   // reused across calls (no per-token alloc)
    cands.clear();
    if (cands.capacity() < 4096) cands.reserve(4096);
    i = 0;
    for (; i + 8 <= V; i += 8) {
        const float* p = logits + i;
        if (p[0] < min_logit_cut && p[1] < min_logit_cut && p[2] < min_logit_cut && p[3] < min_logit_cut &&
            p[4] < min_logit_cut && p[5] < min_logit_cut && p[6] < min_logit_cut && p[7] < min_logit_cut) continue;
        for (int j = 0; j < 8; ++j) if (p[j] >= min_logit_cut) cands.push_back({p[j], i + j});
    }
    for (; i < V; ++i) if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
    if (cands.empty()) { set_greedy(); return; }

    const auto desc = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
    const size_t n = cands.size();
    bool sorted = false;
    if (sp.top_k > 0 && n > (size_t)sp.top_k) {
        std::partial_sort(cands.begin(), cands.begin() + sp.top_k, cands.end(), desc);   // O(n log k), not O(n log n)
        cands.resize((size_t)sp.top_k);
        sorted = true;
    }

    // softmax denominator over the candidates (double, as before)
    double sum = 0.0;
    for (size_t k = 0; k < cands.size(); ++k) sum += std::exp((double)((cands[k].first - max_l) * inv_t));
    const double inv_sum = 1.0 / sum;
    const auto prob_of = [&](size_t k) { return std::exp((double)((cands[k].first - max_l) * inv_t)) * inv_sum; };

    // Order descending for the top_p prefix.  A full sort of the 262k vocab happens when min_p is off (cut =
    // -1e30); instead select the top 1024 with nth_element, extend in 4096 chunks only if the nucleus needs more.
    size_t keep = cands.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        const double target = (double)sp.top_p;
        double cum = 0.0;
        size_t done = 0;            // cands[0..done) sorted (desc), their probabilities summed into cum
        size_t want = sorted ? cands.size() : std::min<size_t>(cands.size(), 1024);
        while (done < want) {
            if (!sorted) {
                if (want < cands.size()) std::nth_element(cands.begin() + done, cands.begin() + want, cands.end(), desc);
                std::sort(cands.begin() + done, cands.begin() + want, desc);
                if (want == cands.size()) sorted = true;
            }
            for (; done < want; ++done) {
                cum += prob_of(done);
                if (cum >= target) { keep = done + 1; break; }
            }
            if (cum >= target || done >= cands.size()) break;
            want = std::min<size_t>(cands.size(), done + 4096);
        }
    }

    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t k = 0; k < keep; ++k) {
        d.ids[k] = cands[k].second;
        d.w[k] = prob_of(k);
        d.total += d.w[k];
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* lg = target_logits((int)i);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits((int)drafts.size());
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

}  // namespace strata::nemochonk
