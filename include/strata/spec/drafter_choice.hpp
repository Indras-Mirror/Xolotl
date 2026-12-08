// include/strata/spec/drafter_choice.hpp - which drafter drafts THIS conversation's windows: DFlash2 or the MTP head?
//
// QEngine's server does this per conversation (documented: "each conversation measures how many drafted tokens are
// accepted and switches between DFlash2 and the MTP head on its own, so prose stays on the MTP head"), and our own
// measurements agree on the shape: DFlash2 wins on code (+28 % on their box) and is flat on narrative, while the
// updated MTP head (Qwen commit e45bb95) lifted depth-3 acceptance from 0.16 to 0.54.
//
// This class is deliberately policy-only: it decides, from what the engine already counts per request
// (draft_accepted / draft_offered), which drafter a conversation should use next; the engine keeps its process-level
// availability checks and only asks this before a request.
//
//   * acceptance = drafts accepted / drafts offered (both drafters verify the same rows, so the ratio is comparable)
//   * exponential means per conversation and drafter
//   * switch only with `margin` and `min_n` samples on both sides (no flip-flop on one bad request)
//   * every `probe_every` requests of a conversation the other side is used once, so a drafter that improved (a new
//     head installed, a new code path) is noticed instead of being priced out for good
//   * the table is bounded (LRU, kMaxConvs); an evicted conversation starts neutral (DFlash2 when it is available)
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace strata::spec {

/// STRATA_DRAFT_SWITCH=1 (opt-in): each request drafts with DFlash2 or the MTP head, chosen per conversation by
/// DrafterChoice.  Unset / 0: DFlash2 whenever it is bound, as before.
inline bool drafter_switch_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DRAFT_SWITCH");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

/// A conversation's identity for DrafterChoice: FNV-1a over its FIRST 32 TOKENS (or all of them, when shorter).
/// Stable across turns - every turn repeats the conversation's start - and different between conversations that
/// differ in their opening (a new chat, a different system prompt or first message).  A fixed length matters: a
/// variable one would change the key as the conversation grows.
template <typename T>   // the serve loop's prompts are int64_t, the drafters' buffers int32_t
inline std::uint64_t conversation_key(const T* ids, int64_t n) {
    std::uint64_t h = 1469598103934665603ull;
    const int64_t m = n < 32 ? n : 32;      // a fixed-length head once the conversation is longer than this
    for (int64_t i = 0; i < m; ++i) {
        h ^= (std::uint64_t) (std::uint32_t) (int64_t) ids[i];
        h *= 1099511628211ull;
    }
    h ^= (std::uint64_t) m;
    return h == 0 ? 1 : h;
}

class DrafterChoice {
public:
    enum class Which { DFlash2 = 0, Mtp = 1 };
    static constexpr int kMaxConvs = 64;

    explicit DrafterChoice(double margin = 0.04, double alpha = 0.12, int min_n = 6, int probe_every = 24)
        : margin_(margin), alpha_(alpha), min_n_(min_n), probe_every_(probe_every) {}

    /// The drafter for this conversation's next request.  `df2_available` = the process has DFlash2 bound;
    /// `mtp_available` = it has the MTP head.  With neither, DFlash2 is returned and the caller's own checks decide.
    Which pick(uint64_t conv, bool df2_available, bool mtp_available) {
        if (!df2_available) return Which::Mtp;
        if (!mtp_available) return Which::DFlash2;
        Entry& e = entry(conv, true);
        const double r_df2 = rate(e, Which::DFlash2), r_mtp = rate(e, Which::Mtp);
        const bool have_both = e.n[0] >= (double) min_n_ && e.n[1] >= (double) min_n_;
        Which out;
        if (!have_both) {
            out = e.last == 1 ? Which::Mtp : Which::DFlash2;              // keep the side already in use
        } else if (e.picked > 0 && probe_every_ > 0 && e.calls - e.last_probe >= probe_every_) {
            // a probe of the other side: refresh a rate that would otherwise never be re-measured
            out = e.last_pick == 0 ? Which::Mtp : Which::DFlash2;
            e.last_probe = e.calls;
        } else if (r_mtp > r_df2 + margin_) {
            out = Which::Mtp;
        } else if (r_df2 > r_mtp + margin_) {
            out = Which::DFlash2;
        } else {
            out = e.last == 1 ? Which::Mtp : Which::DFlash2;              // inside the margin: no change
        }
        e.last_pick = (int) out;
        e.picked += 1;
        return out;
    }

    /// After a request: which drafter drafted its windows, and the engine's counts for it.
    void observe(uint64_t conv, Which used, int accepted, int offered) {
        Entry& e = entry(conv, false);
        const int i = (int) used;
        const double x = offered > 0 ? (double) accepted / (double) offered : 0.0;
        e.a[i] = e.n[i] > 0.0 ? (1.0 - alpha_) * e.a[i] + alpha_ * x : x;
        e.n[i] += 1.0;
        e.last = i;
        e.calls += 1;
    }

    /// The current acceptance estimate (0 when unmeasured); diagnostics and the tests.
    double rate(uint64_t conv, Which w) const {
        const Entry* e = find(conv);
        return e == nullptr ? 0.0 : rate(*e, w);
    }
    int samples(uint64_t conv, Which w) const {
        const Entry* e = find(conv);
        return e == nullptr ? 0 : (int) e->n[(int) w];
    }
    std::size_t conversations() const { return used_; }

private:
    struct Entry {
        double a[2] = {0.0, 0.0};   // acceptance EMA per drafter
        double n[2] = {0.0, 0.0};   // requests observed per drafter
        int last = 0;               // the drafter of the last observed request
        int last_pick = 0;          // the drafter of the last decision
        int picked = 0;             // decisions made (a probe needs at least one)
        long long calls = 0;        // requests observed for this conversation
        long long last_probe = 0;   // calls at the last probe
        std::uint64_t key = 0;
        std::uint64_t used_at = 0;  // LRU stamp
    };

    static double rate(const Entry& e, Which w) { return e.n[(int) w] > 0.0 ? e.a[(int) w] : 0.0; }

    Entry* find(uint64_t key) const {
        for (std::size_t i = 0; i < used_; ++i)
            if (tab_[i].key == key) return const_cast<Entry*>(&tab_[i]);
        return nullptr;
    }

    Entry& entry(uint64_t key, bool create) {
        ++clock_;
        if (Entry* e = find(key)) {
            e->used_at = clock_;
            return *e;
        }
        if (used_ < (std::size_t) kMaxConvs) {
            Entry& e = tab_[used_++];
            e = Entry{};
            e.key = key;
            e.used_at = clock_;
            return e;
        }
        // full: evict the least recently used conversation (a neutral conversation restarts on DFlash2)
        std::size_t victim = 0;
        for (std::size_t i = 1; i < used_; ++i)
            if (tab_[i].used_at < tab_[victim].used_at) victim = i;
        Entry& e = tab_[victim];
        e = Entry{};
        e.key = key;
        e.used_at = clock_;
        (void) create;
        return e;
    }

    double margin_, alpha_;
    int min_n_, probe_every_;
    Entry tab_[kMaxConvs];
    std::size_t used_ = 0;
    std::uint64_t clock_ = 0;
};

}  // namespace strata::spec
