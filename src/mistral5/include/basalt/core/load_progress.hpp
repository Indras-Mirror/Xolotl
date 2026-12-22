#pragma once
// Progress lines for the startup load, one per line on stderr:
//
//   basalt load: planning                      the start is deciding where everything goes (nothing placed yet)
//   basalt load: total <bytes>                 the bytes the whole start places, once, before any is placed
//   basalt load: weights <done> <total>        every byte placed so far, wherever it went (a card, a second card, RAM)
//   basalt load: stages <target>, ...          where the pass will place, in order, separated by ", ": each card
//                                              (`cuda<N>`, the main card first, one card after the other), then host
//                                              memory (`ram`) and the parts the plan names, as it queues them; once,
//                                              before the first `into`
//   basalt load: into <target>                 where the pass places now, one of the stages: a label of the one bar,
//                                              not a phase of its own
//   basalt load: share <target> <done> <total> one part of the total, from the plan: a destination (`cuda<N>` or
//                                              `ram`) or a part the plan names (`n-gram table`: a name is words, the
//                                              two numbers end the line); once per part with done 0 before the first
//                                              byte (a part the plan writes is listed even when it counts nothing, and
//                                              the totals sum to the start's total); again for the stage it places
//                                              into whenever the weights line prints, and once with done == total
//                                              when its last byte lands, whichever stage the pass is in
//   basalt load: kv [slot|draft ]<target> <bytes> <tokens>
//                                              the session state (KV and recurrent state) backed on a device
//                                              (`cuda<N>`) for a context of <tokens>; an allocation, not a load.
//                                              No kind: the solo session; `slot`: one batch slot's session; `draft`:
//                                              the draft layer's K/V.  A state that grows with its conversations backs
//                                              less than its context takes: how far it grows is the session's INFO
//                                              word at READY (core::kv_room_word).
//
// A start plans everything first and places it in one pass (place_start in loader.hpp): the total is what that pass
// places, announced once before its first byte, and never changes.  The loader counts every item it places; the one
// counter reads 0 to the total over the whole load.  A line is printed when the counter has advanced by 1% of the total
// or 250 ms have passed, and once with done == total at complete().  A start that places more or less than it announced
// is a miscount: it is reported once as a warning (and stops a debug build) and the total stays as announced.
// Thread safe.
#include <cassert>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

class LoadProgress {
public:
    /// Announces the bytes the whole start places (before the first is placed).  A start is one announcement: the
    /// counters are its own, so a second start in the same process (a test's two loads, an in-process reload) begins
    /// at 0 rather than climbing past the new total on the first byte.
    static void announce_total(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(weights_mu());
        W& w = weights();
        w.total = bytes;
        w.placed = 0;
        w.done = 0;
        w.last_done = ~0ull;
        w.last = Clock::now();
        w.miscounted = false;
        w.into.clear();
        w.shares.clear();
        w.announced = true;
        basalt::log::info("basalt load", "total %llu", (unsigned long long) w.total);
        print_weights_locked();
    }
    /// Each part of the total, `(target, bytes)` in the order the pass places them: announced once per start, before
    /// the first byte; placed() names a part by its index here.
    static void shares(const std::vector<std::pair<std::string, uint64_t>>& parts) {
        std::lock_guard<std::mutex> lk(weights_mu());
        W& w = weights();
        if (!w.announced) return;
        w.shares.clear();
        for (const auto& [target, bytes] : parts) {
            w.shares.push_back(Share{target, bytes, 0, bytes == 0});
            print_share_locked(w.shares.back());
        }
    }
    /// Bytes landed in destination `share` (an index of shares(), -1: none announced), from any thread; outside a
    /// start (no total announced) they are not a start's.
    static void placed(uint64_t bytes, int share = -1) {
        std::lock_guard<std::mutex> lk(weights_mu());
        W& w = weights();
        if (!w.announced) return;
        w.placed += bytes;
        if (w.placed > w.total) miscount_locked("more than");
        w.done = w.placed < w.total ? w.placed : w.total;
        if (share >= 0 && share < (int) w.shares.size()) {
            Share& s = w.shares[(size_t) share];
            s.done = s.done + bytes < s.total ? s.done + bytes : s.total;
            if (s.done == s.total && !s.finished) {
                s.finished = true;
                print_share_locked(s);
            }
        }
        if (due(w.done, w.last_done, w.total, w.last)) {
            print_weights_locked();
            for (Share& s : w.shares)   // the stage the bar is labelled with: its own part so far
                if (s.target == w.into && !s.finished) print_share_locked(s);
        }
    }
    /// Where the pass will place, in order (`cuda<N>`..., then `ram` and the named parts): announced once, before the
    /// first `into`.
    static void stages(const std::vector<std::string>& targets) {
        std::lock_guard<std::mutex> lk(weights_mu());
        if (!weights().announced || targets.empty()) return;
        std::string line;
        for (const std::string& t : targets) line += (line.empty() ? "" : ", ") + t;
        basalt::log::info("basalt load", "stages %s", line.c_str());
    }
    /// Where the pass places from now on (one of the stages), once per change; the bar keeps its one total.
    static void into(const std::string& target) {
        std::lock_guard<std::mutex> lk(weights_mu());
        W& w = weights();
        if (!w.announced || w.into == target) return;
        w.into = target;
        basalt::log::info("basalt load", "into %s", target.c_str());
    }
    /// The start begins planning: the first line, before the total.
    static void planning() { basalt::log::info("basalt load", "planning"); }
    /// The load is over: the final line, done == total.
    static void complete() {
        std::lock_guard<std::mutex> lk(weights_mu());
        W& w = weights();
        if (w.placed < w.total) miscount_locked("less than");
        w.done = w.total;
        for (Share& s : w.shares)   // a miscounted start ends its parts as announced, as it ends the total
            if (!s.finished) {
                s.finished = true;
                s.done = s.total;
                print_share_locked(s);
            }
        print_weights_locked();
    }
    /// Reports the session state backed on a device (not part of the weights) for a context of `tokens`.
    /// `kind` is "" (the solo session), "slot" or "draft".
    static void kv(const std::string& target, uint64_t bytes, int64_t tokens, const char* kind = "") {
        std::lock_guard<std::mutex> lk(weights_mu());
        basalt::log::info("basalt load", "kv %s%s%s %llu %lld", kind, kind[0] ? " " : "", target.c_str(),
                     (unsigned long long) bytes, (long long) tokens);
    }
    /// The target of a device ordinal: "cuda<N>".
    static std::string cuda(int device) { return "cuda" + std::to_string(device); }

private:
    using Clock = std::chrono::steady_clock;
    struct Share {
        std::string target;
        uint64_t total = 0, done = 0;
        bool finished = false;
    };
    struct W {
        uint64_t total = 0, done = 0, placed = 0, last_done = ~0ull;
        bool announced = false, miscounted = false;
        std::string into;
        std::vector<Share> shares;
        Clock::time_point last{};
    };
    static std::mutex& weights_mu() { static std::mutex m; return m; }
    static W& weights() { static W w; return w; }
    static bool due(uint64_t done, uint64_t last_done, uint64_t total, Clock::time_point last) {
        if (done == last_done) return false;
        const bool by_size = total > 0 && last_done != ~0ull && (done - last_done) * 100 >= total;
        const bool by_time = std::chrono::duration<double, std::milli>(Clock::now() - last).count() >= 250.0;
        return last_done == ~0ull || by_size || by_time;
    }
    static void miscount_locked(const char* how) {
        W& w = weights();
        if (w.miscounted) return;
        w.miscounted = true;
        basalt::log::warn("basalt load", "placed %s the announced total (%llu of %llu bytes so far)", how,
                          (unsigned long long) w.placed, (unsigned long long) w.total);
        assert(!"the start placed other bytes than it announced");
    }
    static void print_share_locked(const Share& s) {
        basalt::log::info("basalt load", "share %s %llu %llu", s.target.c_str(), (unsigned long long) s.done,
                          (unsigned long long) s.total);
    }
    static void print_weights_locked() {
        W& w = weights();
        basalt::log::info("basalt load", "weights %llu %llu", (unsigned long long) w.done, (unsigned long long) w.total);
        w.last_done = w.done;
        w.last = Clock::now();
    }
};

}  // namespace basalt::core
