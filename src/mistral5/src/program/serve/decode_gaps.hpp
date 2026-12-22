// src/program/serve/decode_gaps.hpp - a warning line when a decode gap goes over the bar and why it did, plus the
// counters the XGAP line and /metrics read.  The shared serve code fills one WindowRecord per decode window of a
// slot and calls on_window; the cause picker, the counters, the line limiter and the XGAP text live here.  The
// gap warning lines wait in a queue the command thread drains with take_lines().
//
//   slot=... cause=... gap_ms=... bar_ms=... site=... window_ms=... round_ms=... ... t=... suppressed=...
//       a warning line per over-bar gap: at most one per (slot, cause) per second (unless `all`) and at most 1000
//       lines per hour, then one "gap warnings capped for this hour" line; at the next hour one line with how many
//       were dropped.  A `kv` gap is counted but never makes a line (making KV room is normal work).
//   XGAP v=1 enabled=... bar_ms=... now_ms=... start_ms=... counts=... gap_max_ms=... decode_busy_s=...
//       decode_tokens=... last=... slots=...
//       the state line, at most once a second and only when a window was judged since the last line (xgap_due,
//       xgap_line) - its slots= and decode totals are a live gauge, so they refresh while decoding runs under the
//       bar too
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "basalt/core/window_parts.hpp"
#include "basalt/log.hpp"

namespace basalt::program::serve {

using GapClock = std::chrono::steady_clock;

/// Why a decode gap went over the bar.  Fixed names (they are a protocol: XGAP, /metrics); 8..15 reserved.
enum class GapCause : uint8_t {
    window_gpu, cpu_offload, kv, emit, idle, command, other, kReserved = 8, kCount = 16
};

/// The name of a cause; "reserved" for 8..15, which the protocol never says.
inline const char* cause_name(GapCause c) {
    switch (c) {
        case GapCause::window_gpu: return "window_gpu";
        case GapCause::cpu_offload: return "cpu_offload";
        case GapCause::kv: return "kv";
        case GapCause::emit: return "emit";
        case GapCause::idle: return "idle";
        case GapCause::command: return "command";
        case GapCause::other: return "other";
        default: return "reserved";
    }
}

/// One decode window of one slot, filled once by the shared serve code and passed by reference.  Times in ms.
struct WindowRecord {
    int slot = 0;
    const char* site = "";             ///< trace::site_name of the window ("decode_window" solo, "batch_window")
    GapClock::time_point emitted{};   ///< when its token line was written (end of the emit)
    double gap_ms = -1;                ///< since the slot's previous emit; < 0: no previous emit (no gap to judge)
    double window_ms = 0;              ///< wall time of the model's decode_window/run_window call
    double round_ms = 0;               ///< batch: the round's other decode work within the gap (other slots' and groups' windows, decode_kept, drafts); solo 0
    double round_offload_ms = 0;       ///< batch: the cpu_offload of the other decode work within round_ms (the other slots' and groups' windows since this slot's previous emit), when parts are known; solo 0
    double emit_ms = 0;                ///< the token line writes within the gap (batch: every slot's)
    double kv_ms = 0;                  ///< making KV room before the window
    double idle_ms = 0;                ///< command thread waiting for input/napping within the gap
    double command_ms = 0;             ///< command thread busy between windows within the gap (not idle)
    bool have_parts = false;           ///< `parts` holds this window's difference of WindowParts
    basalt::core::WindowParts parts;   ///< differences over the window (not running totals)
    bool excluded = false;             ///< first window after admission or a read, park/cancel, cold (graph capture)
};

/// The difference of a window's WindowParts running totals: a value below the one before means the model reset
/// them, so the window starts again from the newer one.
inline basalt::core::WindowParts parts_diff(const basalt::core::WindowParts& now, const basalt::core::WindowParts& before) {
    const auto d = [](auto x, auto y) { const auto v = x - y; return v < 0 ? x : v; };
    basalt::core::WindowParts p;
    p.gpu_wait_ms = d(now.gpu_wait_ms, before.gpu_wait_ms);
    p.cpu_offload_ms = d(now.cpu_offload_ms, before.cpu_offload_ms);
    p.host_ms = d(now.host_ms, before.host_ms);
    p.launch_ms = d(now.launch_ms, before.launch_ms);
    p.side_gpu_wait_ms = d(now.side_gpu_wait_ms, before.side_gpu_wait_ms);
    p.side_cpu_ms = d(now.side_cpu_ms, before.side_cpu_ms);
    return p;
}

/// The cause: the largest of window_gpu (window_ms + round_ms minus the window's own offload and the other decode work's
/// offload when have_parts: a batch round's other decode work is GPU time too, but work that computed CPU experts inside
/// it is not), cpu_offload (parts.cpu_offload_ms clamped to [0, window_ms] plus round_offload_ms
/// clamped to [0, round_ms]: a model whose chains overlap can count more offload than the window's wall time), kv,
/// emit, idle, command, and other = gap_ms minus the sum of all of those (when > 0).  Ties go to the earlier name in
/// the enum order.
inline GapCause pick_cause(const WindowRecord& r) {
    double off = 0;
    if (r.have_parts)
        off = std::min(r.window_ms, std::max(0.0, r.parts.cpu_offload_ms)) + std::min(r.round_ms, std::max(0.0, r.round_offload_ms));
    const double win = r.window_ms + r.round_ms - off;
    const double v[7] = {win, off, r.kv_ms, r.emit_ms, r.idle_ms, r.command_ms,
                         r.gap_ms - (win + off + r.kv_ms + r.emit_ms + r.idle_ms + r.command_ms)};
    int best = 0;
    for (int i = 1; i < 6; ++i)
        if (v[i] > v[best]) best = i;
    if (v[6] > 0 && v[6] > v[best]) best = 6;
    return (GapCause) best;
}

/// The gap warning lines of the decode gaps that went over the bar, their counters and their limiter: at most 1000
/// lines per hour, then one capped line; at the next hour one line with how many were dropped.  One per engine, used
/// from the command thread only (its callers: end_slot, the request finish and the stats tick).
class GapWarnings {
public:
    static constexpr int kMaxSlots = 64;       ///< the fixed per-slot tables' size; slots outside it are ignored
    static constexpr int kHourCap = 1000;      ///< gap warning lines per hour, then one "gap warnings capped for this hour"
    static constexpr int64_t kHourMs = 3600000;  ///< the hour kHourCap counts over, on the records' own emitted clock
    static constexpr int64_t kRateMs = 1000;   ///< the per-(slot, cause) line limit

    GapWarnings() {
        for (int s = 0; s < kMaxSlots; ++s) {
            last_gap_[s] = -1;
            for (int c = 0; c < kCauses; ++c) {
                last_line_ms_[s][c] = kNoLine;
                suppressed_[s][c] = 0;
            }
        }
    }

    /// Gap warnings on/off, the bar in ms (default 50), `all` = no per-slot limit (the process cap still holds).
    void configure(bool enabled, double bar_ms = 50, bool all = false) {
        enabled_ = enabled;
        bar_ms_ = bar_ms;
        all_ = all;
    }

    /// One decode window of one slot: true when its gap went over the bar and was counted.  Records of excluded
    /// windows, of gaps without a previous emit and of slots outside the tables count nothing.  The counters run
    /// whether gap warnings are on or not; only the lines need `enabled`.
    bool on_window(const WindowRecord& r) {
        if (r.excluded || r.gap_ms < 0 || r.slot < 0 || r.slot >= kMaxSlots) return false;
        last_gap_[r.slot] = r.gap_ms;
        ++version_;   // every judged window moves the XGAP gauge, also the ones under the bar
        if (r.gap_ms <= bar_ms_) return false;
        const GapCause cause = pick_cause(r);
        const int c = (int) cause;
        ++counts_[c];
        if (r.gap_ms > gap_max_ms_) gap_max_ms_ = r.gap_ms;
        note_last(r, cause);
        ++req_[r.slot].counts[c];
        if (r.gap_ms > req_[r.slot].gap_max_ms) req_[r.slot].gap_max_ms = r.gap_ms;
        if (enabled_ && cause != GapCause::kv) warn_line(r, cause);
        return true;
    }

    /// The queued gap warning lines; the command thread writes them.
    std::vector<std::string> take_lines() {
        if (pending_.empty()) return {};
        std::vector<std::string> out;
        out.swap(pending_);
        return out;
    }

    /// A request starts in `slot`: its tally (the over-bar gaps by cause and the max gap) starts from zero.
    void request_begin(int slot) {
        if (slot >= 0 && slot < kMaxSlots) req_[slot] = RequestTally{};
    }

    /// One warning line with the request's over-bar gaps by cause; empty when gap warnings are off or it had none.
    /// Takes the slot's tally with it: reset whether or not a line came out, so the summary can print only once.
    std::string take_request_summary(int slot) {
        if (slot < 0 || slot >= kMaxSlots) return "";
        const RequestTally q = req_[slot];
        req_[slot] = RequestTally{};
        if (!enabled_) return "";
        int64_t over = 0;
        for (int c = 0; c < kCauses; ++c) over += q.counts[c];
        if (over == 0) return "";
        return basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                   "summary slot=%d over_bar=%lld gap_max_ms=%.1f window_gpu=%lld cpu_offload=%lld "
                                   "kv=%lld emit=%lld idle=%lld command=%lld other=%lld",
                                   slot, (long long) over, q.gap_max_ms, (long long) q.counts[0],
                                   (long long) q.counts[1], (long long) q.counts[2], (long long) q.counts[3],
                                   (long long) q.counts[4], (long long) q.counts[5], (long long) q.counts[6]);
    }

    /// The XGAP state line: the counters, the latest over-bar gaps and the last gap of every slot that had one.
    std::string xgap_line(GapClock::time_point now, GapClock::time_point start, double decode_busy_s,
                           int64_t decode_tokens) const {
        char buf[128];
        std::string s = "XGAP v=1 enabled=";
        s += enabled_ ? "1" : "0";
        std::snprintf(buf, sizeof buf, " bar_ms=%g now_ms=%lld start_ms=%lld", bar_ms_,
                      (long long) steady_ms(now), (long long) steady_ms(start));
        s += buf;
        s += " counts=";
        for (int c = 0; c < kCauses; ++c) {
            if (c) s += ",";
            s += cause_name((GapCause) c);
            s += ":";
            s += std::to_string(counts_[c]);
        }
        std::snprintf(buf, sizeof buf, " gap_max_ms=%.1f decode_busy_s=%.3f decode_tokens=%lld", gap_max_ms_,
                      decode_busy_s, (long long) decode_tokens);
        s += buf;
        s += " last=";
        if (last_n_ == 0) {
            s += "-";
        } else {
            for (int i = 0; i < last_n_; ++i) {
                const LastGap& g = last_[(last_head_ + i) % kLastRing];   // oldest first
                s += (i ? ";" : "") + std::to_string(g.slot) + ":" + std::to_string(g.t_ms) + ":" + num1(g.gap_ms) +
                     ":" + cause_name(g.cause) + ":" + g.site;
            }
        }
        s += " slots=";
        int shown = 0;
        for (int b = 0; b < kMaxSlots; ++b) {
            if (last_gap_[b] < 0) continue;
            s += (shown++ ? "," : "") + std::to_string(b) + ":" + num1(last_gap_[b]);
        }
        if (!shown) s += "-";
        return s + "\n";
    }

    /// Whether an XGAP line is due: at most once a second and only when a window was judged since the last line
    /// (or on the first call).  The caller that gets true writes the xgap_line.
    bool xgap_due(GapClock::time_point now) {
        if (!first_xgap_) {
            if (steady_ms(now) - steady_ms(xgap_at_) < kRateMs) return false;
            if (version_ == sent_version_) return false;
        }
        first_xgap_ = false;
        xgap_at_ = now;
        sent_version_ = version_;
        return true;
    }

    int64_t counts(GapCause c) const {
        const int i = (int) c;
        return i >= 0 && i < (int) GapCause::kCount ? counts_[i] : 0;
    }
    double gap_max_ms() const { return gap_max_ms_; }
    double last_gap_ms(int slot) const { return slot >= 0 && slot < kMaxSlots ? last_gap_[slot] : -1; }

private:
    static constexpr int kCauses = 7;      ///< the named causes, in the enum's order
    static constexpr int kLastRing = 8;    ///< the latest over-bar gaps kept for XGAP
    static constexpr int64_t kNoLine = -1; ///< (slot, cause) never made a line

    struct RequestTally {
        int64_t counts[kCauses] = {};
        double gap_max_ms = 0;
    };
    struct LastGap {
        int slot = 0;
        int64_t t_ms = 0;
        double gap_ms = 0;
        GapCause cause = GapCause::other;
        char site[32] = {};
    };

    static int64_t steady_ms(GapClock::time_point t) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count();
    }
    static std::string num1(double v) {
        char b[32];
        std::snprintf(b, sizeof b, "%.1f", v);
        return b;
    }

    /// The newest over-bar gaps, oldest first; the ring overwrites its oldest entry when full.
    void note_last(const WindowRecord& r, GapCause cause) {
        LastGap g;
        g.slot = r.slot;
        g.t_ms = steady_ms(r.emitted);
        g.gap_ms = r.gap_ms;
        g.cause = cause;
        std::snprintf(g.site, sizeof g.site, "%s", r.site ? r.site : "");
        if (last_n_ < kLastRing) {
            last_[last_n_++] = g;
        } else {
            last_[last_head_] = g;
            last_head_ = (last_head_ + 1) % kLastRing;
        }
    }

    /// The limiter and the queue of one over-bar gap's line (never called for `kv`).  A line dropped by the
    /// per-(slot, cause) limit adds 1 to that pair's suppressed count; the next line for it says so and resets.
    void warn_line(const WindowRecord& r, GapCause cause) {
        const int64_t now = steady_ms(r.emitted);
        if (budget_start_ms_ == kNoLine)
            budget_start_ms_ = now;   // the first line opens the hour's budget window
        else if (now - budget_start_ms_ >= kHourMs) {   // the hour turned: report what it suppressed, budget afresh
            if (capped_)
                pending_.push_back(basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                                       "gap warnings: %lld lines suppressed in the last hour",
                                                       (long long) capped_dropped_));
            lines_ = 0;
            capped_ = false;
            capped_dropped_ = 0;
            budget_start_ms_ = now;
        }
        if (capped_) { ++capped_dropped_; return; }   // the hour's lines are spent: count it, no line
        const int c = (int) cause;
        if (!all_ && last_line_ms_[r.slot][c] != kNoLine && now - last_line_ms_[r.slot][c] < kRateMs) {
            ++suppressed_[r.slot][c];
            return;
        }
        std::string line;
        if (lines_ >= kHourCap) {
            capped_ = true;
            line = basalt::log::render(basalt::log::Level::warning, "basalt gap", "gap warnings capped for this hour");
        } else {
            const int64_t sup = suppressed_[r.slot][c];
            suppressed_[r.slot][c] = 0;
            last_line_ms_[r.slot][c] = now;
            ++lines_;
            const char* site = r.site ? r.site : "";
            line = r.have_parts
                       ? basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                             "slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s window_ms=%.1f round_ms=%.1f "
                                             "emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f gpu_wait_ms=%.1f "
                                             "cpu_offload_ms=%.1f host_ms=%.1f launch_ms=%.1f side_gpu_wait_ms=%.1f "
                                             "side_cpu_ms=%.1f t=%lld suppressed=%lld",
                                             r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.window_ms, r.round_ms,
                                             r.emit_ms, r.kv_ms, r.idle_ms, r.command_ms, r.parts.gpu_wait_ms,
                                             r.parts.cpu_offload_ms, r.parts.host_ms, r.parts.launch_ms,
                                             r.parts.side_gpu_wait_ms, r.parts.side_cpu_ms,
                                             (long long) now, (long long) sup)
                       : basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                             "slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s window_ms=%.1f round_ms=%.1f "
                                             "emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f t=%lld "
                                             "suppressed=%lld",
                                             r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.window_ms, r.round_ms,
                                             r.emit_ms, r.kv_ms, r.idle_ms, r.command_ms, (long long) now,
                                             (long long) sup);
        }
        pending_.push_back(std::move(line));
    }

    bool enabled_ = false;
    double bar_ms_ = 50;
    bool all_ = false;
    double gap_max_ms_ = 0;
    int64_t counts_[(int) GapCause::kCount] = {};
    double last_gap_[kMaxSlots];               ///< the slot's last gap, -1 when it had none
    RequestTally req_[kMaxSlots];              ///< the current request's tally per slot
    int64_t last_line_ms_[kMaxSlots][kCauses]; ///< when the pair last made a line
    int64_t suppressed_[kMaxSlots][kCauses];   ///< lines dropped for the pair since its last line
    int64_t lines_ = 0;                        ///< gap warning lines made in the current hour window, against the cap
    bool capped_ = false;                      ///< the hour's cap is hit: its further lines count into capped_dropped_
    int64_t budget_start_ms_ = kNoLine;        ///< the current hour window's start, on the records' own emitted clock
    int64_t capped_dropped_ = 0;               ///< lines the cap dropped within the current window
    LastGap last_[kLastRing];
    int last_n_ = 0;
    int last_head_ = 0;
    uint64_t version_ = 0;          ///< grows with every judged window (over the bar or not)
    uint64_t sent_version_ = 0;     ///< version_ when the last XGAP line was taken
    bool first_xgap_ = true;
    GapClock::time_point xgap_at_{};
    std::vector<std::string> pending_;
};

}  // namespace basalt::program::serve
