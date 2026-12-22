// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// A prompt may release control without consuming the serving loop's other commands.
inline bool prompt_yield_queue(std::deque<std::string>& lines, int slot) {
    for (auto it = lines.begin(); it != lines.end();) {
        if (it->rfind("BYIELD ", 0) != 0) { ++it; continue; }
        const int b = std::atoi(it->c_str() + 7);
        it = lines.erase(it);
        if (b == slot) return true;
    }
    return false;
}

/// Admission can defer a short prompt's tail. Newly admitted slots get a bounded turn before a parked read resumes.
template <class Slots, class Halted, class Ready, class Next>
bool prompt_first_windows(Slots& slots, Halted halted, Ready ready, Next next) {
    std::vector<bool> newly_admitted;
    for (const auto& s : slots) newly_admitted.push_back(s.active && s.produced <= 1);
    for (int round = 0; round < 64 && !halted(); ++round) {
        bool first = false;
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto& s = slots[b];
            first = first || (newly_admitted[b] && s.active && s.produced < std::min<int64_t>(s.max_new, 16));
        }
        if (!first || !ready()) return true;
        if (!next()) return false;
    }
    return true;
}

/// True when a fresh between-chunks admission read should let newly admitted slots take a bounded first turn before chunk 1.
inline bool prompt_first_windows_before_read(bool batch_running, int64_t remaining, int window_rows,
                                             int64_t between_min_rows, int beside_rows) {
    if (!batch_running || window_rows <= 0 || beside_rows <= window_rows) return false;
    const int64_t floor = between_min_rows > 0 ? between_min_rows : (int64_t) window_rows;
    return remaining >= floor;
}

/// Apply leading stops for active slots. Lines that change nothing a window runs are passed over and stay in the queue
/// for dispatch: "TRACE" (its trace_reply is a no-op once a window's gaps_flush answered it), a held prompt's PFREE, and
/// a stop for a slot that is not running (one that ended meanwhile, or the slot being admitted). The server sends PFREE
/// and BSTOP as a request ends, so holding the windows behind them left the running slots without one for the rest of
/// a long read. Any other command keeps its place before the next window.
template <class Slot>
bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    for (size_t i = 0; i < lines.size();) {
        const std::string& cmd = lines[i];
        if (cmd == "TRACE" || cmd.rfind("PFREE ", 0) == 0) { ++i; continue; }   // passed over, not popped
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        const int b = std::atoi(cmd.c_str() + 6);
        if (b < 0 || b >= (int) slots.size() || !slots[(size_t) b].active) { ++i; continue; }
        slots[(size_t) b].stop = true;
        lines.erase(lines.begin() + (long) i);
    }
    for (const Slot& s : slots)
        if (s.active) return true;
    return false;
}

/// The windows during a prompt read, beside a chunk or between two, go on whatever waits behind the read: the next
/// request's command is taken once the read is done either way, so holding the windows for it stalls the running slots
/// for the rest of the read. The leading stops apply first; true while a slot runs.
template <class Slot>
bool prompt_read_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    prompt_window_queue(lines, slots);
    for (const Slot& s : slots)
        if (s.active) return true;
    return false;
}

/// Between two prompt chunks, run at least one ready window. Start another while less than half the chunk time has elapsed.
template <class Clock, class Ready, class Next>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next) {
    const auto start = Clock::now();
    const auto budget = (start - chunk_start) / 2;
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (Clock::now() - start < budget);
    return true;
}

/// Chunk grid boundary and optional next-chunk lookahead span for a gridded text read in [at, text_end).
struct PromptGridSlice {
    int grid = 0;
    int64_t end = 0;
    bool beside = false;
    bool between = false;
    int next_n = 0;
};

inline bool admission_gridded(bool batch_on, int admit_slot, size_t n_slots, bool slot_idle, int prompt_cache) {
    return (batch_on || (admit_slot >= 0 && n_slots > 1 && prompt_cache > 0)) && slot_idle;
}

inline bool admission_can_yield(int admit_slot, size_t n_slots, bool has_ppl, int prompt_cache) {
    return admit_slot >= 0 && n_slots > 1 && (size_t) admit_slot < n_slots && !has_ppl && prompt_cache > 0;
}

/// `one_part`: a read beside running slots shorter than the model's prefill_between_min_rows, read whole.
/// `alone_min_rows`: the fewest rows a chunk holds with no slot running (prefill_alone_min_rows).
inline PromptGridSlice plan_prompt_grid(int64_t at, int64_t text_end, bool gridded, bool batch_running,
                                        int window_rows, int alone_rows, int beside_rows, bool one_part = false,
                                        int alone_min_rows = 0) {
    PromptGridSlice s;
    s.grid = gridded ? (batch_running ? (one_part ? 0 : window_rows) : alone_rows) : 0;
    s.end = s.grid > 0 ? std::min(text_end, (at / s.grid + 1) * s.grid) : text_end;
    if (s.grid > 0 && !batch_running) {
        if (s.end - at < alone_min_rows) s.end = std::min(text_end, s.end + s.grid);
        if (text_end - s.end < alone_min_rows) s.end = text_end;
    }
    s.beside = s.grid > 0 && batch_running && s.end - at >= beside_rows;
    s.between = s.grid > 0 && batch_running && !s.beside;
    if (s.grid > 0 && s.end < text_end && !s.between && !s.beside) {
        const int64_t next_end = std::min(text_end, (s.end / s.grid + 1) * s.grid);
        s.next_n = (int) (next_end - s.end);
    }
    return s;
}

}  // namespace basalt::program::serve
