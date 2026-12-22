// src/program/serve/trace_reply.hpp - the TRACE command's one reply line, as a pure function of the outstanding
// dump's state and the recorder's result, so every case can be tested without an engine.
#pragma once

#include <string>

namespace basalt::program::serve {

/// The reply to a TRACE: `state` is the Runtime's outstanding-dump code (0 none, 1 dump requested, 2 refused
/// (busy), 3 recorder off), `have_result` says the recorder's result is taken (its `path` or `err`), `timed_out`
/// that the wait for the dump ran out without one, `gone` that its result cannot come anymore (dropped from the
/// recorder's kept results).  "" says nothing: nothing outstanding, or the dump is still being written and a
/// later call answers.
inline std::string trace_reply_line(int state, bool have_result, const std::string& path, const std::string& err,
                                    bool timed_out, bool gone = false) {
    if (state == 2) return "TRACE ERR a dump is being written";
    if (state == 3) return "TRACE ERR the flight recorder is off (--trace-ring)";
    if (state != 1) return std::string();
    if (have_result) return err.empty() ? "TRACE path=" + path : "TRACE ERR " + err;
    if (gone) return "TRACE ERR the dump's result is gone";
    return timed_out ? "TRACE ERR the dump did not finish" : std::string();
}

}  // namespace basalt::program::serve
