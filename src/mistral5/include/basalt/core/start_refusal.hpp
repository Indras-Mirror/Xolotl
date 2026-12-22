// include/basalt/core/start_refusal.hpp - a start the engine refuses for its settings: what was asked does not fit (a KV
// floor, the context or the slots), so starting again with the same flags is refused again. Every such refusal passes its
// text through refuse_settings, and the process ends with kExitSettingsRefused, which the server reads as "do not retry":
// any other failed start (a CUDA out-of-memory beside an engine still exiting, a crash) keeps its own code and is retried.
#pragma once

#include <atomic>
#include <string>
#include <utility>

namespace basalt::core {

/// The exit code of a start refused for its settings (sysexits' EX_CONFIG); serve/engine/errors.py SETTINGS_REFUSED_EXIT.
inline constexpr int kExitSettingsRefused = 78;

/// Whether this process refused its settings (set once, never cleared: the start ends after a refusal).
inline std::atomic<bool>& settings_refused() {
    static std::atomic<bool> refused{false};
    return refused;
}

/// `why` as given; a non-empty one marks the start as refused for its settings.
inline std::string refuse_settings(std::string why) {
    if (!why.empty()) settings_refused().store(true);
    return why;
}

/// The process's exit code for a run that returned `code`: a failure after a settings refusal is kExitSettingsRefused.
inline int start_exit_code(int code) {
    return code != 0 && settings_refused().load() ? kExitSettingsRefused : code;
}

}  // namespace basalt::core
