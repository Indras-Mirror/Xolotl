// include/basalt/program/flag_rules.hpp - rules for flags every model reads the same way.
#pragma once

#include "basalt/log.hpp"

#include <algorithm>
#include <string>

namespace basalt::program {

/// The batch slots a start runs from `--max-running`. 1 given is the same as unset: a pooled served start runs one slot
/// over the KV pool, any other start runs its solo session (0). 2 or more are that many slots.
inline int resolve_batch_slots(int max_running, bool serve, bool pooled) {
    if (max_running > 1) return max_running;
    return serve && pooled ? 1 : 0;
}

/// What `--vram-reserve-mib` comes to on a model: the VRAM the main card leaves free.
struct VramReserve {
    int mib = 0;
    enum class How { Default, Given, Raised } how = How::Default;
    int asked = 0;   ///< the value given (Given and Raised)
    int floor = 0;   ///< the model's floor (Raised)
};

/// One rule for every model. A value given is honoured as it is (0 included); unset takes the model's own default spare.
/// A model declares the floor it needs (0: none): a value below it, given or default, is raised to it.
inline VramReserve resolve_vram_reserve(bool given, int asked_mib, int default_mib, int floor_mib) {
    VramReserve r;
    r.mib = std::max(given ? asked_mib : default_mib, 0);
    r.how = given ? VramReserve::How::Given : VramReserve::How::Default;
    r.asked = asked_mib;
    r.floor = floor_mib;
    if (r.mib < floor_mib) {
        r.mib = floor_mib;
        r.how = VramReserve::How::Raised;
    }
    return r;
}

/// The start-log line every model writes for it.
inline std::string vram_reserve_line(const VramReserve& r) {
    std::string s = std::to_string(r.mib) + " MiB";
    switch (r.how) {
    case VramReserve::How::Default: return s + " (the model's default)";
    case VramReserve::How::Given: return s + " (--vram-reserve-mib)";
    case VramReserve::How::Raised:
        return s + " (--vram-reserve-mib " + std::to_string(r.asked) + " is below the " + std::to_string(r.floor) +
               " MiB this model needs, raised to it)";
    }
    return s;
}

inline void log_vram_reserve(const char* tag, const VramReserve& r) {
    basalt::log::info(tag, "VRAM reserve: %s", vram_reserve_line(r).c_str());
}

}  // namespace basalt::program
