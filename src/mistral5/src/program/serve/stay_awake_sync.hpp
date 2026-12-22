// src/program/serve/stay_awake_sync.hpp - the stay-awake guard's sync decisions, apart from the guard itself, so
// they can be tested without an engine or the power API.
//
// Serving on an integrated GPU holds the system and display awake (init_stay_awake's predicate), releases the request
// across a SLEEP -- the driver holds the process's GPU state in host memory then -- and asks for it again on a WAKE
// or an implicit request (set_asleep, commands.cpp). The decisions below answer those events; the steps `S` gives
// say what the guard is and what each outcome logs.
#pragma once

namespace xolotl::program::serve {

/// The guard's answer to the current state, over the steps `S` gives:
///   bool enabled()            serving wants the guard (init_stay_awake's predicate)
///   bool asleep()             a SLEEP was answered and no WAKE or request has come since
///   bool held()               the guard is held now
///   void release()            the guard is given back
///   bool acquire()            a guard is asked for; whether the OS granted it
///   void granted()            the info line after a granted acquire
///   void refused()            the warn line after a refused acquire
/// Nothing while disabled; release while asleep (whether or not a guard was held); ask again while awake without a
/// guard; nothing while the guard is held.
template <class S>
void sync_stay_awake(S& s) {
    if (!s.enabled()) return;
    if (s.asleep()) {
        s.release();
        return;
    }
    if (s.held()) return;
    if (s.acquire()) s.granted();
    else s.refused();
}

/// The `asleep` flip's sync, over the steps `S` gives (its `bool asleep()` plus `void write_asleep(bool)`): an
/// unchanged flip is a no-op -- which is why a request without a WAKE after a refused initial acquire re-acquires
/// nothing until a real SLEEP->WAKE cycle -- and a changed one records the new state and syncs the guard.
template <class S>
void set_asleep(S& s, bool next) {
    if (s.asleep() == next) return;
    s.write_asleep(next);
    sync_stay_awake(s);
}

}  // namespace xolotl::program::serve
