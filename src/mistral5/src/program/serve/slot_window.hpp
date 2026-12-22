// src/program/serve/slot_window.hpp - a batch slot's window of one round: what it feeds, what it drew, and what its accept step sets.
#pragma once

#include "state.hpp"

#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::serve {

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;   // the drafts are a lookup proposal behind a match of `match` tokens
    bool from_grammar = false;   // the drafts were pruned or extended by the request's grammar
    int n_neural = 0;            // leading drafts in win[1..n_neural] that came from the neural drafter
    int match = 0;
    std::vector<int32_t> win, out, history;
    float chance[basalt::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0, tw0, tw1;
    basalt::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the rows the slot keeps, the tokens' line, the finish reason, the
    // drafts to start next
    int a = 0;
    int kept = 0;
    int tree_acc = -1;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    int sfx_skip = 0;        // the lookup match that skipped this round's drafter launch (0: not skipped)
    int sfx_skip_k = 0;      // and the proposals it held
    bool drafting = false;
    bool solo = true;
    bool reading = false;    // the rows are prompt tokens the slot reads (BSlot::pend)
    bool emitted = false;    // the window's tokens are written (slot_window_emit)
    bool confident = false;   // a batch round's window of stated-chance drafts: the rows batch_confident_shares gave it
    // the decode gap warnings: the window's Scope time and the model's parts over it
    double win_ms = 0;
    bool have_parts = false;
    basalt::core::WindowParts parts{};
};

}  // namespace basalt::program::serve
