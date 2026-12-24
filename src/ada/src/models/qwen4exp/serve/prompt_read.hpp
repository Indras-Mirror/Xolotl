// src/models/qwen4exp/serve/prompt_read.hpp - one prompt part's read: the prompt path's buffers lent from the expert cache (or
// the stages' tiers), the read on the main card or across the cards, and the buffers given back.
#pragma once

#include "engine.hpp"

namespace xolotl::models::qwen4exp::serve {

class PromptRead {
public:
    using PfPart = Engine::PfPart;
    /// `ids`: the prompt's tokens indexed by position (valid from the part's first), `view`: the session state the part is
    /// read into, `last`: the position of the prompt's last token (the one its first window feeds).
    PromptRead(Engine& rt, xolotl::core::SessionState* view, const int64_t* ids, int64_t last, int slot)
        : rt_(rt), view(view), ids(ids), last(last), slot_(slot) {}

    /// Positions [a0, b0) read into the session (across the cards when the part is long enough and they are idle).
    bool read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e);
    /// Return the prompt's loan and, with `release_own`, its own buffers (a read paused between chunks keeps them).
    bool finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own = true);

    struct SplitPlan { int64_t chunk = 0, head = 0; int stages = 0; std::vector<int> cuts; };

    friend class Engine;

private:
    bool refill_issue(PfPart& p, std::string& e, bool assign = true);
    bool refill_wait(PfPart& p, std::string& e);
    bool refill_one(PfPart& p, std::string& e);
    void free_own(PfPart& p);
    bool refill(std::string& e);
    bool read_part(int64_t a0, int64_t b0, std::string& e);
    bool lend(int64_t tokens, std::string& e, int64_t chunk = 0, int64_t head = 0);
    SplitPlan split_plan(int64_t a0, int64_t b0, const char* no_split);
    bool read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e);

    Engine& rt_;
    xolotl::core::SessionState* view;
    const int64_t* ids;
    int64_t last;
    int slot_;
    std::function<void(int64_t)> progress_;
    bool ov_copied = false;
    bool beside_ = false;
    int64_t resumed_chunk = 0;
};

}  // namespace xolotl::models::qwen4exp::serve
