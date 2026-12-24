// xolotl/models/qwen4exp/serve/reading_claims.hpp - the slots whose prompt read is open: a read claims its slot
// before it can touch the buffers a completed read left behind, and the serving round reclaims those regions only
// while no read is open.
//
// The claim gates the serving round's reclaim (release_kept_own) from the moment the read starts: a read's first
// access to a retained buffer (PromptRead::lend) must find the claim already in place.  A read that fails rolls its
// claim back (the Guard): end_prompt does not always run after a failure, and a stale entry would both leak the
// region and make the slot's next read skip its drafters' first-part setup.
#pragma once

#include <mutex>
#include <set>

namespace xolotl::models::qwen4exp::serve {

class ReadingClaims {
public:
    // Claim `slot` for a read: true when this call made the claim (the read is the slot's first part), false when
    // a read already holds it (a duplicate admission: not the first part, and its rollback never erases a claim
    // it did not make).
    bool claim(int slot) {
        std::lock_guard<std::mutex> g(mu_);
        return set_.insert(slot).second;
    }
    // The read at `slot` is over: once no read is open, the serving round may reclaim the regions it left.
    void finish(int slot) {
        std::lock_guard<std::mutex> g(mu_);
        set_.erase(slot);
    }
    // Whether the serving round may reclaim now: no read is open.
    bool empty() {
        std::lock_guard<std::mutex> g(mu_);
        return set_.empty();
    }
    // The serving round's reclaim, ordered against a read's claim: `take` runs under the claim's lock only while no
    // read is open, so a read's claim either lands before this (and `take` sees it, returning false) or after (and
    // finds what `take` collected already gone).  Returns false when a read was open - the round must wait; the
    // caller frees what `take` collected after this returns, off the lock.
    template<typename Take>
    bool reclaim_if_no_read(Take&& take) {
        std::lock_guard<std::mutex> g(mu_);
        if (!set_.empty()) return false;
        take();
        return true;
    }
    // Rolls a claim back on any exit that is not the read's success: set_keep marks that success, which leaves
    // the entry to finish().  A claim the Guard did not make (active false) never erases.
    class Guard {
    public:
        Guard(ReadingClaims& claims, int slot, bool active) : claims_(claims), slot_(slot), active_(active) {}
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        ~Guard() {
            if (active_ && !keep_) claims_.finish(slot_);
        }
        void set_keep(bool keep) { keep_ = keep; }
    private:
        ReadingClaims& claims_;
        int slot_;
        bool active_;
        bool keep_ = false;
    };
private:
    std::mutex mu_;
    std::set<int> set_{};
};

}  // namespace xolotl::models::qwen4exp::serve
