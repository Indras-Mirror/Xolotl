// include/xolotl/platform/working_set.hpp - the bookkeeping behind the Windows hard working-set minimum.
//
// VirtualLock can lock no more pages than the process's minimum working set holds, so every locked region needs
// room in that minimum. The minimum is one number for the whole process, which several regions share and release in
// any order, so it is derived from the bytes held now and never accumulated per call.
#pragma once

#include <algorithm>
#include <cstdint>

namespace xolotl::platform {

class WorkingSetLedger {
public:
    /// Room kept above the bytes held, for the rest of the process's own pages.
    static constexpr uint64_t kSlack = uint64_t(512) << 20;
    static constexpr uint64_t kLockHeadroom = uint64_t(64) << 20;

    /// `base` is the minimum the process had before any region was held.
    explicit WorkingSetLedger(uint64_t base = 0) : base_(base), applied_(base) {}

    /// The process minimum is `base` until a region is held, then at least `base` plus the bytes held, with `kSlack`
    /// to spare. It moves up when the bytes held outgrow it and back down once the slack above them exceeds two
    /// `kSlack`, so a region that is locked and released again, such as a parked conversation, is inside the band
    /// and costs no change at all. Each member returns true when the minimum to set (`minimum()`) changed.
    bool hold(uint64_t bytes) {
        held_ += bytes;
        if (base_ + held_ + kLockHeadroom <= applied_) return false;
        applied_ = base_ + held_ + kSlack;
        return true;
    }
    /// `bytes` are no longer held; releasing more than is held releases what is.
    bool release(uint64_t bytes) {
        held_ -= (std::min)(bytes, held_);
        const uint64_t target = held_ == 0 ? base_ : base_ + held_ + kSlack;
        if (held_ != 0 && applied_ <= target + kSlack) return false;
        if (applied_ == target) return false;
        applied_ = target;
        return true;
    }
    /// The OS refused the minimum `minimum()` last returned: `previous` is what stays in force.
    void refused(uint64_t previous) { applied_ = previous; }

    uint64_t minimum() const { return applied_; }
    uint64_t held() const { return held_; }
    uint64_t base() const { return base_; }

    /// Setting even a soft maximum below the current working set can trim unrelated pages.
    /// Leave room for growth without charging resident pages to the locked minimum.
    uint64_t soft_maximum(uint64_t original, uint64_t resident) const {
        const uint64_t floor = (std::max)(applied_, resident);
        return (std::max)(original, floor + (std::min)(kSlack, UINT64_MAX - floor));
    }

private:
    uint64_t base_, applied_, held_ = 0;
};

}  // namespace xolotl::platform
