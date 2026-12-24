#pragma once

#include <cstdint>

namespace xolotl::models::qwen4exp::serve {

struct XSwap {
    int32_t layer, in, out, lout, slot;
    uint64_t off;
    bool xchg, promo, p2p;
    bool landed = false;

    // Before the refill the GPU still holds the victim. A cancelled swap owns only its spare and peer hold.
    void cancel(auto& src, auto& peer) const {
        if (xchg) src.spare_return(lout, off);
        if (p2p) peer.unhold(layer, in);
    }

    bool accept_eviction(bool copied, auto& src, auto& peer) {
        if (!xchg) return true;
        if (src.has_resident(lout, out)) {
            src.spare_return(lout, off);  // the peer already landed it
            return true;
        }
        if (copied && src.spare_land(lout, out, off)) {
            landed = true;
            return true;
        }
        cancel(src, peer);
        return false;
    }

    // A failed refill may have overwritten the victim. Republish it only after a verified copy back.
    bool restore(auto& src, auto& peer, int32_t& mapping, auto copy_back) const {
        if (!copy_back()) return false;
        if (landed && !src.spare_release(lout, out)) return false;
        if (p2p) peer.unhold(layer, in);
        mapping = slot;
        return true;
    }
};

enum class SwapPath { direct, staged, inline_copy };

enum class SwapFence { event, drained, failed };

inline SwapFence swap_fence(bool success, auto drain) {
    if (success) return SwapFence::event;
    return drain() ? SwapFence::drained : SwapFence::failed;
}

inline SwapPath swap_path(bool defer, bool all_pinned, auto allocate) {
    if (!defer) return SwapPath::inline_copy;
    if (all_pinned) return SwapPath::direct;
    return allocate() ? SwapPath::staged : SwapPath::inline_copy;
}

}  // namespace xolotl::models::qwen4exp::serve
