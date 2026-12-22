// include/xolotl/core/shared_vram.hpp - a piece of one card's VRAM that another card reads and writes over PCIe itself, on cards the
// driver gives no peer access (GeForce): Xolotl Direct's p2pgate and xolcard modules (kernel/xolotl-direct). Only with the build
// option XOLOTL_DIRECT and the modules loaded; the callers go through the host or the driver without it. XOLOTL_CARD_LINK=0: never.
//
// PCIe can deadlock when two cards READ each other at once, so of a pair of cards at most one may read the other's pieces.
// Writes are safe both ways. Small copies out of such a piece (under ~32 KiB) are done by the CPU: read those with a kernel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace xolotl::core {

struct SharedVram {
    uint8_t* own = nullptr;     ///< as the card it lies on addresses it
    uint8_t* other = nullptr;   ///< the same bytes as the other card addresses them
    size_t bytes = 0;
    std::shared_ptr<void> hold;
};

/// `bytes` (rounded up to 2 MiB) on card `owner` for card `user`; null with `why`.
std::unique_ptr<SharedVram> share_vram(int owner, int user, size_t bytes, std::string& why);

/// XOLOTL_CARD_LINK, or `unset` when it is not set.
int card_link_mib(int unset);

}  // namespace xolotl::core
