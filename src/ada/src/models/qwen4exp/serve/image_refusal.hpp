// src/models/qwen4exp/serve/image_refusal.hpp - the words of an image the encoder cannot lend expert-cache slots for.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace xolotl::models::qwen4exp::serve {

/// Why an image of `need` encoder bytes, `k` slots by `cache_slots_for`, does not fit the `room` slots that can be
/// lent from a cache of `live_slots` live slots (`live_bytes`).  `cache_slots_for` answers one past the live count
/// for bytes the live slots cannot hold at all, so that count is no slot figure: the line names the bytes then.
inline std::string image_lend_refusal(int64_t k, int64_t room, uint64_t need, int64_t live_slots, int64_t live_bytes) {
    char buf[256];
    if (k > live_slots)
        std::snprintf(buf, sizeof buf,
                      "the image needs %.2f GiB of expert-cache slots and the cache's %lld live slots hold %.2f GiB "
                      "(%lld of them can be lent)",
                      (double) need / 1073741824.0, (long long) live_slots, (double) live_bytes / 1073741824.0,
                      (long long) room);
    else
        std::snprintf(buf, sizeof buf, "the image needs %lld expert-cache slots (%.2f GiB) and %lld can be lent",
                      (long long) k, (double) need / 1073741824.0, (long long) room);
    return buf;
}

}  // namespace xolotl::models::qwen4exp::serve
