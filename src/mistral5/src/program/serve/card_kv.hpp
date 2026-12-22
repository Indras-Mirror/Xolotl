// src/program/serve/card_kv.hpp - the KV figure of each card on the INFO cards= line: every KV byte the card holds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::program::serve {

/// Each of `devices`' KV bytes: what every session maps there (`mapped`, one list a session, each entry {device, bytes})
/// and the pages a KV floor holds there that no session maps (`unmapped`, core::KvReservoir::free_bytes). A free page is
/// mapped by no session, so no page counts twice; without a floor `unmapped` is empty and the figure is the sessions'.
/// A session that does not say (an empty list) leaves the first card's figure unknown (-1).
template <class Kv>
std::vector<int64_t> card_kv_bytes(const std::vector<int>& devices, const std::vector<std::vector<Kv>>& mapped,
                                   const std::vector<Kv>& unmapped) {
    std::vector<int64_t> out(devices.size(), 0);
    const auto add = [&](const std::vector<Kv>& kv) {
        for (const Kv& k : kv)
            for (size_t i = 0; i < devices.size(); ++i)
                if (devices[i] == k.device) out[i] += (int64_t) k.bytes;
    };
    bool said = true;
    for (const std::vector<Kv>& s : mapped) {
        said = said && !s.empty();
        add(s);
    }
    add(unmapped);
    if (!said && !out.empty()) out[0] = -1;
    return out;
}

}  // namespace basalt::program::serve
