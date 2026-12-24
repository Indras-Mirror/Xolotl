#pragma once

#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xolotl::core::verify_detail {

enum class TablePuts { Skipped, Published, Failed };

// A mirror entry no host table holds: the device's entry is unknown, so the next sync writes it.
inline constexpr int32_t kMirrorUnknown = INT32_MIN;

// Marks every entry of a mirror unknown after a failed upload: a launch may have written part of the tables, and
// the next sync then copies both tables whole whatever the host table holds by then.
inline void mirror_unknown(std::vector<int32_t>& mirror) { std::fill(mirror.begin(), mirror.end(), kMirrorUnknown); }

// Publishes a few changed residency entries as table puts: `want` (the host table, n entries, n even) against
// `mirror` (what the device tables hold).  `rp.tab` is the residency table, written as the aligned int32 pairs that
// hold each change; `tp.tab`, when set, is the blob-address table, addr(slot) per changed entry.  Both are built
// from `want`; the mirror takes the changes once every launch has been accepted, and after a failed launch it is
// all unknown (mirror_unknown).  Skipped: no change, or more than one put carries (the caller copies the span).
template <class Addr, class Launch>
TablePuts publish_table_puts(const int32_t* want, std::vector<int32_t>& mirror, Addr addr,
                             xolotl::kernels::DmTablePut& rp, xolotl::kernels::DmTablePut& tp,
                             std::vector<uint32_t>& ch, Launch launch) {
    constexpr size_t kMax = (size_t) xolotl::kernels::kDmTablePutMax;
    const size_t n = mirror.size();
    ch.clear();
    if (n % 2 != 0) return TablePuts::Skipped;
    for (size_t i = 0; i < n; ++i)
        if (want[i] != mirror[i]) {
            ch.push_back((uint32_t) i);
            if (ch.size() > kMax) return TablePuts::Skipped;
        }
    if (ch.empty()) return TablePuts::Skipped;
    rp.n = 0;
    tp.n = 0;
    for (const uint32_t i : ch) {
        const uint32_t w = i / 2;
        if (rp.n == 0 || rp.idx[rp.n - 1] != w) {
            rp.idx[rp.n] = w;
            rp.val[rp.n] = (unsigned long long) (uint32_t) want[2 * (size_t) w] |
                           ((unsigned long long) (uint32_t) want[2 * (size_t) w + 1] << 32);
            ++rp.n;
        }
        if (tp.tab != nullptr) {
            tp.idx[tp.n] = i;
            tp.val[tp.n] = addr(want[i]);
            ++tp.n;
        }
    }
    if (!launch(rp) || (tp.tab != nullptr && !launch(tp))) {
        mirror_unknown(mirror);
        return TablePuts::Failed;
    }
    for (const uint32_t i : ch) mirror[i] = want[i];
    return TablePuts::Published;
}

}  // namespace xolotl::core::verify_detail
