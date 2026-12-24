#pragma once
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdint>

namespace xolotl::models::qwen4exp::generate {

/// Batch window row count for an auto-sized expert cache: every slot's whole draft window when every expert fits beside
/// it, else the widest step that keeps every expert resident. When experts already spill at the minimum floor, keeps up
/// to the device-planned MoE tail's row cap (bounded by slots x spec and a small share of available VRAM) so partial-
/// resident cards do not throttle 2-8 slot rounds down to one window of solo rows.
template<class WindowBytes>
inline int auto_window_rows(int batch, int spec, int64_t k_routed, bool batch_windows, bool multi_gpu,
                            int64_t avail_bytes, int64_t expert_total_bytes, WindowBytes&& window_b) {
    using namespace xolotl::kernels;
    const int want = verify_window_rows(batch, spec);
    const int min_floor = std::min(want, std::max({spec, std::min(batch, kVerifyHostMaxT), 2}));
    for (int r = want; r > min_floor; r -= kVerifySegMaxT)
        if (avail_bytes - (int64_t) window_b(r) >= expert_total_bytes) return r;
    if (avail_bytes - (int64_t) window_b(min_floor) >= expert_total_bytes) return min_floor;
    if (!batch_windows || multi_gpu || spec <= 1) return min_floor;
    const int dm_cap = std::min(kVerifyDmMaxRows, (int) (kDmCap / (std::max)((int64_t) 1, k_routed)));
    const int dm_want = std::min(want, std::max(1, batch) * spec);
    const int target = std::min(dm_want, std::max(min_floor, dm_cap));
    const int64_t base_b = (int64_t) window_b(min_floor);
    const int64_t cache_at_min = avail_bytes - base_b;
    const int64_t budget = cache_at_min > 0 ? cache_at_min / 16 : 0;
    for (int r = target; r > min_floor; r -= kVerifySegMaxT)
        if ((int64_t) window_b(r) - base_b <= budget) return r;
    return min_floor;
}

}  // namespace xolotl::models::qwen4exp::generate
