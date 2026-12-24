#pragma once

#include <cstdint>
#include <string>

namespace xolotl::models::qwen35 {

inline std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free) {
    constexpr uint64_t margin = 512ull << 20;
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "qwen35: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) +
           " need " + mib(need) + " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) +
           " MiB startup margin (" + mib(total - free) + " MiB short). Free VRAM or lower --max-context" +
           (sessions > 1 ? " or --max-running" : "");
}

}  // namespace xolotl::models::qwen35
