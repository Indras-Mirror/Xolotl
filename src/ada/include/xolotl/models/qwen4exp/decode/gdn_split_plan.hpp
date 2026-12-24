#pragma once

#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cmath>

namespace xolotl::core::verify_detail {

double card_bandwidth(int dev);

// The peer's compute capability, and whether the GDN commit kernels can run on it.
bool gdn_peer_supported(int dev, int* major = nullptr, int* minor = nullptr);

// Pure CPU predicate shared by the host planner and the device probe: the GDN commit kernels are
// compiled for this build's architecture, so a peer only carries the split when it matches.
inline constexpr bool gdn_peer_cc_supported(int major, int minor) {
    return xolotl::core::cuda_cc_is_ours(major, minor);
}

// The main card's key heads when the peer's bandwidth warrants a split; zero means no split.
inline int gdn_keep_heads(const ModelGeometry& g, double main_bw, double peer_bw) {
    const int hk = (int) g.ssm_k_heads, hv = (int) g.ssm_v_heads, s = (int) g.ssm_state_size;
    constexpr int block_cols = 256;
    int unit = 1;
    while (unit <= hk && (unit * s) % block_cols != 0) ++unit;
    if (hk <= 0 || hv % hk != 0 || unit > hk || hk % unit != 0 || g.n_embd % block_cols != 0 ||
        g.ssm_d_conv < 2 || g.ssm_conv_channels != (int64_t) (2 * hk + hv) * s ||
        g.ssm_value_dim != (int64_t) hv * s || main_bw <= 0.0 || peer_bw <= 0.0)
        return 0;
    const int units = hk / unit;
    const int peer_units = std::min(units - 1, (int) std::floor(units * peer_bw / (main_bw + peer_bw)));
    return peer_units * 4 < units ? 0 : hk - peer_units * unit;
}

// The stream-time saving (seconds) before the split displaces any experts from the peer.
inline double gdn_stream_saving(double bytes, double main_bw, double peer_bw, int max_t) {
    constexpr double kMainEff = 0.71, kTokGrowth = 0.71;
    const double expected = std::max(1.0, (max_t + 2) / 3.0);
    return bytes / (kMainEff * main_bw) - kTokGrowth * (expected - 1.0) * bytes / peer_bw;
}

}  // namespace xolotl::core::verify_detail
