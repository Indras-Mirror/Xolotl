// src/models/minicpmo/cards.hpp - the cards the core runs on, for the programs here: card 0, and with `helper` card `side` as the
// holder of its least used experts (dense/helper.hpp).
#pragma once

#include "xolotl/model/multi_gpu.hpp"

#include <cuda_runtime.h>

#include <string>

namespace xolotl::models::minicpmo {

/// `helper`: 0 card 0 alone; below 1 that share of the experts' bytes on card `side`; 1 or more: what card 0 has no room for.
/// Called once the small models are loaded: the free memory read here is the core's.
inline model::GpuCards core_cards(double helper, int side) {
    model::GpuCards g;
    int now = 0;
    cudaGetDevice(&now);
    for (const int dev : {0, side}) {
        if (!g.cards.empty() && (helper <= 0 || side == 0)) break;
        cudaDeviceProp p{};
        size_t room = 0, total = 0;
        cudaSetDevice(dev);
        cudaMemGetInfo(&room, &total);
        cudaGetDeviceProperties(&p, dev);
        model::GpuCards::Card c;
        c.device = c.index = dev;
        c.free = room;
        c.info.name = p.name;
        c.info.cc_major = p.major;
        c.info.cc_minor = p.minor;
        c.label = "GPU " + std::to_string(dev) + " (" + p.name + ")";
        g.cards.push_back(c);
    }
    cudaSetDevice(now);
    if (g.cards.size() > 1) {
        g.mode = program::GpuMode::Peer;
        if (helper < 1) g.given = {1 - helper, helper};
    }
    return g;
}

}  // namespace xolotl::models::minicpmo
