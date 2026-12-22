// src/core/shared_vram.cpp - see shared_vram.hpp.
#include "xolotl/core/shared_vram.hpp"

#include <cstdlib>

#if defined(XOLOTL_DIRECT)
#include "xolotl/core/on_device.hpp"
#include "xolp2p.h"

#include <cuda_runtime.h>
#endif

namespace xolotl::core {

int card_link_mib(int unset) {
    const char* const e = std::getenv("XOLOTL_CARD_LINK");
    return e && *e ? std::atoi(e) : unset;
}

#if defined(XOLOTL_DIRECT)
std::unique_ptr<SharedVram> share_vram(int owner, int user, size_t bytes, std::string& why) {
    if (card_link_mib(1) <= 0) {
        why = "XOLOTL_CARD_LINK=0";
        return nullptr;
    }
    CUcontext ctx[2] = {};
    const int dev[2] = {owner, user};
    for (int i = 0; i < 2; ++i) {
        OnDevice here(dev[i]);
        void* touch = nullptr;   // the runtime makes a card's context at its first use
        if (cudaMalloc(&touch, 4) != cudaSuccess || cuCtxGetCurrent(&ctx[i]) != CUDA_SUCCESS || !ctx[i]) {
            (void) cudaGetLastError();
            why = "no context on card " + std::to_string(dev[i]);
            return nullptr;
        }
        cudaFree(touch);
    }
    std::shared_ptr<xolp2p::CardLink> link = xolp2p::CardLink::open(bytes, ctx[0], ctx[1], &why);
    if (!link) return nullptr;
    auto s = std::make_unique<SharedVram>();
    s->own = (uint8_t*) link->dev();
    s->other = (uint8_t*) link->peer();
    s->bytes = link->size();
    s->hold = link;
    return s;
}
#else
std::unique_ptr<SharedVram> share_vram(int, int, size_t, std::string& why) {
    why = "built without XOLOTL_DIRECT";
    return nullptr;
}
#endif

}  // namespace xolotl::core
