// src/models/museglimmer/split_run.hpp - what a split's sessions share on the cards (split.hpp): each later card's forward
// scratch, prompt path and stream, and the hand-off between the cards. A decode or batch window runs one graph per card:
// the main card embeds and runs its layers, then each card waits for the rows of the card before it in page-locked mapped
// memory (fp32 residual and the next layer's bf16 input, so the cut rounds nothing), runs its layers and hands on; the
// last card hands its final-normed rows back, and the main card runs the head and the draws. A prompt chunk or a picture
// runs each card's prompt path in turn, the rows crossing by a device-to-device copy (staged by the driver without peer
// access).
#pragma once

#include "xolotl/core/graph.hpp"
#include "xolotl/model/batch_window.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

class MuseGlimmerModel;
struct Shared;

struct SplitShared {
    struct Card {
        int dev = 0;
        cudaStream_t stream = nullptr;     ///< the card's windows and prompt chunks
        std::unique_ptr<Shared> sh;        ///< its forward scratch (no head) and its prompt path
        cudaEvent_t done = nullptr;        ///< a prompt chunk's layers on it are done
    };
    std::vector<Card> cards;               ///< [card]; [0] the main card's: its event only (the sessions' scratch is Shared)
    /// What card c (>= 1) reads from the card before it: the residual [rows][n_embd] fp32, the next layer's attention input
    /// [rows][n_embd] bf16, and the flag it waits on. Mapped page-locked memory.
    struct Hand {
        float* x = nullptr;
        float* act = nullptr;
        uint32_t* flag = nullptr;
    };
    std::vector<Hand> into;
    float* ret = nullptr;                  ///< the last card's final-normed rows [rows][n_embd] fp32, back to the main card
    /// With a drafter: tap j's rows [rows][n_embd] fp32 when its layer is on a later card (the main card runs its block after
    /// the rows come back, in j order); else null.
    std::vector<float*> tap;
    uint32_t* ret_flag = nullptr;
    std::vector<void*> host;               ///< the page-locked allocations
    /// The batch windows' graphs (one a card) by composition: a split runs its windows itself (BatchSession::batch_captured).
    model::GraphLru<std::vector<core::CapturedGraph>> batch{128};

    ~SplitShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    /// Every card's work done.
    bool sync() const;
};

}  // namespace xolotl::models::museglimmer
