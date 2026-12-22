// src/dense/stage_internal.hpp - the second card's stage as its files share it: the Stage, and the helpers more than one of
// them uses.
#pragma once

#include "internal.hpp"

#include "basalt/core/staged_copy.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::dense {

// A chunk's way across: the main card's residual to page-locked memory (on m_out) and on to the stage's card (on l_in),
// kSlots chunks in flight; the rows of the block drafter's target layers on the stage's card come back the same way.
class Stage {
public:
    static constexpr int kSlots = 2;             // hand-off buffers in turn
    int dev = -1, main_dev = 0, lo = 0;          // the stage's card, the main card, the first layer the stage holds
    int64_t max_context = 0;
    ModelPtr model;                              // on dev: layers [lo, n) and a chunk's scratch
    Arena arena;                                 // on dev: the landing residuals (and the stage's session)
    uint16_t* lin[kSlots] = {};                  // on dev: a chunk's residual as it lands
    void* main_mem = nullptr;                    // on the main card: the residuals going out, the drafter features kept
    uint16_t* mout[kSlots] = {};
    std::vector<float*> mtail;                   // the main card's features of the ring's chunks, the last chunk's last
    cudaStream_t m_out = nullptr, l_in = nullptr;   // main card: residuals out; stage card: residuals in
    uint8_t* hand[kSlots] = {};                  // page-locked: a chunk's residual (BF16)
    std::vector<uint8_t*> tap_rows;              // page-locked: [tail chunk][target layer on the card] BF16 rows
    int n_taps = 0;                              // the block drafter's target layers at or past lo
    int32_t* pos3 = nullptr;                     // page-locked: two bounds pairs, then [max_context][3] positions
    core::StagedCopy state_in;                   // a read's starting state, main card to dev
    // main card: m_done (chunk's residual copied out on the main stream), handed (it is in RAM)
    // stage card: lin_ready (landed), lin_free (taken by the read), l_done (read), taps_ready
    cudaEvent_t m_done[kSlots] = {}, handed[kSlots] = {};
    cudaEvent_t lin_ready[kSlots] = {}, lin_free[kSlots] = {}, l_done[kSlots] = {}, taps_ready = nullptr;
    std::vector<cudaEvent_t> stage_ev;           // each stage chunk's read on the stage's card, begin and end
    // the prompt split's: its session (every GDN layer's state, the cells of attention layers >= lo), the cells and state going
    // back
    SessionState st;
    cudaStream_t l_out = nullptr, m_back = nullptr;   // stage card: cells and state out; main card: them in
    uint8_t* kv[kSlots] = {};                    // page-locked: a chunk's cells of the stage's attention layers
    uint8_t* state = nullptr;                    // page-locked: the stage's GDN states
    size_t kv_bytes = 0, state_bytes = 0;
    // main card: kv_free, back; stage card: kv_ready, state_ready
    cudaEvent_t kv_free[kSlots] = {}, back = nullptr, kv_ready[kSlots] = {}, state_ready = nullptr;
    ~Stage();

    /// The stage on CUDA device `d` with layers [l, n) of `w` (their weights already on `d`), its chunk scratch, the landing
    /// buffers and the main card's outgoing ones; called with the main card current.
    /// `split`: the stage keeps its layers' cells and runs every window too (its model sized for decode windows of the main
    /// card's context and sessions), and its landing buffers are its own.
    bool open(Model& main, int d, int l, const Weights& w, bool split, std::string& err, int layer_end = 0);
    /// Chunk slot k's residual (m.cs.x after the main card's layers, on `st`'s stream) on its way to the stage's card;
    /// `tail` (null: none) takes the chunk's drafter features too.  `again`: the slot held an earlier chunk.
    void send(Model& m, SessionState& st, int k, bool again, float* tail);
    /// The stage's card reads layers [l0, n) of chunk slot k as it lands, on `ps`'s stream, between stage_ev[2i] and
    /// stage_ev[2i + 1]; with `tail` >= 0 the rows of the drafter's target layers `tap_layers` (those at or past l0) go to
    /// tap_rows[tail].
    void read(SessionState& ps, int i, int k, bool again, int64_t p, const int32_t* p3, const int32_t* bnd, int l0,
              const std::vector<int>& tap_layers, int tail, bool read_last, int T = kChunk, uint8_t* last = nullptr);
    /// The layer split's: its decode hand-off (both models point at it).
    SplitHand split_hand;
    uint8_t* hand_mem = nullptr;                 // page-locked, mapped: split_hand's buffers
};

// The stage's own helpers: their namespace keeps these names apart from the same names in the dense stack's other files.
namespace stage_detail {

constexpr int kAhead = 2;                   // chunks the host queues ahead of the stage's finished ones: a stop waits for at most these
constexpr size_t kStatePiece = 8u << 20;   // the pieces a read's starting state crosses over in

// page-locked host memory (portable: both cards copy to and from it)
inline bool pin(uint8_t*& at, size_t bytes) {
    void* v = nullptr;
    if (bytes > 0 && cudaHostAlloc(&v, bytes, cudaHostAllocPortable) != cudaSuccess) return false;
    at = (uint8_t*) v;
    return true;
}

// the stage's chunks whose drafter features the context ring still holds at the end of a read: at most this many
inline int ring_tails(const BlockDrafter* bd) {
    if (!bd || !bd->present) return 0;
    const int64_t cap = (int64_t) bd->window + 256;   // a session's ring (SessionState::dctx_cap)
    return (int) ((cap + kChunk - 1) / kChunk) + 1;
}

}  // namespace stage_detail
using namespace stage_detail;

}  // namespace basalt::dense
