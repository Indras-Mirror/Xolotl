#pragma once

#include <initializer_list>

#include "tap.hpp"

#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/models/qwen4exp/shape.hpp"
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include <algorithm>
#include <chrono>
#include <string>

namespace xolotl::prefill::detail {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The active shape's widths (models/qwen4exp/shape.hpp) and the pack's expert counts, which the prompt path reads at run time:
// `sync_dims` copies them in at each entry (init, bytes_needed, layout_fits), before anything here is read.
struct Dims {
    int64_t N, D, C, ZV, HV, FF, NH, IDXD, IDXQ, SFF, LR, K, NE;   // SFF: the gated MLP besides the experts (the shared expert's width, a dense model's)
    constexpr explicit Dims(const xolotl::models::qwen4exp::Shape& s)
        : N(s.embd), D(4 * s.embd), C(s.conv()), ZV(s.value()), HV(s.gdn_v), FF(s.ff), NH(s.heads), IDXD(s.idx_dim), IDXQ(s.idx_q()), SFF(s.ff),
          LR(s.lr), K(10), NE(512) {}
};
inline Dims g_dims{xolotl::models::qwen4exp::kFlash};
inline void sync_dims(const core::ModelGeometry& g) {
    g_dims = Dims(xolotl::models::qwen4exp::active_shape());
    g_dims.FF = g.n_ff;               // the experts' width (a dense model's gated MLP is read from SFF)
    g_dims.SFF = g.ffn_width();
    g_dims.K = g.n_expert_used;       // experts the router picks per token (0: a dense model)
    g_dims.NE = g.n_expert;
}
inline const int64_t &N = g_dims.N, &D = g_dims.D, &C = g_dims.C, &ZV = g_dims.ZV, &HV = g_dims.HV, &FF = g_dims.FF,
                     &NH = g_dims.NH, &IDXD = g_dims.IDXD, &IDXQ = g_dims.IDXQ, &SFF = g_dims.SFF, &LR = g_dims.LR, &K = g_dims.K,
                     &NE = g_dims.NE;
constexpr int64_t HC = 4;
// staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) xolotl::kernels::cpu::expert_layout().max_blob; }
// host->device expert staging ring of a chunk below stream_all_min(): two groups of MMQ_GROUP experts, so a slot is
// copied into again only once the group that read it has run
constexpr int STAGE = 32;
// Such a chunk also holds, per layer parity, slots for the next layer's experts copied ahead of its routing, after the
// STAGE slots: about as many as the link moves while a layer's attention half runs, which grows with the chunk.
constexpr int kAheadSlots = 64;
inline int ahead_slots(size_t T) { return (int) std::min<size_t>(kAheadSlots, T / 32); }
// From the chunk size stream_all_min() on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly every expert is routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 384;           // the arrays; the ring itself is ring_slots()
// The chunk size from which every expert streams: below it only the routed experts are staged.  Staging every
// non-resident expert costs the same whatever the chunk, so it pays only once most of them are routed anyway.
extern int64_t g_stream_all_min;
inline int64_t stream_all_min() { return g_stream_all_min; }
// The streamed ring's slots (one whole expert blob each, the same for every pack).  g_ring_depth caps the depth the
// next layout is laid out with (a prompt read beside decoding slots lends fewer cache slots with a shallower ring).
constexpr int kPrefillRing = 256;
// From kDeepRingTokens tokens on, a layer's attention half outlasts the copies a kPrefillRing-slot ring holds: the copy
// engine stops until the layer's experts start, and their walk then waits for the layer's last copies.  Such a chunk
// streams through a deeper ring (its slots come out of the same loan).
constexpr int kPrefillRingDeep = 384;
constexpr int64_t kDeepRingTokens = 16384;
extern int g_ring_depth;
bool fused_ring();
// (a prompt peer's streamed share and the fused kernels' batches follow the ring's size: those keep 256)
inline int ring_slots(size_t T) {
    if ((int64_t) T < stream_all_min()) return std::min(g_ring_depth, STAGE + 2 * ahead_slots(T));
    const bool deep = (int64_t) T >= kDeepRingTokens && !fused_ring();
    return std::min(g_ring_depth, deep ? kPrefillRingDeep : kPrefillRing);
}
// Dequantized-expert ring (FP16 gate/up + down). Two batches deep: the dequantizer makes the next batch on its own
// stream while the GEMMs of the one before still read theirs, so a slot is never written while it is being read.
constexpr int DQ = 8;
constexpr int DQB = DQ / 2;        // experts one dequantizer launch covers (one half of the ring)
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// R: the prompt path's BF16 rows or the drafter pass's FP32 rows
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
/// One output of dense_proj: the weight (its name in the layer, for the error) and where its rows go (ldy 0: the
/// weight's row count).
struct DenseOut {
    const char* suffix;
    const core::WeightRef* w;
    void* Y;   ///< FP32, or BF16 with Epilogue::StoreBF16
    int64_t ldy = 0;
};
/// The products of one X against dense projections of one input width, in the form the pack holds each of them
/// (`native`: ModelGeometry::native_dense, set at load from the pack's sections).  int8 copies (WeightRef::i8, the
/// dense_i8 section): X rounded once and one launch (X null: the bound plane already holds it).  Native GGUF blocks
/// (Q6_K, Q8_0): each weight dequantized to FP16 against X.  A resident BF16 matrix (a pack that keeps a projection
/// there): the BF16 product of `X_bf16`; X and X_bf16 are the same rows' FP16 and BF16 images.  False (nothing run,
/// err set) when a weight has none of those forms or a BF16 matrix has no `X_bf16`.
bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi,
                const uint16_t* X_bf16);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ld = 0);
extern double g_pinned_share;
}  // namespace xolotl::prefill::detail
