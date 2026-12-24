// xolotl/models/qwen4exp/shape.hpp - the two shapes of the Qwen4-Exp architecture the kernels are compiled for.
//
// A pack states its own widths in its metadata.  Several sets of widths are built into the engine: Flash-Next's,
// Qwen4-MoE's (transformers' Qwen4MoeTextConfig defaults) and Qwen4-35B-A3B's.  All are compiled in; the load picks one
// from the pack's geometry (`select_shape`) and a pack of any other shape is refused.  Kernels that hold a width as a compile-time
// constant are instantiated for each shape and called through the active one, so Flash-Next keeps exactly the code it
// had.  Host code reads the active shape.
#pragma once

#include <cstdint>

namespace xolotl::models::qwen4exp {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 256)
    int gdn_v;         ///< GDN value heads (key heads 16, head width 128)
    int idx_dim;       ///< indexer head width (4 query heads, one key head)
    int ff;            ///< routed (and shared) expert width
    int lr;            ///< hyper-connection low rank (hc_lowrank)
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr int idx_q() const { return 4 * idx_dim; }                 ///< indexer query width
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kFlash{2560, 24, 48, 128, 640, 320};
inline constexpr Shape kMoe{2048, 16, 32, 256, 512, 320};
inline constexpr Shape kA3b{2048, 16, 32, 128, 512, 256};
static_assert(kFlash.value() == kFlash.heads * 256 && kMoe.value() == kMoe.heads * 256 && kA3b.value() == kA3b.heads * 256,
              "the attention output and the GDN output share buffers of one width");

/// Every shape built in, by index.  The index is what the dispatching entry points switch on (each kernel file built per shape has
/// one case per entry here, and a `static_assert` on kShapeCount: a new shape is a row here and a case there).
inline constexpr Shape kShapes[] = {kFlash, kMoe, kA3b};
inline constexpr int kShapeCount = (int) (sizeof kShapes / sizeof kShapes[0]);
inline constexpr int kFlashShape = 0, kMoeShape = 1, kA3bShape = 2;

/// The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process.
inline int& active_shape_index_ref() {
    static int index = kFlashShape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
/// Flash-Next's shape: the fast paths built for its widths only (the fused hyper-connection read, the mid chain) key on this.
inline bool shape_is_flash() { return shape_index() == kFlashShape; }

}  // namespace xolotl::models::qwen4exp
