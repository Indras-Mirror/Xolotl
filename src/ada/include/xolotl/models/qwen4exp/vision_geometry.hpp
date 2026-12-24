// include/xolotl/models/qwen4exp/vision_geometry.hpp - the image canvas this model's encoder reads.
#pragma once

#include "xolotl/models/qwen4exp/shape.hpp"
#include "xolotl/vision/preprocess.hpp"

namespace xolotl::models::qwen4exp {

/// Qwen4-35B-A3B and Qwen3.8-Flash-Next take their processor's own limit (preprocessor_config.json's longest_edge,
/// 16,777,216 pixels: 16,384 merged tokens); the other shapes keep the shared default.  The encoder borrows
/// expert-cache slots for an image's own size while it reads it, so the larger limit holds no VRAM until a large
/// image arrives.
inline xolotl::vision::Geometry vision_geometry() {
    xolotl::vision::Geometry g;
    if (shape_index() == kA3bShape || shape_index() == kFlashShape) g.max_tokens = 16384;
    return g;
}

}  // namespace xolotl::models::qwen4exp
