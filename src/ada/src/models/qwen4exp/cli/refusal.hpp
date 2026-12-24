// Load the refusal-direction bank selected by the CLI.
#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include <string>

namespace xolotl::core {
struct ModelGeometry;
}

namespace xolotl::models::qwen4exp::cli {

/// Validate `path` against the geometry, normalize its rows to unit directions in float64 and upload them
/// through the control vector's tables: the bank is the vector's project mode with unit directions and scale
/// 1 (h <- h - (h . v) v after the layer's FFN write), so it applies at every site the vector applies -
/// decode, prefill and the verify recorder's row flows are the control vector's, keyed on cvec().covers.
bool load_refusal(const std::string& path, const xolotl::core::ModelGeometry& g, std::string& summary,
                  std::string& error);

}  // namespace xolotl::models::qwen4exp::cli