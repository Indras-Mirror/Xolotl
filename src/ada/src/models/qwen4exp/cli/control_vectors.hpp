// Load the control-vector files selected by the CLI.
#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include <string>

namespace xolotl::core {
struct ModelGeometry;
}

namespace xolotl::models::qwen4exp {
struct Options;
}

namespace xolotl::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const xolotl::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace xolotl::models::qwen4exp::cli
