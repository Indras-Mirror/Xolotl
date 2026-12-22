#pragma once

#include <optional>
#include <string>

namespace xolotl::program { struct CommonOptions; }
namespace xolotl::model { class ModelAdapter; }

namespace xolotl::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace xolotl::program::cli
