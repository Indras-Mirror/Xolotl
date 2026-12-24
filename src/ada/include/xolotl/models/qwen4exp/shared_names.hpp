// include/xolotl/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace xolotl::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace xolotl::program

namespace xolotl::models::qwen4exp {
using namespace xolotl::program;
namespace cli { using namespace xolotl::program::cli; }
namespace serve { using namespace xolotl::program::serve; }
namespace tokenizer { using namespace xolotl::program::tokenizer; }
}  // namespace xolotl::models::qwen4exp
