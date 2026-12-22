#include "xolotl/models/builtin.hpp"

#include "xolotl/model/adapter.hpp"

#include <memory>

// One XOLOTL_BUILT_MODEL(<arch>) line per model in XOLOTL_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is xolotl::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace xolotl::models {
#define XOLOTL_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef XOLOTL_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define XOLOTL_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef XOLOTL_BUILT_MODEL
}

}  // namespace xolotl::models
