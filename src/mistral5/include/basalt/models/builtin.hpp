// include/basalt/models/builtin.hpp - the composition root: registers every model adapter that ships.
// Programs call it once at startup; shared libraries never do.
#pragma once

namespace basalt::models {
void register_builtin_models();
/// Registers the table of supported models with the model registry (register_builtin_models does it too); data only, so it
/// needs none of the models built.
void register_model_table();
}
