#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/program/options.hpp"

namespace xolotl::program::generate {

/// The request a session model's start is handed for the flags `o` (its paths are o.native_shards): false with `err`
/// when a profile the engine ships for this pack is missing.
bool load_request(const xolotl::program::CommonOptions& o, const xolotl::core::ModelFile& model_file,
                  const xolotl::model::ModelAdapter& adapter, xolotl::model::LoadRequest& lreq, std::string& err);

/// --gpu-plan's "memory" value: the start's dry run on the cards in o.gpus (each read for its free memory here).
std::string memory_plan_json(xolotl::program::CommonOptions& o, const xolotl::model::ModelAdapter& adapter);

/// A model served through its sessions, to its exit code.
int run_session_model(xolotl::program::CommonOptions& o, const xolotl::model::ModelAdapter& adapter);

}  // namespace xolotl::program::generate
