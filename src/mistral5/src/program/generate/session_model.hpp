#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

namespace basalt::program::generate {

/// The request a session model's start is handed for the flags `o` (its paths are o.native_shards): false with `err`
/// when a profile the engine ships for this pack is missing.
bool load_request(const basalt::program::CommonOptions& o, const basalt::core::ModelFile& model_file,
                  const basalt::model::ModelAdapter& adapter, basalt::model::LoadRequest& lreq, std::string& err);

/// --gpu-plan's "memory" value: the start's dry run on the cards in o.gpus (each read for its free memory here).
std::string memory_plan_json(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& adapter);

/// A model served through its sessions, to its exit code.
int run_session_model(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& adapter);

}  // namespace basalt::program::generate
