// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/model/live.hpp"

namespace xolotl::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code. `live`: a conversation in sound and pictures beside the requests, on `live_session`.
int run_session(CommonOptions& o, xolotl::core::ModelFile& file, const xolotl::model::ModelAdapter& adapter,
                xolotl::model::Started& started, xolotl::model::Live* live = nullptr, xolotl::model::ModelSession* live_session = nullptr);

}  // namespace xolotl::program::serve
