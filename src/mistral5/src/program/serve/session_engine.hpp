// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "xolotl/model/adapter.hpp"

namespace xolotl::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, xolotl::core::ModelFile& file, const xolotl::model::ModelAdapter& adapter,
                xolotl::model::Started& started);

}  // namespace xolotl::program::serve
