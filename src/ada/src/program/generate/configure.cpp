#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "xolotl/log.hpp"
#include "xolotl/model/adapter.hpp"
#include "xolotl/models/builtin.hpp"
#include "xolotl/program/gpu_select.hpp"
#include "xolotl/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace xolotl::program::generate {

namespace cli = xolotl::program::cli;

int run(int argc, char** argv) {
    xolotl::models::register_builtin_models();
    std::unique_ptr<xolotl::program::CommonOptions> options;
    const xolotl::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    xolotl::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<xolotl::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .xolotl file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        xolotl::log::error("xolotl generate", "--model FILE.xolotl is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
