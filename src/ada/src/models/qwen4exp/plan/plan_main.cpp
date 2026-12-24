// src/models/qwen4exp/plan/plan_main.cpp - the `xolotl-plan` CLI: print the memory plan, or say why it does not close.
//
// The engine must adapt to the GPU it is running on, so the plan is computed from measured free VRAM and the
// requested context rather than configured by hand.  This tool is that computation on its own, which is what
// makes it testable without a GPU.
#include "xolotl/models/qwen4exp/plan/plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "xolotl/log.hpp"

int main(int argc, char** argv) {
    uint64_t ctx = 20480;
    uint64_t free_vram = 12ull * 1000 * 1000 * 1000; // a small card; overridden by --vram
    uint64_t pool_override = 0;
    bool pool_given = false;
    xolotl::plan::Costs costs;
    bool state_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](uint64_t& out) {
            if (i + 1 >= argc) {
                xolotl::log::error("xolotl", "%s needs a value", a.c_str());
                std::exit(2);
            }
            out = std::strtoull(argv[++i], nullptr, 10);
        };
        if (a == "--max-context")
            next(ctx);
        else if (a == "--vram")
            next(free_vram);
        else if (a == "--dense")
            next(costs.dense_bytes);
        else if (a == "--embd")
            next(costs.embd_bytes);
        else if (a == "--workspace")
            next(costs.workspace_bytes);
        else if (a == "--state") {
            next(costs.state_bytes);
            state_given = true;
        } else if (a == "--pool") {
            next(pool_override);
            pool_given = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: xolotl-plan [--max-context N] [--vram BYTES] [--dense B] [--embd B]\n"
                        "                   [--workspace B] [--state B] [--pool B]\n"
                        "  --state defaults to the geometry's own GDN recurrence + conv history, NOT to 0:\n"
                        "  a planner fed zero would silently plan without 117.7 MB (85 expert slots) of\n"
                        "  non-evictable state.\n");
            return 0;
        } else {
            xolotl::log::error("xolotl", "unknown argument: %s", a.c_str());
            return 2;
        }
    }
    // DEFAULT THE STATE FROM THE GEOMETRY.  A `--state` that defaults to 0 and is never passed is not a
    // default, it is an omission - and this one was worth 85 cache slots of overcommit.
    if (!state_given) costs.state_bytes = xolotl::plan::state_bytes(xolotl::plan::Geometry{});
    // make_plan() deducts fixed costs (dense, embd, mtp, workspace, state) from the budget once; `--pool` sets the
    // budget directly (reproducing the standard-tier numbers), and insufficient VRAM throws DoesNotClose instead of
    // silently substituting vram_pool_bytes().
    const uint64_t budget = pool_given ? pool_override : free_vram;
    try {
        const xolotl::plan::Plan p = xolotl::plan::make_plan(ctx, xolotl::plan::Geometry{}, costs, budget);
        std::printf("%s", xolotl::plan::to_string(p).c_str());
        return 0;
    } catch (const xolotl::plan::DoesNotClose& e) {
        xolotl::log::error("xolotl-plan", "%s", e.what());
        return 1;
    }
}
