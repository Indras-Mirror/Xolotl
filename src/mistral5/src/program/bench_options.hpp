// src/program/bench_options.hpp - the basalt-bench command line: its options and their parser.
#pragma once

#include "bench_common.hpp"

namespace bench_detail {

// ---------------------------------------------------------------------------------------------- options

struct Options {
    std::string engine, model, config, fixtures, format = "md", logs, kld_base, power_label;
    std::vector<std::pair<std::string, std::string>> sets;
    std::vector<std::string> passthrough;
    std::string spec;                    // --spec N: the engine argument of the same name
    std::string gpu, gpu_mode, gpu_share;   // --gpu, --gpu-mode, --gpu-share: the cards (gpu_select.hpp); one after -- wins
    std::vector<std::string> decode;     // -t: conv, struct, prose
    std::vector<long long> depths;       // -p: prefill depths in tokens
    bool sel_decode = false, sel_prefill = false;
    int reps = 1;
    bool kld = false, quality = false, smoke = false, no_windows = false, print_command = false;
    bool community = false, hardware = false;
    std::string submitter;
    std::string community_dir;           // --community-dir: the community folder the run file is written under
    int kld_chunks = 20, kld_t = 3;
    std::string quality_ref;
    int quality_top = 256;
    basalt::program::quality::RoleFilter quality_role = basalt::program::quality::RoleFilter::Assistant;
    int quality_max_context = 5120;
    bool quality_max_context_set = false;
    int quality_boot = 2000;
    bool quality_mod_set = false;
    unsigned long long seed = 0;         // --seed N: the sampling seed of every decode request (0: the engine seeds from the clock)
};

void usage(const std::string& engine);
std::string community_submitter_error(const Options& o, std::string& err);
bool parse_args(int argc, char** argv, Options& o, std::string& err);
bool config_defaults(const Options& o, const std::string& engine, std::vector<std::string>& args, std::string& err);

}  // namespace bench_detail
using namespace bench_detail;
