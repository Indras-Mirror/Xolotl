// src/program/bench_phases.hpp - the phases basalt-bench runs after its setup.
#pragma once

#include "bench_nvml.hpp"
#include "bench_options.hpp"

namespace bench_detail {

std::optional<int> bench_performance(const Options& o, const std::string& work, const std::string& engine_bin,
                                     std::vector<std::string>& perf_args, const std::vector<std::vector<int64_t>>& decode_ids,
                                     const std::vector<std::vector<int64_t>>& prefill_parts, Cleanup& cleanup, std::string& err,
                                     std::string& lossy, std::map<std::string, std::string>& info, std::string& peer_line,
                                     std::vector<Result>& results, std::string& engine_args_text, const Nvml& nvml,
                                     const std::vector<Nvml::Snap>& gpus_start, bool do_perf);
void bench_quality(const Options& o, const std::string& work, const std::string& engine_bin,
                   const std::vector<std::string>& base_args, bool user_max_context, std::string& lossy,
                   std::map<std::string, std::string>& info, basalt::program::quality::Summary& quality, bool do_quality);
void bench_kld(const Options& o, const std::string& work, const std::string& engine_bin, const std::vector<std::string>& args,
               const std::vector<std::string>& kld_flags, std::string& lossy, std::map<std::string, std::string>& info,
               KldGate& kld, bool do_kld);
int bench_report(const Options& o, const std::vector<std::string>& args, std::map<std::string, std::string>& info,
                 const Nvml& nvml, const std::vector<Nvml::Snap>& gpus_start, const std::vector<Result>& results,
                 const std::string& peer_line, const std::string& engine_args_text, const std::string& lossy,
                 const std::vector<std::string>& perf_args, const std::string& community_model, const Hardware& hw,
                 const basalt::program::quality::Summary& quality, const KldGate& kld, bool do_perf, bool do_quality,
                 bool do_kld);

}  // namespace bench_detail
