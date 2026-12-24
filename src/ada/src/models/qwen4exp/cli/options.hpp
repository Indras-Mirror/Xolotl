#pragma once

#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/program/options.hpp"
#include <optional>
#include <string>
#include <vector>

namespace xolotl::core { struct Json; }
namespace xolotl::models::qwen4exp { struct Options; }
namespace xolotl::kernels { struct RopeScaling; struct SamplerParams; }

namespace xolotl::models::qwen4exp::cli {

// The name of the engine's expert profile for a model (data/profiles/<key>.prof): "<architecture>-<block_count>x
// <expert_count>" from meta.gguf_kv; empty when the metadata does not say.
std::string profile_key(const xolotl::core::Json& meta);

// The file names under data/profiles the engine ships for the pack `key` names; empty for any other pack.
std::vector<std::string> shipped_profiles(const std::string& key);

// Resolve defaults after the model's sections and GPU roles are known.
std::optional<int> resolve_model_options(Options& o, bool multi_gpu);

// Supply the server's seed prompt and check the token input, PLE options and KV format.
std::optional<int> prepare_input_options(Options& o);

// The planner probes alternative formats without logging a CLI error for each one.
const char* kv_streaming_error(const std::string& kv, int64_t resident);
std::optional<int> validate_kv_streaming(const Options& o);

// The verifier width when prompt lookup gives the MTP its own cap.
std::optional<int> lookup_window(const CommonOptions& o);

// Normalize the draft window options; returns whether serving uses one-token windows.
bool normalize_speculation_options(Options& o);

// Check CLI ranges and conflicts before allocating weights; seed the RoPE type for model resolution.
std::optional<int> validate_generation_options(const Options& o, bool multi_gpu);
xolotl::kernels::SamplerParams sampling_options(const Options& o);

}  // namespace xolotl::models::qwen4exp::cli
