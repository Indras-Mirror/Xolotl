// include/basalt/program/model_registry.hpp - the one table that names every supported model and says what a pack holds.
//
// A pack is identified from what every pack carries: its architecture and the shape in its GGUF metadata (layers, width,
// routed experts), and its quant from the tensor formats it stores (the routed experts' format from experts.layout, else
// the dense weights'). The UD packs quantize their blocks by difficulty, so their experts hold several types and no one
// type names them: such a pack takes its quant from the UD tag in its name ("Model UD-IQ2_XS" is IQ2_XS),
// the tag the converter read off the source GGUF's file name, and a mix with no tag and no majority type is "Unknown".
// A plain pack's quant is its one expert type. The name is read for that UD tag and nothing else. A pack that matches
// no entry is "Unknown".
//
// The table of models is not here: it is src/models/registry_table.cpp, one list of every supported model, registered at
// startup with register_model_shapes (basalt::models::register_builtin_models does it). This file matches a pack against
// the registered shapes and reads the quant from the tensors.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::program {

/// What a community benchmark row records about a pack, and the cache format that model's row runs with.
struct PackIdentity {
    bool known = false;
    std::string model;          ///< the model's name as the rows write it; kUnknownLabel when no entry matches
    std::string quant;          ///< the weight format as written (NVFP4, Q8_0, MXFP4, FP8, IQ3_S, EXL3-2.5); kUnknownLabel without one
    std::string community_kv;   ///< the KV cache format a community row passes when the model takes no int8; empty: int8
};

inline const char* const kUnknownLabel = "Unknown";

/// The shape that names one model: its architecture, the key prefix of its `gguf_kv`, and layers, width and routed experts
/// (kAnyShape: not checked; 0: the key must be absent).
inline constexpr int64_t kAnyShape = -1;
struct ModelShape {
    const char* model;          ///< the model's name as the rows write it
    const char* arch;           ///< general.architecture
    const char* prefix;         ///< the architecture's key prefix in gguf_kv
    int64_t layers, width, experts;
    const char* community_kv;   ///< the KV format a community row passes when the model takes no int8; empty: int8
    const char* alt_arch;       ///< a second general.architecture the same pack family carries, or nullptr
};

/// Sets the models the registry knows (the array must outlive the program); a second call replaces the first.
void register_model_shapes(const ModelShape* shapes, size_t count);

/// The registered shapes, in table order.
const ModelShape* model_shapes(size_t& count);

/// The identity of the pack with this `meta` section and `experts.layout` text (empty without that section).
PackIdentity identify_pack_meta(const core::Json& meta, const std::string& experts_layout);

/// The identity of an opened pack whose meta is loaded.
PackIdentity identify_pack(const core::ModelFile& file);

}  // namespace basalt::program
