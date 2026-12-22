// src/models/deepseek41/pack.hpp - the DeepSeek-V4.1 .xolotl pack as the loader sees it: geometry, the tensor
// table, the experts layout and the Engram hash constants, all from the pack's meta section.
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/models/deepseek41/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xolotl::models::deepseek41 {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, head_dim = 0, rope_dim = 0, q_lora = 0, window = 0;
    int o_groups = 0, o_lora = 0;
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_shared = 0;
    float weight_scale = 1.0f, rms_eps = 1e-20f, hc_eps = 1e-6f;
    int sinkhorn_iters = 20;
    bool attn_out_fp8 = false;   ///< attention.output_fp8: the 1214 release rounds the attention output to FP8 before wo_a
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    float rope_base = 10000.f, comp_rope_base = 160000.f;
    /// The longest context the model was extended to, and the YaRN extension of the compressed layers' rotation.
    int64_t context_length = 0;
    float yarn_factor = 16.f, yarn_beta_fast = 32.f, yarn_beta_slow = 1.f;
    int yarn_orig_ctx = 65536;
    std::vector<float> clamp_exp, clamp_shexp;   ///< per layer
    std::vector<int> compress_ratio;             ///< per layer
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section; blob_bytes = max blob for v8
    /// v8: per-expert types, relative offsets inside the layer, and exact blob sizes. Empty for uniform layers.
    std::vector<int> expert_gu_type, expert_d_type;
    std::vector<uint64_t> expert_off, expert_bytes;

    bool has_per_expert() const { return !expert_bytes.empty(); }
    int gu_type_of(int e) const { return has_per_expert() ? expert_gu_type[(size_t) e] : gu_type; }
    int d_type_of(int e) const { return has_per_expert() ? expert_d_type[(size_t) e] : d_type; }
    uint64_t blob_size(int e) const { return has_per_expert() ? expert_bytes[(size_t) e] : blob_bytes; }
    uint64_t blob_offset(int e) const {
        return offset + (has_per_expert() ? expert_off[(size_t) e] : (uint64_t) e * blob_bytes);
    }
    uint64_t total_bytes(int n_expert) const {
        if (!has_per_expert()) return blob_bytes * (uint64_t) n_expert;
        uint64_t s = 0;
        for (uint64_t b : expert_bytes) s += b;
        return s;
    }
};

struct EngramInfo {
    bool present = false;
    std::string path;              ///< the part file that holds the table
    uint64_t file_offset = 0;      ///< offset of row 0 in `path`
    uint64_t rows = 0;
    std::string path2;             ///< meta.engram.files: the rows from rows1 on are in a second file ("" = one table)
    uint64_t file_offset2 = 0, rows1 = 0;
    int type = 20;                 ///< ggml row type: IQ4_NL (20), Q5_K (13), Q6_K (14), MXFP4 (39) or MXFP8 (43)
    uint32_t row_bytes = 144;
    int row_values = 256;
    std::vector<int> layers;       ///< model layers with an Engram
    EngramHashParams hash;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;
    core::FileRange experts_range;
    std::string gguf_path;    ///< the part file that holds the `gguf` section and so every tensor of `tensors`
    EngramInfo engram;
    core::FileRange vision;   ///< the vision/mmproj section (empty when the pack carries none)
    core::FileRange dspark;   ///< the dspark/gguf section (empty when the pack carries none)

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a DeepSeek-V4.1 pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace xolotl::models::deepseek41
