// src/models/mistral5/pack.hpp - the Mistral 5 .xolotl pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_mistral5.py writes it).
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xolotl::models::mistral5 {

/// A sublayer's mixer, by the pattern's letter: M a DeltaProduct, * a sparse attention, - a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One block of the forward: a mixer (with its shortcut MoE when the pattern follows it with E) or a dense MLP. `layer` is
/// the sublayer index the pack names its tensors by (blk.<layer>.*).
struct Block {
    int layer = 0;
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = 10, img_break = 12, img_end = 13;

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
    int trunk = -1;                  ///< the trunk overlay that holds it (open_trunk), `offset` in that file; -1: the pack
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section; the widest blob
    kernels::NativeExpertLayout layout;
    /// A layer that mixes MXFP4 and EXL3 experts (experts.layout v8): each expert's types, place and layout; empty when every
    /// expert is `layout`.
    std::vector<int> gu_types, d_types;
    std::vector<uint64_t> offsets, bytes;
    std::vector<kernels::NativeExpertLayout> layouts;
    bool mixed() const { return !layouts.empty(); }
    const kernels::NativeExpertLayout& at(int e) const { return mixed() ? layouts[(size_t) e] : layout; }
    uint64_t offset_of(int e) const { return offset + (mixed() ? offsets[(size_t) e] : (uint64_t) e * blob_bytes); }
    uint64_t bytes_of(int e) const { return mixed() ? bytes[(size_t) e] : blob_bytes; }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// The blocks of a layer pattern (M, *, - and E letters); false with `err` on a letter or order this engine does not run.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// Points the pack's matrices that the trunk overlay at `path` holds at that file (TensorRef::trunk = `index`): a fine-tune's or a LoRA's
/// trunk in the pack's own formats (tools/convert/mistral5_trunk.py). A later overlay wins over an earlier one. False with `err` when it
/// was made for another release, or a matrix is not one of the pack's with the same type and shape. `n` counts the matrices.
bool open_trunk(const std::string& path, int index, Pack& p, int& n, std::string& err);

}  // namespace xolotl::models::mistral5
