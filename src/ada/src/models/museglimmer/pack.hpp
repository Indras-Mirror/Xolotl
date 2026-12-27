// src/models/museglimmer/pack.hpp - the Muse Glimmer .xolotl pack as the loader sees it: geometry from the meta's gguf_kv
// and the tensor table (tools/convert/checkpoint_museglimmer.py writes it).
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/models/museglimmer/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer {

/// The DFlash 2 drafter's shape (meta.gguf_kv museglimmer.dflash.*, checkpoint_museglimmer_drafter.py); layers 0: the pack
/// has none.
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0, n_head = 0, n_kv = 0, hd = 0, n_ff = 0, window = 0;
    int conv_kernel = 0, conv_group = 0, rank = 0, top_k = 0;
    float eps = 1e-5f, rope_base = 0.f;
    std::vector<int> targets;   ///< the target layers whose outputs it reads, in its fc's order
};

struct Geometry {
    bool native = false;   // native GGUF blocks with folded norms and separate attention projections
    bool exl3 = false;     // a native pack whose projections are mostly EXL3 records (exl3_mat.hpp)
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, hd = 0, window = 0;
    float rms_eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.f, rope_base = 5e5f, out_mult = 1.f, softcap = 0.f;
    int image_token = -1;
    int64_t context_length = 0;
    bool hierarchical = false;   // opt-in --kv zha on global layers
    std::vector<bool> swa;                        ///< per layer: a sliding-window layer (else global, no rotary positions)
    DraftGeometry draft;                          ///< the pack's drafter (draft.layers 0: none)

    /// Layer l's attention shape: a window layer rotates every pair, a global layer none.
    LayerShape shape(int l) const {
        LayerShape s;
        const bool w = swa[(size_t) l];
        s.n_head = n_head;
        s.n_kv = n_kv;
        s.hd = hd;
        s.rot = w ? hd / 2 : 0;
        s.window = w ? window : 0;
        return s;
    }
    /// The vocabulary's rows as the NVFP4 embedding and head hold them (whole 128-row tiles).
    int64_t vocab_rows() const { return native ? n_vocab : ((int64_t) n_vocab + 127) / 128 * 128; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a Muse Glimmer pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace xolotl::models::museglimmer
