#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::core {
class LoadPlan;
class ModelFile;

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (xolotl::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    /// The head's form, from the pack's headers alone (plan_form): what `load` uploads and what the buffers sized around
    /// the head read of it (the verify window's arena, the drafters' bound heads).
    struct Form {
        uint64_t weight_bytes = 0;   ///< the rows `load` uploads (an int8 head's bit planes with their scales)
        uint64_t vproxy_bytes = 0;   ///< a Q6_K head's 2-bit copy for the verify window's two-stage head (0: none)
        int64_t n_out = 0;           ///< vocabulary rows
        int type = -1;               ///< output.weight's GGUF type; -1 for the int8 head
        bool i8 = false;             ///< the pack's int8 head (head_i8): held as bit planes, read by its own kernels
        bool planes = false;         ///< a Q8_0 head finish() rewrites into bit planes
        uint64_t bytes() const { return weight_bytes + vproxy_bytes; }
        uint64_t row_bytes() const { return n_out > 0 ? weight_bytes / (uint64_t) n_out : 0; }
        /// Whether the verify window's two-stage head reads this head (a Q8_0 head in bit planes, or the int8 head).
        bool screened() const { return planes || i8; }
    };
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    /// Allocates the head and queues its rows' read in `reads` (the caller's pass places them): the pack's head_i8
    /// section (int8 rows rounded once from the BF16 head, the head's only form: weights() stays null; finish() holds
    /// them as bit planes) when it has one, else output.weight's GGUF blocks.
    bool load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads,
              std::string& err);
    /// Once the rows have landed: the forms some kernels read are made from them (an int8 or Q8_0 head's bit planes, a
    /// Q6_K head's 2-bit copy).
    bool finish(std::string& err);
    /// The head `load` makes, from the headers only.
    static bool plan_form(const std::vector<std::string>& shards, const ModelFile& mf, Form& out, std::string& err);
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr || i8p_ != nullptr; }
    /// The GGUF blocks, for the verify window's multi-column head (null for an int8 head).
    const void* weights() const { return weights_; }
    int type() const { return type_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// A Q6_K head's 2-bit copy for the verify window's two-stage head (q6k_vhead); null for other types or when it
    /// did not fit.
    const void* vproxy() const { return vproxy_; }
    /// A Q8_0 head held as bit planes (q80_vhead.hpp): weights() is in that layout for every reader.
    bool planes() const { return planes_; }
    /// finish() rewrites this head into bit planes: what sizing before finish counts with.
    bool planes_planned() const;
    /// The pack's row-scaled int8 head (W8A8) held as bit planes (kernels/i8p.cuh: the int8 rows rewritten in place by
    /// finish(), then the FP32 row scales), which every kernel of this head reads (i8p_head.hpp, head_topk.hpp); null
    /// without the pack's head_i8 section.
    const void* i8p() const { return i8p_; }
    /// Whether the verify window's two-stage head reads this head (a Q8_0 head in bit planes, or the int8 head).
    bool screened() const { return planes_planned() || i8p_ != nullptr; }
    /// The form this head loaded in (plan_form's, unless its 2-bit copy did not fit).
    Form form() const;

private:
    bool load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err);
    void* weights_ = nullptr;
    void* vproxy_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    bool planes_ = false;
    void* i8p_ = nullptr;
};

/// `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token.  The rows of the lowest ids (the byte-level BPE gives the most frequent tokens the
/// lowest ids) also have a VRAM copy, `kHotRows` of them, which the gathers read instead: it is allocated before the
/// expert cache is sized, so it comes out of that cache.  `embed_row`, the verify window and the MTP drafter use it
/// instead of the canonical table when it is set (`set_native_embed`).
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    /// The table in pinned host memory (or VRAM) and its hot rows' copy, read in the caller's pass (`reads`).
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// Rows with a VRAM copy (0: none), and its bytes.
    int64_t hot_rows() const { return n_hot_; }
    uint64_t hot_bytes() const { return (uint64_t) n_hot_ * row_; }
    static constexpr int64_t kHotRows = 8192;

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    void* hot_ = nullptr;
    int hot_device_ = -1;   ///< the device that holds hot_; the other devices read every row from the mapped table
    int64_t n_hot_ = 0;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace xolotl::core
