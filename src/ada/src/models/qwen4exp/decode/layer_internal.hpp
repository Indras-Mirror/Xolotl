// src/models/qwen4exp/decode/layer_internal.hpp - helpers the layer translation units share.
#pragma once

#include "xolotl/core/weights.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/s2_gemv_q8.hpp"
#include "xolotl/models/qwen4exp/kernels/s_gemv.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace xolotl::core {

// The layer files' own helpers: their namespace keeps these names apart from the same names in the engine's other files.
namespace layer_detail {

// set by layer_set_shared_early and layer_set_fused_gr (layer_ops.cpp)
extern bool g_shared_early;
extern bool g_fused_gr;

constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr float RMS_EPS = 1e-6f;
// qwen4exp.attention.layer_norm_rms_epsilon, used for BOTH norms here
/// A Q8_K buffer needs `n` a multiple of 256 and `n/256` blocks of 292 bytes.
inline uint64_t q8k_bytes(int64_t n) { return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK; }
/// The three canonical planes of a quantized tensor, located INSIDE the loaded region.
//
//
// **THE SIZES ARE NOT RE-DERIVED HERE.**  Computing `scales_bytes = n_out * n_groups * sizeof(float)` would assume
/// 4 bytes per scale for every tensor, but tensors holding fp16 scales in the file (all Q2_0 expert tensors, plus
/// Q4_0, Q5_0, Q8_0 and IQ4_NL) would then get a plane TWICE the real one.  The loader widens fp16 scales to f32
/// on the way into the arena and records the resulting plane sizes in the `WeightRef`, so this function reads what
/// was loaded.  The redundancy is deliberate: the sizes come from ONE place (the index, checked against the span by
/// the loader), and this function only checks that they describe the tensor it was given.
//
//
// **THE PLANE KEY IS `offsets`, NOT `mins`.**  A tool that looks for `mins` omits the offset plane of the Q4_K/Q5_K
/// tensors, so the arena is sized without it AND the bytes are never copied.  This function refuses rather than
/// guessing.
struct Planes {    const uint8_t* codes = nullptr;    const float* scales = nullptr;    const float* offset = nullptr;
///< null when the form has none
};
constexpr int TPR = 32;
inline void project_bf16(const float* x, const uint16_t* weights, float* out, int64_t n_in, int64_t n_out, void* stream) {
    xolotl::kernels::bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
}
// ================================ the QSA mixer ================================
using xolotl::kernels::QsaIndexerBuffers;using xolotl::kernels::QsaShapes;
/// The geometry the QSA kernels want, from the one place that defines it.  `ModelGeometry` carries the widths
/// the LAYOUT needs; `QsaShapes` adds `n_rot`, `idx_block` and `idx_top_k`, which are kernel contracts.
inline QsaShapes qsa_shapes(const ModelGeometry& g) {    QsaShapes s = xolotl::kernels::qsa_real_shapes();    s.n_head = g.n_head;    s.n_head_kv = g.n_head_kv;    s.head_dim = g.head_dim;    s.idx_n_head = g.idx_q_heads;    s.idx_dim = g.idx_key_dim; s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;    return s;}
inline uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {    uint8_t* p;    uint64_t used = 0;    template <typename T>    T* take(uint64_t count) {        T* r = (T*) (p + used);        used = align_up16(used + count * sizeof(T));        return r;    }    uint8_t* take_bytes(uint64_t n) {        uint8_t* r = p + used;        used = align_up16(used + n);        return r;    }};
// `TPR` and `gemv_quantized` live in the FIRST anonymous namespace, above, because `gdn_layer` needs the
// dispatch too and the two must not be able to drift.

/// `s_gemv_q8k` takes the canonical-form attributes; a `WeightRef` carries them, and a tensor that is NOT
/// quantized has none.  Returns false and names the tensor rather than building a form out of zeroes - which
/// would decode every code as `0 + bias` and produce a perfectly finite wrong answer.
static inline bool sform_of(const WeightRef& r, xolotl::kernels::SForm& f, const std::string& name, std::string& err) {    if (!r.quantized()) {        err = name + " is not a quantized tensor, so it has no S-form";        return false;    }    f.code_bits = r.code_bits;    f.code_bias = r.code_bias;    f.group_elems = r.group_elems;    f.codebook = r.codebook_iq4nl ? xolotl::kernels::Codebook::Iq4Nl : xolotl::kernels::Codebook::Affine;    f.has_offset = r.has_offset;    f.act_kind = r.act_kind;
// carried, not derived - see the note on `SForm::act_kind`
return true;}
static inline bool plane_ptrs(const WeightRef& r, const std::string& name, Planes& out, std::string& err) {
// S2, S4 AND S8 ALL SPLIT THE SAME WAY.  The plane LOCATION does not depend on the code width - the three sizes come
// from the index and are checked against the tensor below - so the guard is here to catch a tensor that is not
// quantized at all, not to pick a decoder.  WHICH KERNEL reads the planes is the caller's choice and the two differ: an
// S2 tensor's activation contract is Q8_0 (`s2_gemv_q8`) while a K-quant's is Q8_K (`s_gemv_q8k`).
if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";        return false;    }    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {        char buf[320];        std::snprintf(buf, sizeof buf,                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "                      "offsets %llu) - what the loader recorded is not the layout that was loaded",                      name.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,                      (unsigned long long) r.offset_bytes);        err = buf;        return false;    }    if (r.has_offset != (r.offset_bytes != 0)) {        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +              std::to_string(r.offset_bytes) + " B";        return false;    }    const uint8_t* base = (const uint8_t*) r.data;    out.codes = base;    out.scales = (const float*) (base + r.codes_bytes);    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;    return true;}
// The doorbell ring kernel lives in src/kernels/cuda/elementwise.cu; this file is HOST code.
//
// WHICH ACTIVATION A QUANTIZED WEIGHT WANTS is a property of the **TENSOR**, not of its role: the same name is
// quantized per LAYER (attn_qkv: IQ4_XS, Q3_K, Q2_0, Q4_K; attn_gate: Q3_K, IQ4_XS, Q4_K, Q2_0; attn_q: Q3_K,
// IQ4_XS, Q2_0), and the activation contract fixes the rule per TYPE:
//
//     code_bits == 2           ->  Q8_0,  via `quantize_q8_0` + `s2_gemv_q8`
//     anything else quantized  ->  Q8_K,  via `quantize_q8_K` + `s_gemv_q8k_split`
//
// Getting it wrong is worth a percent on the GEMV - a plausible vector, not a broken one.  `s_gemv_q8k`'s own guard
// catches it (`code_bits 2 has no Q8_K contract`).
//
// `x80` and `xq8k` are the two quantized images of the SAME activation; a caller produces both once and this
// picks.  Producing only the one it thinks it needs is how the assumption gets baked in.
static inline bool gemv_quantized(const WeightRef& w, const Planes& p, const xolotl::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream,                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace xolotl::kernels;
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // a caller whose previous native projection quantized the SAME x into the shared scratch, with no native
            // projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                        (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  Every legacy tensor in
// this pack apart from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's, but Q5_0 and Q5_K are both 8-bit
// with bias -16 and differ only in `has_offset`, and IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index.
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}

// A QSA projection in either engine form: native GGUF blocks through `gemv_quantized`, or a resident BF16
// matrix through the BF16 GEMV the indexer and router already use.  A BF16 tensor has no S-form or planes, so
// the quantized path cannot be built for it.
inline bool project_qsa(const WeightRef& w, const std::string& name, const float* x_f32, const uint8_t* x80,
                        const uint8_t* xq8k, float* y, int64_t n_in, int64_t n_out, void* stream, std::string& err,
                        bool x_q8_1_ready = false) {
    if (w.native_data == nullptr && w.kind == WeightKind::Bf16InF32) {
        if (x_f32 == nullptr || !w.data || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": BF16 projection requires matching FP32 input";
            return false;
        }
        try {
            project_bf16(x_f32, (const uint16_t*) w.data, y, n_in, n_out, stream);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    xolotl::kernels::SForm f;
    Planes p;
    if (!sform_of(w, f, name, err)) return false;
    if (!plane_ptrs(w, name, p, err)) return false;
    return gemv_quantized(w, p, f, x80, xq8k, y, n_in, n_out, name, stream, err, x_f32, x_q8_1_ready);
}

// the per-stage timer's events (layer_run.cpp has its switch and its report)
constexpr int STAGE_SLOTS = 20;

struct StageTimer {
    bool on = false;
    cudaEvent_t a[64][STAGE_SLOTS] = {};
    cudaEvent_t b[64][STAGE_SLOTS] = {};
    const char* names[STAGE_SLOTS] = {};
    int nslots = 0;
};
extern StageTimer g_st;

static inline void st_begin(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) cudaEventRecord(g_st.a[layer][slot], (cudaStream_t) stream);
}

static inline void st_end(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) cudaEventRecord(g_st.b[layer][slot], (cudaStream_t) stream);
}

}  // namespace layer_detail
using namespace layer_detail;

}  // namespace xolotl::core
