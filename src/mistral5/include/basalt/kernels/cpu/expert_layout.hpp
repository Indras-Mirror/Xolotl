// include/basalt/kernels/cpu/expert_layout.hpp - where each routed expert lives in the model's `experts` section.
//
// The experts keep their raw GGUF slices, so the blob size and the formats change from layer to layer; the
// `experts.layout` section says how.  Everything that touches an expert blob - the arena, the VRAM tier, the prompt
// path, the CPU pool, the GPU window - asks this table.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

struct ExpertLayout {
    bool native = false;
    int64_t n_layers = 0, n_expert = 0;
    std::vector<NativeFmt> fmt;           ///< per layer
    std::vector<uint64_t> offset, bytes;  ///< per layer: where its blobs start, the slot's bytes (the widest blob)
    int version = 0;                      ///< the layout header's version (0 = none given)
    uint64_t max_blob = 0;
    uint64_t total = 0;                   ///< the experts section's size
    /// v8: per-expert types and sizes, [layer][expert].  A uniform layer's vectors are empty, so every existing
    /// model keeps the slot-stride path with no extra storage.  `expert_off` is relative to the layer's `offset`.
    std::vector<std::vector<uint64_t>> expert_off, expert_bytes;
    std::vector<std::vector<int>> expert_gu_type, expert_d_type, expert_up_type;

    uint64_t blob_bytes(int64_t layer) const { return bytes[(size_t) layer]; }
    uint64_t layer_offset(int64_t layer) const {
        return offset[(size_t) layer];
    }
    /// Whether the layer's experts have types and sizes of their own (v8).
    bool has_per_expert(int64_t layer) const {
        const size_t i = (size_t) layer;
        return i < expert_bytes.size() && !expert_bytes[i].empty();
    }
    uint64_t blob_offset(int64_t layer, int64_t expert) const {
        if (has_per_expert(layer)) return layer_offset(layer) + expert_off[(size_t) layer][(size_t) expert];
        return layer_offset(layer) + (uint64_t) expert * blob_bytes(layer);
    }
    uint64_t blob_size(int64_t layer, int64_t expert) const {
        if (has_per_expert(layer)) return expert_bytes[(size_t) layer][(size_t) expert];
        return blob_bytes(layer);
    }
    int gu_type(int64_t layer, int64_t expert) const {
        if (has_per_expert(layer)) return expert_gu_type[(size_t) layer][(size_t) expert];
        return fmt[(size_t) layer].gu_type;
    }
    int d_type(int64_t layer, int64_t expert) const {
        if (has_per_expert(layer)) return expert_d_type[(size_t) layer][(size_t) expert];
        return fmt[(size_t) layer].d_type;
    }
    int up_type(int64_t layer, int64_t expert) const {
        if (has_per_expert(layer)) return expert_up_type[(size_t) layer][(size_t) expert];
        return fmt[(size_t) layer].up_type;
    }
    /// The layer's exact bytes: the sum of its per-expert sizes, or the slot size times the expert count.
    uint64_t layer_total_bytes(int64_t layer) const {
        if (has_per_expert(layer)) {
            uint64_t n = 0;
            for (uint64_t b : expert_bytes[(size_t) layer]) n += b;
            return n;
        }
        return blob_bytes(layer) * (uint64_t) n_expert;
    }
};

/// Whether this CPU (and its OS) runs the AVX-512 kernels (F, BW, VL, VNNI, VBMI, and BMI2).  Probed in a
/// file compiled without AVX-512, so asking is safe everywhere.
bool cpu_avx512_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and the ggml dot products).
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI instructions (`vpdpwssd`, `vpdpbusd`) and BMI2.
bool cpu_avxvnni_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI-INT8 instructions (`vpdpbssd`).
bool cpu_avxvnni_int8_ok();
/// Whether this CPU (and its OS) runs AVX (Sandy Bridge and newer): the AVX1 router dot (kq_avx1.cpp).
bool cpu_avx1_ok();
/// The cap on the probes above (3 = no cap, 2 = AVX2, 1 = AVX, 0 = SSE4.2); always 3.
int cpu_isa_cap();
/// Whether this CPU runs the Arm64 kernels: NEON with the Armv8.2 dot product. False on x86-64.
bool cpu_neon_ok();
/// Whether this CPU runs the engine's CPU expert kernels at all: AVX2 on x86-64, the NEON dot product on Arm64.
inline bool cpu_kernels_ok() { return cpu_avx2_ok() || cpu_neon_ok(); }
/// Whether a layer of this ggml type runs on the engine's own Q2_0 kernels (AVX2 / AVX-512 / NEON).
inline bool q2_native_kernels(int type) { return type == 42 && cpu_kernels_ok(); }
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();
/// Q2_0 GGUF rows / activation quantizer on the kernels this CPU has.
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);

/// The process-wide layout (empty until `expert_layout_load_text` succeeds).
const ExpertLayout& expert_layout();
/// Loads the layout from its text (the model's `experts.layout` section: "# experts vN: ..." then one line per layer,
/// `layer gu_type d_type offset blob_bytes`, from v7 then `up_type`; further columns are ignored).  A newer version is
/// refused.
///
/// v8 adds per-expert types and sizes.  A layer line is `layer gu_type d_type offset max_blob_bytes up_type`; the
/// expert lines that follow it are `e layer expert gu_type d_type up_type blob_bytes`, one per expert, in any order
/// inside `0..n_expert-1`.  A layer without `e` lines is uniform (every expert `max_blob_bytes`, the v7 path).  The
/// offsets are the running sum of the blob sizes from the layer's `offset`, and `total` is their exact sum.
/// `n_embd` / `n_ff` / `swiglu_limit`: the model's expert geometry.
bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err,
                             int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.f);
/// The layout of a model with no routed experts (a dense model): `n_layers` layers, no expert, every blob 0 bytes, nothing native.
void expert_layout_none(int64_t n_layers);
/// The newest layout version this engine reads.
inline constexpr int kExpertLayoutVersion = 8;   // v6: NVFP4 scale tail; v7: up_type column; v8: per-expert types/sizes

}  // namespace basalt::kernels::cpu
