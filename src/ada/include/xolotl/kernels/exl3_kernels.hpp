// include/xolotl/kernels/exl3_kernels.hpp - EXL3 routed experts on the GPU.  The format and the blob layout are in
// include/xolotl/kernels/cpu/exl3_cpu.hpp.
//
// The decode kernels compute  y = (H (inner^T (H (suh * x)))) * svh  per matrix on the tensor cores: the weights are
// the mul1 codebook's fp16 values (the fma ExLlamaV3 computes, exact), and each transformed activation is scaled by a
// power of two per 128-value block and split into two fp16 values, hi + lo, so it keeps about 22 bits.  The products
// are summed in fp32, each block's hi and lo sums apart, then scaled back.  An entry's result does not depend on the
// other entries of the call.
//
// The prompt path's dequantizer writes the matrices in the original basis, W = diag(suh) H inner H diag(svh),
// rounded once to fp16, so nothing downstream of it transforms an activation.
#pragma once

#include "xolotl/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace xolotl::kernels {

/// Types 160 + 2 K (cpu::exl3_supported) at widths that are whole 128-value blocks.
bool exl3_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
/// The layout of an EXL3 expert blob.
NativeExpertLayout exl3_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// Bytes of scratch `exl3_expert_grouped` needs for `cap_entries` entries.
size_t exl3_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff);
/// y = x for `n` floats: a token's activation kept for the grouped call.
void exl3_copy_rows(const float* x, float* y, int64_t n, void* stream);

/// native_expert_grouped's contract with `x` the tokens' float rows (n_embd each): group g's blob at grp_ptr[g],
/// its entries [grp_start[g], grp_start[g+1]) read row ent_tok[e] of x and write row ent_dst[e] of `out`.
/// When `swiglu_limit > 0`, gate is capped at `swiglu_limit` and up is clamped to [-swiglu_limit, swiglu_limit].
void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit = 0.f);

/// One rate bucket of a multi-rate v8 grouped call (`exl3_expert_grouped_v8`): `count` groups whose
/// indices into `grp_ptr`/`grp_start` live at `grp_idx[off .. off + count)`.
struct Exl3RateBucket {
    int type = 0;        ///< EXL3 or PAIR1 matrix type id
    int off = 0;         ///< start offset in device `grp_idx` array
    int count = 0;       ///< number of groups in this bucket
    size_t up_off = 0;   ///< gate->up byte stride (gate/up buckets only; 0 for down)
};

/// Multi-rate v8 grouped dispatch: runs `exl3_in`, `exl3_mid`, and `exl3_out` ONCE across all groups
/// (using per-group `grp_vec_off`), and launches one `exl3_rows` kernel per unique `gu_type` / `d_type` bucket.
void exl3_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const Exl3RateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const Exl3RateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit = 0.f);

/// Per-expert device descriptor for CUDA-graph-compatible v8 PAIR1 grouped dispatch (`exl3_expert_grouped_v8_dev`).
struct Exl3ExpertDesc {
    uint32_t vec_off = 0;    ///< byte offset of [suh/svh] vectors inside expert blob
    uint32_t up_off = 0;     ///< byte offset of up matrix inside expert blob
    uint32_t down_off = 0;   ///< byte offset of down matrix inside expert blob
    uint16_t gu_n = 0;       ///< PAIR1 rate N in 24..64 (even) for gate & up
    uint16_t d_n = 0;        ///< PAIR1 rate N in 24..64 (even) for down
    uint32_t gu_mult = 0, gu_mask0 = 0, gu_mask1 = 0;
    uint32_t d_mult = 0, d_mask0 = 0, d_mask1 = 0;
};

/// Build one `Exl3ExpertDesc` for a PAIR1 (gu_type, d_type) expert at geometry `(n_embd, n_ff)`.
Exl3ExpertDesc exl3_expert_desc_pair1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// The same for a mul1 EXL3 expert: gu_n / d_n are twice its bits, the pair fields stay 0. The rates exl3_gateless_supported takes.
Exl3ExpertDesc exl3_expert_desc_mul1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);

/// Device-planned, CUDA-graph-capturable multi-rate v8 PAIR1 grouped dispatch: reads each active group's
/// descriptor via `expert_descs[ent_expert_ids[ent_dst[grp_start[g]]]]` with no host sync and block-uniform rate dispatch.
/// `mul1`: the layer's experts are mul1 EXL3 (exl3_expert_desc_mul1), else PAIR1; a layer holds one family.
void exl3_expert_grouped_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups = 0,
                                float swiglu_limit = 0.f, bool mul1 = false);

// ---- Gateless experts ([up | down], h = relu(c tanh(u / c))^2), their bitrates mixed inside one layer.

/// Whether the gateless kernels take this up / down type pair (mul1, 1.5 .. 4 and 5, 6 bits) at these widths.
bool exl3_gateless_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
/// The device descriptor of a gateless expert (`L` after native_expert_gateless).
Exl3ExpertDesc exl3_gateless_desc(const NativeExpertLayout& L);
/// Bytes of scratch `exl3_gateless_grouped` needs for `cap_entries` entries.
size_t exl3_gateless_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff);
/// native_expert_grouped's contract for gateless EXL3 experts of any mix of bitrates: `x` the tokens' float rows (n_embd
/// each), `descs` the layer's descriptors [n_expert] on the device, `ent_expert[i]` the expert of output row i (the window's
/// choices). Nothing is read back, so a CUDA graph can capture it.
void exl3_gateless_grouped(int64_t n_embd, int64_t n_ff, float relu2_cap, const Exl3ExpertDesc* descs, const int32_t* ent_expert,
                           const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                           const float* x, void* scratch, float* out, void* stream);
/// The up (or down) matrices of `n` gateless experts in the original basis as MXFP8 blocks, each to its own dst (rows of
/// n_in / 128 blocks of 132 bytes): the prompt path's weights. `descs` and `blobs` are host arrays (blobs of device addresses).
void exl3_gateless_to_mxfp8(const Exl3ExpertDesc* descs, const void* const* blobs, uint8_t* const* dst, int n, int64_t n_embd,
                            int64_t n_ff, bool down, void* stream);

/// One expert blob's gate and up in the original basis as fp16, interleaved as the prompt path reads them: row 2r =
/// gate row r, row 2r+1 = up row r, n_embd values each.
void exl3_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
/// The blob's down matrix in the original basis as fp16: n_embd rows of n_ff.
void exl3_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
/// The same for up to kDqBatch experts in one launch, each expert's result in its own dst: a single expert's 200
/// gate/up tiles leave the machine mostly idle, four experts' 800 fill it.
void exl3_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream);
void exl3_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream);

}  // namespace xolotl::kernels
