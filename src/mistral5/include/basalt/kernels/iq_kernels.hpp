// include/basalt/kernels/iq_kernels.hpp - the i-quant formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ2_XS / IQ3_XXS model files, and Q4_K / Q5_K / Q5_1 / Q8_0 for Unsloth's
// UD-Q4_K_XL (gate/up Q4_K or Q5_K, down Q5_1 or Q8_0, a Q8_0 embedding).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, see THIRD_PARTY_LICENSES), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

namespace cpu {
struct NativeFmt;
}

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// The token-embedding types iq_embed_rows and iq_dequant_f32 read: the i-quants above and BF16 (30).
bool embed_type_supported(int ggml_type) noexcept;
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);
/// quantize_q8_1_rows that also copies `n_words` 32-bit words from `src` to `dst` in the same launch.  Every pointer
/// may be mapped host memory: the card's SMs read it, so a copy queued on the card's copy engines does not delay it.
void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32.  `scale` (device, NVFP4 only): the
/// matrix's FP32 scale, applied in fp32 before the fp16 rounding.
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream,
                    const float* scale = nullptr);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).  `hot` (optional): a device copy of the
/// table's first `n_hot` rows, read instead of the table for those ids (the same bytes).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream, const void* hot = nullptr, int64_t n_hot = 0);
/// One expert's gate and up matrices (n_ff rows of n_embd each) into the interleaved fp16 layout the prompt path
/// uses: row 2r = gate row r, row 2r+1 = up row r.  `scale` (device, NVFP4 only): {s_gate, s_up}, as iq_dequant_f16.
/// `up_type`: the up rows' type (-1: ggml_type).
void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* scale = nullptr, int up_type = -1);

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.  Up rows usually have the
/// gate's type; a layer that mixes two (up_type != gu_type) runs the gate rows on gu_type's code and the up rows on
/// up_type's.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int up_type = -1;                   // the up rows' type (gu_type when they agree)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per gate row and per down row (an MXFP8 down row whose n_ff is not whole
                                        // 128-value blocks is padded with zero columns to them; GELU gate only)
    size_t up_row = 0;                  // bytes per up row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob (NVFP4: with its 16-byte FP32 scale tail)
    float swiglu_limit = 0.0f;          // > 0: native_expert_grouped limits the SwiGLU (gate capped, up clamped to +-limit)
    /// > 0: the softcapped SwiGLU instead, h = gate_softcap tanh(g / gate_softcap) sigmoid(g) up_softcap tanh(u / up_softcap)
    /// (the sigmoid sees the raw gate; the caps bound its linear factor and up). Both set together.
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    /// The gated activation is GELU in its tanh form, h = gelu_tanh(g) up, instead of SiLU (not with the limit or the caps).
    bool gelu = false;
    /// > 0: no gate rows (native_expert_gateless): the blob is [up rows | down rows] and h = relu(c tanh(u / c))^2 with
    /// c = relu2_cap (not with the other activations).
    float relu2_cap = 0.0f;
};
/// `L` (from native_expert_layout) as a gateless expert: n_ff up rows at the blob's start, then the down rows; h =
/// relu(cap tanh(u / cap))^2.
void native_expert_gateless(NativeExpertLayout& L, float cap);
/// `swiglu_limit` rides in the layout, so every caller of `native_expert_grouped` (the VRAM cache,
/// the peer card, the remote tier) applies it without a signature change.
/// `up_type`: the up rows' type (-1: gu_type).
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.0f,
                                        int up_type = -1);
/// Whether `native_expert_grouped` has kernels for this gate/up and down type pair at these dimensions, and the
/// prompt path's dequantizer takes both (checked for every layer at startup, before anything is allocated).  A layer
/// whose up type differs (`up_type`, -1: the same) is covered only for the mixes the kernels are built for.
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;

/// A blob's stride on the card: `blob` bytes rounded up to whole blocks of its `type` (Q8_0, NVFP4, MXFP8) and 16 bytes,
/// so a kernel reads each expert's blocks in place.
uint64_t native_expert_stride(int type, uint64_t blob);

/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries.
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);
/// The same for a layer's layout (the EXL3 types need more than the q8_1 formats).
size_t native_expert_scratch_bytes(const NativeExpertLayout& L, int64_t cap_entries);
/// Bytes of one token's activation as `native_expert_grouped` reads it for this layer: q8_1 blocks, or the token's
/// floats for the EXL3 types (`f.gu_act == cpu::kNativeActF32`), which transform them per expert.
size_t native_expert_act_bytes(const cpu::NativeFmt& f);
/// `rows` tokens' activations (n_embd floats each) in that form: quantize_q8_1_rows, or a copy of the floats.
void native_expert_act_rows(const cpu::NativeFmt& f, const float* x, int64_t rows, void* y, void* stream);

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token in x_q8_1)
/// and write row ent_dst[e] of `out` (n_embd floats).  Counts are read on the device.  For the EXL3 types
/// (exl3_kernels.hpp) x_q8_1 is the tokens' float rows instead (native_expert_act_rows writes either).
/// `grid_groups` (1 .. cap_groups; 0 = cap_groups) groups run side by side, a block row each striding over the rest:
/// a call that usually has few groups or none (the verify window's PCIe share) launches less for the ones it does
/// not have.  The results do not depend on it.
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0);
/// native_expert_grouped with the SwiGLU limited: gate capped above at `swiglu_limit`, up clamped to
/// [-swiglu_limit, swiglu_limit] before the product.  Everything else is the same launches.
void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups = 0);
/// A dense gated MLP with the limited SwiGLU (a shared expert): `blob` (device) is [gate rows | up rows | down rows] as a
/// native expert's, `n_tok` (<= cap_tok) q8_1 rows go through it, row t of `out` (n_embd floats) is token t's output.
/// `scratch`: gated_mlp_scratch_bytes(cap_tok, n_ff), caller-owned (nothing is allocated, so it can be captured).
size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff);
void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream);
/// true: `native_expert_grouped`'s launches before the group stride (GROUPED_V1=1 at startup) - a block row
/// per possible group, SwiGLU and the q8_1 quantization as two kernels over all cap_entries, and gate/up on the dp4a
/// kernels even with GU_MMA=1.  Bitwise the same results (native_grouped_parity checks it); kept for A/B
/// timing.  Set before graph capture; captured graphs keep theirs.
void native_grouped_set_v1(bool v1);
/// What those switches say now, for kernels built on this file's device code elsewhere.
int native_grouped_gu2();
bool native_grouped_v1();
int native_expert_phase();
/// GU_MMA=2: this thread's next grouped calls take the tensor-core gate/up (where it applies) when on
void native_grouped_set_mma_hint(bool on);
/// DEC_GU2: 1 the grid formats' gate/up rows on native_gu2_kernel, 2 also the SwiGLU pass inside the down
/// kernel (bitwise the same; not with v1).  Set before graph capture.
void native_grouped_set_gu2(int mode);
/// This thread's grouped calls launch SwiGLU/down plain (no programmatic dependents) while off; the bits are the
/// same. The peer stream turns it off: there, a dependent launch never completes while the main graph runs.
bool native_grouped_set_dependents(bool on);   // returns the previous value, for save/restore

/// The bench only: the kernel layout (EXP_MODE values; -1 = the environment's) and the phase
/// (0 all, 1 gate/up + SwiGLU + quantize, 2 down).
void native_expert_set_mode(int mode, int phase);
/// `iq_mmvq` and `native_expert_grouped` decode each weight part once and apply it to every column / entry;
/// true selects the older kernels that decode it again per column (OLD_IQ_MMVQ=1 at startup).  Both give
/// bitwise the same results.  Set before graph capture; captured graphs keep the kernels they captured.
void iq_set_old_kernels(bool old);
bool iq_old_kernels();
/// MMVQ_MMA=1 (read at startup; the setter overrides it, for tests): `iq_mmvq`'s IQ3_S calls of 2..8 columns
/// with n_in % 512 == 0 run on int8 tensor cores where the device has them (int8 MMA), never with the old kernels;
/// bitwise the same results.  Set before graph capture; captured graphs keep the kernels they captured.
void iq_set_mmvq_mma(bool on);
bool iq_mmvq_mma();
/// Whether the current device runs the tensor-core kernel.
bool iq_mmvq_mma_available();
/// Tensor-core launches so far in this process (tests: proof that the path ran).
long iq_mmvq_mma_launches();

}  // namespace basalt::kernels
