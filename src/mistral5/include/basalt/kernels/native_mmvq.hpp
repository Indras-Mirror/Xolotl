#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
//. Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// MMVQ_MMA=1 (read at startup; the setter overrides it, for tests): ncols > 1 IQ4_XS calls in exact mode
// run on int8 tensor cores where the device has them (int8 MMA), every column still bitwise equal to a
// single-column call. Set before graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_mma(bool on);
bool native_mmvq_mma();
// Whether the current device runs the tensor-core kernel.
bool native_mmvq_mma_available();
// Tensor-core launches so far in this process (tests: proof that the path ran).
long native_mmvq_mma_launches();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

// Up to three row ranges of one Q8_0 matrix in one launch, each with its own input and output: segment i is rows
// [row0[i], row0[i] + n_out[i]) of `weights` times x[i] (ncols columns), written to y[i] as native_q8_0_mmvq(that range,
// x[i], y[i], n_in, n_out[i], ncols) writes it, the same bits. Shapes whose own calls would take different kernels run
// as those calls.
struct Q80Segments {
    int n = 0;
    int row0[3] = {};
    int n_out[3] = {};
    const void* x[3] = {};
    float* y[3] = {};
};
void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream);

// Q8_0 block-diagonal rows: n_heads matrices of n_out rows one after another in `weights` (head h's at h * n_out rows of
// n_in values), each multiplied by its own activation row (head h's at x_q8_1 + h * n_in / 32 blocks) and written to
// y + h * n_out. Head h is native_q8_0_mmvq's one-column call on its own slice, bit for bit.
void native_q8_0_mmvq_heads(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_heads,
                            void* stream);

// The int8-row form (kNativeI8Row as a native type): int8 codes [n_out][n_in], then one FP32 scale per row (the pack's
// dense_i8 copies). The planes' chain (native_q8_planes_mmvq) with every block's d_w 1, then the sum times the row's
// scale: bitwise the same at every column count, and segments the same as their own calls. n_in a multiple of 256.
constexpr int kNativeI8Row = 1001;
void native_i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// native_i8row_mmvq on the 32-row tile blocks at every width (native_i8row_mmvq takes them above 3 columns): the same bits.
void native_i8row_mmvq_tiles(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// native_swiglu_quantize_q8_1 of gate/up and then native_i8row_mmvq of it in one launch (each block quantizes the
/// input into its shared memory): the same bits as the two.  1 to 3 columns, n_in a multiple of 512 up to 8192.
bool native_i8row_swiglu_down_supported(int n_in, int ncols, const void* weights);
void native_i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out,
                              int ncols, void* stream);
/// Up to 3 int8-row matrices of one input (each its own allocation, 16-byte aligned) in one launch, except at 1 to 3
/// columns with n_in not a multiple of 512 (a native_i8row_mmvq each): the same bits as native_i8row_mmvq either way.
struct I8RowMat {
    const void* w;
    float* y;
    int n_out;
};
void native_i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream);
/// native_i8row_mmvq_multi on the tile blocks at every width, one launch: the same bits.
void native_i8row_mmvq_tiles_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream);
void native_i8row_mmvq_segments(const void* weights, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                void* stream);

// Q8_0 MMVQ over plane-separated weights (wgemm::q8_planes: int8 codes [total_rows][n_in], then fp16 scales
// [total_rows][n_in / 32]; shares the code plane zero-copy with prefill::q8), n_in a multiple of 128. One summation order
// at every column count (each block's exact integer dot, then one fp32 chain over the blocks in order), so a column's
// bits never depend on the columns beside it; segments give the same bits as their own calls.
void native_q8_planes_mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream, float softcap = 0.0f);
void native_q8_planes_mmvq_segments(const void* planes, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                    void* stream);

// native_q8_0_mmvq at one column with the weights read cache-streaming (first in line for L2 eviction): for a
// matrix read once per use, so it does not push out what the kernels around it read again. The same bits.
void native_q8_0_mmvq_stream(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);
/// One column of native_q6_k_mmvq over selected rows: y[r] is weight row rows[r] (>= 0) times x, the same bits as that
/// row's output of native_q6_k_mmvq.
void native_q6_k_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                           void* stream);

/// The shared expert of one token on Q6_K gate/up/down in three launches: out = (down . q8_1(silu(gate . q8_1(x)) *
/// (up . q8_1(x)))) * sigmoid(w_gate_inp . x), every value the bits of native_quantize_q8_1, native_mmvq,
/// native_swiglu_quantize_q8_1, native_mmvq, bf16_gemv_fp32_mmvf and the sigmoid scale run one after the other.
/// x_q8_1: x's q8_1 rows; gate, up: n_ff floats each; g: one float. native_shexp_q6k_ok says whether the types and widths qualify.
bool native_shexp_q6k_ok(int gate_type, int up_type, int down_type, int n_embd, int n_ff);
void native_shexp_q6k(const float* x, void* x_q8_1, const void* w_gate, const void* w_up, const void* w_down,
                      const uint16_t* w_gate_inp, float* gate, float* up, float* g, float* out, int n_embd, int n_ff,
                      void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
/// MXFP8 (type 46: block_mxfp8 rows, 4 UE8M0 scales then 128 E4M3 codes in 132 bytes per 128 values; n_in a multiple of
/// 128) and BF16 (type 30: rows of n_in BF16 values, n_in a multiple of 32, the weights 8-byte aligned) on tensor cores:
/// each 32-value block's exact dot with the Q8_1 block on mma.m16n8k16 (E4M3 and int8 as f16; BF16 and int8 as bf16),
/// times d_x d_w into fp32, in one fixed order (src/kernels/cuda/native_mmvq_mx.cu). n_out a multiple of 16, any ncols;
/// every column bitwise equal to a single-column call.
void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// Two equal-shape MXFP8 matrices sharing one Q8_1 activation buffer in one launch: each output is bitwise equal to its
/// own native_mxfp8_mmvq call.
void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream);
/// Block-diagonal MXFP8 (type 46): n_groups contiguous [n_out x n_in] matrices in `weights`, each multiplied by its
/// own slice of each column of `x_q8_1` (column c, group g at (c * n_groups + g) * (n_in / 32) blocks) and written to
/// y[c * n_groups * n_out + g * n_out .. + n_out). Bitwise equal to one native_mxfp8_mmvq call per (column, group).
void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream);
/// The logits of listed MXFP8 rows, each the bits native_mxfp8_mmvq gives it: for column c (q8_1 columns of n_in values),
/// y[c * cap + i] = row list[c * cap + i] for i < count[c] (device). Rows past count[c] up to the next multiple of 16 must
/// be valid row indices (their logits are written too); cap a multiple of 16.
void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream);
void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);

} // namespace basalt::kernels
