// include/strata/kernels/exl3.hpp - EXL3 (exllamav3 trellis) decode kernels for Xolotl.
//
// Format (ported from exllamav3, MIT, turboderp; host oracle in strata/core/exl3_ref.hpp): a linear k -> n holds
//   trellis  u16 [k/16][n/16][tile_u16(K)]   16x16 tiles, one circular 256*K-bit stream each
//   suh      f16 [k]   input scales,  svh  f16 [n]   output scales
//   y = H128( W_hat^T H128(x * suh) ) * svh          (H128 = orthonormal Sylvester Hadamard per 128 block)
// K is given as k2 = 2*K (2..16; odd k2 = the half rates 1.5/2.5/3.5, mul1 only).  cb: 0 3INST, 1 MCG, 2 mul1.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::kernels::exl3 {

/// Head-order map between a checkpoint layout and the engine's: inside [off, off + nk*r*d) index (k*r + j)*d + e (V heads
/// grouped by K head, the HF order EXL3 records were quantized in) maps to (j*nk + k)*d + e (tiled, llama.cpp's
/// _reorder_v_heads order the engine uses); identity elsewhere and when off < 0.  reps > 1: the same map in each of `reps`
/// runs of nk*r*d from off (rotary pairs of a 128-wide head to its two halves: {0, 64, 2, 1, heads}).
struct HeadMap {
    int off = -1, nk = 0, r = 0, d = 0, reps = 1;
    __host__ __device__ __forceinline__ int operator()(int i) const {
        if (off < 0 || i < off) return i;
        const int run = nk * r * d, at = i - off;
        if (at >= run * reps) return i;
        const int t = at % run;
        const int e = t % d, h = t / d, k = h / r, j = h % r;
        return off + (at - t) + (j * nk + k) * d + e;
    }
};

/// The most rows one grouped linear takes: the weights are decoded once per launch whatever the rows.
inline constexpr int kMaxRows = 16;

/// One linear application: rows (1..kMaxRows) input vectors x[rows][k] -> y[rows][n].
struct Job {
    const uint16_t* trellis = nullptr;
    const __half* suh = nullptr;
    const __half* svh = nullptr;
    const __half* x = nullptr;   // [rows][x_stride]
    __half* y = nullptr;         // [rows][y_stride]
    int k = 0, n = 0;
    int k2 = 0;                  // 2*K
    int cb = 2;
    int x_stride = 0, y_stride = 0;
    const float* xf = nullptr;   // fp32 input instead of x (same stride rule), when set
    float* yf = nullptr;         // fp32 output instead of y, when set
    long long scratch_off = 0;   // set by assign_scratch()
    bool paired = false;         // the tiles are stored [column pair][k tile][2] (pair_tiles), k2 <= 13
    HeadMap in_map, out_map;     // x is read / y is written through these (identity unless off >= 0)
};

/// Split-K factor the grouped linear uses for this job set (1..32; same jobs -> same S).
int split_k(const Job* jobs_host, int n_jobs);

/// Sets every job's scratch_off and returns the fp32 scratch the grouped linear needs (rows * sum of (k + S*n), S = split_k).
/// Call before copying the jobs to the device.
size_t assign_scratch(Job* jobs_host, int n_jobs, int rows);

/// Grouped linear: every job is independent (no ordering between them).  jobs_dev = a device copy of the jobs
/// (n_jobs entries; the caller keeps it alive until the stream reaches the end), jobs_host = the same on the host
/// (for the grid shape).  rows 1..kMaxRows.  scratch: scratch_floats() floats.
cudaError_t grouped_linear(const Job* jobs_host, const Job* jobs_dev, int n_jobs, int rows, float* scratch,
                           cudaStream_t stream);

/// The same with the jobs passed BY VALUE in the kernel parameters (n_jobs <= kMaxJobsByValue): no device job array,
/// so it can be recorded inside a CUDA graph capture with jobs built on the host at record time.
inline constexpr int kMaxJobsByValue = 8;
cudaError_t grouped_linear_v(const Job* jobs_host, int n_jobs, int rows, float* scratch, cudaStream_t stream);

/// h[r][i] = silu(g[r][i]) * u[r][i], i < n, r < rows (fp32, strides in floats).
cudaError_t swiglu(const float* g, long long g_stride, const float* u, long long u_stride, float* h, long long h_stride, int n,
                   int rows, cudaStream_t stream);

/// Decode a whole matrix to fp16 W_hat (no Hadamard, no scales): row-major [k][n], or [n][k] when `transposed`
/// (output-major, what an fp16 GEMM y = W x over many rows wants).
/// paired: the tiles are in pair_tiles' order.
cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream,
                          bool transposed = false, bool paired = false);

/// Reorders a record's tiles in place from [k tile][column] to [column pair][k tile][2]: a block of the grouped linear then reads one
/// contiguous run (set Job::paired; decode_matrix takes it too).  For matrices that stay on the card; tmp = k * n * k2 / 16 bytes.
/// The same matrix, the same results.  k2 <= 13 for the grouped linear.
cudaError_t pair_tiles(uint16_t* trellis, int k, int n, int k2, void* tmp, cudaStream_t stream);

/// Prefill (many rows, a dense fp16 GEMM over decode_matrix's W_hat in between):
///   rows_in : xr[t][i] = H128(x[t][in_map(i)] * suh[i])  x_kind 0 fp16, 1 bf16 bits, 2 fp32 (+ an optional bf16 lo part
///             added to x) -> fp16   (k % 128 == 0)
///   rows_out: y[t][out_map(i)] = H128(z[t])[i] * svh[i]    fp32 -> fp32   (n % 128 == 0; y must not alias z)
cudaError_t rows_in(const void* x, int x_kind, const uint16_t* x_lo, long long ldx, const __half* suh, HeadMap m, int k,
                    int rows, __half* xr, long long ldr, cudaStream_t stream);
cudaError_t rows_out(const float* z, long long ldz, const __half* svh, HeadMap m, int n, int rows, float* y, long long ldy,
                     cudaStream_t stream);

/// The same prefill with an int8 x int8 -> int32 GEMM (about 3.5 times the fp16 one's speed on an RTX 4090):
///   decode_matrix_i8 : W8 [n][k], W_hat ~ kI8Weight * W8.  A mul1 weight is a sum of four bytes; W8 is that sum / 4, rounded with next to no bias
///                      (rms error 0.8 % of the weights' spread).  cb 2, k2 <= 13, k and n multiples of 128.
///   rows_quant_i8    : x8[t][i] = round(xr[t][i] / scale[t]), scale[t] = the row's largest value / 127, from rows_in's fp16 rows
///   rows_out_i8      : rows_out for the int32 product, z * scale[t] * kI8Weight
inline constexpr float kI8Weight = 4.0f * 0.0067672729f;   // 4 x the codebook's step (fp16 0x1eee)
inline bool i8_ok(int k, int n, int k2, int cb) { return cb == 2 && k2 >= 2 && k2 <= 13 && k % 128 == 0 && n % 128 == 0; }
cudaError_t decode_matrix_i8(const uint16_t* trellis, int k, int n, int k2, int8_t* w8, cudaStream_t stream, bool paired);
cudaError_t rows_quant_i8(const __half* xr, long long ldr, int k, int rows, int8_t* x8, long long ldx8, float* scale, cudaStream_t stream);
/// The same with fp16 accumulation (1.5 times the fp32 one's speed, a result within fp16 rounding): rows_norm_f16 scales the fp16 rows in place to
/// a largest value of 4 so that no sum leaves fp16's range (scale[t] undoes it), rows_out_f16 is rows_out for the fp16 product, z * scale[t].
cudaError_t rows_norm_f16(__half* xr, long long ldr, int k, int rows, float* scale, cudaStream_t stream);
cudaError_t rows_out_f16(const __half* z, long long ldz, const float* scale, const __half* svh, HeadMap m, int n, int rows, float* y,
                         long long ldy, cudaStream_t stream);
cudaError_t rows_out_i8(const int32_t* z, long long ldz, const float* scale, const __half* svh, HeadMap m, int n, int rows, float* y,
                        long long ldy, cudaStream_t stream);

/// The record's EFFECTIVE weight rows n0..n1 (multiples of 128) as GGUF Q8_0 blocks: W_eff[o][i] with y = W_eff x exactly the
/// linear's map (Hadamards and scales folded in), written to q8_out at row n0 (row = k/32 blocks of 34 bytes).  scratch: (n1-n0)*k
/// halfs.  For a draft head that needs GGUF rows (DFlash2) from an EXL3 lm_head.
cudaError_t effective_rows_q8_0(const uint16_t* trellis, const __half* suh, const __half* svh, int k, int n, int k2, int cb,
                                int n0, int n1, __half* scratch, uint8_t* q8_out, cudaStream_t stream);

/// One EXL3 record in a converter blob (tools/exl3/ember_to_xolotl.py): 16-byte header {"EXL3", u16 k2, u16 cb, u32 k,
/// u32 n}, suh f16[k], svh f16[n], trellis, padded to 256 bytes.  An expert blob = gate | up | down records.
__host__ __device__ inline size_t record_bytes(int k, int n, int k2) {
    const size_t b = 16 + 2 * (size_t) k + 2 * (size_t) n + 2 * (size_t) (k / 16) * (size_t) (n / 16) * (size_t) (8 * k2);
    return (b + 255) & ~(size_t) 255;
}

/// fp32 scratch floats expert_grouped needs.
inline size_t expert_scratch_floats(long long cap_entries, int n_embd, int n_ff) {
    return (size_t) cap_entries * (size_t) (3 * n_embd + 3 * n_ff);
}

/// Device-driven routed experts (no host data: safe inside a captured graph).  Groups g < *n_groups: expert blob at device
/// address grp_ptr[g] (gate | up | down records), entries [grp_start[g], grp_start[g+1]).  Entry e reads the fp32 activation
/// row x + ent_tok[e] * x_stride (n_embd values) and writes out + ent_dst[e] * n_embd = down(silu(gate x) * (up x)), fp32,
/// unweighted (the router weights are applied by the combine, as for native_expert_grouped).  K may differ per projection.
/// swiglu_limit L (DeepSeek-V4: 10): gate -> min(gate, L), up -> clamp(up, -L, L) before the SwiGLU; +inf (default) = unclamped, bit for bit.
cudaError_t expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_dst, const int32_t* ent_tok, long long cap_groups, long long cap_entries,
                           const float* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                           cudaStream_t stream, float swiglu_limit = __builtin_huge_valf(), int grp_b = 1);
/// expert_grouped's decode / verify calls through exllamav3's fused MoE kernels (exl3_coop.cu; third_party/exllamav3/coop,
/// MIT, turboderp): same groups, entries, rows and unweighted per-entry output; host counts n_groups / n_entries.  One
/// (k2_gu, k2_dn) per call (one class), mul1 records only (cb 2; a record with another codebook bumps *bad_cb when given).
/// `scratch` = expert_coop_scratch_bytes(cap_entries, ...) bytes of its OWN (persistent completion counters), zeroed once
/// with expert_coop_init_scratch; cap_entries <= 256.  Returns cudaErrorInvalidValue when the call does not fit (the caller
/// falls back to expert_grouped).
size_t expert_coop_scratch_bytes(int cap_entries, int n_embd, int n_ff);
bool expert_coop_supported(int n_embd, int n_ff, int k2_gu, int k2_dn);
cudaError_t expert_coop_init_scratch(void* scratch, int cap_entries, int n_embd, int n_ff, cudaStream_t stream);
cudaError_t expert_coop(const unsigned long long* grp_ptr, const int32_t* grp_start, int n_groups, const int32_t* ent_dst,
                        const int32_t* ent_tok, int n_entries, int cap_entries, const float* x, long long x_stride, int n_embd,
                        int n_ff, int k2_gu, int k2_dn, void* scratch, float* out, cudaStream_t stream,
                        float swiglu_limit = __builtin_huge_valf(), int* bad_cb = nullptr);
/// grp_b: rows per decoded weight tile = 8 * grp_b.  1 = the verify-window kernel (fewest registers); 8 = the prompt
/// kernel's weight-once-per-64-rows mode (expert_rows' choice), for many entries per group (the DS4.1 chunk path, S4b).

/// Routed experts over contiguous fp16 rows (the prompt path): group g = the expert blob rg.blob[g] (gate | up | down records)
/// over rows [rg.start[g], rg.start[g+1]) of x ([rows][x_stride] fp16, n_embd used) -> out rows ([rows][n_embd] fp32,
/// unweighted).  Groups by value (no device tables); weights decoded once per 32 rows of a group.  scratch:
/// expert_scratch_floats(rows, n_embd, n_ff).
inline constexpr int kRowGroupsMax = 16;
struct RowGroups {
    int n = 0;
    const uint8_t* blob[kRowGroupsMax] = {};
    int start[kRowGroupsMax + 1] = {};
};
cudaError_t expert_rows(const RowGroups& rg, const __half* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                        cudaStream_t stream, float swiglu_limit = __builtin_huge_valf());

}  // namespace strata::kernels::exl3
