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

/// One linear application: rows (1..8) input vectors x[rows][k] -> y[rows][n].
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
};

/// Sets every job's scratch_off and returns the fp32 scratch the grouped linear needs (rows * sum of (k + n)).
/// Call before copying the jobs to the device.
size_t assign_scratch(Job* jobs_host, int n_jobs, int rows);

/// Grouped linear: every job is independent (no ordering between them).  jobs_dev = a device copy of the jobs
/// (n_jobs entries; the caller keeps it alive until the stream reaches the end), jobs_host = the same on the host
/// (for the grid shape).  rows 1..8.  scratch: scratch_floats() floats.
cudaError_t grouped_linear(const Job* jobs_host, const Job* jobs_dev, int n_jobs, int rows, float* scratch,
                           cudaStream_t stream);

/// Decode a whole matrix to fp16 W_hat (no Hadamard, no scales): row-major [k][n], or [n][k] when `transposed`
/// (output-major, what an fp16 GEMM y = W x over many rows wants).
cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream,
                          bool transposed = false);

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
cudaError_t expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_dst, const int32_t* ent_tok, long long cap_groups, long long cap_entries,
                           const float* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                           cudaStream_t stream);

}  // namespace strata::kernels::exl3
