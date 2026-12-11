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

/// Test/debug: decode a whole matrix to row-major fp16 W_hat[k][n] (no Hadamard, no scales).
cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream);

}  // namespace strata::kernels::exl3
