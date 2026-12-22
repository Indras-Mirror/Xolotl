// nc_exl3.hpp - XQ-EXL3 routed experts for the Mistral 5 engine (NemoChonk): the sidecar table, the GPU lane and the
// CPU lane.
//
// Sidecar (a directory, --exl3 DIR): two files written by the XQ-EXL3 writer (xq tools/m5nano):
//   experts.exl3      one blob per quantised (MoE block, expert): the w1 record then the w2 record, each in the Xolotl
//                     EXL3 record layout (strata/kernels/exl3.hpp record_bytes): 16-byte header {"EXL3", u16 k2, u16 cb,
//                     u32 k, u32 n}, suh f16[k], svh f16[n], trellis u16[k/16][n/16][8*k2], padded to 256 bytes.
//                     w1: k = latent (768) -> n = hidden (4096); w2: k = hidden -> n = latent.  y = x W (EXL3 convention).
//   exl3_experts.txt  one line per blob: "moe expert offset bytes w1_k2 w2_k2 cb" (moe = the MoE block index 0..27, the
//                     MTP block = num_moe_layers); '#' comments.  An expert that is not listed keeps the checkpoint's
//                     MXFP4 weights (the "keep" tier).
// Every listed blob is validated against its header (magic, k, n, k2, cb, the computed size) at load.
//
// Expert math (the MXFP4 kernels' exactly): a = bf16(c^2), c = bf16(s * tanh(h / s)) for h > 0 else 0, h = x W1; y = a W2;
// out[tok] += w * y.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace strata::nemochonk {

/// One EXL3 matrix inside a blob: byte offsets from the blob base.
struct NcExl3Mat {
    uint32_t suh = 0, svh = 0, trellis = 0;
    int k = 0, n = 0, k2 = 0, cb = 2;
};

/// One quantised expert: where its blob lives in experts.exl3 and its two matrices.
struct NcExl3Expert {
    uint64_t file_off = 0, bytes = 0;
    NcExl3Mat w1, w2;
};

/// The parsed sidecar: per MoE block (0..n_blocks-1), per expert, the blob (bytes == 0: not quantised, MXFP4 keep).
class NcExl3Sidecar {
public:
    bool load(const std::string& dir, int n_blocks, int n_experts, int latent, int hidden, std::string& err);
    bool loaded() const { return !path_.empty(); }
    const NcExl3Expert* find(int block, int expert) const {
        if (block < 0 || block >= n_blocks_ || expert < 0 || expert >= n_experts_) return nullptr;
        const NcExl3Expert& e = tab_[(size_t) block * (size_t) n_experts_ + (size_t) expert];
        return e.bytes ? &e : nullptr;
    }
    /// Read one blob into dst (bytes of it) - thread-safe (pread).
    bool read_blob(const NcExl3Expert& e, void* dst, std::string& err) const;
    int count(int block) const;
    size_t total() const { return n_listed_; }
    const std::string& path() const { return path_; }
    ~NcExl3Sidecar();

private:
    std::string path_;
    int fd_ = -1;
    int n_blocks_ = 0, n_experts_ = 0;
    size_t n_listed_ = 0;
    std::vector<NcExl3Expert> tab_;
};

/// Dense trunk linears in XQ-EXL3 (--trunk-x3 DIR): dense.exl3 (records, the same layout) + exl3_dense.txt
/// "key offset bytes k n k2 cb" - key = the HF weight name, or the '|'-joined names of a stacked linear (the engine's fused
/// GDP / DSA input projections; --trunk-manifest prints every key with its N K).
class NcExl3Dense {
public:
    struct Rec { uint64_t off = 0, bytes = 0; NcExl3Mat m; };
    bool load(const std::string& dir, std::string& err);
    bool loaded() const { return !path_.empty(); }
    const Rec* find(const std::string& key) const;
    bool read(const Rec& r, void* dst, std::string& err) const;
    size_t size() const { return keys_.size(); }
    ~NcExl3Dense();
private:
    std::string path_;
    int fd_ = -1;
    std::vector<std::string> keys_;
    std::vector<Rec> recs_;
};

/// C [M][m.n] (bf16, or f32 when c_f32) = A [M][m.k] (bf16) x W for an EXL3 record in VRAM.  M <= 8: one grouped_linear
/// job by value (CUDA-graph safe); larger M: rows_in + decode once to F16 + cuBLAS + rows_out when the reserved scratch
/// holds the weight, else runs of 8.  nc_exl3_linear_reserve (once per device, at load, before any graph capture)
/// sizes the per-device scratch for the largest record and prompt chunk.
bool nc_exl3_linear_reserve(int max_m, int max_k, int max_n, int max_n_gemm, size_t max_nk_gemm, size_t max_lin_floats,
                            std::string& err);
size_t nc_exl3_linear_scratch_floats(const NcExl3Mat& m);
void nc_exl3_linear(cublasHandle_t cublas, const __nv_bfloat16* A, const uint8_t* rec, const NcExl3Mat& m, void* C, bool c_f32,
                    int M, cudaStream_t stream);

/// The GPU lane: one routed expert over 1..8 tokens (a group), its blob in VRAM.
struct NcExl3GpuGroup {
    const uint8_t* blob = nullptr;   // device
    const NcExl3Expert* meta = nullptr;
    int count = 0;
    int tok[8] = {};
    float wt[8] = {};
};

/// Per-GPU scratch of the lane (grown on demand, outside graph capture).
struct NcExl3GpuScratch {
    float* x = nullptr;     // [NB][8][latent]
    float* h = nullptr;     // [NB][8][hidden]
    float* y = nullptr;     // [NB][8][latent]
    float* lin = nullptr;   // grouped_linear scratch
    size_t lin_floats = 0;
    int32_t* tok = nullptr; // [NB][8]
    float* wt = nullptr;    // [NB][8]
    void* jobs = nullptr;   // device Job array [2 * NB]
    int nb = 0;
    // the prompt path (nc_exl3_experts_rows): sized for `rmax` rows of one expert / `rtot` rows in all
    float* rx = nullptr;      // [rmax][latent] gathered latents, then the w2 outputs
    uint16_t* rr = nullptr;   // [rmax][hidden] f16 rotated rows (w1 in, then w2 in)
    uint16_t* rw = nullptr;   // [latent * hidden] f16 decoded weight (one matrix at a time)
    float* rz = nullptr;      // [rmax][hidden] GEMM out
    float* rh = nullptr;      // [rmax][hidden] w1 out / activations
    int32_t* rtok = nullptr;  // [rtot]
    float* rwt = nullptr;     // [rtot]
    int rmax = 0, rtot = 0;
    bool ensure(int nb, int latent, int hidden, std::string& err);
    bool ensure_rows(int rmax, int rtot, int latent, int hidden, std::string& err);
    void release();
};

/// The prompt path: one expert over many rows (a prompt chunk's tokens routed to it): its matrices decoded once to F16,
/// the rows rotated (H(x * suh)), cuBLAS tensor-core GEMMs, the output rotation (H(z) * svh), clamped relu2 between.
/// jobs[i] owns rows [row0, row0 + rows) of the concatenated host lists tok / wt (total entries in all).
struct NcExl3RowsJob {
    const uint8_t* blob = nullptr;   // device
    const NcExl3Expert* meta = nullptr;
    int row0 = 0, rows = 0;
};
bool nc_exl3_experts_rows(const NcExl3RowsJob* jobs, int n_jobs, const int32_t* tok, const float* wt, int total,
                          const __nv_bfloat16* latent_in, float* latent_accum, int latent, int hidden, float clamp_scale,
                          cublasHandle_t cublas, NcExl3GpuScratch& s, cudaStream_t stream, std::string& err);
/// Rows at or above which the engine sends an expert to nc_exl3_experts_rows (env XOLOTL_NC_EXL3_ROWS, default 24).
int nc_exl3_rows_min();

/// out (F32 [T][latent], accumulated) += sum over groups of the weighted expert outputs; x = the bf16 latents [T][latent].
/// Returns false (and err) on a launch failure.
bool nc_exl3_experts_gpu(const NcExl3GpuGroup* groups, int n_groups, const __nv_bfloat16* latent_in, float* latent_accum,
                         int latent, int hidden, float clamp_scale, NcExl3GpuScratch& s, cudaStream_t stream,
                         std::string& err);

/// The CPU lane (one expert group, count <= 8 tokens): out[tok] += wt * expert(x[tok]).  blob = the host copy; the
/// caller runs it per (group, band) work item: phase 0 = w1 band `band` (128 hidden outputs, act applied into
/// inter[m][hidden]), phase 1 = w2 band `band` (128 latent outputs, weighted into out rows).
void nc_exl3_cpu_w1_band(const uint8_t* blob, const NcExl3Expert& e, const float* const* x, int cnt, int band,
                         float clamp_scale, float* const* inter);
void nc_exl3_cpu_w2_band(const uint8_t* blob, const NcExl3Expert& e, const float* const* inter, int cnt, int band,
                         float* const* out, const float* wt);

}  // namespace strata::nemochonk
