// include/strata/core/exl3_ops.hpp - engine-side EXL3 matmuls over the injected records (strata/core/exl3_model.hpp).
//
// fp32 activations in and out (the engine's projection buffers), any row count (split into <= 8-row kernel calls), jobs
// passed by value (strata::kernels::exl3::grouped_linear_v), so every call here can be recorded inside the verify window's
// CUDA graph.  The fp32 scratch is ONE device buffer allocated by init() before any capture; every call is stream-ordered on
// the caller's stream, so callers must not run two EXL3 ops concurrently on different streams.
#pragma once

#include <string>

#include <cuda_runtime.h>

#include "strata/core/exl3_model.hpp"

namespace strata::core::exl3ops {

/// Allocate the shared scratch (call once at startup, before any graph capture).  max_kn = the largest k + n of any record
/// the engine will run through linear() (lm_head: 2048 + 248320).
bool init(long long max_kn, int n_embd, int n_ff, std::string& err);
bool ready();

/// y[r] = W x[r] for r < rows.  Strides in floats.
bool linear(const Exl3Record& w, const float* x, long long x_stride, float* y, long long y_stride, int rows, cudaStream_t s,
            std::string& err);

/// Several linears over the SAME input rows in one launch set (e.g. attn_k + attn_v).  n <= 8.
struct Out {
    const Exl3Record* w;
    float* y;
    long long y_stride;
};
bool linear_multi(const Out* outs, int n, const float* x, long long x_stride, int rows, cudaStream_t s, std::string& err);

/// out[r] = down(silu(gate x[r]) * up x[r]), unweighted (the caller applies any gate / shared weight).
/// ls_layer >= 0: also apply XOLOTL_LORA_STACK's shared-expert deltas of that layer (gate/up after their linears, down into out).
bool swiglu_mlp(const Exl3Record& gate, const Exl3Record& up, const Exl3Record& down, const float* x, long long x_stride,
                float* out, long long out_stride, int rows, cudaStream_t s, std::string& err, long long ls_layer = -1);

/// fp32 scratch for strata::kernels::exl3::expert_grouped with up to cap_entries entries; allocated by init() for
/// kExpertCapEntries entries; nullptr when the request is larger.
inline constexpr long long kExpertCapEntries = 256;
float* expert_scratch(long long cap_entries, int n_embd, int n_ff);
/// The prompt path's strata::kernels::exl3::expert_rows scratch for `rows` rows (grown on demand, outside any capture; the
/// stream is synchronised before a regrow frees the old buffer); nullptr when it does not fit.
float* expert_rows_scratch(long long rows, int n_embd, int n_ff);

/// Prefill scratch (allocated by init()): xr = kPrefillRows x 16384 halfs, w = 24 Mi halfs (a decoded W_hat, n x k),
/// z = kPrefillRows x 16384 floats.  Callers split their rows into kPrefillRows blocks.
inline constexpr long long kPrefillRows = 512;
struct PrefillBufs {
    void* xr;      // __half
    void* w;       // __half
    float* z;
    float* mid;    // 3 x kPrefillRows x 4096 floats (an expert's gate | up | h rows)
    long long xr_halfs, w_halfs, z_floats;
};
PrefillBufs prefill_bufs();

/// The routed-expert records (host view, device pointers) of the run's model, for the prompt path.
void set_model(const Exl3Model* m, int n_expert);
const Exl3ExpertPair* pair(int layer, int expert);

/// The record behind a WeightRef (nullptr unless native_type == kExl3Type).
inline const Exl3Record* rec_of(const WeightRef* w) {
    return (w != nullptr && w->native_type == kExl3Type) ? static_cast<const Exl3Record*>(w->exl3) : nullptr;
}

}  // namespace strata::core::exl3ops
