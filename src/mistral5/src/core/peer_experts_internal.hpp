// src/core/peer_experts_internal.hpp - helpers and plan block shared by the peer experts translation units.
#pragma once

#include "basalt/core/peer_experts.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

// The peer experts' own helpers, plan block and state: their namespace keeps these names apart from the same names in
// core's other files.
namespace peer_experts_detail {

extern int64_t g_cap;   // entries per layer: MAXT tokens x up to 16 routed experts, unless the model asks for more

size_t scratch_bytes(int64_t n_ff);

constexpr int64_t kMetaMax = 1024;      // the most entries a tier can be asked to take (set_capacity)

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[kMetaMax];
    int32_t start[kMetaMax + 1];
    int32_t dst[kMetaMax];
    int32_t tok[kMetaMax];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t out_row[kMetaMax];          // multi-GPU: compact row -> entry row in the host `out`
    uint32_t vec_off[kMetaMax];         // STQ/EXL3 v8: per-group scale vector byte offset
    uint32_t dn_off[kMetaMax];          // STQ/EXL3 v8: per-group down matrix byte offset
    int32_t gu_idx[kMetaMax];           // STQ/EXL3 v8: bucketed group indices for gate/up
    int32_t d_idx[kMetaMax];            // STQ/EXL3 v8: bucketed group indices for down
};
static_assert(offsetof(Meta, vec_off) % 4 == 0, "base Meta must be 4-byte aligned");
static_assert(sizeof(Meta) % 4 == 0, "Meta must be 4-byte aligned");
constexpr int kBaseMetaWords = (int) (offsetof(Meta, vec_off) / 4);
constexpr int kFullMetaWords = (int) (sizeof(Meta) / 4);

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    // The code and the device are named, not just the string: a refused stream here is often a failure deferred
    // from the host-pin phase that ran before it, and which card refused is the first fact in a multi-peer report.
    int at = -1;
    if (cudaGetDevice(&at) != cudaSuccess) at = -1;   // unknown if the query itself failed on a poisoned context
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e) + " (code " +
          std::to_string((int) e) + "), device " + std::to_string(at);
    return false;
}

}  // namespace peer_experts_detail
using namespace peer_experts_detail;

}  // namespace basalt::core
