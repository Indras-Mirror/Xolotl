#pragma once

#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace xolotl::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A bias can promote a token outside the head's exact shortlist, even on a greedy row.
inline bool needs_exact_head(const xolotl::kernels::SamplerParams& sp, int vocab, bool sampled) {
    using namespace xolotl::kernels;
    return sp.logit_bias != nullptr || (sampled && sampler_list_len(sp.top_k, vocab) > kSamplerNarrowMax);
}

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline xolotl::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    xolotl::kernels::QsaShapes s = xolotl::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

// A QSA projection may be a native quantized matrix or a resident BF16 one.  The latter is read through the
// same BF16 GEMV as the indexer and router; it has no native GGUF blocks.
inline bool native_or_bf16_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data != nullptr || (w->kind == WeightKind::Bf16InF32 && w->data != nullptr)) return true;
    err = "verify: " + name + " is neither served natively nor a BF16 matrix";
    return false;
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
// the blocks of a window's GDN commit: few enough that the drafts beside it find SMs free
constexpr int kCommitSegBlocks = 128;
// the segment tables reach the device as int32 words (copy_i32_from_mapped): a row's words follow its struct's size
constexpr int64_t kSegRowWords = (int64_t) (sizeof(xolotl::kernels::SegRow) / sizeof(int32_t));
constexpr int64_t kQsaSegWords = (int64_t) (sizeof(xolotl::kernels::QsaSeg) / sizeof(int32_t));
static_assert(sizeof(xolotl::kernels::SegRow) % sizeof(int32_t) == 0 && sizeof(xolotl::kernels::QsaSeg) % sizeof(int32_t) == 0,
              "a segment table row is whole int32 words");
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
// a batch window's GDN layers run the segmented split recurrence, where a one-row segment writes its state back in place
// and its commit is the conv history alone; Flash-Next's width keeps its own batch path
inline bool batch_gdn_in_place(int64_t n_embd) { return n_embd == 2048; }
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);
bool dense_proj_weight(int bit, const WeightRef& w, const void* xq, const float* xf, float* y, int n_in, int n_out,
                       int n, void* s, const std::string& name, std::string& err);
double card_bandwidth(int dev);

}  // namespace xolotl::core::verify_detail
