#pragma once

#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/core/diag.hpp"
#include "xolotl/core/draft_cum.hpp"
#include "xolotl/models/qwen4exp/decode/kv_arena.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/core/on_device.hpp"

#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/cpu/expert.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include "xolotl/models/qwen4exp/kernels/gr.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q8.hpp"
#include "xolotl/models/qwen4exp/kernels/native_moe.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/native_qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/native_rope.hpp"
#include "xolotl/models/qwen4exp/kernels/native_router.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/q5k_head.hpp"
#include "xolotl/models/qwen4exp/kernels/q6k_head.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_proxy.hpp"
#include "xolotl/kernels/quantize_act.hpp"
#include "xolotl/models/qwen4exp/kernels/rope.hpp"
#include "xolotl/models/qwen4exp/kernels/router_top10.hpp"
#include "xolotl/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/models/qwen4exp/kernels/shared_expert.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "xolotl/platform/compiler.hpp"
#include "xolotl/log.hpp"


namespace xolotl::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

// carves one allocation: a first pass with no base counts the bytes, a second hands out the pointers
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

double ms_since(Clock::time_point t);
/// The round and chain graphs read every hyper-connection with the one-kernel read (Flash-Next's widths).
bool dec_draft_hcf();
xolotl::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);

}
