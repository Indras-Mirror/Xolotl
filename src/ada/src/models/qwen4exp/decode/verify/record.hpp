#pragma once

#include "xolotl/models/qwen4exp/shape.hpp"
#include "common.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/gr.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/kernels/dec_moe.hpp"
#include "xolotl/models/qwen4exp/kernels/fused_gr.hpp"
#include <cstdlib>
#include <string>
#include <vector>

namespace xolotl::core {

struct Verifier::WindowRecorder {
    WindowRecorder(Verifier& v, int T, cudaStream_t cs, std::string& err) : v_(v), T(T), cs(cs), err(err) {}

    bool run();
    bool inputs();
    bool ple_fork();
    bool pre(int64_t l);
    bool gdn(int64_t l, const LayerView& v, bool read_q8, bool gs_split);
    bool qsa(int64_t l, const LayerView& v, bool read_q8);
    bool post(int64_t l);
    bool dense_ffn(int64_t l, const LayerView& v);   // a dense model's feed-forward in place of the router, the experts and the combine
    void project(int64_t l, int half);               // --ablate, on a half's output
    bool layer_tail(int64_t l);                       // after the layer's output: the last layer's write, a control vector
    bool head();
    float* Rt(int t) const { return v_.R_ + (size_t) t * HC * N; }
    void stamp(int64_t l, int i) const {
        if (v_.prof_on_) kernels::gpu_stamp(v_.prof_, (int) (l * kProfPer + i), cs);
    }
    bool lazy_layer(int64_t l) const { return lazy && l < v_.le_ && gdn_idx[(size_t) l] > gdn_first; }

    Verifier& v_;
    int T;
    cudaStream_t cs;
    std::string& err;
    const ModelGeometry& g = *v_.g_;
    const WeightTable& wt = *v_.wt_;
    SessionState& ss = *v_.ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = v_.max_t_;
    const kernels::QsaShapes s = verify_detail::shapes_of(g);
    const kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) kernels::NG_HIST * kernels::ple_hc_dim();
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && v_.ple_stage();
    const bool dm = v_.tail_on() && (!v_.batch_rec_ || (v_.batch_dm_ && T <= v_.dm_rows_));   // the device-planned tail (one group; a batch window of more rows than it holds plans on the host)
    // each hyper-connection read (and the FFN read's router) as one kernel; the next read's w_norm is prefetched into
    // L2 at its end
    // (the fused read is built for Flash-Next's widths only)
    // the fused read: Flash-Next's widths, and the 2048-wide shape's build of it (no router there)
    const bool dec_hc = kernels::hc_fused_supported() && !g.dense() &&
                        (xolotl::models::qwen4exp::shape_is_flash() ||
                         xolotl::models::qwen4exp::shape_index() == xolotl::models::qwen4exp::kA3bShape);
    // on sm_89 (no PDL), fusing the router (+ glue) into the FFN read on 512-expert Flash-Next delays
    // shared_expert fork; both HC reads remain fused under dec_hc, while dec_hc_ffn gates only the fused router.
    const bool dec_hc_ffn = dec_hc && [] (int64_t ne) {
        if (const char* e = std::getenv("XOLOTL_HC_FFN")) return e[0] != '0';
        return (XOLOTL_CUDA_CC >= 90) || (ne != 512);
    }(NE);
    // the dense chain's kernels (pdl.hpp) may start during the previous kernel's tail.  Only where that previous kernel
    // is one of them or another plain kernel; never with the profile's stamps.
    const bool pdl = v_.pdl_rec_ && !v_.prof_on_;
    // the chain's kernels let their dependents in early (pdl.hpp), which stage their weights
    const bool pdl2 = pdl && kernels::pdl2_requested();

    bool ple_side = false;
    bool ple_open = false;   // the PLE side branch is forked and not joined yet
    const int32_t* pos_k = nullptr;
    const int32_t* pos_i = nullptr;
    std::vector<int64_t> gdn_idx, qsa_idx;
    int64_t gdn_first = -1;
    bool lazy = false;
    kernels::GdnCommitLayers lazy_args{};
    bool lz_open = false;   // a lazy launch not joined yet
    bool ra_open = false;   // a read-ahead not joined yet: nothing needs what it read, the window's end joins it
    bool ring_fork = false;   // the group's ring stream is joined in post
    int mid_ord = 0;   // the mid chain's launches so far in this graph
    bool glue_on = false;   // post's gate/up launch plans the group's VRAM share
    bool comb_def = false;   // post left the routed experts' combine to the next layer's first read (or flush_comb)
    void flush_comb();
    void read_ahead(int64_t l, bool ffn);   // the layer's mixer or FFN weights into L2, ahead of the kernels that take them
    bool fp8_read(int64_t l) const;   // layer l's hyper-connection read takes FP8 rows
    int comb_columns(int64_t l) const;
    bool sh_read = false;   // the FFN read gave the shared expert its gate and q8_1 rows; post's combine gates it
    kernels::DmRouteArgs glue_ring;   // the ring's work for post's gate/up launch

    bool fuse_head_gr = false;
};

}  // namespace xolotl::core
