// src/models/deepseek41/dspark_internal.hpp - the DSpark drafter (see dspark.hpp): DsparkDrafter::Impl and its geometry. The
// forward reuses the DeepSeek decode kernels (mHC, router, norms, query path, sparse MQA, grouped output, Q8_0 MMVQ) at the
// drafter's geometry; the MXFP4 experts, the latent rotation and the Markov and confidence heads are in dspark_kernels.cu.
//
// The stage structure follows llama.cpp's DeepSeek-V4.1 DSpark graph (MIT, Copyright (c) 2023-2026 The ggml authors).
#pragma once

#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/device_copy.hpp"
#include "models/deepseek41/dspark.hpp"

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/expert_cache.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/window_sync.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/q6k_vhead.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/models/deepseek41/attn.hpp"
#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace xolotl::models::deepseek41 {

namespace dspark_detail {

constexpr int kT = kDsparkBlock;
constexpr int kN = 5120;
constexpr int kStages = kDsparkStages;
constexpr int kExperts = kDsparkExperts;
constexpr int kUsed = 3;
constexpr int kFF = 2304;
constexpr int kMarkovR = 256;
constexpr int kInjectRows = 8;       // rows of one inject launch, and of a staged verify window
constexpr float kEps = 1e-20f;
constexpr int kMxfp4 = 39;
constexpr int kMetaUpload = 4 * kT + kT * kT + 2;   // pos, start, n, lim, sel, the rows the head reads, the anchor
constexpr int kMetaInts = kMetaUpload + kT;          // and the argmax of each row

struct W {
    void* p = nullptr;
    int type = 0;
};

struct Stage {
    W wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down, gate_exps, up_exps, down_exps;
    W squeezed;                 ///< else all three as EXL3 blobs [n_exp][squeezed_bytes] (type: 160 + 2 bits), gate_exps .. down_exps empty
    size_t squeezed_bytes = 0;
    float *q_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_attn_fn = nullptr, *hc_attn_scale = nullptr, *hc_attn_base = nullptr;
    float *hc_ffn_fn = nullptr, *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
    float *router = nullptr, *router_bias = nullptr;
    uint16_t* ring = nullptr;   ///< [kWindowSlots][512] fp16
    int n_exp = kExperts;       ///< routed experts kept, the router's choices
};

}  // namespace dspark_detail
using namespace dspark_detail;

struct DsparkDrafter::Impl {
    const DsModel& main;
    int device = 0;
    cudaStream_t st = nullptr, br_st = nullptr;
    cudaEvent_t ev0 = nullptr, ev_body = nullptr, ev1 = nullptr, ev_br[2] = {};
    // a verify window's latents, made beside the window at low priority from its features on the card: staged rows,
    // their window and positions, their stream and its end, and the drafter stream's last work the staging waits for
    cudaStream_t stage_st = nullptr;
    cudaEvent_t ev_staged = nullptr, ev_free = nullptr, ev_inject = nullptr;
    uint16_t* staged = nullptr;   // [kStages][kInjectRows][kLatent] fp16, row p at p % kInjectRows
    int32_t* s_pos = nullptr;
    int staged_w = -1, staged_n = 0;
    int64_t staged_pos0 = -1;
    bool staging_used = false;   // ev_staged has been recorded
    std::vector<void*> allocs;
    std::vector<int> target_layers;
    int32_t mask_id = 0;
    Stage stage[kStages];
    W fc, head;
    bool head_on_main = false;     // true when head shares main's output.weight & vhead_proxy() on head_dev
    void* owned_vproxy = nullptr;  // 2-bit Q6_K proxy on drafter's own card when !head_on_main (freed in ~Impl)
    float *enc_norm = nullptr, *out_norm = nullptr, *conf_w = nullptr;
    uint16_t *w1 = nullptr, *w2 = nullptr;
    float* freq = nullptr;
    RopeTable rope;
    std::vector<float> mask_emb;

    int batch_cap = 1;           // max slots per batched pass (1 when solo: zero extra VRAM)
    int mws_rows = kT;           // sparse_mqa_batch tile height

    // scratch (sized for batch_cap * kT rows)
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_o = nullptr, *ffn_sum = nullptr,
          *sh_out = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr, *rlogits = nullptr,
          *rw = nullptr, *kvraw = nullptr, *blockkv = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr,
          *oa = nullptr, *mws = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr,
          *moe_d = nullptr, *logits = nullptr, *col = nullptr, *w1p = nullptr, *dconf = nullptr, *hcout = nullptr,
          *feat = nullptr, *mainx = nullptr, *mainxn = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr, *moe_hq = nullptr, *am_ws = nullptr,
         *am_ws_batch = nullptr, *sample_ws = nullptr, *vhead_ws = nullptr;
    int32_t *ids = nullptr, *dmeta = nullptr, *dpos = nullptr, *dstart = nullptr, *dn = nullptr, *dlim = nullptr,
            *dsel = nullptr, *dlive = nullptr, *dtok = nullptr, *dpos1 = nullptr, *d_q_ids = nullptr;
    int32_t *dmeta_b = nullptr, *dpos_b = nullptr, *dsel_b = nullptr, *dlive_b = nullptr, *dtok_b = nullptr;
    float *d_q_p = nullptr;
    // squeezed experts: the grouped call's plan and its scratch
    unsigned long long* sq_ptr = nullptr;
    int32_t *sq_start = nullptr, *sq_dst = nullptr, *sq_tok = nullptr, *sq_n = nullptr;
    void* sq_ws = nullptr;
    DsparkDrawMeta* d_draw_meta = nullptr;
    float* x_mask = nullptr;   // the mask rows of the block's input, four streams each

    // solo graphs: the stages, then the head for the rows a window can use (greedy or stochastic draw)
    cudaGraphExec_t g_body = nullptr;
    cudaGraphExec_t g_head[kT + 1] = {};
    cudaGraphExec_t g_head_draw[kT + 1] = {};
    // batched graphs (indexed by S in 2..kDsparkMaxBatchSlots): 4 segments around the 3 sparse_mqa_batch calls, plus head
    cudaGraphExec_t g_body_b[kDsparkMaxBatchSlots + 1][kStages + 1] = {};
    cudaGraphExec_t g_head_b[kDsparkMaxBatchSlots + 1][kT + 1] = {};
    cudaGraphExec_t g_head_draw_b[kDsparkMaxBatchSlots + 1][kT + 1] = {};

    // pinned host staging
    float* h_feat = nullptr;     // [kInjectRows][feature floats]
    int32_t* h_pos = nullptr;    // [kInjectRows]
    float* h_emb = nullptr;      // the anchor's row (mapped: the block's first kernel reads it)
    int32_t* h_meta = nullptr;   // pos[5], start[5], n[5], lim[5], sel[25], live rows, tok0 (mapped)
    const float* h_emb_dev = nullptr;
    const int32_t* h_meta_dev = nullptr;
    int32_t* h_out = nullptr;    // tok[5]
    float* h_conf = nullptr;
    DsparkDrawMeta* h_draw_meta = nullptr;
    int32_t* h_q_ids = nullptr;  // [kT][kDsparkQMax]
    float* h_q_p = nullptr;      // [kT][kDsparkQMax]
    // batched pinned host staging (allocated only when batch_cap > 1)
    float* h_emb_b = nullptr;
    int32_t* h_meta_b = nullptr;
    const float* h_emb_b_dev = nullptr;
    const int32_t* h_meta_b_dev = nullptr;
    int32_t* h_out_b = nullptr;
    float* h_conf_b = nullptr;
    DsparkDrawMeta* h_draw_b = nullptr;
    int32_t* h_q_ids_b = nullptr;
    float* h_q_p_b = nullptr;

    // per window: which position each ring slot holds; the window the stages' rings hold, and the windows handed out
    std::vector<std::vector<int64_t>> ring_pos;
    int live = 0, opened = 0;
    // with more than one window, each one's rings while another's are live: [window][stage][kWindowSlots * kLatent]
    uint16_t* store = nullptr;
    bool block_live = false;
    bool block_drawn = false;
    int64_t block_pos = -1;
    int32_t block_anchor = -1;
    int n_out = kT;   // the rows the live block drafts
    std::string kept_note;
    uint64_t bytes_taken = 0;
    int64_t blocks = 0;
    double ms_body = 0, ms_head = 0;

    explicit Impl(const DsModel& m) : main(m) {}
    // dspark_load.cpp
    ~Impl();
    bool alloc(void** p, size_t bytes);
    template <class T>
    bool buf(T*& p, size_t count) {
        return alloc((void**) &p, count * sizeof(T));
    }
    bool upload(const void* src, size_t bytes, void** dst, size_t pad = 0);
    bool load(const core::FileRange& section, const std::string& ranking, int keep, std::string& err);
    std::vector<std::vector<int>> kept_experts(const std::string& ranking, int asked);
    bool read(const core::FileRange& section, const std::string& ranking, int keep_asked, std::string& err);
    uint16_t* ring_of(int w, int l);
    void bind(int w);
    void project(const float* f, const int32_t* pos, int n, uint16_t* const* rows, int slots, cudaStream_t s);
    void inject_staged(int w, int n);
    static void after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev);
    // dspark_run.cpp
    void run_body();
    void run_experts(const Stage& s, int rows, const int32_t* live_rows, int live_stride);
    void run_head(int n, bool draw_stochastic);
    void run_stage_pre_attn_batch(int S, int l);
    void run_stage_post_ffn_batch(int S, int l);
    void run_body_batch_seg(int S, int seg);
    void run_mqa_batch(int S, int l, const DsparkBatchItem* items);
    void run_head_batch(int S, int n, bool draw_stochastic);

    // Captures `body` into `exec` once, then launches the instance.
    template <class F>
    bool launch(cudaGraphExec_t& exec, F&& body, std::string& err) {
        if (!exec) {
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                err = "dspark: cannot begin a graph capture";
                return false;
            }
            body();
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(st, &g);
            const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
            if (g) cudaGraphDestroy(g);
            if (ci != cudaSuccess) {
                err = std::string("dspark: graph capture: ") + cudaGetErrorString(ci);
                return false;
            }
        }
        if (cudaGraphLaunch(exec, st) != cudaSuccess) {
            err = "dspark: graph launch failed";
            return false;
        }
        return true;
    }
};

}  // namespace xolotl::models::deepseek41
