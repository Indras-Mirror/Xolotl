#include "state.hpp"
#include "layout.hpp"
#include "xolotl/prefill/i8_gemm.hpp"
#include "xolotl/ggml/ggml.h"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/models/qwen4exp/geometry.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_stream.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_q4.hpp"
#include "xolotl/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa_select.hpp"
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include "xolotl/models/qwen4exp/prefill/moe_fused.hpp"
#include "xolotl/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "xolotl/prefill/moe_mmq.hpp"
#include "xolotl/prefill/moe_fp4.hpp"
#include "xolotl/prefill/moe_mxfp8.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <memory>
#include <utility>

namespace xolotl::prefill {
using namespace detail;

namespace detail {
int64_t g_stream_all_min = Prefill::kStreamAllMinDefault;
int g_ring_depth = kPrefillRingDeep;
double g_pinned_share = 1.0;
bool g_fine_rows = false;   // Prefill::set_fine_rows
// Whether the fused experts' buffers apply: a streamed chunk of a pack the fused kernels cover.
bool fused_ring() {
    if (!fused::enabled()) return false;
    const xolotl::kernels::cpu::ExpertLayout& lay = xolotl::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover would run MMQ in them at the full chunk and overflow them.  A pack with such a layer keeps MMQ's
    // buffers; its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type, f.up_type, (int) f.n_embd, (int) f.n_ff)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}

// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
void take_stage(Alloc& o, const core::SessionState& ss, const xolotl::kernels::QsaShapes& s,
                xolotl::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_k8v5) {
        st.k_q80 = o.take<uint8_t>(rows * xolotl::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim), ok);
        st.v_q51 = o.take<uint8_t>(rows * xolotl::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_hybrid) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
xolotl::kernels::QsaAttnPools pools_of(const xolotl::kernels::KvHostPools& h, const int32_t* table) {
    xolotl::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4; p.k_q80 = h.k_q80; p.v_q51 = h.v_q51;
    p.page_table = table;
    return p;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is a large part of what a prompt token costs, which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// the tokens one native product runs at once, and the widest row count it has: its FP32 products' buffer
constexpr int64_t kNativeTokens = 1024;
// the int8 products' activation plane; a pack with native Q8_0 dense rounds them per 32 values instead
// (prefill/q8_gemm.hpp), whose fp32 block scales take more room than the per-token ones
size_t act_plane_bytes(size_t T, bool native_dense) {
    const size_t i8b = i8::plane_bytes((int64_t) T, D);
    return native_dense ? std::max(i8b, q8::act_bytes((int64_t) T, D)) : i8b;
}
size_t native_floats() { return (size_t) (kNativeTokens * std::max({C, 2 * ZV, N, SFF})); }
uint64_t gdn_set_bytes(size_t T, bool native_dense) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * C, ok); a.take<uint16_t>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok); a.take<uint16_t>(T * ZV, ok);
    if (native_dense) a.take<uint16_t>(T * ZV, ok);   // the norm's rows for a native out projection
    return a.used;
}
// the hyper-connection's rows kept between halves: the bottleneck, and with BF16 matrices the gated rows, the
// bottleneck's BF16 image and the normed rows' BF16 image.  The hc read that ends a MoE half also sums the MoE
// combine's inputs (Dm, the slots, the router weights, the shared expert's rows, all in the MoE set), so the rows
// that read writes (the normed rows' image) sit past the MoE set; the rest is written only after it.
uint64_t hc_set_bytes(size_t T, bool hc_bf16, uint64_t moe_bytes) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * LR, ok);
    if (hc_bf16) { a.take<float>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    Alloc x; x.count_only = true;
    if (hc_bf16) x.take<uint16_t>(T * D, ok);
    Alloc e; e.count_only = true;
    e.take<float>(T * N, ok);   // the embedding rows (before the first layer), over the same bytes
    return std::max({a.used, e.used, hc_bf16 ? moe_bytes + x.used : 0});
}
// The QSA layer's rows in BF16 and the attention without an FP32 output: the default int8 / FP16 KV (no rotation, no
// hybrid, no Q4 or K8V5 pools) or NVFP4 on the union kernels' geometry.  The other KV forms keep the FP32 rows and the decode
// kernels' fallbacks.
bool qsa_bf16_layout(const core::SessionState& ss, const xolotl::kernels::QsaShapes& s, int64_t cap) {
    const core::QsaState& q = ss.qsa_states[ss.qsa_primary()];
    const bool fp4_ok = q.kv_fp4 && !q.kv_hybrid && !q.kv_k8v5 &&
                        xolotl::kernels::qsa_prompt_union_nvfp4_ready() &&
                        (q.kv_mode == 1 ||
                         (q.k_q4 && q.v_q4 && (((uintptr_t) q.k_q4 | (uintptr_t) q.v_q4) & 15) == 0));
    const bool kv_ok = (!q.kv_rot && !q.kv_hybrid && !q.kv_q4 && !q.kv_k8v5) || fp4_ok;
    return kv_ok && s.head_dim == 256 && s.n_head == 8 * s.n_head_kv &&
           s.n_head_kv == 2 && s.idx_block == 4 && cap > 0 && cap <= 4 * 513;
}
// The bytes of `attn`: the attention's FP32 rows, or on the BF16 path (`bf`) the union tiles; in both the partitioned
// select's candidates, of at least kSelectSlice queries at the capacity's depth.  A short chunk at a long context
// then selects in full launches (that many queries of more than 16 partitions fill a card) instead of a few queries
// at a time.
constexpr int64_t kSelectSlice = 64;
uint64_t qsa_attn_bytes(size_t T, int64_t max_blocks, bool bf) {
    const uint64_t rows = bf ? std::max<uint64_t>((uint64_t) T * ZV * sizeof(uint16_t),
                                                   xolotl::kernels::qsa_prompt_union_scratch_bytes((int64_t) T) + 512)
                             : (uint64_t) T * ZV * sizeof(float);
    return std::max(rows, xolotl::kernels::qsa_block_topk_part_scratch_bytes(std::min<int64_t>((int64_t) T, kSelectSlice),
                                                                              max_blocks));
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const xolotl::kernels::QsaShapes& s, bool bf) {
    Alloc a; a.count_only = true; bool ok = true;
    if (bf) {
        a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 512, ok); a.take<uint16_t>(T * 2 * ZV, ok); a.take<uint16_t>(T * ZV, ok);
        a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<uint8_t>(qsa_attn_bytes(T, max_blocks, true), ok);
        a.take<uint16_t>(T * ZV, ok);
        a.take<int32_t>(T * (size_t) cap, ok);
        a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
        return a.used;
    }
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 2 * ZV, ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * IDXD, ok); a.take<float>(T * IDXQ, ok); a.take<uint8_t>(qsa_attn_bytes(T, max_blocks, false), ok);
    a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * xolotl::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        // Prefill::peer_memory calls mmq_plan() during cache sizing before sync_dims(g) updates N/FF.
        const auto& sh = xolotl::models::qwen4exp::active_shape();
        const int64_t plan_n = sh.embd;
        const int64_t plan_ff = lay.native && !lay.fmt.empty() ? lay.fmt[0].n_ff : sh.ff;
        const bool on = mmq::built();
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = layers <= 0;
        for (int64_t l = 0; l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? lay.fmt[(size_t) l].up_type : 42;
            // a tile on every GPU for these shapes (gate+up: 1280 rows, or 640 each when their types differ; down: N
            // rows), else the FP16 path
            if (lay.native && gt == 46 && ut == 46 && dt == 46 && lay.fmt[(size_t) l].n_embd == plan_n &&
                lay.fmt[(size_t) l].n_ff == plan_ff) {
                if (p.mx8.empty()) p.mx8.assign(p.layer.size(), 0);
                p.mx8[(size_t) l] = 1;
                p.mx8_any = true;
                continue;
            }
            if (!on) {   // no MMQ build: the FP16 path
                p.fallback = true;
                continue;
            }
            if (!mmq::fits(gt, ut == gt ? 2 * plan_ff : plan_ff) || !mmq::fits(ut, plan_ff) || !mmq::fits(dt, plan_n)) {
                // Q6_K experts never take the FP16 path: a build without their MMQ instance refuses the pack
                if (gt == 14 || dt == 14) {
                    xolotl::log::error("xolotl", "prefill: layer %lld has Q6_K experts and no MMQ kernel takes them", (long long) l);
                    std::exit(1);
                }
                p.fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::gu_slot_bytes(gt, ut, plan_ff, plan_n));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, plan_n, plan_ff));
        }
        return p;
    }();
    return plan;
}
// The scale slots of a group buffer (see MMQ_SCALES)
float* grp_scales(uint8_t* grp_d) { return (float*) (grp_d + MMQ_GROUP * mmq_plan().d_max + MMQ_TAIL); }
// A layout whose chunks run the fused experts (a streamed chunk of stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: far less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
// An NVFP4 pack's prompt experts run on the FP4 tensor cores: the activation planes, token scales and tile tables sit
// in Xq (the layer's token planes) and Hq (H planes).
bool fp4_pack() {
    static const bool any = [] {
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt)
            if (f.gu_type == GGML_TYPE_NVFP4 && f.d_type == GGML_TYPE_NVFP4 && f.tail != 0) return true;
        return false;
    }();
    return any;
}
size_t fp4_x_bytes(size_t tokens, int64_t /*ne*/) {
    return al256(fp4::token_bytes((int64_t) tokens, N)) + al256(tokens * sizeof(float));
}
size_t fp4_h_bytes(size_t rows) {
    return al256(fp4::a4_bytes((int64_t) rows, FF, MMQ_GROUP)) + al256(fp4::scale_count((int64_t) rows, MMQ_GROUP) * 4) +
           al256((size_t) 2 * (MMQ_GROUP + 1) * 4);
}
// Every layer's experts are NVFP4 on the FP4 path, so a chunk of FP4_MIN_TOKENS or more never runs MMQ.
bool fp4_every_layer() {
    static const bool all = [] {
        const auto& lay = xolotl::kernels::cpu::expert_layout();
        const MmqPlan& mp = mmq_plan();
        if (!lay.native || lay.fmt.empty() || !mp.any || mp.layer.size() < lay.fmt.size()) return false;
        for (size_t l = 0; l < lay.fmt.size(); ++l)
            if (!mp.layer[l] || lay.fmt[l].gu_type != GGML_TYPE_NVFP4 || lay.fmt[l].d_type != GGML_TYPE_NVFP4 ||
                lay.fmt[l].tail == 0)
                return false;
        return true;
    }();
    return all;
}
// GPU-grouped host-sync-free flat NVFP4 layout: holds BF16 H and FP4 H planes for all T * K rows (eliminating per-layer
// cudaStreamSynchronize and CPU scatter while still shrinking total MoE scratch by removing unused GU & tiled Xq).
bool fp4_fused_layout(size_t T, bool src) {
    return src && fused::built() && fp4::batch_supported() && !fused_ring() && fp4_every_layer() && ring_slots(T) > STAGE &&
           (int64_t) T >= std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS);
}
// Rows of GU and H a group's products hold at once.  The FP4 path indexes them by the group's own rows and splits a
// group above this cap (an expert has at most T rows); a chunk below FP4_MIN_TOKENS runs MMQ, which indexes them by
// the layer's absolute row, so the cap also covers that chunk's rows.
size_t group_rows_cap(size_t T) {
    if (!(fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS)) return T * K;
    return std::min(T * K, std::max(T, (size_t) (FP4_MIN_TOKENS - 1) * K));
}
// The floats of Dm, the down products' rows.  The flat FP4 path's TMA down writes BF16 slot rows (T * K of N) and the
// slots' assignment table after them (expert_fp4.cpp); a chunk below the streamed walk's size runs MMQ's FP32 rows.
size_t dm_floats(size_t T, bool fp4_fused) {
    if (!fp4_fused || !fp4::tma_fits((int) N, (int) FF)) return T * K * N;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, std::max<int64_t>(stream_all_min(), FP4_MIN_TOKENS) - 1);
    const size_t bf16_rows = al256(T * K * N * sizeof(uint16_t)) + al256(T * K * sizeof(int32_t));
    return std::max<size_t>(ts * K * N, (bf16_rows + 3) / 4);
}
MoeBufs moe_bufs_mmq(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    if (fp4_fused) {
        // MMQ runs only on chunks below FP4_MIN_TOKENS (fp4_fused_layout guarantees fp4_every_layer());
        // chunks in [FP4_MIN_TOKENS, stream_all_min()) run Group::compute_fp4 using fp4_x_bytes/fp4_h_bytes/gr.
        const size_t qt = (size_t) std::min<int64_t>((int64_t) T, FP4_MIN_TOKENS - 1);
        const size_t gr = group_rows_cap(T);
        const size_t grp_b = al256(fused::group_bytes((int64_t) (T * K), (int) n_expert)) +
                             al256(3 * (size_t) (n_expert + 1) * sizeof(int32_t));
        const size_t gu_f = std::max<size_t>(qt * K * 2 * FF, (grp_b + 3) / 4);
        const size_t h_f = std::max({qt * K * FF, gr * FF, (T * K * FF * sizeof(uint16_t) + 3) / 4});
        const size_t xq = std::max<size_t>(mmq::q8_bytes((int64_t) (qt * K), N), fp4_x_bytes(T, n_expert));
        const size_t hq_fused = al256(fp4::a4_bytes((int64_t) (T * K), FF, (int) n_expert)) +
                                al256(fp4::scale_count((int64_t) (T * K), (int) n_expert) * sizeof(float));
        const size_t hq = std::max({mmq::q8_bytes((int64_t) (qt * K), FF), fp4_h_bytes(gr), hq_fused});
        return {gu_f, h_f, xq, hq};
    }
    if (!fused) {
        // MMQ's int8 planes are only needed for rows a chunk below FP4_MIN_TOKENS runs; the FP4 planes cover the rest
        const size_t qt = fp4_every_layer() && (int64_t) T >= FP4_MIN_TOKENS ? (size_t) (FP4_MIN_TOKENS - 1) : T;
        const size_t gr = group_rows_cap(T);
        size_t xq = mmq::q8_bytes((int64_t) (qt * K), N), hq = mmq::q8_bytes((int64_t) (qt * K), FF);
        if (fp4_pack()) { xq = std::max(xq, fp4_x_bytes(T, n_expert)); hq = std::max(hq, fp4_h_bytes(gr)); }
        return {gr * 2 * FF, gr * FF, xq, hq};
    }
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    return {std::max(ts * K * 2 * FF, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max(ts * K * FF, (fused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
// The MXFP8 path's share of the buffers (Mx8Ptrs): bytes of Xq and Hq, floats of GU and H.
MoeBufs mx8_bufs(size_t T, int64_t n_expert) {
    const size_t hq = al256(mxfp8::act_bytes((int64_t) (T * K), FF)) + al256(mxfp8::kTableMax * sizeof(unsigned long long)) +
                      al256((mxfp8::kTableMax + 1) * sizeof(int32_t));
    return {(fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4, T * K * FF,
            al256(mxfp8::act_bytes((int64_t) T, N)), hq};
}
Mx8Ptrs mx8_ptrs(void* xq, float* h, void* hq, void* gu, int64_t T) {
    Mx8Ptrs p;
    p.xa = xq;
    p.hf = h;
    p.ha = hq;
    uint8_t* t = (uint8_t*) hq + al256(mxfp8::act_bytes(T * K, FF));
    p.blobs = (unsigned long long*) t;
    p.blk_off = (int32_t*) (t + al256(mxfp8::kTableMax * sizeof(unsigned long long)));
    p.grp = gu;
    return p;
}
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    MoeBufs b = moe_bufs_mmq(T, n_expert, fused, fp4_fused);
    if (mmq_plan().mx8_any) {
        const MoeBufs x = mx8_bufs(T, n_expert);
        b = {std::max(b.gu, x.gu), std::max(b.h, x.h), std::max(b.xq, x.xq), std::max(b.hq, x.hq)};
    }
    return b;
}
Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t /*n_expert*/) {
    Fp4Ptrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    const size_t hrows = group_rows_cap((size_t) T);
    p.gsh = (float*) (h + al256(fp4::a4_bytes((int64_t) hrows, FF, MMQ_GROUP)));
    p.toh = (int32_t*) ((uint8_t*) p.gsh + al256(fp4::scale_count((int64_t) hrows, MMQ_GROUP) * 4));
    p.rel = p.toh + (MMQ_GROUP + 1);
    return p;
}
Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert) {
    Fp4FusedPtrs p;
    uint8_t* x = (uint8_t*) xq;
    p.a4x = x;
    p.gsx = (float*) (x + al256(fp4::token_bytes(T, N)));
    uint8_t* h = (uint8_t*) hq;
    p.a4h = h;
    p.gsh = (float*) (h + al256(fp4::a4_bytes(T * K, FF, (int) n_expert)));
    p.grp = gu;
    uint8_t* g = (uint8_t*) gu + al256(fused::group_bytes(T * K, (int) n_expert));
    p.tile_off = (int32_t*) g;
    p.blk_off = p.tile_off + (n_expert + 1);
    p.blk_gate = p.blk_off + (n_expert + 1);
    return p;
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, fp4_fused);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(dm_floats(T, fp4_fused), ok); a.take<uint16_t>(T * SFF, ok);
    a.take<uint16_t>(T * SFF, ok); a.take<uint16_t>(T * N, ok); a.take<float>(T, ok);
    if (mp.any || mp.mx8_any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    return a.used;
}

}

bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.R = o.take<float>(T * D, ok);
    m.Rb = (uint16_t*) m.R;
    m.inj = o.take<float>(T * HC, ok);
    m.grs = o.take<float>(T * HC, ok);   // the row scales: written by the hc read, read by the next mix
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok); m.bo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * xolotl::kernels::kStepCount, ok);
    // the int8 image of a product's activations (prefill/i8_gemm.hpp), as wide as the widest product input
    m.act_i8 = o.take<uint8_t>(act_plane_bytes(T, m.g->native_dense), ok);
    m.gemm.bind_i8(m.act_i8, act_plane_bytes(T, m.g->native_dense));
    if (m.g->native_dense || m.g->bf16_dense) {   // native GGUF blocks' and BF16 matrices' FP32 products
        m.nat = o.take<float>(native_floats(), ok);
        m.gemm.bind_native(m.nat, (int64_t) native_floats());
    }
    xolotl::kernels::QsaShapes s = xolotl::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    m.cap = xolotl::kernels::qsa_selection_width(xolotl::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    m.qsa_bf16 = qsa_bf16_layout(ss, s, m.cap);
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        const bool fp4_fz = fp4_fused_layout(T, m.src != nullptr);
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, fp4_fz);
        // the indexer's scores take as many queries a call as the region holds anyway (at least 256, at most 4096):
        // fuller grids for the scorer and the top-k, no extra memory; the ids do not depend on the batch
        const uint64_t moe_bytes = moe_set_bytes(T, m.g->n_expert, fz, fp4_fz);
        uint64_t others = std::max({gdn_set_bytes(T, m.g->native_dense), moe_bytes, hc_set_bytes(T, m.g->hc_bf16, moe_bytes)});
        // the FP32 form's bytes with the scores of as many queries as the BF16 form ends up with
        const auto fine_bytes = [&](int64_t sel) {
            return g_fine_rows && m.qsa_bf16 ? qsa_set_bytes(T, m.cap, m.max_blocks, sel, m.attn_batch, s, false) : 0;
        };
        others = std::max(others, fine_bytes(256));
        m.sel_batch = 256;
        while (m.sel_batch * 2 <= std::min<int64_t>(4096, ((int64_t) T + 255) / 256 * 256) &&
               qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch * 2, m.attn_batch, s, m.qsa_bf16) <= others &&
               fine_bytes(m.sel_batch * 2) <= others)
            m.sel_batch *= 2;
        const uint64_t region = std::max(others, qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, m.qsa_bf16));
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        {
            // the hyper-connection's rows are only live between one half's end and the next half's mix, when the
            // region holds no scratch, and the embedding rows before the first layer's: they sit at its start, except
            // the normed rows' image, written by the hc read that still sums the MoE set's rows (hc_set_bytes)
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.lo = h.take<float>(T * LR, ok);
            if (m.g->hc_bf16) {
                m.gated = h.take<float>(T * D, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
                Alloc x;
                x.base = base + moe_bytes; x.cap = region - moe_bytes; x.owned = &m.owned;
                m.xn16 = x.take<uint16_t>(T * D, ok);
            }
            Alloc e;
            e.base = base; e.cap = region; e.owned = &m.owned;
            m.emb = e.take<float>(T * N, ok);
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<uint16_t>(T * C, ok); m.z = a.take<uint16_t>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.gdn_work = a.take<uint8_t>(gdn_work_bytes((int64_t) T, (int) HV), ok);
        m.y = a.take<uint16_t>(T * ZV, ok);
        if (m.g->native_dense) m.yn = a.take<uint16_t>(T * ZV, ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        const bool both = m.qsa_bf16 && g_fine_rows;
        for (Impl::QsaPlaces& p : m.qsa_places) p = {};
        const auto places = [&](Alloc& z, bool bf) {
            Impl::QsaPlaces& p = m.qsa_places[bf ? 1 : 0];
            p.held = true;
            p.idx_raw = z.take<float>(T * IDXD, ok); p.q_idx = z.take<float>(T * IDXQ, ok);
            p.attn_bytes = qsa_attn_bytes(T, m.max_blocks, bf);
            p.attn = (float*) z.take<uint8_t>(p.attn_bytes, ok); p.attn_h = z.take<uint16_t>(T * ZV, ok);
            p.sel_ids = z.take<int32_t>(T * (size_t) m.cap, ok);
            p.sel_scores = z.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        };
        if (m.qsa_bf16) {
            m.Kb = b.take<uint16_t>(T * 512, ok); m.Vb = b.take<uint16_t>(T * 512, ok);
            m.Qfb = b.take<uint16_t>(T * 2 * ZV, ok); m.qb = b.take<uint16_t>(T * ZV, ok);
            places(b, true);
        }
        if (!m.qsa_bf16 || both) {   // the two forms over the same bytes: a run uses one
            Alloc f;
            f.base = base; f.cap = region; f.owned = &m.owned;
            m.Kc = f.take<float>(T * 512, ok); m.Vc = f.take<float>(T * 512, ok); m.Qf = f.take<float>(T * 2 * ZV, ok);
            m.q = f.take<float>(T * ZV, ok);
            places(f, false);
            m.attn_scratch = f.take<float>((size_t) m.attn_batch * xolotl::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        }
        m.use_rows(m.qsa_bf16);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(dm_floats(T, fp4_fz), ok);
        m.sgate = c.take<uint16_t>(T * SFF, ok); m.sup = c.take<uint16_t>(T * SFF, ok);
        m.shared = c.take<uint16_t>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any || mp.mx8_any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok); m.dq_d[i] = o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any || mmq_plan().mx8_any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) xolotl::kernels::ple_hc_dim(), ok);
    take_stage(o, ss, s, m.stage, ok);
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
float* Prefill::Impl::mixed32(int64_t T, void* stream) {
    if (!mixed32_ok) {
        h_to_f(mixed_h, mixed, T * N, stream);
        mixed32_ok = true;
    }
    return mixed;
}

void Prefill::set_stream_all_min(int64_t tokens) { g_stream_all_min = tokens; }
void Prefill::set_fine_rows(bool available) { g_fine_rows = available; }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_cpu_share(double share) { impl_->cpu_share_now = std::max(0.0, std::min(share, 1.0)); }
void Prefill::set_ring_depth(int slots) { g_ring_depth = std::max(STAGE + 1, std::min(slots, kPrefillRingDeep)); }
int Prefill::ring_depth() const { return impl_->ring; }
double Prefill::pinned_share() { return g_pinned_share; }

namespace { constexpr uint64_t kSizingSlack = 8u << 20; }   // alignment slack of a borrowed region

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk) {
    // the same allocation sequence as `init`, counted
    sync_dims(g);
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: R, inj, the row scales, mixed, mixed_bf, mixed_h, bo, steps, the int8
    // activations (the other hyper-connection rows live in the region).
    f(T * D);
    f(T * HC); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * xolotl::kernels::kStepCount, ok);
    o.take<uint8_t>(act_plane_bytes(T, g.native_dense), ok);
    if (g.native_dense || g.bf16_dense) f(native_floats());
    xolotl::kernels::QsaShapes s = xolotl::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    const int64_t cap = xolotl::kernels::qsa_selection_width(xolotl::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const bool bf_rows = qsa_bf16_layout(ss, s, cap);
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T, g.native_dense), qsa_set_bytes(T, cap, max_blocks, 256, 32, s, bf_rows),
                                       bf_rows && g_fine_rows ? qsa_set_bytes(T, cap, max_blocks, 256, 32, s, false) : 0,
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, true), fp4_fused_layout(T, true)),
                                       hc_set_bytes(T, g.hc_bf16, moe_set_bytes(T, g.n_expert, fused_layout(T, true), fp4_fused_layout(T, true)))}), ok);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any || mmq_plan().mx8_any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES, ok);
    }
    for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    f(T * N);
    f((size_t) xolotl::kernels::ple_hc_dim());
    xolotl::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + kSizingSlack;
}

bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                          uint64_t* used, uint64_t* capacity) {
    sync_dims(g);
    Prefill p;
    Impl& m = *p.impl_;
    m.g = &g;
    m.ss = &ss;
    m.src = with_source ? reinterpret_cast<core::ExpertSource*>(alignof(std::max_align_t)) : nullptr;   // only tested for null
    const uint64_t cap = bytes_needed(g, ss, chunk) - kSizingSlack;   // the layout must fit the count itself
    bool ok = true;
    Alloc o;
    o.base = reinterpret_cast<uint8_t*>(uint64_t{1} << 20);   // never dereferenced
    o.cap = cap;
    o.owned = &m.owned;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    ok = p.carve((size_t) chunk, &o) && ok;
    // the hc read that ends a MoE half sums the combine's inputs while it writes the row scales and the normed rows'
    // image: those must not alias them
    const size_t T = (size_t) chunk;
    const bool fp4_fz = fp4_fused_layout(T, m.src != nullptr);
    const auto span = [](const void* p, size_t bytes) {
        return std::pair<uintptr_t, uintptr_t>{(uintptr_t) p, (uintptr_t) p + (p != nullptr ? bytes : 0)};
    };
    const std::pair<uintptr_t, uintptr_t> written[] = {span(m.grs, T * HC * 4), span(m.xn16, T * D * 2)};
    const std::pair<uintptr_t, uintptr_t> read[] = {span(m.w, T * K * 4), span(m.slot_dev, T * K * 4),
                                                    span(m.Dm, dm_floats(T, fp4_fz) * 4), span(m.shared, T * N * 2),
                                                    span(m.sg, T * 4)};
    for (const auto& a : written)
        for (const auto& b : read)
            if (a.first < b.second && b.first < a.second) ok = false;
    if (used) *used = o.used;
    if (capacity) *capacity = cap;
    return ok && o.used <= cap;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }

}  // namespace xolotl::prefill
