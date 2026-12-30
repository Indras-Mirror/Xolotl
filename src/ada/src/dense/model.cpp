// src/dense/model.cpp - the dense stack's shared scratch and geometry checks.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/alloc_granule.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/pooled_kv.hpp"
#include "xolotl/core/vmm.hpp"
#include "internal.hpp"

#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/gdn_prompt.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/prefill/moe_fp4.hpp"
#include "xolotl/prefill/fp4_dense.hpp"
#include "xolotl/prefill/fp8_gemm.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/log.hpp"
#include "xolotl/vision/encoder_cuda.hpp"
#include "xolotl/vision/mmproj.hpp"

#include <algorithm>
#include <cstdlib>

namespace xolotl::dense {

Arena::~Arena() {
    if (base_ && owned_) cudaFree(base_);
}

void Arena::adopt(void* base, size_t bytes) {
    if (base_ && owned_) cudaFree(base_);
    base_ = static_cast<uint8_t*>(base);
    size_ = bytes;
    used_ = 0;
    owned_ = false;
}

bool Arena::reserve(size_t bytes) {
    if (base_ && owned_) cudaFree(base_);
    owned_ = true;
    base_ = nullptr;
    size_ = used_ = 0;
    if (bytes == 0) return true;
    if (cudaMalloc(&base_, bytes) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        return false;
    }
    size_ = bytes;
    return true;
}

void* Arena::take_bytes(size_t n) {
    const size_t at = (used_ + 255) & ~(size_t) 255;
    if (at + n > size_) return nullptr;
    used_ = at + n;
    return base_ + at;
}

int Geometry::gdn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Gdn); }
int Geometry::attn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Attention); }

std::string Geometry::check() const {
    if ((int) kinds.size() != n_layers || n_layers <= 0) return "the layer kinds do not cover the layers";
    if (n_embd % 256 || n_ff % 256) return "widths must be whole 256-value blocks";
    if (attn_layers() > 0) {
        if (head_dim != 256) return "attention heads must be 256 wide";
        if (n_kv <= 0 || n_head % n_kv || n_head / n_kv > kernels::kGqaMaxGroup) return "attention head grouping not supported";
        if (rope.rot <= 0 || rope.rot > head_dim || rope.rot % 2 || rope.rot / 2 > 64) return "rotary width not supported";
    }
    if (moe_experts > 0 && (moe_used <= 0 || moe_used > moe_experts || moe_used > 16 || moe_experts > 512 || moe_ff % 64 || n_embd % 64))
        return "routed experts: used 1-16 of at most 512, widths in 64-value blocks";
    if (gdn_layers() > 0) {
        if (!kernels::gdn_prompt_supported(gdn_state, gdn_k_heads, gdn_v_heads, gdn_conv)) return "GDN geometry not supported";
        if (!kernels::dec_gdn_rec_supported(n_embd)) return "GDN window kernel not built for this width";
    }
    return {};
}

namespace {

// bytes of the decode window's scratch
// the block drafter's rows in the window scratch
size_t block_scratch_floats(const Geometry& g, const BlockDrafter& bd, int rows) {
    if (!bd.present) return 0;
    const size_t W = (size_t) rows, AQ = (size_t) bd.n_head * bd.head_dim, KV = (size_t) bd.n_kv * bd.head_dim;
    return W * (3 * AQ + 2 * KV + bd.layers[0].conv_a.rows + g.n_embd + kernels::kLogprobStride + bd.rank + 3) +
           kernels::gqa_decode_scratch_floats(bd.window + 256, rows, bd.n_head, bd.head_dim) + 64 * 64;
}

int64_t widest_input(const Geometry& g) {
    const size_t AQ = (size_t) g.n_head * g.head_dim;
    return (int64_t) std::max<size_t>({(size_t) g.n_embd, (size_t) g.n_ff, (size_t) g.value_width(), AQ, 2 * (size_t) g.n_embd});
}
// a window's activation buffers for the widest input: the window gemm's bf16 rows, MMQ's q8_1 rows
size_t act_slot(const Geometry& g, int rows) {
    return (kernels::wgemm::act_bytes(widest_input(g)) * (rows / kernels::wgemm::kRows) + 255) / 256 * 256;
}
size_t q8_slot(const Geometry& g, int rows) { return (prefill::mmq::q8_bytes(rows, widest_input(g)) + 255) / 256 * 256; }

// The window gemm's split-K workspace for every call a window makes (forward.cpp): the groups and each matrix alone, in
// either format (a superset is harmless).
void wgemm_need(const Geometry& g, int rows, size_t& partial, size_t& tickets) {
    namespace wg = kernels::wgemm;
    const int64_t H = g.n_embd, AQ = (int64_t) g.n_head * g.head_dim, KV = (int64_t) g.n_kv * g.head_dim;
    const int64_t C = g.conv_channels(), VD = g.value_width(), F = g.n_ff;
    struct Shape {
        int64_t rows[3];
        int n;
        int64_t K;
        wg::Epilogue epi;
    };
    std::vector<Shape> shapes = {{{2 * AQ, KV, KV}, 3, H, wg::Epilogue::Store}, {{2 * AQ}, 1, H, wg::Epilogue::Store},
                                 {{KV}, 1, H, wg::Epilogue::Store},          {{H}, 1, AQ, wg::Epilogue::Add},
                                 {{F, F}, 2, H, wg::Epilogue::SwiGLU},       {{F}, 1, H, wg::Epilogue::Store},
                                 {{H}, 1, F, wg::Epilogue::Add},             {{g.n_vocab}, 1, H, wg::Epilogue::Store},
                                 {{256}, 1, H, wg::Epilogue::Store},   // the block drafter's selector (its rank)
                                 {{kDraftVocab}, 1, H, wg::Epilogue::Store}};   // and its head's rows
    if (g.gdn_layers() > 0) {
        shapes.push_back({{C, VD}, 2, H, wg::Epilogue::Store});
        shapes.push_back({{C}, 1, H, wg::Epilogue::Store});
        shapes.push_back({{VD}, 1, H, wg::Epilogue::Store});
        shapes.push_back({{H}, 1, VD, wg::Epilogue::Add});
    }
    partial = tickets = 0;
    for (const Shape& sh : shapes)
        for (const wg::Format f : {wg::Format::F8, wg::Format::Nvfp4, wg::Format::Bf16}) {
            if (sh.K <= 0 || sh.K % 256 != 0) continue;
            wg::Call c;
            c.fmt = f;
            c.K = sh.K;
            c.n = sh.n;
            c.epi = sh.epi;
            bool ok = true;
            for (int i = 0; i < sh.n; ++i) {
                c.m[i].rows = sh.rows[i];
                ok = ok && sh.rows[i] > 0 && (f == wg::Format::F8 || sh.rows[i] % 128 == 0);
            }
            if (!ok || (f != wg::Format::Nvfp4 && sh.epi == wg::Epilogue::SwiGLU)) continue;
            size_t p, t;
            wg::workspace_need(c, p, t);
            partial = std::max(partial, p * (rows / wg::kRows));   // a batch window's row groups each have their own part
            tickets = std::max(tickets, t * (rows / wg::kRows));
        }
}

size_t window_bytes(const Geometry& g, const BlockDrafter& bd, int64_t max_context, int rows) {
    const size_t W = (size_t) rows, H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim;
    size_t f = 4 * W * H + W * g.value_width() + W * (2 * AQ + 2 * (size_t) g.n_kv * g.head_dim + 3 * AQ) + 3 * W * g.n_ff;
    if (g.attn_layers() > 0) f += kernels::gqa_decode_scratch_floats(max_context, rows, g.n_head);
    f += W * (2 * (size_t) g.conv_channels() + 2 * (size_t) g.gdn_v_heads) + (sizeof(BatchTable) + 3) / 4;
    f += (std::max<size_t>(1, (size_t) g.attn_layers()) * W * sizeof(kernels::AttnSegKv) + 3) / 4;
    f += (size_t) g.gdn_layers() * W * (2 * (size_t) g.conv_channels() + 2 * (size_t) g.gdn_v_heads);   // the rows until their commit
    f += W * 2 * H + kernels::row_logprobs_scratch_floats(rows, g.n_vocab) + W * g.value_width() + W * (size_t) g.n_vocab +
         W * kernels::kLogprobStride;
    f += block_scratch_floats(g, bd, rows);
    size_t wp, wt;
    wgemm_need(g, rows, wp, wt);
    return f * 4 + 2 * act_slot(g, rows) + q8_slot(g, rows) + (wp + wt + 1) * 4 + W * 4 * 6 + 78 * 256;
}

size_t chunk_bytes(const Geometry& g, size_t T = kChunk) {
    const size_t H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim, C = (size_t) g.conv_channels();
    const size_t VD = (size_t) g.value_width(), HV = (size_t) g.gdn_v_heads;
    const size_t widest = std::max<size_t>({H, (size_t) g.n_ff, VD, AQ});
    const size_t keep = 6 * T * H * 4 + H * 4 +
                        std::max(prefill::mmq::q8_bytes(T, (int64_t) widest), prefill::fp8::act_bytes(T, (int64_t) widest)) +
                        prefill::fp4_dense::act_bytes((int64_t) T, (int64_t) widest) + 2 * T * 4 + 5 * 256;
    const size_t gdn = g.gdn_layers() ? (T * C + 3 * T * VD + 4 * T * HV) * 4 + kernels::gdn_work_bytes(T, HV) : 0;
    const size_t attn = g.attn_layers() ? T * (2 * AQ + 2 * (size_t) g.n_kv * g.head_dim + 3 * AQ) * 4 +
                                              kernels::gqa_prompt_split_floats((int64_t) T, g.n_head, kAttnSplits) * 4
                                        : 0;
    const size_t ffn = 3 * T * g.n_ff * 4;
    return keep + std::max({gdn, attn, ffn}) + T * 4 * 6 + 32 * 256;
}

}  // namespace

bool attach_drafter(Model& m, std::string& err) {
    if (m.drafter_steps.empty()) return true;
    void* tmp = nullptr;
    bool ok = m.drafter_tmp == 0 || cudaMalloc(&tmp, m.drafter_tmp) == cudaSuccess;
    for (const auto& step : m.drafter_steps) ok = ok && step(tmp);
    if (tmp) cudaFree(tmp);
    m.drafter_steps.clear();
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) {
        err = m.o.arch + ": laying out the block drafter for decode windows failed";
        return false;
    }
    return true;
}

namespace {
// a cell of one attention layer, K and V: fp16 (format 0), int8 codes with their fp16 scales (1), NVFP4 codes with their
// E4M3 scales (2), or K8V5's rotated Q8_0 K and Q5_1 V blocks (3)
uint64_t cell_bytes(const Geometry& g, int kv) {
    const uint64_t hd = (uint64_t) g.head_dim;
    if (kv == 3) return (uint64_t) g.n_kv * (kernels::kv8_key_bytes(hd) + kernels::kv8_value_bytes(hd));
    return kv == 0 ? (uint64_t) g.n_kv * hd * 2 * 2
                   : (uint64_t) g.n_kv * (kernels::kv_code_bytes(hd, kv == 2) + kernels::kv_scale_bytes(hd, kv == 2)) * 2;
}
}  // namespace

int64_t resident_cells(int64_t max_context, int64_t kv_resident) {
    return kv_resident > 0 && kv_resident < max_context ? kv_resident : max_context;
}

uint64_t shared_bytes(const Geometry& g, int64_t max_context, int sessions, int kv, int64_t kv_resident) {
    const uint64_t stage = g.attn_layers() > 0 ? (uint64_t) (max_context - resident_cells(max_context, kv_resident)) * cell_bytes(g, kv) : 0;
    const uint64_t kv8 = g.attn_layers() > 0 && kv == 2 ? (uint64_t) max_context * cell_bytes(g, 1) : 0;
    return window_bytes(g, BlockDrafter{}, max_context, window_rows(sessions)) + chunk_bytes(g, kMinChunk) + stage + kv8 + (512ull << 20);
}

uint64_t session_host_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident) {
    return (uint64_t) (max_context - resident_cells(max_context, kv_resident)) * g.attn_layers() * cell_bytes(g, kv);
}

uint64_t session_layer_bytes(const Geometry& g, int il, int64_t max_context, int kv, int64_t kv_resident) {
    if (g.kinds[(size_t) il] == Mixer::Gdn) {
        const uint64_t C = (uint64_t) g.conv_channels();
        return 2 * ((uint64_t) g.gdn_state * g.gdn_v_heads * g.gdn_state + C * 3) * 4;
    }
    return (uint64_t) resident_cells(max_context, kv_resident) * cell_bytes(g, kv) + 4 * 256;
}

uint64_t session_bytes(const Geometry& g, int64_t max_context, bool mtp, int kv, int64_t kv_resident, int lb, int le) {
    uint64_t b = 64 * 256;
    for (int il = lb; il < (le > 0 ? le : g.n_layers); ++il) b += session_layer_bytes(g, il, max_context, kv, kv_resident);
    if (lb > 0) return b;
    const uint64_t drafter = mtp ? (uint64_t) max_context * cell_bytes(g, false) + ((uint64_t) (kWindow + 3) * g.n_embd + (uint64_t) kWindow * 64) * 4
                                 : 0;
    return b + drafter + (uint64_t) kWindow * g.n_vocab * 4;
}

int64_t last_cells(const Options& o) {
    return o.kv_resident > 0 && o.last_context > 0 && o.last_context <= o.kv_resident && o.last_context < o.max_context ? o.last_context : 0;
}

uint64_t sessions_bytes(const Geometry& g, const Options& o, bool mtp, int lb, int le) {
    const uint64_t n = (uint64_t) std::max(o.sessions, 1), full = session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident, lb, le);
    const int64_t own = last_cells(o);
    return own > 0 ? (n - 1) * full + session_bytes(g, own, mtp, o.kv_format(), 0, lb, le) : n * full;
}

uint64_t sessions_host_bytes(const Geometry& g, const Options& o) {
    return (uint64_t) (std::max(o.sessions, 1) - (last_cells(o) > 0 ? 1 : 0)) * session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident);
}

uint64_t block_session_bytes(const Geometry& g, const BlockDrafter& bd) {
    if (!bd.present) return 0;
    return bd.layers.size() * 2 * (uint64_t) (bd.window + 256) * bd.n_kv * bd.head_dim * 2 + (uint64_t) kWindow * (g.n_embd * 4 + 16) +
           64 * 256;
}

model::SplitSpec split_spec(const Geometry& g, const Options& o, const BlockDrafter& bd, const std::vector<uint64_t>& layer_weights,
                            uint64_t main_weights, int n_cards) {
    model::SplitSpec s;
    const bool mtp = o.drafter == Drafter::Mtp;
    // with the KV pool one conversation of the whole context counts: the slots beside it are made as the pool allows
    const uint64_t slots = o.kv_pool ? 1 : (uint64_t) std::max(o.sessions, 1);
    uint64_t layers = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const uint64_t per_slot = session_layer_bytes(g, il, o.max_context, o.kv_format(), o.kv_resident);
        s.layer.push_back((il < (int) layer_weights.size() ? layer_weights[(size_t) il] : 0) + slots * per_slot);
        layers += per_slot;
    }
    const uint64_t slot_rest = session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident) - layers +
                               (o.drafter == Drafter::Block ? block_session_bytes(g, bd) : 0);
    const uint64_t scratch = shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident);
    const uint64_t later = scratch + 2ull * kChunk * g.n_embd * 2;   // a later card: its scratch and the landing residuals
    s.fixed.assign((size_t) std::max(n_cards, 2), later);
    s.fixed[0] = main_weights + scratch + slots * slot_rest + stage_main_bytes(g, bd);
    return s;
}

Model::~Model() {
    if (pre_stream) cudaStreamDestroy(pre_stream);
    if (clear_stream) cudaStreamDestroy(clear_stream);
    if (pre_in) cudaEventDestroy(pre_in);
    if (pre_out) cudaEventDestroy(pre_out);
    for (cudaEvent_t e : pace)
        if (e) cudaEventDestroy(e);
    if (gate_side) cudaStreamDestroy(gate_side);
    if (gate_fork) cudaEventDestroy(gate_fork);
    if (gate_join) cudaEventDestroy(gate_join);
    if (ffn_side) cudaStreamDestroy(ffn_side);
    if (ffn_fork) cudaEventDestroy(ffn_fork);
    if (ffn_join) cudaEventDestroy(ffn_join);
    if (stage_side) cudaStreamDestroy(stage_side);
    if (stage_free) cudaEventDestroy(stage_free);
    if (stage_ready) cudaEventDestroy(stage_ready);
    for (void* p : owned) cudaFree(p);
    vision_detach();
    if (ws_done) cudaEventDestroy(ws_done);
    for (cudaEvent_t e : commit_ev)
        if (e) cudaEventDestroy(e);
}

bool Model::vision_attach(int tokens, std::string& err) {
    if (!encoder) {
        err = o.arch + ": started without --vision";
        return false;
    }
    const size_t need = encoder->arena_bytes(tokens);
    if (enc_arena && enc_bytes >= need) return true;
    vision_detach();
    if (cudaMalloc(&enc_arena, need) != cudaSuccess) {
        cudaGetLastError();
        enc_arena = nullptr;
        err = o.arch + ": no device memory for the image encoder (" + std::to_string((unsigned long long) (need >> 20)) + " MiB)";
        return false;
    }
    enc_bytes = need;
    if (!encoder->attach(enc_arena, enc_bytes, tokens, err)) {
        vision_detach();
        return false;
    }
    return true;
}

void Model::vision_detach() {
    if (!enc_arena) return;
    if (encoder) encoder->detach();
    cudaFree(enc_arena);
    enc_arena = nullptr;
    enc_bytes = 0;
}

bool Model::ready_products(std::string& err) {
    mmq = std::make_unique<prefill::mmq::Context>();
    mmq_chunk = std::make_unique<prefill::mmq::Context>();
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&pre_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&clear_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaEventCreateWithFlags(&pre_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pre_out, cudaEventDisableTiming) != cudaSuccess) {
        err = o.arch + ": creating the prompt stream failed";
        return false;
    }
    for (cudaEvent_t& e : pace)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = o.arch + ": creating the prompt stream failed";
            return false;
        }
    std::vector<const Layer*> all;
    for (const Layer& L : w.layers) all.push_back(&L);
    if (o.drafter == Drafter::Mtp) all.push_back(&w.mtp.layer);
    std::vector<const Linear*> ls = {&w.head};
    if (o.drafter == Drafter::Mtp) ls.push_back(&w.mtp.fc);
    if (o.drafter == Drafter::Block) {
        for (const Linear& l : w.dflash.fc) ls.push_back(&l);
        for (const BlockDrafter::Layer& D : w.dflash.layers)
            for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f})
                if (l->w) ls.push_back(l);
    }
    for (const Layer* Lp : all)
        for (const Linear* l : {&Lp->qkv, &Lp->z, &Lp->out, &Lp->q, &Lp->k, &Lp->v, &Lp->o, &Lp->gate, &Lp->up, &Lp->down})
            if (l->w) ls.push_back(l);
    for (const Linear* l : ls) {
        if (l->type == kTypeF8 || l->type == kTypeNvfp4Planes) continue;   // the window gemm's, not MMQ's
        if (!prefill::mmq::fits(l->type, l->rows)) {
            err = o.arch + ": the products have no tile for a " + std::to_string(l->rows) + "-row matrix";
            return false;
        }
        prefill::mmq::load(l->type, l->rows);
    }
    if (g.attn_layers() > 0) kernels::gqa_warmup();
    return true;
}

bool Model::ensure_chunk(std::string& err) {
    if (chunk_ready) return true;
    const Geometry& gg = g;
    // The full chunk, or on one card short of memory a smaller one, halved while its workspaces do not fit or leave less
    // than kChunkHeadroom for the decode windows' graphs. The layer and prompt splits size their hand-offs by kChunk.
    int rows = kChunk;
    for (;;) {
        const bool fits = pre_arena.reserve(chunk_bytes(gg, (size_t) rows));
        const bool fixed = split || prompt_split || rows <= kMinChunk;
        size_t free_b = 0, total_b = 0;
        if (fits && (fixed || (xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= kChunkHeadroom))) break;
        if (fixed) {
            err = o.arch + ": out of device memory for the prompt workspaces";
            return false;
        }
        pre_arena.reserve(0);
        rows /= 2;
    }
    if (rows < kChunk)
        xolotl::log::info("xolotl dense", "%s: prompt chunks of %d tokens (the device is short of memory for %d)", o.arch.c_str(),
                          rows, kChunk);
    chunk = rows;
    const size_t T = (size_t) rows, H = (size_t) gg.n_embd, AQ = (size_t) gg.n_head * gg.head_dim, C = (size_t) gg.conv_channels();
    const size_t VD = (size_t) gg.value_width(), HV = (size_t) gg.gdn_v_heads, KV = (size_t) gg.n_kv * gg.head_dim;
    const size_t widest = std::max<size_t>({H, (size_t) gg.n_ff, VD, AQ});
    ChunkScratch& b = cs;
    b.x = pre_arena.take<float>(T * H);
    b.xn = pre_arena.take<float>(T * H);
    b.tmp = pre_arena.take<float>(T * H);
    b.xq = pre_arena.take_bytes(std::max(prefill::mmq::q8_bytes(T, (int64_t) widest), prefill::fp8::act_bytes(T, (int64_t) widest)));
    b.tok = pre_arena.take<int32_t>(T);
    b.pos = pre_arena.take<int32_t>(3 * T);
    b.iota = pre_arena.take<int32_t>(T);
    b.bounds = pre_arena.take<int32_t>(2);
    if (o.drafter == Drafter::Mtp) {
        b.cat = pre_arena.take<float>(T * H);
        b.hn = pre_arena.take<float>((T + 1) * H);
    }
    if (o.drafter == Drafter::Block) b.dacc = pre_arena.take<float>(T * H);
    // the FP4 activations (fp4_dense) of the widest product input and their token scales
    b.a4 = pre_arena.take_bytes(prefill::fp4_dense::act_bytes((int64_t) T, (int64_t) widest));
    b.gs = pre_arena.take<float>(T);
    b.hmax = pre_arena.take<float>(T);
    const size_t phase = pre_arena.mark();
    if (gg.gdn_layers()) {
        b.qkv = pre_arena.take<float>(T * C);
        b.z = pre_arena.take<float>(T * VD);
        b.y = pre_arena.take<float>(T * VD);
        b.yn = pre_arena.take<float>(T * VD);
        b.gate = pre_arena.take<float>(T * HV);
        b.beta = pre_arena.take<float>(T * HV);
        b.ab = pre_arena.take<float>(T * 2 * HV);
        b.work = pre_arena.take_bytes(kernels::gdn_work_bytes(T, HV));
        pre_arena.rewind(phase);
    }
    if (gg.attn_layers()) {
        b.qfull = pre_arena.take<float>(T * 2 * AQ);
        b.k = pre_arena.take<float>(T * KV);
        b.v = pre_arena.take<float>(T * KV);
        b.qo = pre_arena.take<float>(T * AQ);
        b.ao = pre_arena.take<float>(T * AQ);
        b.ag = pre_arena.take<float>(T * AQ);
        b.attn_split = pre_arena.take<float>(kernels::gqa_prompt_split_floats((int64_t) T, gg.n_head, kAttnSplits));
        pre_arena.rewind(phase);
    }
    b.g = pre_arena.take<float>(T * gg.n_ff);
    b.u = pre_arena.take<float>(T * gg.n_ff);
    b.h = pre_arena.take<float>(T * gg.n_ff);
    if (!b.h || !b.x) {
        err = o.arch + ": the prompt workspaces do not fit their arena";
        return false;
    }
    prefill::mmq::iota(b.iota, (int64_t) T, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = o.arch + ": preparing the prompt kernels failed";
        return false;
    }
    chunk_ready = true;
    return true;
}

namespace {
// The bytes moe_scratch reserves for R rows.
size_t moe_scratch_bytes(const Geometry& g, size_t R, bool grouped) {
    grouped = grouped && !g.moe_exl3;
    const size_t E = (size_t) g.moe_experts, K = (size_t) g.moe_used, H = (size_t) g.n_embd;
    const size_t F = (size_t) g.moe_ff, P = R * K;
    const size_t floats = R * (E + 1) + P + P * H + (grouped ? P * 2 * F : 0);
    const size_t a4x = grouped ? prefill::fp4::token_bytes((int64_t) R, 2 * (int64_t) H) : 0;
    const size_t a4h = grouped ? prefill::fp4::a4_bytes((int64_t) P, 2 * (int64_t) F, (int) E) : 0;
    const size_t gsx = grouped ? R : 0, gsh = grouped ? prefill::fp4::scale_count((int64_t) P, (int) E) : 0;
    const size_t tile = R * H * 2 + P * F * 2 + P * 8 + (P + 3) * 4 +
                        (g.moe_exl3 ? kernels::exl3_expert_scratch_bytes((int64_t) P, (int64_t) H, (int64_t) F) : 0);
    return floats * 4 + 4 * P * 4 + 3 * (E + 1) * 4 + a4x + a4h + (gsx + gsh) * 4 + tile + 23 * 256;
}

// A routed-expert layer's scratch for R rows at a time; `grouped`: also the grouped FP4 products' buffers (a prompt chunk's).
bool moe_scratch(const Model& m, Arena& arena, MoeScratch& ms, size_t R, bool grouped) {
    const Geometry& g = m.g;
    grouped = grouped && !g.moe_exl3;
    const size_t E = (size_t) g.moe_experts, K = (size_t) g.moe_used, H = (size_t) g.n_embd;
    const size_t F = (size_t) g.moe_ff, P = R * K;
    const size_t a4x = grouped ? prefill::fp4::token_bytes((int64_t) R, 2 * (int64_t) H) : 0;
    const size_t a4h = grouped ? prefill::fp4::a4_bytes((int64_t) P, 2 * (int64_t) F, (int) E) : 0;
    const size_t gsx = grouped ? R : 0, gsh = grouped ? prefill::fp4::scale_count((int64_t) P, (int) E) : 0;
    if (!arena.reserve(moe_scratch_bytes(g, R, grouped))) return false;
    ms.logits = arena.take<float>(R * (E + 1));
    ms.idx = arena.take<int32_t>(R * K);
    ms.wgt = arena.take<float>(R * K);
    ms.y = arena.take<float>(P * H);
    if (grouped) {
        ms.gu = arena.take<float>(P * 2 * F);
        ms.a4x = arena.take_bytes(a4x);
        ms.a4h = arena.take_bytes(a4h);
        ms.gsx = arena.take<float>(gsx);
        ms.gsh = arena.take<float>(gsh);
    }
    ms.bounds = arena.take<int32_t>(E + 1);
    ms.tile_off = arena.take<int32_t>(E + 1);
    ms.blk_off = arena.take<int32_t>(E + 1);
    ms.tok = arena.take<int32_t>(P);
    ms.dst = arena.take<int32_t>(P);
    ms.exp = arena.take<int32_t>(P);
    ms.xh = arena.take<uint16_t>(R * H);
    ms.h16 = arena.take<uint16_t>(P * F);
    ms.ptr = arena.take<unsigned long long>(P);
    ms.start = arena.take<int32_t>(P + 2);
    ms.n_groups = arena.take<int32_t>(1);
    if (g.moe_exl3) ms.x3 = arena.take_bytes(kernels::exl3_expert_scratch_bytes((int64_t) P, (int64_t) H, (int64_t) F));
    return ms.n_groups != nullptr && (!g.moe_exl3 || ms.x3 != nullptr);
}
}  // namespace

uint64_t position_bytes(const Geometry& g, const Options& o) {
    int n_attn = 0;
    for (int il = o.layer_begin; il < (o.layer_end > 0 ? o.layer_end : g.n_layers); ++il)
        n_attn += g.kinds[(size_t) il] == Mixer::Attention;
    return (uint64_t) n_attn * cell_bytes(g, o.kv_format()) + (o.drafter == Drafter::Mtp ? cell_bytes(g, 0) : 0);
}

uint64_t pool_spare_bytes(const Options& o) { return o.vision ? (3ull << 29) : (1ull << 30); }

uint64_t start_scratch_bytes(const Geometry& g, const Options& o, const BlockDrafter& bd) {
    const int rows = window_rows(o.sessions);
    // one allocation each (the arenas and the cell buffers), as the start makes them
    const auto one = [](uint64_t bytes) { return core::cuda_malloc_bytes(bytes); };
    uint64_t b = one(window_bytes(g, o.drafter == Drafter::Block ? bd : BlockDrafter{}, o.max_context, rows)) + one(chunk_bytes(g));
    if (g.moe_experts > 0) b += one(moe_scratch_bytes(g, (size_t) moe_tile_rows(g), true)) + one(moe_scratch_bytes(g, (size_t) rows, false));
    if (const int64_t kept = resident_cells(o.max_context, o.kv_resident); kept < o.max_context && g.attn_layers() > 0)
        b += one((uint64_t) (o.max_context - kept) * cell_bytes(g, o.kv_format()));
    if (o.kv_fp4 && g.attn_layers() > 0) b += one((uint64_t) o.max_context * cell_bytes(g, 1));
    return b;
}

uint64_t q8_planes_bytes(int type, int64_t rows, int64_t cols) {
    return type == 8 && cols % 256 == 0 && rows > 0 ? (uint64_t) rows * (uint64_t) cols / 32 * 34 : 0;
}

int64_t mtp_head_rows(int head_type, int64_t head_rows, int64_t n_vocab) {
    return (head_type == kTypeF8 || head_type == kTypeNvfp4Planes) && head_rows > kMtpVocab ? kMtpVocab : n_vocab;
}

namespace {
// with the KV pool: one position's cells across the session's caches, and the device memory the pool may take now (what is
// left past the reserve, the prompt workspaces still to be placed, and a spare for what the engine allocates later: the
// batch windows' graphs, the image encoder's per-request buffers)
uint64_t pool_position_bytes(const Model& m) { return position_bytes(m.g, m.o); }
uint64_t pool_room(const Model& m, uint64_t reserve) {
    size_t free_b = 0, total_b = 0;
    core::gpu_mem_info(&free_b, &total_b);
    const uint64_t spare = reserve + pool_spare_bytes(m.o) + (m.chunk_ready ? 0 : chunk_bytes(m.g));
    return free_b > spare ? free_b - spare : 0;
}
}  // namespace

std::vector<uint64_t> pool_cells(const Geometry& g, const Options& o) {
    const uint64_t kv_row = (uint64_t) g.n_kv * g.head_dim;   // one cell's values
    std::vector<uint64_t> per;
    for (int il = o.layer_begin; il < (o.layer_end > 0 ? o.layer_end : g.n_layers); ++il) {
        if (g.kinds[(size_t) il] != Mixer::Attention) continue;
        if (o.kv_k8v5) per.insert(per.end(), {kernels::kv8_key_bytes(kv_row), kernels::kv8_value_bytes(kv_row)});
        else if (o.kv_quantized())
            per.insert(per.end(), {kernels::kv_code_bytes(kv_row, o.kv_fp4), kernels::kv_code_bytes(kv_row, o.kv_fp4),
                                   kernels::kv_scale_bytes(kv_row, o.kv_fp4), kernels::kv_scale_bytes(kv_row, o.kv_fp4)});
        else per.insert(per.end(), {kv_row * 2, kv_row * 2});
    }
    if (o.layer_begin == 0 && o.drafter == Drafter::Mtp) per.insert(per.end(), {kv_row * 2, kv_row * 2});
    return per;
}

core::KvFloorShape kv_floor_shape(const Geometry& g, const Options& o, const BlockDrafter& bd, uint64_t gran) {
    const bool head = o.layer_begin == 0, mtp = head && o.drafter == Drafter::Mtp;
    // the first session's own region (make_session: with the pool its arena is a fixed region of it) and a position's cells
    // side by side, each cache at a 16-byte offset
    const uint64_t own = session_bytes(g, 0, mtp, o.kv_format(), o.kv_resident, o.layer_begin, o.layer_end) +
                         (head && o.drafter == Drafter::Block ? block_session_bytes(g, bd) : 0);
    uint64_t stride = 0;
    for (const uint64_t c : pool_cells(g, o)) stride += (c + 15) & ~(uint64_t) 15;
    const int64_t ctx = o.max_context;
    core::KvFloorShape s;
    s.plan.slots = std::max(o.sessions, 1);
    s.plan.context = ctx;
    s.plan.conv = [own, stride, ctx, gran](int64_t p) {
        return core::kv_pages(own, gran) + core::kv_pages((uint64_t) std::min(p, ctx) * stride, gran);
    };
    return s;
}

namespace {
// with the KV pool: what one conversation of p positions takes from the pool, its pages and its window graphs
uint64_t pool_conv_bytes(const Model& m, int64_t p) {
    return kv_floor_shape(m.g, m.o, m.w.dflash, core::vmm::supported() ? core::vmm::granularity() : 0).plan.conv(p) + kSessionGraphs;
}
}  // namespace

bool room_for_session(Model& m, uint64_t reserve) {
    if (!m.o.kv_pool) return true;
    const core::OnDevice on(m.dev);
    return pool_room(m, reserve) >= pool_conv_bytes(m, m.o.max_context);
}

bool size_kv_pool(Model& m, uint64_t reserve, std::string& err) {
    if (!m.o.kv_pool) return true;
    const core::OnDevice on(m.dev);
    if (!m.ensure_chunk(err)) return false;   // the prompt workspaces before the pool takes what is left
    const uint64_t budget = pool_room(m, reserve);
    const uint64_t pos_bytes = pool_position_bytes(m);
    const core::KvFloorPlan one{1, m.o.max_context, [&](int64_t p) { return pool_conv_bytes(m, p); }};
    if (err = core::kv_pool_context_refusal("", one, budget); !err.empty()) return false;
    m.kv_pool.pool.set_budget(budget);
    // the floor, sized for the slots asked (a full floor of fewer slots would run with less than asked), beside each running
    // slot's window graphs, which the pool counts beside its pages
    if (m.o.kv_floor != 0) {
        const core::KvFloorShape shape = kv_floor_shape(m.g, m.o, m.w.dflash, core::vmm::supported() ? core::vmm::granularity() : 0);
        if (!core::hold_kv_floor(m.kv_pool, m.o.kv_floor, shape, budget, err, true) ||
            !core::check_kv_floors({{&m.kv_pool, (uint64_t) shape.plan.slots * kSessionGraphs}}, err))
            return false;
    }
    xolotl::log::info("xolotl dense", "KV pool: %.2f GiB for the running slots' own buffers (%.0f MiB each at least) and cells, %lld positions in all (%.1f KiB each)",
                      (double) budget / 1073741824.0, (double) pool_conv_bytes(m, 1) / 1048576.0,
                      (long long) (budget / std::max<uint64_t>(pos_bytes, 1)), (double) pos_bytes / 1024.0);
    return true;
}

ModelPtr make_model(const Geometry& g, const Weights& w, const Options& o, std::string& err) {
    ModelPtr m(new Model());
    cudaGetDevice(&m->dev);
    m->home = m->dev;
    m->g = g;
    m->w = w;
    m->o = o;
    m->rows = window_rows(o.sessions);
    m->batch.set_slots(o.sessions);
    if (const std::string e = g.check(); !e.empty()) {
        err = o.arch + ": " + e;
        return nullptr;
    }
    // the adapter refuses these at its flags; a caller of this stack that skips them gets the reason here, not cells
    // misread: the write's Hadamard transform and kv4_to_int8 take a head as one transform's width, the format lives in
    // the int8 buffers, and streamed cells are only ever read as int8
    if (o.kv_fp4 && (g.head_dim != 256 || !o.kv_int8 || o.kv_resident > 0)) {
        err = o.arch + ": --kv nvfp4 needs 256-wide heads, the int8 buffers (kv_int8) and every cell on the card (no --kv-resident)";
        return nullptr;
    }
    if (o.kv_k8v5 && (g.head_dim != 256 || o.kv_resident > 0)) {
        err = o.arch + ": --kv k8v5 needs 256-wide heads (the Hadamard transform) and every cell on the card (no --kv-resident)";
        return nullptr;
    }
    if (cudaEventCreateWithFlags(&m->ws_done, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        err = o.arch + ": creating the workspace sync event failed";
        return nullptr;
    }
    m->commit_ev.assign(2 * kBatch, nullptr);
    for (cudaEvent_t& e : m->commit_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = o.arch + ": creating the commit events failed";
            return nullptr;
        }
    if (!kernels::abl_bank_here(err)) {   // --ablate: the directions on this card too
        err = o.arch + ": " + err;
        return nullptr;
    }
    m->lb = o.layer_begin;
    m->le = o.layer_end > 0 ? o.layer_end : g.n_layers;
    if (m->lb < 0 || m->lb >= m->le || m->le > g.n_layers) {
        err = o.arch + ": layers " + std::to_string(m->lb) + "-" + std::to_string(m->le - 1) + " of " + std::to_string(g.n_layers);
        return nullptr;
    }
    for (int il = 0; il < g.n_layers; ++il) {
        const bool here = il >= m->lb && il < m->le;
        const Mixer k = g.kinds[(size_t) il];
        m->gdn_index.push_back(here && k == Mixer::Gdn ? m->n_gdn++ : -1);
        m->attn_index.push_back(here && k == Mixer::Attention ? m->n_attn++ : -1);
    }
    if (o.vision) {   // the projector stays in page-locked RAM; each request's pictures take it to the card
        m->mmproj = std::make_unique<vision::Mmproj>();
        m->encoder = std::make_unique<vision::CudaEncoder>();
        if (o.mmproj.empty()) {
            err = o.arch + ": --vision needs the pack's vision/mmproj section";
            return nullptr;
        }
        if (!m->mmproj->open(o.mmproj, err) || !m->encoder->stage(*m->mmproj, true, err) || !m->encoder->create(err)) {
            err = o.arch + ": vision: " + err;
            return nullptr;
        }
        if (m->mmproj->hp().proj != g.n_embd) {
            err = o.arch + ": the vision projector's width differs from the model's";
            return nullptr;
        }
        m->mmproj->release();
        xolotl::log::info("xolotl dense", "image encoder: %.2f GiB staged in %s RAM, on the card per request",
                          (double) m->encoder->weights_bytes() / 1073741824.0,
                          m->encoder->weights_pinned() ? "page-locked" : "pageable");
    }
    if (g.moe_experts > 0 && (!moe_scratch(*m, m->moe_arena, m->moe, (size_t) moe_tile_rows(g), true) ||
                              !moe_scratch(*m, m->wmoe_arena, m->wmoe, (size_t) m->rows, false))) {
        err = o.arch + ": out of device memory for the routed experts' scratch";
        return nullptr;
    }
    if (o.helper >= 0 && !(m->helper = ExpertHelper::make(g, w.layers, o.helper, m->rows, moe_tile_rows(g), err))) {
        err = o.arch + ": " + err;
        return nullptr;
    }
    if (!m->dec_arena.reserve(window_bytes(g, o.drafter == Drafter::Block ? w.dflash : BlockDrafter{}, o.max_context, m->rows))) {
        err = o.arch + ": out of device memory for the decode scratch";
        return nullptr;
    }
    const size_t W = (size_t) m->rows, H = (size_t) g.n_embd, AQ = (size_t) g.n_head * g.head_dim, KV = (size_t) g.n_kv * g.head_dim;
    WindowScratch& b = m->ws;
    Arena& a = m->dec_arena;
    b.x = a.take<uint16_t>(W * H);
    b.x0 = a.take<uint16_t>(W * H);   // (the two are one of window_bytes' four FP32 rows)
    b.xn = a.take<float>(W * H);
    b.tmp = a.take<float>(W * H);
    b.dacc = a.take<float>(W * H);
    b.xq = a.take_bytes(act_slot(g, m->rows));
    b.hq = a.take_bytes(act_slot(g, m->rows));
    b.x8 = a.take_bytes(q8_slot(g, m->rows));
    wgemm_need(g, m->rows, b.w8.partial_floats, b.w8.tickets_n);
    b.w8.partial = a.take<float>(std::max<size_t>(b.w8.partial_floats, 1));
    b.w8.tickets = a.take<int32_t>(std::max<size_t>(b.w8.tickets_n, 1));   // zero: the arena is cleared below
    b.z = a.take<float>(W * g.value_width());
    b.qfull = a.take<float>(W * 2 * AQ);
    b.k = a.take<float>(W * KV);
    b.v = a.take<float>(W * KV);
    b.qo = a.take<float>(W * AQ);
    b.ao = a.take<float>(W * AQ);
    b.ag = a.take<float>(W * AQ);
    b.g = a.take<float>(W * g.n_ff);
    b.u = a.take<float>(W * g.n_ff);
    b.h = a.take<float>(W * g.n_ff);
    if (g.attn_layers() > 0) b.attn = a.take<float>(kernels::gqa_decode_scratch_floats(o.max_context, m->rows, g.n_head));
    b.tok = a.take<int32_t>(W);
    b.pos = a.take<int32_t>(W * 3);
    b.cat = a.take<float>(W * 2 * H);
    b.lp_scratch = a.take<float>(kernels::row_logprobs_scratch_floats(m->rows, g.n_vocab));
    b.lp = a.take<float>(W * kernels::kLogprobStride);   // a batched drafter step's picks
    if (o.drafter == Drafter::Block) {
        const BlockDrafter& bd = w.dflash;
        const size_t AQd = (size_t) bd.n_head * bd.head_dim, KVd = (size_t) bd.n_kv * bd.head_dim;
        b.bq = a.take<float>(W * AQd);
        b.bk = a.take<float>(W * KVd);
        b.bv = a.take<float>(W * KVd);
        b.bqo = a.take<float>(W * AQd);
        b.bao = a.take<float>(W * AQd);
        b.dyn = a.take<float>(W * bd.layers[0].conv_a.rows);
        b.bh = a.take<float>(W * H);
        b.blp = a.take<float>(W * kernels::kLogprobStride);
        b.bsel = a.take<float>(W * bd.rank);
        b.bpairs = a.take<float>(kernels::candidate_path_pair_floats((int) W, bd.top_k));
        b.bpos = a.take<int32_t>(W * 3);
        b.battn = a.take<float>(kernels::gqa_decode_scratch_floats(bd.window + 256, m->rows, bd.n_head, bd.head_dim));
    }
    b.y = a.take<float>(W * g.value_width());
    b.hl = a.take<float>(W * (size_t) g.n_vocab);
    b.iota = a.take<int32_t>(W);
    b.bounds = a.take<int32_t>(2);
    b.pos0 = a.take<int32_t>(2);
    if (g.gdn_layers() > 0) {
        b.rq = a.take<float>(W * (size_t) g.conv_channels());
        const size_t ng = (size_t) m->n_gdn;
        b.rec_qkv = a.take<float>(ng * W * (size_t) g.conv_channels());
        b.rec_h = a.take<float>(ng * W * (size_t) g.conv_channels());
        b.rec_gate = a.take<float>(ng * W * (size_t) g.gdn_v_heads);
        b.rec_beta = a.take<float>(ng * W * (size_t) g.gdn_v_heads);
        b.gab = a.take<float>(2 * W * (size_t) g.gdn_v_heads);
        if (cudaStreamCreateWithPriority(&m->gate_side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->gate_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->gate_join, cudaEventDisableTiming) != cudaSuccess) {
            err = o.arch + ": creating the GDN gate stream failed";
            return nullptr;
        }
    }
    if (g.moe_experts > 0 &&
        (cudaStreamCreateWithPriority(&m->ffn_side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
         cudaEventCreateWithFlags(&m->ffn_fork, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&m->ffn_join, cudaEventDisableTiming) != cudaSuccess)) {
        err = o.arch + ": creating the shared expert stream failed";
        return nullptr;
    }
    b.btab = a.take<BatchTable>(1);
    b.attn_kv = a.take<kernels::AttnSegKv>(std::max<size_t>(1, (size_t) m->n_attn) * W);
    if (!b.bounds || !b.btab || !b.attn_kv) {
        err = o.arch + ": the decode scratch does not fit its arena";
        return nullptr;
    }
    // rows past a window's last stay finite: they are quantized with it
    if (cudaMemset(b.x, 0, a.mark()) != cudaSuccess) {   // b.x is the arena's first buffer
        err = o.arch + ": clearing the decode scratch failed";
        return nullptr;
    }
    prefill::mmq::iota(b.iota, m->rows, nullptr);
    if (const int64_t kept = resident_cells(o.max_context, o.kv_resident); kept < o.max_context && g.attn_layers() > 0) {
        // the prompt chunks' VRAM copy of one layer's far cells, laid out as a session's far buffers
        const size_t cells = (size_t) (o.max_context - kept) * g.n_kv * g.head_dim;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) (o.max_context - kept) * cell_bytes(g, o.kv_format())) != cudaSuccess ||
            cudaStreamCreateWithFlags(&m->stage_side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->stage_free, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->stage_ready, cudaEventDisableTiming) != cudaSuccess) {
            if (p) cudaFree(p);
            err = o.arch + ": out of device memory for the streamed K/V's prompt copy";
            return nullptr;
        }
        m->owned.push_back(p);
        kernels::KvFar& f = m->stage;
        f.at = kept;
        if (o.kv_int8) {
            f.q8.k = (int8_t*) p;
            f.q8.v = f.q8.k + cells;
            f.q8.ks = (uint16_t*) (f.q8.v + cells);
            f.q8.vs = f.q8.ks + cells / 64;
        } else {
            f.k = (uint16_t*) p;
            f.v = f.k + cells;
        }
    }
    if (o.kv_fp4 && g.attn_layers() > 0) {
        const size_t cells = (size_t) o.max_context * g.n_kv * g.head_dim;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) o.max_context * cell_bytes(g, 1)) != cudaSuccess) {
            err = o.arch + ": out of device memory for the NVFP4 cache's prompt copy";
            return nullptr;
        }
        m->owned.push_back(p);
        m->kv8.k = (int8_t*) p;
        m->kv8.v = m->kv8.k + cells;
        m->kv8.ks = (uint16_t*) (m->kv8.v + cells);
        m->kv8.vs = m->kv8.ks + cells / 64;
    }
    if (!decode_drafter(*m, err) || !decode_planes(*m, err)) return nullptr;
    if (!m->ready_products(err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = o.arch + ": readying the products failed";
        return nullptr;
    }
    return m;
}

void destroy(Model* m) { delete m; }

}  // namespace xolotl::dense
