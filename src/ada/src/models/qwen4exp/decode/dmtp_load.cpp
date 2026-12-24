// src/models/qwen4exp/decode/dmtp_load.cpp - the DMTP drafter's config, byte plan and load.
#include "xolotl/models/qwen4exp/decode/dmtp.hpp"

#include "xolotl/core/loader.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/head_topk.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/q80_screen.hpp"
#include "xolotl/kernels/window_segs.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/decode/dmtp_checks.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/kernels/dmtp_ops.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <fstream>
#include <vector>

namespace xolotl::core {
namespace wg = xolotl::kernels::wgemm;
namespace dk = xolotl::kernels;

namespace {

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

bool flag(const Json& m, const char* k, bool& v) {
    const Json* j = m.get(k);
    if (j == nullptr || j->type != Json::Type::Bool) return false;
    v = j->b;
    return true;
}

bool real(const Json& m, const char* k, float& v) {
    const Json* j = m.get(k);
    if (j == nullptr || !j->is_number()) return false;
    v = (float) j->num();
    return true;
}

bool text(const Json& m, const char* k, const char* want) {
    const Json* j = m.get(k);
    return j != nullptr && j->is_string() && j->s == want;
}

// An array's items as ints, each below `n` (a layer id): duplicates refused.
bool layer_list(const Json& a, int64_t n, std::vector<int>& out, std::string& err, const char* what) {
    out.clear();
    if (a.count != a.items.size()) { err = std::string("dmtp: more ") + what + " than the engine reads"; return false; }
    for (const Json& x : a.items) {
        if (x.type != Json::Type::Int || x.neg || x.u >= (uint64_t) n) { err = std::string("dmtp: ") + what + " outside the model"; return false; }
        for (int v : out)
            if (v == (int) x.u) { err = std::string("dmtp: a ") + what + " named twice"; return false; }
        out.push_back((int) x.u);
    }
    return true;
}

uint64_t q8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 32) * 34; }

// The layers' gemm matrices as (rows, K): the big ones (the interleaved q/gate, k, v, o, gate, up, down) first.
struct Shape { int64_t rows, K; };
std::vector<Shape> layer_shapes(const DmtpConfig& c, int64_t N) {
    const int64_t AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim,
                   conv = 4 * (N / c.conv_group), wide = (int64_t) c.hc * N, lr = c.hc_lowrank;
    return {{2 * AQ, N}, {KV, N}, {KV, N}, {N, AQ}, {c.ff, N}, {c.ff, N}, {N, c.ff}, {conv, N}, {conv, N},
            {lr, wide}, {wide, lr}, {lr, wide}, {wide, lr}};
}
constexpr size_t kBigMats = 7;

// The device bytes of a matrix in format f.
uint64_t mat_bytes(wg::Format f, int64_t rows, int64_t K) {
    return f == wg::Format::Nvfp4 ? kernels::nvfp4p::bytes(rows, K) : f == wg::Format::Q8 ? q8_bytes(rows, K)
                                                                                          : (uint64_t) rows * K * 2;
}

// The window gemm's workspace a lane holds: every call shape of the drafter, for the most rows a call takes.
void lane_workspace(int64_t N, int64_t lr, int64_t cr, int64_t wide, int64_t NT, int64_t KV, int64_t AQ, int64_t ff,
                    int64_t groups, int64_t rank, int64_t hc, int B, int R, wg::Format big, wg::Format small,
                    size_t& need_p, size_t& need_t) {
    need_p = need_t = 0;
    auto need = [&](wg::Format f, int64_t K, std::initializer_list<int64_t> rows, int T,
                    wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call cl;
        cl.fmt = f;
        cl.epi = epi;
        cl.K = K;
        cl.n = 0;
        for (int64_t r : rows) cl.m[cl.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(cl, p, t);
        const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
        need_p = std::max(need_p, p * gr);
        need_t = std::max(need_t, t * gr);
    };
    need(small, N * NT, {N}, R);
    need(big, N, {KV, KV}, R);
    need(small, N, {4 * groups}, B);
    need(big, N, {2 * AQ, KV, KV}, B);
    need(big, AQ, {N}, B);
    need(big, N, {ff, ff}, B, big == wg::Format::Nvfp4 ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
    need(big, ff, {N}, B);
    need(wg::Format::Bf16, N, {rank}, B);
    if (small == wg::Format::Bf16) {   // a mixer's read: its down and the inject rows in one call
        need(wg::Format::Bf16, wide, {lr, hc}, B);
    } else {   // the inject rows stay BF16: the two products run apart
        need(small, wide, {lr}, B);
        need(wg::Format::Bf16, wide, {hc}, B);
    }
    need(small, lr, {wide}, B);
    need(small, N, {cr}, 1);
    need(small, cr, {N}, 1);
}

// The models a published DMTP draft exists for; a pack of any other model does not take one.
const char* const draft_models[] = {"Qwen4-35B-A3B"};

// The pack's model, read from the GGUF metadata's general.name; a trailing parenthesized part (the
// projector's tag) is not the model's name, and an unnamed pack reads as empty.
std::string pack_model(const Json& meta) {
    const Json* kv = meta.get("gguf_kv");
    const Json* n = kv ? kv->get("general.name") : nullptr;
    if (n == nullptr || !n->is_string() || n->s.empty()) n = meta.get("name");
    if (n == nullptr || !n->is_string()) return {};
    std::string name = n->s;
    const size_t paren = name.find(" (");
    if (paren != std::string::npos) name.resize(paren);
    return name;
}

}  // namespace

bool DmtpConfig::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, DmtpConfig& c, std::string& err) {
    const std::string model = pack_model(meta);
    if (model.empty()) { err = "dmtp: the pack does not name its model, so no dmtp draft exists for it"; return false; }
    bool listed = false;
    for (const char* m : draft_models) if (model == m) { listed = true; break; }
    if (!listed) { err = "dmtp: " + model + " has no dmtp draft"; return false; }
    const Json* d = meta.get("dmtp");
    if (d == nullptr || !d->is_object()) { err = "dmtp: the pack has no meta.dmtp"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.rotary = num(*d, "rotary", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    c.hc = num(*d, "hc", ok);
    c.hc_lowrank = num(*d, "hc_lowrank", ok);
    c.t1_slot = num(*d, "t1_slot", ok);
    bool causal = true;
    const Json* t = d->get("target_layers");
    const Json* f = d->get("full_attention_layers");
    const Json* sr = d->get("scored_rows");
    const Json* cond = d->get("conditioner");
    if (!ok || !real(*d, "rope_theta", c.theta) || !real(*d, "eps", c.eps) || !real(*d, "clip_mlp", c.clip) ||
        !flag(*d, "causal", causal) || t == nullptr || !t->is_array() || f == nullptr || !f->is_array() || sr == nullptr ||
        !sr->is_array() || sr->count != 2 || sr->items.size() < 2 || cond == nullptr || !cond->is_object() ||
        !text(*d, "mask_mode", "consecutive") || !text(*cond, "type", "frozen_t1_lowrank_rmsnorm") || !real(*cond, "eps", c.cond_eps)) {
        err = "dmtp: meta.dmtp lacks a setting the engine runs";
        return false;
    }
    c.causal = causal;
    c.cond_rank = num(*cond, "rank", ok);
    const bool ints = sr->items[0].type == Json::Type::Int && !sr->items[0].neg && sr->items[1].type == Json::Type::Int &&
                      !sr->items[1].neg;
    if (!ok || !ints) { err = "dmtp: meta.dmtp lacks a setting the engine runs"; return false; }
    c.scored_first = (int) sr->items[0].u;
    c.scored_last = (int) sr->items[1].u;
    if (!layer_list(*t, g.n_layers, c.targets, err, "target layer")) return false;
    if (!layer_list(*f, c.layers, c.full_layers, err, "full-attention layer")) return false;
    const int64_t N = g.n_embd;
    if (c.block != 8 || c.layers < 1 || c.head_dim != 256 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.n_head / c.n_kv > kernels::kGqaMaxGroup || c.conv_group < 1 || N % c.conv_group != 0 || N % 256 != 0 || g.hc < 1 ||
        c.hc != g.hc || c.hc_lowrank < 1 || c.cond_rank < 1 || c.rotary < 2 || c.rotary % 2 != 0 || c.rotary > c.head_dim ||
        c.theta <= 0.0f || c.eps < 0.0f || c.cond_eps < 0.0f || c.clip < 0.0f || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty() || c.mask_id < 0 || c.causal || c.t1_slot != 1 ||
        c.scored_first != c.t1_slot || c.scored_last != c.block - 2) {
        err = "dmtp: a drafter shape or setting the engine does not run";
        return false;
    }
    if (!dmtp_shapes_bounded(N, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(), c.rank,
                             c.window, c.hc, c.hc_lowrank, c.cond_rank) ||
        !dmtp_shapes_fit(N, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(), c.hc,
                         c.hc_lowrank, c.cond_rank, section_bytes)) {
        err = "dmtp: a drafter shape past the engine's limits, or one that does not fit its section";
        return false;
    }
    return true;
}

uint64_t DmtpDrafter::plan_bytes(const DmtpConfig& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                 uint64_t head_bytes, int64_t ctx_cells, DmtpWeights wf) {
    const int64_t N = g.n_embd, KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t full = (int64_t) c.full_layers.size(), sliding = c.layers - full;
    const int64_t cap = c.window + 64, cells = std::max<int64_t>(ctx_cells, cap);
    const uint64_t ring_cells = (uint64_t) std::max<int64_t>(0, sliding) * (uint64_t) cap + (uint64_t) full * (uint64_t) cells;
    const uint64_t rings = (uint64_t) sessions * 2 * ring_cells * KV * 2;
    const uint64_t taps = (uint64_t) kTapRows * c.targets.size() * N * (4 + 2);
    const uint64_t scratch = kernels::gqa_decode_scratch_floats(cells + 64, c.block, c.n_head) * 4;
    if (wf != DmtpWeights::Bf16) {   // the rounded projections in place of their BF16
        const wg::Format big = wg::Format::Nvfp4, small = wg::Format::Q8;
        const int64_t NT = (int64_t) c.targets.size(), wide = (int64_t) c.hc * N, lr = c.hc_lowrank, cr = c.cond_rank;
        uint64_t bf = (uint64_t) N * N * NT * 2, rounded = mat_bytes(small, N, N * NT);   // fc
        const std::vector<Shape> sh = layer_shapes(c, N);
        for (size_t i = 0; i < sh.size(); ++i) {
            bf += (uint64_t) c.layers * sh[(size_t) i].rows * sh[(size_t) i].K * 2;
            rounded += (uint64_t) c.layers * mat_bytes(i < kBigMats ? big : small, sh[(size_t) i].rows, sh[(size_t) i].K);
        }
        for (const Shape& s2 : {Shape{lr, wide}, Shape{wide, lr}}) {   // the final mixer
            bf += (uint64_t) s2.rows * s2.K * 2;
            rounded += mat_bytes(small, s2.rows, s2.K);
        }
        for (const Shape& s2 : {Shape{cr, N}, Shape{N, cr}}) {   // the conditioner
            bf += (uint64_t) s2.rows * s2.K * 2;
            rounded += mat_bytes(small, s2.rows, s2.K);
        }
        section_bytes = section_bytes - std::min(section_bytes, bf) + rounded;
    }
    uint64_t rounded_ws = 0;
    if (wf != DmtpWeights::Bf16) {   // the rounded formats' own room
        // each lane's window gemm workspace past BF16's, the SwiGLU's bf16 rows, and the Q8_0 staging of the largest matrix
        size_t p0 = 0, t0 = 0, p1 = 0, t1 = 0;
        lane_workspace(N, c.hc_lowrank, c.cond_rank, (int64_t) c.hc * N, (int64_t) c.targets.size(), KV,
                       (int64_t) c.n_head * c.head_dim, c.ff, N / c.conv_group, c.rank, c.hc, c.block, kTapRows,
                       wg::Format::Bf16, wg::Format::Bf16, p0, t0);
        lane_workspace(N, c.hc_lowrank, c.cond_rank, (int64_t) c.hc * N, (int64_t) c.targets.size(), KV,
                       (int64_t) c.n_head * c.head_dim, c.ff, N / c.conv_group, c.rank, c.hc, c.block, kTapRows,
                       wg::Format::Nvfp4, wg::Format::Q8, p1, t1);
        const uint64_t ws0 = (p0 + t0) * 4, ws1 = (p1 + t1) * 4;
        uint64_t staging = q8_bytes(N, N * (int64_t) c.targets.size());
        for (const Shape& sh : layer_shapes(c, N)) staging = std::max(staging, q8_bytes(sh.rows, sh.K));
        staging = std::max(staging, q8_bytes(c.cond_rank, N));
        rounded_ws = 2 * (ws1 > ws0 ? ws1 - ws0 : 0) + wg::act_bytes(c.ff) + staging;
    }
    uint64_t screen = 0;
    if (kernels::q80_screen_supported((int) N)) {   // rows of a Q8_0 head (the most a head of these bytes holds)
        const int64_t rows = (int64_t) (head_bytes / ((uint64_t) N / 32 * 34));
        screen = kernels::q80_screen_bytes((int) N, rows) + kernels::q80_screen_topk_scratch_bytes(rows, c.block);
    }
    // the draft graphs' exec memory (measured at prewarm: ~1.3 MiB a session graph)
    return section_bytes + rings + taps + scratch + screen + rounded_ws + (uint64_t) sessions * (1408ull << 10) + (64ull << 20);
}

// The trigger round's case: the header, the block's tokens and rows, h_mtp, the context's taps and positions.
void DmtpDrafter::case_write(int64_t pos) {
    const int32_t magic = 0x50544d44, version = 1;
    const int32_t t_ctx = (int32_t) case_n_, n = (int32_t) n_embd_;
    std::ofstream f(case_path_, std::ios::binary);
    f.write((const char*) &magic, 4);
    f.write((const char*) &version, 4);
    f.write((const char*) &t_ctx, 4);
    f.write((const char*) &n, 4);
    f.write((const char*) &pos, 8);
    f.write((const char*) case_tok_, (size_t) c_.block * 4);
    f.write((const char*) case_emb_, (size_t) c_.block * (size_t) n_embd_ * 4);
    f.write((const char*) case_h_, (size_t) n_embd_ * 4);
    f.write((const char*) case_pos_.data(), (std::streamsize) case_pos_.size() * 8);
    f.write((const char*) case_hist_, (size_t) case_n_ * (size_t) tap_ld() * 4);
    const bool ok = (bool) f;
    f.close();
    if (ok)
        xolotl::log::info("xolotl dmtp", "case: %d context rows, block at %lld -> %s", t_ctx, (long long) pos,
                          case_path_.c_str());
    else
        xolotl::log::error("xolotl dmtp", "case: writing %s failed", case_path_.c_str());
    case_path_.clear();   // one case per run: the commits stop being shadowed
    case_pos_.clear();
    case_n_ = 0;
}

bool DmtpDrafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g,
                       int sessions, int64_t ctx_cells, DmtpWeights wf, std::string& err) {
    if (!DmtpConfig::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dmtp")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dmtp: meta.dmtp has no tensor table"; return false; }
    if (sessions < 1 || ctx_cells < c_.window + 64) { err = "dmtp: no session rings, or a context ceiling under the window"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim, HD = c_.head_dim;
    const int64_t hc = c_.hc, wide = hc * N, lr = c_.hc_lowrank, cr = c_.cond_rank;
    const int NT = (int) c_.targets.size(), groups = (int) (N / c_.conv_group), B = c_.block, R = kTapRows;
    big_ = wf == DmtpWeights::Nvfp4 ? wg::Format::Nvfp4 : wg::Format::Bf16;
    small_ = wf == DmtpWeights::Nvfp4 ? wg::Format::Q8 : wg::Format::Bf16;
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    // BF16: the section's bytes, as they are, to the device; rounded: each tensor on its own
    if (wf == DmtpWeights::Bf16) {
        w_ = (uint8_t*) dev(section.bytes, ok);
        if (!ok || cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dmtp: the weights do not fit on the device";
            return false;
        }
    }
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        if (!dflash2_span(tens->get(name), (uint64_t) elems * 2, section.bytes, off)) {
            err = "dmtp: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> Mat {
        uint64_t off = 0;
        Mat m;
        if (!find(name, elems, off)) return m;
        if (w_ != nullptr) {
            m.w = w_ + off;
            return m;
        }
        void* d = dev((size_t) elems * 2, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dmtp: the weights do not fit on the device";
            return m;
        }
        m.w = (const uint8_t*) d;
        return m;
    };
    // a projection in format f: BF16 as stored, else its Q8_0 (rounded here), as Q8 planes or rounded on to NVFP4 planes
    std::vector<uint8_t> q8h;
    void* q8d = nullptr;   // the Q8_0 blocks on the device while they convert
    struct Free {
        void*& p;
        ~Free() { if (p) cudaFree(p); }
    } free_q8d{q8d};
    auto rounded = [&](wg::Format f, const uint16_t* src, int64_t rows, int64_t K, const std::string& what) -> Mat {
        Mat m;
        if (!dmtp_roundable(rows, K, wg::k_chunk(f), f == wg::Format::Nvfp4)) {
            err = "dmtp: " + what + " has a shape --dmtp-weights cannot round; use bf16";
            return m;
        }
        const uint64_t qb = q8_bytes(rows, K);
        if (q8d == nullptr) {   // sized for the largest projection
            uint64_t most = q8_bytes(N, N * NT);
            for (const Shape& sh : layer_shapes(c_, N)) most = std::max(most, q8_bytes(sh.rows, sh.K));
            most = std::max(most, q8_bytes(cr, N));
            if (cudaMalloc(&q8d, most) != cudaSuccess) {
                q8d = nullptr;
                (void) cudaGetLastError();
                ok = false;
            }
        }
        void* d = dev((size_t) mat_bytes(f, rows, K), ok);
        float* sc = f == wg::Format::Nvfp4 ? (float*) dev(16, ok) : nullptr;
        if (!ok) { err = "dmtp: the weights do not fit on the device"; return m; }
        q8h.resize(qb);
        quantize_bf16_q8_0(src, qb / 34 * 32, q8h.data());
        if (cudaMemcpy(q8d, q8h.data(), qb, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dmtp: rounding " + what + " failed on the device";
            return m;
        }
        if (f == wg::Format::Q8) wg::q8_planes(q8d, rows, K, d, nullptr);
        else kernels::nvfp4p::from_q8(q8d, rows, K, d, sc, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "dmtp: rounding " + what + " failed on the device";
            return m;
        }
        m.w = (const uint8_t*) d;
        m.scale = sc;
        return m;
    };
    auto mat = [&](wg::Format f, const std::string& name, int64_t rows, int64_t K) -> Mat {
        uint64_t off = 0;
        if (!find(name, rows * K, off)) return Mat{};
        return f == wg::Format::Bf16 ? bf(name, rows * K) : rounded(f, (const uint16_t*) (host.data() + off), rows, K, name);
    };
    // n values on the device as fp32, widened from the file's BF16 (a zero-centered norm's weight plus one, for the readers
    // that take the offset folded)
    auto f32 = [&](const std::string& name, int64_t elems, bool plus_one) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = kernels::f32_from_bf16(src[i]) + (plus_one ? 1.0f : 0.0f);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dmtp: out of device memory";
            return nullptr;
        }
        return d;
    };
    // The attention's q and output gate as one matrix [2 AQ][N], head by head: the head's q rows, then its gate rows
    auto q_gate = [&](const std::string& p) -> Mat {
        const std::string qn = p + "self_attn.q_proj.weight", gn = p + "self_attn.output_gate_proj.weight";
        uint64_t qo = 0, go = 0;
        if (!find(qn, AQ * N, qo) || !find(gn, AQ * N, go)) return Mat{};
        const uint16_t* q = (const uint16_t*) (host.data() + qo);
        const uint16_t* gt = (const uint16_t*) (host.data() + go);
        std::vector<uint16_t> v((size_t) 2 * AQ * N);
        for (int h = 0; h < c_.n_head; ++h)
            for (int r = 0; r < HD; ++r) {
                std::memcpy(&v[((int64_t) (2 * h) * HD + r) * N], q + ((int64_t) h * HD + r) * N, (size_t) N * 2);
                std::memcpy(&v[((int64_t) (2 * h + 1) * HD + r) * N], gt + ((int64_t) h * HD + r) * N, (size_t) N * 2);
            }
        if (big_ == wg::Format::Bf16) {
            Mat m;
            m.w = (const uint8_t*) dev((size_t) 2 * AQ * N * 2, ok);
            if (!ok || cudaMemcpy((void*) m.w, v.data(), (size_t) 2 * AQ * N * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dmtp: the weights do not fit on the device";
                return Mat{};
            }
            return m;
        }
        return rounded(big_, v.data(), 2 * AQ, N, qn);
    };
    const auto mixer = [&](const std::string& p) {
        Mixer m;
        m.norm = f32(p + "hc_norm.weight", wide, false);
        m.down = mat(small_, p + "input_mix_weight_down.weight", lr, wide);
        m.up = mat(small_, p + "input_mix_weight_up.weight", wide, lr);
        return m;
    };
    fc_ = mat(small_, "fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N, true);   // zero-centered: norm_pack takes the offset folded
    final_ = mixer("hc_mixer.");
    cond_norm_ = f32("mtp_prefix_conditioner.norm.weight", N, false);
    cond_down_ = mat(small_, "mtp_prefix_conditioner.down_proj.weight", cr, N);
    cond_up_ = mat(small_, "mtp_prefix_conditioner.proj.weight", N, cr);
    sel_h_ = bf("candidate_selector.hidden_projection.weight", (int64_t) c_.rank * N);
    const uint16_t *pred = nullptr, *succ = nullptr;
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred = (const uint16_t*) bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank).w;
        succ = (const uint16_t*) bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank).w;
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.full = std::find(c_.full_layers.begin(), c_.full_layers.end(), l) != c_.full_layers.end();
        D.q = q_gate(p);
        D.k = mat(big_, p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(big_, p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(big_, p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(big_, p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(big_, p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(big_, p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(small_, p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        D.conv_f = mat(small_, p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
        D.mix_a = mixer(p + "attn_hc.");
        D.mix_m = mixer(p + "mlp_hc.");
        D.inject_a = bf(p + "attn_hc.block_inject_weight.weight", hc * wide);   // the combine kernel reads it: BF16
        D.inject_m = bf(p + "mlp_hc.block_inject_weight.weight", hc * wide);
        D.q_norm = f32(p + "self_attn.q_norm.weight", HD, true);   // Gemma norms: the offset folded for attn_qk_prepare
        D.k_norm = f32(p + "self_attn.k_norm.weight", HD, true);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N, false);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N, false);
    }
    if (!err.empty()) return false;
    pred_ = pred;
    succ_ = succ;
    host.clear();
    host.shrink_to_fit();
    if (q8d != nullptr) {
        cudaFree(q8d);
        q8d = nullptr;
    }
    // the rings: sliding layers a window and a block past it, so a block's own cells never cover a position the window
    // still reads; full-attention layers the whole context
    rings_.assign((size_t) sessions, std::vector<Ring>((size_t) c_.layers));
    for (auto& rs : rings_)
        for (int l = 0; l < c_.layers; ++l) {
            Ring& r = rs[(size_t) l];
            r.cap = L_[(size_t) l].full ? ctx_cells : c_.window + 64;
            r.k = (uint16_t*) dev((size_t) r.cap * KV * 2, ok);
            r.v = (uint16_t*) dev((size_t) r.cap * KV * 2, ok);
        }
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev((size_t) R * NT * N * 4, ok);
        ln.act = dev((size_t) R * NT * N * 2, ok);
        ln.ctx = (float*) dev((size_t) R * N * 4, ok);
        ln.kb = (float*) dev((size_t) R * KV * 4, ok);
        ln.vb = (float*) dev((size_t) R * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) R * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok) cudaMemset(ln.taps, 0, (size_t) R * NT * N * 4);
    }
    act_ = lane_[0].act;
    if (big_ == wg::Format::Nvfp4) act_h_ = dev(wg::act_bytes(c_.ff), ok);
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    emb_ = (float*) dev((size_t) B * N * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 2) * N * 4, ok);
    delta_ = (float*) dev((size_t) N * 4, ok);
    hn_ = (float*) dev((size_t) N * 4, ok);
    cd_ = (float*) dev((size_t) cr * 4, ok);    x_ = (float*) dev((size_t) B * wide * 4, ok);
    xhat_ = (float*) dev((size_t) B * wide * 4, ok);
    mixw_ = (float*) dev((size_t) B * wide * 4, ok);
    z_ = (float*) dev((size_t) B * lr * 4, ok);
    gate_ = (float*) dev((size_t) B * lr * 4, ok);
    mixed_ = (float*) dev((size_t) B * N * 4, ok);
    inject_ = (float*) dev((size_t) B * hc * 4, ok);
    bh_ = (float*) dev((size_t) B * N * 4, ok);
    dyn_ = (float*) dev((size_t) B * 4 * groups * 4, ok);
    qfull_ = (float*) dev((size_t) B * 2 * AQ * 4, ok);
    qo_ = (float*) dev((size_t) B * AQ * 4, ok);
    ga_ = (float*) dev((size_t) B * AQ * 4, ok);   // the attention output after its gate
    ao_ = (float*) dev((size_t) B * AQ * 4, ok);
    out_ = (float*) dev((size_t) B * N * 4, ok);
    y_ = (float*) dev((size_t) B * N * 4, ok);
    g_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    h_ = (float*) dev((size_t) B * c_.ff * 4, ok);
    hidden_ = (float*) dev((size_t) B * N * 4, ok);
    pos3_ = (int32_t*) dev((size_t) (B * 3 + 1) * 4, ok);   // the rows' positions, then the block's cell0
    t1p_ = (float*) dev(16, ok);   // the round's T1 chance, landed from the MTP's staging
    att_cells_ = ctx_cells + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_, B, c_.n_head) * 4, ok);
    selh_ = (float*) dev((size_t) B * c_.rank * 4, ok);
    hq_ = dev((size_t) B * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) B * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev(64 * 4, ok);
    picks_ = (int32_t*) dev(64 * 4, ok);
    ids_ = (int32_t*) dev(64 * 4, ok);
    conf_ = (float*) dev(64 * 4, ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, 64 * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_meta_, h_meta_, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, 64 * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_ids_, h_ids_, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, 64 * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_conf_, h_conf_, 0) != cudaSuccess) {
        err = "dmtp: out of device memory for its rings and scratch";
        return false;
    }
    std::memset(h_meta_, 0, 64 * 4);
    std::memset(h_ids_, 0, 64 * 4);
    std::memset(h_conf_, 0, 64 * 4);
    gexec_.assign((size_t) sessions, nullptr);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    size_t need_p = 0, need_t = 0;
    lane_workspace(N, lr, cr, wide, NT, KV, AQ, c_.ff, groups, c_.rank, hc, B, R, big_, small_, need_p, need_t);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dmtp: out of device memory for its workspace"; return false; }
    kernels::gqa_warmup();   // opt HD=256 NTL=2 into extended dynamic SMEM before draft graph capture
    if (cudaGetLastError() != cudaSuccess) { err = "dmtp: load failed on the device"; return false; }
    if (wf == DmtpWeights::Nvfp4)
        xolotl::log::info("xolotl dmtp", "dmtp: projections rounded at load to NVFP4 (fc, convolutions, mixers and conditioner Q8)");
    loaded_ = true;
    return true;
}

}  // namespace xolotl::core
