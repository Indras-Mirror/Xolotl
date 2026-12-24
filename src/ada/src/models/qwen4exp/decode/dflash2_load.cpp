// src/models/qwen4exp/decode/dflash2_load.cpp - the DFlash2 drafter's config, byte plan, selector codebooks and load.
#include "xolotl/models/qwen4exp/decode/dflash2.hpp"

#include "xolotl/core/diag.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/bf16_bits.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/gqa_attn.hpp"
#include "xolotl/kernels/logprobs.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/kernels/q80_vhead.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/kernels/head_topk.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/window_segs.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/qwen4exp/decode/dflash2_checks.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace xolotl::core {
namespace wg = xolotl::kernels::wgemm;

namespace {

// A lane's buffers: `rows` tap rows (a commit's rows), lane 0's also a draft of `draft_rows` rows.  act: bf16 values, the
// widest of a commit's packed taps and a draft's rows (its normed input, attention output and SwiGLU rows); kv: the K (and
// V) rows kv_layers' layers take at once, or a draft's.
struct LaneSize {
    int64_t rows = 0, work = 0, act = 0, kv = 0;
};
LaneSize lane_size(const Dflash2Config& c, int64_t n_embd, int64_t rows, int64_t draft_rows, int64_t work_rows = 0) {
    const int64_t NT = (int64_t) c.targets.size(), AQ = (int64_t) c.n_head * c.head_dim;
    const int64_t w = work_rows > 0 ? std::min(rows, work_rows) : rows;
    LaneSize z;
    z.rows = rows;
    z.work = w;
    z.act = std::max(w * NT * n_embd, draft_rows * std::max({n_embd, AQ, (int64_t) c.ff}));
    z.kv = std::max(draft_rows, std::min((int64_t) c.layers * w, (int64_t) Dflash2Drafter::kTapRows));
    return z;
}
uint64_t lane_bytes(const Dflash2Config& c, int64_t n_embd, const LaneSize& z) {
    const int64_t NT = (int64_t) c.targets.size(), KV = (int64_t) c.n_kv * c.head_dim;
    return (uint64_t) (z.rows * NT * n_embd * 4 + z.act * 2 + z.work * n_embd * 4 + 2 * z.kv * KV * 4 + z.work * 3 * 4);
}

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}
int num2(const Json& m, const char* k1, const char* k2, bool& ok) {
    const Json* v = m.get(k1);
    if (v == nullptr) v = m.get(k2);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num2(*d, "layers", "n_layers", ok);
    c.block = num2(*d, "block", "block_size", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num2(*d, "window", "sliding_window", ok);
    c.n_head = num2(*d, "heads", "n_head", ok);
    c.n_kv = num2(*d, "kv_heads", "n_head_kv", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num2(*d, "ff", "intermediate_size", ok);
    c.conv_group = num2(*d, "conv_group", "conv_group_size", ok);
    c.rank = num2(*d, "rank", "selector_rank", ok);
    c.top_k = num2(*d, "top_k", "selector_top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps") ? d->get("eps") : d->get("rms_norm_eps");
    const Json* causal = d->get("causal") ? d->get("causal") : d->get("is_causal");
    const Json* t = d->get("target_layers") ? d->get("target_layers") : d->get("target_layer_ids");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    const uint64_t cap = (uint64_t) c.window + 64;
    const uint64_t rings = (uint64_t) c.layers * 2 * cap * c.n_kv * c.head_dim * 2;   // session 0's; the others' come on use
    // the draft scratch for a block per batch slot
    const int64_t rows = (int64_t) c.block * std::min(std::max(sessions, 1), kBatchSlots);
    const uint64_t taps = lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, std::max(window_rows, 1), rows)) +
                          lane_bytes(c, g.n_embd, lane_size(c, g.n_embd, kTapRows, 0, kPromptCommitChunk));
    const int64_t N = g.n_embd, AQ = (int64_t) c.n_head * c.head_dim, groups = N / c.conv_group;
    const uint64_t per_row = (uint64_t) (4 * N + 4 * groups + 3 * AQ + 3 * (int64_t) c.ff + c.rank + kernels::kLogprobStride) * 4 + 2 * N;
    // the solo draft's mask-token rows and candidate_path's pair scores
    const uint64_t solo = (uint64_t) (c.block - 1) * N * 4 + kernels::candidate_path_pair_floats(c.block - 1, c.top_k) * 4;
    const uint64_t att = kernels::gqa_decode_scratch_floats(cap + c.block, (int) rows, c.n_head, c.head_dim) * 4;
    // the head's top-k scratch (rows of an int8 head of these bytes, at most)
    const uint64_t topk = kernels::head_topk::scratch_bytes((int64_t) (head_bytes / (uint64_t) g.n_embd), (int) rows);
    return section_bytes + rings + taps + topk + solo + (uint64_t) rows * per_row + att + (64ull << 20);
}

bool Dflash2Drafter::map_selector_codebooks(const uint16_t* pred, const uint16_t* succ, size_t bytes) {
    void* pred_device = nullptr;
    void* succ_device = nullptr;
    auto map = [&](void*& host, void*& device) {
        void* block = nullptr;
        if (cudaHostAlloc(&block, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
        host = block;
        return cudaHostGetDevicePointer(&device, host, 0) == cudaSuccess;
    };
    void* pred_host = nullptr;
    void* succ_host = nullptr;
    if (!map(pred_host, pred_device) || !map(succ_host, succ_device)) {
        (void) cudaGetLastError();
        if (pred_host) cudaFreeHost(pred_host);
        if (succ_host) cudaFreeHost(succ_host);
        return false;
    }
    std::memcpy(pred_host, pred, bytes);
    std::memcpy(succ_host, succ, bytes);
    pred_host_ = pred_host;
    succ_host_ = succ_host;
    pred_all_ = static_cast<const uint16_t*>(pred_device);
    succ_all_ = static_cast<const uint16_t*>(succ_device);
    return true;
}

bool Dflash2Drafter::shortlist_selector(const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed,
                                        std::string& err) {
    const size_t rank = (size_t) c_.rank, n = listed.size();
    // the listed tokens' rows on the device, and each token's row there (-1: not listed)
    std::vector<int32_t> col((size_t) sel_rows_, -1);
    std::vector<uint16_t> rows(n * rank);
    bool ok = true;
    uint16_t* dp = (uint16_t*) dev(n * rank * 2, ok);
    uint16_t* ds = (uint16_t*) dev(n * rank * 2, ok);
    int32_t* dc = (int32_t*) dev(col.size() * 4, ok);
    for (size_t i = 0; i < n; ++i) col[(size_t) listed[i]] = (int32_t) i;
    for (auto [src, dst] : {std::pair{pred, dp}, std::pair{succ, ds}}) {
        for (size_t i = 0; i < n; ++i) std::memcpy(&rows[i * rank], src + (size_t) listed[i] * rank, rank * 2);
        ok = ok && cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    ok = ok && cudaMemcpy(dc, col.data(), col.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { err = "dflash2: out of device memory for the selector's shortlist"; return false; }
    pred_ = dp;
    succ_ = ds;
    col_of_ = dc;
    xolotl::log::info("xolotl dflash2", "selector rows of %zu listed tokens on the device, the whole codebooks in %.1f MiB of "
                      "pinned host memory", n, (double) ((size_t) sel_rows_ * rank * 4) / 1048576.0);
    return true;
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
                          int window_rows, std::string& err, bool mapped_shared) {
    mapped_shared_ = mapped_shared;
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    // a tensor's place in the section; `type` its stored type (BF16 when the record names none)
    auto find_as = [&](const std::string& name, int64_t elems, uint64_t& off, std::string& type) {
        const Json* t = tens->get(name);
        const Json* ty = t ? t->get("type") : nullptr;
        type = ty != nullptr && ty->is_string() ? ty->s : "BF16";
        const uint64_t want = type == "F32"            ? (uint64_t) elems * 4
                              : type == "BF16"         ? (uint64_t) elems * 2
                              : type == "Q8_0"         ? (uint64_t) elems / 32 * 34
                              : type == "NVFP4_PLANES" ? (uint64_t) elems / 64 * 36
                                                       : 0;
        if (want == 0 || !dflash2_span(t, want, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size or type";
            return false;
        }
        return true;
    };
    // the selector's codebooks, [vocab][rank] each (the vocabulary checked at bind).  With a draft vocabulary the device
    // holds the listed tokens' rows only (kernels::SelectorRows): the whole tables stay in mapped host memory for the
    // other tokens, and the section goes to the device without them.
    const bool legacy_sel = tens->get("candidate_selector.predecessor_codebook") == nullptr &&
                            tens->get("selector.pred") != nullptr;
    const std::string pred_name = legacy_sel ? "selector.pred" : "candidate_selector.predecessor_codebook";
    const std::string succ_name = legacy_sel ? "selector.succ" : "candidate_selector.successor_codebook";
    {
        const Json* t = tens->get(pred_name);
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
    }
    const uint64_t table_bytes = (uint64_t) sel_rows_ * c_.rank * 2;
    uint64_t pred_off = 0, succ_off = 0;
    std::string pred_type, succ_type;
    if (!find_as(pred_name, sel_rows_ * c_.rank, pred_off, pred_type) ||
        !find_as(succ_name, sel_rows_ * c_.rank, succ_off, succ_type))
        return false;
    if (pred_type != "BF16" || succ_type != "BF16") {
        err = "dflash2: selector codebooks must be BF16";
        return false;
    }
    const auto* pred_data = reinterpret_cast<const uint16_t*>(host.data() + pred_off);
    const auto* succ_data = reinterpret_cast<const uint16_t*>(host.data() + succ_off);
    const uint64_t cut[2] = {std::min(pred_off, succ_off), std::max(pred_off, succ_off)};   // in the section's order
    std::vector<int32_t> listed;
    // the shortlist or host-mapped codebooks keep the device offsets past each cut aligned, and take codebooks that do not overlap
    const bool can_cut = table_bytes % 256 == 0 && cut[0] + table_bytes <= cut[1];
    bool shortlist = dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed && can_cut;
    bool cut_cb = false;
    if (shortlist) {
        if (!dflash2_read_list(vocab_, sel_rows_, c_.top_k, listed, err)) return false;
        if (!map_selector_codebooks(pred_data, succ_data, table_bytes)) {
            xolotl::log::warn("xolotl dflash2", "selector codebooks could not be mapped; using device tables");
            shortlist = false;
        } else {
            cut_cb = true;
        }
    } else if (can_cut) {
        if (map_selector_codebooks(pred_data, succ_data, table_bytes)) cut_cb = true;
    }
    // a span's place on the device: the section's offset less the cut codebooks before it
    auto dev_off = [&](uint64_t off) {
        if (!cut_cb) return off;
        return off - (off >= cut[0] + table_bytes ? table_bytes : 0) - (off >= cut[1] + table_bytes ? table_bytes : 0);
    };
    auto in_cut = [&](uint64_t off, uint64_t bytes) {
        for (uint64_t c : cut)
            if (cut_cb && off < c + table_bytes && c < off + bytes) return true;
        return false;
    };
    {   // the section's bytes to the device, less the cut codebooks
        w_ = (uint8_t*) dev(section.bytes - (cut_cb ? 2 * table_bytes : 0), ok);
        const uint64_t from[3] = {0, cut[0] + table_bytes, cut[1] + table_bytes};
        const uint64_t to[3] = {cut[0], cut[1], section.bytes};
        for (int k = 0; ok && k < (cut_cb ? 3 : 1); ++k) {
            const uint64_t a = cut_cb ? from[k] : 0, z = cut_cb ? to[k] : section.bytes;
            ok = cudaMemcpy(w_ + dev_off(a), host.data() + a, z - a, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok) { err = "dflash2: the weights do not fit on the device"; return false; }
    }
    // a device tensor's bytes; one inside a cut codebook is refused
    auto at = [&](const std::string& name, uint64_t off, uint64_t bytes) -> uint8_t* {
        if (in_cut(off, bytes)) { err = "dflash2: tensor " + name + " overlaps the selector's codebooks"; return nullptr; }
        return w_ + dev_off(off);
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        std::string type;
        if (!find_as(name, elems, off, type)) return nullptr;
        if (type == "F32") {
            float* d = (float*) dev((size_t) elems * 4, ok);
            if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return nullptr;
            }
            return d;
        }
        if (type != "BF16") { err = "dflash2: tensor " + name + " must be F32 or BF16"; return nullptr; }
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = kernels::f32_from_bf16(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    // a projection as stored: BF16 rows, NVFP4 planes (its FP32 scale in the record), or Q8_0 blocks laid out as Q8 planes
    // in place
    void* q8_tmp = nullptr;
    size_t q8_cap = 0;
    auto mat = [&](const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        std::string type;
        if (!err.empty() || !find_as(name, rows * K, off, type)) return m;
        const uint64_t bytes = type == "BF16" ? (uint64_t) (rows * K) * 2
                               : type == "Q8_0" ? (uint64_t) (rows * K) / 32 * 34 : (uint64_t) (rows * K) / 64 * 36;
        uint8_t* w = at(name, off, bytes);
        if (w == nullptr) return m;
        m.w = w;
        if (type == "BF16") return m;
        if (type == "NVFP4_PLANES") {
            const Json* sc = tens->get(name)->get("scale");
            if (sc == nullptr || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
                err = "dflash2: NVFP4 tensor " + name + " lacks its scale or has a shape the engine does not run";
                return m;
            }
            const float v = (float) sc->num();
            float* d = (float*) dev(sizeof(float), ok);
            if (!ok || cudaMemcpy(d, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: out of device memory";
                return m;
            }
            m.scale = d;
            m.fmt = wg::Format::Nvfp4;
            return m;
        }
        const size_t n = (size_t) (rows * K) / 32 * 34;
        if (n > q8_cap) {
            if (q8_tmp) cudaFree(q8_tmp);
            q8_tmp = nullptr;
            q8_cap = n;
            if (cudaMalloc(&q8_tmp, n) != cudaSuccess) { err = "dflash2: out of device memory"; return m; }
        }
        if (cudaMemcpy(q8_tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: load failed"; return m; }
        wg::q8_planes(q8_tmp, rows, K, w, nullptr);
        m.fmt = wg::Format::Q8;
        return m;
    };
    const int groups = (int) (N / c_.conv_group);
    if (tens->get("fc.weight") != nullptr) {
        fc_ = mat("fc.weight", N, N * NT);
    } else {
        std::vector<uint64_t> fc_off((size_t) NT);
        std::string fc_type;
        for (int j = 0; j < NT && err.empty(); ++j) {
            std::string ty;
            if (!find_as("fc." + std::to_string(j) + ".weight", N * N, fc_off[(size_t) j], ty)) break;
            if (j == 0) fc_type = ty;
            else if (ty != fc_type) err = "dflash2: legacy fc weights have mixed types";
        }
        if (err.empty()) {
            if (fc_type != "Q8_0" && fc_type != "BF16") {
                err = "dflash2: unsupported legacy fc weight type " + fc_type;
            } else {
                const size_t row_bytes = fc_type == "Q8_0" ? (size_t) N / 32 * 34 : (size_t) N * 2;
                const size_t part_bytes = (size_t) N * row_bytes;
                const size_t total_bytes = (size_t) NT * part_bytes;
                std::vector<uint8_t> inter(total_bytes);
                for (int64_t r = 0; r < N; ++r) {
                    for (int j = 0; j < NT; ++j) {
                        std::memcpy(inter.data() + ((size_t) r * NT + j) * row_bytes,
                                    host.data() + fc_off[(size_t) j] + (size_t) r * row_bytes, row_bytes);
                    }
                }
                bool contig = !in_cut(fc_off[0], total_bytes);
                for (int j = 1; j < NT && contig; ++j)
                    if (fc_off[(size_t) j] != fc_off[0] + (uint64_t) j * part_bytes) contig = false;
                uint8_t* w = contig ? (w_ + dev_off(fc_off[0])) : (uint8_t*) dev(total_bytes, ok);
                if (!ok || w == nullptr) {
                    err = "dflash2: out of device memory for legacy fc weights";
                } else if (fc_type == "Q8_0") {
                    if (total_bytes > q8_cap) {
                        if (q8_tmp) cudaFree(q8_tmp);
                        q8_tmp = nullptr;
                        q8_cap = total_bytes;
                        if (cudaMalloc(&q8_tmp, total_bytes) != cudaSuccess) err = "dflash2: out of device memory";
                    }
                    if (err.empty()) {
                        if (cudaMemcpy(q8_tmp, inter.data(), total_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            err = "dflash2: fc upload failed";
                        else {
                            wg::q8_planes(q8_tmp, N, N * NT, w, nullptr);
                            fc_.w = w;
                            fc_.fmt = wg::Format::Q8;
                        }
                    }
                } else {
                    if (cudaMemcpy(w, inter.data(), total_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                        err = "dflash2: fc upload failed";
                    else {
                        fc_.w = w;
                        fc_.fmt = wg::Format::Bf16;
                    }
                }
            }
        }
    }
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = mat(tens->get("candidate_selector.hidden_projection.weight") != nullptr
                     ? "candidate_selector.hidden_projection.weight" : "selector.hidden.weight",
                 c_.rank, N);
    if (shortlist) {
        if (!shortlist_selector(pred_data, succ_data, listed, err)) return false;
    } else if (cut_cb) {
        pred_ = pred_all_;
        succ_ = succ_all_;
        xolotl::log::info("xolotl dflash2", "selector codebooks mapped in %.1f MiB of pinned host memory",
                          (double) (2 * table_bytes) / 1048576.0);
    } else {
        pred_ = (const uint16_t*) (w_ + pred_off);
        succ_ = (const uint16_t*) (w_ + succ_off);
    }
    const bool legacy_layers = tens->get("layers.0.self_attn.q_proj.weight") == nullptr &&
                               tens->get("blk.0.attn_q.weight") != nullptr;
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        Layer& D = L_[(size_t) l];
        if (!legacy_layers) {
            const std::string p = "layers." + std::to_string(l) + ".";
            D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
            D.k = mat(p + "self_attn.k_proj.weight", KV, N);
            D.v = mat(p + "self_attn.v_proj.weight", KV, N);
            D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
            D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
            D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
            D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
            D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
            D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
            D.attn_norm = f32(p + "input_layernorm.weight", N);
            D.post_norm = f32(p + "post_attention_layernorm.weight", N);
            D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
            D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
            D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
            D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
        } else {
            const std::string p = "blk." + std::to_string(l) + ".";
            D.q = mat(p + "attn_q.weight", AQ, N);
            D.k = mat(p + "attn_k.weight", KV, N);
            D.v = mat(p + "attn_v.weight", KV, N);
            D.o = mat(p + "attn_output.weight", N, AQ);
            D.gate = mat(p + "ffn_gate.weight", c_.ff, N);
            D.up = mat(p + "ffn_up.weight", c_.ff, N);
            D.down = mat(p + "ffn_down.weight", N, c_.ff);
            D.conv_a = mat(p + "attn_conv.weight", 4LL * groups, N);
            D.conv_f = mat(p + "ffn_conv.weight", 4LL * groups, N);
            D.attn_norm = f32(p + "attn_norm.weight", N);
            D.post_norm = f32(p + "ffn_norm.weight", N);
            D.q_norm = f32(p + "attn_q_norm.weight", c_.head_dim);
            D.k_norm = f32(p + "attn_k_norm.weight", c_.head_dim);
            D.base_a = f32(p + "attn_conv.base", 4 * N);
            D.base_f = f32(p + "ffn_conv.base", 4 * N);
        }
        // a call's matrices share one format (q, k and v; gate and up; the commit's k and v)
        if (err.empty() && (D.k.fmt != D.q.fmt || D.v.fmt != D.q.fmt || D.up.fmt != D.gate.fmt))
            err = "dflash2: layer " + std::to_string(l) + "'s projections of one product are stored in different types";
    }
    if (q8_tmp) cudaFree(q8_tmp);
    if (!err.empty()) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    host.clear();
    host.shrink_to_fit();
    cap_ = ring_cells(c_);
    rings_.assign((size_t) std::max(sessions, 1), std::vector<Ring>((size_t) c_.layers));
    from_.assign(rings_.size(), 0);
    if (!rings_for(0, err)) return false;
    const int B = c_.block;
    // the draft scratch: a block per batch slot (draft takes the first block's rows)
    const int RB = B * std::min(std::max(sessions, 1), kBatchSlots);
    rows_max_ = RB;
    // lane 0: a window's rows and the drafts' (it holds the draft's activations and K/V rows); lane 1: a prompt chunk's
    const LaneSize zs[2] = {lane_size(c_, N, std::max(window_rows, 1), RB),
                            lane_size(c_, N, kTapRows, 0, kPromptCommitChunk)};
    for (int k = 0; k < 2; ++k) {
        Lane& ln = lane_[k];
        const LaneSize& z = zs[k];
        ln.rows = (int) z.rows;
        ln.work_rows = (int) z.work;
        ln.kv_rows = (int) z.kv;
        ln.taps = (float*) dev((size_t) z.rows * NT * N * 4, ok);
        // zeroed: the start's warm commit reads row 0 before any window has written the taps (solo.cpp)
        if (ok && cudaMemset(ln.taps, 0, (size_t) z.rows * NT * N * 4) != cudaSuccess) ok = false;
        ln.act = dev((size_t) z.act * 2, ok);
        ln.ctx = (float*) dev((size_t) z.work * N * 4, ok);
        ln.kb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.vb = (float*) dev((size_t) z.kv * KV * 4, ok);
        ln.pos3 = (int32_t*) dev((size_t) z.work * 3 * 4, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * z.rows * 3 * 4, cudaHostAllocDefault) != cudaSuccess)
            ok = false;
    }
    act_ = lane_[0].act;
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev((size_t) RB * N * 4, ok);
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaStreamCreateWithFlags(&early_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if (ok && cudaEventCreateWithFlags(&early_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && mapped_shared_ && cudaEventCreateWithFlags(&lane0_ev_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    x_ = (float*) dev((size_t) RB * N * 4, ok);
    dyn_ = (float*) dev((size_t) RB * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) RB * AQ * 4, ok);
    qo_ = (float*) dev((size_t) RB * AQ * 4, ok);
    tmp_ = (float*) dev((size_t) RB * N * 4, ok);
    g_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) RB * c_.ff * 4, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(kernels::gqa_decode_scratch_floats(att_cells_ + B, RB, c_.n_head, c_.head_dim) * 4, ok);
    selh_ = (float*) dev((size_t) RB * c_.rank * 4, ok);
    mask_x_ = (float*) dev((size_t) (B - 1) * N * 4, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(kernels::candidate_path_pair_floats(B - 1, c_.top_k) * 4, ok);
    hq_ = dev((size_t) RB * N * 2 + 4096, ok);
    lp_ = (float*) dev((size_t) RB * kernels::kLogprobStride * 4, ok);
    tok_ = (int32_t*) dev((size_t) (4 * RB + 64) * 4, ok);   // draft_batch: the tokens, then 3 positions a row
    picks_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
    conf_ = (float*) dev((size_t) (RB + 64) * 4, ok);
    const size_t q_cells = bank_offset(kBatchSlots + 1, B - 1, c_.top_k);
    if (!mapped_shared_) {
        ids_ = (int32_t*) dev((size_t) (RB + 64) * 4, ok);
        solo_ids_ = (int32_t*) dev((size_t) (B - 1) * sizeof(int32_t), ok);
        q_ids_ = (int32_t*) dev(q_cells * sizeof(int32_t), ok);
        q_p_ = (float*) dev(q_cells * sizeof(float), ok);
        ids_bank_[0] = ids_;
        q_ids_bank_[0] = q_ids_;
        q_p_bank_[0] = q_p_;
    } else {
        const size_t ids_bytes = (size_t) (RB + 64) * 4;
        const size_t solo_bytes = (size_t) (B - 1) * sizeof(int32_t);
        const size_t q_ids_bytes = q_cells * sizeof(int32_t);
        const size_t q_p_bytes = q_cells * sizeof(float);
        if (ok && (cudaHostAlloc(&solo_ids_host_, solo_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                   cudaHostGetDevicePointer((void**) &solo_ids_, solo_ids_host_, 0) != cudaSuccess)) {
            ok = false;
            (void) cudaGetLastError();
        }
        for (int b = 0; b < kOutBanks && ok; ++b) {
            if (cudaHostAlloc(&ids_host_[b], ids_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&q_ids_host_[b], q_ids_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&q_p_host_[b], q_p_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &ids_bank_[b], ids_host_[b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &q_ids_bank_[b], q_ids_host_[b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &q_p_bank_[b], q_p_host_[b], 0) != cudaSuccess) {
                ok = false;
                (void) cudaGetLastError();
            }
        }
        ids_ = ids_bank_[0];
        q_ids_ = q_ids_bank_[0];
        q_p_ = q_p_bank_[0];
    }
    d_draws_ = (kernels::CandidateDraw*) dev((size_t) kBatchSlots * sizeof(kernels::CandidateDraw), ok);
    if (!ok || cudaHostAlloc((void**) &h_meta_, (size_t) (4 * RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, (size_t) (RB + 64) * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draws_, (size_t) kBatchSlots * sizeof(kernels::CandidateDraw), cudaHostAllocDefault) !=
            cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cudaMemset(picks_, 0, (size_t) (RB + 64) * 4);
    // the window gemm's workspace: every call shape, for the most rows a call takes
    size_t need_p = 0, need_t = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, int T) {
        for (wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call cl;
            cl.fmt = f;
            cl.K = K;
            cl.n = 0;
            for (int64_t r : rows) cl.m[cl.n++].rows = r;
            size_t p = 0, t = 0;
            wg::workspace_need(cl, p, t);
            const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
            need_p = std::max(need_p, p * gr);
            need_t = std::max(need_t, t * gr);
        }
    };
    // a lane's own: a commit's shapes (kv_project's K and V products, up to kMaxMatrices a call), lane 0's also a draft's
    for (int k = 0; k < 2; ++k) {
        Lane& ln = lane_[k];
        need_p = need_t = 0;
        need(N * NT, {N}, ln.work_rows);
        need(N, {KV, KV}, ln.work_rows);
        if (c_.layers > 1) need(N, {KV, KV, KV}, ln.work_rows);
        if (k == 0) {
            need(N, {4LL * groups}, RB);
            need(N, {AQ, KV, KV}, RB);
            need(AQ, {N}, RB);
            need(N, {c_.ff, c_.ff}, RB);
            need(c_.ff, {N}, RB);
            need(N, {c_.rank}, RB);
        }
        ln.ws.partial = (float*) dev(need_p * 4, ok);
        ln.ws.tickets = (int32_t*) dev(need_t * 4, ok);
        ln.ws.partial_floats = need_p;
        ln.ws.tickets_n = need_t;
        if (ok) cudaMemset(ln.ws.tickets, 0, need_t * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    for (int k = 0; k < 2; ++k) {
        const uint64_t bytes = lane_bytes(c_, N, zs[k]) + (lane_[k].ws.partial_floats + lane_[k].ws.tickets_n) * 4;
        xolotl::log::info("xolotl dflash2", "lane %d: %d tap rows, %.1f MiB on the device", k, lane_[k].rows,
                          (double) bytes / 1048576.0);
    }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) RB, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) RB * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    kernels::gqa_warmup();   // opt HD=256 NTL=2 into extended dynamic SMEM before draft graph capture
    df_batch_graph_on_ = xolotl::core::exp_flag("df_batch_graph", 1) != 0;
    return true;
}
}  // namespace xolotl::core
