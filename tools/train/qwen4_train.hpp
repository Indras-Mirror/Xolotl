// Qwen4-35B-A3B on the QFN training machinery (qfn_topk.hpp): what differs from QFN is (1) the GGUF stores some
// tensors MERGED (llama.cpp #33626) and every dense tensor is Q8_0, (2) the PLE n-gram block on layer 1, (3) routed
// experts in Xolotl-only types (TQP3 151 / TQP4 150 / Q2_0 42 / TQP5-7) that ggml has no matmul for.
//
// This header loads one layer at a time as F32 (exact dequantization through ggml's type traits, which the patched
// ggml in tools/xolotl/ggml/xolotl-ggml.patch provides for every Xolotl type), splits the merged tensors back into the
// names qfn_top_layer() reads, and adds the PLE pieces:
//   * qwen4_ple_ngram_ids: the hashed n-gram ids (transformers Qwen4ExpTextNGramEmbedding.forward), host side
//   * qwen4_ple_gather:    rows of per_layer_token_embd (16 heads x 128 -> 2048 per token), host side, exact dequant
//   * qwen4_ple_block:     the in-graph part (Qwen4ExpTextPLELayer.forward): returns the [D, hc, T] delta for h
// Reference: transformers models/qwen4_exp/modeling_qwen4_exp.py (Qwen4ExpTextGatedResidual / NGramEmbedding /
// PLELayer / DecoderLayer) and the torch oracle ~/.quetza-data/qwen4/heal/dump_layer_ref.py (gate G1).
#pragma once

#include "qfn_topk.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace xolotl::train {

// ---- exact F32 dequantization of one GGUF tensor ------------------------------------------------------------------
struct Q4File {
    PackTensors p;            // kv + meta (shapes/types); p.t gets the F32 tensors under QFN names
    FILE * f = nullptr;
    size_t data0 = 0;

    bool open(const std::string & path) {
        if (!p.open(path)) return false;
        f = std::fopen(path.c_str(), "rb");
        data0 = gguf_get_data_offset(p.g);
        return f != nullptr;
    }
    ggml_tensor * meta(const std::string & n) const { return ggml_get_tensor(p.meta, n.c_str()); }
    size_t off(const std::string & n) const { return data0 + gguf_get_tensor_offset(p.g, gguf_find_tensor(p.g, n.c_str())); }

    // rows [r0, r0 + nr) of a tensor (a "row" = ne0 elements) dequantized to F32
    std::vector<float> rows_f32(const std::string & n, int64_t r0, int64_t nr) const {
        ggml_tensor * m = meta(n);
        if (!m) { std::fprintf(stderr, "qwen4: no tensor %s\n", n.c_str()); std::exit(1); }
        const size_t rb = ggml_row_size(m->type, m->ne[0]);
        std::vector<uint8_t> raw(rb * (size_t) nr);
        if (fseeko(f, (off_t) (off(n) + rb * (size_t) r0), SEEK_SET) != 0 || std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
            std::fprintf(stderr, "qwen4: read %s failed\n", n.c_str()); std::exit(1);
        }
        std::vector<float> out((size_t) (m->ne[0] * nr));
        if (m->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), raw.data(), out.size() * 4);
        } else {
            const auto * tr = ggml_get_type_traits(m->type);
            if (!tr->to_float) { std::fprintf(stderr, "qwen4: no to_float for %s type %d\n", n.c_str(), (int) m->type); std::exit(1); }
            tr->to_float(raw.data(), out.data(), (int64_t) out.size());
        }
        return out;
    }
    std::vector<float> all_f32(const std::string & n) const {
        ggml_tensor * m = meta(n);
        return rows_f32(n, 0, ggml_nelements(m) / m->ne[0]);
    }
};

// the QFN names a Qwen4 layer provides once its merged tensors are split (qwen4_load_layer)
inline std::vector<std::pair<std::string, std::vector<int64_t>>> qwen4_layer_plan(const Q4File & q, int64_t l) {
    const std::string b = "blk." + std::to_string((long long) l) + ".";
    std::vector<std::pair<std::string, std::vector<int64_t>>> v;
    for (const char * s : { "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight",
                            "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight", "attn_v.weight",
                            "attn_output.weight", "hc_attn_norm.weight", "hc_attn_up.weight", "hc_ffn_norm.weight",
                            "hc_ffn_up.weight", "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                            "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
                            "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ple_key.weight", "ple_value.weight",
                            "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight" }) {
        ggml_tensor * m = q.meta(b + s);
        if (m) v.push_back({ b + s, { m->ne[0], m->ne[1], m->ne[2], m->ne[3] } });
    }
    return v;
}

// Load layer l as F32 into a fresh context (returned; free it when the layer is done) and register every tensor in
// q.p.t under the names qfn_top_layer / qfn_ffn / qwen4_ple_block read.  Merged tensors (rows [a | b], ne1 = out):
//   attn_qkv_gate [D, 12288] -> attn_qkv [D, 8192] | attn_gate [D, 4096]
//   ssm_beta_alpha [D, 64]   -> ssm_beta [D, 32] | ssm_alpha [D, 32]
//   hc_{attn,ffn}_down_inject [hc*D, 260] -> hc_*_down [hc*D, 256] | hc_*_inject [hc*D, 4]
inline ggml_context * qwen4_load_layer(Q4File & q, int64_t l) {
    const std::string b = "blk." + std::to_string((long long) l) + ".";
    auto plan = qwen4_layer_plan(q, l);
    struct Split { std::string src; std::vector<std::pair<std::string, int64_t>> parts; };   // (name, rows)
    std::vector<Split> splits;
    if (q.meta(b + "attn_qkv_gate.weight")) {
        const int64_t n = q.meta(b + "attn_qkv_gate.weight")->ne[1];
        splits.push_back({ b + "attn_qkv_gate.weight", { { b + "attn_qkv.weight", n * 2 / 3 }, { b + "attn_gate.weight", n / 3 } } });
    }
    if (q.meta(b + "ssm_beta_alpha.weight")) {
        const int64_t n = q.meta(b + "ssm_beta_alpha.weight")->ne[1];
        splits.push_back({ b + "ssm_beta_alpha.weight", { { b + "ssm_beta.weight", n / 2 }, { b + "ssm_alpha.weight", n / 2 } } });
    }
    for (const char * h : { "hc_attn", "hc_ffn" }) {
        const std::string src = b + h + "_down_inject.weight";
        if (ggml_tensor * m = q.meta(src)) {
            const int64_t n = m->ne[1];
            splits.push_back({ src, { { b + h + "_down.weight", n - 4 }, { b + h + "_inject.weight", 4 } } });
        }
    }
    size_t bytes = 0, cnt = 0;
    for (auto & [n, ne] : plan) { bytes += (size_t) (ne[0] * ne[1] * ne[2] * ne[3]) * 4 + 512; ++cnt; }
    for (auto & s : splits) { ggml_tensor * m = q.meta(s.src); bytes += (size_t) ggml_nelements(m) * 4 + 1024; cnt += s.parts.size(); }
    ggml_init_params ip = { bytes + cnt * ggml_tensor_overhead() + (1u << 20), nullptr, false };
    ggml_context * c = ggml_init(ip);
    for (auto & [n, ne] : plan) {
        int nd = 1;
        for (int i = 1; i < 4; ++i) if (ne[i] > 1) nd = i + 1;
        ggml_tensor * t = ggml_new_tensor(c, GGML_TYPE_F32, nd, ne.data());
        ggml_set_name(t, n.c_str());
        std::vector<float> v = q.all_f32(n);
        // QWEN4_EXPERTS_BF16=1: round routed experts to bf16 (nearest even) - what the torch oracle computes with
        // (heal_train ExpertsTQ.weights(torch.bfloat16)), to compare like with like in gate G1
        static const bool bf = std::getenv("QWEN4_EXPERTS_BF16") && std::atoi(std::getenv("QWEN4_EXPERTS_BF16"));
        if (bf && n.find("_exps.") != std::string::npos)
            for (float & x : v) { uint32_t u; std::memcpy(&u, &x, 4); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; std::memcpy(&x, &u, 4); }
        std::memcpy(t->data, v.data(), v.size() * 4);
        q.p.t[n] = t;
    }
    for (auto & s : splits) {
        ggml_tensor * m = q.meta(s.src);
        int64_t r0 = 0;
        for (auto & [n, nr] : s.parts) {
            ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->ne[0], nr);
            ggml_set_name(t, n.c_str());
            const std::vector<float> v = q.rows_f32(s.src, r0, nr);
            std::memcpy(t->data, v.data(), v.size() * 4);
            q.p.t[n] = t;
            r0 += nr;
        }
    }
    return c;
}

// ---- PLE: hashed n-gram ids (host) ---------------------------------------------------------------------------------
struct Qwen4Ple {
    int64_t ngram = 3, heads_per = 8, eos = 248044;
    std::vector<int64_t> mult, offsets, sizes;   // layer multipliers [ngram], per-head offset / vocab size [16]

    void read(const PackTensors & p) {
        auto arr = [&](const char * key) {
            std::vector<int64_t> v;
            const int64_t id = gguf_find_key(p.g, key);
            if (id < 0) { std::fprintf(stderr, "qwen4: missing kv %s\n", key); std::exit(1); }
            const size_t n = gguf_get_arr_n(p.g, id);
            const enum gguf_type ty = gguf_get_arr_type(p.g, id);
            const void * d = gguf_get_arr_data(p.g, id);
            for (size_t i = 0; i < n; ++i) {
                switch (ty) {
                    case GGUF_TYPE_INT64:  v.push_back(((const int64_t *) d)[i]); break;
                    case GGUF_TYPE_UINT64: v.push_back((int64_t) ((const uint64_t *) d)[i]); break;
                    case GGUF_TYPE_INT32:  v.push_back(((const int32_t *) d)[i]); break;
                    case GGUF_TYPE_UINT32: v.push_back(((const uint32_t *) d)[i]); break;
                    default: std::fprintf(stderr, "qwen4: kv %s: array type %d\n", key, (int) ty); std::exit(1);
                }
            }
            return v;
        };
        mult = arr("qwen4exp.ple.layer_multipliers");
        offsets = arr("qwen4exp.ple.head_offsets");
        sizes = arr("qwen4exp.ple.head_vocab_sizes");
        ngram = p.kv_i("qwen4exp.ple.ngram_size");
        heads_per = p.kv_i("qwen4exp.ple.heads_per_ngram");
        eos = p.kv_i("qwen4exp.ple.eos_token_id");
    }
    int64_t n_heads() const { return (ngram - 1) * heads_per; }

    // ids [T] (one fresh window: the history before it is EOS, as transformers without a cache) -> [T, n_heads]
    // _shift_right_ignore_eos: a token at history position p shifted by s is history[p - s] when p - s >= 0 and p - s
    // is inside p's segment (segment = after the last EOS strictly before p), else EOS.  mixed = tok * m0 ^ tok1 * m1
    // [^ tok2 * m2] in wrapping int64 (torch long), id = remainder(mixed, size) (non-negative) + offset.
    std::vector<int64_t> ngram_ids(const std::vector<int64_t> & ids) const {
        const int64_t ctx = ngram - 1, T = (int64_t) ids.size(), N = T + ctx;
        std::vector<int64_t> hist((size_t) N, eos);
        for (int64_t t = 0; t < T; ++t) hist[(size_t) (ctx + t)] = ids[(size_t) t];
        std::vector<int64_t> prev_eos((size_t) N, -1);
        int64_t last = -1;
        for (int64_t p = 0; p < N; ++p) { prev_eos[(size_t) p] = last; if (hist[(size_t) p] == eos) last = p; }
        auto shifted = [&](int64_t p, int64_t s) -> int64_t {
            if (s == 0) return hist[(size_t) p];
            const int64_t src = p - s, in_seg = p - (prev_eos[(size_t) p] + 1);
            return (src >= 0 && in_seg >= s) ? hist[(size_t) src] : eos;
        };
        const int64_t H = n_heads();
        std::vector<int64_t> out((size_t) (T * H));
        for (int64_t t = 0; t < T; ++t) {
            const int64_t p = ctx + t;
            for (int64_t n = 2; n <= ngram; ++n) {
                uint64_t mixed = (uint64_t) shifted(p, 0) * (uint64_t) mult[0];
                for (int64_t q = 1; q < n; ++q) mixed ^= (uint64_t) shifted(p, q) * (uint64_t) mult[(size_t) q];
                const int64_t sm = (int64_t) mixed;
                for (int64_t h = 0; h < heads_per; ++h) {
                    const int64_t gh = (n - 2) * heads_per + h, sz = sizes[(size_t) gh];
                    int64_t r = sm % sz;
                    if (r < 0) r += sz;
                    out[(size_t) (t * H + gh)] = r + offsets[(size_t) gh];
                }
            }
        }
        return out;
    }
};

// rows of per_layer_token_embd for every (token, head): [T, n_heads * 128] F32, head-major per token
inline std::vector<float> qwen4_ple_gather(const Q4File & q, const std::vector<int64_t> & ng, int64_t n_heads) {
    const std::string n = "per_layer_token_embd.weight";
    const int64_t dh = q.meta(n)->ne[0];
    std::vector<float> e(ng.size() * (size_t) dh);
    for (size_t i = 0; i < ng.size(); ++i) {
        const std::vector<float> r = q.rows_f32(n, ng[i], 1);
        std::memcpy(&e[i * (size_t) dh], r.data(), (size_t) dh * 4);
    }
    (void) n_heads;
    return e;
}

// Qwen4ExpTextPLELayer.forward, in graph: h [D, hc, T], emb [n_heads*128 (= D), T] (constant) -> delta [D, hc, T]
inline ggml_tensor * qwen4_ple_block(ggml_context * c, ggml_tensor * h, ggml_tensor * emb, const PackTensors & p,
                                     int64_t l, const QfnGeom & G) {
    const std::string b = "blk." + std::to_string((long long) l) + ".";
    const int64_t D = G.D, hc = G.hc, T = h->ne[2];
    auto gnorm = [&](ggml_tensor * x, const char * w) {           // grouped RMSNorm (group = one stream) * gamma [D, hc]
        return ggml_mul(c, ggml_rms_norm(c, x, G.eps), ggml_reshape_2d(c, p.get(b + w), D, hc));
    };
    ggml_tensor * key = gnorm(ggml_reshape_3d(c, ggml_mul_mat(c, p.get(b + "ple_key.weight"), emb), D, hc, T), "ple_norm_key.weight");
    ggml_tensor * val = ggml_mul_mat(c, p.get(b + "ple_value.weight"), emb);                               // [D, T]
    ggml_tensor * qn = gnorm(h, "ple_norm_query.weight");
    ggml_tensor * g = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, key, qn)), 1.0f / std::sqrt((float) D));    // [1, hc, T]
    g = ggml_mul(c, ggml_sgn(c, g), ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, g), 1e-6f, INFINITY)));
    ggml_tensor * gv = ggml_mul(c, ggml_repeat_4d(c, ggml_sigmoid(c, g), D, hc, T, 1),
                                ggml_repeat_4d(c, ggml_reshape_3d(c, val, D, 1, T), D, hc, T, 1));      // [D, hc, T]
    ggml_tensor * gvn = ggml_reshape_2d(c, ggml_cont(c, gnorm(gv, "ple_norm_conv.weight")), D * hc, T);
    // depthwise causal conv, kernel K, dilation = ngram_size: tap k reads t - dil*(K-1-k)
    ggml_tensor * cw = p.get(b + "ple_conv1d.weight");                                                    // [K, D*hc]
    const int64_t K = cw->ne[0], dil = 3;
    ggml_tensor * acc = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        const int s = (int) (dil * (K - 1 - k));
        ggml_tensor * x = s ? ggml_view_2d(c, ggml_pad_ext(c, gvn, 0, 0, s, 0, 0, 0, 0, 0), D * hc, T,
                                           (size_t) (D * hc) * sizeof(float), 0)
                            : gvn;
        ggml_tensor * wk = ggml_cont(c, ggml_view_2d(c, cw, 1, D * hc, cw->nb[1], (size_t) k * cw->nb[0]));   // [1, D*hc]
        ggml_tensor * term = ggml_mul(c, ggml_cont(c, x), ggml_repeat_4d(c, ggml_reshape_2d(c, wk, D * hc, 1), D * hc, T, 1, 1));
        acc = acc ? ggml_add(c, acc, term) : term;
    }
    return ggml_add(c, gv, ggml_reshape_3d(c, ggml_silu(c, acc), D, hc, T));
}

}  // namespace xolotl::train
