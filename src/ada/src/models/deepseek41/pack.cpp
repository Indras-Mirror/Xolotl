// src/models/deepseek41/pack.cpp - reads the DeepSeek-V4.1 pack's meta section.
#include "models/deepseek41/pack.hpp"

#include "xolotl/model/pack_json.hpp"
#include "models/deepseek41/engram_rows.hpp"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <filesystem>
#include <string_view>

namespace xolotl::models::deepseek41 {
namespace {

using core::Json;
using namespace xolotl::model::pack_json;

const Json* member(const Json& o, const char* k) { return o.get(k); }

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p.geo = {};
    p.tensors.clear();
    p.experts.clear();
    p.experts_range = {};
    p.engram = {};
    p.gguf_path.clear();
    p.vision = {};
    p.dspark = {};
    if (!p.file.open(path, err, true) || !p.file.load_meta(err)) return false;
    p.gguf_path = p.file.find("gguf") != nullptr ? p.file.find("gguf")->path : path;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "deepseek41") {
        err = path + ": not a deepseek41 pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    Geometry& g = p.geo;
    auto u = [&](const char* k, double d = 0) { return (int) num_or(member(*gj, k), d); };
    g.n_layers = u("block_count");
    g.n_embd = u("embedding_length");
    g.n_head = u("attention.head_count");
    g.head_dim = u("attention.key_length");
    g.rope_dim = u("rope.dimension_count");
    g.q_lora = u("attention.q_lora_rank");
    g.window = u("attention.sliding_window");
    g.o_groups = u("attention.output_group_count");
    g.o_lora = u("attention.output_lora_rank");
    g.n_expert = u("expert_count");
    g.n_used = u("expert_used_count");
    g.n_ff_exp = u("expert_feed_forward_length");
    g.n_shared = u("expert_shared_count");
    g.weight_scale = (float) num_or(member(*gj, "expert_weights_scale"), 1.0);
    g.rms_eps = (float) num_or(member(*gj, "attention.layer_norm_rms_epsilon"), 1e-20);
    g.hc_eps = (float) num_or(member(*gj, "hyper_connection.epsilon"), 1e-6);
    g.sinkhorn_iters = u("hyper_connection.sinkhorn_iterations", 20);
    g.attn_out_fp8 = u("attention.output_fp8") != 0;
    g.idx_heads = u("attention.indexer.head_count");
    g.idx_dim = u("attention.indexer.key_length");
    g.idx_top_k = u("attention.indexer.top_k");
    g.rope_base = (float) num_or(member(*gj, "rope.freq_base"), 10000.0);
    g.comp_rope_base = (float) num_or(member(*gj, "attention.compress_rope_freq_base"), 160000.0);
    g.context_length = (int64_t) num_or(member(*gj, "context_length"), 0);
    g.yarn_factor = (float) num_or(member(*gj, "rope.scaling.factor"), 16.0);
    g.yarn_orig_ctx = (int) num_or(member(*gj, "rope.scaling.original_context_length"), 65536.0);
    if (g.yarn_factor < 1.f || g.yarn_orig_ctx < 1) {
        err = path + ": meta.geometry has an invalid rope scaling";
        return false;
    }
    for (double d : numbers(member(*gj, "swiglu_clamp_exp"))) g.clamp_exp.push_back((float) d);
    for (double d : numbers(member(*gj, "swiglu_clamp_shexp"))) g.clamp_shexp.push_back((float) d);
    for (double d : numbers(member(*gj, "attention.compress_ratios"))) g.compress_ratio.push_back((int) d);
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_embd % 32 != 0 || g.n_expert <= 0 || g.n_used <= 0 || g.n_used > 8 ||
        g.n_used > g.n_expert || g.n_ff_exp <= 0 || g.n_ff_exp % 32 != 0 || g.n_shared < 0) {
        err = path + ": meta.geometry is incomplete or invalid";
        return false;
    }
    for (int r : g.compress_ratio) {
        if (r < 0) {
            err = path + ": meta.geometry has a negative compress ratio";
            return false;
        }
    }
    g.compress_ratio.resize((size_t) g.n_layers, 0);
    g.clamp_exp.resize((size_t) g.n_layers, 10.0f);
    g.clamp_shexp.resize((size_t) g.n_layers, 10.0f);
    if (const Json* gk = meta.get("gguf_kv"))
        if (const Json* t = gk->get("tokenizer.ggml.tokens"); t && t->is_array() && t->count <= (uint64_t) INT_MAX)
            g.n_vocab = (int) t->count;
    if (g.n_vocab <= 0) {
        err = path + ": meta has no vocabulary size";
        return false;
    }

    // Tensors whose kernels read raw F32 (type 0) or BF16 (type 30) directly without a quantized matvec path.
    // Keep in sync with F32_GLOBAL / F32_LAYER / F32_OR_BF16_LAYER / BF16_LAYER in tools/convert/arch/deepseek41.py.
    const auto validate_tensor_type = [&](const std::string& name, int type) -> bool {
        const char* want = nullptr;
        bool ok = true;
        if (name == "output_norm.weight") {
            ok = type == 0;
            want = "F32 (type 0)";
        } else if (name.compare(0, 4, "blk.") == 0) {
            size_t i = 4;
            while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
            if (i > 4 && i < name.size() && name[i] == '.') {
                const std::string_view suf(name.data() + i + 1, name.size() - i - 1);
                if (suf == "attn_norm.weight" || suf == "ffn_norm.weight" || suf == "attn_kv_a_norm.weight" ||
                    suf == "attn_q_a_norm.weight" || suf == "attn_compressor_norm.weight" || suf == "indexer.k_norm.weight" ||
                    suf == "attn_sinks.weight" || suf == "engram_gate.weight" || suf == "exp_probs_b.bias" ||
                    suf == "exp_probs_b_vl.bias" || suf == "hc_attn_fn.weight" || suf == "hc_attn_scale.weight" ||
                    suf == "hc_attn_base.weight" || suf == "hc_ffn_fn.weight" || suf == "hc_ffn_scale.weight" ||
                    suf == "hc_ffn_base.weight") {
                    ok = type == 0;
                    want = "F32 (type 0)";
                } else if (suf == "ffn_gate_inp.weight") {
                    ok = type == 0 || type == 30;
                    want = "F32 (type 0) or BF16 (type 30)";
                } else if (suf == "attn_compressor_kv.weight" || suf == "attn_compressor_gate.weight" ||
                           suf == "indexer.attn_k.weight" || suf == "indexer.attn_q_b.weight" ||
                           suf == "indexer.proj.weight") {
                    ok = type == 30;
                    want = "BF16 (type 30)";
                }
            }
        }
        if (!ok) {
            err = path + ": tensor " + name + " has ggml type " + std::to_string(type) + ", expected " + want;
            return false;
        }
        return true;
    };

    // tensors; offsets are relative to the section a tensor names (the GGUF section by default)
    for (const auto& [name, t] : tj->members) {
        if (!t.is_object()) {
            err = path + ": tensor " + name + " is not an object";
            return false;
        }
        const Json* off_j = t.get("offset");
        if (!off_j || off_j->type != Json::Type::Int || off_j->neg) {
            err = path + ": tensor " + name + " has no valid offset";
            return false;
        }
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), 0);
        if (!validate_tensor_type(name, r.type)) return false;
        if (const Json* sh = t.get("shape"); sh && sh->is_array())
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        const Json* bytes_j = t.get("bytes");
        if (bytes_j && (bytes_j->type != Json::Type::Int || bytes_j->neg)) {
            err = path + ": tensor " + name + " has an invalid byte size";
            return false;
        }
        r.bytes = bytes_j ? bytes_j->u64() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        const uint64_t rel_off = off_j->u64();
        if (rel_off > sec->bytes || r.bytes > sec->bytes - rel_off) {
            err = path + ": tensor " + name + " runs past the end of section " + section;
            return false;
        }
        r.offset = sec->offset + rel_off;
        p.tensors.emplace(name, std::move(r));
    }

    p.vision = p.file.range("vision/mmproj");
    p.dspark = p.file.range("dspark/gguf");
    // another drafter for this model (tools/draft_train writes one), without rewriting the pack
    if (const char* const other = std::getenv("XOLOTL_DRAFTER"); other != nullptr && *other != 0 && !p.dspark.empty()) {
        const core::FileRange f(other);
        if (!f.exists()) {
            err = std::string("XOLOTL_DRAFTER: cannot read ") + other;
            return false;
        }
        p.dspark = core::FileRange(other, 0, f.size());
    }

    // the experts section and its per-layer layout
    p.experts_range = p.file.range("experts");
    if (p.experts_range.empty()) {
        err = path + ": missing experts section";
        return false;
    }
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    {
        std::istringstream in(std::string(text.begin(), text.end()));
        std::string line;
        p.experts.resize((size_t) g.n_layers);
        std::vector<uint8_t> has((size_t) g.n_layers, 0);
        struct ELine {
            int layer, expert, gu, d, up;
            uint64_t blob;
        };
        std::vector<ELine> elines;
        int seen = 0, version = 0;
        while (std::getline(in, line)) {
            if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            if (version >= 8 && line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
                char tag = 0;
                long long l = -1, e = -1, gu = -1, d = -1, up = -1;
                unsigned long long by = 0;
                if (!(ls >> tag >> l >> e >> gu >> d >> up >> by) || tag != 'e' || l < 0 || l >= g.n_layers ||
                    e < 0 || e >= g.n_expert || by == 0) {
                    err = "experts.layout: bad per-expert line '" + line + "'";
                    return false;
                }
                if (up != gu) {   // this model's kernels take one gate/up type per expert
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(e) +
                          "'s gate and up differ in type";
                    return false;
                }
                elines.push_back({(int) l, (int) e, (int) gu, (int) d, (int) up, (uint64_t) by});
                continue;
            }
            long long l, gu, d, up = -1;
            unsigned long long off, by;
            if (!(ls >> l >> gu >> d >> off >> by) || l < 0 || l >= g.n_layers || by == 0 ||
                (uint64_t) off > p.experts_range.bytes ||
                (version < 8 && (uint64_t) by > (p.experts_range.bytes - (uint64_t) off) / (uint64_t) g.n_expert) ||
                (version >= 7 && !(ls >> up))) {
                err = "experts.layout: bad line '" + line + "'";
                return false;
            }
            if (version >= 7 && up != gu) {   // v7: the up rows' type; this model's kernels take one gate/up type
                err = "experts.layout: layer " + std::to_string(l) + "'s gate and up differ in type";
                return false;
            }
            if (has[(size_t) l]) {
                err = "experts.layout: duplicate layer " + std::to_string(l);
                return false;
            }
            has[(size_t) l] = 1;
            p.experts[(size_t) l] = {(int) gu, (int) d, off, by, {}, {}, {}, {}};
            ++seen;
        }
        if (seen != g.n_layers) {
            err = "experts.layout lists " + std::to_string(seen) + " layers, the model has " + std::to_string(g.n_layers);
            return false;
        }
        std::vector<uint8_t> has_e((size_t) g.n_layers, 0);
        for (const ELine& x : elines) has_e[(size_t) x.layer] = 1;
        for (int l = 0; l < g.n_layers; ++l) {
            ExpertLayer& el = p.experts[(size_t) l];
            if (!has_e[(size_t) l]) {
                if (el.blob_bytes > (p.experts_range.bytes - el.offset) / (uint64_t) g.n_expert) {
                    err = "experts.layout: layer " + std::to_string(l) + " runs past the end of experts";
                    return false;
                }
                continue;
            }
            el.expert_gu_type.assign((size_t) g.n_expert, 0);
            el.expert_d_type.assign((size_t) g.n_expert, 0);
            el.expert_off.assign((size_t) g.n_expert, 0);
            el.expert_bytes.assign((size_t) g.n_expert, 0);
            std::vector<uint8_t> seen_e((size_t) g.n_expert, 0);
            uint64_t max_seen = 0;
            for (const ELine& x : elines) {
                if (x.layer != l) continue;
                if (seen_e[(size_t) x.expert]) {
                    err = "experts.layout: duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
                    return false;
                }
                if (x.blob > el.blob_bytes) {
                    err = "experts.layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) +
                          " exceeds layer slot bytes";
                    return false;
                }
                seen_e[(size_t) x.expert] = 1;
                el.expert_gu_type[(size_t) x.expert] = x.gu;
                el.expert_d_type[(size_t) x.expert] = x.d;
                el.expert_bytes[(size_t) x.expert] = x.blob;
                if (x.blob > max_seen) max_seen = x.blob;
            }
            for (int e = 0; e < g.n_expert; ++e) {
                if (!seen_e[(size_t) e]) {
                    err = "experts.layout: layer " + std::to_string(l) + " missing expert " + std::to_string(e);
                    return false;
                }
            }
            if (max_seen != el.blob_bytes) {
                err = "experts.layout: layer " + std::to_string(l) + " slot bytes do not match widest expert";
                return false;
            }
            uint64_t sum = 0;
            for (int e = 0; e < g.n_expert; ++e) {
                el.expert_off[(size_t) e] = sum;
                if (el.expert_bytes[(size_t) e] > p.experts_range.bytes - el.offset - sum) {
                    err = "experts.layout: layer " + std::to_string(l) + " runs past the end of experts";
                    return false;
                }
                sum += el.expert_bytes[(size_t) e];
            }
        }
    }

    // Engram
    if (const Json* ej = meta.get("engram"); ej && ej->is_object()) {
        EngramInfo& e = p.engram;
        const Json* sec_j = ej->get("section");
        const std::string sec_name = sec_j && sec_j->is_string() ? sec_j->s : "engram";
        const Json* files = ej->get("files");   // the tables where they are, one file per Engram layer, instead of a section
        if (files && (!files->is_array() || files->items.size() != 2)) {
            err = path + ": meta.engram.files lists two tables";
            return false;
        }
        const core::ModelFile::Section* sec = files ? nullptr : p.file.find(sec_name);
        if (!sec && !files) {
            err = path + ": meta.engram names a missing section";
            return false;
        }
        const Json *rows_j = ej->get("rows"), *rb_j = ej->get("row_bytes"), *rv_j = ej->get("row_values");
        if (!rows_j || rows_j->type != Json::Type::Int || rows_j->neg ||
            !rb_j || rb_j->type != Json::Type::Int || rb_j->neg ||
            !rv_j || rv_j->type != Json::Type::Int || rv_j->neg) {
            err = path + ": meta.engram is missing rows, row_bytes or row_values";
            return false;
        }
        e.rows = rows_j->u64();
        if (files) {
            const auto at = [&](int i, std::string& file, uint64_t& off, uint64_t& rows) {
                const Json &f = files->items[(size_t) i], *fp = f.get("path"), *fo = f.get("offset"), *fr = f.get("rows");
                if (!fp || !fp->is_string() || !fo || fo->type != Json::Type::Int || fo->neg || !fr || fr->type != Json::Type::Int || fr->neg)
                    return false;
                std::filesystem::path at_path(fp->s);   // a relative path is from the pack's folder
                if (at_path.is_relative()) at_path = std::filesystem::path(path).parent_path() / at_path;
                file = at_path.string();
                off = fo->u64();
                rows = fr->u64();
                return true;
            };
            uint64_t rows2 = 0;
            if (!at(0, e.path, e.file_offset, e.rows1) || !at(1, e.path2, e.file_offset2, rows2) || e.rows1 + rows2 != e.rows) {
                err = path + ": meta.engram.files does not cover the table's rows";
                return false;
            }
        } else {
            e.path = sec->path;
            e.file_offset = sec->offset;
        }
        const uint64_t row_bytes_u = rb_j->u64();
        const uint64_t row_values_u = rv_j->u64();
        e.type = (int) num_or(ej->get("type_id"), 20);
        if (row_values_u != 256) {   // every consumer dequantizes one row into 256 floats
            err = path + ": the Engram rows hold " + std::to_string(row_values_u) + " values; rows of 256 values are read";
            return false;
        }
        e.row_values = 256;
        const size_t want = engram_row_bytes(e.type, e.row_values);   // the whole row: blocks of 32 values, or of 256
        if (want == 0 || row_bytes_u != want) {
            err = path + ": the Engram rows are type " + std::to_string(e.type) + " of " + std::to_string(row_bytes_u) +
                  " bytes; IQ4_NL, Q5_K, Q6_K, MXFP4 and MXFP8 rows are read";
            return false;
        }
        e.row_bytes = (uint32_t) row_bytes_u;
        if (sec && e.rows > sec->bytes / (uint64_t) e.row_bytes) {
            err = path + ": meta.engram rows exceed its section size";
            return false;
        }
        for (double d : numbers(ej->get("ple.layers"))) {
            const int l = (int) d;
            if (l < 0 || l >= g.n_layers) {
                err = path + ": meta.engram layer out of range";
                return false;
            }
            e.layers.push_back(l);
        }
        EngramHashParams& h = e.hash;
        h.n_gram = (int) num_or(ej->get("ple.ngram_size"), 4);
        h.n_head = (int) num_or(ej->get("ple.heads_per_ngram"), 8);
        h.pad_token_id = (int) num_or(ej->get("engram.pad_token_id"), 2);
        if (h.n_gram < 2 || h.n_gram > 9 || h.n_head <= 0 || h.n_head > INT_MAX / (h.n_gram - 1)) {
            err = path + ": meta.engram has invalid n-gram geometry";
            return false;
        }
        h.mult = unsigneds(ej->get("ple.layer_multipliers"));
        h.primes = unsigneds(ej->get("ple.head_vocab_sizes"));
        h.offsets = unsigneds(ej->get("ple.head_offsets"));
        const size_t ne = e.layers.size();
        if (h.mult.size() != ne * (size_t) h.n_gram || h.primes.size() != ne * (size_t) h.n_cols() ||
            h.offsets.size() != ne * (size_t) h.n_cols()) {
            err = path + ": the Engram hash arrays do not match its layer count";
            return false;
        }
        for (size_t i = 0; i < h.primes.size(); ++i) {
            if (h.primes[i] == 0) {
                err = path + ": meta.engram has a zero head vocab size";
                return false;
            }
            if (h.offsets[i] > e.rows || h.primes[i] > e.rows - h.offsets[i]) {
                err = path + ": meta.engram head range exceeds table rows";
                return false;
            }
        }
        std::vector<uint8_t> raw;
        if (!p.file.read("meta", raw, err)) return false;
        if (!int_array(std::string(raw.begin(), raw.end()), "deepseek41.engram.token_map", h.token_map)) {
            err = path + ": the Engram token map is missing";
            return false;
        }
        if (h.pad_token_id < 0 || (size_t) h.pad_token_id >= h.token_map.size()) {
            err = path + ": meta.engram pad_token_id is out of range";
            return false;
        }
        e.present = true;
    }
    return true;
}

}  // namespace xolotl::models::deepseek41
