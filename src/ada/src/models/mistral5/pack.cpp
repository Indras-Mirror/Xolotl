// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/model/pack_json.hpp"

#include <sstream>

namespace xolotl::models::mistral5 {
namespace {

using core::Json;
using namespace xolotl::model::pack_json;

bool expert_type(int t) {
    switch (t) {
        case 8: case 10: case 11: case 12: case 13: case 14:  // Q8_0 and K-quants
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:  // IQ
        case 39:  // MXFP4
            return true;
        default: return false;
    }
}

}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("mistral5." + s);
        if (!j && missing.empty()) missing = "mistral5." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("mistral5." + s), d); };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon");
    g.gdp.heads = (int) num("gdp.head_count");
    g.gdp.n = (int) num("gdp.householder_count");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length"), gv = (int) num("gdp.value_length");
    const int streams = (int) num("residual.stream_count");
    g.max_forget = (float) num("residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length");
    g.routed_scale = (float) num("expert_weights_scale");
    g.clamp = (float) num("activation_clamp");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    if (g.n_embd <= 0 || g.n_ff <= 0 || g.n_expert < 1 || g.n_used < 1 || g.n_used > g.n_expert ||
        g.n_latent <= 0 || g.n_ff_exp <= 0 || !(g.clamp > 0) || n_moe == 0 || g.mtp_layers < 0 || g.mtp_layers > 1 ||
        g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && (g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 || g.v_merge != 2)) {
        err = path + ": a vision tower this engine does not run";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        const uint64_t off = t.get("offset")->u64();
        if (off > sec->bytes || r.bytes > sec->bytes - off) {
            err = path + ": tensor " + name + " is outside the gguf section";
            return false;
        }
        r.offset = sec->offset + off;
        p.tensors.emplace(name, std::move(r));
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    const int n_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) n_layers, ExpertLayer{});
    std::vector<bool> seen((size_t) n_layers, false);
    const bool v8 = text.size() > 12 && std::string(text.begin(), text.begin() + 12) == "# experts v8";
    uint64_t next = 0;
    // v8: a layer line names the widest blob, then an `e` line per expert its own types and bytes, one after another
    int mixed_layer = -1, mixed_next = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        if (line[0] == 'e') {
            char tag = 0;
            int l = -1, e = -1, gu = 0, dt = 0, ut = 0;
            unsigned long long by = 0;
            const bool read = (bool) (ls >> tag >> l >> e >> gu >> dt >> ut >> by);
            const bool x3 = read && kernels::cpu::exl3_supported(gu);
            if (!read || l < 0 || l >= n_layers || !seen[(size_t) l] || e != (l == mixed_layer ? mixed_next : 0) || e >= g.n_expert || ut != gu ||
                (x3 ? !kernels::exl3_gateless_supported(gu, dt, g.n_latent, g.n_ff_exp) : gu != 39 || dt != 39)) {
                err = "experts.layout: bad line '" + line + "' (a mixed layer holds MXFP4 and EXL3 mul1 experts, in order)";
                return false;
            }
            ExpertLayer& L = p.experts[(size_t) l];
            if (l != mixed_layer) {
                mixed_layer = l, mixed_next = 0;
                next = L.offset;
            }
            auto layout = kernels::native_expert_layout(gu, dt, g.n_latent, g.n_ff_exp);
            kernels::native_expert_gateless(layout, g.clamp);
            if (by != layout.bytes || by > L.blob_bytes || next + by > p.experts_range.bytes) {
                err = "experts.layout: bad size at layer " + std::to_string(l) + " expert " + std::to_string(e);
                return false;
            }
            L.gu_types.push_back(gu), L.d_types.push_back(dt);
            L.offsets.push_back(next - L.offset), L.bytes.push_back(by);
            L.layouts.push_back(layout);
            next += by;
            ++mixed_next;
            continue;
        }
        if (mixed_layer >= 0 && mixed_next != g.n_expert) {
            err = "experts.layout: layer " + std::to_string(mixed_layer) + " lists " + std::to_string(mixed_next) + " experts";
            return false;
        }
        int l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= n_layers || seen[(size_t) l] || !expert_type(gu) ||
            !expert_type(dt) || !kernels::native_expert_supported(gu, dt, g.n_latent, g.n_ff_exp)) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        auto layout = kernels::native_expert_layout(gu, dt, g.n_latent, g.n_ff_exp);
        kernels::native_expert_gateless(layout, g.clamp);
        if (by != layout.bytes || off != next || off > p.experts_range.bytes ||
            (!v8 && by > (p.experts_range.bytes - off) / g.n_expert)) {
            err = "experts.layout: bad size or offset at layer " + std::to_string(l);
            return false;
        }
        next += by * g.n_expert;
        p.experts[(size_t) l] = {gu, dt, off, by, layout, {}, {}, {}, {}, {}};
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < n_layers; ++l)
        if (!seen[(size_t) l] || (v8 && (int) p.experts[(size_t) l].layouts.size() != g.n_expert)) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
    if (next != p.experts_range.bytes) {
        err = "experts.layout does not cover the experts section";
        return false;
    }
    return true;
}

bool open_trunk(const std::string& path, int index, Pack& p, int& n, std::string& err) {
    core::ModelFile f;
    if (!f.open(path, err) || !f.load_meta(err)) return false;
    const Json& meta = f.meta();
    const Json *arch = meta.get("arch"), *tj = meta.get("tensors");
    const core::ModelFile::Section* sec = f.find("gguf");
    if (!arch || !arch->is_string() || arch->s != "mistral5-trunk" || !tj || !tj->is_object() || !sec) {
        err = path + ": not a mistral5 trunk overlay";
        return false;
    }
    // the release both were made from, by its files' fingerprints
    const auto prints = [](const Json& m) {
        std::vector<std::string> v;
        if (const Json* src = m.get("sources"))
            for (const Json& s : src->items)
                if (const Json* h = s.get("fingerprint_sha256_first_last_64mib_and_size"); h && h->is_string()) v.push_back(h->s);
        return v;
    };
    if (const auto mine = prints(meta); mine.empty() || mine != prints(p.file.meta())) {
        err = path + ": made for another release than the pack's";
        return false;
    }
    n = 0;
    for (const auto& [name, t] : tj->members) {
        const auto it = p.tensors.find(name);
        const Json *type = t.get("type_id"), *bytes = t.get("bytes"), *off = t.get("offset"), *sh = t.get("shape");
        std::vector<uint64_t> shape;
        if (sh)
            for (const Json& d : sh->items) shape.push_back(d.u64());
        if (it == p.tensors.end() || name.rfind("blk.", 0) != 0 || !type || !bytes || !off || (int) type->num() != it->second.type ||
            bytes->u64() != it->second.bytes || shape != it->second.shape) {
            err = path + ": " + name + " is not a matrix of the pack's trunk with that type and shape";
            return false;
        }
        if (off->u64() > sec->bytes || it->second.bytes > sec->bytes - off->u64()) {
            err = path + ": " + name + " is outside the file";
            return false;
        }
        it->second.offset = sec->offset + off->u64();
        it->second.trunk = index;
        ++n;
    }
    return true;
}

}  // namespace xolotl::models::mistral5
