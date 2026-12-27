// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "models/museglimmer/model.hpp"

#include "xolotl/model/pack_json.hpp"

namespace xolotl::models::museglimmer {
namespace {

using core::Json;
using namespace xolotl::model::pack_json;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "museglimmer") {
        err = path + ": not a museglimmer pack";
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
        const Json* j = kv->get("museglimmer." + s);
        if (!j && missing.empty()) missing = "museglimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    if (const Json* native = kv->get("museglimmer.native_gguf")) g.native = native->b;
    if (const Json* exl3 = kv->get("museglimmer.exl3")) g.exl3 = g.native && exl3->b;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.q_scale = (float) num("attention.q_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    g.image_token = (int) num("image_token_id");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = path + ": meta.gguf_kv's museglimmer geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads || g.n_head / g.n_kv > kMaxGroup ||
        (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run (heads of 128, at most " +
              std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
        return false;
    }
    if (g.native && (g.n_layers != 52 || g.n_embd != 6656 || g.n_ff != 19968 || g.n_vocab != 202048 ||
                     g.n_head != 32 || g.n_kv != 2 || g.window != 2048)) {
        err = path + ": expected Glimmer 1.5 30B GGUF geometry";
        return false;
    }
    if (kv->get("museglimmer.dflash.block_count")) {   // the drafter (tools/convert/checkpoint_museglimmer_drafter.py)
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count");
        d.block = (int) num("dflash.block_size");
        d.mask_id = (int) num("dflash.mask_token_id");
        d.targets = ints(k("dflash.target_layers"));
        d.conv_kernel = (int) num("dflash.conv_kernel");
        d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank");
        d.top_k = (int) num("dflash.selector_top_k");
        d.window = (int) num("dflash.sliding_window");
        d.n_head = (int) num("dflash.attention.head_count");
        d.n_kv = (int) num("dflash.attention.head_count_kv");
        d.hd = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length");
        d.rope_base = (float) num("dflash.rope.freq_base");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon");
        if (!missing.empty()) {
            err = path + ": meta.gguf_kv lacks " + missing;
            return false;
        }
        bool targets_ok = (int) d.targets.size() == kTaps;
        for (int j = 0; targets_ok && j < kTaps; ++j) targets_ok = d.targets[(size_t) j] == kTapLayers[j];
        if (g.native && (d.layers != 5 || d.n_head != 32 || d.n_kv != 8 || d.n_ff != g.n_ff || d.rank != 256 ||
                         d.conv_group != 16 || d.window != 2048)) {
            err = path + ": expected Glimmer 1.5 DFlash GGUF geometry";
            return false;
        }
        if (d.layers < 1 || d.block < 2 || d.block > kRows || d.mask_id < 0 || d.mask_id >= g.n_vocab || !targets_ok ||
            d.conv_kernel != 2 || d.conv_group < 1 || g.n_embd % d.conv_group || d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv ||
            d.rank % 32 || d.rank < 32 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f) {
            err = path + ": a Muse Glimmer drafter this engine does not run (target layers 1, 13, 25, 37, 49, heads of 128, two-tap "
                  "convolutions, blocks of at most " + std::to_string(kRows) + " rows)";
            return false;
        }
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        const Json* off = t.get("offset");
        if (!off || !off->is_number() || off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
            err = path + ": tensor outside its section: " + name;
            return false;
        }
        r.offset = sec->offset + off->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace xolotl::models::museglimmer
