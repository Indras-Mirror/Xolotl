// src/models/deepseek41/dspark_load.cpp - the DSpark drafter's GGUF check, weight loading, scratch sizing and teardown.
#include "models/deepseek41/dspark_internal.hpp"

namespace xolotl::models::deepseek41 {
namespace {

// What a DSpark GGUF must be for this build, whatever else the file holds.
std::string gguf_problem(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "dflash") return "not a DSpark GGUF (architecture is not dflash)";
    const auto u = [&](const char* k) -> uint64_t {
        const MetaValue* v = g.get(k);
        return v ? v->u : 0;
    };
    if (u("dflash.block_count") != kStages || u("dflash.embedding_length") != kN || u("dflash.expert_count") != kExperts ||
        u("dflash.expert_used_count") != kUsed || u("dflash.block_size") != kDsparkBlock || !u("dflash.hyper_connection.single_pass"))
        return "the GGUF geometry is not the 3-stage, 128-expert, block-5 DSpark this build runs";
    if (!g.get("dflash.target_layers")) return "no dflash.target_layers";
    if (!g.get("tokenizer.ggml.mask_token_id")) return "no mask token id";
    for (const char* name : {"fc.weight", "blk.0.attn_kv.weight", "blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight", "blk.0.attn_output_a.weight",
                             "blk.0.attn_output_b.weight", "blk.0.ffn_gate_shexp.weight"}) {
        const TensorInfo* t = g.find(name);
        if (!t) return std::string("no tensor ") + name;
        if (!kernels::native_mmvq_supported((int) t->type)) return std::string(name) + " has a type no decode kernel reads";
    }
    return {};
}

}  // namespace

bool dspark_file_is_trimmed(const GgufFile& g) {
    for (int l = 0; l < kStages; ++l) {
        if (g.find("blk." + std::to_string(l) + ".ffn_squeezed_exps")) return true;
        const TensorInfo* t = g.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        if (t && !t->shape.empty() && t->shape.back() < (uint64_t) kExperts) return true;
    }
    return false;
}

uint64_t dspark_feature_bytes(const Pack& pack) {
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return 0;
    try {
        const GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        const MetaValue* t = g.get("dflash.target_layers");
        return t ? (uint64_t) kN * t->items.size() * kDsparkWindow * sizeof(float) : 0;
    } catch (...) {
        return 0;   // the drafter's own load says what is wrong with it
    }
}

DsparkDrafter::Impl::~Impl() {
    core::OnDevice g(device);
    if (stage_st) cudaStreamSynchronize(stage_st);
    if (br_st) cudaStreamSynchronize(br_st);
    if (st) cudaStreamSynchronize(st);
    for (void* p : allocs) cudaFree(p);
    if (owned_vproxy) cudaFree(owned_vproxy);
    if (vhead_ws) cudaFree(vhead_ws);
    if (h_feat) cudaFreeHost(h_feat);
    if (h_pos) cudaFreeHost(h_pos);
    if (ev_staged) cudaEventDestroy(ev_staged);
    if (ev_free) cudaEventDestroy(ev_free);
    if (ev_inject) cudaEventDestroy(ev_inject);
    if (stage_st) cudaStreamDestroy(stage_st);
    if (h_emb) cudaFreeHost(h_emb);
    if (h_meta) cudaFreeHost(h_meta);
    if (h_out) cudaFreeHost(h_out);
    if (h_conf) cudaFreeHost(h_conf);
    if (h_draw_meta) cudaFreeHost(h_draw_meta);
    if (h_q_ids) cudaFreeHost(h_q_ids);
    if (h_q_p) cudaFreeHost(h_q_p);
    if (h_emb_b) cudaFreeHost(h_emb_b);
    if (h_meta_b) cudaFreeHost(h_meta_b);
    if (h_out_b) cudaFreeHost(h_out_b);
    if (h_conf_b) cudaFreeHost(h_conf_b);
    if (h_draw_b) cudaFreeHost(h_draw_b);
    if (h_q_ids_b) cudaFreeHost(h_q_ids_b);
    if (h_q_p_b) cudaFreeHost(h_q_p_b);
    if (ev0) cudaEventDestroy(ev0);
    if (ev_body) cudaEventDestroy(ev_body);
    if (ev1) cudaEventDestroy(ev1);
    for (cudaEvent_t e : ev_br)
        if (e) cudaEventDestroy(e);
    if (g_body) cudaGraphExecDestroy(g_body);
    for (cudaGraphExec_t e : g_head)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t e : g_head_draw)
        if (e) cudaGraphExecDestroy(e);
    for (int s = 0; s <= kDsparkMaxBatchSlots; ++s) {
        for (cudaGraphExec_t e : g_body_b[s])
            if (e) cudaGraphExecDestroy(e);
        for (cudaGraphExec_t e : g_head_b[s])
            if (e) cudaGraphExecDestroy(e);
        for (cudaGraphExec_t e : g_head_draw_b[s])
            if (e) cudaGraphExecDestroy(e);
    }
    if (br_st) cudaStreamDestroy(br_st);
    if (st) cudaStreamDestroy(st);
}

bool DsparkDrafter::Impl::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs.push_back(v);
    *p = v;
    return true;
}

bool DsparkDrafter::Impl::upload(const void* src, size_t bytes, void** dst, size_t pad) {
    if (bytes == 0 || !alloc(dst, bytes + pad)) return false;
    return xolotl::core::device_copy(*dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool DsparkDrafter::Impl::load(const core::FileRange& section, const std::string& ranking, int keep, std::string& err) {
    size_t free0 = 0, free1 = 0, total_b = 0;
    xolotl::core::gpu_mem_info(&free0, &total_b);
    const bool ok = read(section, ranking, keep, err);
    xolotl::core::gpu_mem_info(&free1, &total_b);
    bytes_taken = free0 > free1 ? (uint64_t) (free0 - free1) : 0;
    return ok;
}

// The experts each stage keeps: the ranking's most routed, every one without a ranking that reads.
std::vector<std::vector<int>> DsparkDrafter::Impl::kept_experts(const std::string& ranking, int asked) {
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    uint64_t bytes = 0;
    std::string why;
    if (asked > 0 && asked < kExperts) {
        if (ranking.empty() || !platform::file_size(ranking, bytes) || bytes == 0) why = "no ranking at " + ranking;
        else core::read_expert_profile(core::FileRange{ranking, 0, bytes}, kStages, kExperts, ranked, slots, why);
    }
    const int keep = why.empty() && asked > 0 && asked < kExperts ? asked : kExperts;
    kept_note = std::to_string(keep) + " of " + std::to_string(kExperts) + " experts per stage" + (why.empty() ? "" : " (" + why + ")");
    return dspark_kept_experts(ranked, kStages, kExperts, keep);
}

bool DsparkDrafter::Impl::read(const core::FileRange& section, const std::string& ranking, int keep_asked, std::string& err) {
    std::unique_ptr<GgufFile> g;
    try {
        g = std::make_unique<GgufFile>(section.path, section.offset, section.bytes);
    } catch (const std::exception& e) {
        err = std::string("dspark: ") + e.what();
        return false;
    }
    if (const std::string why = gguf_problem(*g); !why.empty()) {
        err = "dspark: " + why;
        return false;
    }
    // the weights are read in the start's one pass: each upload is an allocation and a queued read of its file range
    core::LoadPlan* reads = main.planning();
    if (reads == nullptr) {
        err = "dspark: the drafter loads only while the model starts";
        return false;
    }
    const int file = reads->file(section.path);
    int dev = 0;
    cudaGetDevice(&dev);
    const auto queue = [&](uint64_t at, size_t bytes, void* dst) {   // file bytes `at` of the section's data to `dst`
        core::LoadItem it;
        it.file = file;
        it.off = section.offset + g->data_start() + at;
        it.bytes = bytes;
        it.dev = dst;
        it.device = dev;
        reads->add(it);
    };
    const auto upload_t = [&](const TensorInfo& t, size_t bytes, void** dst, size_t pad = 0) {
        if (bytes == 0 || !alloc(dst, bytes + pad)) return false;
        queue(t.offset, bytes, *dst);
        return true;
    };
    for (const MetaValue& v : g->get("dflash.target_layers")->items) target_layers.push_back((int) v.u);
    mask_id = (int32_t) g->get("tokenizer.ggml.mask_token_id")->u;

    auto find = [&](const std::string& n) -> const TensorInfo* {
        const TensorInfo* t = g->find(n);
        if (!t) err = "dspark: missing tensor " + n;
        return t;
    };
    // the shared reader has no MXFP4 geometry: 32 elements in 17 bytes
    auto bytes_of = [&](const TensorInfo& t) {
        return t.type == kMxfp4 ? (size_t) (t.elements() / kMxfp4BlockElems) * kMxfp4BlockBytes : (size_t) tensor_payload_bytes(t);
    };
    auto wt = [&](const std::string& n, W& w) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        w.type = (int) t->type;
        return upload_t(*t, bytes_of(*t), &w.p, t->type == kMxfp4 ? kMxfp4Pad : 0);
    };
    auto ft = [&](const std::string& n, float*& p, size_t expect) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->type != 0 || t->elements() != expect) {
            err = "dspark: " + n + " is not the expected fp32 tensor";
            return false;
        }
        return upload_t(*t, bytes_of(*t), (void**) &p);
    };
    // a stage's kept experts, and their router rows and biases, in ascending order; a file that holds fewer than all of them (a
    // trained drafter: tools/draft_train) has made the choice, stage by stage
    std::vector<std::vector<int>> keep;
    if (dspark_file_is_trimmed(*g)) {
        kept_note.clear();
        for (int l = 0; l < kStages; ++l) {
            const TensorInfo* t = g->find("blk." + std::to_string(l) + ".ffn_squeezed_exps");
            if (!t) t = find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            if (!t) return false;
            const int n = (int) t->shape.back();
            if (n < kUsed || n > kExperts) {
                err = "dspark: " + t->name + " holds " + std::to_string(n) + " experts";
                return false;
            }
            std::vector<int> all((size_t) n);
            for (int e = 0; e < n; ++e) all[(size_t) e] = e;
            keep.push_back(std::move(all));
            kept_note += (l ? " / " : "") + std::to_string(n);
        }
        kept_note += " experts per stage, the file's own choice";
    } else {
        keep = kept_experts(ranking, keep_asked);
    }
    auto experts_of = [&](const std::string& n, W& w, const std::vector<int>& k) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        w.type = (int) t->type;
        const size_t one = bytes_of(*t) / (size_t) t->shape.back();
        if (k.back() >= (int) t->shape.back()) {
            err = "dspark: " + n + " holds too few experts";
            return false;
        }
        if (k.empty() || !alloc(&w.p, one * k.size() + kMxfp4Pad)) return false;
        for (size_t i = 0; i < k.size(); ++i) queue(t->offset + (uint64_t) k[i] * one, one, (uint8_t*) w.p + i * one);
        return true;
    };
    // a stage's experts as EXL3 blobs (tools/draft_train/squeeze.py), bytes [n_exp][blob]
    bool any_squeezed = false;
    auto squeezed_of = [&](const std::string& n, Stage& s) {
        const TensorInfo* t = g->find(n);
        if (!t) return false;
        const MetaValue* half_bits = g->get("dflash.squeezed_half_bits");
        s.squeezed.type = kernels::cpu::kExl3TypeBase + (half_bits ? (int) half_bits->u : 0);
        if (!half_bits || !kernels::exl3_expert_supported(s.squeezed.type, s.squeezed.type, kN, kFF)) {
            err = "dspark: " + n + " has a bitrate no kernel reads";
            return false;
        }
        s.squeezed_bytes = kernels::exl3_expert_layout(s.squeezed.type, s.squeezed.type, kN, kFF).bytes;
        const size_t all = s.squeezed_bytes * (size_t) s.n_exp;
        if (t->type != 24 || t->elements() != all) {
            err = "dspark: " + n + " is not " + std::to_string(s.n_exp) + " experts of " + std::to_string(s.squeezed_bytes) + " bytes";
            return false;
        }
        if (!alloc(&s.squeezed.p, all)) return false;
        queue(t->offset, all, s.squeezed.p);
        return any_squeezed = true;
    };
    auto rows_of = [&](const std::string& n, float*& p, size_t row_floats, const std::vector<int>& k) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->type != 0 || t->elements() % row_floats || t->elements() / row_floats <= (uint64_t) k.back()) {
            err = "dspark: " + n + " is not the expected fp32 tensor";
            return false;
        }
        const size_t row = row_floats * 4;
        if (k.empty() || !alloc((void**) &p, row * k.size())) return false;
        for (size_t i = 0; i < k.size(); ++i) queue(t->offset + (uint64_t) k[i] * row, row, (uint8_t*) p + i * row);
        return true;
    };
    for (int l = 0; l < kStages; ++l) {
        Stage& s = stage[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const std::vector<int>& kp = keep[(size_t) l];
        s.n_exp = (int) kp.size();
        bool ok = wt(b + "attn_q_a.weight", s.wq_a) && wt(b + "attn_q_b.weight", s.wq_b) &&
                  wt(b + "attn_kv.weight", s.wkv) && wt(b + "attn_output_a.weight", s.wo_a) &&
                  wt(b + "attn_output_b.weight", s.wo_b) && wt(b + "ffn_gate_shexp.weight", s.sh_gate) &&
                  wt(b + "ffn_up_shexp.weight", s.sh_up) && wt(b + "ffn_down_shexp.weight", s.sh_down) &&
                  (squeezed_of(b + "ffn_squeezed_exps", s) ||
                   (err.empty() && experts_of(b + "ffn_gate_exps.weight", s.gate_exps, kp) && experts_of(b + "ffn_up_exps.weight", s.up_exps, kp) &&
                    experts_of(b + "ffn_down_exps.weight", s.down_exps, kp)));
        ok = ok && ft(b + "attn_q_a_norm.weight", s.q_norm, 1280) && ft(b + "attn_kv_a_norm.weight", s.kv_norm, 512) &&
             ft(b + "attn_sinks.weight", s.sinks, 64) && ft(b + "attn_norm.weight", s.attn_norm, kN) &&
             ft(b + "ffn_norm.weight", s.ffn_norm, kN) && ft(b + "hc_attn_fn.weight", s.hc_attn_fn, 20480 * 24) &&
             ft(b + "hc_attn_scale.weight", s.hc_attn_scale, 3) && ft(b + "hc_attn_base.weight", s.hc_attn_base, 24) &&
             ft(b + "hc_ffn_fn.weight", s.hc_ffn_fn, 20480 * 24) && ft(b + "hc_ffn_scale.weight", s.hc_ffn_scale, 3) &&
             ft(b + "hc_ffn_base.weight", s.hc_ffn_base, 24) && rows_of(b + "ffn_gate_inp.weight", s.router, (size_t) kN, kp) &&
             rows_of(b + "exp_probs_b.bias", s.router_bias, 1, kp);
        if (!ok) {
            if (err.empty()) err = "dspark: cannot upload stage " + std::to_string(l);
            return false;
        }
        if (!s.squeezed.p && (s.gate_exps.type != kMxfp4 || s.up_exps.type != kMxfp4 || s.down_exps.type != kMxfp4)) {
            err = "dspark: the routed experts are not MXFP4";
            return false;
        }
        if (!buf(s.ring, (size_t) kWindowSlots * kLatent)) {
            err = "dspark: out of device memory";
            return false;
        }
    }
    if (!wt("fc.weight", fc) || !ft("enc.output_norm.weight", enc_norm, kN) || !ft("output_norm.weight", out_norm, kN) ||
        !ft("conf_proj.weight", conf_w, kN + kMarkovR)) {
        if (err.empty()) err = "dspark: cannot upload the heads";
        return false;
    }
    const TensorInfo *t1 = find("markov_w1.weight"), *t2 = find("markov_w2.weight");
    if (!t1 || !t2) return false;
    if (t1->type != 30 || t2->type != 30 || t1->shape[0] != kMarkovR) {
        err = "dspark: the Markov tables are not bf16 rank-256";
        return false;
    }
    if (!upload_t(*t1, bytes_of(*t1), (void**) &w1) || !upload_t(*t2, bytes_of(*t2), (void**) &w2)) {
        err = "dspark: out of device memory (Markov tables)";
        return false;
    }

    // the main model's output matrix (the drafter has none of its own): read in place on the card that runs the
    // head, else copied from that card
    const DevTensor* h = main.tensor("output.weight");
    if (!h) {
        err = "dspark: the main model has no output matrix";
        return false;
    }
    const int head_dev = main.card_device(main.head_card());
    head.type = h->type;
    if (device == head_dev) {
        head.p = h->ptr;
        head_on_main = true;
    } else {
        if (!alloc(&head.p, h->bytes)) {
            err = "dspark: out of device memory (output matrix)";
            return false;
        }
        core::LoadItem it;   // copied from the head card once the pass has placed it there
        it.from = (const uint8_t*) h->ptr;
        it.from_device = head_dev;
        it.bytes = h->bytes;
        it.dev = head.p;
        it.device = dev;
        it.count = 0;
        reads->add(it);
    }
    mask_emb.resize(kN);
    if (!main.embedding_row(mask_id, mask_emb.data(), err)) return false;

    // scratch
    const size_t V = (size_t) main.geo().n_vocab;
    float tab[kRopePairs];
    rope_freq_table(RopeParams{}, tab);
    if (!upload(tab, sizeof(tab), (void**) &freq)) return false;
    rope = rope_table_window();
    for (std::vector<int64_t>& rp : ring_pos) rp.assign((size_t) kWindowSlots, -1);
    if (ring_pos.size() > 1 && !buf(store, ring_pos.size() * kStages * (size_t) kWindowSlots * kLatent)) {
        err = "dspark: out of device memory (window stores)";
        return false;
    }
    const int cap_rows = batch_cap * kT;
    const size_t Tn = (size_t) cap_rows * kN;
    const size_t ff = (size_t) kN * target_layers.size();
    const size_t Rows = std::max<size_t>((size_t) cap_rows, kInjectRows);
    bool ok = buf(x, 4 * Tn) && buf(x2, 4 * Tn) && buf(cur, Tn) && buf(normed, Tn) && buf(attn_o, Tn) &&
              buf(ffn_sum, Tn) && buf(sh_out, Tn) && buf(coef_a, (size_t) cap_rows * kHcCoef) &&
              buf(coef_f[0], (size_t) cap_rows * kHcCoef) && buf(coef_f[1], (size_t) cap_rows * kHcCoef) &&
              buf(hc_ws, hc_mixes_workspace_floats(cap_rows)) && buf(rlogits, (size_t) cap_rows * kExperts) &&
              buf(rw, (size_t) cap_rows * kUsed) && buf(kvraw, Rows * kLatent) &&
              buf(blockkv, (size_t) cap_rows * kLatent) && buf(qr, (size_t) cap_rows * kAttnQRank) &&
              buf(q, (size_t) cap_rows * kAttnHeads * kAttnHeadDim) &&
              buf(attn, (size_t) cap_rows * kAttnHeads * kAttnHeadDim) &&
              buf(oa, attn_out_scratch_floats(cap_rows)) &&
              buf(mws, sparse_mqa_workspace_floats(mws_rows, kT) + 64) &&
              buf(sh_g, (size_t) cap_rows * kFF) && buf(sh_u, (size_t) cap_rows * kFF) &&
              buf(sh_h, (size_t) cap_rows * kFF) && buf(moe_d, (size_t) cap_rows * kUsed * kN) &&
              buf(logits, (size_t) cap_rows * V) && buf(col, (size_t) batch_cap * V) &&
              buf(w1p, (size_t) cap_rows * kMarkovR) && buf(dconf, (size_t) cap_rows) && buf(hcout, Tn) &&
              buf(feat, kInjectRows * ff) && buf(mainx, kInjectRows * (size_t) kN) &&
              buf(mainxn, kInjectRows * (size_t) kN);
    const size_t xq_bytes = std::max<size_t>({kernels::native_q8_1_bytes((int) ff, kInjectRows),
                                               kernels::native_q8_1_bytes(kN, std::max(cap_rows, 8)),
                                               attn_out_scratch_bytes(cap_rows), 1 << 16});
    ok = ok && alloc(&xq, xq_bytes) && alloc(&xq2, std::max<size_t>(q_path_scratch_bytes(cap_rows), 1 << 16)) &&
         alloc(&sh_q1, kernels::native_q8_1_bytes(kN, cap_rows)) &&
         alloc(&sh_q2, kernels::native_q8_1_bytes(kFF, cap_rows)) &&
         alloc(&moe_hq, kernels::native_q8_1_bytes(cap_rows * kUsed * kFF, 1)) &&
         alloc(&am_ws, argmax_workspace_bytes()) &&
         alloc(&sample_ws, (size_t) batch_cap * dspark_sample_workspace_bytes()) &&
         buf(d_draw_meta, (size_t) batch_cap) && buf(d_q_ids, (size_t) cap_rows * kDsparkQMax) &&
         buf(d_q_p, (size_t) cap_rows * kDsparkQMax) && buf(ids, (size_t) cap_rows * kUsed) &&
         buf(dmeta, kMetaInts) && buf(dpos1, kInjectRows) && buf(x_mask, (size_t) 4 * (kT - 1) * kN) &&
         buf(staged, (size_t) kStages * kInjectRows * kLatent) && buf(s_pos, kInjectRows);
    if (any_squeezed) {
        const size_t pairs = (size_t) cap_rows * kUsed;
        ok = ok && buf(sq_ptr, pairs) && buf(sq_start, pairs + 1) && buf(sq_dst, pairs) && buf(sq_tok, pairs) && buf(sq_n, 1) &&
             alloc(&sq_ws, kernels::exl3_expert_scratch_bytes((int64_t) pairs, kN, kFF));
    }
    if (batch_cap > 1) {
        ok = ok && alloc(&am_ws_batch, dspark_argmax_batch_workspace_bytes(batch_cap)) &&
             buf(dmeta_b, (size_t) batch_cap * kMetaUpload) && buf(dpos_b, (size_t) cap_rows) &&
             buf(dsel_b, (size_t) cap_rows * kT) && buf(dlive_b, (size_t) batch_cap) &&
             buf(dtok_b, (size_t) batch_cap * (kT + 1));
    }
    if (!ok) {
        err = "dspark: out of device memory (scratch)";
        return false;
    }
    dpos = dmeta;
    dstart = dmeta + kT;
    dn = dmeta + 2 * kT;
    dlim = dmeta + 3 * kT;
    dsel = dmeta + 4 * kT;
    dlive = dmeta + 4 * kT + kT * kT;
    dtok = dlive + 1;
    {
        std::vector<float> rows((size_t) 4 * (kT - 1) * kN);
        for (size_t r = 0; r < (size_t) 4 * (kT - 1); ++r) std::memcpy(rows.data() + r * kN, mask_emb.data(), (size_t) kN * 4);
        if (xolotl::core::device_copy(x_mask, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dspark: cannot upload the mask rows";
            return false;
        }
    }
    if (cudaHostAlloc((void**) &h_feat, (size_t) kInjectRows * ff * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pos, kInjectRows * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_emb, (size_t) kN * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &h_meta, 64 * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &h_emb_dev, h_emb, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &h_meta_dev, h_meta, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf, 8 * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_draw_meta, sizeof(DsparkDrawMeta), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_q_ids, (size_t) kT * kDsparkQMax * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h_q_p, (size_t) kT * kDsparkQMax * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        err = "dspark: cannot allocate pinned staging";
        return false;
    }
    if (batch_cap > 1) {
        if (cudaHostAlloc((void**) &h_emb_b, (size_t) batch_cap * kN * sizeof(float),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_meta_b, (size_t) batch_cap * kMetaUpload * sizeof(int32_t),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_emb_b_dev, h_emb_b, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h_meta_b_dev, h_meta_b, 0) != cudaSuccess ||
            cudaHostAlloc((void**) &h_out_b, (size_t) batch_cap * (kT + 1) * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_conf_b, (size_t) cap_rows * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_draw_b, (size_t) batch_cap * sizeof(DsparkDrawMeta),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_ids_b, (size_t) cap_rows * kDsparkQMax * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_q_p_b, (size_t) cap_rows * kDsparkQMax * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dspark: cannot allocate batched pinned staging";
            return false;
        }
    }
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreate(&st) != cudaSuccess ||
        cudaStreamCreateWithFlags(&br_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev_body) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_br[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_br[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithPriority(&stage_st, cudaStreamNonBlocking, least) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_staged, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_free, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_inject, cudaEventDisableTiming) != cudaSuccess) {
        err = "dspark: cannot create a stream";
        return false;
    }
    return true;
}

// The canonical ring pointer for window `w` at stage `l`: `stage[l].ring` when `w` is live, else `w`'s slice in `store`.
uint16_t* DsparkDrafter::Impl::ring_of(int w, int l) {
    if (w == live) return stage[l].ring;
    const size_t ring = (size_t) kWindowSlots * kLatent;
    return store + ((size_t) w * kStages + l) * ring;
}

// The stages' rings hold window `w`'s rows: the live window's go to its store, `w`'s come back from its own.
void DsparkDrafter::Impl::bind(int w) {
    if (w == live) return;
    const size_t ring = (size_t) kWindowSlots * kLatent;
    for (int l = 0; l < kStages; ++l) {
        cudaMemcpyAsync(store + ((size_t) live * kStages + l) * ring, stage[l].ring, ring * 2, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(stage[l].ring, store + ((size_t) w * kStages + l) * ring, ring * 2, cudaMemcpyDeviceToDevice, st);
    }
    live = w;
}

// Window latents of n <= kInjectRows positions from their target features `f` (device) and positions `pos`
// (device): stage l's row of position p goes to rows[l] at slot p % slots.
void DsparkDrafter::Impl::project(const float* f, const int32_t* pos, int n, uint16_t* const* rows, int slots, cudaStream_t s) {
    const size_t ff = (size_t) kN * target_layers.size();
    kernels::native_quantize_q8_1(f, xq, (int) ff, n, s);
    kernels::native_mmvq(fc.type, fc.p, xq, mainx, (int) ff, kN, n, s);
    rms_norm_rows(mainx, enc_norm, n, kN, kEps, mainxn, s);
    kernels::native_quantize_q8_1(mainxn, xq, kN, n, s);
    for (int l = 0; l < kStages; ++l) {
        kernels::native_mmvq(stage[l].wkv.type, stage[l].wkv.p, xq, kvraw, kN, kLatent, n, s);
        dspark_kv_rope(kvraw, stage[l].kv_norm, pos, n, kEps, freq, nullptr, rows[l], slots, s);
    }
}

// Window latents of n <= kInjectRows positions from the staged host features into window `w`'s rings.
void DsparkDrafter::Impl::inject_staged(int w, int n) {
    const size_t ff = (size_t) kN * target_layers.size();
    cudaMemcpyAsync(feat, h_feat, (size_t) n * ff * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dpos1, h_pos, (size_t) n * 4, cudaMemcpyHostToDevice, st);
    uint16_t* const rings[kStages] = {ring_of(w, 0), ring_of(w, 1), ring_of(w, 2)};
    project(feat, dpos1, n, rings, kWindowSlots, st);
}

void DsparkDrafter::Impl::after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
    cudaEventRecord(ev, from);
    cudaStreamWaitEvent(to, ev, 0);
}

}  // namespace xolotl::models::deepseek41
