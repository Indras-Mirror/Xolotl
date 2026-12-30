// src/models/qwen35/loaded.cpp - the Qwen3.5 loader's members: planning, loading, card splits and the sessions it makes.
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/sizing.hpp"
#include "xolotl/core/alloc_granule.hpp"
#include "xolotl/core/cuda_cc.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/model/memory_plan.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/core/start_refusal.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/core/vmm.hpp"

#include <algorithm>

namespace xolotl::models::qwen35 {

// --vram-reserve-mib on this model: given as it is, none when unset (program/flag_rules.hpp)
program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kQwen35Reserve.mib, 0);
}

// the pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata)
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("qwen35.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 ||
        d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 ||
        d.window <= 0) {
        err = "qwen35: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}


// The device bytes a weight takes: its payload in its card's weight block, 256-byte aligned (load_weights carves every
// tensor from one allocation per card, so the planner counts exactly what the load takes).
uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

// Whether the load places tensor `name` on a card: the layers [lo, hi), and with lo == 0 the head and the drafter in use.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")) ||
                       (o.drafter == dense::Drafter::Mtp && name.starts_with("mtp.")));
}

// The dense stack's options for a run of these flags (the drafter the pack carries, when drafting).
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision, const std::string& kv,
                           int64_t kv_resident, bool prefer_mtp) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    const bool has_mtp = has("mtp.fc.weight");
    const bool block = draft && !(prefer_mtp && has_mtp) && has("dflash.fc.0.weight"), mtp = draft && !block && has_mtp;
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : mtp ? dense::Drafter::Mtp : dense::Drafter::None;
    o.vision = vision;
    o.kv_int8 = kv == "int8" || kv == "nvfp4";
    o.kv_fp4 = kv == "nvfp4";
    o.kv_k8v5 = kv == "k8v5";
    o.kv_resident = kv_resident;
    o.arch = is_moe(gg) ? "qwen35moe" : "qwen35";
    return o;
}

// The pack's weight bytes of each layer (its blk.N tensors), the one figure the split's plan and the server's weight map share.
std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers) {
    std::vector<uint64_t> layer((size_t) n_layers, 0);
    for (const TensorInfo& t : gg.tensors()) {
        if (!t.name.starts_with("blk.")) continue;
        const int il = std::atoi(t.name.c_str() + 4);
        if (il >= 0 && il < n_layers) layer[(size_t) il] += weight_bytes(t);
    }
    return layer;
}

// What a split keeps free on card `card`: a margin on every card, and the reserve beside it on the main card.
uint64_t split_keep(size_t card, int reserve_mib) { return ((card == 0 ? (uint64_t) std::max(reserve_mib, 0) : 0) + 512) << 20; }

// What a split divides (dense::split_spec) from the pack's bytes per layer, with each card's room: its free memory
// (`free`, per card), less the reserve on the main card and a margin on every card.
model::SplitSpec plan_pack(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                           const std::vector<uint64_t>& free, int reserve_mib) {
    const std::vector<uint64_t> layer = layer_weights(gg, g.n_layers);
    uint64_t main_weights = 0;
    for (const TensorInfo& t : gg.tensors())
        if (!t.name.starts_with("blk.") && on_card(t.name, o, 0, 0)) main_weights += weight_bytes(t);
    model::SplitSpec s = dense::split_spec(g, o, bd, layer, main_weights, (int) free.size());
    for (size_t i = 0; i < free.size(); ++i) {
        const uint64_t keep = split_keep(i, reserve_mib);
        s.room.push_back(free[i] > keep ? free[i] - keep : 0);
    }
    return s;
}

// The rope scaling of the run (rope_flags.hpp): the model's own base and trained context, the pack's keys, the flags; and the
// longest context it reaches, the trained one or as far as the scaling stretches it.
bool run_rope(const GgufFile& gg, dense::Geometry& g, const model::RopeFlags& rope, int64_t max_context, int64_t& longest,
              std::string& err) {
    g.rope.scaling.freq_base = g.rope.theta;
    g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 262144);
    if (!model::resolve_rope_scaling(rope, model::rope_keys(gg, is_moe(gg) ? "qwen35moe" : "qwen35"), max_context, "xolotl qwen35",
                                     g.rope.scaling, err)) {
        err = "qwen35: " + err;
        return false;
    }
    g.rope.theta = (float) g.rope.scaling.freq_base;
    longest = g.rope.scaling.type == kernels::RopeScalingType::None ? g.context_length
                                                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
    return true;
}


Loaded::~Loaded() {
    model_.reset();
    for (auto& [dev, b] : blocks_) {
        const core::OnDevice on(dev);
        cudaFree(b.base);
    }
    if (embd_) cudaFreeHost(embd_);
    if (embd_dev_) {
        const core::OnDevice on(embd_dev_id_);
        cudaFree(embd_dev_);
    }
    if (experts_dev_) cudaFree(experts_dev_);
    if (helper_dev_) cudaFree(helper_dev_);
}

std::string Loaded::gpu_report(int card) const {
    if (card < 0) return {};
    if (split_at_ > 0) return split_report((size_t) card);
    if (moe_) return card == 0 ? "every layer and its cells" : std::to_string(helper_n_) + " experts (" + model::gib(helper_bytes_) + ")";
    if (card == 0) return peer_main();
    return peer_report((size_t) card);
}

// The weights and the model are planned, the sessions made in attach(): the prompt split times its cards on the landed
// weights before them, as it is measured.
model::Result Loaded::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (req.paths.empty()) return {model::Status::Error, "qwen35: no model path"};
    program::log_vram_reserve("xolotl qwen35", vram_reserve(req));
    if (!plan_load(req, reads, err)) return {model::Status::Error, err};
    return {};
}

model::Result Loaded::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
    if (stage_.device >= 0) {
        std::string err;
        if (!dense::warm_prompt_split(*model_, err)) return {model::Status::Error, err};
        core::log_prompt_split("xolotl qwen35", {stage_});
    }
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        std::string err;
        // with the KV pool a slot costs nothing idle: slots past the first are made while the pool still holds one
        // conversation of the whole context (running slots are admitted by its pages)
        if (i > 0 && !dense::room_for_session(*model_, reserve)) {
            xolotl::log::info("xolotl qwen35", "%d slots of %d: the next would leave the KV pool short of one conversation "
                              "of the whole context", i, req.sessions);
            break;
        }
        std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err, i > 0 && i + 1 == req.sessions);
        if (!s) return {model::Status::Error, err};
        sessions.push_back(std::move(s));
    }
    if (std::string err; !sessions.empty() && !dense::size_kv_pool(*model_, reserve, err))
        return {model::Status::Error, err};
    return {};
}

bool Loaded::plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const std::string& path = req.paths.front();
    const GgufFile gg(path);
    desc_ = describe_meta(gg);
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) return false;
    if (req.spec > 16 && g.n_embd != 5120) {
        err = "qwen35: verification windows past 16 rows require embedding width 5120";
        return false;
    }
    int64_t longest = 0;
    if (!run_rope(gg, g, req.rope, req.max_context, longest, err)) return false;
    if (longest > 0 && req.max_context > longest) {
        err = "qwen35: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
              std::to_string((long long) longest) +
              (g.rope.scaling.type == kernels::RopeScalingType::None ? " (--rope-scaling yarn --rope-scale F extends it)"
                                                                     : " with this rope scaling");
        return false;
    }
    for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
    moe_ = is_moe(gg);
    if (!req.ablate_file.empty()) {   // before the dense stack is made: it puts the directions on each card it runs on
        kernels::AblFile af;
        if (!kernels::read_abl(req.ablate_file, g.n_layers, g.n_embd, af, err) || !kernels::abl_bank_set(af, err)) {
            err = "qwen35: " + err;
            return false;
        }
        xolotl::log::info("xolotl qwen35", "ablation: %s", af.summary.c_str());
    }
    dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.vision, req.kv, req.kv_resident,
                                   req.diag_mtp_drafter);
    o.keep_hidden = req.keep_hidden;
    o.last_context = req.last_context;
    o.sheet_marks = req.sheet_marks;
    // with every cell on the main card (one card, or a peer that only reads prompts' last layers), the sessions' cells
    // come from a pool (dense::Options::kv_pool); a layer split's later layers keep their cells on the cards that hold them.
    // There, and with --kv-resident, every slot holds its whole context from start: --kv-pool full|N is met already
    o.kv_pool = req.gpus.mode != program::GpuMode::Split && o.kv_resident == 0;
    o.kv_floor = o.kv_pool ? req.kv_floor : 0;
    if (!o.kv_pool && req.kv_floor != 0)
        xolotl::log::info("xolotl qwen35", "--kv-pool %s: with %s every slot's cells for the whole --max-context are allocated at start and "
                          "held, so the floor is held already", core::kv_floor_text(req.kv_floor).c_str(),
                          req.gpus.mode == program::GpuMode::Split ? "a layer split" : "--kv-resident");
    const bool want_block = o.drafter == dense::Drafter::Block, want_mtp = o.drafter == dense::Drafter::Mtp;
    if (moe_ && (want_block || req.gpus.cards.size() > 2 || (req.gpus.cards.size() == 2 && req.gpus.mode != program::GpuMode::Peer))) {
        err = "qwen35moe: one card, or gpu-mode peer with one helper card, and the pack's MTP drafter only";
        return false;
    }
    req_ = &req;
    plan_file_ = plan_.file(path);
    if (moe_ && !plan_experts(path, g, want_mtp, err)) return false;
    dense::BlockDrafter bd_meta;
    if (want_block && !block_meta(gg, bd_meta, g.n_embd, g.n_layers, err)) return false;
    if (want_block) bd_meta.window = (int) std::min<int64_t>(bd_meta.window, req.max_context);
    dense::Weights w;
    const int H = g.n_embd;
    // Allocate the token embedding before plan_cards() so any VRAM fallback (e.g. under WSL2's ~1 GiB pinned
    // budget) is already reflected in card 0's live free VRAM when split/peer room is measured.
    const TensorInfo* te = need(gg, "token_embd.weight", kTypeBf16, (int64_t) H * g.n_vocab, err);
    if (!te) return false;
    const uint64_t embd_bytes = tensor_payload_bytes(*te);
    core::LoadItem embd_it;
    embd_it.file = plan_file_;
    embd_it.off = gg.data_start() + te->offset;
    embd_it.bytes = embd_bytes;
    core::MappedTable embd;
    {
        int main_dev = 0;
        if (!req.gpus.cards.empty()) main_dev = req.gpus.cards[0].device;
        else (void) cudaGetDevice(&main_dev);
        const core::OnDevice on(main_dev);
        auto alloc_embd = [&](uint64_t b) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, b) != cudaSuccess) return nullptr;
            embd_dev_ = p;
            return p;
        };
        if (!core::alloc_mapped_or_vram(embd_bytes, embd_it, "xolotl qwen35", "the token embedding", alloc_embd, embd, err))
            return false;
    }
    embd_ = embd.host;
    embd_dev_id_ = embd.device;
    plan_.add(embd_it);   // (the token embedding is never the prompt stage's)
    w.embd = static_cast<const uint16_t*>(embd.dev);
    if (!moe_ && req.gpus.cards.size() > 1 && !plan_cards(gg, g, o, bd_meta, req, err)) return false;
    if (helper_n_ > 0) o.helper = req.gpus.cards[1].device;
    stage_file_ = stage_plan_.file(path);
    // a layer split's later layers sit on the cards that hold them; two cards stay on the second card alone
    const bool many = bounds_.size() > 2;
    {   // each card's weights in one block
        if (many) {
            const int nc = (int) bounds_.size() - 1;
            for (int c = 0; c < nc; ++c) {
                const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                if (!reserve_block(gg, o, bounds_[(size_t) c], bounds_[(size_t) c + 1], err)) return false;
            }
        } else {
            const int end = split_at_ > 0 ? split_at_ : g.n_layers;
            if (!reserve_block(gg, o, 0, end, err)) return false;
            if (split_at_ > 0) {
                const core::OnDevice on(req.gpus.cards[1].device);
                if (!reserve_block(gg, o, split_at_, g.n_layers, err)) return false;
            }
        }
    }
    // the prompt split's copy of the last layers: its card's block reserved now, its weights read in the start's pass
    if (!moe_ && split_at_ == 0 && req.gpus.cards.size() > 1 && !plan_stage(gg, g, req.gpus, err)) return false;
    w.out_norm = floats(gg, "output_norm.weight", H, err);
    if (!w.out_norm || !linear(gg, "output", g.n_vocab, H, w.head, err)) return false;
    const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
    // a layer split's later layers go to the card that holds them (their own weights there; the other cards' entries empty)
    dense::Weights peer_w;
    std::vector<dense::Weights> chain_w(many ? bounds_.size() - 1 : 0);
    for (int il = 0; il < g.n_layers; ++il) {
        dense::Layer L, P;
        L.kind = P.kind = g.kinds[(size_t) il];
        int owner = 0;
        if (many && il >= bounds_[1]) {
            int c = 1;
            while (c + 1 < (int) bounds_.size() && il >= bounds_[(size_t) c + 1]) ++c;
            owner = c;
            const uint64_t before = dev_bytes_;
            const core::OnDevice on(req.gpus.cards[(size_t) c].device);
            if (!layer(gg, g, il, P, err)) return false;
            peer_bytes_ += dev_bytes_ - before;
            dev_bytes_ = before;
        } else if (split_at_ > 0 && il >= split_at_) {
            const uint64_t before = dev_bytes_;
            const core::OnDevice on(req.gpus.cards[1].device);
            if (!layer(gg, g, il, P, err)) return false;
            peer_bytes_ += dev_bytes_ - before;
            dev_bytes_ = before;
        } else if (!layer(gg, g, il, L, err)) {
            return false;
        }
        w.layers.push_back(L);
        peer_w.layers.push_back(P);
        if (many) {
            const int nc = (int) bounds_.size() - 1;
            for (int c = 1; c < nc; ++c) {
                dense::Layer E;
                E.kind = g.kinds[(size_t) il];
                chain_w[(size_t) c].layers.push_back(c == owner ? P : E);
            }
        }
    }
    dense::Weights stage_w;   // the prompt split's layers on its card (empty entries below them), queued on their own
    if (stage_.device >= 0) {
        const uint64_t before = dev_bytes_;
        const core::OnDevice on(stage_.device);
        queue_to_ = &stage_plan_;
        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L;
            L.kind = g.kinds[(size_t) il];
            if (il >= stage_.lo && !layer(gg, g, il, L, err)) return false;
            stage_w.layers.push_back(L);
        }
        queue_to_ = &plan_;
        dev_bytes_ = before;
    }
    if (want_block && !block_drafter(gg, w.dflash, H, g.n_layers, err)) return false;
    if (want_block) w.dflash.window = (int) std::min<int64_t>(w.dflash.window, req.max_context);
    if (want_mtp) {   // the pack's drafter layer, for --spec
        dense::Mtp& d = w.mtp;
        dense::Layer& L = d.layer;
        L.kind = dense::Mixer::Attention;
        d.norm_e = floats(gg, "mtp.pre_fc_norm_embedding.weight", H, err);
        d.norm_h = floats(gg, "mtp.pre_fc_norm_hidden.weight", H, err);
        d.norm = floats(gg, "mtp.norm.weight", H, err);
        L.attn_norm = floats(gg, "mtp.attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, "mtp.post_attention_norm.weight", H, err);
        L.q_norm = floats(gg, "mtp.attn_q_norm.weight", g.head_dim, err);
        L.k_norm = floats(gg, "mtp.attn_k_norm.weight", g.head_dim, err);
        if (!d.norm_e || !d.norm_h || !d.norm || !L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
            !linear(gg, "mtp.fc", H, 2 * H, d.fc, err) || !linear(gg, "mtp.attn_q", 2 * AQ, H, L.q, err) ||
            !linear(gg, "mtp.attn_k", KV, H, L.k, err) || !linear(gg, "mtp.attn_v", KV, H, L.v, err) ||
            !linear(gg, "mtp.attn_output", H, AQ, L.o, err))
            return false;
        if (moe_ ? !moe_ffn(gg, g, "mtp.", g.n_layers, L, err)
                 : (!linear(gg, "mtp.ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, "mtp.ffn_up", g.n_ff, H, L.up, err) ||
                    !linear(gg, "mtp.ffn_down", H, g.n_ff, L.down, err)))
            return false;
        d.present = true;
    }
    size_t free_b = 0, total_b = 0;
    xolotl::core::gpu_mem_info(&free_b, &total_b);
    xolotl::log::info("xolotl qwen35", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in %s; "
                      "%.2f GiB free", n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embd_bytes / 1073741824.0,
                      embd_ ? "page-locked RAM" : "VRAM", (double) free_b / 1073741824.0);
    if (split_at_ > 0 && !many)
        xolotl::log::info("xolotl qwen35", "layer split: %.2f GiB of layers %d-%d on CUDA%d", (double) peer_bytes_ / 1073741824.0, split_at_,
                          g.n_layers - 1, req.gpus.cards[1].device);
    o.host_embedding_bytes = embd_ ? embd_bytes : 0;
    o.gpu_weight_bytes = dev_bytes_ + peer_bytes_ + (embd_dev_ ? embd_bytes : 0);
    o.layer_end = split_at_;
    o.layer_bytes = layer_weights(gg, g.n_layers);
    if (o.vision) {
        core::ModelFile file;
        core::ModelSources srcs;
        if (!file.open(path, err)) return false;
        core::model_sources(file, srcs);
        o.mmproj = srcs.vision;
    }
    // with the KV pool a session holds no cells and the slots are made as the memory allows (attach): one slot and one
    // conversation of the whole context must fit. A floor (--kv-pool full|N) is checked once the slots are made, in
    // dense::size_kv_pool alone: the count its refusal names is the one a start with it holds
    const bool mtp = o.drafter == dense::Drafter::Mtp;
    const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident, 0, split_at_);
    const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                            (o.kv_pool ? full_s : dense::sessions_bytes(g, o, mtp, 0, split_at_)) +
                            (req.gpus.cards.size() < 2 || moe_ ? 0
                             : split_at_ > 0           ? dense::stage_main_bytes(g, w.dflash)
                                                       : dense::prompt_split_main_bytes(g, w.dflash, o.max_context));
    if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
        xolotl::log::info("xolotl qwen35", "K/V streaming: %lld of %lld cells per attention layer in VRAM, %.2f GiB in page-locked "
                          "RAM per slot", (long long) dense::resident_cells(o.max_context, o.kv_resident), (long long) o.max_context,
                          (double) host_b / 1073741824.0);
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, free_b); !why.empty()) {
        err = xolotl::core::refuse_settings(why);
        return false;
    }
    model_ = dense::make_model(g, w, o, err);
    if (!model_) return false;
    if (many) {
        std::vector<int> devs;
        devs.reserve(req.gpus.cards.size());
        for (const model::GpuCards::Card& c : req.gpus.cards) devs.push_back(c.device);
        if (!dense::attach_split_chain(*model_, devs.data(), bounds_.data(), chain_w.data(), (int) devs.size(), err)) return false;
    } else if (split_at_ > 0 && !dense::attach_split(*model_, req.gpus.cards[1].device, split_at_, peer_w, err)) {
        return false;
    }
    if (stage_.device >= 0 && !plan_stage_memory(stage_w, err)) return false;
    reads.append(plan_);
    if (stage_.device >= 0) reads.append(stage_plan_);
    return true;
}

// Where the layers go with more than one card: split mode cuts them by the shares (SplitHooks); peer mode keeps every
// layer on the main card, refused when they do not fit there, and gives the second card the last layers of a long prompt.
bool Loaded::plan_cards(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                const model::LoadRequest& req, std::string& err) {
    gg_ = &gg;
    geo_ = &g;
    opt_ = &o;
    bd_ = &bd;
    req_ = &req;
    if (o.kv_fp4 || o.kv_k8v5) {   // neither the layer cut nor the stage copies quantized cells between the cards
        err = std::string("gpu-mode ") + (req.gpus.mode == program::GpuMode::Split ? "split" : "peer") + ": --kv " +
              (o.kv_fp4 ? "nvfp4" : "k8v5") +
              " keeps every cell on the main card, and the stage and the layer cut move fp16 and int8 cells; "
              "use one card (gpu 0) or --kv int8";
        return false;
    }
    if (req.gpus.mode == program::GpuMode::Split) return split_open(req.gpus, err);
    const model::SplitSpec s = split_spec(req.gpus);
    uint64_t all = s.fixed[0];
    for (uint64_t b : s.layer) all += b;
    if (all > s.room[0]) {
        err = xolotl::core::refuse_settings("gpu-mode peer: Qwen3.8-27B and its cells need " + model::gib(all) + " on " +
                                            req.gpus.cards[0].label + ", " + model::gib(s.room[0]) +
                                            " free; use gpu-mode split or lower --max-context or --max-running");
        return false;
    }
    if (dense::resident_cells(o.max_context, o.kv_resident) < o.max_context) {   // the stage copies cells between the cards' caches
        err = "gpu-mode peer: " + req.gpus.cards[1].label + " would read nothing: K/V streaming (--kv-resident) keeps part of the cache in RAM";
        return false;
    }
    if (dense::prompt_split_main_bytes(g, dense::BlockDrafter{}, o.max_context) == 0) {
        err = "gpu-mode peer: " + req.gpus.cards[1].label + " would read nothing: a context of " + std::to_string((long long) o.max_context) +
              " holds no prompt that a second card would read; raise --max-context";
        return false;
    }
    return peer_open(req.gpus, err);
}

// ---- gpu-mode split (SplitHooks): the layers cut by the shares, each layer's cells and state on its card
model::SplitSpec Loaded::split_spec(const model::GpuCards& c) const {
    std::vector<uint64_t> free;
    for (const model::GpuCards::Card& card : c.cards) {
        size_t free_b = 0, total = 0;
        const core::OnDevice on(card.device);
        xolotl::core::gpu_mem_info(&free_b, &total);
        free.push_back(free_b);
    }
    return plan_pack(*gg_, *geo_, *opt_, *bd_, free, vram_reserve(*req_).mib);
}

bool Loaded::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    if (devices.size() < 2 || devices[1] == devices[0]) {
        err = "Qwen3.8-27B does not run a layer split with a later part on the main card (--diag-gpu-same)";
        return false;
    }
    for (size_t i = 2; i < devices.size(); ++i)
        if (devices[i] == devices[0]) {
            err = "Qwen3.8-27B does not run a layer split with a later part on the main card (--diag-gpu-same)";
            return false;
        }
    split_at_ = cut.first[1];
    split_need_ = cut.need;
    bounds_.clear();
    if (devices.size() > 2) {
        bounds_.assign(cut.first.begin(), cut.first.end());
        bounds_.push_back(geo_->n_layers);
    }
    std::string line = "layer split:";
    for (size_t i = 0; i < devices.size(); ++i) {
        const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : geo_->n_layers;
        char buf[96];
        std::snprintf(buf, sizeof buf, " layers %d-%d (%.2f GiB) on CUDA%d%s", cut.first[i], end - 1,
                      (double) cut.need[i] / 1073741824.0, devices[i], i + 1 == devices.size() ? "" : ",");
        line += buf;
    }
    xolotl::log::info("xolotl qwen35", "%s", line.c_str());
    return true;
}

uint64_t Loaded::peer_room(size_t card) const {
    constexpr uint64_t kMargin = 512ull << 20;
    const uint64_t free = req_->gpus.cards[card].free;
    return free > kMargin ? free - kMargin : 0;
}

model::PeerSpec Loaded::peer_spec() const {
    model::PeerSpec s;
    s.stage_layers = geo_->n_layers;
    s.stage_lo = std::max(0, geo_->n_layers - dense::kPromptSplitLayers);
    return s;
}

bool Loaded::peer_place(const model::PeerPlacement& p, std::string&) {
    stage_lo_ = p.stage_first[1];
    return true;
}

// The stage's one block on the second card, from the cut the share gave (stage_lo_): reserved here, before the rest is
// sized; without room on that card the mode is refused.
bool Loaded::plan_stage(const GgufFile& gg, const dense::Geometry& g, const model::GpuCards& gpus, std::string& err) {
    const int dev = gpus.cards[1].device;
    // the prompt path's kernels are compiled for this build's own architecture only, and the peer's whole job
    // here is the prompt split: -DPEER_ADA=ON / -DPEER_AMPERE=ON widen the expert kernels, which this model has
    // none of. An older second card is refused rather than handed layers it has no kernel image for.
    if (!core::cuda_cc_is_ours(gpus.cards[1].info.cc_major, gpus.cards[1].info.cc_minor)) {
        err = "gpu-mode peer: " + gpus.cards[1].label + " reads no prompt layers; they run on " +
              core::cuda_cc_name() + " only";
        return false;
    }
    {
        const core::OnDevice on(dev);
        if (!reserve_block(gg, dense::Options{}, stage_lo_, g.n_layers, err)) {
            err = "gpu-mode peer: " + gpus.cards[1].label + " has no room for the prompt layers: " + err;
            return false;
        }
    }
    stage_ = core::PromptStage{dev, stage_lo_, g.n_layers, core::StageHome::Card, 0};
    for (const TensorInfo& t : gg.tensors())
        if (t.name.starts_with("blk.") && std::atoi(t.name.c_str() + 4) >= stage_lo_) stage_.bytes += tensor_payload_bytes(t);
    return true;
}

// The stage's memory beside its weights' block, before the sessions; when it does not fit, the mode is refused.
bool Loaded::plan_stage_memory(const dense::Weights& sw, std::string& err) {
    if (dense::plan_prompt_split(*model_, stage_.device, stage_.lo, sw, err)) return true;
    err = "gpu-mode peer: " + err;
    return false;
}

// layer il's weights (on the current device)
bool Loaded::layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
    const int H = g.n_embd;
    const int C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, AQ = g.n_head * g.head_dim;
    const int KV = g.n_kv * g.head_dim;
    const std::string p = "blk." + std::to_string(il) + ".";
    L.kind = g.kinds[(size_t) il];
    L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
    L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
    if (!L.attn_norm || !L.ffn_norm) return false;
    if (L.kind == dense::Mixer::Gdn) {
        if (!linear(gg, p + "attn_qkv", C, H, L.qkv, err) || !linear(gg, p + "attn_gate", VD, H, L.z, err) ||
            !linear(gg, p + "ssm_out", H, VD, L.out, err))
            return false;
        L.w_ab = bf16_pair(gg, p + "ssm_alpha.weight", p + "ssm_beta.weight", (int64_t) HV * H, err);
        L.dt = floats(gg, p + "ssm_dt.bias", HV, err);
        L.ssm_a = floats(gg, p + "ssm_a", HV, err);
        L.conv = floats(gg, p + "ssm_conv1d.weight", (int64_t) C * g.gdn_conv, err);
        L.gamma = floats(gg, p + "ssm_norm.weight", g.gdn_state, err);
        if (!L.w_ab || !L.dt || !L.ssm_a || !L.conv || !L.gamma) return false;
    } else {
        if (!linear(gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
            return false;
        L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
        if (!L.q_norm || !L.k_norm) return false;
    }
    if (moe_) return moe_ffn(gg, g, p, il, L, err);
    if (!linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
        !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
        return false;
    return true;
}

// a routed-expert layer's FFN (`p` the tensor prefix: "blk.N." or "mtp."): the shared expert's three projections (the
// dense stack's gate, up and down), the router with the shared expert's gate as its last row, the layer's experts
bool Loaded::moe_ffn(const GgufFile& gg, const dense::Geometry& g, const std::string& p, int il, dense::Layer& L, std::string& err) {
    const int H = g.n_embd;
    if (!linear(gg, p + "ffn_gate_shexp", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up_shexp", g.n_ff, H, L.up, err) ||
        !linear(gg, p + "ffn_down_shexp", H, g.n_ff, L.down, err))
        return false;
    L.router = bf16_concat(gg, p + "ffn_gate_inp.weight", (int64_t) g.moe_experts * H, p + "ffn_gate_inp_shexp.weight", H, err);
    if (!g.moe_exl3) {
        L.experts = experts_dev_ + (uint64_t) il * layer_bytes_;
        return L.router != nullptr;
    }
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();
    L.experts = experts_dev_;
    for (int e = 0; e < g.moe_experts; ++e) {
        const size_t i = (size_t) il * g.moe_experts + e;
        const bool there = !on_helper_.empty() && on_helper_[i];
        L.expert_at.push_back(there ? dense::Layer::kElsewhere : expert_at_.empty() ? lay.blob_offset(il, e) : expert_at_[i]);
        if (there && L.helper_at.empty()) {
            L.helper_at.assign((size_t) g.moe_experts, 0);
            L.index = il;
        }
        if (there) L.helper_at[(size_t) e] = (unsigned long long) (uintptr_t) (helper_dev_ + expert_at_[i]);
        L.expert_desc.push_back(kernels::exl3_expert_desc_mul1(lay.gu_type(il, e), lay.d_type(il, e), H, g.moe_ff));
    }
    return L.router != nullptr;
}

// Every layer's routed experts (then the drafter layer's, when it runs) in one device allocation, read from the pack's
// `experts` and `mtp/experts` sections in the start's pass: NVFP4 blobs side by side, or EXL3 blobs of mixed bitrates.
bool Loaded::plan_experts(const std::string& path, dense::Geometry& g, bool mtp, std::string& err) {
    core::ModelFile file;
    core::ModelSources srcs;
    if (!file.open(path, err)) return false;
    core::model_sources(file, srcs);
    g.moe_exl3 = exl3_experts(file);
    if (g.moe_exl3) return plan_exl3(srcs, layout_text(file), g, mtp, err);
    layer_bytes_ = (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff) * (uint64_t) g.moe_experts;
    const uint64_t main_bytes = layer_bytes_ * (uint64_t) g.n_layers;
    if (srcs.experts.bytes != main_bytes || (mtp && srcs.mtp_experts.bytes != layer_bytes_)) {
        err = "qwen35moe: the pack's experts are " + std::to_string((unsigned long long) srcs.experts.bytes) + " bytes (" +
              std::to_string((unsigned long long) srcs.mtp_experts.bytes) + " for the drafter's), the model needs " +
              std::to_string((unsigned long long) main_bytes) + " (" + std::to_string((unsigned long long) layer_bytes_) + ")";
        return false;
    }
    return place_experts(srcs.experts, mtp ? &srcs.mtp_experts : nullptr, err);
}

// The EXL3 experts: the layout (v8, a line for each expert) gives their places and bitrates.
bool Loaded::plan_exl3(const core::ModelSources& srcs, const std::string& layout, dense::Geometry& g, bool mtp, std::string& err) {
    if (mtp) {
        err = "qwen35moe: a pack with EXL3 experts has no drafter layer (start without --spec)";
        return false;
    }
    if (!kernels::cpu::expert_layout_load_text(layout, g.n_layers, g.moe_experts, err, g.n_embd, g.moe_ff)) return false;
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();
    for (int l = 0; l < g.n_layers; ++l)
        for (int e = 0; e < g.moe_experts; ++e)
            if (!kernels::exl3_gateless_supported(lay.gu_type(l, e), lay.d_type(l, e), g.n_embd, g.moe_ff) ||
                lay.up_type(l, e) != lay.gu_type(l, e) || lay.blob_offset(l, e) + lay.blob_size(l, e) > srcs.experts.bytes) {
                err = "qwen35moe: expert " + std::to_string(l) + "/" + std::to_string(e) + " has EXL3 types this engine does not read, or lies "
                      "outside the experts section";
                return false;
            }
    if (req_->gpus.cards.size() == 2) return share_experts(srcs.experts, g, err);
    return place_experts(srcs.experts, nullptr, err);
}

// The experts the main card has no room for beside everything else of the start (the dry run's count), or with gpu-share the
// helper's share of their bytes, go to the helper card. Which ones: the smallest first, as the allocation gives the fewest
// bits to the experts a conversation uses least; equal ones a layer after the other, so no layer gives up many.
bool Loaded::share_experts(const core::FileRange& all, const dense::Geometry& g, std::string& err) {
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();
    const int E = g.moe_experts, n = g.n_layers * E;
    const auto free_on = [](int dev) {
        size_t f = 0, t = 0;
        const core::OnDevice on(dev);
        xolotl::core::gpu_mem_info(&f, &t);
        return (uint64_t) f;
    };
    const int main_dev = req_->gpus.cards[0].device, dev = req_->gpus.cards[1].device;
    if (req_->sessions > 1) {
        err = "gpu-mode peer: experts on a second card serve one conversation at a time (--max-running 1)";
        return false;
    }
    if (!core::cuda_cc_is_ours(req_->gpus.cards[1].info.cc_major, req_->gpus.cards[1].info.cc_minor) &&
        !core::cuda_cc_peer_compiled(req_->gpus.cards[1].info.cc_major, req_->gpus.cards[1].info.cc_minor)) {
        err = "gpu-mode peer: " + req_->gpus.cards[1].label + " needs a build with -DPEER_AMPERE=ON (RTX 30) or -DPEER_ADA=ON (RTX 40)";
        return false;
    }
    uint64_t need = 0;
    if (req_->gpus.given.size() == 2) {
        need = (uint64_t) (req_->gpus.given[1] * (double) all.bytes);
    } else {
        model::MemoryAsk ask;
        ask.req = *req_;
        ask.kv = req_->kv;
        ask.context = req_->max_context;
        model::CardRoom room;
        room.device = main_dev;
        room.free = free_on(main_dev);
        ask.cards = {room};
        model::MemoryPlan p;
        plan_memory(ask, p);
        if (p.cards.empty()) {
            err = p.reason;
            return false;
        }
        const model::CardMemory& c = p.cards[0];
        const uint64_t rest = c.weights - all.bytes + c.workspace + c.kv_full + c.reserve + ((uint64_t) 512 << 20);   // (its graphs)
        const uint64_t holds = c.free > rest ? c.free - rest : 0;
        need = all.bytes > holds ? all.bytes - holds : 0;
    }
    const uint64_t taken = dense::helper_device_bytes(g) + ((uint64_t) 512 << 20), there = free_on(dev);
    if (need + taken > there) {
        err = xolotl::core::refuse_settings("gpu-mode peer: " + model::gib(need) + " of experts do not fit on " + req_->gpus.cards[0].label + "; " +
                                            req_->gpus.cards[1].label + " has room for " + model::gib(there > taken ? there - taken : 0) +
                                            "; lower --max-context or use a smaller pack");
        return false;
    }
    std::vector<int> order((size_t) n);
    for (int i = 0; i < n; ++i) order[(size_t) i] = i;
    const auto size = [&](int i) { return (uint64_t) lay.blob_size(i / E, i % E); };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const uint64_t x = size(a), y = size(b);
        return x != y ? x < y : a % E != b % E ? a % E < b % E : a < b;
    });
    on_helper_.assign((size_t) n, 0);
    expert_at_.assign((size_t) n, 0);
    for (int i : order) {
        if (helper_bytes_ >= need) break;
        on_helper_[(size_t) i] = 1;
        helper_bytes_ += size(i);
        ++helper_n_;
    }
    uint64_t at[2] = {0, 0};
    for (int i = 0; i < n; ++i) {
        uint64_t& to = at[on_helper_[(size_t) i]];
        expert_at_[(size_t) i] = to;
        to += size(i);
    }
    for (int c = 0; c < 2; ++c) {
        if (at[c] == 0) continue;
        const int d = c ? dev : main_dev;
        uint8_t*& block = c ? helper_dev_ : experts_dev_;
        {
            const core::OnDevice on(d);
            if (cudaMalloc((void**) &block, at[c]) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "qwen35moe: out of device memory for " + model::gib(at[c]) + " of experts on " + req_->gpus.cards[(size_t) c].label;
                return false;
            }
        }
        core::LoadItem it;   // experts that lie side by side in the file and in the block are read together
        it.file = plan_file_;
        it.device = d;
        for (int i = 0; i < n; ++i) {
            if (on_helper_[(size_t) i] != c) continue;
            const uint64_t off = all.offset + lay.blob_offset(i / E, i % E);
            if (it.bytes > 0 && it.off + it.bytes == off) {
                it.bytes += size(i);
                continue;
            }
            if (it.bytes > 0) plan_.add(it);
            it.off = off;
            it.bytes = size(i);
            it.dev = block + expert_at_[(size_t) i];
        }
        if (it.bytes > 0) plan_.add(it);
    }
    dev_bytes_ += at[0];
    xolotl::log::info("xolotl qwen35", "%d of %d experts (%.2f of %.2f GiB) on %s", helper_n_, n, (double) at[1] / 1073741824.0,
                      (double) all.bytes / 1073741824.0, req_->gpus.cards[1].label.c_str());
    return true;
}

bool Loaded::place_experts(const core::FileRange& main, const core::FileRange* mtp, std::string& err) {
    const uint64_t bytes = main.bytes + (mtp ? mtp->bytes : 0);
    if (cudaMalloc((void**) &experts_dev_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qwen35moe: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of experts";
        return false;
    }
    const auto add = [&](const core::FileRange& r, uint64_t at) {
        core::LoadItem it;
        it.file = plan_file_;
        it.off = r.offset;
        it.bytes = r.bytes;
        it.dev = experts_dev_ + at;
        cudaGetDevice(&it.device);
        plan_.add(it);
    };
    add(main, 0);
    if (mtp) add(*mtp, main.bytes);
    dev_bytes_ += bytes;
    return true;
}

// the pack's DFlash 2 block drafter (dflash.* tensors, qwen35.dflash.* metadata)
bool Loaded::block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    if (!block_meta(gg, d, H, n_layers, err)) return false;
    d.layers.clear();
    d.present = false;
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const int layers = u("block_count"), ff = u("feed_forward_length");
    if (ff <= 0) {
        err = "qwen35: the pack's block drafter has an invalid feed_forward_length";
        return false;
    }
    const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
    const int conv = d.conv_group > 0 ? 2 * 2 * (H / d.conv_group) : 0;
    for (size_t j = 0; j < d.target_layers.size(); ++j) {
        d.fc.emplace_back();
        if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
    }
    d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
    d.norm = floats(gg, "dflash.norm.weight", H, err);
    if (!d.hidden_norm || !d.norm) return false;
    for (int l = 0; l < layers; ++l) {
        const std::string p = "dflash.blk." + std::to_string(l) + ".";
        dense::BlockDrafter::Layer L;
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
        if (conv > 0) {
            L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
            L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
            if (!L.base_a || !L.base_f ||
                !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                return false;
        }
        if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
            !linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
            !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, ff, L.down, err))
            return false;
        d.layers.push_back(L);
    }
    d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
    d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
    d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
    if (!d.sel_h || !d.pred || !d.succ) return false;
    if (gg.find("dflash.selector.unary_scale") != nullptr) {
        d.sel_u_scale = floats(gg, "dflash.selector.unary_scale", d.block - 1, err);
        d.sel_c_scale = floats(gg, "dflash.selector.corr_scale", d.block - 1, err);
        if (!d.sel_u_scale || !d.sel_c_scale) return false;
    }
    d.present = true;
    return true;
}

// two BF16 tensors of different sizes in one buffer, the first then the second (a router's rows, then one more row)
const uint16_t* Loaded::bf16_concat(const GgufFile& gg, const std::string& a, int64_t ea, const std::string& b, int64_t eb,
                            std::string& err) {
    const TensorInfo* ta = need(gg, a, kTypeBf16, ea, err);
    const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, eb, err) : nullptr;
    if (!tb) return nullptr;
    void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
    if (!d) return nullptr;
    uint64_t at = 0;
    for (const TensorInfo* t : {ta, tb}) {
        queue(gg, *t, (char*) d + at);
        at += tensor_payload_bytes(*t);
    }
    dev_bytes_ += at;
    return (const uint16_t*) d;
}

const uint16_t* Loaded::bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
    return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
}

const TensorInfo* Loaded::need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
    (void) gg;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "qwen35: the pack has no " + name;
        return nullptr;
    }
    const TensorInfo* t = &it->second;
    if ((int) t->type != type || (int64_t) t->elements() != elems) {
        err = "qwen35: " + name + " is not the expected type and size";
        return nullptr;
    }
    return t;
}

// One allocation on the current device for the tensors the load places there (on_card's), carved by take().
bool Loaded::reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
    uint64_t bytes = 0;
    for (const TensorInfo& t : gg.tensors())
        if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
    int dev = 0;
    cudaGetDevice(&dev);
    Block& b = blocks_[dev];
    if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        blocks_.erase(dev);
        err = "qwen35: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
              std::to_string(dev);
        return false;
    }
    b.size = bytes;
    return true;
}

// `bytes` of the current device's block (256-byte aligned)
void* Loaded::take(uint64_t bytes, const std::string& name, std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    const auto it = blocks_.find(dev);
    const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
    if (it == blocks_.end() || it->second.used + need > it->second.size) {
        err = "qwen35: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
        return nullptr;
    }
    void* d = it->second.base + it->second.used;
    it->second.used += need;
    ++n_tensors_;
    return d;
}

void* Loaded::upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
    void* d = take(tensor_payload_bytes(t), t.name, err);
    if (!d) return nullptr;
    queue(gg, t, d);
    dev_bytes_ += tensor_payload_bytes(t);
    return d;
}

// `t`'s bytes to device memory `dst` on the current device, read in the start's one pass
void Loaded::queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
    core::LoadItem it;
    it.file = queue_to_ == &plan_ ? plan_file_ : stage_file_;
    it.off = gg.data_start() + t.offset;
    it.bytes = tensor_payload_bytes(t);
    it.dev = dst;
    cudaGetDevice(&it.device);
    queue_to_->add(it);
}

const float* Loaded::floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
    return t ? (const float*) upload(gg, *t, err) : nullptr;
}

// two BF16 tensors in one buffer, the first then the second
const uint16_t* Loaded::bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err) {
    const TensorInfo* ta = need(gg, a, kTypeBf16, elems, err);
    const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, elems, err) : nullptr;
    if (!tb) return nullptr;
    void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
    if (!d) return nullptr;
    uint64_t at = 0;
    for (const TensorInfo* t : {ta, tb}) {
        queue(gg, *t, (char*) d + at);
        at += tensor_payload_bytes(*t);
    }
    dev_bytes_ += at;
    return (const uint16_t*) d;
}

// `<base>.weight` (Q8_0, NVFP4_PLANES or F8_E4M3, rows x cols) and, for the last two, its tensor scale `<base>.scale`
// (F32 [1]; the F8 head's may be F32 [rows], a scale per row)
bool Loaded::linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
    auto it = tensors_.find(base + ".weight");
    if (it == tensors_.end()) {
        err = "qwen35: the pack has no " + base + ".weight";
        return false;
    }
    const int type = (int) it->second.type;
    if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
    const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
    if (!t || (int64_t) t->shape[0] != cols) {
        if (err.empty()) err = "qwen35: " + base + ".weight has the wrong shape";
        return false;
    }
    l.type = type;
    l.rows = rows;
    l.cols = cols;
    l.w = upload(gg, *t, err);
    if (!l.w) return false;
    if (type == kTypeNvfp4Planes || type == kTypeF8) {
        auto sc = tensors_.find(base + ".scale");
        if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
            l.row_scales = floats(gg, base + ".scale", rows, err);
            return l.row_scales != nullptr;
        }
        l.scale = floats(gg, base + ".scale", 1, err);
        if (!l.scale) return false;
    }
    return true;
}

}  // namespace xolotl::models::qwen35
