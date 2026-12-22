// src/models/deepseek41/memory_plan.cpp - the dry run of a DeepSeek V4.1 start (memory_plan.hpp): plan()'s dense tensors from
// the pack's table, the context check against what they leave, the session's staging and the expert tier's placement
// (model::plan_tier) from the tier's own spec and reserve.
#include "models/deepseek41/model.hpp"

#include "xolotl/core/alloc_granule.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/model/pack_json.hpp"
#include "xolotl/platform/memory.hpp"
#include "xolotl/program/flag_rules.hpp"
#include "xolotl/models/vram_reserve.hpp"
#include "models/deepseek41/context_policy.hpp"

#include <algorithm>

namespace xolotl::models::deepseek41 {

void DsModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer) {
        p.reason = "deepseek41: the dry run covers one card and gpu-mode peer";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = !req.paths.empty() && open_pack(req.paths.front(), r.pack, r.err);
        if (req.paths.empty()) r.err = "no model path";
    });
    if (!read.ok) {
        p.reason = "deepseek41: " + read.err;
        return;
    }
    DsModel m;
    m.pack_ = read.pack;
    std::string err;
    const Geometry& g = m.pack_.geo;
    CacheFormat fmt = CacheFormat::Fp8;
    if (!ask.kv.empty() && !ctxp::cache_format(ask.kv, fmt)) {
        p.reason = "deepseek41: --kv " + ask.kv + ": fp8 or fp16";
        return;
    }
    m.cache_format_ = fmt;
    m.tiers_ = req;
    m.path_ = req.paths.front();
    m.gpus_ = req.gpus;
    m.tier_lo_ = {0, 0};
    m.tier_n_ = {g.n_layers, g.n_layers};
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
    m.tiers_.vram_reserve_mib = reserve.mib;
    const int64_t want = ask.context > 0 ? ask.context : ctxp_default();
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : ctxp::kLegacyContext;
    p.experts_total = (int64_t) g.n_layers * g.n_expert;
    for (const ExpertLayer& e : m.pack_.experts) p.experts_total_bytes += e.total_bytes(g.n_expert);
    p.host.available = ask.host_available;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) reserve.mib << 20;
    // load(): every dense tensor to the card, one allocation each; the token embedding and the Engram table stay in the file
    for (const auto& [name, t] : m.pack_.tensors) c.weights += core::cuda_malloc_bytes(tensor_dev_bytes(name, t));
    if (req.ple_io == "ram" && m.pack_.engram.present) p.host.ple = m.pack_.engram.rows * (uint64_t) m.pack_.engram.row_bytes;
    p.host.ple_mode = m.pack_.engram.present ? (req.ple_io.empty() ? "direct" : req.ple_io) : "";
    const uint64_t free_w = c.free > c.weights ? c.free - c.weights : 0;
    // resolve_context(): the caches of a full context against what the weights leave
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w, ratios, fmt);
    if (c.weights > c.free) {
        p.why = "deepseek41: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (!cp.error.empty()) {
        p.why = "deepseek41: " + cp.error;
    }
    m.ctx_ = want;
    c.kv = ctxp::context_bytes(0, ratios, fmt);
    c.kv_full = ctxp::context_bytes(want, ratios, fmt);
    c.kv_per_token = (ctxp::context_bytes(want + 1024, ratios, fmt) - c.kv_full) / 1024;
    // the session's own buffers before the tier opens: its expert staging and the drafter's weights beside it (its
    // scratch comes later, within the tier's reserve)
    c.workspace = m.session_bytes();
    if (req.draft && !m.pack_.dspark.empty()) {
        uint64_t dsp = 0;
        if (dspark_weight_bytes(m.pack_, req.draft_experts, req.profile_dir, dsp, err)) c.weights += dsp;
    }
    // ExpertTier::open on what is left, with the tier's spec and reserve
    const core::ExpertTierSpec spec = m.tier_spec(0);
    const core::ExpertTier::Reserve r = m.tier_reserve(0);
    model::TierAsk t;
    // the KV floor (--kv-pool full|N), held before the tier out of the pool's budget (what the weights and the first session
    // leave above the reserve and a long chunk's prompt workspaces) and what the tier's least placement leaves
    if (p.why.empty()) {
        const uint64_t free_now = c.free > c.weights ? c.free - c.weights : 0;
        const uint64_t keep = c.reserve + prefillp::chunk_bytes(m.prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
        std::vector<model::KvFloorLaid> laid;
        const uint64_t slots = (uint64_t) (std::max(req.sessions, 1) - 1) * m.slot_buffer_bytes(0);   // out of the budget, as the start takes them
        const auto shape = m.kv_floor_shape(0);
        const uint64_t budget = free_now > keep ? free_now - keep : 0;
        if (!req.kv_floor) p.why = ctxp::pool_refusal(budget > slots ? budget - slots : 0, shape.plan.conv(1), c.device);
        if (!p.why.empty()) return;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_now > c.kv ? free_now - c.kv : 0, budget,
                                                     slots, c.kv}},
                                     laid);
        model::lay_kv_floor(c, laid[0], &t);
    }
    for (const core::ExpertTierSpec::Layer& l : spec.layers) t.blob.push_back(l.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / g.n_layers : -1;
    platform::HostMemory hm;
    t.host_available = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
    t.host_total = std::min(platform::total_physical_memory(), hm.cgroup_limit);
    t.host_buffers = p.host.ple;
    t.ram_reserve = platform::ram_reserve();
    model::TierPeers peers;   // gpu-mode peer: the second cards' blocks, each card holding the peer kernels' buffers first
    peers.cards = &req.gpus;
    peers.rooms = ask.cards;
    peers.keep = core::PeerExperts::device_overhead_bytes(spec.n_embd, spec.n_ff);
    peers.reserve = (uint64_t) spec.peer_reserve_mib << 20;
    for (size_t i = 0; i < spec.peer_reserves_mib.size(); ++i) peers.reserves.push_back((uint64_t) spec.peer_reserve_for(i) << 20);
    model::plan_tier_card(c, t, g.n_layers, "deepseek41: not enough device memory for the expert tier", p, req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
}

}  // namespace xolotl::models::deepseek41
