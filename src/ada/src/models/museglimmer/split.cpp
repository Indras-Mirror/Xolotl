// src/models/museglimmer/split.cpp - see split.hpp.
#include "models/museglimmer/split.hpp"

#include "models/museglimmer/model.hpp"

#include "xolotl/core/card_link.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/kv_floor.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/start_refusal.hpp"
#include "xolotl/core/vmm.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/memory_plan.hpp"
#include "xolotl/models/vram_reserve.hpp"
#include "xolotl/program/flag_rules.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace xolotl::models::museglimmer {


int CardCut::card_of(int l) const {
    int c = 0;
    while (c + 1 < cards() && l >= first[(size_t) c + 1]) ++c;
    return c;
}

model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve) {
    const Geometry& g = pack.geo;
    model::SplitSpec s;
    s.layer.assign((size_t) g.n_layers, 0);
    for (const auto& [name, t] : pack.tensors) {
        if (name.rfind("blk.", 0) != 0) continue;
        const int l = std::atoi(name.c_str() + 4);
        if (l >= 0 && l < g.n_layers) s.layer[(size_t) l] += t.bytes;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const bool ring = g.swa[(size_t) l];
        s.layer[(size_t) l] += 2 * (uint64_t) kv_cell_bytes(layer_kv(kv, ring), g.n_kv, g.hd) * (ring ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    for (size_t i = 0; i < cards.cards.size(); ++i) {
        s.fixed.push_back(card_fixed + (i == 0 ? main_fixed : 0));
        const uint64_t keep = kSplitMargin + (i == 0 ? reserve : 0);
        const uint64_t free = cards.cards[i].free;
        s.room.push_back(free > keep ? free - keep : 0);
    }
    return s;
}

// ---- the model's side of the split (model.hpp): the hooks, each card's fit and its pool

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kCardSlack = 256 * kMiB;   // a card's cuBLAS handle and what its first launches load

// The main card's own part: the embedding, the head, the final norm and the drafter when it runs (the image encoder's
// weights are not on the card: the tower is staged in RAM), the head's scratch and the side scratch beyond a later
// card's, every session's own buffers and fixed region, and the image encoder's room beyond the prompt path's buffers it
// borrows.
uint64_t main_fixed_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool vision, bool draft) {
    const Geometry& g = pack.geo;
    uint64_t n = 0;
    for (const char* t : {"token_embd.weight", "token_embd.scale", "output.weight", "output.scale"})
        if (const TensorRef* r = pack.find(t)) n += r->bytes;
    if (draft) n += drafter_card_bytes(pack);
    n += (uint64_t) g.n_embd * 4;   // the final norm's factors
    const uint64_t all = attach_bytes(pack, context, kv, sessions, draft), later = later_card_bytes(g, sessions, draft);
    n += all > later ? all - later : 0;
    n += (uint64_t) std::max(sessions, 1) * (kSessionOwn + pool_fixed_bytes(g, draft));
    return n + vision_room(pack, vision, draft);
}

// What every card holds whatever its layers: its scratch, prompt path, rotary tables, cuBLAS and each slot's graphs.
uint64_t card_fixed_bytes(const Geometry& g, int64_t context, int sessions, bool draft) {
    return later_card_bytes(g, sessions, draft) + (uint64_t) (rope_lo_floats(g.hd) + rope_hi_floats(g.hd, context)) * 4 + kCardSlack +
           (uint64_t) std::max(sessions, 1) * kSessionGraphs;
}

uint64_t main_reserve(const model::LoadRequest& req) {
    return (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0).mib * kMiB;
}

}  // namespace

model::SplitSpec MuseGlimmerModel::split_spec(const model::GpuCards& c) const {
    const int n = std::max(flags_.sessions, 1);
    const bool draft = flags_.draft && pack_.geo.draft.layers > 0;
    return split_spec_of(pack_, split_want_, kv_, c, main_fixed_bytes(pack_, split_want_, kv_, n, flags_.vision, draft),
                         card_fixed_bytes(pack_.geo, split_want_, n, draft), main_reserve(flags_));
}

bool MuseGlimmerModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string&) {
    cut_.first = cut.first;
    cut_.devices = devices;
    cut_.n_layers = pack_.geo.n_layers;
    // every card divides its products' work as the main card does, so a row's bits are the main card's (the window
    // products' K slices, any kernel planned by the SM count)
    kernels::wgemm::plan_device(devices[0]);
    core::plan_sms_device(devices[0]);
    int tried = 0;
    core::enable_peer_access((int) flags_.gpus.cards.size(), tried);
    return true;
}

std::string MuseGlimmerModel::split_part(size_t card) const {
    if (card != 0) return {};
    return "embedding, head" + std::string(vis_.staged() ? ", image encoder's room" : "");
}

// Each card's fit at the context once the weights are on: what it still allocates (the main card its shared scratch, the
// sessions' own buffers and the encoder's room; a later card its scratch and prompt path) and one conversation's cells
// of its layers, past its spare (the main card's reserve, a later card's margin). Then each card's KV floor.
model::Result MuseGlimmerModel::split_fit(int64_t want, uint64_t vision_extra) {
    const Geometry& g = pack_.geo;
    const int n_sess = std::max(flags_.sessions, 1);
    const uint64_t reserve = main_reserve(flags_);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (flags_.kv_floor != 0 && gran == 0)
        return {model::Status::Error, "museglimmer: --kv-pool " + core::kv_floor_text(flags_.kv_floor) + " needs the driver's virtual memory management"};
    kv_floor_ = flags_.kv_floor;
    card_spare_ = reserve;
    pool_spares_.clear();
    floor_shapes_.clear();
    std::vector<model::KvFloorAt> at;
    for (int c = 0; c < cut_.cards(); ++c) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(device_of(c));
            core::gpu_mem_info(&free_b, &total_b);
        }
        const uint64_t spare = c == 0 ? reserve + vision_extra : kSplitMargin;
        // on one device (--diag-gpu-same) every card's part comes out of the same free memory
        uint64_t taken = 0;
        for (int k = 0; k < c; ++k)
            if (device_of(k) == device_of(c)) taken += floor_shapes_[(size_t) k].plan.conv(want) + (k == 0 ? shared_bytes(g, want, kv_, n_sess, has_drafter()) : later_card_bytes(g, n_sess, has_drafter()));
        core::KvFloorShape shape = kv_floor_shape(pack_, kv_, want, n_sess, has_drafter(), gran, cut_.begin(c), cut_.end(c), c == 0);
        shape.label = "CUDA" + std::to_string(device_of(c));
        const uint64_t own = c == 0 ? shared_bytes(g, want, kv_, n_sess, has_drafter()) + kSessionOwn : later_card_bytes(g, n_sess, has_drafter()) + kCardSlack;
        const uint64_t need = own + spare + shape.plan.conv(want) + taken;
        if (need > free_b) {
            const std::string& label = flags_.gpus.cards[(size_t) c].label;
            return {model::Status::Error,
                    core::refuse_settings("gpu-mode split: --max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                          " MiB on " + label + " (layers " + std::to_string(cut_.begin(c)) + "-" + std::to_string(cut_.end(c) - 1) +
                                          "), " + std::to_string(free_b >> 20) + " MiB available; lower --max-context or set gpu-share")};
        }
        at.push_back({shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)});
        pool_spares_.push_back(spare);
        floor_shapes_.push_back(shape);
    }
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(flags_.kv_floor, at, laid); !e.empty()) return {model::Status::Error, e};
    floor_extras_.clear();
    for (const model::KvFloorLaid& l : laid) floor_extras_.push_back(l.extra);
    floor_shape_ = floor_shapes_[0];
    ctx_ = want;
    xolotl::log::info("xolotl museglimmer", "weights: %.2f GiB of NVFP4 over %d cards as the release stores them; context %lld x %d sessions",
                      (double) weight_bytes_ / (double) (1ull << 30), cut_.cards(), (long long) ctx_, n_sess);
    return {};
}

// The dry run of a split (memory_plan.hpp): the cut from the cards' free memory, each card's layers with their cells.
void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p) {
    const Geometry& g = pack.geo;
    const int n = std::max(ask.req.sessions, 1);
    model::GpuCards cards = ask.req.gpus;
    for (size_t i = 0; i < cards.cards.size() && i < ask.cards.size(); ++i) cards.cards[i].free = ask.cards[i].free;
    const uint64_t reserve = main_reserve(ask.req);
    const bool draft = ask.req.draft && g.draft.layers > 0;
    const model::SplitSpec spec = split_spec_of(pack, want, kv, cards, main_fixed_bytes(pack, want, kv, n, ask.req.vision, draft),
                                                card_fixed_bytes(g, want, n, draft), reserve);
    model::SplitKv sk;
    for (int l = 0; l < g.n_layers; ++l) {
        const bool ring = g.swa[(size_t) l];
        const uint64_t cell = (uint64_t) kv_cell_bytes(layer_kv(kv, ring), g.n_kv, g.hd);
        const uint64_t at = 2 * cell * (ring ? (uint64_t) ring_cells(g) : (uint64_t) want);
        sk.layer.push_back(at);
        sk.layer_full.push_back(at);
        sk.layer_token.push_back(ring ? 0 : 2 * cell);
    }
    sk.fixed = {(uint64_t) n * pool_fixed_bytes(g, ask.req.draft && g.draft.layers > 0)};
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    model::plan_split(cards, ask.cards, spec, sk, p);
    for (size_t i = 0; i < p.cards.size(); ++i) {
        model::CardMemory& m = p.cards[i];
        m.reserve = (i == 0 ? reserve + vision_room(pack, ask.req.vision, draft) : 0) + kSplitMargin;
        const uint64_t ws = i == 0 ? shared_bytes(g, want, kv, n, draft) : later_card_bytes(g, n, draft);
        m.workspace = std::min(ws, m.weights);
        m.weights -= m.workspace;
    }
    p.host.available = ask.host_available;
}

}  // namespace xolotl::models::museglimmer
