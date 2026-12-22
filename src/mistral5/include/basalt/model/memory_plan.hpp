// include/basalt/model/memory_plan.hpp - the dry run of a start: where it would place every byte, card by card and in host
// RAM, for --gpu-plan's "memory" section.
//
// A model's planner (ModelAdapter::plan_memory) sizes what its start sizes, by the same rules and from the same figures: the
// pack's header, its meta JSON and its index sections (dense.index, experts.layout), the flags, and each card's free memory
// read once a context exists there. It allocates nothing and reads no weight section, so it runs on a pack whose weight
// sections are holes.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "basalt/core/kv_floor.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/model/peer_hooks.hpp"

namespace basalt::core {
class ModelFile;
}

namespace basalt::model {

/// One chosen card, as the dry run sees it before anything is placed.
struct CardRoom {
    int device = 0;          ///< CUDA device in the start's view (0: the main card)
    int visible = 0;         ///< its place in the --gpu-plan "cards" list (the chosen cards' visible index)
    uint64_t free = 0;       ///< cudaMemGetInfo once a context exists on it, with `reclaimed`
    uint64_t total = 0;
    uint64_t reclaimed = 0;  ///< of `free`: what processes the start replaces hold now (--plan-reclaim-mib)
};

/// `bytes` more of the card counted free, up to its total.
void reclaim(CardRoom& r, uint64_t bytes);

/// What a planner reads from the pack, kept for every plan of one ask and its copies: memory_json plans the asked flags,
/// then each KV format's largest contexts over the same pack, flags and cards, so a planner reads and parses its inputs
/// (header, metadata, index sections) on the first plan and takes them as they are in the rest. Holds one object of the
/// planner's own type, made on first use.
class PackReads {
public:
    /// The object `read(T&)` filled on the first call; the same one after.
    template <class T, class Read> const T& get(Read&& read) {
        if (!held_) {
            auto t = std::make_shared<T>();
            read(*t);
            held_ = std::move(t);
        }
        return *static_cast<const T*>(held_.get());
    }

private:
    std::shared_ptr<const void> held_;
};

/// What the dry run is asked: the flags as the start reads them, the request a session model's start is handed, and the
/// rooms. `kv` and `context` are what to plan for (the flags' values, or one of the driver's alternatives); a planner reads
/// them instead of the flags'.
struct MemoryAsk {
    const program::CommonOptions* o = nullptr;
    LoadRequest req;
    const core::ModelFile* file = nullptr;
    std::vector<CardRoom> cards;
    uint64_t host_available = 0;   ///< RAM available now (platform::available_memory)
    std::string kv;
    int64_t context = 0;
    /// The planner's reads of the pack, shared by this ask's copies (the driver's alternatives).
    std::shared_ptr<PackReads> reads = std::make_shared<PackReads>();
};

/// One card's part of the start.
struct CardMemory {
    int device = 0;
    int visible = 0;               ///< CardRoom::visible of the card asked
    std::string role;              ///< "main", "peer" (experts beside the main card), "split" (later layers)
    uint64_t free = 0, total = 0;  ///< as read before the start
    uint64_t reclaimed = 0;        ///< of `free`: CardRoom::reclaimed
    uint64_t reserve = 0;          ///< what the start keeps free on it (--vram-reserve-mib, or the model's default)
    uint64_t weights = 0;          ///< dense weights and the copies made of them (head, int8 or FP8 forms), drafters included
    uint64_t kv = 0;               ///< KV cache and recurrent state the start backs
    uint64_t kv_per_token = 0;     ///< what one more position of context adds
    uint64_t kv_full = 0;          ///< the KV at the whole context (above `kv` when it grows into other room as used)
    uint64_t workspace = 0;        ///< prompt and decode-window buffers the start holds beside the caches
    uint64_t runtime = 0;          ///< graphs, the CUDA runtime's own memory and what the first requests add
    uint64_t vision = 0;           ///< the image encoder (--vision)
    int64_t experts = 0;           ///< routed experts resident here at start
    int64_t experts_full = 0;      ///< resident once the whole context is in use (elastic KV takes their room)
    uint64_t expert_bytes = 0;
    uint64_t used() const { return weights + kv + workspace + runtime + vision + expert_bytes; }
};

/// Host RAM the start takes.
struct HostMemory {
    int64_t experts = 0;           ///< routed experts the CPU computes (those no card holds)
    uint64_t expert_bytes = 0;     ///< RAM holding experts (a page-locked copy may hold every expert)
    std::string ple_mode;          ///< --ple-io for a model with an n-gram table: "direct" (read from the file per token) or "ram"
    uint64_t ple = 0;              ///< the table's RAM (ram mode; direct mode reads it from the drive)
    uint64_t pinned = 0;           ///< other page-locked buffers: the token embedding, codebooks, checkpoints
    uint64_t available = 0;        ///< RAM available before the start
    uint64_t total() const { return expert_bytes + ple + pinned; }
};

/// The dry run's answer. An empty `reason` holds a plan; otherwise `reason` says why the model has none.
struct MemoryPlan {
    std::string reason;
    std::string kv;
    int64_t context = 0;
    int64_t longest = 0;           ///< the longest context the model takes (its trained one, or as the rope scaling stretches it)
    int64_t experts_total = 0;     ///< the model's routed experts (0: a dense model)
    uint64_t experts_total_bytes = 0;
    std::vector<CardMemory> cards;
    HostMemory host;
    /// "fits": it starts and all routed experts stay on the cards through the whole context.
    /// "ram": it starts with experts off the cards at start or at full context. "no": the start refuses.
    std::string verdict;
    std::string why;               ///< for "no": what is short, in the start's own words
    /// Whether every expert stays on the cards with the whole context in use.
    bool fits_full() const;
};

/// gpu-mode split, KV by layer beside SplitSpec's bytes: `layer` is in SplitSpec::layer (at the cells the start backs),
/// `layer_full` at the whole context, `layer_token` what one more position adds; `fixed` and `fixed_full` per card are in
/// SplitSpec::fixed (a session's part outside any layer).
struct SplitKv {
    std::vector<uint64_t> layer, layer_full, layer_token;
    std::vector<uint64_t> fixed, fixed_full;
};

/// gpu-mode split as the start cuts it: `s` over the cards of `c` by model::split_cut, then one CardMemory a card in
/// `rooms` order ("main", then "split"): its layers' KV and the session part on it as kv, the rest of the cut's bytes as
/// weights. A cut that cannot run sets p.why to the start's refusal and adds no card. Returns the cut.
SplitCut plan_split(const GpuCards& c, const std::vector<CardRoom>& rooms, const SplitSpec& s, const SplitKv& kv, MemoryPlan& p);

/// gpu-mode peer with experts dealt as the start deals them: model::deal_peers of `s` over the peers' rooms, each a card's
/// free memory less `keep` (per card: what it holds before its experts); one CardMemory a peer ("peer"), `keep` as its
/// runtime and the spec's reserve for that peer as its reserve, its experts at start and at the whole context. A peer that would hold
/// nothing sets p.why to the start's refusal. Returns the deal.
PeerPlacement plan_peers(const GpuCards& c, const std::vector<CardRoom>& rooms, const PeerSpec& s, const std::vector<uint64_t>& keep,
                         MemoryPlan& p);

/// An expert tier's placement on its card (core::ExpertTier): the experts' sizes, the card's free memory when the tier opens
/// and the main card bytes each arrangement leaves free (ExpertTier::Reserve's fields), the host RAM it reads, and the
/// second cards' slots per layer.
struct TierAsk {
    std::vector<uint64_t> blob;     ///< [layer] an expert's bytes (a v8 layer's largest)
    int n_expert = 0, top_k = 1;
    uint64_t free = 0;              ///< the card's free memory when the tier opens
    uint64_t copies = 0, homes = 0, beside_homes = 0, modules = 0, caches = 0;
    uint64_t vram_floor = 0;        ///< --vram-reserve-mib (the model's default)
    uint64_t kv_floor = 0, kv_floor_one_conv = 0;   ///< a KV floor held before the tier, and one whole-context conversation of it
    int peer_slots = 0;             ///< homes per layer on the second cards
    int64_t cap = -1;               ///< --expert-cache's per-layer cap (-1: none)
    uint64_t host_available = 0, host_total = 0, host_buffers = 0, ram_reserve = 0;
};

/// What ExpertTier::open and plan_ext size from a TierAsk: homes per layer on each place (the main card's `main` 0 when its
/// slots are copies), its slots per layer held through a prompt at the whole context (`base`) and beside a short prompt at
/// start (`start`), and their bytes per slot of every layer.
struct TierFit {
    int room = 0;   ///< homes per layer the card has room for, before the second cards and the RAM take theirs
    int main = 0, peer = 0, ram = 0, file = 0;
    int64_t base = 0, start = 0;
    uint64_t one_each = 0, one_each_ram = 0;
};
TierFit plan_tier(const TierAsk& a);

/// gpu-mode peer of an expert tier: the cards (the main one first), each second card's room less `keep` (what it holds before
/// its slots) and the reserve it leaves free beside them (`reserves`: one a peer in --gpu order, past its end `reserve`).
struct TierPeers {
    const GpuCards* cards = nullptr;
    std::vector<CardRoom> rooms;
    uint64_t keep = 0, reserve = 0;
    std::vector<uint64_t> reserves;
};

/// The main card of an expert-tier start once its weights, KV and workspace are counted in `c`: the tier's placement
/// (plan_tier) on the room they leave of `c.free`, with `peers` the second cards' blocks of layers (ExpertTier::peer_spec,
/// plan_peers) first; its experts at start (beside a short prompt) and at the whole context (the KV's growth past `c.kv`,
/// beyond what the reserve keeps for it, takes the tier's slots past its homes), and the experts the host computes. A tier
/// that cannot open sets p.why to `refusal`.
void plan_tier_card(CardMemory& c, TierAsk t, int n_layers, const std::string& refusal, MemoryPlan& p, const TierPeers* peers = nullptr);

/// One card's KV floor (--kv-pool full|N) in a dry run: its shape, the family's own function the start holds it by
/// (core::KvFloorShape), beside the plan's figures where the start holds it: `free` the card's free memory then, `budget`
/// the KV pool's budget (none: UINT64_MAX), `unmapped` what the slots take from that budget beside their pages
/// (core::check_kv_floors) and `held` the pages the start backed already, part of the floor.
struct KvFloorAt {
    core::KvFloorShape shape;
    uint64_t free = 0, budget = UINT64_MAX, unmapped = 0, held = 0;
};

/// A floor laid out on a card: its `bytes`, the `extra` they add beside the pages held already (what kv.bytes grows by) and
/// one whole-context conversation's pages (`one_conv`), what an expert tier opened after it counts (TierAsk::kv_floor).
struct KvFloorLaid {
    uint64_t bytes = 0, extra = 0, one_conv = 0;
};

/// The KV floor as the start holds it, card by card: `laid[i]` for `cards[i]`, all 0 for no floor. Returns the start's
/// refusal (core::kv_floor_refusal over each card's room, core::kv_floor_room(budget - unmapped, free + held, after): the
/// card it does not fit, the numbers, the largest count that does), "" when the floor fits every card.
std::string plan_kv_floor(int64_t floor, const std::vector<KvFloorAt>& cards, std::vector<KvFloorLaid>& laid);

/// A laid floor in a card's figures: kv.bytes grows by its extra (kv.full at least as much), and an expert tier opened after
/// it (`t`, when given) counts it held.
void lay_kv_floor(CardMemory& c, const KvFloorLaid& l, TierAsk* t = nullptr);

/// The verdict once a planner filled the cards and host: "no" when `why` is set, "ram" when experts are off the cards at
/// start or at the whole context, else "fits".
void settle(MemoryPlan& p);

/// The plan for the asked flags, then for each of the model's KV formats the largest context that starts and the largest
/// that keeps all routed experts on the cards: the "memory" object of the plan answer, or `null` with the reason.
std::string memory_json(const ModelAdapter& adapter, MemoryAsk ask);

/// The "memory" value of a start with no dry run: `null`, and the reason beside it as "memory_reason".
std::string memory_null_json(const std::string& reason);

/// The largest context in [lo, hi], a multiple of `step`, for which `ok(context)` holds; 0 when none does. `ok` must be
/// monotone (true up to some context, false after).
int64_t largest_context(int64_t lo, int64_t hi, int64_t step, const std::function<bool(int64_t)>& ok);

}  // namespace basalt::model
