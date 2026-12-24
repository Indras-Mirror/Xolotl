// src/models/qwen35/sizing.hpp - what the loader and the dry run share: the run's options, rope and the pack's bytes per card.
#pragma once

#include "models/qwen35/loaded.hpp"
#include "xolotl/models/qwen35/session_room.hpp"

namespace xolotl::models::qwen35 {

/// --vram-reserve-mib on this model: given as it is, none when unset (program/flag_rules.hpp).
program::VramReserve vram_reserve(const model::LoadRequest& req);

/// The pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata).
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);

/// The device bytes a weight takes: its payload in its card's weight block, 256-byte aligned.
uint64_t weight_bytes(const TensorInfo& t);

/// Whether the load places tensor `name` on a card: the layers [lo, hi), and with lo == 0 the head and the drafter in use.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi);

/// The dense stack's options for a run of these flags (the drafter the pack carries, when drafting).
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, bool vision, const std::string& kv,
                           int64_t kv_resident, bool prefer_mtp = false);

/// The pack's weight bytes of each layer (its blk.N tensors).
std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers);

/// What a split keeps free on card `card`: a margin on every card, and the reserve beside it on the main card.
uint64_t split_keep(size_t card, int reserve_mib);

/// What a split divides, from the pack's bytes per layer, with each card's room.
model::SplitSpec plan_pack(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                           const std::vector<uint64_t>& free, int reserve_mib);

/// The rope scaling of the run and the longest context it reaches.
bool run_rope(const GgufFile& gg, dense::Geometry& g, const model::RopeFlags& rope, int64_t max_context, int64_t& longest,
              std::string& err);

}  // namespace xolotl::models::qwen35
