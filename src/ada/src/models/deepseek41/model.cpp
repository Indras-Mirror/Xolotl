// src/models/deepseek41/model.cpp - loads a DeepSeek-V4.1 pack onto the GPU.
#include "xolotl/models/vram_reserve.hpp"
#include "xolotl/program/flag_rules.hpp"
#include "xolotl/core/device.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/core/expert_tier.hpp"
#include "xolotl/core/tier_policy.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/log.hpp"
#include "xolotl/model/pack_json.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"

#include "xolotl/artifact/dequant.hpp"
#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/ggml/ggml.h"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/q6k_vhead.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/session.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "models/deepseek41/vhead_policy.hpp"

#include <cuda_runtime.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include <numeric>

namespace xolotl::models::deepseek41 {

namespace {

// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that recur over hundreds of
// tokens keep their slots through runs of experts that come once (core::ExpertTierSpec::victim_half_life; a prompt clears
// the counts, session_prompt.cpp)
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting (core::ExpertTierSpec::admit_margin)
constexpr int kAdmitMargin = 2;
// windows after which a lookup counts half (core::ExpertTierSpec::keep_windows): recorded texts miss a tenth to a fifth less than with the
// counts above
constexpr float kKeepWindows = 8;
// The 40 MoE layers' decode routing demand: damped 0.5 + 0.5 * ratio and mean-normalized to 1.000. Early layers (0-2),
// the midpoint layers (19, 23), and the final layers (37-39) receive more main-card copies than quiet valleys (6-10, 24-29).
constexpr float kLayerSlotWeights[40] = {
    1.259f, 1.213f, 1.133f, 1.030f, 1.083f, 1.019f, 0.905f, 0.902f,
    0.927f, 0.878f, 0.889f, 0.946f, 0.992f, 1.065f, 0.921f, 1.098f,
    0.911f, 0.966f, 0.964f, 1.248f, 0.962f, 0.986f, 0.958f, 1.186f,
    0.885f, 0.868f, 0.892f, 1.036f, 0.874f, 0.899f, 0.962f, 0.949f,
    0.956f, 0.980f, 1.012f, 0.989f, 1.017f, 1.070f, 1.076f, 1.096f,
};

// ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)

// what a card holds for a forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

/// The device bytes of the layer's window ring and compressed caches at `positions` (ops_kernels.cpp's allocations).
uint64_t layer_cache_bytes(const Geometry& g, int il, int64_t positions, CacheFormat f) {
    uint64_t bytes = (uint64_t) kWindowSlots * (uint64_t) win_row_bytes(f);   // its window ring
    const int ratio = g.compress_ratio[(size_t) il];
    if (ratio == 0) return bytes;
    if (ctxp::owns_cache(il, ratio)) {   // the caches, the compressor's partial-group state and its workspace
        const uint64_t rows = ctxp::cache_rows(positions, ratio);
        bytes += rows * (ctxp::latent_row_bytes(f) + ctxp::index_row_bytes(f));
        bytes += 2ull * (uint64_t) ratio * kLatent * 4 + compress_workspace_bytes();
    }
    return bytes;
}

// The drafter's MXFP4 tensor type (its block geometry: dspark_kernels.hpp).
constexpr int kMxfp4 = 39;

}  // namespace

uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return 0;
    const bool widen = t.type == 30 && name.find("ffn_gate_inp.weight") != std::string::npos;
    return widen ? t.bytes * 2 : t.bytes;
}

bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return true;   // the pack carries none
    const std::string ranking = dspark_ranking_path(profile_dir);
    uint64_t rbytes = 0;
    int keep = draft_experts > 0 && !ranking.empty() && platform::file_size(ranking, rbytes) && rbytes > 0 ? draft_experts : 0;
    try {
        GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        if (dspark_file_is_trimmed(g)) keep = 0;   // it is counted as it is
        for (const TensorInfo& t : g.tensors()) {
            uint64_t b = t.type == kMxfp4 ? t.elements() / (uint64_t) kMxfp4BlockElems * (uint64_t) kMxfp4BlockBytes : tensor_payload_bytes(t);
            if (keep > 0 && t.name.find("_exps.") != std::string::npos && !t.shape.empty() && t.shape.back() > (uint64_t) keep)
                b = b / t.shape.back() * (uint64_t) keep;
            bytes += b + (t.type == kMxfp4 ? (uint64_t) kMxfp4Pad : 0);
        }
    } catch (const std::exception& e) {
        err = std::string("the drafter's section: ") + e.what();
        return false;
    }
    return true;
}

DsModel::~DsModel() {
    if (vhead_proxy_ || vhead_ws_) {
        core::OnDevice here(card_device(head_card()));
        if (vhead_proxy_) cudaFree(vhead_proxy_);
        if (vhead_ws_) cudaFree(vhead_ws_);
    }
    for (size_t l = 0; l < abl_.size(); ++l) {
        if (!abl_[l].q) continue;
        core::OnDevice here(card_device(card_of((int) l)));
        cudaFree(const_cast<float*>(abl_[l].q));
    }
    for (auto& [name, t] : dev_) {
        if (!t.ptr) continue;
        core::OnDevice here(t.device);
        cudaFree(t.ptr);
    }
    if (embd_fd_ >= 0) platform::close_fd(embd_fd_);
    if (experts_fd_ >= 0) platform::close_fd(experts_fd_);
}

bool DsModel::load(core::LoadPlan& plan, bool ple_ram, std::string& err) {
    // dense tensors to the device; the token embedding and the Engram table stay in the file
    uint64_t total = 0;
    const int dense_file = plan.file_fd(embd_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") continue;
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        // the router reads its gate as F32; BF16 widens exactly (the compressor and indexer kernels read BF16)
        const bool widen = t.type == 30 && name.find("ffn_gate_inp.weight") != std::string::npos;
        if (widen) {
            d.type = 0;
            d.bytes = t.bytes * 2;
        }
        // the card of a split runs the tensor's layer (the global tensors and the head ride with the head card)
        const int tl = model::pack_json::tensor_layer(name);
        d.device = card_device(tl >= 0 ? card_of(tl) : head_card());
        core::OnDevice here(d.device);
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = dense_file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = d.device;
        it.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        plan.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    xolotl::log::info("xolotl deepseek41", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(),
                 (double) total / (1024.0 * 1024.0 * 1024.0));

    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        // under --ple-io ram its RAM is taken and held here, before the context and the tier are sized, and its bytes
        // are a part of the start's one pass
        if (!e.path2.empty()) {
            if (ple_ram) {
                err = "--ple-io ram: this pack's Engram tables are in files of their own; direct reads them";
                return false;
            }
            if (!engram_->open(e.path, e.file_offset, e.rows1, 256, 1 << 20, err, e.row_bytes) ||
                !engram_->open_rest(e.path2, e.file_offset2, e.rows - e.rows1, err))
                return false;
        } else if (ple_ram) {
            if (!engram_ram_.open(e.path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else if (!engram_->open(e.path, e.file_offset, e.rows, 256, 1 << 20, err, e.row_bytes)) {
            return false;
        }
    }
    return true;
}

bool DsModel::load_ablation(const std::string& file, std::string& err) {
    const Geometry& g = pack_.geo;
    kernels::AblFile af;
    if (!kernels::read_abl(file, g.n_layers, g.n_embd, af, err)) return false;
    abl_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        const kernels::AblFile::Layer& L = af.layers[(size_t) l];
        if (L.k == 0) continue;
        core::OnDevice here(card_device(card_of(l)));
        void* q = nullptr;
        if (cudaMalloc(&q, L.q.size() * 4) != cudaSuccess || cudaMemcpy(q, L.q.data(), L.q.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory for the ablation";
            return false;
        }
        abl_[(size_t) l] = {(const float*) q, L.k, L.s0, L.s1};
    }
    xolotl::log::info("xolotl deepseek41", "ablation: %s", af.summary.c_str());
    return true;
}

// FILE[:SCALE] (SCALE: the strength of a request that names none, 1 when absent): "STR1", int32 n_embd, int32 n_layers, then per layer int32 on and, when on, n_embd floats.
bool DsModel::load_steering(const std::string& spec, std::string& err) {
    const Geometry& g = pack_.geo;
    std::string path = spec;
    float scale = 1.0f;
    if (const size_t c = spec.rfind(':'); c != std::string::npos && c + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + c + 1, &end);
        if (end && *end == '\0') scale = v, path = spec.substr(0, c);
    }
    std::ifstream f(path, std::ios::binary);
    char magic[4] = {};
    int32_t n = 0, nl = 0;
    const auto rd = [&](void* p, size_t b) { return (bool) f.read((char*) p, (std::streamsize) b); };
    if (!f || !rd(magic, 4) || std::memcmp(magic, "STR1", 4) != 0 || !rd(&n, 4) || !rd(&nl, 4) || n != (int32_t) g.n_embd || nl != (int32_t) g.n_layers) {
        err = path + ": not a steering file for this model";
        return false;
    }
    const bool live = !steer_spec_.empty();   // every layer keeps a buffer, zeros where the file has none, so a change is a copy
    if (steer_.empty()) steer_.assign((size_t) nl, nullptr);
    // the whole file is checked before anything on the cards changes: a half-written one leaves the last values in place
    std::vector<std::vector<float>> rows((size_t) nl);
    std::vector<float> v((size_t) n);
    int count = 0;
    for (int l = 0; l < nl; ++l) {
        int32_t on = 0;
        if (!rd(&on, 4) || (on && !rd(v.data(), v.size() * 4))) {
            err = path + ": ends inside layer " + std::to_string(l);
            return false;
        }
        if (!on) continue;
        rows[(size_t) l] = v;
        ++count;
    }
    for (int l = 0; l < nl; ++l) {
        std::vector<float>& r = rows[(size_t) l];
        if (r.empty() && !live) continue;
        if (r.empty()) r.assign((size_t) n, 0.0f);
        core::OnDevice here(card_device(card_of(l)));
        void* p = (void*) steer_[(size_t) l];
        if (!p && cudaMalloc(&p, r.size() * 4) != cudaSuccess) {
            err = "out of device memory for the steering vectors";
            return false;
        }
        steer_[(size_t) l] = (const float*) p;
        if (cudaMemcpy(p, r.data(), r.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "the steering vectors could not be copied to the card";
            return false;
        }
    }
    steer_scale_ = scale;
    xolotl::log::info("xolotl deepseek41", "steering: %s x%g on %d of %d layers' attention output", path.c_str(), scale, count, nl);
    return true;
}

static long long changed_at(const std::string& spec) {
    struct stat st {};
    if (::stat(spec.c_str(), &st) == 0) return (long long) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec;
    const size_t c = spec.rfind(':');   // FILE:SCALE
    if (c != std::string::npos && ::stat(spec.substr(0, c).c_str(), &st) == 0) return (long long) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec;
    return 0;
}

void DsModel::refresh_steering() {
    if (steer_spec_.empty()) return;
    const long long now = changed_at(steer_spec_);
    if (now == 0 || now == steer_stamp_) return;
    std::string err;
    if (load_steering(steer_spec_, err)) steer_stamp_ = now;
    else xolotl::log::warn("xolotl deepseek41", "steering not changed: %s", err.c_str());
}

void DsModel::refresh_expert_bias() {
    const char* path = std::getenv("XOLOTL_EXPERT_BIAS");
    if (!path || !*path) return;
    const long long now = changed_at(path);
    if (now == bias_stamp_ || (now == 0 && bias_stamp_ < 0)) return;
    const int nl = pack_.geo.n_layers, ne = pack_.geo.n_expert;
    std::vector<float> add((size_t) nl * (size_t) ne, 0.0f);
    if (now != 0) {
        std::FILE* f = std::fopen(path, "rb");
        char magic[4] = {};
        int32_t dim[2] = {};
        const bool ok = f && std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "KEP1", 4) == 0 && std::fread(dim, 4, 2, f) == 2 &&
                        dim[0] == nl && dim[1] == ne && std::fread(add.data(), 4, add.size(), f) == add.size();
        if (f) std::fclose(f);
        if (!ok) {
            xolotl::log::warn("xolotl deepseek41", "expert bias not changed: %s is not a KEP1 file of %d x %d values", path, nl, ne);
            return;
        }
    }
    int out = 0;
    for (int l = 0; l < nl; ++l)
        for (const char* suffix : {"exp_probs_b.bias", "exp_probs_b_vl.bias"}) {
            const std::string name = "blk." + std::to_string(l) + "." + suffix;
            const auto it = dev_.find(name);
            if (it == dev_.end()) continue;
            core::OnDevice here(it->second.device);
            std::vector<float>& own = bias_own_[name];
            if (own.empty()) {
                own.resize((size_t) ne);
                if (it->second.bytes != own.size() * 4 || cudaMemcpy(own.data(), it->second.ptr, own.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    xolotl::log::warn("xolotl deepseek41", "expert bias: %s cannot be read", name.c_str());
                    own.clear();
                    return;
                }
            }
            std::vector<float> v = own;
            for (int e = 0; e < ne; ++e) v[(size_t) e] += add[(size_t) l * (size_t) ne + (size_t) e];
            if (suffix[11] == '.')
                for (int e = 0; e < ne; ++e) out += add[(size_t) l * (size_t) ne + (size_t) e] <= -1000.0f;
            if (cudaMemcpy(it->second.ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                xolotl::log::warn("xolotl deepseek41", "expert bias: %s cannot be written", name.c_str());
                return;
            }
        }
    bias_stamp_ = now;
    xolotl::log::info("xolotl deepseek41", "expert bias: %s, %.1f of %d experts a layer out of the selection", now ? path : "the pack's own", (double) out / nl, ne);
}

int64_t DsModel::ctxp_default() { return ctxp::kLegacyContext; }

static std::vector<int> cache_ratios(const Geometry& g) {
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ratios;
}

uint64_t DsModel::context_bytes() const { return ctxp::context_bytes(context(), cache_ratios(pack_.geo), cache_format_); }

uint64_t DsModel::context_bytes(int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_of(il) == card && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ctxp::context_bytes(context(), ratios, cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed) const {
    return prefillp::keep_positions(backed, cache_ratios(pack_.geo), cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed, int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_of(il) == card && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return prefillp::keep_positions(backed, ratios, cache_format_);
}

core::ExpertTierSpec DsModel::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "xolotl deepseek41";
    s.name = "deepseek41";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = g.clamp_exp[(size_t) l];
        if (e.has_per_expert()) {
            tl.expert_gu_type = e.expert_gu_type;
            tl.expert_up_type = e.expert_gu_type;
            tl.expert_d_type = e.expert_d_type;
            tl.expert_offset = e.expert_off;
            tl.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(tl));
        s.share_stride = std::max<uint64_t>(s.share_stride, staged_stride(e));
    }
    s.path = pack_.experts_range.path;
    s.fd = experts_fd();
    s.range = pack_.experts_range;
    if (cards() == 1) {
        s.gpus = gpus_;
    } else {   // the card of a split runs its own tier alone: no peers, its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = diag_tier_ram_;
    s.diag_tier_vram = diag_tier_vram_;
    s.diag_tier_frozen = tiers_.diag_tier_frozen;
    s.route_tail_skip = tiers_.route.tail_skip;
    s.route_prior = tiers_.route.prior;
    s.vram_reserve_mib = tiers_.vram_reserve_mib;
    s.kv_floor_bytes = kv_pool_[(size_t) card].reservoir.floor_bytes();   // held before the tier opens (plan)
    s.kv_floor_one_conv = kv_pool_[(size_t) card].floor_one_conv;
    s.peer_reserve_mib = tiers_.peer_reserve_mib;
    s.peer_reserves_mib = tiers_.peer_reserves_mib;
    s.expert_cache = tiers_.expert_cache;
    s.resident_budget = tiers_.resident_budget;
    if (cards() == 1) {
        s.pool_workers = tiers_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join
        const kernels::cpu::PoolAffinity aff =
            tiers_.pool_affinity_given ? tiers_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(tiers_.pool_workers, tiers_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = tiers_.pool_affinity;
    s.pool_affinity_given = tiers_.pool_affinity_given;
    // the profile ranks the 40 layers; a split card's tier holds a slice of them and takes its slice of the ranking
    s.expert_profile = tiers_.expert_profile;
    if (cards() > 1) {
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = lo;
    }
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.keep_windows = kKeepWindows;
    s.admit_margin = kAdmitMargin;
    s.lend_segment = 128ull << 20;
    s.least_homes = g.n_used;
    if (file_window_ && card == 0) {   // experts lie in the drive's window while no prompt reads
        s.lend_tail = file_window_->handle;
        s.lend_tail_bytes = file_window_->bytes;
        s.lend_tail_beyond = file_window_->decode_bytes;
        if (const FileWindow& w = *file_window_; w.decode_bytes) s.drive = {w.dma + w.bytes, w.dev + w.bytes, w.decode_bytes, w.read, w.flush};
    }
    if (g.n_layers == 40 && s.n_expert == 384 && lo >= 0 && n > 0 && lo + n <= 40)
        s.layer_weights.assign(kLayerSlotWeights + lo, kLayerSlotWeights + lo + n);
    // Non-evicting flat byte-packed PCIe fetch scratch (~80 MiB/bank, 2 double-buffered banks allocated in attach()
    // strictly from post-slot headroom so permanent VRAM slots per layer are never reduced).
    uint64_t max_layer_blob = 0;
    for (const auto& tl : s.layers) max_layer_blob = std::max(max_layer_blob, tl.blob_bytes);
    s.guessed = true;
    if (max_layer_blob > 0)
        s.fetch_scratch = (int) std::clamp<uint64_t>((80ull << 20) / max_layer_blob, 6ull, 12ull);
    s.ring_pieces = prefillp::kRingPieces;
    s.share_max_tokens = prefillp::kTierChunk;
    // EXL3/STQ packs skip MMQ PeerShare and instead run parallel STQ peer prefill when a peer card has headroom.
    bool has_stq_layer = false;
    uint64_t max_stq_blob = 0;
    auto is_stq_type = [](int t) {
        return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
    };
    for (const auto& tl : s.layers) {
        bool layer_stq = is_stq_type(tl.gu_type) || is_stq_type(tl.d_type);
        if (!layer_stq) {
            for (int t : tl.expert_gu_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) {
            for (int t : tl.expert_d_type)
                if (is_stq_type(t)) { layer_stq = true; break; }
        }
        if (!layer_stq) continue;
        has_stq_layer = true;
        max_stq_blob = std::max(max_stq_blob, tl.blob_bytes);
        for (uint64_t b : tl.expert_bytes) max_stq_blob = std::max(max_stq_blob, b);
    }
    if (has_stq_layer) s.ring_pieces = file_window_ ? 0 : prefillp::kStqRingPieces;
    if (has_stq_layer && s.share_max_tokens > 0) {
        StqPeerPrefill::Dims sp;
        sp.n_embd = g.n_embd;
        sp.n_ff = g.n_ff_exp;
        sp.max_tokens = s.share_max_tokens;
        sp.max_rows = (int64_t) s.share_max_tokens * g.n_used;
        sp.max_blob_bytes = max_stq_blob;
        s.peer_prefill_reserve_bytes = StqPeerPrefill::min_reserve_bytes(sp);
    }
    // the image encoder's cuBLAS handle takes host memory when created, so it opens before the RAM tier reads the free
    // memory, with the prompt path's buffers: the first card's tier opens them once - PromptHost::open is not
    // idempotent, a second call would overwrite its pointers and leak the first allocation - and the second card's
    // tier sizes its homes beside what the first pinned. Both cards hold back Engram RAM (locked only in attach(),
    // after both tiers size) and both can open the shared prompt ring if either keeps experts in the file; warm_token_table
    // runs only once every card's tier reports 0 file-backed experts.
    if (card == 0) {
        s.host.open = [this](std::string& err) {
            if (tiers_.vision && !vision_blas().open(err)) return false;
            if (gpus_.mode == program::GpuMode::Peer && !gpus_.peers().empty()) prompt_host_.peer_ahead_bytes = prefillp::kPeerAheadBytes;
            return prompt_host_.open(*this, 0, sessions(), tiers_.vision, err);
        };
        s.host.bytes = [this] { return prompt_host_.bytes() + (engram_ ? engram_->ram_bytes() : 0); };
    }
    s.host.set_ring = [this](int pieces, std::string& err) {
        if (pieces <= prompt_host_.ring_pieces) return true;
        return prompt_host_.set_ring(pieces, err);
    };
    s.host.ram_only = [this, card] {
        split_ram_only_mask_ |= (1u << card);
        const uint32_t all = (1u << cards()) - 1u;
        if ((split_ram_only_mask_ & all) == all) warm_token_table();
    };
    return s;
}

prefillp::Dims DsModel::prompt_dims() const {
    const Geometry& g = pack_.geo;
    prefillp::Dims d;
    d.n_embd = g.n_embd;
    d.n_used = g.n_used;
    d.n_expert = g.n_expert;
    d.n_ff_exp = g.n_ff_exp;
    d.engram_cols = (int64_t) pack_.engram.hash.n_cols() * 256;
    d.engram_row_bytes = (uint64_t) pack_.engram.hash.n_cols() * pack_.engram.row_bytes;
    bool has_stq = false;
    auto is_stq_or_exl3 = [](int t) {
        return xolotl::kernels::cpu::exl3_supported(t) || xolotl::kernels::cpu::stq_pair_supported(t);
    };
    for (const ExpertLayer& e : pack_.experts) {
        d.expert_blob_bytes = std::max<uint64_t>(d.expert_blob_bytes, e.blob_bytes);
        if (is_stq_or_exl3(e.gu_type) || is_stq_or_exl3(e.d_type)) has_stq = true;
        for (int t : e.expert_gu_type)
            if (is_stq_or_exl3(t)) { has_stq = true; break; }
        if (!has_stq)
            for (int t : e.expert_d_type)
                if (is_stq_or_exl3(t)) { has_stq = true; break; }
    }
    if (has_stq) {
        // double-buffered FP16 gate/up [2*n_ff, n_embd] + down [n_embd, n_ff] + 32 MiB cuBLAS room
        d.stq_dq_bytes = 2ull * (3ull * (uint64_t) g.n_embd * (uint64_t) g.n_ff_exp * 2ull) + (32ull << 20);
    }
    // One card reads an EXL3 / STQ pack in the widest chunks: each brings nearly all the experts over the link again, whatever its length, so fewer
    // are faster. The answers move a little more than between two runs; XOLOTL_PROMPT_CHUNK=16384 is the narrower chunk.
    if (std::all_of(pack_.experts.begin(), pack_.experts.end(), [](const ExpertLayer& e) { return layer_is_exl3(e); }) && cards() == 1 && g.n_embd % 4 == 0) {
        static const int most = [] { const char* e = std::getenv("XOLOTL_PROMPT_CHUNK"); return e && *e ? std::atoi(e) : prefillp::kMaxChunk; }();
        d.max_chunk = prefillp::kMaxChunk;
        while (d.max_chunk > most && prefillp::smaller_chunk(d.max_chunk) >= prefillp::kGridChunk) d.max_chunk = prefillp::smaller_chunk(d.max_chunk);
    }
    d.attn_fixed_bytes = attn_batch_fixed_bytes(cache_format_);
    d.attn_token_bytes = attn_batch_token_bytes();
    return d;
}

bool DsModel::resolve_context(int64_t requested, std::string& err) {
    const Geometry& g = pack_.geo;
    std::string note;
    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and
    // the run takes what both cards agree on (--diag-gpu-same puts both parts on one card, which sizes as a single card does)
    if (cards() == 2 && !gpus_.diag_same) {
        int64_t least = 0;
        for (int c = 0; c < 2; ++c) {
            std::vector<int> ratios;
            for (int il = 0; il < g.n_layers; ++il)
                if (card_of(il) == c && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
            core::OnDevice here(card_device(c));
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = "deepseek41: cannot query the free device memory: " + why;
                return false;
            }
            const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
            if (!p.error.empty()) {
                err = "deepseek41: card " + std::to_string(c) + ": " + p.error;
                return false;
            }
            if (!p.note.empty()) xolotl::log::info("xolotl deepseek41", "card %d: %s", c, p.note.c_str());
            least = least == 0 ? p.context : std::min(least, p.context);
        }
        ctx_ = least;
    } else {
        const std::vector<int> ratios = cache_ratios(g);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = "deepseek41: cannot query the free device memory: " + why;
            return false;
        }
        const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
        if (!p.error.empty()) {
            err = "deepseek41: " + p.error;
            return false;
        }
        ctx_ = p.context;
        note = p.note;
    }
    if (ctx_ < ctxp::kMinContext) {
        err = "deepseek41: the context the cards agree on is below " + std::to_string(ctxp::kMinContext) + " tokens";
        return false;
    }
    const uint64_t full = context_bytes();
    const uint64_t backed = ctxp::context_bytes(0, cache_ratios(g), cache_format_);
    context_room_ = full > backed ? full - backed : 0;
    core::LoadProgress::kv(core::LoadProgress::cuda(0), backed, ctx_);
    xolotl::log::info("xolotl deepseek41", "context %lld tokens (caches of a full context: %.2f GiB, --kv %s)%s%s%s", (long long) ctx_,
                 (double) full / (1024.0 * 1024.0 * 1024.0), cache_format_ == CacheFormat::Fp8 ? "fp8" : "fp16",
                 cards() > 1 ? " (per card where they stand)" : "",
                 note.empty() ? "" : "; ", note.c_str());
    return true;
}

const DevTensor* DsModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool DsModel::embedding_row(int32_t token, float* out, std::string& err) const {
    const TensorRef* t = pack_.find("token_embd.weight");
    if (!t || (t->type != 14 && t->type != 13 && t->type != 8 && t->type != 30) || t->shape.size() != 2) {
        err = "token_embd.weight is missing or not Q5_K, Q6_K, Q8_0 or BF16";
        return false;
    }
    const uint64_t n_embd = t->shape[0];
    if (token < 0 || (uint64_t) token >= t->shape[1]) {
        err = "token id out of range";
        return false;
    }
    const bool q8 = t->type == 8, bf16 = t->type == 30;
    const uint64_t q5_block = 176;
    const uint64_t row_bytes = bf16 ? n_embd * 2 : q8 ? n_embd / 32 * 34 : n_embd / 256 * (t->type == 13 ? q5_block : 210);
    std::vector<uint8_t> row(row_bytes);
    if (!platform::pread_all(embd_fd_, row.data(), row_bytes, t->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read the embedding row";
        return false;
    }
    if (bf16) {
        for (uint64_t i = 0; i < n_embd; ++i) {
            const uint32_t bits = (uint32_t) (row[2 * i] | (uint32_t) row[2 * i + 1] << 8) << 16;
            std::memcpy(out + i, &bits, 4);
        }
    } else if (q8) {
        for (uint64_t b = 0; b < n_embd / 32; ++b) dequantize_q8_0(row.data() + b * 34, out + b * 32);
    } else if (t->type == 13) {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q5_K(row.data() + b * q5_block, out + b * 256);
    } else {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q6_K(row.data() + b * 210, out + b * 256);
    }
    return true;
}

void DsModel::warm_token_table() const {
    if (const TensorRef* t = pack_.find("token_embd.weight")) platform::advise_willneed(embd_fd_, t->offset, t->bytes);
}

bool DsModel::open_mmproj(vision::Mmproj& mp, std::string& err) const {
    if (pack_.vision.empty() || pack_.vision.bytes == 0) {
        err = "this pack carries no vision projector (convert with --mmproj)";
        return false;
    }
    return mp.open(pack_.vision, err, "deepseek41v");
}

model::SplitSpec DsModel::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    // the cut is planned at the context the run will size: --max-context, or the shared default; a layer's ring and caches
    // count for one conversation (the slots beside it take theirs from each card's KV pool as they run)
    const int64_t want = req_ && req_->max_context > 0 ? req_->max_context : ctxp_default();
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
        bytes += layer_cache_bytes(g, l, want, cache_format_);
        s.layer.push_back(bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors, the decode indexer workspace,
    // the drafter on its card, and the prompt buffers' floor on both
    uint64_t head_side = 0;
    uint64_t card0_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            head_side += tensor_dev_bytes(name, t);
    const uint64_t ws_bytes = ctxp::workspace_bytes(want);
    split_dsp_head_ = split_dsp_card0_ = 0;
    if (req_ && req_->draft && !pack_.dspark.empty()) {
        uint64_t dsp = 0;
        std::string derr;
        if (dspark_weight_bytes(pack_, req_->draft_experts, req_->profile_dir, dsp, derr)) {
            // on the head card the drafter reads its output matrix in place, on card 0 it carries a copy (dspark_load.cpp)
            split_dsp_head_ = dsp + kDrafterScratch;
            const TensorRef* ow = pack_.find("output.weight");
            split_dsp_card0_ = split_dsp_head_ + (ow ? ow->bytes : 0);
            if (req_->drafter_device >= 0 && c.cards.size() == 2 &&
                req_->drafter_device == c.cards[0].device && req_->drafter_device != c.cards[1].device) {
                card0_side += split_dsp_card0_;
            } else if (req_->drafter_device < 0 ||
                       (c.cards.size() == 2 && req_->drafter_device == c.cards[1].device)) {
                head_side += split_dsp_head_;
            }
        } else
            xolotl::log::warn("xolotl deepseek41", "the drafter's bytes cannot be counted: %s", derr.c_str());
    }
    s.fixed = {kSplitPromptFloor + ws_bytes + card0_side, kSplitPromptFloor + ws_bytes + head_side};
    split_room_.clear();
    uint64_t room_total = 0;
    for (const model::GpuCards::Card& card : c.cards) {
        core::OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = xolotl::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        split_room_.push_back(r);
        room_total += r;
    }
    s.room = split_room_;
    split_spec_ = s;   // mandatory non-expert bytes: split_place validates snapped cuts against these, not optional experts
    // Weight each routed-expert layer by its share of both cards' leftover expert VRAM for automatic cuts:
    // otherwise head_side (head + drafter) exceeds half the non-expert bytes and leaves card 1 with zero layers.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    int n_moe = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        if ((size_t) l < pack_.experts.size() && pack_.experts[(size_t) l].blob_bytes > 0) ++n_moe;
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && n_moe > 0 && room_total > base_total) {
        const uint64_t per_moe = (room_total - base_total) * 3 / 4 / (uint64_t) n_moe;
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            if (full_e > 0) s.layer[(size_t) l] += std::min(per_moe, full_e);
        }
    }
    return s;
}

bool DsModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    const int wanted = cut.first[1];
    // A layer reads its kv source's and index source's caches through device pointers (ops_kernels.cpp), which stand on
    // the card that runs the layer that owns them: the only cuts whose cards read nothing across are the kv-source
    // layers themselves (context_policy.hpp's split_cuts).
    const std::vector<int> cuts = ctxp::split_cuts(g.n_layers);
    if (cuts.empty()) {   // a pack that ends at its last cache layer cannot divide between cards at all
        err = "gpu-mode split: " + std::to_string(g.n_layers) + " layers leave no cut between the cache layers";
        return false;
    }
    // What each card would hold at a cut, from the spec split_spec kept; `fits` compares that with the room the cards had.
    const auto count = [&](int at, uint64_t need[2]) {
        need[0] = split_spec_.fixed.empty() ? 0 : split_spec_.fixed[0];
        need[1] = split_spec_.fixed.size() < 2 ? 0 : split_spec_.fixed[1];
        for (int l = 0; l < g.n_layers; ++l) need[l >= at] += split_spec_.layer[(size_t) l];
    };
    const bool same_dev = gpus_.diag_same || (devices.size() > 1 && devices[0] == devices[1]);
    const auto fits = [&](const uint64_t need[2]) {
        if (same_dev) return split_room_.empty() || need[0] + need[1] <= split_room_[0];
        for (int c = 0; c < 2; ++c)
            if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) return false;
        return true;
    };
    // The approved cut stands when it is a valid boundary; else the snap tries the boundaries nearest to it (equal
    // distance: the smaller first) and takes the first whose re-count fits both cards' room.
    std::vector<int> order = cuts;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int da = std::abs(a - wanted), db = std::abs(b - wanted);
        return da != db ? da < db : a < b;
    });
    int cut_l = wanted;
    uint64_t need[2] = {0, 0};
    bool counted = false;   // `need` counts the bytes for cut_l, as this cut sees them
    if (std::find(cuts.begin(), cuts.end(), wanted) == cuts.end()) {
        cut_l = order.front();   // no byte was counted to choose between them: the nearest boundary
        if (!split_spec_.layer.empty()) {   // the driver approved its cut against its own bytes: re-count the snapped ones
            for (int at : order) {
                count(at, need);
                if (!fits(need)) continue;
                cut_l = at;
                counted = true;
                break;
            }
            if (!counted) {   // no boundary fits: the nearest one gives the refusal its numbers
                cut_l = order.front();
                count(cut_l, need);
                for (int c = 0; c < 2; ++c)
                    if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) {
                        err = "gpu-mode split: no cut between the cache layers fits both cards: before layer " +
                              std::to_string(cut_l) + ", card " + std::to_string(c) + " holds " + model::gib(need[c]) +
                              " and has only " + model::gib(split_room_[(size_t) c]);
                        return false;
                    }
            }
        }
    }
    if (cut_l != wanted)
        xolotl::log::info("xolotl deepseek41", "layer split: the cut moved from layer %d to %d: every card runs the layers that read its own caches",
                          wanted, cut_l);
    // The drafter's card: honors explicit --drafter-device when set; otherwise the head card shares its output matrix
    // in place, and card 0 can take it with a copy when that leaves the larger expert slots per layer on the bottleneck
    // card. `count` gives the mandatory non-expert bytes for both snapped and unsnapped cuts consistently.
    count(cut_l, need);
    const bool forced_card0 = req_ && req_->drafter_device >= 0 && devices.size() > 1 &&
                              req_->drafter_device == devices[0] && req_->drafter_device != devices[1];
    const bool forced_card1 = req_ && req_->drafter_device >= 0 && devices.size() > 1 &&
                              req_->drafter_device == devices[1];
    const bool forced_other = req_ && req_->drafter_device >= 0 && !forced_card0 && !forced_card1;
    const uint64_t base_no_drafter[2] = {
        forced_card0 && need[0] > split_dsp_card0_ ? need[0] - split_dsp_card0_ : need[0],
        (!forced_card0 && !forced_other && need[1] > split_dsp_head_) ? need[1] - split_dsp_head_ : need[1],
    };
    std::vector<uint64_t> layer_avg_blob((size_t) g.n_layers, 0);
    for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        layer_avg_blob[(size_t) l] =
            el.has_per_expert() ? (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : el.blob_bytes;
    }
    uint64_t expert_slot_bytes[2] = {0, 0};
    ctxp::mean_expert_slot_bytes(layer_avg_blob, cut_l, expert_slot_bytes);
    const uint64_t room[2] = {split_room_.size() > 0 ? split_room_[0] : 0,
                              split_room_.size() > 1 ? split_room_[1] : 0};
    if (forced_card0)
        drafter_card_ = 0;
    else if (forced_card1 || forced_other)
        drafter_card_ = 1;
    else
        drafter_card_ = ctxp::choose_drafter_card(room, base_no_drafter, expert_slot_bytes, split_dsp_head_, split_dsp_card0_,
                                                  same_dev);
    split_need_ = {base_no_drafter[0], base_no_drafter[1]};
    if (!forced_other && split_dsp_head_ > 0) {
        if (drafter_card_ == 0) split_need_[0] += split_dsp_card0_;
        else split_need_[1] += split_dsp_head_;
    }
    cut_ = cut_l;
    second_ = devices.size() > 1 ? devices[1] : -1;
    tier_lo_[0] = 0;
    tier_n_[0] = cut_l;
    tier_lo_[1] = cut_l;
    tier_n_[1] = g.n_layers - cut_l;
    xolotl::log::info("xolotl deepseek41", "layer split: layers 0..%d on CUDA%d, %d..%d with the head on CUDA%d", cut_ - 1,
                      device_, cut_, g.n_layers - 1, second_);
    if (split_dsp_head_ > 0)
        xolotl::log::info("xolotl deepseek41", "drafter card %d (%.2f GiB beside it)", drafter_card_,
                          (double) (drafter_card_ == 0 ? split_dsp_card0_ : split_dsp_head_) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

std::string DsModel::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    const std::string tail = drafter_card_ == 0 ? (card == 0 ? ", drafter" : ", head")
                                                : (card == 0 ? "" : ", head and drafter");
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + tail;
}

std::string DsModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) {
        if (card > 1) return {};
        const int lo = card == 0 ? 0 : cut_;
        const int hi = card == 0 ? cut_ - 1 : pack_.geo.n_layers - 1;
        const std::string part = split_part((size_t) card);
        return "layers " + std::to_string(lo) + "-" + std::to_string(hi) + (part.empty() ? "" : ", " + part);
    }
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

model::Result DsModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                            std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "deepseek41: no model path"};
    if (!req.ple_io.empty() && req.ple_io != "direct" && req.ple_io != "ram")
        return {model::Status::Error, "deepseek41: --ple-io " + req.ple_io + ": direct or ram"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "deepseek41: " + err};
    path_ = req.paths.front();
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "deepseek41";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    // the grouped kernels take every layer's routed pair (and every per-expert pair in a v8 pack): refuse unsupported at load
    auto check_pair = [&](int l, int gu_t, int d_t, uint64_t want_bytes, int expert_idx) -> bool {
        const bool exl3 = xolotl::kernels::cpu::exl3_supported(gu_t) || xolotl::kernels::cpu::stq_pair_supported(gu_t);
        if (!(exl3 ? xolotl::kernels::exl3_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp)
                   : xolotl::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp))) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": no grouped expert kernels for gate/up " +
                  std::string(xolotl::ggml_type_name((uint32_t) gu_t)) + " (" + std::to_string(gu_t) +
                  "), down " + std::string(xolotl::ggml_type_name((uint32_t) d_t)) + " (" + std::to_string(d_t) + ")";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(gu_t, d_t, g.n_embd, g.n_ff_exp);
        if (want_bytes > 0 && L.bytes != want_bytes) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": expert blob size " + std::to_string(want_bytes) + " does not match layout " + std::to_string(L.bytes);
            return false;
        }
        return true;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (e.has_per_expert()) {
            for (int ex = 0; ex < g.n_expert; ++ex)
                if (!check_pair(l, e.gu_type_of(ex), e.d_type_of(ex), e.blob_size(ex), ex))
                    return {model::Status::Error, "deepseek41: " + err};
        } else {
            if (!check_pair(l, e.gu_type, e.d_type, e.blob_bytes, -1))
                return {model::Status::Error, "deepseek41: " + err};
        }
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    // each section is read from the part that holds it: the tensors of `gguf` from one, the experts from another
    embd_fd_ = platform::open_fd_utf8(pack_.gguf_path);
    experts_fd_ = platform::open_fd_utf8(pack_.experts_range.path);
    if (embd_fd_ < 0 || experts_fd_ < 0) return {model::Status::Error, "deepseek41: cannot open " + (embd_fd_ < 0 ? pack_.gguf_path : pack_.experts_range.path)};
    CacheFormat fmt = CacheFormat::Fp8;
    if (!req.kv.empty() && !ctxp::cache_format(req.kv, fmt)) return {model::Status::Error, "deepseek41: --kv " + req.kv + ": fp8 or fp16"};
    set_cache_format(fmt);
    set_diag_dump(req.diag_dump);
    set_diag_tier(req.diag_tier_ram, req.diag_tier_vram);
    set_tiers(req);
    {
        const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
        program::log_vram_reserve("xolotl deepseek41", reserve);
        tiers_.vram_reserve_mib = reserve.mib;
    }
    gpus_ = req.gpus;
    drafter_card_ = 0;
    split_dsp_head_ = split_dsp_card0_ = 0;
    split_need_.clear();
    split_room_.clear();
    split_spec_ = {};
    tier_lo_ = {0, 0};
    tier_n_ = {g.n_layers, g.n_layers};
    // gpu-mode split: the layer split cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "deepseek41: " + err};
    if (!load(reads, req.ple_io == "ram", err)) return {model::Status::Error, "deepseek41: " + err};
    if (!req.ablate_file.empty() && !load_ablation(req.ablate_file, err)) return {model::Status::Error, "deepseek41: " + err};
    if (const char* s = std::getenv("XOLOTL_LORA"); s && *s && !load_lora(s, err)) return {model::Status::Error, "deepseek41: " + err};
    if (const char* s = std::getenv("XOLOTL_STEER"); s && *s) {
        if (const char* live = std::getenv("XOLOTL_STEER_LIVE"); live && *live && *live != '0') steer_spec_ = s, steer_stamp_ = changed_at(s);
    }
    if (const char* s = std::getenv("XOLOTL_STEER"); s && *s && !load_steering(s, err)) return {model::Status::Error, "deepseek41: " + err};
    if (const char* s = std::getenv("XOLOTL_STEER_SKIP"); s && *s && steers()) {
        std::ifstream f(s, std::ios::binary);
        steer_skip_.assign(std::istreambuf_iterator<char>(f), {});
        if (steer_skip_.empty()) return {model::Status::Error, std::string("deepseek41: XOLOTL_STEER_SKIP: cannot read ") + s};
        xolotl::log::info("xolotl deepseek41", "steering: off for %lld tokens (%s)",
                          (long long) std::count_if(steer_skip_.begin(), steer_skip_.end(), [](uint8_t b) { return b != 0; }), s);
    }
    if (!resolve_context(req.max_context, err)) return {model::Status::Error, err};
    // before anything is sized from the free memory
    bool stq = !pack_.experts.empty();
    for (const ExpertLayer& e : pack_.experts) stq = stq && (kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type));
    uint64_t unit = 0;   // the kernels read an expert where it lies in the file: on what boundary that is
    for (const ExpertLayer& e : pack_.experts)
        for (int i = 0; i < g.n_expert; ++i) unit = std::gcd(unit, pack_.experts_range.offset + e.blob_offset(i));
    constexpr uint64_t kKernelAlign = 16;   // the widest load of the EXL3 kernels
    if (stq && unit % kKernelAlign == 0 && cards() == 1) file_window_ = open_file_window(card_device(0), pack_.experts_range.path, pack_.experts_range.offset);
    if (gpus_.mode == program::GpuMode::Peer && !gpus_.peers().empty()) {
        if (stq) card_window_ = open_card_window(card_device(0), gpus_.peers().front());
    }
    // the first session (the drafter takes its memory with it), then the KV pool and the expert tier, sized from what it
    // leaves, opened by the first session; what those share queues its reads in the start's plan. The slots beside it are
    // made once the tier is placed: the start's placement is the one-slot placement, and their own buffers come out of
    // the pool's budget
    planning_ = &reads;
    model::Result r;
    {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    // the KV pool: what the weights and the session leave each card above the reserve and one long chunk's prompt
    // workspaces, which holds a whole-context conversation (resolve_context); the tier, sized next, gives its copies
    // way to the caches as they grow
    const auto card_free = [&](int c, uint64_t& free_b) {
        core::OnDevice here(card_device(c));
        uint64_t total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) return true;
        r = {model::Status::Error, "deepseek41: cannot query the free device memory: " + why};
        return false;
    };
    for (int c = 0; r.ok() && c < cards(); ++c) {
        uint64_t free_b = 0;
        if (!card_free(c, free_b)) break;
        const uint64_t need = kv_floor_shape(c).plan.conv(context());
        uint64_t budget = 0;
        for (int ch = prefillp::kGridChunk; ch >= prefillp::kMinChunk; ch /= 2) {
            const uint64_t keep = ((uint64_t) tiers_.vram_reserve_mib << 20) +
                                  prefillp::chunk_bytes(prompt_dims(), ch, ch) + prefillp::kMargin;
            budget = free_b > keep ? free_b - keep : 0;
            if (budget >= need) break;
        }
        kv_pool_[(size_t) c].pool.set_budget(budget);
    }
    // --kv-pool full|N: each card's floor is held now, before the expert tier takes what the card has left
    // (a floor that does not fit is refused once the slots are made, with the count of tokens every card fits)
    for (int c = 0; r.ok() && c < cards() && req.kv_floor != 0; ++c) {
        core::OnDevice here(card_device(c));
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, kv_floor_shape(c), kv_pool_[(size_t) c].pool.budget(), e, true))
            r = {model::Status::Error, e};
    }
    const auto check_floors = [&] {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
        for (int c = 0; r.ok() && req.kv_floor == 0 && c < cards(); ++c) {
            core::OnDevice here(card_device(c));
            const auto why = ctxp::pool_refusal(kv_pool_[(size_t) c].pool.budget(),
                                                kv_floor_shape(c).plan.conv(1), card_device(c));
            if (!why.empty()) r = {model::Status::Error, why};
        }
    };
    // one slot: no slot's buffers come out of the budgets later, so the floors are checked before the tier opens
    if (r.ok() && req.sessions <= 1) check_floors();
    if (r.ok()) r = sessions.front()->prepare();
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {   // the slots' buffers out of the pool's budget
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = (uint64_t) (sessions.size() - 1) * slot_buffer_bytes(c);
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok() && sessions.size() > 1) check_floors();
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    return r;
}

model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, err};
    }
    // Allocate and pack the optional 2-bit Q6_K verify-head proxy strictly after expert-tier attachment so zero
    // expert slots are ever displaced and tight or partially GPU-resident cards pay 0 bytes.
    const DevTensor* head = tensor("output.weight");
    const bool q6k_head = head && head->ptr && head->type == 14 &&
                          kernels::q6k_vhead_supported((int) pack_.geo.n_embd, pack_.geo.n_vocab, 1);
    const size_t pb = q6k_head ? kernels::q6k_vproxy_bytes((int) pack_.geo.n_embd, pack_.geo.n_vocab) : 0;
    const size_t wsb = q6k_head ? kernels::q6k_vhead_scratch_bytes() : 0;
    const bool explicit_cap = tiers_.expert_cache > 0 || diag_tier_vram_ >= 0;
    const auto can_fit_vhead = [&](int card, uint64_t need_bytes) -> bool {
        if (!q6k_head || card < 0 || card >= cards()) return false;
        core::OnDevice here(card_device(card));
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const core::ExpertTier* t = shared_tier_[(size_t) card].tier.get();
        const int64_t total_exp = (int64_t) tier_n_[(size_t) card] * (int64_t) pack_.geo.n_expert;
        const core::ExpertTier::Reserve tr = tier_reserve(card);
        const core::SharedKvPool& kvp = kv_pool_[(size_t) card];
        const uint64_t kv_credit = core::policy::kv_floor_credit(
            kvp.reservoir.floor_bytes(), kvp.floor_one_conv, tr.caches, tr.copies, tr.modules);
        VheadProxyBudget b;
        b.has_q6k_head = true;
        b.explicit_tier_cap = explicit_cap;
        b.all_experts_on_gpu = (t == nullptr) || (t->gpu_slots() >= total_exp);
        b.free_bytes = free_b;
        b.free_floor = t ? t->free_floor() : ((uint64_t) tiers_.vram_reserve_mib << 20);
        // Preserve remaining KV growth room and kernel-module room beside free_floor.
        b.headroom_bytes = tr.copies > kv_credit ? tr.copies - kv_credit : 0;
        b.proxy_bytes = need_bytes;
        return vhead_proxy_fits(b);
    };
    if (q6k_head) {
        const size_t q8b = session_vhead_bytes((int) pack_.geo.n_embd);
        const uint64_t need = (uint64_t) pb + (uint64_t) wsb + (uint64_t) sessions.size() * (uint64_t) q8b;
        if (can_fit_vhead(head_card(), need)) {
            core::OnDevice here(head->device);
            if (cudaMalloc(&vhead_proxy_, pb) == cudaSuccess && cudaMalloc(&vhead_ws_, wsb) == cudaSuccess &&
                cudaMemset(vhead_ws_, 0, wsb) == cudaSuccess) {
                kernels::q6k_vproxy_pack(head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, vhead_proxy_, nullptr);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    xolotl::log::info("xolotl deepseek41", "q6k_vhead proxy: %.0f MiB on GPU %d",
                                      (double) pb / (1024.0 * 1024.0), head->device);
                    for (auto& s : sessions)
                        if (s) attach_session_vhead(*s);
                } else {
                    cudaFree(vhead_ws_);
                    cudaFree(vhead_proxy_);
                    vhead_ws_ = nullptr;
                    vhead_proxy_ = nullptr;
                    cudaGetLastError();
                }
            } else {
                if (vhead_ws_) {
                    cudaFree(vhead_ws_);
                    vhead_ws_ = nullptr;
                }
                if (vhead_proxy_) {
                    cudaFree(vhead_proxy_);
                    vhead_proxy_ = nullptr;
                }
                cudaGetLastError();
            }
        }
    }
    if (std::shared_ptr<DsparkDrafter> d = shared_drafter_.lock()) {
        const bool allow_owned = drafter_card_ != head_card() && can_fit_vhead(drafter_card_, (uint64_t) pb + (uint64_t) wsb);
        d->attach_vhead_proxy(allow_owned);
    }
    return {};
}

model::PeerHooks* DsModel::peer() const { return cut_ > 0 ? nullptr : shared_tier_[0].tier.get(); }


}  // namespace xolotl::models::deepseek41
