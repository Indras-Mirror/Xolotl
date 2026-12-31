#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace xolotl::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;
    std::span<const int64_t> bytes, room;   // experts of several sizes: each expert's bytes and each slot's (constant for a run)

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(input.usage.size());
        vict_.reserve(input.usage.size());
        once_.reserve(input.usage.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (u >= once_bar && !input.on_peer(i)) once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

    // Experts of several sizes on one card: a slot takes any layer's expert it has room for.  `across` pairs the ranks and
    // `by_layer` stays inside a layer; with sized slots both would drop most pairs, the hot expert being larger than the
    // cold one's slot.  Here each candidate looks for its own victim: the least CPU work given up, then the tightest slot.
    // What a miss costs is the bytes the CPU reads, so both sides are weighed as routing times bytes.
    bool sized(const SwapRankInput& input, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float bar = 3.0f, margin = 2.5f, waste = 0.3f;
        swaps.clear();
        cand_.clear();
        open_.clear();
        for (int32_t l = 0; l < input.layers; ++l)
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = (size_t) l * input.experts + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (const int32_t s = input.res[i]; s >= 0) {
                    if ((size_t) s < input.room.size()) open_.push_back({u, u * (float) input.bytes[i], input.room[(size_t) s], l, e});
                } else if (u >= bar) cand_.push_back({u * (float) input.bytes[i], input.profile[i], l, e});
            }
        const size_t want = std::max(cap, saturation), looks = 2 * want;   // looks: a round's work stays bounded
        sort_prefix(cand_, std::min(cand_.size(), looks), better);
        size_t found = 0;
        float no_use = -1.0f;      // a search that failed: a colder expert of the same size or more fails too
        int64_t no_bytes = 0;
        for (size_t k = 0; k < std::min(cand_.size(), looks) && found < want; ++k) {
            const Entry& c = cand_[k];
            const size_t i = (size_t) c.layer * input.experts + c.expert;
            const int64_t need = input.bytes[i];
            const float u = input.usage[i];
            if (no_use >= u && need >= no_bytes) continue;
            Open* best = nullptr;
            float cost = 0.0f;
            for (Open& v : open_) {
                if (v.room < need || v.usage + margin > u) continue;
                const float x = v.load + waste * (float) (v.room - need);
                if (best == nullptr || x < cost) { best = &v; cost = x; }
            }
            if (best == nullptr) { no_use = u; no_bytes = need; continue; }
            if (best->load >= c.usage) continue;   // c.usage: the candidate's routing times bytes
            if (found++ < cap) swaps.push_back({u - best->usage, c.layer, c.expert, best->expert, best->layer});
            best->room = -1;       // taken
        }
        return found >= saturation;
    }

private:
    struct Open { float usage, load; int64_t room; int32_t layer, expert; };
    std::vector<Open> open_;
    struct Entry { float usage; int32_t rank, layer, expert; };
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

}  // namespace xolotl::models::qwen4exp::serve
