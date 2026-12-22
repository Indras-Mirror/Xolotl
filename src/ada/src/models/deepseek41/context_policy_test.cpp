// src/models/deepseek41/context_policy_test.cpp - the context a DeepSeek run gets from --max-context, the model's
// maximum and the free memory (host only).
#include "models/deepseek41/context_policy.hpp"

#include "xolotl/program/options.hpp"

#include <cstdio>

using namespace xolotl::models::deepseek41::ctxp;
using xolotl::models::deepseek41::CacheFormat;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

namespace {
Plan plan_context_f(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratios) {
    return plan_context(requested, native, free_bytes, ratios, xolotl::models::deepseek41::CacheFormat::Fp8);
}

// ops_kernels_internal.hpp's layer role: the kv source whose compressed rows a layer reads.
int kv_source(int il) {
    if (il < 2) return -1;
    if (il < 8) return 2;
    if (il < 14) return 8;
    if (il < 20) return 14;
    return 20;
}

/// True when a cut at `cut` leaves every card only the caches its own layers read.
bool cut_reads_own_caches(int cut, int n_layers) {
    for (int l = cut; l < n_layers; ++l)
        if (const int src = kv_source(l); src >= 0 && src < cut) return false;   // the upper card reads a lower cache
    return true;   // a lower layer's kv source is below it, so it never leaves its card
}
}  // namespace

int main() {
    CHECK(pool_refusal(0, 4096, 1).find("CUDA1") != std::string::npos);
    CHECK(!pool_refusal(4095, 4096, 0).empty());
    CHECK(pool_refusal(4096, 4096, 0).empty());
    CHECK(pool_refusal(0, 0, 0).empty());
    const std::vector<int> ratios = {2, 2, 2, 1};   // the kv-source layers 2, 8, 14 and 20
    constexpr int64_t kNative = 1048576;
    constexpr uint64_t GiB = 1ull << 30;

    // cache sizes: a packed row of 288 + 80 B, 184 B per position at ratio 2, 368 at ratio 1; fp16 rows 1024 + 256 B
    const CacheFormat F8 = CacheFormat::Fp8, F16 = CacheFormat::Fp16;
    CHECK(latent_row_bytes(F8) == 288 && index_row_bytes(F8) == 80 && latent_row_bytes(F16) == 1024 && index_row_bytes(F16) == 256);
    CHECK(cache_bytes(1000000, ratios, F8) > 3ull * 184 * 1000000 + 368ull * 1000000 - 16384);
    CHECK(cache_bytes(1000000, ratios, F8) < 3ull * 184 * 1000000 + 368ull * 1000000 + 16384);
    CHECK(cache_bytes(1000000, ratios, F16) > 3ull * 640 * 1000000 + 1280ull * 1000000 - 16384);
    CHECK(cache_bytes(1000000, ratios, F16) < 3ull * 640 * 1000000 + 1280ull * 1000000 + 16384);
    CHECK(cache_bytes(0, {}, F8) == 0);
    CHECK(cell_format(F8) == 1 && cell_format(F16) == 0);
    CacheFormat f = F16;
    CHECK(cache_format("fp8", f) && f == F8 && cache_format("fp16", f) && f == F16 && !cache_format("int8", f) &&
          !cache_format("", f));
    // fp16 caches of a full context need 3.2 GiB: refused beside 6 GiB free, a warning beside 12 GiB
    CHECK(!plan_context(kNative, kNative, 6 * GiB, ratios, F16).error.empty());
    CHECK(!plan_context(kNative, kNative, 12 * GiB, ratios, F16).note.empty());
    CHECK(owns_cache(2, 2) && owns_cache(20, 1) && !owns_cache(3, 2) && !owns_cache(2, 0));

    // the layer split's cuts: the kv-source layers below the pack's last one; a pack ending at its last cache cannot split
    CHECK(split_cuts(40) == std::vector<int>({2, 8, 14, 20}));
    CHECK(split_cuts(21) == std::vector<int>({2, 8, 14, 20}));   // cut 20: the exact 50/50 split of a 40-layer pack
    CHECK(split_cuts(20) == std::vector<int>({2, 8, 14}));       // 20 would leave the second card no layer
    CHECK(split_cuts(3) == std::vector<int>({2}));
    CHECK(split_cuts(2).empty());
    for (int n : {21, 24, 40})
        for (int cut : split_cuts(n)) CHECK(cut_reads_own_caches(cut, n));
    // a cut between the cache layers is not one: layers 21.. would read layer 20's caches on the other card
    CHECK(!cut_reads_own_caches(21, 40) && !cut_reads_own_caches(7, 40) && !cut_reads_own_caches(15, 40));

    // the drafter's card: the two placements' expert slots per layer decide, the head card wins ties
    constexpr uint64_t M = 1ull << 20;
    const auto drafter_card = [&](uint64_t r0, uint64_t r1, uint64_t b0, uint64_t b1, uint64_t e0, uint64_t e1,
                                  uint64_t dh, uint64_t d0, bool same) {
        const uint64_t room[2] = {r0 * M, r1 * M}, base[2] = {b0 * M, b1 * M}, experts[2] = {e0 * M, e1 * M};
        return choose_drafter_card(room, base, experts, dh * M, d0 * M, same);
    };
    // symmetric cards, heavier upper layers and the head: card 1's smaller slots make card 0 the better host
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 2, 3, false) == 0);
    // the smaller card runs the lower layers: moving the drafter there costs it more slots than the head gains
    CHECK(drafter_card(10, 24, 2, 4, 2, 2, 2, 3, false) == 1);
    // the larger card runs the lower layers: the head card's expert tier gains by the move
    CHECK(drafter_card(24, 10, 2, 4, 2, 2, 2, 3, false) == 0);
    // --diag-gpu-same: one card backs both parts, the part that owns the head keeps the drafter
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 2, 3, true) == 1);
    // equal scores: the head card, no output matrix copy and no cross-card staging
    CHECK(drafter_card(16, 16, 4, 4, 2, 2, 2, 2, false) == 1);
    // the head card cannot hold the drafter and its layers: card 0 takes it although its slots are smaller
    CHECK(drafter_card(16, 8, 4, 7, 2, 2, 2, 3, false) == 0);
    // no drafter to move
    CHECK(drafter_card(16, 16, 3, 4, 2, 4, 0, 3, false) == 1);
    // neither card can hold it: the head card keeps it and the run's own fit refuses
    CHECK(drafter_card(8, 8, 5, 5, 2, 2, 4, 4, false) == 1);

    // mean_expert_slot_bytes with heterogeneous per-layer expert sizes (layout v8):
    // heavier upper layers shift the drafter to card 0 on symmetric cards; uniform rates keep the head card
    {
        const auto run_avg = [&](uint64_t r0_mib, uint64_t r1_mib, uint64_t b0_mib, uint64_t b1_mib,
                                 const std::vector<uint64_t>& avg_bytes, bool same = false) {
            uint64_t slots[2] = {0, 0};
            mean_expert_slot_bytes(avg_bytes, 20, slots);
            const uint64_t room[2] = {r0_mib * M, r1_mib * M};
            const uint64_t base[2] = {b0_mib * M, b1_mib * M};
            return choose_drafter_card(room, base, slots, 3461ull * M, 3983ull * M, same);
        };
        std::vector<uint64_t> uniform(40, 8ull * M);
        std::vector<uint64_t> heavy_upper(40, 8ull * M);
        for (int l = 24; l < 40; ++l) heavy_upper[(size_t) l] = 12ull * M;
        CHECK(run_avg(15000, 15000, 3900, 4450, uniform) == 1);
        CHECK(run_avg(15000, 15000, 3900, 4450, heavy_upper) == 0);
        CHECK(run_avg(31000, 15000, 3900, 4450, heavy_upper) == 0);
        CHECK(run_avg(15000, 31000, 3900, 4450, heavy_upper) == 1);
        CHECK(run_avg(15000, 15000, 3900, 4450, heavy_upper, /*same=*/true) == 1);
    }

    // the shared default and an explicit value are honoured from kMinContext up to the model's maximum
    Plan p = plan_context_f(xolotl::program::kDefaultContext, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == xolotl::program::kDefaultContext && p.note.empty());
    p = plan_context_f(32768, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == 32768 && p.note.empty());
    p = plan_context_f(kNative, kNative, 20 * GiB, ratios);
    CHECK(p.error.empty() && p.context == kNative);
    p = plan_context_f(kNative + 1, kNative, 20 * GiB, ratios);
    CHECK(!p.error.empty() && p.context == 0);
    p = plan_context_f(100, kNative, 20 * GiB, ratios);
    CHECK(!p.error.empty());
    // a pack that names no length is capped at the legacy maximum
    p = plan_context_f(kLegacyContext + 1, 0, 20 * GiB, ratios);
    CHECK(!p.error.empty());
    // more than half of the free memory is refused, a quarter or more warns
    p = plan_context_f(kNative, kNative, 3 * GiB / 2, ratios);
    CHECK(!p.error.empty());
    p = plan_context_f(kNative, kNative, 3 * GiB, ratios);
    CHECK(p.error.empty() && !p.note.empty());
    p = plan_context_f(kNative, kNative, 4 * GiB, ratios);
    CHECK(p.error.empty() && p.note.empty());

    if (g_fail == 0) std::printf("context_policy_test: ok\n");
    return g_fail ? 1 : 0;
}
