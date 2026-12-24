// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace xolotl::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kTierChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kTierChunk / 2).chunk == kTierChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kTierChunk / 2 + 1).chunk == kTierChunk);
    {
        // a pack that reads in wider chunks: the fewest chunks the memory allows, and of those the smallest
        Dims w = d;
        w.max_chunk = kMaxChunk;
        w.stq_dq_bytes = 1;
        CHECK(smaller_chunk(24576) == 16384 && smaller_chunk(16384) == 8192 && smaller_chunk(512) == 256);
        const auto chunk = [&](int tokens, uint64_t room) { return plan_chunk(w, room, kMargin, tokens).chunk; };
        CHECK(chunk(kLong, 24 * GiB) == 24576 && chunk(9000, 24 * GiB) == 16384 && chunk(16385, 24 * GiB) == 24576);
        CHECK(chunk(32768, 24 * GiB) == 16384 && chunk(32769, 24 * GiB) == 24576 && chunk(49153, 24 * GiB) == 24576);
        CHECK(chunk(kLong, workspace_bytes(w, 24576) + kMargin - 1) == 16384);
        // its experts' rows are kSideRows of the pairs', the rest of it grows with the tokens
        CHECK(workspace_bytes(w, 24576) == fixed_bytes(w, 24576) + 24576 * (per_token_bytes(w) - 4ull * w.n_used * (w.n_embd - 1)) + 4ull * kSideRows * w.n_embd);
    }
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, xolotl::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, xolotl::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, xolotl::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, xolotl::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, xolotl::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
    }

    // STQ peer prefill load balancing: symmetric peer-heavy pulls largest-ne experts to main;
    // main-heavy hands smallest-ne RAM experts to peer; zero/invalid rates safely no-op.
    {
        const double link = 63.0e9, rows = 2.1e6;
        const uint64_t blob = 9500000ull;
        // 1) Peer holds 200 large experts, main has 0 VRAM / 80 RAM experts -> pulls largest-ne from peer
        std::vector<StqPeerItem> peer_heavy(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) peer_heavy[i].rows = 800;
        std::vector<StqPeerItem> ram_light(80, {150, blob});
        const StqPeerSplit s1 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_heavy, ram_light);
        CHECK(s1.pull_from_peer > 0);
        CHECK(s1.give_from_ram == 0);
        // 2) Main holds 240 RAM experts, peer holds only 40 -> hands smallest-ne RAM experts to peer
        std::vector<StqPeerItem> peer_small(40, {180, blob});
        std::vector<StqPeerItem> ram_heavy(240, {220, blob});
        const StqPeerSplit s2 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s2.pull_from_peer == 0);
        CHECK(s2.give_from_ram > 0 && s2.give_from_ram < ram_heavy.size());
        // 3) Asymmetric weak peer (1/4 compute) receives fewer RAM experts than symmetric peer
        const StqPeerSplit s3 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, peer_small, ram_heavy);
        CHECK(s3.give_from_ram < s2.give_from_ram);
        // 4) Non-positive rates safely return 0 moves
        const StqPeerSplit s4 =
            plan_stq_peer_split(0.0, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s4.pull_from_peer == 0 && s4.give_from_ram == 0);
        // 5) Peer-side reduction: with VRAM-resident main + peer-heavy experts, pulls fewer than unreduced (P2P capped at [T])
        const StqPeerSplit s5_unred = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                          0.0, peer_heavy, {}, /*peer_reduce=*/false);
        const StqPeerSplit s5_red = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                        0.0, peer_heavy, {}, /*peer_reduce=*/true);
        CHECK(s5_red.pull_from_peer < s5_unred.pull_from_peer);
        // 6) Split-mode offload (empty peer_items, main-VRAM items with from_ram=false): offloads ~35-50% to idle partner
        std::vector<StqPeerItem> split_vram(384, {340, blob, /*from_ram=*/false});
        const StqPeerSplit s6 = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, {},
                                                    split_vram, /*peer_reduce=*/true);
        CHECK(s6.pull_from_peer == 0);
        CHECK(s6.give_from_ram > 100 && s6.give_from_ram < 250);
        // 7) Split-mode with weaker partner offloads fewer experts than symmetric partner
        const StqPeerSplit s7 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, {}, split_vram, /*peer_reduce=*/true);
        CHECK(s7.give_from_ram < s6.give_from_ram);
    }

    // STQ peer prefill reserve: covers at least the smallest chunk candidate's footprint + runtime slack + tier slack
    // across both uniform and mixed-rate v8 packs (issue #2622).
    {
        StqPeerDims sp;
        sp.n_embd = 5120;
        sp.n_ff = 1536;
        sp.max_tokens = kTierChunk;
        sp.max_rows = (int64_t) kTierChunk * 8;
        sp.max_blob_bytes = 10ull << 20;
        sp.fused_scratch_bytes = 2ull << 20;
        sp.fused_plan_bytes = 64;

        const uint64_t fp_min = stq_peer_footprint(sp, kStqPeerMinChunkRows);
        const uint64_t fp_max = stq_peer_footprint(sp, 2048);
        const uint64_t res = stq_peer_reserve_bytes(sp);
        CHECK(fp_min > (448ull << 20));   // the old flat 448 MiB constant was already smaller than footprint(512)
        CHECK(fp_max > fp_min);
        CHECK(res == fp_min + kStqPeerSlackBytes + kStqPeerTierSlackBytes);
        // After open_slots/allocator overhead up to kStqPeerTierSlackBytes, open()'s check still passes.
        CHECK(res - kStqPeerTierSlackBytes >= fp_min + kStqPeerSlackBytes);

        // Larger mixed-rate v8 blob grows the reserve by 2 * delta (double-buffered d_blob_[2]).
        StqPeerDims v8 = sp;
        v8.max_blob_bytes = 35ull << 20;
        CHECK(stq_peer_reserve_bytes(v8) - res == 2 * (v8.max_blob_bytes - sp.max_blob_bytes));

        // Optional peer-side reduction buffers grow footprint(with_acc=true) without changing the required reserve.
        const uint64_t fp_acc = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/true);
        const uint64_t acc_delta = (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 4 + 2 * (uint64_t) sp.max_rows * 4;
        CHECK(fp_acc == fp_min + acc_delta);
        CHECK(stq_peer_reserve_bytes(sp) == res);

        // FP16-only activation mode halves d_x_ and omits the FP32-only fused scratch/plan buffers.
        const uint64_t fp_f16 = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/false, /*fp16_x=*/true);
        const uint64_t f16_save =
            (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 2 + sp.fused_scratch_bytes + sp.fused_plan_bytes;
        CHECK(fp_min - fp_f16 == f16_save);

        // Tight peer VRAM geometry: 5120 x 2304, 16384-token chunk, 11 MiB max blob, with available peer VRAM slightly
        // below the FP32 512-row footprint + slack. Without fp16_x fallback open() declines; with allow_fp16_x=true it
        // opens at full 2048 chunk_rows without costing any peer decode slots.
        StqPeerDims ds = sp;
        ds.n_ff = 2304;
        ds.max_blob_bytes = 11ull << 20;
        const uint64_t avail_tight = 562ull << 20;
        const uint64_t ds_fp32_min = stq_peer_footprint(ds, kStqPeerMinChunkRows, false, false);
        CHECK(ds_fp32_min + kStqPeerSlackBytes > avail_tight);
        const StqPeerConfig no_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/false);
        CHECK(no_fb.chunk_rows == 0);
        const StqPeerConfig with_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(with_fb.chunk_rows == 2048);
        CHECK(!with_fb.with_acc);
        CHECK(with_fb.fp16_x);

        // When ample VRAM is free, FP32 d_x_ is still chosen (unchanged behavior).
        const StqPeerConfig ample = stq_peer_pick_config(ds, 1024ull << 20, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(ample.chunk_rows == 2048);
        CHECK(!ample.fp16_x);

        // With enable_reduce=true, keeps peer-side reduction via fp16_x when FP32+acc would spill over avail.
        const uint64_t fp_acc_f16 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/true);
        const uint64_t fp_acc_f32 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/false);
        CHECK(fp_acc_f16 < fp_acc_f32);
        const StqPeerConfig red_fb =
            stq_peer_pick_config(ds, fp_acc_f16 + kStqPeerSlackBytes, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(red_fb.chunk_rows == 512);
        CHECK(red_fb.with_acc);
        CHECK(red_fb.fp16_x);

        // Truly insufficient VRAM still declines cleanly.
        const StqPeerConfig oom = stq_peer_pick_config(ds, 128ull << 20, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(oom.chunk_rows == 0);

        // Invalid dimensions yield 0.
        StqPeerDims bad = sp;
        bad.max_tokens = 0;
        CHECK(stq_peer_footprint(bad, kStqPeerMinChunkRows) == 0);
        CHECK(stq_peer_reserve_bytes(bad) == 0);
        CHECK(stq_peer_pick_config(bad, 1024ull << 20, true, true).chunk_rows == 0);
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
