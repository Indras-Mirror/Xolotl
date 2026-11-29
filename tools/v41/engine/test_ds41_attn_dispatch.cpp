// test_ds41_attn_dispatch: the opt-in fused prompt attention (STRATA_ATTN_FUSED_MIN_ROWS) is chosen ONLY for prompt
// rows at or above the threshold - never for decode (1 row), DSpark or prompt-lookup verify passes (prefill=false),
// whatever the threshold or row count.  No model, no GPU.  Exit 0 = pass.
#include "ds41_attn_dispatch.hpp"
#include <cstdio>
int main() {
    int bad = 0;
    const long long mins[] = {0, 1, 2, 16, 64, 128, 1 << 20};
    for (long long mn : mins)
        for (long long rows = 0; rows <= 4096; rows += (rows < 64 ? 1 : 61)) {
            if (ds41_attn::eligible(mn, false, rows)) { std::printf("FAIL: non-prompt pass took it (min %lld, rows %lld)\n", mn, rows); ++bad; }
            const bool want = mn > 0 && rows >= mn;
            if (ds41_attn::eligible(mn, true, rows) != want) { std::printf("FAIL: prompt min %lld rows %lld\n", mn, rows); ++bad; }
        }
    if (!ds41_attn::eligible(64, true, 64) || ds41_attn::eligible(64, true, 63) || ds41_attn::eligible(0, true, 100000)) ++bad;
    std::printf(bad ? "test_ds41_attn_dispatch: %d FAILED\n" : "test_ds41_attn_dispatch: PASS\n", bad);
    return bad ? 1 : 0;
}
