// src/spec/drafter_choice_test.cpp - DrafterChoice: which drafter drafts a conversation's windows?
//
// Scenarios:
//   1. no DFlash2 / no MTP available -> the only possible side;
//   2. a fresh conversation starts on DFlash2 and stays there when both are equal;
//   3. DFlash2 clearly better -> stays on DFlash2 (no flip-flop on noise);
//   4. MTP clearly better -> switches after min_n samples on both sides;
//   5. the switch is per conversation (one conversation's evidence does not move another);
//   6. the probe schedule measures the other side again, so a drafter that improved is noticed;
//   7. the table is bounded and an evicted conversation restarts neutral.
#include "strata/spec/drafter_choice.hpp"

#include <cstdio>

using strata::spec::DrafterChoice;
using W = DrafterChoice::Which;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("drafter_choice_test\n");
    {
        DrafterChoice d;
        check(d.pick(1, false, true) == W::Mtp, "no DFlash2: the MTP head");
        check(d.pick(1, true, false) == W::DFlash2, "no MTP: DFlash2");
    }
    {
        DrafterChoice d;
        check(d.pick(7, true, true) == W::DFlash2, "a fresh conversation starts on DFlash2");
        for (int i = 0; i < 12; ++i) d.observe(7, W::DFlash2, 3, 6);
        check(d.pick(7, true, true) == W::DFlash2, "equal rates: no switch");
    }
    {
        DrafterChoice d;
        for (int i = 0; i < 12; ++i) d.observe(3, W::DFlash2, 5, 6);    // ~0.83
        for (int i = 0; i < 12; ++i) d.observe(3, W::Mtp, 1, 6);        // ~0.17
        check(d.pick(3, true, true) == W::DFlash2, "DFlash2 clearly better: stays");
    }
    {
        DrafterChoice d;
        // evidence for both sides on one conversation
        for (int i = 0; i < 12; ++i) d.observe(4, W::DFlash2, 1, 6);    // ~0.17
        for (int i = 0; i < 12; ++i) d.observe(4, W::Mtp, 5, 6);        // ~0.83
        check(d.pick(4, true, true) == W::Mtp, "MTP clearly better: switches to the MTP head");
        check(d.rate(4, W::Mtp) > d.rate(4, W::DFlash2) + 0.5, "the rates say so");
    }
    {
        DrafterChoice d;
        for (int i = 0; i < 12; ++i) d.observe(10, W::DFlash2, 1, 6);
        for (int i = 0; i < 12; ++i) d.observe(10, W::Mtp, 5, 6);
        check(d.pick(10, true, true) == W::Mtp, "conversation 10 switched");
        check(d.pick(11, true, true) == W::DFlash2, "a different conversation is untouched (starts on DFlash2)");
        check(d.samples(11, W::Mtp) == 0, "no evidence leaked between conversations");
    }
    {
        DrafterChoice d(0.04, 0.12, 4, 4);   // probe every 4 requests
        for (int i = 0; i < 8; ++i) d.observe(5, W::DFlash2, 1, 6);     // DFlash2 poor
        for (int i = 0; i < 8; ++i) d.observe(5, W::Mtp, 5, 6);         // MTP good
        check(d.pick(5, true, true) == W::Mtp, "MTP preferred");
        // after 16 observed calls the probe counter is at 16 -> 16 % 4 == 0: the other side is probed
        check(d.pick(5, true, true) == W::DFlash2, "the probe measures DFlash2 again");
        d.observe(5, W::DFlash2, 1, 6);
        check(d.pick(5, true, true) == W::Mtp, "after the probe the evidence still favours MTP");
    }
    {
        DrafterChoice d;
        for (std::uint64_t k = 0; k < (std::uint64_t) DrafterChoice::kMaxConvs + 8; ++k)
            d.observe(1000 + k, W::Mtp, 5, 6);
        check(d.conversations() == (std::size_t) DrafterChoice::kMaxConvs, "the table is bounded");
        check(d.pick(1000, true, true) == W::DFlash2, "an evicted conversation restarts neutral (DFlash2)");
    }
    {
        int32_t a[40], b[44], c[40];
        for (int i = 0; i < 40; ++i) a[i] = c[i] = 200 + i * 3;
        for (int i = 0; i < 44; ++i) b[i] = i < 40 ? a[i] : 900 + i;       // the same conversation, a later turn
        c[7] = 12345;                                                       // a different conversation (different start)
        const std::uint64_t ka = strata::spec::conversation_key(a, 40), kb = strata::spec::conversation_key(b, 44),
                             kc = strata::spec::conversation_key(c, 40);
        check(ka == kb, "the conversation key is stable across turns (the first 32 tokens decide it)");
        check(ka != kc, "a different conversation start gives a different key");
    }
    if (g_fail == 0) std::printf("drafter_choice_test: all checks passed\n");
    else std::printf("drafter_choice_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
