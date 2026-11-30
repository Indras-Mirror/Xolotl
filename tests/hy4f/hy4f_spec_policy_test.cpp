// tests/hy4f/hy4f_spec_policy_test.cpp - HY4F_SPEC_STATS / HY4F_SPEC_POLICY logic, CPU only, no GPU.
//
// src/hy4f/hy4f_spec_policy.hpp is CUDA-free, so this compiles with plain g++:
//   g++ -std=c++17 -O2 -Wall -Wextra -I src/hy4f tests/hy4f/hy4f_spec_policy_test.cpp -o /tmp/hy4f_spec_policy_test
//   /tmp/hy4f_spec_policy_test
// It feeds synthetic per-T costs and acceptance and checks the chosen widths, the probe ramp, the kProbes cap, the
// stale re-probe and the telemetry line format.
#include "hy4f_spec_policy.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using strata::hy4f::SpecPolicy;
using strata::hy4f::SpecStats;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

#define CHECK(cond) check((cond), #cond)

}  // namespace

int main() {
    // ---- SpecStats: the parsable telemetry line ------------------------------------------------
    {
        SpecStats s(true);
        s.add(2, 10.0, 1);
        s.add(2, 20.0, 0);
        const std::string l2 = s.line(2);
        CHECK(l2.rfind("hy4f-spec T=2 rounds=2 ms=15.00 acc=0.50 pos=", 0) == 0);
        CHECK(l2.find("pos=1/2") != std::string::npos);   // first draft kept once of two reached
        SpecStats t3(false);
        t3.add(3, 5.0, 2);   // disabled: nothing recorded
        CHECK(t3.line(3).find("rounds=0") != std::string::npos);
        SpecStats on(true);
        on.add(3, 5.0, 2);
        CHECK(on.line(3).find("pos=1/1,1/1") != std::string::npos);
        on.add(1, 4.0, 0);
        CHECK(on.line(1).find("pos=-") != std::string::npos);
    }

    // ---- priors and expected tokens -------------------------------------------------------------
    {
        SpecPolicy p(true);
        CHECK(p.enabled());
        CHECK(p.expected_tokens(1) == 1.0);
        CHECK(p.expected_tokens(2) > 1.85 && p.expected_tokens(2) < 1.87);   // 1 + the 0.86 prior
        CHECK(p.rel_cost(1) == 1.0);
        p.hint_margin(3.0f);   // the highest margin bin: 0.96
        CHECK(p.expected_tokens(2) > 1.95 && p.expected_tokens(2) < 1.97);
        p.hint_margin(0.0f);   // the lowest bin: 0.60
        CHECK(p.expected_tokens(2) > 1.59 && p.expected_tokens(2) < 1.61);
        p.hint_margin(1e30f);   // clamped to the top bin
        CHECK(p.expected_tokens(2) > 1.95);
    }

    // ---- disabled policy leaves the width alone --------------------------------------------------
    {
        SpecPolicy p(false);
        CHECK(!p.enabled());
        CHECK(p.choose(4) == 4);
        p.observe(2, 1, 100.0);
        CHECK(p.samples(2) == 0.0);
    }

    // ---- a guessed width is probed up (never priced out by the guess) ----------------------------
    {
        SpecPolicy p(true);
        CHECK(p.choose(4) == 2);   // no width measured: the narrowest unmeasured width is tried first
        // An untimed round leaves the width unmeasured; the probe may try it kProbes times.
        p.observe(2, 1, 0.0);
        CHECK(p.samples(2) == 0.0);
        CHECK(p.choose(4) == 2);
        p.observe(2, 1, 0.0);
        CHECK(p.choose(4) == 2);
        p.observe(2, 1, 0.0);      // the third try: the cap is reached, the ramp moves on
        CHECK(p.choose(4) == 3);
    }

    // ---- measured costs and acceptance: high acceptance, flat cost picks the widest ---------------
    {
        SpecPolicy p(true);
        const double ms[5] = {0.0, 10.0, 11.0, 12.0, 13.0};
        for (int r = 0; r < 400; ++r)
            for (int t = 1; t <= 4; ++t) p.observe(t, t - 1, ms[t]);   // every draft kept
        CHECK(p.choose(4) == 4);
    }

    // ---- low acceptance: every width loses to a single row ---------------------------------------
    {
        SpecPolicy p(true);
        const double ms[5] = {0.0, 10.0, 11.0, 12.0, 13.0};
        for (int r = 0; r < 400; ++r)
            for (int t = 1; t <= 4; ++t) p.observe(t, 0, ms[t]);   // the first draft is always rejected
        CHECK(p.choose(4) == 1);
        // ... and the confidence gate keeps a stale/guessed width from being probed while the first draft fails.
        p.observe(4, 3, 13.0);
        CHECK(p.choose(4) == 1);
    }

    // ---- a stale measured width is re-probed, narrowest first ------------------------------------
    {
        SpecPolicy p(true);
        p.observe(2, 1, 10.0);
        p.observe(3, 2, 20.0);
        for (int r = 0; r < 400; ++r) p.observe(1, 0, 5.0);   // >  kStaleRounds of staleness for T2/T3
        const int first = p.choose(3);   // (T4 is out of range: an unmeasured width would probe before a stale one)
        CHECK(first == 2);
        p.observe(2, 1, 10.0);   // refresh T2: the next choose must move on to T3
        CHECK(p.choose(3) == 3);
    }

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("hy4f_spec_policy_test: all checks passed\n");
    return 0;
}
