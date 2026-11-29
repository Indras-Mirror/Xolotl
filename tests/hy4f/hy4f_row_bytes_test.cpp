// tests/hy4f/hy4f_row_bytes_test.cpp - Hy4-port A1: the vendored Hy4 flash type table against ggml itself.
//
// src/hy4f/hy4f_row_bytes.hpp is Maya's row_bytes()/block_elems() (MIT) with IQ1_S (19), IQ4_NL (20),
// IQ4_XS (23) and IQ1_M (29) added.  Those four are the versions an XQ file's experts carry, and before
// the fix the loader threw "hy4f: unsupported tensor type" on the first one.  This test checks, on a CPU
// build with no GPU and no model, that
//   - every type id in the vendored table is ggml's own id (GGML_TYPE_*),
//   - row_bytes(type, n) equals ggml_row_size(type, n) for the pinned ggml, and
//   - block_elems(type) equals ggml_blck_size(type),
// for every GGUF type Hy4's loader names.  T_F8 (43) is Maya-private: their pinned ggml has
// GGML_TYPE_COUNT == 43 as well, so 43 is not a ggml type and the Engram table is read raw (checked here
// as a byte-per-element row, without ggml).
#include "hy4f_row_bytes.hpp"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

using namespace strata::hy4f::types;

namespace {

int failures = 0;
int checks = 0;

void expect(bool ok, const char * what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// One named check of the vendored table against ggml for a type id both sides define.
void check_type(int t, const char * name) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s: row_bytes(n=3072) vs ggml_row_size", name);
    expect(row_bytes(t, 3072) == ggml_row_size((enum ggml_type) t, 3072), buf);
    std::snprintf(buf, sizeof buf, "%s: row_bytes(n=12288) vs ggml_row_size", name);
    expect(row_bytes(t, 12288) == ggml_row_size((enum ggml_type) t, 12288), buf);
    std::snprintf(buf, sizeof buf, "%s: block_elems vs ggml_blck_size", name);
    expect(block_elems(t) == ggml_blck_size((enum ggml_type) t), buf);
}

}  // namespace

int main() {
    // The ids are ggml's: a mismatch here means the vendored enum drifted from the pinned ggml.
    expect(T_F32 == (int) GGML_TYPE_F32, "T_F32 == GGML_TYPE_F32");
    expect(T_F16 == (int) GGML_TYPE_F16, "T_F16 == GGML_TYPE_F16");
    expect(T_Q4_0 == (int) GGML_TYPE_Q4_0, "T_Q4_0 == GGML_TYPE_Q4_0");
    expect(T_Q8_0 == (int) GGML_TYPE_Q8_0, "T_Q8_0 == GGML_TYPE_Q8_0");
    expect(T_Q3_K == (int) GGML_TYPE_Q3_K, "T_Q3_K == GGML_TYPE_Q3_K");
    expect(T_Q4_K == (int) GGML_TYPE_Q4_K, "T_Q4_K == GGML_TYPE_Q4_K");
    expect(T_Q6_K == (int) GGML_TYPE_Q6_K, "T_Q6_K == GGML_TYPE_Q6_K");
    expect(T_IQ2_XXS == (int) GGML_TYPE_IQ2_XXS, "T_IQ2_XXS == GGML_TYPE_IQ2_XXS");
    expect(T_IQ2_XS == (int) GGML_TYPE_IQ2_XS, "T_IQ2_XS == GGML_TYPE_IQ2_XS");
    expect(T_IQ3_XXS == (int) GGML_TYPE_IQ3_XXS, "T_IQ3_XXS == GGML_TYPE_IQ3_XXS");
    expect(T_IQ1_S == (int) GGML_TYPE_IQ1_S, "T_IQ1_S == GGML_TYPE_IQ1_S (A1: was missing)");
    expect(T_IQ4_NL == (int) GGML_TYPE_IQ4_NL, "T_IQ4_NL == GGML_TYPE_IQ4_NL (A1: was missing)");
    expect(T_IQ3_S == (int) GGML_TYPE_IQ3_S, "T_IQ3_S == GGML_TYPE_IQ3_S");
    expect(T_IQ2_S == (int) GGML_TYPE_IQ2_S, "T_IQ2_S == GGML_TYPE_IQ2_S");
    expect(T_IQ4_XS == (int) GGML_TYPE_IQ4_XS, "T_IQ4_XS == GGML_TYPE_IQ4_XS (A1: was missing)");
    expect(T_IQ1_M == (int) GGML_TYPE_IQ1_M, "T_IQ1_M == GGML_TYPE_IQ1_M (A1: was missing)");
    expect(T_BF16 == (int) GGML_TYPE_BF16, "T_BF16 == GGML_TYPE_BF16");

    check_type(T_F32, "F32");
    check_type(T_F16, "F16");
    check_type(T_Q4_0, "Q4_0");
    check_type(T_Q8_0, "Q8_0");
    check_type(T_Q3_K, "Q3_K");
    check_type(T_Q4_K, "Q4_K");
    check_type(T_Q6_K, "Q6_K");
    check_type(T_IQ2_XXS, "IQ2_XXS");
    check_type(T_IQ2_XS, "IQ2_XS");
    check_type(T_IQ3_XXS, "IQ3_XXS");
    check_type(T_IQ1_S, "IQ1_S");
    check_type(T_IQ4_NL, "IQ4_NL");
    check_type(T_IQ3_S, "IQ3_S");
    check_type(T_IQ2_S, "IQ2_S");
    check_type(T_IQ4_XS, "IQ4_XS");
    check_type(T_IQ1_M, "IQ1_M");
    check_type(T_BF16, "BF16");
    // Xolotl TQP5/6/7 (Maya b21afac, merged with A1): our ggml patch defines ids 147-149, so these are checked
    // against ggml_row_size/ggml_blck_size like every other type, not just against the byte formula.
    check_type(T_TQP5, "TQP5");
    check_type(T_TQP6, "TQP6");
    check_type(T_TQP7, "TQP7");

    // A1's four types, spelled out so the block geometry is visible next to the ggml assert that enforces it.
    expect(row_bytes(T_IQ1_S, 256) == 50, "IQ1_S block = 50 bytes (2 + 32 + 16)");
    expect(row_bytes(T_IQ4_NL, 32) == 18, "IQ4_NL block = 18 bytes (2 + 16)");
    expect(row_bytes(T_IQ4_XS, 256) == 136, "IQ4_XS block = 136 bytes (2 + 2 + 4 + 128)");
    expect(row_bytes(T_IQ1_M, 256) == 56, "IQ1_M block = 56 bytes (32 + 16 + 8)");

    // Xolotl TQP5/6/7, spelled out (42/50/58 bytes per 128-weight block; ggml-common-tq.h QK_TQP = 128).
    expect(T_TQP5 == 147 && T_TQP6 == 148 && T_TQP7 == 149, "TQP ids 147/148/149");
    expect(row_bytes(T_TQP5, 128) == 42, "TQP5 block = 42 bytes");
    expect(row_bytes(T_TQP6, 128) == 50, "TQP6 block = 50 bytes");
    expect(row_bytes(T_TQP7, 128) == 58, "TQP7 block = 58 bytes");

    // Maya-private F8 Engram marker: not a ggml type.  Id 43 sits in ggml's unused hole between Q2_0 (42) and
    // TQP5 (147), so no ggml op ever sees it; the Engram table is read raw, one byte per element.
    expect(T_F8 == 43, "T_F8 == 43 (Maya Engram marker)");
    expect(T_F8 > (int) GGML_TYPE_Q2_0 && T_F8 < (int) GGML_TYPE_TQP5, "F8 is in ggml's unused id hole (43..146): read raw");
    expect(row_bytes(T_F8, 4096) == 4096, "F8 row = one byte per element");
    expect(block_elems(T_F8) == 1, "F8 block = 1 element");

    // An unknown id must throw, not silently return a wrong stride.
    bool threw = false;
    try {
        (void) row_bytes(3, 3072);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    expect(threw, "an unknown type id throws");

    std::printf("hy4f_row_bytes_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
