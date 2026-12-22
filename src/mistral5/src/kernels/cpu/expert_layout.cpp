// src/kernels/cpu/expert_layout.cpp - the per-layer expert table.  See the header.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/neon.hpp"
#include "basalt/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "basalt/platform/compiler.hpp"
#include <sstream>

namespace basalt::kernels::cpu {
namespace {
ExpertLayout g_layout;
}

const ExpertLayout& expert_layout() { return g_layout; }

void expert_layout_none(int64_t n_layers) {
    ExpertLayout L;
    L.n_layers = n_layers;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, 0);
    L.bytes.assign((size_t) n_layers, 0);
    g_layout = std::move(L);
}

int cpu_isa_cap() { return 3; }   // no cap

bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
        // F, BW, VL, VNNI, VBMI, and BMI2 (the i-quant rows' sign masks)
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u) &&
               ((ebx >> 8) & 1u);
    }();
    return ok;
}

bool cpu_avx2_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0x6) != 0x6) return false;            // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2 (the i-quant rows' grid indices)
        platform::cpuid(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;                    // AVX-VNNI
    }();
    return ok;
}

bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        platform::cpuid(7, 1, r);
        return ((r[3] >> 4) & 1u) != 0;                    // AVX-VNNI-INT8
    }();
    return ok;
}

bool cpu_avx1_ok() {
    // AVX (Sandy Bridge, 2011): AVX + OSXSAVE with the OS saving the YMM state; FMA, F16C and AVX2 not needed.
    // From rwkeyes' Strata fork.
    static const bool ok = [] {
        if (cpu_isa_cap() < 1) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(1, 0, r);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // OSXSAVE, AVX
        const unsigned long long xcr0 = platform::xgetbv0();
        return (xcr0 & 0x6) == 0x6;
    }();
    return ok;
}

bool cpu_neon_ok() {
    static const bool ok = platform::kArm64 && platform::cpu_has_arm_dotprod();
    return ok;
}

std::string cpu_name() {
    if constexpr (platform::kArm64) {   // no CPUID: the OS's name for the processor
        const std::string name = platform::cpu_info().name;
        return name.empty() ? std::string("Arm64") : name;
    }
    unsigned r[12] = {};
    {
        unsigned x[4];
        platform::cpuid(0x80000000u, 0, x);
        if (x[0] < 0x80000004u) return "unknown";
    }
    for (unsigned i = 0; i < 3; ++i) {
        unsigned x[4];
        platform::cpuid(0x80000002u + i, 0, x);
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = x[j];
    }
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if constexpr (platform::kArm64) {
        q2_0_gguf_rows_multi_neon(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if constexpr (platform::kArm64) {
        act_quant_q8_1_neon(x, n, a);
        return;
    }
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}


bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err,
                             int64_t n_embd, int64_t n_ff, float swiglu_limit) {
    if (n_layers <= 0 || n_expert <= 0) {
        err = "expert layout: invalid layer or expert count";
        return false;
    }
    ExpertLayout L;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    if (text.empty()) {
        err = "the expert layout is empty";
        return false;
    }
    std::istringstream in(text);
    L.native = true;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, ~0ull);
    L.bytes.assign((size_t) n_layers, 0);
    L.max_blob = 0;
    // v8: per-expert lines, collected first and associated with their layer below
    struct ELine {
        int64_t layer, expert, gu, d, up;
        uint64_t blob;
    };
    std::vector<ELine> elines;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            if (!line.empty() && line[0] == '#') {
                // "# experts vN: ...".  A version this engine does not know may mean columns it would misread,
                // so it is refused rather than parsed as far as the known columns go.
                static const char kHeader[] = "# experts v";
                if (line.compare(0, sizeof kHeader - 1, kHeader) == 0) {
                    L.version = std::atoi(line.c_str() + sizeof kHeader - 1);
                    if (L.version > kExpertLayoutVersion) {
                        err = "the expert layout is v" + std::to_string(L.version) + "; this engine reads up to v" +
                              std::to_string(kExpertLayoutVersion) + " (the model was converted by a newer "
                              "tools/convert/convert.py: update the engine)";
                        return false;
                    }
                }
                // the header records the expert count; a pruned model ships fewer experts than the geometry the
                // caller passes, which is a compile-time default, so the header wins.
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) L.n_expert = std::atoll(line.c_str() + at + 10);
            }
            continue;
        }
        std::istringstream ss(line);
        // v8's per-expert line starts with the literal `e`; every other line starts with the layer number
        if (L.version >= 8 && line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
            char tag = 0;
            long long l = -1, e = -1, gt = -1, dt = -1, ut = -1;
            unsigned long long blob = 0;
            if (!(ss >> tag >> l >> e >> gt >> dt >> ut >> blob) || tag != 'e') {
                err = "expert layout: a malformed per-expert line: " + line;
                return false;
            }
            if (l < 0 || l >= n_layers || e < 0 || e >= L.n_expert || gt != (int) gt || dt != (int) dt ||
                ut != (int) ut) {
                err = "expert layout: a per-expert line out of range: " + line;
                return false;
            }
            elines.push_back({l, e, (int) gt, (int) dt, (int) ut, blob});
            continue;
        }
        long long l = -1, gt = -1, dt = -1, ut = -1;
        unsigned long long off = 0, blob = 0;
        // v7 adds the up rows' type as a sixth column
        if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || l >= n_layers || (L.version >= 7 && !(ss >> ut))) {
            err = "expert layout: a malformed line: " + line;
            return false;
        }
        if (L.offset[(size_t) l] != ~0ull) {
            err = "expert layout: duplicate layer " + std::to_string(l);
            return false;
        }
        // a type id past int would wrap onto a real one (160 + 2 K, an EXL3 type) in the narrowing below
        if (gt != (int) gt || dt != (int) dt || ut != (int) ut) {
            err = "expert layout: a type id out of range: " + line;
            return false;
        }
        NativeFmt f;
        if (!native_fmt((int) gt, (int) dt, n_embd, n_ff, f, err, swiglu_limit, (int) ut)) return false;
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = off;
        L.bytes[(size_t) l] = blob;
        if (blob > L.max_blob) L.max_blob = blob;
    }
    if (L.n_expert <= 0) {
        err = "expert layout: invalid expert count";
        return false;
    }
    const uint64_t ne = (uint64_t) L.n_expert;
    // v8: each layer's per-expert types and sizes; a layer without e lines stays uniform
    std::vector<uint8_t> has_e((size_t) n_layers, 0);
    for (const ELine& x : elines) has_e[(size_t) x.layer] = 1;
    if (!elines.empty()) {
        // only a v8 pack pays for the per-layer vectors; every uniform model keeps them empty
        L.expert_off.resize((size_t) n_layers);
        L.expert_bytes.resize((size_t) n_layers);
        L.expert_gu_type.resize((size_t) n_layers);
        L.expert_d_type.resize((size_t) n_layers);
        L.expert_up_type.resize((size_t) n_layers);
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        if (!has_e[(size_t) l]) {
            if (L.offset[(size_t) l] != ~0ull && L.fmt[(size_t) l].bytes != L.bytes[(size_t) l]) {
                err = "expert layout: layer " + std::to_string(l) + " blob is " + std::to_string(L.bytes[(size_t) l]) +
                      " B but its formats make " + std::to_string(L.fmt[(size_t) l].bytes);
                return false;
            }
            if (L.bytes[(size_t) l] > UINT64_MAX / ne) {
                err = "expert layout: layer size overflow";
                return false;
            }
            continue;
        }
        std::vector<uint64_t> off((size_t) ne, 0), size((size_t) ne, 0);
        std::vector<int> gu((size_t) ne, 0), d((size_t) ne, 0), up((size_t) ne, 0);
        std::vector<uint8_t> seen((size_t) ne, 0);
        uint64_t max_seen = 0;
        for (const ELine& x : elines) {
            if (x.layer != l) continue;
            if (seen[(size_t) x.expert]) {
                err = "expert layout: duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
                return false;
            }
            seen[(size_t) x.expert] = 1;
            if (x.blob > L.bytes[(size_t) l]) {
                err = "expert layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " is " +
                      std::to_string(x.blob) + " B, past its " + std::to_string(L.bytes[(size_t) l]) + " B slot";
                return false;
            }
            NativeFmt f;
            if (!native_fmt(x.gu, x.d, n_embd, n_ff, f, err, swiglu_limit, x.up)) return false;
            if (f.bytes != x.blob) {
                err = "expert layout: layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " blob is " +
                      std::to_string(x.blob) + " B but its formats make " + std::to_string(f.bytes);
                return false;
            }
            size[(size_t) x.expert] = x.blob;
            gu[(size_t) x.expert] = x.gu;
            d[(size_t) x.expert] = x.d;
            up[(size_t) x.expert] = x.up;
            if (x.blob > max_seen) max_seen = x.blob;
        }
        for (int64_t e = 0; e < L.n_expert; ++e) {
            if (!seen[(size_t) e]) {
                err = "expert layout: layer " + std::to_string(l) + " has no line for expert " + std::to_string(e);
                return false;
            }
        }
        if (max_seen != L.bytes[(size_t) l]) {
            err = "expert layout: layer " + std::to_string(l) + " slot is " + std::to_string(L.bytes[(size_t) l]) +
                  " B but its widest expert is " + std::to_string(max_seen) + " B";
            return false;
        }
        uint64_t sum = 0;
        for (int64_t e = 0; e < L.n_expert; ++e) {
            off[(size_t) e] = sum;
            if (size[(size_t) e] > UINT64_MAX - sum) {
                err = "expert layout: layer size overflow";
                return false;
            }
            sum += size[(size_t) e];
        }
        L.expert_off[(size_t) l] = std::move(off);
        L.expert_bytes[(size_t) l] = std::move(size);
        L.expert_gu_type[(size_t) l] = std::move(gu);
        L.expert_d_type[(size_t) l] = std::move(d);
        L.expert_up_type[(size_t) l] = std::move(up);
    }
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (L.offset[(size_t) l] != at) {
            err = "expert layout: layer " + std::to_string(l) + " is missing or not contiguous";
            return false;
        }
        const uint64_t layer_bytes = L.layer_total_bytes(l);
        if (layer_bytes > UINT64_MAX - at) {
            err = "expert layout: total size overflow";
            return false;
        }
        at += layer_bytes;
    }
    L.total = at;
    g_layout = L;
    return true;
}

}  // namespace basalt::kernels::cpu
