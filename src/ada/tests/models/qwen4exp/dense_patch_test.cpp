// tests/models/qwen4exp/dense_patch_test.cpp - fine-tunes mixed into the int8 projections at load (load/dense_patch.hpp):
// a hybrid layer whose qkv and gate come from one override tensor, a delta on top of an override and one on the pack's
// own rows, against the same arithmetic written out plainly; and the files that are refused.  Host only.
#include "models/qwen4exp/load/dense_patch.hpp"
#include "xolotl/core/loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace xolotl::models::qwen4exp;
namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

static std::mt19937 rng(7);
static std::vector<uint8_t> noise(size_t n) {
    std::vector<uint8_t> v(n);
    for (uint8_t& x : v) x = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    return v;
}
static std::vector<float> small_floats(size_t n, float top) {
    std::vector<float> v(n);
    for (float& x : v) x = top * ((float) (rng() % 2001) / 1000.0f - 1.0f);
    return v;
}
template <class T> static void put(std::string& s, const T& v) { s.append((const char*) &v, sizeof v); }
static void put_str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
static std::string file(const fs::path& p, const std::string& bytes) {
    std::ofstream(p, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
    return p.string();
}

/// A GGUF of one Q8_0 (or `type`) matrix; every block's scale is 2^-7 (0x2000 as fp16).
static std::string gguf(const std::string& name, uint64_t in, uint64_t rows, uint32_t type, std::vector<uint8_t>& codes) {
    codes = noise(in * rows);
    std::string s = "GGUF";
    put<uint32_t>(s, 3); put<uint64_t>(s, 1); put<uint64_t>(s, 0);
    put_str(s, name);
    put<uint32_t>(s, 2); put<uint64_t>(s, in); put<uint64_t>(s, rows); put<uint32_t>(s, type); put<uint64_t>(s, 0);
    s.resize((s.size() + 31) / 32 * 32);
    for (size_t i = 0; i < codes.size(); i += 32) {
        put<uint16_t>(s, 0x2000);
        s.append((const char*) codes.data() + i, 32);
    }
    return s;
}
struct Delta { int32_t layer, target, in, out, r; std::vector<float> a, b; };
static std::string lst(const std::vector<Delta>& ds) {
    std::string s = "LST1";
    put<int32_t>(s, (int32_t) ds.size());
    for (const Delta& d : ds) {
        for (const int32_t v : {d.layer, d.target, d.in, d.out, d.r}) put(s, v);
        s.append((const char*) d.a.data(), d.a.size() * 4);
        s.append((const char*) d.b.data(), d.b.size() * 4);
    }
    return s;
}
static Delta delta(int32_t layer, int32_t target, int32_t in, int32_t out, int32_t r) {
    return {layer, target, in, out, r, small_floats((size_t) in * r, 0.05f), small_floats((size_t) out * r, 0.05f)};
}

/// Does what the loader does with the plan's host reads.
static bool read_host(const xolotl::core::LoadPlan& plan) {
    for (const auto& it : plan.items()) {
        if (it.host == nullptr) continue;
        std::ifstream f(plan.files()[(size_t) it.file].path, std::ios::binary);
        f.seekg((std::streamoff) it.off);
        if (!f.read((char*) it.host, (std::streamsize) it.bytes)) return false;
    }
    return true;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("dense_patch_test_" + std::to_string(rng() ^ (unsigned) std::time(nullptr)));
    fs::create_directories(dir);
    // the pack's section: two hybrid projections and one shared expert's, at an odd place in a "file"
    std::vector<DenseI8::Tensor> ts;
    uint64_t at = 0;
    const auto tensor = [&](const char* name, uint64_t in, uint64_t out) {
        DenseI8::Tensor t;
        t.name = name; t.layer = DenseI8::layer_of(name); t.in = in; t.out = out;
        t.offset = at; t.scales_offset = at + t.codes_bytes();
        at += t.bytes();
        ts.push_back(t);
    };
    tensor("blk.0.attn_qkv.weight", 256, 384);
    tensor("blk.0.attn_gate.weight", 256, 128);
    tensor("blk.1.ffn_up_shexp.weight", 256, 128);
    constexpr uint64_t kSection = 4096;
    std::vector<uint8_t> section = noise(at);
    for (const auto& t : ts) {
        const std::vector<float> s = small_floats(t.out, 0.01f);
        for (uint64_t r = 0; r < t.out; ++r) {
            const float v = std::fabs(s[r]) + 1e-4f;
            std::memcpy(section.data() + t.scales_offset + r * 4, &v, 4);
        }
    }
    const std::string pack = file(dir / "pack", std::string(kSection, '\0') + std::string((const char*) section.data(), section.size()));

    std::vector<uint8_t> joined;
    const std::string whole = file(dir / "whole.gguf", gguf("blk.0.attn_qkv_gate.weight", 256, 512, 8, joined));
    const std::vector<Delta> ds = {delta(0, 1, 256, 128, 5), delta(1, 8, 256, 128, 3)};   // the gate, the shared expert's up
    const std::string stack = file(dir / "stack.lst", lst(ds));

    std::string err;
    DensePatch none;
    check(none.open("", "", ts, err) && none.empty() && none.identity() == 0, "no files: nothing changes");

    uint64_t id_both = 0;
    {
        DensePatch p;
        check(p.open(stack, whole, ts, err), "opens both files " + err);
        check(p.changed() == 3, "three projections change: " + p.describe());
        xolotl::core::LoadPlan plan;
        DensePatch::Batch* b = p.batch(pack, kSection);
        std::vector<const uint8_t*> got;
        for (const auto& t : ts) got.push_back(b->add(t, *p.find(t.name), plan));
        check(read_host(plan) && b->run(err), "reads and mixes " + err);
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto& t = ts[i];
            uint64_t wrong = 0, scales = 0;
            for (uint64_t r = 0; r < t.out; ++r) {
                std::vector<float> x(t.in);
                float s0;
                std::memcpy(&s0, section.data() + t.scales_offset + r * 4, 4);
                for (uint64_t c = 0; c < t.in; ++c)
                    x[c] = i == 2 ? (float) (int8_t) section[t.offset + r * t.in + c] * s0
                                  : (float) (int8_t) joined[(r + (i == 1 ? 384 : 0)) * 256 + c] * 0x1p-7f;
                if (i > 0) {
                    const Delta& d = ds[i - 1];
                    for (int j = 0; j < d.r; ++j)
                        for (uint64_t c = 0; c < t.in; ++c) x[c] += d.b[r * (uint64_t) d.r + (uint64_t) j] * d.a[(uint64_t) j * t.in + c];
                }
                float top = 0.0f, s1;
                for (const float v : x) top = std::max(top, std::fabs(v));
                std::memcpy(&s1, got[i] + t.codes_bytes() + r * 4, 4);
                scales += s1 != top / 127.0f;
                for (uint64_t c = 0; c < t.in; ++c)
                    wrong += (int8_t) got[i][r * t.in + c] != (int8_t) std::nearbyint(x[c] / (top / 127.0f));
            }
            check(wrong == 0 && scales == 0, t.name + " is mixed as written out (" + std::to_string(wrong) + " codes, " +
                                                 std::to_string(scales) + " scales differ)");
        }
        id_both = p.identity();
        p.release();
        check(id_both != 0 && p.identity() == id_both, "the mix has an identity, which outlives its memory");
    }
    {
        DensePatch p;
        check(p.open(stack, "", ts, err) && p.changed() == 2 && p.find("blk.0.attn_qkv.weight") == nullptr, "the deltas alone");
        xolotl::core::LoadPlan plan;
        DensePatch::Batch* b = p.batch(pack, kSection);
        for (const auto& t : ts)
            if (const auto* s = p.find(t.name)) b->add(t, *s, plan);
        check(read_host(plan) && b->run(err) && p.identity() != id_both, "another mix has another identity");
    }

    const auto refused = [&](const std::string& s, const std::string& w, const char* part, const char* what) {
        DensePatch p;
        std::string e;
        const bool ok = p.open(s, w, ts, e);
        check(!ok && e.find(part) != std::string::npos, std::string("refused: ") + what + " (" + e + ")");
    };
    std::vector<uint8_t> x;
    refused((dir / "absent").string(), "", "cannot be read", "a missing stack");
    refused("", (dir / "absent").string(), "XOLOTL_TENSOR_OVERRIDE", "a missing override");
    refused(whole, "", "not an LST1 file", "a GGUF as the stack");
    refused("", stack, "not a GGUF", "a stack as the override");
    refused(file(dir / "short", lst(ds).substr(0, 2000)), "", "short file", "a cut stack");
    refused(file(dir / "long", lst(ds) + "x"), "", "after the last entry", "a stack with bytes after it");
    refused(file(dir / "router", lst({delta(0, 10, 256, 128, 2)})), "", "router", "a delta on the router");
    refused(file(dir / "layer", lst({delta(9, 0, 256, 384, 2)})), "", "no int8 projection blk.9", "a layer the pack lacks");
    refused(file(dir / "shape", lst({delta(0, 0, 256, 128, 2)})), "", "not the pack's shape", "a delta of another shape");
    refused(file(dir / "twice", lst({ds[0], ds[0]})), "", "twice", "one projection twice");
    refused("", file(dir / "type", gguf("blk.0.attn_gate.weight", 256, 128, 1, x)), "not a Q8_0", "an override that is not Q8_0");
    refused("", file(dir / "rows", gguf("blk.0.attn_gate.weight", 256, 256, 8, x)), "not the pack's shape", "an override of another shape");
    refused("", file(dir / "cut", gguf("blk.0.attn_gate.weight", 256, 128, 8, x).substr(0, 9000)), "past the end", "a cut override");
    {
        std::vector<Delta> nan = {ds[1]};
        nan[0].b[7] = NAN;
        DensePatch p;
        const bool opens = p.open(file(dir / "nan", lst(nan)), "", ts, err);
        xolotl::core::LoadPlan plan;
        DensePatch::Batch* b = p.batch(pack, kSection);
        b->add(ts[2], *p.find(ts[2].name), plan);
        const bool ran = read_host(plan) && b->run(err);
        check(opens && !ran && err.find("non-finite") != std::string::npos, "refused: a NaN (" + err + ")");
    }
    fs::remove_all(dir);
    std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
