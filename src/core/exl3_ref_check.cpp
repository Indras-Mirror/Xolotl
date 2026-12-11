// src/core/exl3_ref_check.cpp - gate for the M1 EXL3 CPU reference (src/core/exl3_ref.cpp).
//
//   exl3_ref_check <dump dir>
//
// <dump dir> is written by dump_ref.py (exllamav3 on the 4090) and holds one directory per linear with
//   manifest.json, suh/svh/trellis, the reconstructed weights and a random x and exllamav3's y.
// For every tensor the check prints:
//   decode   W_hat fp16 bit-exact vs ext.reconstruct()       (the codebook + ring + permutation)
//   full W   rel L1 vs LinearEXL3.get_weight_tensor()        (Hadamards + suh/svh; informational, fp16 rounding differs)
//   forward  rel L1 vs LinearEXL3.forward() (gate: < 1e-3)   (the whole linear)
// and PASS only when decode is bit-exact and forward rel L1 < 1e-3. Exits 1 on any failure.
#include "strata/core/exl3_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace strata::core::exl3;

namespace {

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize n = f.tellg();
    f.seekg(0);
    out.resize((size_t) n);
    return (bool) f.read((char*) out.data(), n);
}

bool load_u16(const std::string& path, size_t count, std::vector<uint16_t>& out) {
    std::vector<uint8_t> raw;
    if (!read_file(path, raw)) {
        std::fprintf(stderr, "  missing file %s\n", path.c_str());
        return false;
    }
    if (raw.size() != count * 2) {
        std::fprintf(stderr, "  %s: %zu bytes, expected %zu\n", path.c_str(), raw.size(), count * 2);
        return false;
    }
    out.resize(count);
    std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

std::string read_text(const std::string& path) {
    std::vector<uint8_t> raw;
    if (!read_file(path, raw)) return {};
    return std::string((const char*) raw.data(), raw.size());
}

double json_num(const std::string& t, const std::string& key, double dflt = 0.0) {
    const std::string pat = "\"" + key + "\"";
    size_t p = t.find(pat);
    if (p == std::string::npos) return dflt;
    p = t.find(':', p + pat.size());
    if (p == std::string::npos) return dflt;
    return std::strtod(t.c_str() + p + 1, nullptr);
}

std::string json_str(const std::string& t, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t p = t.find(pat);
    if (p == std::string::npos) return {};
    p = t.find(':', p + pat.size());
    if (p == std::string::npos) return {};
    const size_t q0 = t.find('"', p);
    if (q0 == std::string::npos) return {};
    const size_t q1 = t.find('"', q0 + 1);
    return t.substr(q0 + 1, q1 - q0 - 1);
}

double rel_l1(const uint16_t* a, const uint16_t* b, size_t count) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double x = f16_to_double(a[i]), y = f16_to_double(b[i]);
        num += std::fabs(x - y);
        den += std::fabs(y);
    }
    return den > 0.0 ? num / den : 0.0;
}

struct Result {
    bool pass = true;
};

Result check_tensor(const std::string& dir) {
    Result r;
    const std::string man = read_text(dir + "/manifest.json");
    if (man.empty()) {
        std::fprintf(stderr, "%s: no manifest.json\n", dir.c_str());
        r.pass = false;
        return r;
    }
    const int k = (int) json_num(man, "k");
    const int n = (int) json_num(man, "n");
    const double K = json_num(man, "K");
    const int tk = (int) json_num(man, "tk");
    const int tn = (int) json_num(man, "tn");
    const int tw = (int) json_num(man, "tile_u16");
    const int rows = (int) json_num(man, "rows");
    const std::string cbs = json_str(man, "codebook");
    const Codebook cb = cbs == "mul1" ? Codebook::Mul1 : cbs == "mcg" ? Codebook::Mcg : Codebook::ThreeInst;
    std::printf("%s  k=%d n=%d K=%.1f cb=%s tiles=%dx%d\n", json_str(man, "name").c_str(), k, n, K, cbs.c_str(), tk, tn);
    if (k <= 0 || n <= 0 || tk <= 0 || tn <= 0 || tw <= 0) {
        std::fprintf(stderr, "  bad manifest\n");
        r.pass = false;
        return r;
    }

    std::vector<uint16_t> suh, svh, trellis, w_rot_ref, w_full_ref, x, y_ref;
    if (!load_u16(dir + "/suh.f16.bin", (size_t) k, suh) ||
        !load_u16(dir + "/svh.f16.bin", (size_t) n, svh) ||
        !load_u16(dir + "/trellis.u16.bin", (size_t) tk * tn * tw, trellis) ||
        !load_u16(dir + "/w_rot.f16.bin", (size_t) k * n, w_rot_ref) ||
        !load_u16(dir + "/w_full.f16.bin", (size_t) k * n, w_full_ref) ||
        !load_u16(dir + "/x.f16.bin", (size_t) rows * k, x) ||
        !load_u16(dir + "/y.f16.bin", (size_t) rows * n, y_ref)) {
        r.pass = false;
        return r;
    }

    std::vector<uint16_t> w_rot((size_t) k * n), w_full((size_t) k * n), y((size_t) rows * n);
    decode_matrix(trellis.data(), k, n, K, cb, w_rot.data());

    size_t decode_bad = 0;
    for (size_t i = 0; i < w_rot.size(); ++i) decode_bad += (w_rot[i] != w_rot_ref[i]);
    const bool decode_ok = decode_bad == 0;
    std::printf("  decode : %s (%zu/%zu fp16 words differ)\n", decode_ok ? "PASS" : "FAIL", decode_bad, w_rot.size());

    reconstruct_full(trellis.data(), suh.data(), svh.data(), k, n, K, cb, w_full.data());
    const double full_l1 = rel_l1(w_full.data(), w_full_ref.data(), w_full.size());
    std::printf("  full W : rel L1 %.3e\n", full_l1);

    linear_forward(trellis.data(), suh.data(), svh.data(), k, n, K, cb, x.data(), rows, y.data());
    const double fwd_l1 = rel_l1(y.data(), y_ref.data(), y.size());
    const bool fwd_ok = fwd_l1 < 1e-3;
    std::printf("  forward: rel L1 %.3e %s\n", fwd_l1, fwd_ok ? "PASS" : "FAIL");

    r.pass = decode_ok && fwd_ok;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <dump dir>\n", argv[0]);
        return 2;
    }
    DIR* d = opendir(argv[1]);
    if (!d) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        struct stat st;
        const std::string path = std::string(argv[1]) + "/" + e->d_name;
        if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) names.push_back(e->d_name);
    }
    closedir(d);
    std::sort(names.begin(), names.end());

    int failed = 0;
    for (const std::string& name : names) {
        const std::string dir = std::string(argv[1]) + "/" + name;
        if (!check_tensor(dir).pass) {
            ++failed;
            std::printf("  => FAIL\n");
        } else {
            std::printf("  => PASS\n");
        }
    }
    std::printf("%s: %d/%zu tensors pass\n", failed ? "FAIL" : "PASS", (int) names.size() - failed, names.size());
    return failed ? 1 : 0;
}
