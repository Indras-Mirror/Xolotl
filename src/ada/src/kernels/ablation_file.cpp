// src/kernels/ablation_file.cpp - reads the ablation sidecar (ablation.hpp).
#include "xolotl/kernels/ablation.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace xolotl::kernels {

bool read_abl(const std::string& spec, int n_layers, int n_embd, AblFile& out, std::string& err, bool switched) {
    std::string path = spec;
    float scale = 1.0f;
    if (const size_t c = spec.rfind(':'); c != std::string::npos && c + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + c + 1, &end);
        if (end && *end == '\0') scale = v, path = spec.substr(0, c);
    }
    std::ifstream f(path, std::ios::binary);
    char magic[4] = {};
    int32_t E = 0, nl = 0, k = 0;
    const auto rd = [&](void* p, size_t n) { return (bool) f.read((char*) p, (std::streamsize) n); };
    if (!f || !rd(magic, 4) || !rd(&E, 4) || E != n_embd) {
        err = path + ": not an ablation file of width " + std::to_string(n_embd);
        return false;
    }
    out.layers.assign((size_t) n_layers, {});
    const bool one = std::memcmp(magic, "ABLQ", 4) == 0, v3 = std::memcmp(magic, "ABL3", 4) == 0;
    if (!one && !v3 && std::memcmp(magic, "ABL2", 4) != 0) {
        err = path + ": not an ABLQ, ABL2 or ABL3 file";
        return false;
    }
    if ((!one && !rd(&nl, 4)) || !rd(&k, 4) || k < 1 || k > 8 || nl < 0 || nl > 4096) {
        err = path + ": bad header";
        return false;
    }
    std::vector<float> q((size_t) E * k);
    for (int l = 0; l < (one ? 1 : nl); ++l) {
        int32_t kk = k;
        float a = 1.0f, b = 1.0f;
        if (!one && (!rd(&kk, 4) || !rd(&a, 4))) kk = -1;
        b = a;
        if (v3 && !rd(&b, 4)) kk = -1;
        if (kk < 0 || kk > k || !rd(q.data(), q.size() * 4)) {
            err = path + ": bad record " + std::to_string(l);
            return false;
        }
        for (int d = one ? 0 : l; d < (one ? n_layers : l + 1); ++d) {
            if (d >= n_layers || kk == 0) continue;
            AblFile::Layer& L = out.layers[(size_t) d];
            L.k = kk, L.s0 = a * scale, L.s1 = b * scale;
            L.q.resize((size_t) E * kk);
            for (int e = 0; e < E; ++e)
                for (int j = 0; j < kk; ++j) L.q[(size_t) e * kk + j] = q[(size_t) e * k + j];
        }
    }
    out.gates.clear();
    if (char tag[4]; rd(tag, 4) && std::memcmp(tag, "GATE", 4) == 0) {
        if (!switched) {
            err = path + ": switched on per prompt (a GATE record), which this model does not run";
            return false;
        }
        int32_t n = 0;
        bool ok = rd(&n, 4) && n >= 1 && n <= 64;
        for (int i = 0; ok && i < n; ++i) {
            AblFile::Gate g;
            int32_t l = -1;
            g.w.resize((size_t) E);
            ok = rd(&l, 4) && rd(&g.bias, 4) && rd(g.w.data(), g.w.size() * 4) && l >= 0 && l < n_layers;
            g.layer = l;
            out.gates.push_back(std::move(g));
        }
        if (!ok) {
            err = path + ": bad GATE record";
            return false;
        }
    }
    int on = 0;
    for (const auto& L : out.layers) on += L.k > 0 && (L.s0 != 0.0f || L.s1 != 0.0f);
    char buf[64];
    std::snprintf(buf, sizeof buf, " x%.3g: %d of %d blocks", scale, on, n_layers);
    out.summary = path + buf;
    return true;
}

}  // namespace xolotl::kernels
