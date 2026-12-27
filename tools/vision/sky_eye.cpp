// tools/vision/sky_eye.cpp - xolotl-sky: the Sky-JEPA encoder (a small ViT trained from scratch on Linux desktops) on ggml, without torch.
// One vector per 16 x 16 pixels that says what is there and how it lies to the rest.  Rotary 2-D positions only, so any screen size works.
//
//   xolotl-sky --model <sky.gguf> [--gpu] [--threads N]
//
// Resident: READY <n_embd> <patch>, then per stdin line
//   ENC <picture.ppm> <out>   ->   OK <rows> <nx> <ny> <ms>   or   ERR <message>
//   QUIT
// The picture is an 8-bit P6 file and is read at its own size (what is left over right and below a whole patch is not read).
// <out>: int32 {'SVE1', rows, nx, ny, n_embd}, then float32 [rows][n_embd], row by row: the format of strata-vision.
// The model is AI/JEPA/sky/lejepa/model.py (class Eye); tools/pointer/sky_checkpoint.py writes the file.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Picture { int w = 0, h = 0; std::vector<unsigned char> rgb; };

bool read_ppm(const std::string& path, Picture& p) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int top = 0;
    bool ok = std::fscanf(f, "P6 %d %d %d", &p.w, &p.h, &top) == 3 && top == 255 && p.w > 0 && p.h > 0 && p.w <= 16384 && p.h <= 16384 && std::fgetc(f) == '\n';
    if (ok) {
        p.rgb.resize((size_t) p.w * p.h * 3);
        ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
    }
    std::fclose(f);
    return ok;
}

struct Sky {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_context* weights = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::map<std::string, ggml_tensor*> t;
    int d = 0, blocks = 0, heads = 0, patch = 0;
    float base = 100.0f;

    bool load(const std::string& path, bool gpu, int threads, std::string& err) {
        backend = gpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend) { err = gpu ? "no GPU for ggml" : "no CPU backend"; return false; }
        if (!gpu) ggml_backend_cpu_set_n_threads(backend, threads);
        gguf_context* g = gguf_init_from_file(path.c_str(), {true, &weights});
        if (!g) { err = "cannot read " + path; return false; }
        const auto num = [&](const char* key) { const int64_t k = gguf_find_key(g, (std::string("sky-jepa.") + key).c_str()); return k < 0 ? 0 : (int) gguf_get_val_u32(g, k); };
        d = num("embedding_length"); blocks = num("block_count"); heads = num("head_count"); patch = num("patch_size");
        const int64_t kb = gguf_find_key(g, "sky-jepa.rope_base");
        if (kb >= 0) base = gguf_get_val_f32(g, kb);
        bool ok = d > 0 && blocks > 0 && heads > 0 && patch > 0 && d % heads == 0 && d / heads % 4 == 0;
        if (!ok) err = "not a Sky-JEPA file: " + path;
        buffer = ok ? ggml_backend_alloc_ctx_tensors(weights, backend) : nullptr;
        if (ok && !buffer) { err = "no memory for the weights"; ok = false; }
        FILE* f = ok ? std::fopen(path.c_str(), "rb") : nullptr;
        std::vector<char> raw;
        for (int64_t i = 0; ok && i < gguf_get_n_tensors(g); ++i) {
            ggml_tensor* x = ggml_get_tensor(weights, gguf_get_tensor_name(g, i));
            raw.resize(ggml_nbytes(x));
            ok = f && std::fseek(f, (long) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i)), SEEK_SET) == 0 && std::fread(raw.data(), 1, raw.size(), f) == raw.size();
            if (ok) { ggml_backend_tensor_set(x, raw.data(), 0, raw.size()); t[ggml_get_name(x)] = x; }
            else err = "the file is cut short: " + path;
        }
        if (f) std::fclose(f);
        gguf_free(g);
        std::vector<std::string> need = {"p.weight", "p.bias", "n.weight", "n.bias"};
        for (int i = 0; ok && i < blocks; ++i)
            for (const char* n : {"n1", "n2", "qkv", "o", "f.0", "f.2", "qn", "kn"})
                for (const char* e : {".weight", ".bias"}) need.push_back("bl." + std::to_string(i) + "." + n + e);
        for (const auto& n : need) if (ok && !t.count(n)) { err = "missing tensor " + n; ok = false; }
        if (ok) alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return ok;
    }

    ggml_tensor* norm(ggml_context* c, ggml_tensor* x, const std::string& n) { return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), t[n + ".weight"]), t[n + ".bias"]); }
    ggml_tensor* linear(ggml_context* c, ggml_tensor* x, const std::string& n) { return ggml_add(c, ggml_mul_mat(c, t[n + ".weight"], x), t[n + ".bias"]); }
    // x [head, heads, rows]: the two halves (a, b) of each head -> (a cos - b sin, a sin + b cos)
    static ggml_tensor* turn(ggml_context* c, ggml_tensor* x, ggml_tensor* co, ggml_tensor* si) {
        const int64_t k = x->ne[0] / 2;
        ggml_tensor* a = ggml_view_3d(c, x, k, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
        ggml_tensor* b = ggml_view_3d(c, x, k, x->ne[1], x->ne[2], x->nb[1], x->nb[2], (size_t) k * x->nb[0]);
        return ggml_concat(c, ggml_sub(c, ggml_mul(c, a, co), ggml_mul(c, b, si)), ggml_add(c, ggml_mul(c, a, si), ggml_mul(c, b, co)), 0);
    }

    bool encode(const Picture& p, std::vector<float>& out, int& nx, int& ny, std::string& err) {
        nx = p.w / patch; ny = p.h / patch;
        if (nx < 1 || ny < 1) { err = "the picture is smaller than one patch"; return false; }
        const int64_t L = (int64_t) nx * ny, H = d / heads, Q = H / 4, S = (int64_t) patch * patch * 3;
        ggml_context* c = ggml_init({ggml_tensor_overhead() * (size_t) (blocks * 64 + 64) + ggml_graph_overhead_custom(4096, false), nullptr, true});
        ggml_cgraph* gf = ggml_new_graph_custom(c, 4096, false);
        ggml_tensor* px = ggml_new_tensor_2d(c, GGML_TYPE_F32, S, L);
        ggml_tensor* co = ggml_new_tensor_3d(c, GGML_TYPE_F32, H / 2, 1, L);
        ggml_tensor* si = ggml_new_tensor_3d(c, GGML_TYPE_F32, H / 2, 1, L);
        for (ggml_tensor* i : {px, co, si}) ggml_set_input(i);
        ggml_tensor* x = linear(c, px, "p");
        for (int i = 0; i < blocks; ++i) {
            const std::string b = "bl." + std::to_string(i) + ".";
            ggml_tensor* y = linear(c, norm(c, x, b + "n1"), b + "qkv");           // [3 d, L]
            const auto part = [&](int k) { return ggml_cont_3d(c, ggml_view_2d(c, y, d, L, y->nb[1], (size_t) k * d * y->nb[0]), H, heads, L); };
            ggml_tensor* q = ggml_permute(c, turn(c, norm(c, part(0), b + "qn"), co, si), 0, 2, 1, 3);   // [H, L, heads]
            ggml_tensor* k = ggml_permute(c, turn(c, norm(c, part(1), b + "kn"), co, si), 0, 2, 1, 3);
            ggml_tensor* v = ggml_permute(c, part(2), 0, 2, 1, 3);
            ggml_tensor* a = ggml_flash_attn_ext(c, q, ggml_cont(c, k), ggml_cont(c, v), nullptr, 1.0f / std::sqrt((float) H), 0.0f, 0.0f);   // [H, heads, L]
            ggml_prec_set_acc(a, GGML_PREC_F32);
            x = ggml_add(c, x, linear(c, ggml_reshape_2d(c, a, d, L), b + "o"));
            x = ggml_add(c, x, linear(c, ggml_gelu_erf(c, linear(c, norm(c, x, b + "n2"), b + "f.0")), b + "f.2"));
        }
        x = norm(c, x, "n");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        bool ok = true;
        for (int i = 0; ok && i < ggml_graph_n_nodes(gf); ++i)
            if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) { err = std::string("this card cannot run ") + ggml_op_name(ggml_graph_node(gf, i)->op); ok = false; }
        if (ok && !ggml_gallocr_alloc_graph(alloc, gf)) { err = "no memory for a picture of " + std::to_string(p.w) + " x " + std::to_string(p.h); ok = false; }
        if (ok) {
            std::vector<float> in((size_t) (S * L)), cs((size_t) (H / 2 * L)), sn(cs.size());
            for (int y = 0; y < ny; ++y) for (int xx = 0; xx < nx; ++xx) {
                const size_t r = (size_t) y * nx + xx;
                float* o = in.data() + r * S;
                for (int ch = 0; ch < 3; ++ch) for (int j = 0; j < patch; ++j) {
                    const unsigned char* s = p.rgb.data() + ((size_t) (y * patch + j) * p.w + (size_t) xx * patch) * 3 + ch;
                    for (int i = 0; i < patch; ++i) *o++ = (float) s[i * 3] / 127.5f - 1.0f;
                }
                for (int64_t i = 0; i < Q; ++i) {
                    const float f = std::pow(base, -(float) i / (float) Q);
                    cs[r * 2 * Q + i] = std::cos(y * f); sn[r * 2 * Q + i] = std::sin(y * f);
                    cs[r * 2 * Q + Q + i] = std::cos(xx * f); sn[r * 2 * Q + Q + i] = std::sin(xx * f);
                }
            }
            ggml_backend_tensor_set(px, in.data(), 0, in.size() * 4);
            ggml_backend_tensor_set(co, cs.data(), 0, cs.size() * 4);
            ggml_backend_tensor_set(si, sn.data(), 0, sn.size() * 4);
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            if (!ok) err = "the calculation failed";
            else { out.resize((size_t) (d * L)); ggml_backend_tensor_get(x, out.data(), 0, out.size() * 4); }
        }
        ggml_free(c);
        return ok;
    }
};
}  // namespace

int main(int argc, char** argv) {
    std::string model;
    bool gpu = false;
    int threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") gpu = true;
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else { model.clear(); break; }
    }
    if (model.empty()) { std::fprintf(stderr, "usage: xolotl-sky --model <sky.gguf> [--gpu] [--threads N]\n"); return 2; }
    ggml_log_set([](ggml_log_level l, const char* s, void*) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) std::fputs(s, stderr); }, nullptr);
    ggml_backend_load_all();
    Sky sky;
    std::string err, line;
    if (!sky.load(model, gpu, threads, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
    std::printf("READY %d %d\n", sky.d, sky.patch);
    std::fflush(stdout);
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") break;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t sp = line.rfind(' ');
        Picture p;
        std::vector<float> out;
        int nx = 0, ny = 0;
        err.clear();
        if (line.rfind("ENC ", 0) != 0 || sp == std::string::npos || sp <= 4) err = "expected: ENC <picture.ppm> <out>";
        else if (!read_ppm(line.substr(4, sp - 4), p)) err = "cannot read the picture " + line.substr(4, sp - 4);
        else if (sky.encode(p, out, nx, ny, err)) {
            const int32_t head[5] = {0x31455653, nx * ny, nx, ny, sky.d};
            FILE* f = std::fopen(line.substr(sp + 1).c_str(), "wb");
            const bool wrote = f && std::fwrite(head, 4, 5, f) == 5 && std::fwrite(out.data(), 4, out.size(), f) == out.size();
            if (!f || std::fclose(f) != 0 || !wrote) err = "cannot write " + line.substr(sp + 1);
        }
        if (err.empty()) std::printf("OK %d %d %d %.1f\n", nx * ny, nx, ny, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        else std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
    }
    return 0;
}
