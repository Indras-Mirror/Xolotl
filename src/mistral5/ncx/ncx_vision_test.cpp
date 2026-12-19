// ncx_vision_test - run the Pixtral vision encoder of a NemoChonk Vision pack on one image.
//   ncx_vision_test --pack Vision.strata --image X.png [--size HxW] [--cpu|--gpu|--auto] [--threads N] [--reps N]
//                   [--fp32 (default: fp32 activations + GEMMs) | --tf32 (fp32 activations, TF32 GEMMs on GPU) | --bf16 (reference numerics)]
//                   [--dump out.bin (bf16 [n_tokens, 3072])] [--dump-input in.f32 (float [3, H, W])]
//   or --input-f32 in.f32 --size HxW to feed an already normalised image.
#include "ncx_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static float bf(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// --cap-test: the image loader refuses a picture above the pixel cap from its header alone (no decode, no allocation) and still loads a small one
static int cap_test() {
    const std::string big = "ncx_cap_test_big.png", small = "ncx_cap_test_small.ppm";
    {   // PNG signature + IHDR claiming 20000 x 20000 (400 MP), nothing else: stbi_info reads only this
        static const unsigned char png[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, 'I', 'H', 'D', 'R', 0, 0, 0x4E, 0x20, 0, 0, 0x4E, 0x20, 8, 6, 0, 0, 0, 0, 0, 0, 0};
        FILE* f = std::fopen(big.c_str(), "wb");
        if (!f) return 1;
        std::fwrite(png, 1, sizeof png, f);
        std::fclose(f);
    }
    {
        FILE* f = std::fopen(small.c_str(), "wb");
        if (!f) return 1;
        std::fputs("P6\n4 4\n255\n", f);
        for (int i = 0; i < 48; ++i) std::fputc(i * 5, f);
        std::fclose(f);
    }
    std::vector<float> chw;
    int h = 0, w = 0;
    const bool big_ok = ncx_load_image_rgb(big, 0, 0, chw, &h, &w);
    const bool small_ok = ncx_load_image_rgb(small, 0, 0, chw, &h, &w);
    std::remove(big.c_str());
    std::remove(small.c_str());
    std::printf("[cap-test] 20000x20000 PNG refused: %s; 4x4 PPM loaded (%dx%d): %s\n", big_ok ? "NO" : "yes", h, w, small_ok ? "yes" : "NO");
    return (!big_ok && small_ok) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--cap-test") return cap_test();
    std::string pack, image, inf32, dump, dump_in, mode = "auto";
    int th = 0, tw = 0, threads = 0, reps = 3, dev = 0;
    bool fp32 = true, tf32 = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--pack") pack = nx();
        else if (a == "--image") image = nx();
        else if (a == "--input-f32") inf32 = nx();
        else if (a == "--dump") dump = nx();
        else if (a == "--dump-input") dump_in = nx();
        else if (a == "--size") {
            std::string s = nx();
            if (std::sscanf(s.c_str(), "%dx%d", &th, &tw) != 2) th = tw = 0;
        } else if (a == "--cpu") mode = "cpu";
        else if (a == "--gpu") mode = "gpu";
        else if (a == "--auto") mode = "auto";
        else if (a == "--fp32") fp32 = true, tf32 = false;
        else if (a == "--bf16") fp32 = tf32 = false;
        else if (a == "--tf32") fp32 = tf32 = true;
        else if (a == "--threads") threads = std::atoi(nx().c_str());
        else if (a == "--reps") reps = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--device") dev = std::atoi(nx().c_str());
        else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (pack.empty() || (image.empty() && inf32.empty())) {
        std::fprintf(stderr, "usage: ncx_vision_test --pack Vision.strata --image X.png [--size HxW] [--cpu|--gpu|--auto] "
                             "[--threads N] [--reps N] [--fp32|--tf32|--bf16] [--dump out.bin] [--dump-input in.f32]\n");
        return 2;
    }
    std::vector<float> chw;
    int h = th, w = tw;
    if (!image.empty()) {
        if (!ncx_load_image_rgb(image, th, tw, chw, &h, &w)) {
            std::fprintf(stderr, "cannot load image %s\n", image.c_str());
            return 1;
        }
    } else {
        if (h <= 0 || w <= 0) {
            std::fprintf(stderr, "--input-f32 needs --size HxW\n");
            return 2;
        }
        chw.resize((size_t)3 * h * w);
        FILE* f = std::fopen(inf32.c_str(), "rb");
        if (!f || std::fread(chw.data(), 4, chw.size(), f) != chw.size()) {
            std::fprintf(stderr, "cannot read %s\n", inf32.c_str());
            return 1;
        }
        std::fclose(f);
    }
    if (!dump_in.empty()) {
        FILE* f = std::fopen(dump_in.c_str(), "wb");
        if (f) {
            std::fwrite(chw.data(), 4, chw.size(), f);
            std::fclose(f);
        }
    }
    std::string why;
    const bool gpu = ncx_vision_pick_gpu(mode, dev, &why);
    if (!gpu) why += std::string(", ") + ncx_vision_cpu_isa();
    std::printf("image %dx%d -> %d patches, %d tokens; path: %s (%s), activations %s\n", h, w, (h / 14) * (w / 14), (h / 28) * (w / 28),
                gpu ? "GPU" : "CPU", why.c_str(), !fp32 ? "bf16" : (tf32 && gpu) ? "fp32, TF32 GEMMs" : "fp32");
    NcxVision vis;
    vis.cuda_device = dev;
    vis.threads = threads;
    vis.fp32_activations = fp32;
    vis.allow_tf32 = tf32;
    std::string err;
    double t0 = now_ms();
    if (!vis.load(pack, gpu, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = now_ms() - t0;
    std::vector<uint16_t> out;
    int gh = 0, gw = 0;
    double best = 1e30, first = 0, st[4] = {0, 0, 0, 0};
    for (int r = 0; r < reps; ++r) {
        t0 = now_ms();
        if (!vis.encode(chw.data(), h, w, out, gh, gw, err)) {
            std::fprintf(stderr, "encode failed: %s\n", err.c_str());
            return 1;
        }
        const double e = now_ms() - t0;
        if (r == 0) first = e;
        if (e < best) {
            best = e;
            std::memcpy(st, vis.last_ms, sizeof st);
        }
    }
    const size_t nt = (size_t)gh * gw;
    double s = 0, s2 = 0, sa = 0, mn = 1e30, mx = -1e30;
    size_t bad = 0;
    for (uint16_t u : out) {
        const float v = bf(u);
        if (!std::isfinite(v)) {
            ++bad;
            continue;
        }
        s += v, s2 += (double)v * v, sa += std::fabs(v);
        mn = std::min(mn, (double)v), mx = std::max(mx, (double)v);
    }
    const double cnt = (double)out.size() - bad;
    const double mean = s / cnt, sd = std::sqrt(std::max(0.0, s2 / cnt - mean * mean));
    double rn = 0;  // mean per-token L2 norm
    for (size_t t = 0; t < nt; ++t) {
        double q = 0;
        for (int c = 0; c < 3072; ++c) q += (double)bf(out[t * 3072 + c]) * bf(out[t * 3072 + c]);
        rn += std::sqrt(q);
    }
    rn /= std::max<size_t>(1, nt);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    {
        std::vector<int> ids, rows;
        ncx_vision_image_tokens(gh, gw, ids, rows);
        std::printf("n_tokens %zu (grid %dx%d), dim 3072; prompt tokens %zu ([IMG] x%zu, [IMG_BREAK] x%d, [IMG_END] x1), first row ids:", nt, gh, gw,
                    ids.size(), nt, gh - 1);
        for (int i = 0; i < gw + 1 && i < (int)ids.size(); ++i) std::printf(" %d", ids[(size_t)i]);
        std::printf(" ... last %d\n", ids.empty() ? -1 : ids.back());
    }
    std::printf("load %.0f ms; encode first %.1f ms, best of %d %.1f ms (patch+ln_pre %.1f, 30 layers %.1f, merger+adapter %.1f)\n",
                load_ms, first, reps, best, st[0], st[1], st[2]);
    std::printf("vram %.3f GiB (%zu B), ram %.3f GiB (%zu B)\n", vis.vram_bytes() / gib, vis.vram_bytes(), vis.ram_bytes() / gib,
                vis.ram_bytes());
    std::printf("stats: mean %.5f std %.5f min %.4f max %.4f mean|x| %.5f token-L2 %.3f nonfinite %zu\n", mean, sd, mn, mx,
                sa / cnt, rn, bad);
    std::printf("token0[0:8]:");
    for (int c = 0; c < 8 && !out.empty(); ++c) std::printf(" %.4f", bf(out[c]));
    std::printf("\n");
    if (!dump.empty()) {
        FILE* f = std::fopen(dump.c_str(), "wb");
        if (!f || std::fwrite(out.data(), 2, out.size(), f) != out.size()) {
            std::fprintf(stderr, "cannot write %s\n", dump.c_str());
            return 1;
        }
        std::fclose(f);
        std::printf("wrote %s\n", dump.c_str());
    }
    return bad ? 3 : 0;
}
