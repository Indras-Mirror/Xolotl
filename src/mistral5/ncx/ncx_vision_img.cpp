// ncx_vision_img.cpp - image file -> normalised [3, H, W] float for the Pixtral encoder (see ncx_vision.hpp).
// Follows mistral_common's ImageEncoder: alpha composited on white, RGB, size rule (longest side <= max_image_size,
// each side rounded up to a multiple of patch*merge = 28), bicubic resize (PIL kernel a = -0.5, support widened when
// shrinking, 8-bit rounding after each pass like PIL), x/255, (x - mean) / std with the CLIP mean/std.
#include "ncx_vision.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

namespace {

constexpr long long kMaxImagePixels = 64LL * 1000 * 1000;  // 64 MP: above this ncx_load_image_rgb refuses the file

double cubic(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// PIL-style 1-D resample coefficients: for each output i, taps [lo, lo+cnt) with normalised weights
void coeffs(int in, int out, std::vector<int>& lo, std::vector<int>& cnt, std::vector<double>& w, int& ksize) {
    const double scale = (double)in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    ksize = (int)std::ceil(support) * 2 + 1;
    lo.assign(out, 0), cnt.assign(out, 0), w.assign((size_t)out * ksize, 0.0);
    for (int i = 0; i < out; ++i) {
        const double c = (i + 0.5) * scale;
        int x0 = (int)std::floor(c - support + 0.5);  // PIL: (int)(center - support + 0.5)
        if (x0 < 0) x0 = 0;
        int x1 = (int)std::floor(c + support + 0.5);
        if (x1 > in) x1 = in;
        double tot = 0;
        for (int x = x0; x < x1; ++x) {
            const double v = cubic((x - c + 0.5) / fscale);
            w[(size_t)i * ksize + (x - x0)] = v;
            tot += v;
        }
        if (tot != 0)
            for (int x = x0; x < x1; ++x) w[(size_t)i * ksize + (x - x0)] /= tot;
        lo[i] = x0, cnt[i] = x1 - x0;
    }
}

inline float clip8(double v) { return (float)std::min(255.0, std::max(0.0, std::floor(v + 0.5))); }

}  // namespace

bool ncx_load_image_rgb(const std::string& path, int th, int tw, std::vector<float>& chw, int* out_h, int* out_w, int max_side) {
    int w = 0, h = 0, comp = 0;
    // refuse a huge picture before it is decoded: the RGBA decode plus the float copy cost 16 bytes per pixel (20000 x 20000 = 6.4 GB)
    if (!stbi_info(path.c_str(), &w, &h, &comp) || w <= 0 || h <= 0 || (long long)w * (long long)h > kMaxImagePixels) return false;
    unsigned char* px = stbi_load(path.c_str(), &w, &h, &comp, 4);
    if (!px || w <= 0 || h <= 0) {
        if (px) stbi_image_free(px);
        return false;
    }
    // composite on white -> RGB float [h][w][3] in 0..255
    std::vector<float> rgb((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        const float a = px[i * 4 + 3] / 255.0f;
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = clip8(px[i * 4 + c] * a + 255.0f * (1.0f - a));
    }
    stbi_image_free(px);
    if (th <= 0 || tw <= 0) {
        double ww = w, hh = h;
        const double ratio = std::max(hh / max_side, ww / max_side);
        if (ratio > 1.0) {
            ww = std::round(ww / ratio);
            hh = std::round(hh / ratio);
        }
        tw = ((int)ww - 1) / 28 * 28 + 28;
        th = ((int)hh - 1) / 28 * 28 + 28;
    }
    // horizontal pass then vertical pass (PIL order), 8-bit rounding between
    std::vector<float> tmp((size_t)h * tw * 3), dst((size_t)th * tw * 3);
    if (tw == w) tmp = rgb;
    else {
        std::vector<int> lo, cnt;
        std::vector<double> wt;
        int ks;
        coeffs(w, tw, lo, cnt, wt, ks);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < tw; ++x)
                for (int c = 0; c < 3; ++c) {
                    double s = 0;
                    for (int t = 0; t < cnt[x]; ++t) s += wt[(size_t)x * ks + t] * rgb[((size_t)y * w + lo[x] + t) * 3 + c];
                    tmp[((size_t)y * tw + x) * 3 + c] = clip8(s);
                }
    }
    if (th == h) dst = tmp;
    else {
        std::vector<int> lo, cnt;
        std::vector<double> wt;
        int ks;
        coeffs(h, th, lo, cnt, wt, ks);
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < tw; ++x)
                for (int c = 0; c < 3; ++c) {
                    double s = 0;
                    for (int t = 0; t < cnt[y]; ++t) s += wt[(size_t)y * ks + t] * tmp[((size_t)(lo[y] + t) * tw + x) * 3 + c];
                    dst[((size_t)y * tw + x) * 3 + c] = clip8(s);
                }
    }
    static const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    chw.resize((size_t)3 * th * tw);
    for (int c = 0; c < 3; ++c)
        for (size_t i = 0; i < (size_t)th * tw; ++i) chw[(size_t)c * th * tw + i] = (dst[i * 3 + c] / 255.0f - mean[c]) / stdv[c];
    if (out_h) *out_h = th;
    if (out_w) *out_w = tw;
    return true;
}
