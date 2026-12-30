// src/models/minicpmo/mel.cpp - mel.hpp.
#include "models/minicpmo/mel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xolotl::models::minicpmo {
namespace {

constexpr int kBins = kFft / 2 + 1;

struct Tables {
    std::vector<float> re, im;       // [bins][400]: the window times the bin's cosine and sine
    std::vector<float> filter;       // [80][bins]
    int lo[kMels], hi[kMels];        // a filter's bins that are not zero
    Tables() : re(kBins * kFft), im(kBins * kFft), filter(kMels * kBins) {
        const double pi = 3.14159265358979323846;
        for (int b = 0; b < kBins; ++b)
            for (int i = 0; i < kFft; ++i) {
                const double w = 0.5 - 0.5 * std::cos(2 * pi * i / kFft), a = 2 * pi * ((int64_t) b * i % kFft) / kFft;
                re[(size_t) b * kFft + i] = (float) (w * std::cos(a));
                im[(size_t) b * kFft + i] = (float) (-w * std::sin(a));
            }
        // Slaney's mel scale: even up to 1 kHz, logarithmic above; triangles of equal area
        const double step = 200.0 / 3, knee = 1000.0 / step, rise = std::log(6.4) / 27;
        const double top = knee + std::log(kRate / 2 / 1000.0) / rise;
        double f[kMels + 2];
        for (int i = 0; i < kMels + 2; ++i) {
            const double m = top * i / (kMels + 1);
            f[i] = m < knee ? m * step : 1000.0 * std::exp(rise * (m - knee));
        }
        for (int m = 0; m < kMels; ++m) {
            lo[m] = kBins, hi[m] = 0;
            for (int b = 0; b < kBins; ++b) {
                const double hz = (double) (kRate / 2) * b / (kBins - 1);
                const double v = std::min((hz - f[m]) / (f[m + 1] - f[m]), (f[m + 2] - hz) / (f[m + 2] - f[m + 1]));
                if (v <= 0) continue;
                filter[(size_t) m * kBins + b] = (float) (v * 2 / (f[m + 2] - f[m]));
                lo[m] = std::min(lo[m], b), hi[m] = b + 1;
            }
        }
    }
};
const Tables& tables() {
    static const Tables t;
    return t;
}

// frame t of the sound (its centre at sample 160 t, the sound mirrored at both ends): log10 of the mel powers
void frame(const float* pcm, int64_t n, int64_t t, float* out) {
    const Tables& tb = tables();
    float x[kFft], power[kBins];
    for (int i = 0; i < kFft; ++i) {
        int64_t s = t * kHop - kFft / 2 + i;
        if (s < 0) s = -s;
        if (s >= n) s = 2 * (n - 1) - s;
        x[i] = pcm[s];
    }
    for (int b = 0; b < kBins; ++b) {
        const float *c = &tb.re[(size_t) b * kFft], *d = &tb.im[(size_t) b * kFft];
        double re = 0, im = 0;
        for (int i = 0; i < kFft; ++i) re += (double) x[i] * c[i], im += (double) x[i] * d[i];
        power[b] = (float) (re * re + im * im);
    }
    for (int m = 0; m < kMels; ++m) {
        float s = 0;
        for (int b = tb.lo[m]; b < tb.hi[m]; ++b) s += tb.filter[(size_t) m * kBins + b] * power[b];
        out[m] = std::log10(std::max(s, 1e-10f));
    }
}

float scaled(float v, float floor) { return (std::max(v, floor) + 4.0f) / 4.0f; }

}  // namespace

std::vector<float> mel_clip(const float* pcm, int64_t n, int64_t padded) {
    std::vector<float> x(pcm, pcm + n);
    x.resize((size_t) std::max(n, padded));
    const int64_t frames = (n + kHop - 1) / kHop, loud = std::min<int64_t>((int64_t) x.size() / kHop, frames + 2);   // (all others are silence)
    std::vector<float> out((size_t) loud * kMels);
    for (int64_t t = 0; t < loud; ++t) frame(x.data(), (int64_t) x.size(), t, &out[(size_t) t * kMels]);
    const float floor = *std::max_element(out.begin(), out.end()) - 8.0f;
    out.resize((size_t) std::min(frames, loud) * kMels);
    for (float& v : out) v = scaled(v, floor);
    return out;
}

bool MelStream::push(const float* pcm, int64_t n, std::vector<float>& out, int& before) {
    wait_.insert(wait_.end(), pcm, pcm + n);
    // the first second takes 1,030 ms, silence in front of what came in up to 1,035 ms
    constexpr int64_t kFirst = 16480, kFirstFill = 16560;
    if (seconds_ == 0 && (int64_t) wait_.size() < kFirstFill) wait_.insert(wait_.begin(), (size_t) (kFirstFill - (int64_t) wait_.size()), 0.0f);
    const int64_t need = seconds_ == 0 ? kFirst : kRate;
    out.clear();
    if ((int64_t) wait_.size() < need) return false;
    sound_.insert(sound_.end(), wait_.begin(), wait_.begin() + need);
    wait_.erase(wait_.begin(), wait_.begin() + need);
    ++seconds_;
    if ((int64_t) sound_.size() >= 30 * kRate) {   // the window loses its first ten seconds
        constexpr int64_t kDrop = 10 * kRate;
        sound_.erase(sound_.begin(), sound_.begin() + kDrop);
        frames_.erase(frames_.begin(), frames_.begin() + kDrop / kHop * kMels);
        fixed_ -= kDrop / kHop;
        base_ += kDrop / kHop;
        for (int64_t t = 0; t < 2; ++t) frame(sound_.data(), (int64_t) sound_.size(), t, &frames_[(size_t) t * kMels]);   // mirrored at the new start
    }
    return take(out, before);
}

bool MelStream::take(std::vector<float>& out, int& before) {
    const int64_t n = (int64_t) sound_.size(), all = n / kHop;
    frames_.resize((size_t) all * kMels);
    for (int64_t t = fixed_; t < all; ++t) frame(sound_.data(), n, t, &frames_[(size_t) t * kMels]);
    fixed_ = std::min(all, n < kFft / 2 ? 0 : (n - kFft / 2) / kHop + 1);
    if (base_ + fixed_ < given_ + kSecond + kExtra) return false;
    const float floor = n < 5 * kRate ? -10.0f : *std::max_element(frames_.begin(), frames_.end()) - 8.0f;
    const int64_t from = std::max<int64_t>(0, std::max<int64_t>(0, given_ - kExtra) - base_), to = std::min(all, given_ + kSecond + kExtra - base_);
    before = (int) (given_ - base_ - from);
    out.assign(frames_.begin() + from * kMels, frames_.begin() + to * kMels);
    for (float& v : out) v = scaled(v, floor);
    given_ += kSecond;
    return true;
}

}  // namespace xolotl::models::minicpmo
