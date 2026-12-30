// src/models/minicpmo/hearing.cpp - hearing.hpp.
#include "models/minicpmo/hearing.hpp"
#include "models/minicpmo/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace xolotl::models::minicpmo {
namespace {

constexpr int W = Hearing::kWidth, F = Hearing::kFf;
constexpr float kEps = 1e-5f;
constexpr int kSecondRows = 50;                       // the encoder's rows of a second
constexpr int kMaxRows = Hearing::kMaxFrames / 2;     // of one convolution

struct Linear {
    const uint16_t *w = nullptr, *b = nullptr;
};
struct Layer {
    Linear norm1, q, k, v, o, norm2, up, down;
};

}  // namespace

Hearing::Ear::~Ear() {
    if (cache != nullptr) cudaFree(cache);
}

struct Hearing::Impl {
    Weights weights;
    Linear conv1, conv2, out_norm, proj1, proj2;
    const uint16_t* positions = nullptr;
    Layer layers[kLayers];
    int core = 0;
    cudaStream_t s = nullptr;
    float* mem = nullptr;
    uint64_t mem_bytes = 0;
    float *in = nullptr, *wide = nullptr, *a = nullptr, *b = nullptr;                                          // the convolutions'
    float *x = nullptr, *n = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *y = nullptr, *h = nullptr;    // the layers'
    float *p = nullptr, *out = nullptr;                                                                        // the projection's

    ~Impl() {
        if (mem != nullptr) cudaFree(mem);
        if (s != nullptr) cudaStreamDestroy(s);
    }

    /// `frames` rows of mel values through the two convolutions into `b`, half as many rows.
    int convolve(const float* mel, int frames) {
        const int half = (frames - 1) / 2 + 1;
        cudaMemcpyAsync(in, mel, (size_t) frames * kMels * sizeof(float), cudaMemcpyHostToDevice, s);
        ops::conv_rows(in, wide, frames, frames, kMels, 3, 1, 1, s);
        ops::linear(wide, conv1.w, conv1.b, a, frames, kMels * 3, W, s);
        ops::activate(a, (int64_t) frames * W, ops::Act::Gelu, s);
        ops::conv_rows(a, wide, frames, half, W, 3, 2, 1, s);
        ops::linear(wide, conv2.w, conv2.b, b, half, W * 3, W, s);
        ops::activate(b, (int64_t) half * W, ops::Act::Gelu, s);
        return half;
    }

    /// `rows` rows of `from` through the layers behind what the ear has heard, and their means after the projection to `dst` on the host.
    void layers_and_projection(Ear& ear, const float* from, int rows, float* dst) {
        cudaMemcpyAsync(x, from, (size_t) rows * W * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ops::add(x, positions + (size_t) ear.past * W, (int64_t) rows * W, s);
        const int64_t all = (int64_t) rows * W;
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            ops::layer_norm(x, L.norm1.w, L.norm1.b, n, rows, W, kEps, s);
            ops::linear(n, L.q.w, L.q.b, q, rows, W, W, s);
            ops::linear(n, L.k.w, nullptr, k, rows, W, W, s);
            ops::linear(n, L.v.w, L.v.b, v, rows, W, W, s);
            ops::to_half(k, ear.keys(l) + (size_t) ear.past * W, all, s);
            ops::to_half(v, ear.values(l) + (size_t) ear.past * W, all, s);
            ops::attend(q, ear.keys(l), ear.values(l), y, rows, ear.past, kHeads, W / kHeads, false, s);
            ops::linear(y, L.o.w, L.o.b, n, rows, W, W, s);
            ops::add(x, n, all, s);
            ops::layer_norm(x, L.norm2.w, L.norm2.b, n, rows, W, kEps, s);
            ops::linear(n, L.up.w, L.up.b, h, rows, W, F, s);
            ops::activate(h, (int64_t) rows * F, ops::Act::Gelu, s);
            ops::linear(h, L.down.w, L.down.b, n, rows, F, W, s);
            ops::add(x, n, all, s);
        }
        ear.past += rows;
        ops::layer_norm(x, out_norm.w, out_norm.b, n, rows, W, kEps, s);
        ops::linear(n, proj1.w, proj1.b, p, rows, W, core, s);
        ops::activate(p, (int64_t) rows * core, ops::Act::Relu, s);
        ops::linear(p, proj2.w, proj2.b, h, rows, core, core, s);   // (h holds rows of 4096, the core is narrower)
        const int m = rows / kPool;
        if (m > 0) {
            ops::pool(h, out, m, core, kPool, s);
            cudaMemcpyAsync(dst, out, (size_t) m * core * sizeof(float), cudaMemcpyDeviceToHost, s);
        }
        if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess) throw std::runtime_error(std::string("hearing: ") + cudaGetErrorString(e));
    }
};

Hearing::Hearing() : p_(new Impl) {}
Hearing::~Hearing() = default;
uint64_t Hearing::device_bytes() const { return p_->weights.bytes() + p_->mem_bytes; }

bool Hearing::load(const Parts& parts, int core_width, std::string& err) {
    Impl& m = *p_;
    m.core = core_width;
    if (core_width > F) {
        err = "hearing: a core of " + std::to_string(core_width);
        return false;
    }
    const auto lin = [&](const std::string& name, int64_t out, int64_t in, Linear& l, bool bias = true) {
        m.weights.want(name + ".weight", {out, in}, &l.w);
        if (bias) m.weights.want(name + ".bias", {out}, &l.b);
    };
    const auto norm = [&](const std::string& name, Linear& l) {
        m.weights.want(name + ".weight", {W}, &l.w);
        m.weights.want(name + ".bias", {W}, &l.b);
    };
    m.weights.want("apm.conv1.weight", {W, kMels, 3}, &m.conv1.w);
    m.weights.want("apm.conv1.bias", {W}, &m.conv1.b);
    m.weights.want("apm.conv2.weight", {W, W, 3}, &m.conv2.w);
    m.weights.want("apm.conv2.bias", {W}, &m.conv2.b);
    m.weights.want("apm.embed_positions.weight", {kPositions, W}, &m.positions);
    for (int l = 0; l < kLayers; ++l) {
        const std::string at = "apm.layers." + std::to_string(l) + ".";
        Layer& L = m.layers[l];
        norm(at + "self_attn_layer_norm", L.norm1);
        lin(at + "self_attn.q_proj", W, W, L.q);
        lin(at + "self_attn.k_proj", W, W, L.k, false);
        lin(at + "self_attn.v_proj", W, W, L.v);
        lin(at + "self_attn.out_proj", W, W, L.o);
        norm(at + "final_layer_norm", L.norm2);
        lin(at + "fc1", F, W, L.up);
        lin(at + "fc2", W, F, L.down);
    }
    norm("apm.layer_norm", m.out_norm);
    lin("audio_projection_layer.linear1", core_width, W, m.proj1);
    lin("audio_projection_layer.linear2", core_width, core_width, m.proj2);
    if (!m.weights.load(parts, err)) {
        err = "hearing: " + err;
        return false;
    }
    const size_t R = kSecondRows;
    const std::vector<std::pair<float**, size_t>> bufs = {
        {&m.in, (size_t) kMaxFrames * kMels}, {&m.wide, (size_t) std::max(kMaxFrames * kMels * 3, kMaxRows * W * 3)}, {&m.a, (size_t) kMaxFrames * W},
        {&m.b, (size_t) kMaxRows * W}, {&m.x, R * W}, {&m.n, R * W}, {&m.q, R * W}, {&m.k, R * W}, {&m.v, R * W}, {&m.y, R * W}, {&m.h, R * F},
        {&m.p, R * core_width}, {&m.out, R * core_width}};
    size_t floats = 0;
    for (const auto& [at, n] : bufs) floats += (n + 63) & ~(size_t) 63;
    m.mem_bytes = floats * sizeof(float);
    if (cudaMalloc((void**) &m.mem, m.mem_bytes) != cudaSuccess || cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "hearing: out of device memory for the work buffers";
        return false;
    }
    float* at = m.mem;
    for (const auto& [dst, n] : bufs) *dst = at, at += (n + 63) & ~(size_t) 63;
    return true;
}

std::unique_ptr<Hearing::Ear> Hearing::ear(std::string& err) const {
    std::unique_ptr<Ear> e(new Ear);
    if (cudaMalloc((void**) &e->cache, (size_t) kLayers * 2 * kPositions * W * sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        e->cache = nullptr;
        err = "hearing: out of device memory for a listener's keys and values";
        return nullptr;
    }
    return e;
}

bool Hearing::listen(Ear& ear, const float* pcm, int64_t n, std::vector<float>& rows, std::string& err) try {
    std::vector<float> mel;
    int before = 0;
    rows.clear();
    if (!ear.mel.push(pcm, n, mel, before)) return true;
    const int frames = (int) (mel.size() / kMels), half = (frames - 1) / 2 + 1, skip = (before + 1) / 2;
    // the frames after the second leave with the rows they fill, as the release does it
    const int own = half - skip - (MelStream::kExtra + 1) / 2;
    if (ear.past + half >= kPositions) ear.past = 0;   // the positions are used up: the encoder starts to listen anew
    if (own <= 0 || own > kSecondRows) {
        err = "hearing: " + std::to_string(own) + " rows in a second";
        return false;
    }
    p_->convolve(mel.data(), frames);
    rows.resize((size_t) (own / kPool) * p_->core);
    p_->layers_and_projection(ear, p_->b + (size_t) skip * W, own, rows.data());
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Hearing::read(const float* pcm, int64_t n, std::vector<float>& rows, std::string& err) try {
    rows.clear();
    std::unique_ptr<Ear> e = ear(err);
    if (!e) return false;
    for (int64_t at = 0; at < n; at += 30 * kRate) {
        const std::vector<float> mel = mel_clip(pcm + at, std::min<int64_t>(n - at, 30 * kRate));
        const int half = p_->convolve(mel.data(), (int) (mel.size() / kMels));
        e->past = 0;
        for (int r = 0; r < half; r += kSecondRows) {
            const int take = std::min(kSecondRows, half - r);
            const size_t had = rows.size();
            rows.resize(had + (size_t) (take / kPool) * p_->core);
            p_->layers_and_projection(*e, p_->b + (size_t) r * W, take, rows.data() + had);
        }
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace xolotl::models::minicpmo
