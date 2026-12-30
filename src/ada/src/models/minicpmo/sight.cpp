// src/models/minicpmo/sight.cpp - sight.hpp.
#include "models/minicpmo/sight.hpp"
#include "models/minicpmo/ops.hpp"
#include "models/minicpmo/vocoder_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xolotl::models::minicpmo {
namespace {

constexpr int W = Sight::kWidth, F = Sight::kFf, P = Sight::kPatch * Sight::kPatch * 3;
constexpr float kEps = 1e-6f;

struct Linear {
    const uint16_t *w = nullptr, *b = nullptr;
};
struct Layer {
    Linear norm1, q, k, v, o, norm2, up, down;
};

// Pillow's bicubic filter (a = -0.5), its support widened when a picture shrinks; weights in 22-bit fixed point as Pillow has them
struct Filter {
    std::vector<int> first, count;
    std::vector<int32_t> weight;   // [out][most]
    int most = 0;
};
double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}
Filter filter(int in, int out) {
    Filter f;
    const double scale = (double) in / out, wide = std::max(scale, 1.0), support = 2.0 * wide;
    f.most = (int) std::ceil(support) * 2 + 1;
    f.weight.assign((size_t) out * f.most, 0);
    std::vector<double> w((size_t) f.most);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        const int lo = std::max((int) (center - support + 0.5), 0), n = std::min((int) (center + support + 0.5), in) - lo;
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += w[(size_t) i] = cubic((i + lo - center + 0.5) / wide);
        for (int i = 0; i < n; ++i) {
            const double v = (sum != 0.0 ? w[(size_t) i] / sum : w[(size_t) i]) * (1 << 22);
            f.weight[(size_t) o * f.most + i] = (int32_t) (v < 0 ? v - 0.5 : v + 0.5);
        }
        f.first.push_back(lo);
        f.count.push_back(n);
    }
    return f;
}
uint8_t byte(int32_t v) { return (uint8_t) std::clamp(v >> 22, 0, 255); }

}  // namespace

Sight::Size Sight::fit(int w, int h) {
    const double r = (double) w / h;
    const int th = (int) (kPixels / std::sqrt(r)), tw = (int) (th * r);
    const auto whole = [](int v) { return std::max((int) std::nearbyint(v / 56.0) * 56, 56); };
    return {whole(tw), whole(th)};
}

std::vector<uint8_t> Sight::resize(const uint8_t* rgb, Size from, Size to) {
    std::vector<uint8_t> a, b;
    const uint8_t* src = rgb;
    if (from.w != to.w) {
        const Filter f = filter(from.w, to.w);
        a.resize((size_t) to.w * from.h * 3);
        for (int y = 0; y < from.h; ++y)
            for (int x = 0; x < to.w; ++x)
                for (int c = 0; c < 3; ++c) {
                    int32_t s = 1 << 21;
                    for (int i = 0; i < f.count[(size_t) x]; ++i)
                        s += src[((size_t) y * from.w + f.first[(size_t) x] + i) * 3 + c] * f.weight[(size_t) x * f.most + i];
                    a[((size_t) y * to.w + x) * 3 + c] = byte(s);
                }
        src = a.data();
    }
    if (from.h == to.h) return from.w != to.w ? a : std::vector<uint8_t>(rgb, rgb + (size_t) to.w * to.h * 3);
    const Filter f = filter(from.h, to.h);
    b.resize((size_t) to.w * to.h * 3);
    const size_t line = (size_t) to.w * 3;
    std::vector<int32_t> s(line);
    for (int y = 0; y < to.h; ++y) {
        std::fill(s.begin(), s.end(), 1 << 21);
        for (int i = 0; i < f.count[(size_t) y]; ++i) {
            const uint8_t* row = src + (size_t) (f.first[(size_t) y] + i) * line;
            const int32_t w = f.weight[(size_t) y * f.most + i];
            for (size_t x = 0; x < line; ++x) s[x] += row[x] * w;
        }
        for (size_t x = 0; x < line; ++x) b[(size_t) y * line + x] = byte(s[x]);
    }
    return b;
}

struct Sight::Impl {
    Weights weights;
    Linear patch, join_norm1, join_q, join_k, join_v, join_o, join_norm, join_up, join_down, last_norm, out_norm, out_up, out_down;
    const uint16_t* positions = nullptr;
    Layer layers[kLayers];
    int core = 0;
    cudaStream_t s = nullptr;
    float* mem = nullptr;
    uint64_t mem_bytes = 0;
    float *in = nullptr, *place = nullptr, *x = nullptr, *n = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *y = nullptr, *h = nullptr;
    uint16_t *kh = nullptr, *vh = nullptr;
    int32_t* four = nullptr;

    ~Impl() {
        if (mem != nullptr) cudaFree(mem);
        if (s != nullptr) cudaStreamDestroy(s);
    }
    void sync() {
        if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess) throw std::runtime_error(std::string("sight: ") + cudaGetErrorString(e));
    }
    void attention(const Linear& Q, const Linear& K, const Linear& V, const Linear& O, int rows, bool fours) {   // of n's rows, into n
        ops::linear(n, Q.w, Q.b, q, rows, W, W, s);
        ops::linear(n, K.w, K.b, k, rows, W, W, s);
        ops::linear(n, V.w, V.b, v, rows, W, W, s);
        ops::to_half(k, kh, (int64_t) rows * W, s);
        ops::to_half(v, vh, (int64_t) rows * W, s);
        if (fours) ops::attend_cells(q, {kh, vh, kh, vh, 4 * W, 4 * W, four, 4}, {}, y, rows / 4, 4, kHeads, W / kHeads, s);
        else ops::attend_all(q, kh, vh, h, y, rows, kHeads, W / kHeads, s);   // (h holds more than kMaxPatches squared)
        ops::linear(y, O.w, O.b, n, rows, W, W, s);
    }
    void layer(const Layer& L, int rows) {
        const int64_t all = (int64_t) rows * W;
        ops::layer_norm(x, L.norm1.w, L.norm1.b, n, rows, W, kEps, s);
        attention(L.q, L.k, L.v, L.o, rows, false);
        ops::add(x, n, all, s);
        ops::layer_norm(x, L.norm2.w, L.norm2.b, n, rows, W, kEps, s);
        ops::linear(n, L.up.w, L.up.b, h, rows, W, F, s);
        ops::activate(h, (int64_t) rows * F, ops::Act::GeluTanh, s);
        ops::linear(h, L.down.w, L.down.b, n, rows, F, W, s);
        ops::add(x, n, all, s);
    }
    // The rows of x are kept in blocks of 2 x 2 blocks of 2 x 2 patches from the start, so that both joins take four rows that lie side by side:
    // the layers attend over all rows alike and do not mind their order.
    void look(const std::vector<float>& patches, const std::vector<int32_t>& at, int rows, std::vector<float>& out) {
        cudaMemcpyAsync(in, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice, s);
        ops::linear(in, patch.w, patch.b, x, rows, P, W, s);
        // the places' vectors are few and scattered: taken on the host's order, a copy each run of one row
        for (int r = 0; r < rows; ++r)
            cudaMemcpyAsync((uint16_t*) place + (size_t) r * W, positions + (size_t) at[(size_t) r] * W, W * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s);
        ops::add(x, (const uint16_t*) place, (int64_t) rows * W, s);
        for (int l = 0; l < kJoin; ++l) layer(layers[l], rows);
        ops::layer_norm(x, join_norm1.w, join_norm1.b, n, rows, W, kEps, s);
        attention(join_q, join_k, join_v, join_o, rows, true);
        ops::add(x, n, (int64_t) rows * W, s);
        const int fewer = rows / 4;
        ops::layer_norm(x, join_norm.w, join_norm.b, n, fewer, 4 * W, kEps, s);
        ops::linear(n, join_up.w, join_up.b, h, fewer, 4 * W, kJoinFf, s);
        ops::activate(h, (int64_t) fewer * kJoinFf, ops::Act::GeluTanh, s);
        ops::linear(h, join_down.w, join_down.b, n, fewer, kJoinFf, W, s);
        ops::pool(x, y, fewer, W, 4, s);
        ops::sum(n, y, x, (int64_t) fewer * W, s);
        for (int l = kJoin; l < kLayers; ++l) layer(layers[l], fewer);
        ops::layer_norm(x, last_norm.w, last_norm.b, n, fewer, W, kEps, s);
        const int last = fewer / 4;
        ops::layer_norm(n, out_norm.w, out_norm.b, x, last, 4 * W, kEps, s);
        ops::linear(x, out_up.w, out_up.b, n, last, 4 * W, 4 * W, s);
        ops::activate(n, (int64_t) last * 4 * W, ops::Act::Gelu, s);
        ops::linear(n, out_down.w, out_down.b, x, last, 4 * W, core, s);
        out.resize((size_t) last * core);
        cudaMemcpyAsync(out.data(), x, out.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
        sync();
    }
};

Sight::Sight() : p_(new Impl) {}
Sight::~Sight() = default;
uint64_t Sight::device_bytes() const { return p_->weights.bytes() + p_->mem_bytes; }

bool Sight::load(const Parts& parts, int core_width, std::string& err) {
    Impl& m = *p_;
    m.core = core_width;
    if (core_width > 4 * W) {
        err = "sight: a core of " + std::to_string(core_width);
        return false;
    }
    const auto lin = [&](const std::string& name, int64_t out, int64_t in, Linear& l) {
        m.weights.want(name + ".weight", {out, in}, &l.w);
        m.weights.want(name + ".bias", {out}, &l.b);
    };
    const auto norm = [&](const std::string& name, int64_t width, Linear& l) {
        m.weights.want(name + ".weight", {width}, &l.w);
        m.weights.want(name + ".bias", {width}, &l.b);
    };
    m.weights.want("vpm.embeddings.patch_embedding.weight", {W, 3, kPatch, kPatch}, &m.patch.w);
    m.weights.want("vpm.embeddings.patch_embedding.bias", {W}, &m.patch.b);
    m.weights.want("vpm.embeddings.position_embedding.weight", {kSide * kSide, W}, &m.positions);
    for (int l = 0; l < kLayers; ++l) {
        const std::string at = "vpm.encoder.layers." + std::to_string(l) + ".";
        Layer& L = m.layers[l];
        norm(at + "layer_norm1", W, L.norm1);
        lin(at + "self_attn.q_proj", W, W, L.q);
        lin(at + "self_attn.k_proj", W, W, L.k);
        lin(at + "self_attn.v_proj", W, W, L.v);
        lin(at + "self_attn.out_proj", W, W, L.o);
        norm(at + "layer_norm2", W, L.norm2);
        lin(at + "mlp.fc1", F, W, L.up);
        lin(at + "mlp.fc2", W, F, L.down);
    }
    norm("vpm.vit_merger.layer_norm1", W, m.join_norm1);
    lin("vpm.vit_merger.self_attn.q_proj", W, W, m.join_q);
    lin("vpm.vit_merger.self_attn.k_proj", W, W, m.join_k);
    lin("vpm.vit_merger.self_attn.v_proj", W, W, m.join_v);
    lin("vpm.vit_merger.self_attn.out_proj", W, W, m.join_o);
    norm("vpm.vit_merger.pre_norm", 4 * W, m.join_norm);
    lin("vpm.vit_merger.linear_1", kJoinFf, 4 * W, m.join_up);
    lin("vpm.vit_merger.linear_2", W, kJoinFf, m.join_down);
    norm("vpm.post_layernorm", W, m.last_norm);
    norm("resampler.mlp.0.pre_norm", 4 * W, m.out_norm);
    lin("resampler.mlp.0.linear_1", 4 * W, 4 * W, m.out_up);
    lin("resampler.mlp.0.linear_2", core_width, 4 * W, m.out_down);
    if (!m.weights.load(parts, err)) {
        err = "sight: " + err;
        return false;
    }
    const size_t R = kMaxPatches, half = R * W / 2;
    const std::vector<std::pair<void**, size_t>> bufs = {
        {(void**) &m.in, R * P}, {(void**) &m.place, half}, {(void**) &m.x, R * W}, {(void**) &m.n, R * W}, {(void**) &m.q, R * W}, {(void**) &m.k, R * W},
        {(void**) &m.v, R * W}, {(void**) &m.y, R * W}, {(void**) &m.h, R * F}, {(void**) &m.kh, half}, {(void**) &m.vh, half}, {(void**) &m.four, 4}};
    size_t floats = 0;
    for (const auto& [at, n] : bufs) floats += (n + 63) & ~(size_t) 63;
    m.mem_bytes = floats * sizeof(float);
    if (cudaMalloc((void**) &m.mem, m.mem_bytes) != cudaSuccess || cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "sight: out of device memory for the work buffers";
        return false;
    }
    float* at = m.mem;
    for (const auto& [dst, n] : bufs) *dst = at, at += (n + 63) & ~(size_t) 63;
    const int32_t four[4] = {0, 1, 2, 3};
    return cudaMemcpy(m.four, four, sizeof four, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool Sight::look(const uint8_t* rgb, Size size, std::vector<float>& rows, int& across, int& down, std::string& err) {
    if (size.w < 1 || size.h < 1) {
        err = "sight: an empty picture";
        return false;
    }
    const Size to = fit(size.w, size.h);
    if ((int64_t) (to.w / kPatch) * (to.h / kPatch) > kMaxPatches) {
        err = "sight: a picture of " + std::to_string(size.w) + " x " + std::to_string(size.h) + " is too long and thin";
        return false;
    }
    return look_at(resize(rgb, size, to), to, rows, across, down, err);
}

bool Sight::look_at(const std::vector<uint8_t>& px, Size to, std::vector<float>& rows, int& across, int& down, std::string& err) try {
    const int pw = to.w / kPatch, ph = to.h / kPatch, n = pw * ph;
    if (n < 1 || n > kMaxPatches || to.w % 56 != 0 || to.h % 56 != 0 || px.size() != (size_t) to.w * (size_t) to.h * 3) {
        err = "sight: no picture of " + std::to_string(to.w) + " x " + std::to_string(to.h);
        return false;
    }
    // the place of patch i of p in a 70 x 70 table: how many of 1/70 .. 69/70 are at or below i / p, in FP32 as the release counts
    const auto place = [](int i, int p) {
        const float at = (float) i / (float) p;
        int b = 0;
        while (b < kSide - 1 && (float) (b + 1) * (1.0f / kSide) <= at) ++b;
        return b;
    };
    std::vector<float> patches((size_t) n * P);
    std::vector<int32_t> at((size_t) n);
    int r = 0;
    for (int by = 0; by < ph; by += 4)
        for (int bx = 0; bx < pw; bx += 4)
            for (int i = 0; i < 16; ++i, ++r) {   // the bits of i: the outer 2 x 2, then the inner one, down before across
                const int y = by + ((i >> 3) & 1) * 2 + ((i >> 1) & 1), x = bx + ((i >> 2) & 1) * 2 + (i & 1);
                at[(size_t) r] = place(y, ph) * kSide + place(x, pw);
                float* d = &patches[(size_t) r * P];
                for (int c = 0; c < 3; ++c)
                    for (int v = 0; v < kPatch; ++v)
                        for (int u = 0; u < kPatch; ++u)
                            *d++ = ((float) px[(((size_t) y * kPatch + v) * to.w + x * kPatch + u) * 3 + c] / 255.0f - 0.5f) / 0.5f;
            }
    p_->look(patches, at, n, rows);
    across = pw / 4;
    down = ph / 4;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace xolotl::models::minicpmo
