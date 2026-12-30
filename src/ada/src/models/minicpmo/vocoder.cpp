// src/models/minicpmo/vocoder.cpp - vocoder.hpp. The release's streaming path (minicpmo-utils 2.0.6, stepaudio2): what it keeps between chunks, where
// it cuts its memory and how a turn starts are its own.
#include "models/minicpmo/vocoder.hpp"

#include "models/minicpmo/vocoder_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xolotl::models::minicpmo {
namespace {

using ops::Act;
using ops::Conv;
using ops::Half;

constexpr int W = 512, F = 2048, kHeads = 8, kHead = W / kHeads, kBins = Vocoder::kBins;
constexpr int kSteps = 10, kBlocks = 16, kCodeLayers = 6, kFrameLayers = 4;
constexpr int kChunk = 64;                 // mel frames one call of the flow makes, at most (a recording aside)
constexpr int kKept = 100;                 // the frames behind a recording that the encoder keeps, and of the recording that the blocks keep
constexpr int kFar = Vocoder::kSampleFrames + kKept + kChunk, kNear = Vocoder::kSampleFrames;   // distances -kNear .. kFar - 1
constexpr int kRows = 2 * Vocoder::kSampleFrames;                                               // rows of the flow's two halves
constexpr int kF0Left = 8, kF0Right = 3, kDecodeRight = 5, kHistory = 31, kDelay = kF0Right + kDecodeRight;   // mel frames
constexpr int kWindow = 104;               // mel frames the sample stage takes at once, at most
constexpr int kSines = 9, kSpectrum = 18, kHop = Vocoder::kHop;
constexpr int64_t kKv = 2;
constexpr double kPi = 3.14159265358979323846;   // MSVC does not declare M_PI

struct Linear {
    const Half *w = nullptr, *b = nullptr;
};
struct Layer {                             // of the encoder
    Linear norm1, q, k, v, o, norm2, up, down, pos;
    const Half *u = nullptr, *v_bias = nullptr;
};
struct Block {                             // of the flow
    Linear q, k, v, o, q_norm, k_norm, conv1, conv_norm, conv2, up, down;
};
struct Filter {                            // of the sample stage
    const float *w = nullptr, *b = nullptr;
};
struct Residual {
    Filter conv1[3], conv2[3];
    const float *alpha1[3] = {}, *alpha2[3] = {};
    int width = 0;
};

constexpr int kStageWidth[3] = {256, 128, 64}, kStageUp[3] = {8, 5, 3}, kStageKernel[3] = {16, 11, 7}, kDownKernel[3] = {30, 6, 1}, kDownStride[3] = {15, 3, 1};
constexpr int kKernels[3] = {3, 7, 11}, kSourceKernels[3] = {7, 7, 11}, kDilations[3] = {1, 3, 5};
constexpr int kTailRows = 2;               // rows each of the flow's convolutions looks back
constexpr size_t kBlockTail = 2 * (size_t) kTailRows * W;   // one convolution's, both halves
constexpr size_t kTails = 2 * (size_t) kTailRows * W + (size_t) kSteps * kBlocks * 2 * kBlockTail;

float half_value(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16;
    int e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    float f;
    if (e == 0) {
        f = std::ldexp((float) m, -24);
        return s ? -f : f;
    }
    const uint32_t bits = s | (uint32_t) (e + 112) << 23 | m << 13;
    std::memcpy(&f, &bits, 4);
    return f;
}

void copied(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vocoder: ") + cudaGetErrorString(e));
}

/// n free cells, the lowest of a fresh list first: a recording's row i has to lie in cell i, where every turn looks for it.
std::vector<int32_t> take(Vocoder::Turn::Cells& c, int n) {
    if ((int) c.free.size() < n) throw std::runtime_error("vocoder: the turn's memory is full");
    std::vector<int32_t> got(c.free.rbegin(), c.free.rbegin() + n);
    c.free.resize(c.free.size() - (size_t) n);
    return got;
}
/// Keeps the first `head` keys and the last `tail`; what lies between is free again.
void cut(Vocoder::Turn::Cells& c, size_t head, size_t tail) {
    if (c.at.size() <= head + tail) return;
    const auto from = c.at.begin() + (long) head, to = c.at.end() - (long) tail;
    for (auto i = from; i != to; ++i)
        if (*i >= 0) c.free.push_back(*i);
    c.at.erase(from, to);
}
void fill(Vocoder::Turn::Cells& c, int fixed, int live) {
    c.at.resize((size_t) fixed);
    for (int i = 0; i < fixed; ++i) c.at[(size_t) i] = ~i;
    c.free.resize((size_t) live);
    for (int i = 0; i < live; ++i) c.free[(size_t) i] = live - 1 - i;
}

}  // namespace

Vocoder::Memory::~Memory() {
    if (base != nullptr) cudaFree(base);
}

bool Vocoder::Memory::allocate(int flow_, int code_, int frame_) {
    flow_cells = flow_, code_cells = code_, frame_cells = frame_;
    const uint64_t f = (uint64_t) kSteps * kBlocks * 2 * kKv * flow_cells * W * 2, c = (uint64_t) kCodeLayers * kKv * code_cells * W * 2,
                   m = (uint64_t) kFrameLayers * kKv * frame_cells * W * 2, t = kTails * sizeof(float);
    bytes = f + c + m + t;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        base = nullptr;
        return false;
    }
    flow = (uint16_t*) base, code = (uint16_t*) (base + f), frame = (uint16_t*) (base + f + c), tails = (float*) (base + f + c + m);
    return true;
}

struct Vocoder::Impl {
    Weights weights;
    // the flow
    Linear embed, embed_norm, ahead1, ahead2, up_conv, up_embed, up_embed_norm, after_norm, mu_proj, in_proj, out_proj;
    Layer layers[kCodeLayers + kFrameLayers];
    Block blocks[kBlocks];
    const float *mod = nullptr, *mod_final = nullptr;
    std::vector<uint8_t> codes, print_w, print_b;       // on the host: the codes' rows, the speaker print's projection
    float dt[kSteps] = {};
    uint16_t* distance = nullptr;                        // [layer][kNear + kFar][W], FP16
    // the sample stage
    Filter f0[5], f0_out, pre, post, ups[3], downs[3];
    const float *mix = nullptr, *mix_bias = nullptr;
    Residual source[3], res[9];

    cudaStream_t s = nullptr;
    uint8_t* mem = nullptr;
    uint64_t mem_bytes = 0;
    float *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr, *e = nullptr, *x = nullptr, *wide = nullptr, *z = nullptr, *mu = nullptr,
          *colour = nullptr, *cond = nullptr, *spectrum = nullptr, *wave = nullptr, *small = nullptr;
    int32_t* places = nullptr;

    ~Impl() {
        if (mem != nullptr) cudaFree(mem);
        if (distance != nullptr) cudaFree(distance);
        if (s != nullptr) cudaStreamDestroy(s);
    }
    void sync() const { copied(cudaStreamSynchronize(s)); }
    void up(void* dst, const void* src, size_t bytes) const { copied(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s)); }
    void down(void* dst, const void* src, size_t bytes) const { copied(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s)); }

    void linear(const float* in, const Linear& l, float* out, int n, int k, int m) const {
        Conv c1{1, n, n, k, m};
        ops::conv(in, nullptr, l.w, l.b, out, c1, s);
    }
    void norm(const float* in, const Linear& l, float* out, int n, int d_, float eps) const { ops::layer_norm(in, l.w, l.b, out, n, d_, eps, s); }
    /// step's and block's shift, scale or gate
    const float* table(int step, int block, int i) const { return mod + ((size_t) (step * kBlocks + block) * 9 + (size_t) i) * W; }

    /// One encoder layer on x's n rows. `past`: keys in front of the rows' own.
    void encode(const Layer& l, int layer, const uint16_t* fixed, int fixed_cells, uint16_t* live, int live_cells, const int32_t* at, const int32_t* own, int past,
                int n) {
        const int64_t all = (int64_t) n * W;
        norm(x, l.norm1, a, n, W, 1e-12f);
        linear(a, l.q, b, n, W, W);
        linear(a, l.k, c, n, W, W);
        linear(a, l.v, d, n, W, W);
        uint16_t* const k1 = live;
        uint16_t* const v1 = live + (size_t) live_cells * W;
        ops::put_rows(c, own, k1, 1, n, W, 0, s);
        ops::put_rows(d, own, v1, 1, n, W, 0, s);
        const ops::Cells cells{fixed, fixed ? fixed + (size_t) fixed_cells * W : nullptr, k1, v1, 0, 0, at, past + n};
        const ops::Distance far{distance + ((size_t) layer * (kNear + kFar) + kNear) * W, l.u, l.v_bias, past};
        ops::attend_cells(b, cells, far, e, 1, n, kHeads, kHead, s);
        linear(e, l.o, a, n, W, W);
        ops::add(x, a, all, s);
        norm(x, l.norm2, a, n, W, 1e-12f);
        linear(a, l.up, wide, n, W, F);
        ops::activate(wide, (int64_t) n * F, Act::Silu, s);
        linear(wide, l.down, a, n, F, W);
        ops::add(x, a, all, s);
    }

    /// One block of the flow on x's 2 n rows at one of its times.
    void flow_block(int step, int block, const Memory* fixed, Memory& live, const int32_t* at, const int32_t* own, int keys, bool first, int n) {
        const Block& B = blocks[block];
        const int rows = 2 * n;
        const int64_t all = (int64_t) rows * W;
        const auto place = [&](const Memory& m) { return m.flow + (size_t) (step * kBlocks + block) * 2 * kKv * m.flow_cells * W; };
        ops::layer_norm(x, table(step, block, 1), table(step, block, 0), a, rows, W, 1e-6f, s);
        linear(a, B.q, b, rows, W, W);
        linear(a, B.k, c, rows, W, W);
        linear(a, B.v, d, rows, W, W);
        norm(b, B.q_norm, b, rows * kHeads, kHead, 1e-5f);
        norm(c, B.k_norm, c, rows * kHeads, kHead, 1e-5f);
        uint16_t* const k1 = place(live);
        const int64_t kv = (int64_t) live.flow_cells * W;
        ops::put_rows(c, own, k1, 2, n, W, kKv * kv, s);
        ops::put_rows(d, own, k1 + kv, 2, n, W, kKv * kv, s);
        ops::Cells cells{nullptr, nullptr, k1, k1 + kv, 0, kKv * kv, at, keys};
        if (fixed != nullptr) {
            const int64_t fkv = (int64_t) fixed->flow_cells * W;
            cells.fixed_k = place(*fixed), cells.fixed_v = cells.fixed_k + fkv, cells.fixed_between = kKv * fkv;
        }
        ops::attend_cells(b, cells, {}, e, 2, n, kHeads, kHead, s);
        linear(e, B.o, a, rows, W, W);
        ops::gated_add(x, a, table(step, block, 2), rows, W, s);

        float* const tail = live.tails + 2 * (size_t) kTailRows * W + (size_t) (step * kBlocks + block) * 2 * kBlockTail;
        const Conv shape{2, n, n, W, W, 3, 1, 1, 1, 2};
        ops::layer_norm(x, table(step, block, 7), table(step, block, 6), a, rows, W, 1e-6f, s);
        ops::conv(a, first ? nullptr : tail, B.conv1.w, B.conv1.b, b, shape, s);
        if (n >= kTailRows) ops::keep_tail(a, tail, 2, n, kTailRows, W, s);
        norm(b, B.conv_norm, b, rows, W, 1e-5f);
        ops::activate(b, all, Act::Mish, s);
        ops::conv(b, first ? nullptr : tail + kBlockTail, B.conv2.w, B.conv2.b, a, shape, s);
        if (n >= kTailRows) ops::keep_tail(b, tail + kBlockTail, 2, n, kTailRows, W, s);
        ops::gated_add(x, a, table(step, block, 8), rows, W, s);

        ops::layer_norm(x, table(step, block, 4), table(step, block, 3), a, rows, W, 1e-6f, s);
        linear(a, B.up, wide, rows, W, F);
        ops::activate(wide, (int64_t) rows * F, Act::GeluTanh, s);
        linear(wide, B.down, a, rows, F, W);
        ops::gated_add(x, a, table(step, block, 5), rows, W, s);
    }

    /// The flow on `count` codes: all of them with `last`, else all but the kAhead at the end. `sample`: the recording's mel rows, when these are its codes.
    void flow(const Memory* fixed, Memory& live, Turn::Cells& of, Turn::Cells& oc, Turn::Cells& om, const int32_t* ids, int count, bool last,
              const std::vector<float>& print, const float* sample, std::vector<float>& mel) {
        const int n = last ? count : count - kAhead, frames = 2 * n;
        const bool first = fixed == nullptr;
        if (n < 1 || frames > (first ? kSampleFrames : kChunk)) throw std::runtime_error("vocoder: " + std::to_string(count) + " codes at once");
        // where this chunk's keys go, and the keys each attention sees: the blocks have the new ones in front, the encoder behind
        const size_t noise_from = of.at.size();
        const std::vector<int32_t> nf = take(of, frames), nc = take(oc, n), nm = take(om, frames);
        const int past_c = (int) oc.at.size(), past_m = (int) om.at.size();
        of.at.insert(of.at.begin(), nf.begin(), nf.end());
        oc.at.insert(oc.at.end(), nc.begin(), nc.end());
        om.at.insert(om.at.end(), nm.begin(), nm.end());
        std::vector<int32_t> list;
        size_t start[6];
        int i = 0;
        for (const std::vector<int32_t>* v : std::initializer_list<const std::vector<int32_t>*>{&of.at, &nf, &oc.at, &nc, &om.at, &nm}) start[i++] = list.size(), list.insert(list.end(), v->begin(), v->end());
        up(places, list.data(), list.size() * sizeof(int32_t));

        std::vector<float> rows((size_t) count * W);
        for (int r = 0; r < count; ++r) {
            if (ids[r] < 0 || ids[r] >= kCodes) throw std::runtime_error("vocoder: " + std::to_string(ids[r]) + " is not a speech code");
            const uint16_t* from = (const uint16_t*) codes.data() + (size_t) ids[r] * W;
            for (int j = 0; j < W; ++j) rows[(size_t) r * W + (size_t) j] = half_value(from[j]);
        }
        up(a, rows.data(), rows.size() * sizeof(float));
        const float grow = std::sqrt((float) W);
        linear(a, embed, b, count, W, W);
        norm(b, embed_norm, d, count, W, 1e-5f);
        ops::scale(d, grow, (int64_t) count * W, s);
        ops::conv(d, nullptr, ahead1.w, ahead1.b, a, Conv{1, count, n, W, W, kAhead + 1}, s);
        ops::activate(a, (int64_t) n * W, Act::Leaky100, s);
        ops::conv(a, first ? nullptr : live.tails, ahead2.w, ahead2.b, x, Conv{1, n, n, W, W, 3, 1, 1, 1, 2}, s);
        if (n >= kTailRows) ops::keep_tail(a, live.tails, 1, n, kTailRows, W, s);
        ops::add(x, d, (int64_t) n * W, s);
        const auto layer_at = [](uint16_t* p, int layer, int cells) { return p ? p + (size_t) layer * kKv * cells * W : nullptr; };
        for (int l = 0; l < kCodeLayers; ++l)
            encode(layers[l], l, fixed ? layer_at(fixed->code, l, fixed->code_cells) : nullptr, fixed ? fixed->code_cells : 0, layer_at(live.code, l, live.code_cells),
                   live.code_cells, places + start[2], places + start[3], past_c, n);
        float* const up_tail = live.tails + (size_t) kTailRows * W;
        ops::conv(x, first ? nullptr : up_tail, up_conv.w, up_conv.b, a, Conv{1, n, frames, W, W, 5, 1, 1, 2, 4}, s);
        if (n >= kTailRows) ops::keep_tail(x, up_tail, 1, n, kTailRows, W, s);
        linear(a, up_embed, b, frames, W, W);
        norm(b, up_embed_norm, x, frames, W, 1e-5f);
        ops::scale(x, grow, (int64_t) frames * W, s);
        for (int l = 0; l < kFrameLayers; ++l)
            encode(layers[kCodeLayers + l], kCodeLayers + l, fixed ? layer_at(fixed->frame, l, fixed->frame_cells) : nullptr, fixed ? fixed->frame_cells : 0,
                   layer_at(live.frame, l, live.frame_cells), live.frame_cells, places + start[4], places + start[5], past_m, frames);
        norm(x, after_norm, a, frames, W, 1e-5f);
        linear(a, mu_proj, mu, frames, W, kBins);

        std::vector<float> noise((size_t) frames * kBins);
        for (size_t j = 0; j < noise.size(); ++j) {
            const uint64_t at = 2 * (noise_from * kBins + j);
            noise[j] = (float) (std::sqrt(-2.0 * std::log(1.0 - ops::noise(at))) * std::cos(2.0 * kPi * ops::noise(at + 1)));
        }
        up(z, noise.data(), noise.size() * sizeof(float));
        up(colour, print.data(), kBins * sizeof(float));
        if (sample != nullptr) up(cond, sample, noise.size() * sizeof(float));
        for (int step = 0; step < kSteps; ++step) {
            ops::flow_input(z, mu, colour, sample != nullptr ? cond : nullptr, wide, frames, kBins, s);
            linear(wide, in_proj, x, 2 * frames, 4 * kBins, W);
            for (int l = 0; l < kBlocks; ++l) flow_block(step, l, fixed, live, places + start[0], places + start[1], (int) of.at.size(), first, frames);
            const float* const m = mod_final + (size_t) step * 2 * W;
            ops::layer_norm(x, m + W, m, a, 2 * frames, W, 1e-6f, s);
            linear(a, out_proj, b, 2 * frames, W, kBins);
            ops::flow_step(z, b, (int64_t) frames * kBins, dt[step], s);
        }
        mel.resize(noise.size());
        down(mel.data(), z, mel.size() * sizeof(float));
        sync();
    }

    void filter(const float* in, const Filter& f, float* out, const Conv& shape) const { ops::conv(in, nullptr, f.w, f.b, out, shape, s); }

    /// r's n rows through a residual block, t1 and t2 as work rows.
    void residual(const Residual& R, float* r, float* t1, float* t2, int n, int width) const {
        for (int i = 0; i < 3; ++i) {
            Conv shape{1, n, n, width, width, R.width, kDilations[i], 1, 1, (R.width - 1) * kDilations[i]};
            ops::snake(r, R.alpha1[i], t1, n, width, s);
            filter(t1, R.conv1[i], t2, shape);
            ops::snake(t2, R.alpha2[i], t1, n, width, s);
            shape.dilation = 1, shape.pad = R.width - 1;
            filter(t1, R.conv2[i], t2, shape);
            ops::add(r, t2, (int64_t) n * width, s);
        }
    }

    /// The pitch of the frames 0 .. n - 1 (n - 3 of them unless the sound ends here).
    void pitch(const float* mel, int n, bool last, std::vector<float>& hz) {
        const int out = last ? n : n - kF0Right;
        up(small, mel, (size_t) n * kBins * sizeof(float));
        filter(small, f0[0], a, Conv{1, n, out, kBins, W, 4});
        ops::activate(a, (int64_t) out * W, Act::Elu, s);
        for (int l = 1; l < 5; ++l) {
            filter(a, f0[l], b, Conv{1, out, out, W, W, 3, 1, 1, 1, 2});
            ops::activate(b, (int64_t) out * W, Act::Elu, s);
            std::swap(a, b);
        }
        filter(a, f0_out, small, Conv{1, out, out, W, 1});
        hz.resize((size_t) out);
        down(hz.data(), small, hz.size() * sizeof(float));
        sync();
        for (float& v : hz) v = std::fabs(v);
    }

    /// n mel rows with their sines and voicing to samples: all n frames' when the sound ends here, else those of the first n - 5.
    void decode(const float* mel, const float* sines, const float* voiced, int64_t first_frame, int n, bool last, std::vector<float>& sound) {
        const int body = last ? n : n - 4;
        float *const at_sines = small + (size_t) kWindow * kBins, *const at_voiced = at_sines + (size_t) kWindow * kSines;
        up(small, mel, (size_t) n * kBins * sizeof(float));
        up(at_sines, sines, (size_t) n * kSines * sizeof(float));
        up(at_voiced, voiced, (size_t) n * sizeof(float));
        const int points = 120 * body + 1;
        ops::excite(at_sines, at_voiced, mix, mix_bias, first_frame, wave, n, s);
        ops::transform(wave, spectrum, n * kHop, points, s);
        filter(small, pre, x, Conv{1, n, body, kBins, W, 5});
        int rows = body, width = W;
        for (int i = 0; i < 3; ++i) {
            const int more = rows * kStageUp[i], w = kStageWidth[i], pad = i == 2 ? 1 : 0;   // (the last stage has its second row in front once more)
            ops::activate(x, (int64_t) rows * width, Act::Leaky10, s);
            filter(x, ups[i], a + (size_t) pad * w, Conv{1, rows, more, width, w, kStageKernel[i], 1, 1, kStageUp[i], kStageKernel[i] - 1});
            if (pad) copied(cudaMemcpyAsync(a, a + 2 * (size_t) w, (size_t) w * sizeof(float), cudaMemcpyDeviceToDevice, s));
            rows = more + pad, width = w;
            const int64_t all = (int64_t) rows * w;
            filter(spectrum, downs[i], b, Conv{1, points, rows, kSpectrum, w, kDownKernel[i], 1, kDownStride[i], 1, kDownStride[i] - 1});
            residual(source[i], b, c, d, rows, w);
            ops::add(a, b, all, s);
            for (int j = 0; j < 3; ++j) {
                copied(cudaMemcpyAsync(b, a, (size_t) all * sizeof(float), cudaMemcpyDeviceToDevice, s));
                residual(res[3 * i + j], b, c, d, rows, w);
                if (j == 0)
                    copied(cudaMemcpyAsync(x, b, (size_t) all * sizeof(float), cudaMemcpyDeviceToDevice, s));
                else
                    ops::add(x, b, all, s);
            }
            ops::scale(x, 1.0f / 3.0f, all, s);
        }
        ops::activate(x, (int64_t) rows * width, Act::Leaky100, s);
        filter(x, post, a, Conv{1, rows, rows, width, kSpectrum, 7, 1, 1, 1, 6});
        ops::inverse(a, wave, rows, 0.99f, s);
        sound.resize((size_t) (last ? body : body - 1) * kHop);
        down(sound.data(), wave, sound.size() * sizeof(float));
        sync();
    }

    /// Fresh mel rows to every sample that is ready: 8 frames behind them, or all with `last`.
    void sample(Turn& t, const std::vector<float>& fresh, bool last, std::vector<float>& sound) {
        sound.clear();
        t.mel.insert(t.mel.end(), fresh.begin(), fresh.end());
        const int64_t got = t.mel_first + (int64_t) t.mel.size() / kBins;
        const int64_t ready = std::max<int64_t>(0, got - (last ? 0 : kF0Right));
        if (ready > t.source_end) {
            const int64_t from = std::max<int64_t>(0, t.source_end - kF0Left);
            std::vector<float> hz;
            pitch(&t.mel[(size_t) (from - t.mel_first) * kBins], (int) (got - from), last, hz);
            for (int64_t f = t.source_end; f < ready; ++f) {
                const float v = hz[(size_t) (f - from)];
                for (int h = 0; h < kSines; ++h) {
                    double at = t.phase[h] + (double) std::fmod(v * (float) (h + 1) / (float) kRate, 1.0f) * kHop;
                    at -= std::floor(at);
                    t.phase[h] = at;
                    t.sines.push_back((float) std::sin(at * 2.0 * kPi));
                }
                t.voiced.push_back(v > 10.0f ? 1.0f : 0.0f);
            }
            t.source_end = ready;
        }
        const int64_t end = std::max<int64_t>(0, t.source_end - (last ? 0 : kDecodeRight));
        if (end > t.out) {
            const int64_t from = std::max<int64_t>(0, t.out - kHistory);
            if (t.source_end - from > kWindow) throw std::runtime_error("vocoder: too many frames at once");
            decode(&t.mel[(size_t) (from - t.mel_first) * kBins], &t.sines[(size_t) (from - t.source_first) * kSines], &t.voiced[(size_t) (from - t.source_first)],
                   from, (int) (t.source_end - from), last, sound);
            sound.erase(sound.begin(), sound.begin() + (t.out - from) * kHop);
            t.out = end;
        }
        const int64_t keep_mel = std::max<int64_t>(0, std::min(t.out - kHistory, t.source_end - kF0Left)), keep_source = std::max<int64_t>(0, t.out - kHistory);
        t.mel.erase(t.mel.begin(), t.mel.begin() + (keep_mel - t.mel_first) * kBins);
        t.sines.erase(t.sines.begin(), t.sines.begin() + (keep_source - t.source_first) * kSines);
        t.voiced.erase(t.voiced.begin(), t.voiced.begin() + (keep_source - t.source_first));
        t.mel_first = keep_mel, t.source_first = keep_source;
    }

    /// Codes (the last kAhead of them only looked at, unless `last`) to sound behind `out`.
    void stream(Turn& t, const int32_t* ids, int count, bool last, std::vector<float>& out, std::vector<float>* seen) {
        std::vector<float> mel, sound;
        if (count > 0) {
            const Speaker& who = *t.speaker;
            flow(&who.memory, t.memory, t.flow, t.code, t.frame, ids, count, last, who.colour, nullptr, mel);
            cut(t.flow, (size_t) who.frames, kKept);
            cut(t.frame, (size_t) who.frames, kKept);
            cut(t.code, (size_t) who.frames / 2, kKept / 2);
            if (seen != nullptr) seen->insert(seen->end(), mel.begin(), mel.end());
        }
        const int frames = (int) (mel.size() / kBins), flat = std::min(t.flat, frames);
        if (flat > 0) {   // the turn's first frames: each bin at its lowest in this chunk
            for (int j = 0; j < kBins; ++j) {
                float low = mel[(size_t) j];
                for (int f = 1; f < frames; ++f) low = std::min(low, mel[(size_t) f * kBins + (size_t) j]);
                for (int f = 0; f < flat; ++f) mel[(size_t) f * kBins + (size_t) j] = low;
            }
            t.flat -= flat;
        }
        sample(t, mel, last, sound);
        if (sound.empty()) return;
        // the seam between the silence in front and the first word, 120 ms in: a dip of 30 ms to each side
        constexpr double centre = 6.0 * kHop, side = 1.5 * kHop;
        for (size_t i = 0; i < sound.size(); ++i) {
            const double off = std::fabs((double) (t.samples + (int64_t) i) - centre) / side;
            if (off < 1.0) sound[i] *= (float) (0.5 - 0.5 * std::cos(kPi * off));
        }
        t.samples += (int64_t) sound.size();
        if (!t.opened && !last) out.insert(out.end(), (size_t) kDelay * kHop, 0.0f);
        t.opened = true;
        out.insert(out.end(), sound.begin(), sound.end());
    }
};

Vocoder::Vocoder() : p_(new Impl) {}
Vocoder::~Vocoder() = default;
uint64_t Vocoder::device_bytes() const { return p_->weights.bytes() + p_->mem_bytes + (uint64_t) (kCodeLayers + kFrameLayers) * (kNear + kFar) * W * 2; }

bool Vocoder::load(const Parts& parts, std::string& err) try {
    Impl& m = *p_;
    const auto flow = [&](const std::string& name, int out, int in, int width, Linear& l, bool bias = true) {
        std::vector<int64_t> shape = {out};
        if (width > 1) shape.push_back(width);
        if (in > 0) shape.push_back(in);
        m.weights.want("flow." + name + ".weight", shape, &l.w);
        if (bias) m.weights.want("flow." + name + ".bias", {out}, &l.b);
    };
    flow("encoder.embed.out.0", W, W, 1, m.embed);
    flow("encoder.embed.out.1", W, 0, 1, m.embed_norm);
    flow("encoder.pre_lookahead_layer.conv1", W, W, kAhead + 1, m.ahead1);
    flow("encoder.pre_lookahead_layer.conv2", W, W, 3, m.ahead2);
    flow("encoder.up_layer.conv", W, W, 5, m.up_conv);
    flow("encoder.up_embed.out.0", W, W, 1, m.up_embed);
    flow("encoder.up_embed.out.1", W, 0, 1, m.up_embed_norm);
    flow("encoder.after_norm", W, 0, 1, m.after_norm);
    flow("encoder_proj", kBins, W, 1, m.mu_proj);
    for (int l = 0; l < kCodeLayers + kFrameLayers; ++l) {
        const std::string at = l < kCodeLayers ? "encoder.encoders." + std::to_string(l) : "encoder.up_encoders." + std::to_string(l - kCodeLayers);
        Layer& L = m.layers[l];
        flow(at + ".norm_mha", W, 0, 1, L.norm1);
        flow(at + ".self_attn.linear_q", W, W, 1, L.q);
        flow(at + ".self_attn.linear_k", W, W, 1, L.k);
        flow(at + ".self_attn.linear_v", W, W, 1, L.v);
        flow(at + ".self_attn.linear_out", W, W, 1, L.o);
        flow(at + ".self_attn.linear_pos", W, W, 1, L.pos, false);
        m.weights.want("flow." + at + ".self_attn.pos_bias_u", {kHeads, kHead}, &L.u);
        m.weights.want("flow." + at + ".self_attn.pos_bias_v", {kHeads, kHead}, &L.v_bias);
        flow(at + ".norm_ff", W, 0, 1, L.norm2);
        flow(at + ".feed_forward.w_1", F, W, 1, L.up);
        flow(at + ".feed_forward.w_2", W, F, 1, L.down);
    }
    flow("dit.in_proj", W, 4 * kBins, 1, m.in_proj);
    flow("dit.final_layer.linear", kBins, W, 1, m.out_proj);
    for (int l = 0; l < kBlocks; ++l) {
        const std::string at = "dit.blocks." + std::to_string(l);
        Block& B = m.blocks[l];
        flow(at + ".attn.to_q", W, W, 1, B.q);
        flow(at + ".attn.to_k", W, W, 1, B.k);
        flow(at + ".attn.to_v", W, W, 1, B.v);
        flow(at + ".attn.q_norm", kHead, 0, 1, B.q_norm);
        flow(at + ".attn.k_norm", kHead, 0, 1, B.k_norm);
        flow(at + ".attn.proj", W, W, 1, B.o);
        flow(at + ".conv.block.1", W, W, 3, B.conv1);
        flow(at + ".conv.block.3", W, 0, 1, B.conv_norm);
        flow(at + ".conv.block.6", W, W, 3, B.conv2);
        flow(at + ".mlp.fc1", F, W, 1, B.up);
        flow(at + ".mlp.fc2", W, F, 1, B.down);
    }
    m.weights.want("flow.mod", {kSteps, kBlocks, 9, W}, &m.mod);
    m.weights.want("flow.mod_final", {kSteps, 2, W}, &m.mod_final);

    const auto hift = [&](const std::string& name, int out, int in, int width, Filter& f) {
        std::vector<int64_t> shape = {out};
        if (width > 0) shape.push_back(width);
        shape.push_back(in);
        m.weights.want("hift." + name + ".weight", shape, &f.w);
        m.weights.want("hift." + name + ".bias", {out}, &f.b);
    };
    const auto residual = [&](const std::string& name, int width, int channels, Residual& r) {
        r.width = width;
        for (int i = 0; i < 3; ++i) {
            const std::string n = "." + std::to_string(i);
            hift(name + ".convs1" + n, channels, channels, width, r.conv1[i]);
            hift(name + ".convs2" + n, channels, channels, width, r.conv2[i]);
            m.weights.want("hift." + name + ".activations1" + n + ".alpha", {channels}, &r.alpha1[i]);
            m.weights.want("hift." + name + ".activations2" + n + ".alpha", {channels}, &r.alpha2[i]);
        }
    };
    for (int l = 0; l < 5; ++l) hift("f0_predictor.condnet." + std::to_string(2 * l), W, l ? W : kBins, l ? 3 : 4, m.f0[l]);
    hift("f0_predictor.classifier", 1, W, 0, m.f0_out);
    m.weights.want("hift.m_source.l_linear.weight", {1, kSines}, &m.mix);
    m.weights.want("hift.m_source.l_linear.bias", {1}, &m.mix_bias);
    hift("conv_pre", W, kBins, 5, m.pre);
    hift("conv_post", kSpectrum, kStageWidth[2], 7, m.post);
    for (int i = 0; i < 3; ++i) {
        const std::string n = std::to_string(i);
        hift("ups." + n, kStageWidth[i], i ? kStageWidth[i - 1] : W, kStageKernel[i], m.ups[i]);
        hift("source_downs." + n, kStageWidth[i], kSpectrum, kDownKernel[i], m.downs[i]);
        residual("source_resblocks." + n, kSourceKernels[i], kStageWidth[i], m.source[i]);
        for (int j = 0; j < 3; ++j) residual("resblocks." + std::to_string(3 * i + j), kKernels[j], kStageWidth[i], m.res[3 * i + j]);
    }
    std::vector<uint8_t> times;
    if (!m.weights.load(parts, err) || !parts.read("flow.input_embedding.weight", "F16", {kCodes, W}, m.codes, err) ||
        !parts.read("flow.spk_embed_affine_layer.weight", "F16", {kBins, 192}, m.print_w, err) ||
        !parts.read("flow.spk_embed_affine_layer.bias", "F16", {kBins}, m.print_b, err) || !parts.read("flow.times", "F32", {kSteps + 1}, times, err)) {
        err = "vocoder: " + err;
        return false;
    }
    for (int i = 0; i < kSteps; ++i) m.dt[i] = ((const float*) times.data())[i + 1] - ((const float*) times.data())[i];

    // work rows: the flow's (rows x 512) and the sample stage's (120 a frame x 64) want about the same
    const size_t R = std::max((size_t) std::max(kRows, kNear + kFar) * W, ((size_t) kWindow * 120 + 1) * kStageWidth[2]);
    const std::vector<std::pair<float**, size_t>> bufs = {
        {&m.a, R}, {&m.b, R}, {&m.c, R}, {&m.d, R}, {&m.e, R}, {&m.x, R}, {&m.wide, (size_t) kRows * F}, {&m.z, (size_t) kSampleFrames * kBins},
        {&m.mu, (size_t) kSampleFrames * kBins}, {&m.colour, (size_t) kBins}, {&m.cond, (size_t) kSampleFrames * kBins},
        {&m.spectrum, ((size_t) kWindow * 120 + 1) * kSpectrum}, {&m.wave, (size_t) kWindow * kHop}, {&m.small, (size_t) kWindow * (kBins + kSines + 1)},
        {(float**) &m.places, (size_t) 6 * (2 * kSampleFrames + kKept + kChunk)}};
    size_t floats = 0;
    for (const auto& [at, n] : bufs) floats += (n + 63) & ~(size_t) 63;
    m.mem_bytes = floats * sizeof(float);
    const size_t table = (size_t) (kNear + kFar) * W;
    if (cudaMalloc((void**) &m.mem, m.mem_bytes) != cudaSuccess || cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc((void**) &m.distance, (size_t) (kCodeLayers + kFrameLayers) * table * sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "vocoder: out of device memory for the work buffers";
        return false;
    }
    float* at = (float*) m.mem;
    for (const auto& [dst, n] : bufs) *dst = at, at += (n + 63) & ~(size_t) 63;

    // every distance's sines, once through each encoder layer's own projection
    std::vector<float> waves(table);
    for (int r = 0; r < kNear + kFar; ++r)
        for (int j = 0; j < W / 2; ++j) {
            const double angle = (r - kNear) * std::exp(-(2.0 * j) * std::log(10000.0) / W);
            waves[(size_t) r * W + 2 * (size_t) j] = (float) std::sin(angle);
            waves[(size_t) r * W + 2 * (size_t) j + 1] = (float) std::cos(angle);
        }
    m.up(m.a, waves.data(), waves.size() * sizeof(float));
    for (int l = 0; l < kCodeLayers + kFrameLayers; ++l) {
        m.linear(m.a, m.layers[l].pos, m.b, kNear + kFar, W, W);
        ops::to_half(m.b, m.distance + (size_t) l * table, (int64_t) table, m.s);
    }
    m.sync();
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

std::unique_ptr<Vocoder::Speaker> Vocoder::speaker(const Parts& voice, std::string& err) try {
    Impl& m = *p_;
    const Parts::Tensor* t = voice.find("codes");
    const int count = t != nullptr && t->shape.size() == 1 ? (int) t->shape[0] : 0;
    if (2 * count < kKept || 2 * count > kSampleFrames) {
        err = "voice: a recording of 2 to 15 seconds is needed";
        return nullptr;
    }
    std::vector<uint8_t> codes, mel, print;
    if (!voice.read("codes", "I32", {count}, codes, err) || !voice.read("mel", "F32", {2 * count, kBins}, mel, err) ||
        !voice.read("speaker", "F32", {192}, print, err)) {
        err = "voice: " + err;
        return nullptr;
    }
    std::unique_ptr<Speaker> who(new Speaker);
    who->frames = 2 * count;
    if (!who->memory.allocate(who->frames, count, who->frames)) {
        err = "voice: out of device memory";
        return nullptr;
    }
    const float* p = (const float*) print.data();
    double sq = 0;
    for (int i = 0; i < 192; ++i) sq += (double) p[i] * p[i];
    who->colour.resize(kBins);
    for (int b = 0; b < kBins; ++b) {
        double v = half_value(((const uint16_t*) m.print_b.data())[b]);
        for (int i = 0; i < 192; ++i) v += (double) half_value(((const uint16_t*) m.print_w.data())[b * 192 + i]) * p[i] / std::sqrt(sq);
        who->colour[(size_t) b] = (float) v;
    }
    // the recording's codes, its first three once more to look ahead at
    std::vector<int32_t> ids((const int32_t*) codes.data(), (const int32_t*) codes.data() + count);
    ids.insert(ids.end(), ids.begin(), ids.begin() + kAhead);
    Turn::Cells f, c, r;
    fill(f, 0, who->frames), fill(c, 0, count), fill(r, 0, who->frames);
    std::vector<float> made;
    m.flow(nullptr, who->memory, f, c, r, ids.data(), (int) ids.size(), false, who->colour, (const float*) mel.data(), made);
    return who;
} catch (const std::exception& e) {
    err = e.what();
    return nullptr;
}

std::unique_ptr<Vocoder::Turn> Vocoder::turn(const Speaker& speaker, std::string& err) const {
    std::unique_ptr<Turn> t(new Turn);
    t->speaker = &speaker;
    if (!t->memory.allocate(speaker.frames + kChunk, (kKept + kChunk) / 2, kKept + kChunk)) {
        err = "vocoder: out of device memory for a turn";
        return nullptr;
    }
    restart(*t);
    return t;
}

void Vocoder::restart(Turn& t) const {
    fill(t.flow, t.speaker->frames, t.memory.flow_cells);
    fill(t.code, t.speaker->frames / 2, t.memory.code_cells);
    fill(t.frame, t.speaker->frames, t.memory.frame_cells);
    copied(cudaMemcpyAsync(t.memory.tails, t.speaker->memory.tails, kTails * sizeof(float), cudaMemcpyDeviceToDevice, p_->s));
    t.codes.assign(3, kSilence);
    t.flat = 2;
    t.spoke = t.opened = false;
    t.mel.clear(), t.sines.clear(), t.voiced.clear();
    t.mel_first = t.source_first = t.source_end = t.out = t.samples = 0;
    std::fill(std::begin(t.phase), std::end(t.phase), 0.0);
}

bool Vocoder::say(Turn& t, const std::vector<int32_t>& codes, bool last, std::vector<float>& sound, std::string& err, std::vector<float>* seen) try {
    constexpr int kFull = kSecond + kAhead, kEarly = 10, kShort = 8;
    sound.clear();
    t.codes.insert(t.codes.end(), codes.begin(), codes.end());
    const size_t least = !t.spoke && !last ? kEarly : kFull;
    bool spoke = t.spoke;
    while (t.codes.size() >= least) {
        const int n = std::min(kFull, (int) t.codes.size());
        p_->stream(t, t.codes.data(), n, false, sound, seen);
        t.codes.erase(t.codes.begin(), t.codes.begin() + std::min(kSecond, n - kAhead));
        spoke = true;
    }
    if (last) {
        if (!spoke && t.codes.size() < kShort) t.codes.resize(kShort, kSilence);
        p_->stream(t, t.codes.data(), (int) t.codes.size(), true, sound, seen);
        restart(t);
        return true;
    }
    t.spoke = spoke;
    if (!sound.empty() && sound.size() < kRate) sound.insert(sound.begin(), (size_t) kRate - sound.size(), 0.0f);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace xolotl::models::minicpmo
