// src/models/minicpmo/voice.cpp - voice.hpp.
#include "models/minicpmo/voice.hpp"
#include "models/minicpmo/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xolotl::models::minicpmo {
namespace {

constexpr int W = Voice::kWidth, F = Voice::kFf;
constexpr float kEps = 1e-6f, kTheta = 10000.0f;
constexpr int kRows = Voice::kMaxTokens + 2;   // a call's first pass: the tokens, the text's end, the sound's start

struct Layer {
    const uint16_t *norm1 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *norm2 = nullptr, *gate = nullptr, *up = nullptr,
                   *down = nullptr;
};

float bf16(const uint16_t* p) {
    const uint32_t b = (uint32_t) *p << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

}  // namespace

Voice::Turn::~Turn() {
    if (cache != nullptr) cudaFree(cache);
}

struct Voice::Impl {
    Weights weights;
    Layer layers[kLayers];
    const uint16_t *proj1 = nullptr, *proj1_b = nullptr, *proj2 = nullptr, *proj2_b = nullptr, *norm = nullptr, *head = nullptr;
    std::vector<uint8_t> texts, codes;     // the two embeddings, on the host: a row or a few a call
    std::vector<float> rows, logits;
    int core = 0;
    cudaStream_t s = nullptr;
    float* mem = nullptr;
    uint64_t mem_bytes = 0;
    float *hid = nullptr, *h = nullptr, *p = nullptr, *x = nullptr, *n = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *y = nullptr, *g = nullptr,
          *u = nullptr, *out = nullptr, *scale = nullptr;

    ~Impl() {
        if (mem != nullptr) cudaFree(mem);
        if (s != nullptr) cudaStreamDestroy(s);
    }

    void sync() {
        if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess) throw std::runtime_error(std::string("voice: ") + cudaGetErrorString(e));
    }

    void row(const std::vector<uint8_t>& table, int64_t id, float* dst) const {
        const uint16_t* t = (const uint16_t*) table.data() + (size_t) id * W;
        for (int i = 0; i < W; ++i) dst[i] = bf16(t + i);
    }

    /// `count` input rows (host) behind the turn's cells; the last row's logits into `logits`.
    void pass(Turn& t, const float* in, int count) {
        const int64_t all = (int64_t) count * W;
        cudaMemcpyAsync(x, in, (size_t) all * sizeof(float), cudaMemcpyHostToDevice, s);
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            uint16_t* const keys = t.cache + (size_t) l * 2 * kCells * W;
            uint16_t* const values = keys + (size_t) kCells * W;
            ops::rms_norm(x, L.norm1, n, count, W, kEps, s);
            ops::linear(n, L.q, nullptr, q, count, W, W, s);
            ops::linear(n, L.k, nullptr, k, count, W, W, s);
            ops::linear(n, L.v, nullptr, v, count, W, W, s);
            ops::rope(q, count, kHeads, W / kHeads, t.past, kTheta, s);
            ops::rope(k, count, kHeads, W / kHeads, t.past, kTheta, s);
            ops::to_half(k, keys + (size_t) t.past * W, all, s);
            ops::to_half(v, values + (size_t) t.past * W, all, s);
            ops::attend(q, keys, values, y, count, t.past, kHeads, W / kHeads, true, s);
            ops::linear(y, L.o, nullptr, n, count, W, W, s);
            ops::add(x, n, all, s);
            ops::rms_norm(x, L.norm2, n, count, W, kEps, s);
            ops::linear(n, L.gate, nullptr, g, count, W, F, s);
            ops::linear(n, L.up, nullptr, u, count, W, F, s);
            ops::activate(g, (int64_t) count * F, ops::Act::Silu, s);
            ops::mul(g, u, (int64_t) count * F, s);
            ops::linear(g, L.down, nullptr, n, count, F, W, s);
            ops::add(x, n, all, s);
        }
        t.past += count;
        ops::rms_norm(x + (size_t) (count - 1) * W, norm, n, 1, W, kEps, s);
        ops::linear(n, head, nullptr, out, 1, W, kCodes, s);
        ops::mul(out, scale, kCodes, s);
        cudaMemcpyAsync(logits.data(), out, kCodes * sizeof(float), cudaMemcpyDeviceToHost, s);
        sync();
    }

    int pick(const Sampling& how, const std::vector<int32_t>& codes, bool may_stop) {
        for (float& v_ : logits) v_ /= how.temperature;
        if (how.repetition != 1.0f && !codes.empty()) {
            const size_t from = codes.size() > 16 ? codes.size() - 16 : 0;
            for (size_t i = from; i < codes.size(); ++i) {   // once for each use
                float& v_ = logits[(size_t) codes[i]];
                v_ = v_ < 0 ? v_ * how.repetition : v_ / how.repetition;
            }
        }
        if (!may_stop) logits[kStop] = -INFINITY;
        const auto top = std::max_element(logits.begin(), logits.end());
        if (how.rng == nullptr) return (int) (top - logits.begin());
        double sum = 0;
        for (const float v_ : logits) sum += std::exp((double) v_ - *top);
        double at = std::uniform_real_distribution<double>(0, sum)(*how.rng);
        for (int i = 0; i < kCodes; ++i)
            if ((at -= std::exp((double) logits[(size_t) i] - *top)) < 0) return i;
        return (int) (top - logits.begin());
    }
};

Voice::Voice() : p_(new Impl) {}
Voice::~Voice() = default;
uint64_t Voice::device_bytes() const { return p_->weights.bytes() + p_->mem_bytes; }

bool Voice::load(const Parts& parts, int core_width, std::string& err) {
    Impl& m = *p_;
    m.core = core_width;
    m.logits.resize(kCodes);
    const auto want = [&](const std::string& name, std::vector<int64_t> shape, const uint16_t** dst) { m.weights.want("tts." + name, shape, dst); };
    for (int l = 0; l < kLayers; ++l) {
        const std::string at = "model.layers." + std::to_string(l) + ".";
        Layer& L = m.layers[l];
        want(at + "input_layernorm.weight", {W}, &L.norm1);
        want(at + "self_attn.q_proj.weight", {W, W}, &L.q);
        want(at + "self_attn.k_proj.weight", {W, W}, &L.k);
        want(at + "self_attn.v_proj.weight", {W, W}, &L.v);
        want(at + "self_attn.o_proj.weight", {W, W}, &L.o);
        want(at + "post_attention_layernorm.weight", {W}, &L.norm2);
        want(at + "mlp.gate_proj.weight", {F, W}, &L.gate);
        want(at + "mlp.up_proj.weight", {F, W}, &L.up);
        want(at + "mlp.down_proj.weight", {W, F}, &L.down);
    }
    want("projector_semantic.linear1.weight", {W, core_width}, &m.proj1);
    want("projector_semantic.linear1.bias", {W}, &m.proj1_b);
    want("projector_semantic.linear2.weight", {W, W}, &m.proj2);
    want("projector_semantic.linear2.bias", {W}, &m.proj2_b);
    want("model.norm.weight", {W}, &m.norm);
    want("head_code.0.parametrizations.weight.original1", {kCodes, W}, &m.head);
    // the head's rows are stored as a direction and a length: the rows' own lengths taken out once, as a factor on the logits
    std::vector<uint8_t> length, rows;
    if (!m.weights.load(parts, err) || !parts.read("tts.emb_text.weight", "BF16", {kTexts, W}, m.texts, err) ||
        !parts.read("tts.emb_code.0.weight", "BF16", {kCodes, W}, m.codes, err) ||
        !parts.read("tts.head_code.0.parametrizations.weight.original0", "BF16", {kCodes, 1}, length, err) ||
        !parts.read("tts.head_code.0.parametrizations.weight.original1", "BF16", {kCodes, W}, rows, err)) {
        err = "voice: " + err;
        return false;
    }
    std::vector<float> scale(kCodes);
    for (int c = 0; c < kCodes; ++c) {
        double sq = 0;
        for (int i = 0; i < W; ++i) {
            const double v = bf16((const uint16_t*) rows.data() + (size_t) c * W + i);
            sq += v * v;
        }
        scale[(size_t) c] = (float) (bf16((const uint16_t*) length.data() + c) / std::sqrt(sq));
    }
    const size_t R = kRows;
    const std::vector<std::pair<float**, size_t>> bufs = {
        {&m.hid, R * core_width}, {&m.h, R * W}, {&m.p, R * W}, {&m.x, R * W}, {&m.n, R * W}, {&m.q, R * W}, {&m.k, R * W}, {&m.v, R * W},
        {&m.y, R * W}, {&m.g, R * F}, {&m.u, R * F}, {&m.out, (size_t) kCodes}, {&m.scale, (size_t) kCodes}};
    size_t floats = 0;
    for (const auto& [at, n] : bufs) floats += (n + 63) & ~(size_t) 63;
    m.mem_bytes = floats * sizeof(float);
    if (cudaMalloc((void**) &m.mem, m.mem_bytes) != cudaSuccess || cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "voice: out of device memory for the work buffers";
        return false;
    }
    float* at = m.mem;
    for (const auto& [dst, n] : bufs) *dst = at, at += (n + 63) & ~(size_t) 63;
    if (cudaMemcpy(m.scale, scale.data(), kCodes * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "voice: the copy to the card failed";
        return false;
    }
    return true;
}

std::unique_ptr<Voice::Turn> Voice::turn(std::string& err) const {
    std::unique_ptr<Turn> t(new Turn);
    if (cudaMalloc((void**) &t->cache, (size_t) kLayers * 2 * kCells * W * sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        t->cache = nullptr;
        err = "voice: out of device memory for a speaker's keys and values";
        return nullptr;
    }
    return t;
}

bool Voice::speak(Turn& turn, const std::vector<int32_t>& tokens, const float* hidden, bool last, const Sampling& how, std::vector<int32_t>& codes,
                  std::string& err, const std::function<void(const float*)>& seen) try {
    Impl& m = *p_;
    codes.clear();
    const int n = (int) tokens.size();
    if (n > kMaxTokens) {
        err = "voice: " + std::to_string(n) + " tokens in one unit, " + std::to_string(kMaxTokens) + " at most";
        return false;
    }
    if (turn.past + n + 2 + kSecond > kCells) turn.past = 0;   // (some two minutes without a pause: the voice goes on from a fresh memory)
    const bool may_stop = last || turn.past == 0;
    m.rows.assign((size_t) (n + 2) * W, 0.0f);
    std::vector<float> projected((size_t) n * W);
    if (n > 0) {
        cudaMemcpyAsync(m.hid, hidden, (size_t) n * m.core * sizeof(float), cudaMemcpyHostToDevice, m.s);
        ops::linear(m.hid, m.proj1, m.proj1_b, m.h, n, m.core, W, m.s);
        ops::activate(m.h, (int64_t) n * W, ops::Act::Relu, m.s);
        ops::linear(m.h, m.proj2, m.proj2_b, m.p, n, W, W, m.s);
        cudaMemcpyAsync(projected.data(), m.p, projected.size() * sizeof(float), cudaMemcpyDeviceToHost, m.s);
        m.sync();
    }
    int count = 0;
    for (; count < n; ++count) {   // a token's own row plus its hidden row at length 1
        if (tokens[(size_t) count] < 0 || tokens[(size_t) count] >= kTexts) {
            err = "voice: token " + std::to_string(tokens[(size_t) count]) + " is not one it speaks";
            return false;
        }
        float* dst = &m.rows[(size_t) count * W];
        const float* p = &projected[(size_t) count * W];
        double sq = 0;
        for (int i = 0; i < W; ++i) sq += (double) p[i] * p[i];
        const float f = (float) (1.0 / std::max(std::sqrt(sq), 1e-12));
        m.row(m.texts, tokens[(size_t) count], dst);
        for (int i = 0; i < W; ++i) dst[i] += p[i] * f;
    }
    if (last) m.row(m.texts, kTextEnd, &m.rows[(size_t) count++ * W]);
    m.row(m.texts, kSoundStart, &m.rows[(size_t) count++ * W]);
    std::vector<float> next(W);
    m.pass(turn, m.rows.data(), count);
    for (int t = 0;; ++t) {   // the code of step 25 is not said: its step puts the 25th into the memory
        if (seen) seen(m.logits.data());
        const int c = m.pick(how, codes, may_stop);
        if (c == kStop || t == kSecond) return true;
        codes.push_back(c);
        m.row(m.codes, c, next.data());
        m.pass(turn, next.data(), 1);
    }
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

}  // namespace xolotl::models::minicpmo
