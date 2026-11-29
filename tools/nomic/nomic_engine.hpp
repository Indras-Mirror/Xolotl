// nomic_engine.hpp - nomic-embed-text-v1.5 (nomic-bert) encoder on the CPU, built on ggml-cpu's own row kernels
// (quantise + vec_dot through ggml_get_type_traits_cpu) with no ggml graph, scheduler or allocator: one forward is
// a fixed sequence of matmuls over a persistent thread pool, so a 16-token query pays for arithmetic only.
//
// Model: word + token_type[0] embeddings -> LN; 12 post-norm layers:
//   x = LN1(x + Wo * attn(rope(Wqkv x)));  x = LN2(x + Wdown * (Wup x * silu(Wgate x)))
// rotary over the full head dim (NeoX halves, base from the GGUF), bidirectional attention, no biases;
// mean pool over all tokens + L2 normalise.  Weights come from any nomic-bert GGUF (f32/f16/q8_0...) and are
// converted at load to a per-tensor type (--wtype), so the quality/speed trade is a load-time choice.
#pragma once
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "nomic_tok.hpp"
#include "nomic_attn.hpp"
#include "nomic_gemm.hpp"

namespace nomic {

// ---------------------------------------------------------------- thread pool (spin, then sleep when idle) ----
class Pool {
public:
    explicit Pool(int n) : n_(n < 1 ? 1 : n) {
        for (int i = 1; i < n_; i++) th_.emplace_back([this, i] { worker(i); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(m_); stop_ = true; gen_.fetch_add(1); }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    // run f(ith, nth) on every thread (the caller is thread 0) and wait for all of them
    void run(const std::function<void(int, int)>& f) {
        if (n_ == 1) { f(0, 1); return; }
        job_ = &f;
        pending_.store(n_ - 1, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> l(m_); gen_.fetch_add(1, std::memory_order_release); }
        cv_.notify_all();
        f(0, n_);
        while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
    }
private:
    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    void worker(int ith) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g;
            int spins = 0;
            while ((g = gen_.load(std::memory_order_acquire)) == seen && spins < 200000) { cpu_relax(); spins++; }
            if (g == seen) {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return gen_.load() != seen; });
                g = gen_.load();
            }
            seen = g;
            if (stop_) return;
            (*job_)(ith, n_);
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    int n_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    const std::function<void(int, int)>* job_ = nullptr;
    std::mutex m_;
    std::condition_variable cv_;
    bool stop_ = false;
};

// ------------------------------------------------------------------------------------------- weights ----
struct Linear {            // y[T x N] = x[T x K] * W^T,  W rows in ggml type `type`
    ggml_type type = GGML_TYPE_F32;
    int64_t N = 0, K = 0;
    size_t row_bytes = 0;
    std::vector<uint8_t> data;
    std::vector<float> dscale;     // Q8_0: f32 block scales [N][K/32] for the tile kernel
};

struct Layer {
    Linear qkv, out, up, gate, down;
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
};

struct Options {
    std::string wtype = "f16";     // f16 | bf16 | q8_0 | f32 | mixed spec "q8_0,ffn_down=f16,blk.0=f16"
    int threads = 2;
    size_t max_tokens = 2048;
};

class Model {
public:
    int n_layer = 12, n_embd = 768, n_head = 12, n_ff = 3072;
    float eps = 1e-12f, rope_base = 1000.f;
    std::vector<uint16_t> tok_embd;     // f16 rows, token_type[0] folded in
    std::vector<float> emb_ln_w, emb_ln_b;
    std::vector<Layer> layers;
    nomic_tok::Tokenizer tok;
    std::string wtype_desc;

    void load(const std::string& path, const Options& opt);
};

inline ggml_type parse_type(const std::string& s) {
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q6_k") return GGML_TYPE_Q6_K;
    if (s == "q5_k") return GGML_TYPE_Q5_K;
    if (s == "q4_k") return GGML_TYPE_Q4_K;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unknown weight type " + s);
}

// "q8_0,ffn_down=f16,blk.11=f16": default type, then name-substring overrides (last match wins)
inline ggml_type pick_type(const std::string& spec, const std::string& name) {
    ggml_type t = GGML_TYPE_F16;
    size_t p = 0;
    bool first = true;
    while (p <= spec.size()) {
        size_t e = spec.find(',', p); if (e == std::string::npos) e = spec.size();
        std::string item = spec.substr(p, e - p);
        size_t eq = item.find('=');
        if (eq == std::string::npos) { if (first) t = parse_type(item); }
        else {
            if (name.find(item.substr(0, eq)) != std::string::npos)   // substring: "ffn_down", "blk.11."
                t = parse_type(item.substr(eq + 1));
        }
        first = false;
        p = e + 1;
    }
    return t;
}

inline std::vector<float> tensor_f32(const ggml_tensor* t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) { memcpy(out.data(), t->data, n * sizeof(float)); return out; }
    const auto* tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) throw std::runtime_error(std::string("cannot dequantise ") + t->name);
    const int64_t K = t->ne[0], rows = n / K;
    const size_t rb = ggml_row_size(t->type, K);
    for (int64_t r = 0; r < rows; r++) tr->to_float((const char*) t->data + r * rb, out.data() + r * K, K);
    return out;
}

inline void Model::load(const std::string& path, const Options& opt) {
    ggml_cpu_init();
    ggml_context* ctx = nullptr;
    gguf_init_params gp{false, &ctx};
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) throw std::runtime_error("cannot read GGUF " + path);
    auto kv_u32 = [&](const char* k, int def) { int64_t i = gguf_find_key(g, k); return i < 0 ? def : int(gguf_get_val_u32(g, i)); };
    auto kv_f32 = [&](const char* k, float def) { int64_t i = gguf_find_key(g, k); return i < 0 ? def : gguf_get_val_f32(g, i); };
    {
        int64_t i = gguf_find_key(g, "general.architecture");
        std::string arch = i < 0 ? "" : gguf_get_val_str(g, i);
        if (arch != "nomic-bert") throw std::runtime_error("not a nomic-bert GGUF (architecture '" + arch + "')");
    }
    n_layer = kv_u32("nomic-bert.block_count", 12);
    n_embd = kv_u32("nomic-bert.embedding_length", 768);
    n_ff = kv_u32("nomic-bert.feed_forward_length", 3072);
    n_head = kv_u32("nomic-bert.attention.head_count", 12);
    eps = kv_f32("nomic-bert.attention.layer_norm_epsilon", 1e-12f);
    rope_base = kv_f32("nomic-bert.rope.freq_base", 1000.f);
    {
        int64_t i = gguf_find_key(g, "tokenizer.ggml.tokens");
        if (i < 0) throw std::runtime_error("GGUF has no tokenizer.ggml.tokens");
        size_t n = gguf_get_arr_n(g, i);
        std::vector<std::string> toks(n);
        for (size_t j = 0; j < n; j++) toks[j] = gguf_get_arr_str(g, i, j);
        // llama.cpp's converter stores WordPiece in "phantom space" form: word-initial "x" -> "▁x",
        // continuation "##x" -> "x", "[SPECIAL]" kept. Undo it so lookups match the HF vocab.
        static const std::string ph = "\xE2\x96\x81";   // U+2581
        bool phantom = false;
        for (auto& t : toks) if (t.compare(0, ph.size(), ph) == 0) { phantom = true; break; }
        if (phantom)
            for (auto& t : toks) {
                if (t.size() >= 2 && t.front() == '[' && t.back() == ']') continue;
                if (t.compare(0, ph.size(), ph) == 0) t = t.substr(ph.size());
                else t = "##" + t;
            }
        tok.set_vocab(toks);
    }
    auto T = [&](const std::string& name) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(ctx, name.c_str());
        if (!t) throw std::runtime_error("missing tensor " + name);
        return t;
    };
    {   // embeddings: f16 rows with token_type[0] folded in
        ggml_tensor* te = T("token_embd.weight");
        std::vector<float> w = tensor_f32(te), tt = tensor_f32(T("token_types.weight"));
        const int64_t V = te->ne[1];
        tok_embd.resize(V * n_embd);
        for (int64_t v = 0; v < V; v++)
            for (int k = 0; k < n_embd; k++) tok_embd[v * n_embd + k] = ggml_fp32_to_fp16(w[v * n_embd + k] + tt[k]);
        emb_ln_w = tensor_f32(T("token_embd_norm.weight"));
        emb_ln_b = tensor_f32(T("token_embd_norm.bias"));
    }
    auto lin = [&](const std::string& name, Linear& L) {
        ggml_tensor* t = T(name);
        L.K = t->ne[0]; L.N = t->ne[1];
        L.type = pick_type(opt.wtype, name);
        if (L.K % ggml_blck_size(L.type)) L.type = GGML_TYPE_F16;
        L.row_bytes = ggml_row_size(L.type, L.K);
        L.data.resize(L.row_bytes * L.N);
        if (t->type == L.type) { memcpy(L.data.data(), t->data, L.data.size()); }
        else {
            std::vector<float> f = tensor_f32(t);
            ggml_quantize_chunk(L.type, f.data(), L.data.data(), 0, L.N, L.K, nullptr);
        }
        if (L.type == GGML_TYPE_Q8_0) {
            const int64_t nb = L.K / 32;
            L.dscale.resize(L.N * nb);
            for (int64_t r = 0; r < L.N; r++)
                for (int64_t b = 0; b < nb; b++) {
                    ggml_fp16_t h; memcpy(&h, L.data.data() + r * L.row_bytes + b * 34, 2);
                    L.dscale[r * nb + b] = ggml_fp16_to_fp32(h);
                }
        }
    };
    layers.resize(n_layer);
    size_t bytes = 0;
    for (int l = 0; l < n_layer; l++) {
        std::string p = "blk." + std::to_string(l) + ".";
        Layer& L = layers[l];
        lin(p + "attn_qkv.weight", L.qkv); lin(p + "attn_output.weight", L.out);
        lin(p + "ffn_up.weight", L.up); lin(p + "ffn_gate.weight", L.gate); lin(p + "ffn_down.weight", L.down);
        L.ln1_w = tensor_f32(T(p + "attn_output_norm.weight")); L.ln1_b = tensor_f32(T(p + "attn_output_norm.bias"));
        L.ln2_w = tensor_f32(T(p + "layer_output_norm.weight")); L.ln2_b = tensor_f32(T(p + "layer_output_norm.bias"));
        for (Linear* x : {&L.qkv, &L.out, &L.up, &L.gate, &L.down}) bytes += x->data.size();
    }
    wtype_desc = opt.wtype + " (" + std::to_string(bytes >> 20) + " MiB matmul weights)";
    gguf_free(g);
    ggml_free(ctx);
}

// ------------------------------------------------------------------------------------------- forward ----
class Encoder {
public:
    Encoder(const Model& m, int threads) : m_(m), pool_(threads), sc_(size_t(threads < 1 ? 1 : threads)) {}

    std::vector<int> tokenize(const std::string& s, size_t max_len) const { return m_.tok.encode(s, max_len); }

    // mean-pooled, L2-normalised embedding of one token sequence
    std::vector<float> embed(const std::vector<int>& ids) {
        const int T = int(ids.size()), H = m_.n_embd, F = m_.n_ff;
        x_.resize(size_t(T) * H); tmp_.resize(size_t(T) * H);
        qkv_.resize(size_t(T) * 3 * H); att_.resize(size_t(T) * H);
        ug_.resize(size_t(T) * 2 * F);
        rope_tables(T);
        const int V = int(m_.tok_embd.size() / H);
        for (int t = 0; t < T; t++) {
            int id = ids[t] < 0 || ids[t] >= V ? m_.tok.unk_id : ids[t];
            const uint16_t* e = &m_.tok_embd[size_t(id) * H];
            for (int k = 0; k < H; k++) x_[size_t(t) * H + k] = ggml_fp16_to_fp32(e[k]);
        }
        layer_norm(x_.data(), T, m_.emb_ln_w, m_.emb_ln_b);
        for (const Layer& L : m_.layers) {
            matmul(L.qkv, x_.data(), T, qkv_.data(), 3 * H, 0);
            attention(T);
            matmul(L.out, att_.data(), T, tmp_.data(), H, 0);
            add_ln(T, L.ln1_w, L.ln1_b);
            matmul(L.up, x_.data(), T, ug_.data(), 2 * F, 0);
            matmul(L.gate, x_.data(), T, ug_.data(), 2 * F, F);
            swiglu(T);
            matmul(L.down, ug_.data(), T, tmp_.data(), H, 0, 2 * F);
            add_ln(T, L.ln2_w, L.ln2_b);
        }
        std::vector<float> out(H, 0.f);
        for (int t = 0; t < T; t++) for (int k = 0; k < H; k++) out[k] += x_[size_t(t) * H + k];
        double nn = 0; for (float v : out) nn += double(v) * v;
        float inv = nn > 0 ? float(1.0 / std::sqrt(nn)) : 0.f;
        for (float& v : out) v *= inv;
        return out;
    }

private:
    const Model& m_;
    Pool pool_;
    std::vector<float> x_, tmp_, qkv_, att_, ug_, cos_, sin_;
    std::vector<uint8_t> xq_;
    std::vector<float> kt_, xd_;
    std::vector<std::vector<float>> sc_;   // per-thread score scratch
    int rope_T_ = 0;

    void rope_tables(int T) {
        const int hd = m_.n_embd / m_.n_head, half = hd / 2;
        if (T <= rope_T_) return;
        cos_.resize(size_t(T) * half); sin_.resize(size_t(T) * half);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < half; i++) {
                double inv = std::pow(double(m_.rope_base), -2.0 * i / hd);
                double a = t * inv;
                cos_[size_t(t) * half + i] = float(std::cos(a));
                sin_[size_t(t) * half + i] = float(std::sin(a));
            }
        rope_T_ = T;
    }

    // y[t*ldy + y_off + n] = x[t*ldx + :] . W[n]   (ldx defaults to K)
    void matmul(const Linear& W, const float* x, int T, float* y, int ldy, int y_off, int ldx = 0) {
        if (!ldx) ldx = int(W.K);
#ifdef NOMIC_GEMM_AVX2
        if (W.type == GGML_TYPE_F16 && W.K % 8 == 0 && !std::getenv("NOMIC_F16_GGML")) {   // f16 tile GEMM, f32 activations
            const int64_t N = W.N, RBf = 16, nrbf = (N + RBf - 1) / RBf, TBf = 48;
            std::atomic<int64_t> nextf{0};
            pool_.run([&](int, int) {
                for (;;) {
                    const int64_t b = nextf.fetch_add(1, std::memory_order_relaxed);
                    if (b >= nrbf) break;
                    const int r0 = int(b * RBf), r1 = int(std::min<int64_t>(N, r0 + RBf));
                    for (int t0 = 0; t0 < T; t0 += int(TBf))
                        nomic_gemm::f16_rows(int(W.K), (const uint16_t*) W.data.data(), r0, r1, x + size_t(t0) * ldx, ldx,
                                             std::min<int>(int(TBf), T - t0), y + size_t(t0) * ldy, ldy, y_off);
                }
            });
            return;
        }
#endif
        const auto* tw = ggml_get_type_traits_cpu(W.type);
        const ggml_type vt = tw->vec_dot_type;
        const auto* tv = ggml_get_type_traits_cpu(vt);
        const size_t xrb = ggml_row_size(vt, W.K);
        const void* xq = x;
        if (vt != GGML_TYPE_F32 || ldx != W.K) {
            xq_.resize(xrb * T);
            uint8_t* dst = xq_.data();
            pool_.run([&](int ith, int nth) {
                for (int t = ith; t < T; t += nth) {
                    if (vt == GGML_TYPE_F32) memcpy(dst + t * xrb, x + size_t(t) * ldx, xrb);
                    else tv->from_float(x + size_t(t) * ldx, dst + t * xrb, W.K);
                }
            });
            xq = dst;
        }
        const int64_t N = W.N;
        if (W.type == GGML_TYPE_Q8_0 && !W.dscale.empty() && N % 4 == 0) {
            const int64_t nb = W.K / 32;
            xd_.resize(size_t(T) * nb);
            for (int t = 0; t < T; t++)
                for (int64_t b = 0; b < nb; b++) {
                    ggml_fp16_t h; memcpy(&h, (const uint8_t*) xq + t * xrb + b * 34, 2);
                    xd_[t * nb + b] = ggml_fp16_to_fp32(h);
                }
            const int64_t RBq = 32, TBq = 48, nrbq = N / RBq + (N % RBq ? 1 : 0);
            std::atomic<int64_t> nextq{0};
            pool_.run([&](int, int) {
                for (;;) {
                    int64_t b = nextq.fetch_add(1, std::memory_order_relaxed);
                    if (b >= nrbq) break;
                    const int r0 = int(b * RBq), r1 = int(std::min<int64_t>(N, r0 + RBq));
                    for (int t0 = 0; t0 < T; t0 += int(TBq)) {
                        const int nt = std::min<int>(int(TBq), T - t0);
                        nomic_gemm::q8_0_rows(int(W.K), W.data.data(), W.row_bytes, W.dscale.data(), r0, r1,
                                              (const uint8_t*) xq + size_t(t0) * xrb, xrb, xd_.data() + size_t(t0) * nb, nt,
                                              y + size_t(t0) * ldy, ldy, y_off);
                    }
                }
            });
            return;
        }
        const int64_t RB = 16;                       // output rows per work item (row block stays in L1)
        const int64_t TB = 64;                       // token tile (activation tile stays in L2)
        const int64_t nrb = (N + RB - 1) / RB;
        std::atomic<int64_t> next{0};
        auto vec_dot = tw->vec_dot;
        pool_.run([&](int, int) {
            for (;;) {
                int64_t b = next.fetch_add(1, std::memory_order_relaxed);
                if (b >= nrb) break;
                const int64_t r0 = b * RB, r1 = std::min(N, r0 + RB);
                for (int64_t t0 = 0; t0 < T; t0 += TB) {
                    const int64_t t1 = std::min<int64_t>(T, t0 + TB);
                    for (int64_t r = r0; r < r1; r++) {
                        const uint8_t* wr = W.data.data() + r * W.row_bytes;
                        for (int64_t t = t0; t < t1; t++)
                            vec_dot(int(W.K), y + t * ldy + y_off + r, 0, wr, 0, (const uint8_t*) xq + t * xrb, 0, 1);
                    }
                }
            }
        });
    }

    void layer_norm(float* x, int T, const std::vector<float>& w, const std::vector<float>& b) {
        const int H = m_.n_embd; const float eps = m_.eps;
        pool_.run([&](int ith, int nth) {
            for (int t = ith; t < T; t += nth) {
                float* r = x + size_t(t) * H;
                double s = 0, s2 = 0;
                for (int k = 0; k < H; k++) s += r[k];
                const float mean = float(s / H);
                for (int k = 0; k < H; k++) { float d = r[k] - mean; s2 += double(d) * d; }
                const float inv = float(1.0 / std::sqrt(s2 / H + eps));
                for (int k = 0; k < H; k++) r[k] = (r[k] - mean) * inv * w[k] + b[k];
            }
        });
    }

    void add_ln(int T, const std::vector<float>& w, const std::vector<float>& b) {
        const size_t n = size_t(T) * m_.n_embd;
        for (size_t i = 0; i < n; i++) x_[i] += tmp_[i];
        layer_norm(x_.data(), T, w, b);
    }

    void swiglu(int T) {
        const int F = m_.n_ff;
        pool_.run([&](int ith, int nth) {
            for (int t = ith; t < T; t += nth) {
                float* u = ug_.data() + size_t(t) * 2 * F;
                const float* g = u + F;
                int i = 0;
#ifdef NOMIC_AVX2
                const __m256 one = _mm256_set1_ps(1.f), neg = _mm256_set1_ps(-0.f);
                for (; i + 8 <= F; i += 8) {
                    const __m256 gv = _mm256_loadu_ps(g + i);
                    const __m256 sg = _mm256_div_ps(gv, _mm256_add_ps(one, nomic_attn::v_expf(_mm256_xor_ps(gv, neg))));
                    _mm256_storeu_ps(u + i, _mm256_mul_ps(_mm256_loadu_ps(u + i), sg));
                }
#endif
                for (; i < F; i++) u[i] = u[i] * (g[i] / (1.f + std::exp(-g[i])));
            }
        });
    }

    void attention(int T) {
        const int H = m_.n_embd, nh = m_.n_head, hd = H / nh, half = hd / 2;
        // rope q and k in place (NeoX halves)
        pool_.run([&](int ith, int nth) {
            for (int t = ith; t < T; t += nth) {
                const float* c = &cos_[size_t(t) * half]; const float* s = &sin_[size_t(t) * half];
                for (int part = 0; part < 2; part++)
                    for (int h = 0; h < nh; h++) {
                        float* v = qkv_.data() + size_t(t) * 3 * H + part * H + h * hd;
                        for (int i = 0; i < half; i++) {
                            float a = v[i], bb = v[i + half];
                            v[i] = a * c[i] - bb * s[i];
                            v[i + half] = bb * c[i] + a * s[i];
                        }
                    }
            }
        });
        const float scale = 1.f / std::sqrt(float(hd));
        if (hd != 64) throw std::runtime_error("attention kernel expects head dim 64");
        const int Tp = (T + 7) & ~7;
        kt_.resize(size_t(nh) * hd * Tp);
        pool_.run([&](int ith, int nth) {
            for (int h = ith; h < nh; h += nth) nomic_attn::transpose_k(qkv_.data(), T, Tp, H, h, kt_.data() + size_t(h) * hd * Tp);
        });
        const int64_t QB = 16, nqb = (T + QB - 1) / QB, items = int64_t(nh) * nqb;
        std::atomic<int64_t> next{0};
        pool_.run([&](int ith, int) {
            std::vector<float>& sc = sc_[ith];
            sc.resize(size_t(4) * Tp);
            for (;;) {
                int64_t it = next.fetch_add(1, std::memory_order_relaxed);
                if (it >= items) break;
                const int h = int(it / nqb);
                const int q0 = int((it % nqb) * QB), q1 = std::min<int>(T, q0 + int(QB));
                nomic_attn::head_rows(qkv_.data(), kt_.data() + size_t(h) * hd * Tp, T, Tp, H, h, q0, q1, scale, sc.data(), att_.data());
            }
        });
    }
};

}  // namespace nomic
