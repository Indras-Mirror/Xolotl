// qwen4_g1_gate <model.gguf> <ref-dir> <layers e.g. 0,1,3,11,36> [threads]
//
// Gate G1 of docs/train/QWEN4_TRAIN_PLAN.md: each listed layer's FORWARD as a training graph (qfn_topk.hpp +
// qwen4_train.hpp, all weights exact-dequantized to F32) on the torch oracle's input for that layer
// (~/.quetza-data/qwen4/heal/dump_layer_ref.py, exported as raw files: in<l>.f32 [T, hc*D], out<l>.f32,
// attn_out<l>.f32 [T, D], route_ids<l>.i32 [T, 8], ids.i64, ple1_ngram_ids.i64 [T, 16], ple1_e.f32, ple1_out.f32).
// Reports per layer: PLE ids / rows / delta (layer 1), attention-block output, router top-8 agreement, layer output.
// Bar: rel err < 1e-4 (f32 vs f32 on identical dequantized weights).
#include "ggml.h"
#include "ggml-cpu.h"
#include "qwen4_train.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace xolotl::train;

template <typename T>
static std::vector<T> readv(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<T> v((size_t) n / sizeof(T));
    if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) std::exit(1);
    std::fclose(f);
    return v;
}

static double rel(const float * a, const float * b, size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; ++i) { const double d = (double) a[i] - b[i]; e += d * d; r += (double) b[i] * b[i]; }
    return std::sqrt(e / (r > 0 ? r : 1));
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <model.gguf> <ref-dir> <layers> [threads]\n", argv[0]); return 2; }
    const std::string ref = std::string(argv[2]) + "/";
    std::vector<int64_t> layers;
    if (std::string(argv[3]) != "all")
        for (const char * s = argv[3]; *s;) { layers.push_back(strtoll(s, (char **) &s, 10)); if (*s == ',') ++s; else if (*s) break; }
    const int nth = argc > 4 ? atoi(argv[4]) : 12;

    Q4File q;
    if (!q.open(argv[1])) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    const QfnGeom G = qfn_geom(q.p);
    const std::vector<int64_t> ids = readv<int64_t>(ref + "ids.i64");
    const int64_t T = (int64_t) ids.size(), row = G.hc * G.D;
    std::printf("[g1] D %lld hc %lld T %lld E %lld K %lld | attn %lld/%lld x %lld rot %lld | eps %g rope %g\n",
                (long long) G.D, (long long) G.hc, (long long) T, (long long) G.E, (long long) G.K, (long long) G.n_head,
                (long long) G.n_kv, (long long) G.ahd, (long long) G.n_rot, G.eps, G.rope_base);

    const bool chain = std::string(argv[3]) == "all";
    if (chain) {
        layers.clear();
        for (int64_t l = 0; l < G.NL - 1; ++l) layers.push_back(l);          // block_count 41 = 40 + the MTP layer
    }
    std::vector<float> carry;                                              // chain mode: our own running h
    if (chain) {
        const std::vector<float> want_e = readv<float>(ref + "embed.f32");
        carry.resize((size_t) (T * row));
        for (int64_t t = 0; t < T; ++t) {
            const std::vector<float> r = q.rows_f32("token_embd.weight", ids[(size_t) t], 1);
            for (int64_t s = 0; s < G.hc; ++s) std::memcpy(&carry[(size_t) (t * row + s * G.D)], r.data(), (size_t) G.D * 4);
        }
        std::printf("[g2] embed rel %.3e\n", rel(carry.data(), want_e.data(), carry.size()));
    }
    for (int64_t l : layers) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string L = std::to_string((long long) l);
        ggml_context * wc = qwen4_load_layer(q, l);
        const double tload = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> in = chain ? carry : readv<float>(ref + "in" + L + ".f32");
        const std::vector<float> want_out = readv<float>(ref + "out" + L + ".f32");
        const std::vector<float> want_att = readv<float>(ref + "attn_out" + L + ".f32");
        const std::vector<int32_t> want_rt = readv<int32_t>(ref + "route_ids" + L + ".i32");

        ggml_init_params ip = { (size_t) 6144 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, G.D, G.hc, T);
        std::memcpy(x->data, in.data(), in.size() * 4);
        ggml_tensor * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
        for (int64_t t = 0; t < T; ++t) ((int32_t *) pos->data)[t] = (int32_t) t;
        ggml_tensor * ident = ggml_new_tensor_2d(c, GGML_TYPE_F32, kGdnChunk, kGdnChunk);
        for (int i = 0; i < kGdnChunk * kGdnChunk; ++i) ((float *) ident->data)[i] = (i % (kGdnChunk + 1)) == 0 ? 1.0f : 0.0f;

        ggml_tensor * ple = nullptr;
        if (q.p.has("blk." + L + ".ple_key.weight")) {
            Qwen4Ple P;
            P.read(q.p);
            const std::vector<int64_t> ng = P.ngram_ids(ids), want_ng = readv<int64_t>(ref + "ple" + L + "_ngram_ids.i64");
            size_t bad = 0;
            for (size_t i = 0; i < ng.size(); ++i) bad += ng[i] != want_ng[i];
            const std::vector<float> e = qwen4_ple_gather(q, ng, P.n_heads()), want_e = readv<float>(ref + "ple" + L + "_e.f32");
            std::printf("[g1] L%lld PLE ngram ids: %zu/%zu differ | rows rel %.3e\n", (long long) l, bad, ng.size(),
                        rel(e.data(), want_e.data(), e.size()));
            ggml_tensor * emb = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t) (e.size() / (size_t) T), T);
            std::memcpy(emb->data, e.data(), e.size() * 4);
            ple = qwen4_ple_block(c, x, emb, q.p, l, G);
            x = ggml_add(c, x, ple);
        }
        TopLayer TL = qfn_top_layer(c, q.p, l, G, ident);
        ggml_tensor * inj = nullptr;
        ggml_tensor * mixed = qfn_hc_mix(c, x, TL.hc_attn, G.hc, G.eps, &inj);
        ggml_tensor * att = TL.qsa ? qfn_qsa_dense_block(c, mixed, q.p, l, G, pos, nullptr, 1.0f)
                                   : qfn_gdn_block(c, mixed, TL.gdn, G.hd, G.nk, G.nv, G.d_conv, G.eps);
        ggml_tensor * res1 = qfn_hc_combine(c, x, att, inj, G.hc);
        ggml_tensor * inj2 = nullptr;
        ggml_tensor * m2 = qfn_hc_mix(c, res1, TL.hc_ffn, G.hc, G.eps, &inj2);
        ggml_tensor * rl = ggml_mul_mat(c, q.p.get("blk." + L + ".ffn_gate_inp.weight"), m2);   // [E, T]
        ggml_cgraph * g = ggml_new_graph_custom(c, 65536, false);
        ggml_build_forward_expand(g, rl);
        ggml_build_forward_expand(g, att);
        if (ple) ggml_build_forward_expand(g, ple);
        ggml_graph_compute_with_ctx(c, g, nth);
        if (ple) {
            const std::vector<float> want_p = readv<float>(ref + "ple" + L + "_out.f32");
            std::printf("[g1] L%lld PLE delta rel %.3e\n", (long long) l, rel((const float *) ple->data, want_p.data(), want_p.size()));
        }
        const double e_att = rel((const float *) att->data, want_att.data(), want_att.size());

        // routing: ours vs the oracle's (top-8 sets per token)
        std::vector<float> lt((size_t) (G.E * T));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t e = 0; e < G.E; ++e) lt[(size_t) (e * T + t)] = ((const float *) rl->data)[(size_t) (t * G.E + e)];
        std::vector<int32_t> rids;
        std::vector<float> rw;
        moe_route(lt.data(), G.E, T, G.K, rids, rw);
        int64_t miss = 0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < G.K; ++k) {
                bool hit = false;
                for (int64_t k2 = 0; k2 < G.K; ++k2) hit = hit || rids[(size_t) (t * G.K + k)] == want_rt[(size_t) (t * G.K + k2)];
                miss += !hit;
            }
        // the FFN on the ORACLE's routing (isolates the expert math from a near-tie flip)
        std::vector<int32_t> use = chain ? rids : std::vector<int32_t>(want_rt.begin(), want_rt.end());
        std::vector<std::vector<int32_t>> tok_of, pair_of;
        moe_expert_lists(use, G.K, T, G.E, tok_of, pair_of);
        MoeIndex ix = moe_make_index(c, use, G.K, T, G.E, tok_of, pair_of);
        ggml_tensor * y = qfn_hc_combine(c, res1, qfn_ffn(c, m2, q.p, l, ix), inj2, G.hc);
        ggml_cgraph * g2 = ggml_new_graph_custom(c, 65536, false);
        ggml_build_forward_expand(g2, y);
        ggml_graph_compute_with_ctx(c, g2, nth);
        const double e_out = rel((const float *) y->data, want_out.data(), want_out.size());
        double upd_e = 0, upd_r = 0;
        for (size_t i = 0; i < want_out.size(); ++i) {
            const double du = (double) ((const float *) y->data)[i] - in[i], dr = (double) want_out[i] - in[i];
            upd_e += (du - dr) * (du - dr); upd_r += dr * dr;
        }
        std::printf("[g1] L%lld %s: attn-block rel %.3e | route top-8 misses %lld/%lld | out rel %.3e, update rel %.3e "
                    "(load %.1f s, total %.1f s)\n", (long long) l, TL.qsa ? "QSA" : "GDN", e_att, (long long) miss,
                    (long long) (T * G.K), e_out, std::sqrt(upd_e / upd_r), tload,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
        if (chain) std::memcpy(carry.data(), y->data, carry.size() * 4);
        ggml_free(c);
        ggml_free(wc);
        q.p.t.clear();
    }
    if (chain) {                                                           // head + the oracle's top-64
        size_t bytes = 0;
        std::vector<std::string> hn = { "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight" };
        for (auto & n : hn) bytes += (size_t) ggml_nelements(q.meta(n)) * 4 + 512;
        ggml_init_params wp = { bytes + 8 * ggml_tensor_overhead() + (1u << 20), nullptr, false };
        ggml_context * wc = ggml_init(wp);
        for (auto & n : hn) {
            ggml_tensor * m = q.meta(n);
            ggml_tensor * t = ggml_new_tensor(wc, GGML_TYPE_F32, ggml_n_dims(m), m->ne);
            const std::vector<float> v = q.all_f32(n);
            std::memcpy(t->data, v.data(), v.size() * 4);
            q.p.t[n] = t;
        }
        ggml_init_params ip = { (size_t) 2048 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, G.D, G.hc, T);
        std::memcpy(x->data, carry.data(), carry.size() * 4);
        ggml_tensor * lg = qfn_head(c, x, q.p, G);
        ggml_cgraph * g = ggml_new_graph_custom(c, 4096, false);
        ggml_build_forward_expand(g, lg);
        ggml_graph_compute_with_ctx(c, g, nth);
        const std::vector<int32_t> tid = readv<int32_t>(ref + "logit_top_ids.i32");
        const std::vector<float> tlp = readv<float>(ref + "logit_top_lp.f32");
        const int64_t V = lg->ne[0];
        double kl = 0, maxkl = 0;
        int agree = 0;
        for (int64_t t = 0; t < T; ++t) {
            const float * z = (const float *) lg->data + (size_t) (t * V);
            double m = -1e30;
            for (int64_t i = 0; i < V; ++i) m = std::fmax(m, (double) z[i]);
            double s = 0;
            for (int64_t i = 0; i < V; ++i) s += std::exp((double) z[i] - m);
            const double lse = m + std::log(s);
            int64_t am = 0;
            for (int64_t i = 1; i < V; ++i) if (z[i] > z[am]) am = i;
            agree += am == tid[(size_t) (t * 64)];
            double k = 0, pt = 0, po = 0;                                  // top-64 + one remainder bucket
            for (int j = 0; j < 64; ++j) {
                const double lr = tlp[(size_t) (t * 64 + j)], lo = (double) z[tid[(size_t) (t * 64 + j)]] - lse;
                k += std::exp(lr) * (lr - lo); pt += std::exp(lr); po += std::exp(lo);
            }
            const double rr = std::fmax(1.0 - pt, 1e-12), ro = std::fmax(1.0 - po, 1e-12);
            k += rr * std::log(rr / ro);
            kl += k; maxkl = std::fmax(maxkl, k);
        }
        std::printf("[g2] head: KL(oracle top-64 || ours) mean %.3e max %.3e | top-1 agree %d/%lld\n", kl / T, maxkl, agree, (long long) T);
        ggml_free(c);
        ggml_free(wc);
    }
    return 0;
}
