// qwen4_heal_train <model.gguf> <targets-dir> <run-dir> [steps]
//
// Engine-native heal LoRA training for Qwen4-35B-A3B (docs/train/QWEN4_TRAIN_PLAN.md) on ONE RTX 4090, with the
// frozen weights exactly as served: dense tensors in their GGUF types (Q8_0) on the GPU, routed experts PACKED on the
// GPU (any Xolotl type incl. TQP3/TQP4/Q2_0) and dequantized per layer visit into an F16 scratch with the engine's own
// iq_dequant_f16, the PLE n-gram block in-graph (qwen4_train.hpp, gate G1 PASS vs the torch oracle).
//
// Loss = KL(teacher || student) on the teacher's top-64 log-probs + one remainder bucket (heal_train.py kl_chunk),
// mean per position.  Per step (one window of T tokens), the qfn_harness_train pattern:
//   1. forward 40 layers (no grad): per layer a routing graph (router logits -> host top-8) and a forward graph;
//      every layer's input saved on the host
//   2. head in chunks of 256 positions: KL -> d loss / d h_40
//   3. layers 39 -> 0: one VJP graph per layer (surrogate sum(out * g_out)) -> d/d h_l and the adapter grads
//   4. AdamW on the host (global-norm clip, warmup + cosine), adapters re-uploaded
// Adapters (LST1 targets): GDN attn_qkv (0), attn_gate (1), ssm_out (2); attention q (3), k (4), v (5), o (6);
// shared expert gate (7), up (8), down (9); router (10).  Rows are in the GGUF/engine order already (no maps).
//
// targets-dir (tools: ~/.quetza-data/qwen4/heal/targets_to_raw.py): meta.txt "N T", ids.i32 [N, T],
// tid.i32 [N, T, 64], tlp.f16 [N, T, 64]; the last QH_EVAL_N windows are held out.
// env: QH_LR (1e-4) QH_RANK (16) QH_ALPHA (32) QH_WARMUP (20) QH_EVAL_EVERY (25) QH_EVAL_N (8) QH_CLIP (1.0)
//      QH_SAVE_EVERY (100) QH_SEED (1) QH_T (window length cap) QH_TARGETS ("0-10")
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "qwen4_train.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <functional>
#include <future>
#include <thread>
#include <vector>

namespace strata::kernels {
void iq_dequant_f16(int ggml_type, const void * src, int64_t n, uint16_t * dst, void * stream, const float * scale = nullptr);
}

using namespace xolotl::train;

static const char * env(const char * k, const char * d) { const char * v = std::getenv(k); return v && *v ? v : d; }

// ---- profiling (QH_PROF=1): wall seconds per phase, printed per step
static double g_prof[16] = {0};   // 0 route 1 fwd 2 vjp 3 head 4 experts-dequant 5 - 6 alloc 7 compute
static bool g_profon = std::getenv("QH_PROF") != nullptr;
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double g_mark = 0;
static inline void pmark(int i) { if (!g_profon) return; const double t = now_s(); if (i >= 0) g_prof[i] += t - g_mark; g_mark = t; }

// ---- one graph on the backend (qfn_harness_train.cpp G1, unchanged) ------------------------------------------------
static ggml_gallocr_t g_alloc = nullptr;
static size_t g_alloc_peak = 0;
static size_t g_max_nodes = 0;
struct GB {
    ggml_context * c = nullptr;
    ggml_cgraph * gf = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> up;
    double t_born = 0;
    explicit GB(size_t n_nodes = 1 << 17) {
        t_born = g_profon ? now_s() : 0;
        ggml_init_params ip = { ggml_tensor_overhead() * (n_nodes * 2) + ggml_graph_overhead_custom(n_nodes, true), nullptr, true };
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, n_nodes, true);
    }
    ~GB() { if (c) ggml_free(c); }
    // node count of the graph as built (call after run/build_forward_expand)
    void note_nodes() {
        const size_t n = (size_t) ggml_graph_n_nodes(gf);
        if (n > g_max_nodes) g_max_nodes = n;
    }
    ggml_tensor * f32(const float * d, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_input(t);
        up.emplace_back(t, std::vector<uint8_t>((const uint8_t *) d, (const uint8_t *) d + (size_t) ggml_nbytes(t)));
        return t;
    }
    // the same without a copy: d must stay alive until run()
    std::vector<std::pair<ggml_tensor *, const void *>> upref;
    ggml_tensor * f32ref(const float * d, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_input(t);
        upref.emplace_back(t, d);
        return t;
    }
    ggml_tensor * i32(const std::vector<int32_t> & d) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) d.size());
        ggml_set_input(t);
        up.emplace_back(t, std::vector<uint8_t>((const uint8_t *) d.data(), (const uint8_t *) (d.data() + d.size())));
        return t;
    }
    bool run(ggml_backend_t be, ggml_tensor * loss_or_null, const std::vector<ggml_tensor *> & outs,
             const std::vector<ggml_tensor *> & grads_of = {}) {
        const double tr = g_profon ? now_s() : 0;
        if (g_profon) g_prof[5] += tr - t_born;
        for (ggml_tensor * o : outs) if (o) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }
        if (loss_or_null) {
            ggml_set_loss(loss_or_null);
            ggml_build_forward_expand(gf, loss_or_null);
            ggml_build_backward_expand(c, gf, nullptr);
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
                if (ggml_tensor * acc = ggml_graph_get_grad_acc(gf, ggml_graph_node(gf, i))) ggml_set_input(acc);
            for (ggml_tensor * t : grads_of) {
                if (ggml_tensor * acc = ggml_graph_get_grad_acc(gf, t)) ggml_set_input(acc);
                if (ggml_tensor * gr = ggml_graph_get_grad(gf, t)) ggml_set_output(gr);
            }
        }
        if (!g_alloc) g_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        const double ta = g_profon ? now_s() : 0;
        if (g_profon) { g_prof[3] += ta - tr; note_nodes(); }
        if (!ggml_gallocr_alloc_graph(g_alloc, gf)) { std::fprintf(stderr, "graph allocation failed (VRAM)\n"); return false; }
        const size_t bs = ggml_gallocr_get_buffer_size(g_alloc, 0);
        if (bs > g_alloc_peak) {
            g_alloc_peak = bs;
            std::fprintf(stderr, "[alloc] compute buffer grew to %.2f GiB (%d nodes)\n", bs / 1073741824.0, ggml_graph_n_nodes(gf));
        }
        for (auto & h : up) if (h.first->buffer) ggml_backend_tensor_set(h.first, h.second.data(), 0, h.second.size());
        for (auto & h : upref) if (h.first->buffer) ggml_backend_tensor_set(h.first, h.second, 0, ggml_nbytes(h.first));
        if (loss_or_null) ggml_graph_reset(gf);
        const double tc = g_profon ? now_s() : 0;
        const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
        if (g_profon) { ggml_backend_synchronize(be); const double te = now_s(); g_prof[6] += tc - ta; g_prof[7] += te - tc; }
        return ok;
    }
};
static std::vector<float> get(ggml_tensor * t) {
    std::vector<float> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    return v;
}

// ---- the model on the GPU --------------------------------------------------------------------------------------
struct GpuModel {
    Q4File q;                                  // kv/meta + host reads
    ggml_context * wctx = nullptr, * vctx = nullptr, * sctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr, sbuf = nullptr;
    struct Exp { void * gate = nullptr, * up = nullptr, * down = nullptr; int tg = 0, tu = 0, td = 0; int64_t n = 0, nd = 0;
                 const uint8_t * hg = nullptr, * hu = nullptr, * hd = nullptr; size_t bg = 0, bu = 0, bd = 0;
                 bool res = false; };   // res: host-staged model, but this layer's packed experts kept on the GPU (QH_RESIDENT_GB)
    bool host_exp = false;                     // QH_HOST_EXPERTS=1 (the Q8 teacher: 34 GB of experts > VRAM): experts
    void * stg = nullptr, * stu = nullptr, * std_ = nullptr;
    ggml_context * bctx = nullptr; ggml_tensor * bg = nullptr, * bu = nullptr, * bd = nullptr; ggml_backend_t bbe = nullptr;   // stay in the page cache (mmap), one layer staged per visit
    std::vector<Exp> exps;                     // packed per layer (device)
    ggml_tensor * sg = nullptr, * su = nullptr, * sd = nullptr;   // F16 scratch [D, ff, E] / [ff, D, E]
    int64_t loaded_layer = -1;
    // s10 (11 Dec): host-staged experts are copied for the NEXT layer visit on a copy stream while this layer computes
    // (double-buffered staging; QH_EXP_PREFETCH=0 = the old synchronous copy).  Direction follows the visit order
    // (forward l+1, recompute/backward l-1).
    bool exp_pf = false; void * st2[3] = { nullptr, nullptr, nullptr }; void * st1[3] = { nullptr, nullptr, nullptr };
    int64_t pf_layer[2] = { -1, -1 }; int pf_set_of_loaded = 0; cudaStream_t pf_cs = nullptr; cudaEvent_t pf_ev[2] = {};
    const uint8_t * map = nullptr;            // mmap of the GGUF (embedding + PLE rows)
    size_t map_len = 0;

    bool load(const std::string & path, ggml_backend_t be, const QfnGeom & G) {
        if (!q.open(path)) return false;
        {
            const int fd = ::open(path.c_str(), O_RDONLY);
            struct stat st;
            fstat(fd, &st);
            map_len = (size_t) st.st_size;
            map = (const uint8_t *) mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (map == MAP_FAILED) return false;
        }
        std::vector<std::string> names = { "output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight" };
        for (int64_t l = 0; l < G.NL - 1; ++l) {
            const std::string b = "blk." + std::to_string((long long) l) + ".";
            for (const char * s : { "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias",
                                    "ssm_norm.weight", "ssm_out.weight", "attn_q.weight", "attn_q_norm.weight", "attn_k.weight",
                                    "attn_k_norm.weight", "attn_v.weight", "attn_output.weight", "hc_attn_norm.weight",
                                    "hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_norm.weight",
                                    "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "ffn_gate_inp.weight",
                                    "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                    "ffn_down_shexp.weight", "ple_key.weight", "ple_value.weight", "ple_norm_key.weight",
                                    "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight" })
                if (q.meta(b + s)) names.push_back(b + s);
        }
        // dense tensors: quantized types as stored, F16/BF16 -> F32 (elementwise ops want F32)
        ggml_init_params ip = { names.size() * ggml_tensor_overhead() + (1u << 20), nullptr, true };
        wctx = ggml_init(ip);
        for (auto & n : names) {
            ggml_tensor * m = q.meta(n);
            // QH_DENSE_F32=1 (gate G3): every dense tensor as F32 - ggml-cuda quantizes activations to q8_1 for Q8_0
            // weights, which makes the loss piecewise constant at finite-difference step sizes
            static const bool f32all = std::getenv("QH_DENSE_F32") && atoi(std::getenv("QH_DENSE_F32"));
            const bool fl = m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_BF16 || f32all;
            ggml_tensor * t = ggml_new_tensor(wctx, fl ? GGML_TYPE_F32 : m->type, ggml_n_dims(m), m->ne);
            ggml_set_name(t, n.c_str());
            q.p.t[n] = t;
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
        if (!wbuf) return false;
        std::vector<uint8_t> stage;
        for (auto & n : names) {
            ggml_tensor * m = q.meta(n), * t = q.p.t[n];
            if (t->type == m->type) {
                stage.resize(ggml_nbytes(m));
                if (fseeko(q.f, (off_t) q.off(n), SEEK_SET) != 0 || std::fread(stage.data(), 1, stage.size(), q.f) != stage.size()) return false;
                ggml_backend_tensor_set(t, stage.data(), 0, stage.size());
            } else {
                const std::vector<float> v = q.all_f32(n);
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
            }
        }
        // merged -> split VIEWS (row ranges; Q8_0 rows are whole blocks so the views are exact)
        ggml_init_params vp = { (size_t) (G.NL * 8 + 8) * ggml_tensor_overhead(), nullptr, true };
        vctx = ggml_init(vp);
        auto split = [&](const std::string & src, const std::vector<std::pair<std::string, int64_t>> & parts) {
            ggml_tensor * s = q.p.t[src];
            int64_t r0 = 0;
            for (auto & [n, nr] : parts) {
                ggml_tensor * v = ggml_view_2d(vctx, s, s->ne[0], nr, s->nb[1], (size_t) r0 * s->nb[1]);
                ggml_backend_view_init(v);
                ggml_set_name(v, n.c_str());
                q.p.t[n] = v;
                r0 += nr;
            }
        };
        for (int64_t l = 0; l < G.NL - 1; ++l) {
            const std::string b = "blk." + std::to_string((long long) l) + ".";
            if (q.p.has(b + "attn_qkv_gate.weight")) {
                const int64_t n = q.p.t[b + "attn_qkv_gate.weight"]->ne[1];
                split(b + "attn_qkv_gate.weight", { { b + "attn_qkv.weight", n * 2 / 3 }, { b + "attn_gate.weight", n / 3 } });
            }
            if (q.p.has(b + "ssm_beta_alpha.weight")) {
                const int64_t n = q.p.t[b + "ssm_beta_alpha.weight"]->ne[1];
                split(b + "ssm_beta_alpha.weight", { { b + "ssm_beta.weight", n / 2 }, { b + "ssm_alpha.weight", n / 2 } });
            }
            for (const char * h : { "hc_attn", "hc_ffn" }) {
                const std::string src = b + h + "_down_inject.weight";
                const int64_t n = q.p.t[src]->ne[1];
                split(src, { { b + h + "_down.weight", n - 4 }, { b + h + "_inject.weight", 4 } });
            }
        }
        // experts: packed bytes on the device, one F16 scratch set
        exps.resize((size_t) (G.NL - 1));
        size_t ebytes = 0;
        for (int64_t l = 0; l < G.NL - 1; ++l) {
            const std::string b = "blk." + std::to_string((long long) l) + ".";
            Exp & e = exps[(size_t) l];
            auto up_one = [&](const std::string & n, void ** dst, int * ty) {
                ggml_tensor * m = q.meta(n);
                *ty = (int) m->type;
                if (host_exp) {
                    const uint8_t * h = map + q.off(n);
                    const size_t nb = ggml_nbytes(m);
                    if (dst == &e.gate) { e.hg = h; e.bg = nb; } else if (dst == &e.up) { e.hu = h; e.bu = nb; } else { e.hd = h; e.bd = nb; }
                    ebytes += nb;
                    return true;
                }
                stage.resize(ggml_nbytes(m));
                if (fseeko(q.f, (off_t) q.off(n), SEEK_SET) != 0 || std::fread(stage.data(), 1, stage.size(), q.f) != stage.size()) return false;
                if (cudaMalloc(dst, stage.size()) != cudaSuccess) return false;
                cudaMemcpy(*dst, stage.data(), stage.size(), cudaMemcpyHostToDevice);
                ebytes += stage.size();
                return true;
            };
            if (!up_one(b + "ffn_gate_exps.weight", &e.gate, &e.tg) || !up_one(b + "ffn_up_exps.weight", &e.up, &e.tu) ||
                !up_one(b + "ffn_down_exps.weight", &e.down, &e.td)) { std::fprintf(stderr, "expert upload failed (VRAM?)\n"); return false; }
            e.n = ggml_nelements(q.meta(b + "ffn_gate_exps.weight"));
            e.nd = ggml_nelements(q.meta(b + "ffn_down_exps.weight"));
        }
        ggml_tensor * mg = q.meta("blk.0.ffn_gate_exps.weight"), * md = q.meta("blk.0.ffn_down_exps.weight");
        // QH_PIN_EXPERTS=1: copy the host experts once into pinned RAM (no page-cache eviction, no disk after load,
        // full-speed H2D copies).  Needs ~32 GiB of free RAM for Qwen4 Q8.
        if (host_exp && std::getenv("QH_PIN_EXPERTS") && atoi(std::getenv("QH_PIN_EXPERTS"))) {
            uint8_t * pin = nullptr;
            if (cudaHostAlloc((void **) &pin, ebytes, cudaHostAllocDefault) != cudaSuccess) {
                std::fprintf(stderr, "cudaHostAlloc %.2f GiB failed (free RAM?)\n", ebytes / 1073741824.0); return false;
            }
            const auto tp = std::chrono::steady_clock::now();
            size_t o = 0;
            for (int64_t l = 0; l < G.NL - 1; ++l) {
                const std::string b = "blk." + std::to_string((long long) l) + ".";
                Exp & e = exps[(size_t) l];
                for (auto [n, hp, nb] : { std::make_tuple(b + "ffn_gate_exps.weight", &e.hg, e.bg),
                                          std::make_tuple(b + "ffn_up_exps.weight", &e.hu, e.bu),
                                          std::make_tuple(b + "ffn_down_exps.weight", &e.hd, e.bd) }) {
                    if (fseeko(q.f, (off_t) q.off(n), SEEK_SET) != 0 || std::fread(pin + o, 1, nb, q.f) != nb) {
                        std::fprintf(stderr, "read %s failed\n", n.c_str()); return false;
                    }
                    *hp = pin + o;
                    o += nb;
                }
            }
            std::printf("[model] experts pinned in RAM: %.2f GiB in %.0f s\n", ebytes / 1073741824.0,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count());
        }
        if (host_exp) {
            size_t mx = 0;
            for (auto & e : exps) mx = std::max({ mx, e.bg, e.bu, e.bd });
            if (cudaMalloc(&stg, mx) != cudaSuccess || cudaMalloc(&stu, mx) != cudaSuccess || cudaMalloc(&std_, mx) != cudaSuccess) {
                std::fprintf(stderr, "expert staging alloc failed\n"); return false;
            }
            exp_pf = !std::getenv("QH_EXP_PREFETCH") || atoi(std::getenv("QH_EXP_PREFETCH"));
            if (exp_pf && (cudaMalloc(&st2[0], mx) != cudaSuccess || cudaMalloc(&st2[1], mx) != cudaSuccess || cudaMalloc(&st2[2], mx) != cudaSuccess ||
                           cudaStreamCreateWithFlags(&pf_cs, cudaStreamNonBlocking) != cudaSuccess ||
                           cudaEventCreateWithFlags(&pf_ev[0], cudaEventDisableTiming) != cudaSuccess ||
                           cudaEventCreateWithFlags(&pf_ev[1], cudaEventDisableTiming) != cudaSuccess)) {
                std::fprintf(stderr, "[model] expert prefetch: no VRAM for a 2nd staging set - synchronous staging\n");
                exp_pf = false;
            }
            st1[0] = stg; st1[1] = stu; st1[2] = std_;
            // QH_RESIDENT_GB=<GiB>: keep the packed experts of the first layers on the GPU (no per-visit copy at all), as many
            // as fit in the budget while leaving QH_RESIDENT_KEEP_GB (default 8) free for activations + compute buffers.
            if (const char * rg = std::getenv("QH_RESIDENT_GB")) {
                const double keep = std::getenv("QH_RESIDENT_KEEP_GB") ? atof(std::getenv("QH_RESIDENT_KEEP_GB")) : 8.0;
                size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
                double budget = std::min(atof(rg), fr / 1073741824.0 - keep);
                int nres = 0; double used = 0;
                for (auto & e : exps) {
                    const double need = (e.bg + e.bu + e.bd) / 1073741824.0;
                    if (used + need > budget) break;
                    if (cudaMalloc(&e.gate, e.bg) != cudaSuccess || cudaMalloc(&e.up, e.bu) != cudaSuccess || cudaMalloc(&e.down, e.bd) != cudaSuccess) {
                        cudaFree(e.gate); cudaFree(e.up); cudaFree(e.down); e.gate = e.up = e.down = nullptr; break;
                    }
                    cudaMemcpy(e.gate, e.hg, e.bg, cudaMemcpyHostToDevice);
                    cudaMemcpy(e.up, e.hu, e.bu, cudaMemcpyHostToDevice);
                    cudaMemcpy(e.down, e.hd, e.bd, cudaMemcpyHostToDevice);
                    e.res = true; used += need; ++nres;
                }
                std::printf("[model] resident experts: %d of %zu layers on the GPU (%.2f GiB, budget %.2f, keep %.1f GiB free)\n",
                            nres, exps.size(), used, budget, keep);
            }
            if (exp_pf) std::printf("[model] expert prefetch ON: 2 x %.2f GiB staging, next layer copied during compute\n", 3.0 * mx / 1073741824.0);
        }
        ggml_init_params sp = { 4 * ggml_tensor_overhead(), nullptr, true };
        sctx = ggml_init(sp);
        sg = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, mg->ne[0], mg->ne[1], mg->ne[2]);
        su = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, mg->ne[0], mg->ne[1], mg->ne[2]);
        sd = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, md->ne[0], md->ne[1], md->ne[2]);
        sbuf = ggml_backend_alloc_ctx_tensors(sctx, be);
        if (!sbuf) return false;
        // BF16 experts (the BF16 teacher, 11 Dec): iq_dequant has no BF16 -> stage into BF16 ggml tensors and ggml_cpy them
        // into the F16 scratch (one tiny graph per layer visit)
        if (exps[0].tg == GGML_TYPE_BF16) {
            if (!host_exp) { std::fprintf(stderr, "BF16 experts need host staging (QH_HOST_EXPERTS=1 / teacher)\n"); return false; }
            ggml_init_params bp = { 4 * ggml_tensor_overhead(), nullptr, true };
            bctx = ggml_init(bp);
            bg = ggml_new_tensor_3d(bctx, GGML_TYPE_BF16, mg->ne[0], mg->ne[1], mg->ne[2]);
            bu = ggml_new_tensor_3d(bctx, GGML_TYPE_BF16, mg->ne[0], mg->ne[1], mg->ne[2]);
            bd = ggml_new_tensor_3d(bctx, GGML_TYPE_BF16, md->ne[0], md->ne[1], md->ne[2]);
            if (!ggml_backend_alloc_ctx_tensors(bctx, be)) { std::fprintf(stderr, "BF16 staging: VRAM\n"); return false; }
            cudaFree(stg); cudaFree(stu); cudaFree(std_);
            stg = bg->data; stu = bu->data; std_ = bd->data;
            exp_pf = false;
            bbe = be;
        }
        std::printf("[model] dense %.2f GiB + experts packed %.2f GiB (%s) + F16 scratch %.2f GiB on the GPU\n",
                    ggml_backend_buffer_get_size(wbuf) / 1073741824.0, ebytes / 1073741824.0,
                    host_exp ? "HOST page cache, staged per layer" : "GPU", ggml_backend_buffer_get_size(sbuf) / 1073741824.0);
        return true;
    }
    // the layer's experts into the scratch (and the qfn names pointed at it)
    void experts(int64_t l) {
        const std::string b = "blk." + std::to_string((long long) l) + ".";
        q.p.t[b + "ffn_gate_exps.weight"] = sg;
        q.p.t[b + "ffn_up_exps.weight"] = su;
        q.p.t[b + "ffn_down_exps.weight"] = sd;
        if (loaded_layer == l) return;
        struct PE { double t; ~PE() { if (g_profon) g_prof[4] += now_s() - t; } } pe{ g_profon ? now_s() : 0 };
        const Exp & e = exps[(size_t) l];
        cudaDeviceSynchronize();
        const void * pg = e.gate, * pu = e.up, * pd = e.down;
        int set_used = -1;
        if (host_exp && e.res && e.tg != GGML_TYPE_BF16) {   // (BF16 stages through bg/bu/bd: no resident path)
            pg = e.gate; pu = e.up; pd = e.down;
        } else if (host_exp && exp_pf) {
            for (int k = 0; k < 2; ++k) if (pf_layer[k] == l) set_used = k;
            if (set_used >= 0) {
                cudaEventSynchronize(pf_ev[set_used]);
            } else {                                   // not prefetched (first visit / turnaround): copy now, into set 0
                set_used = 0;
                void ** d = set_used ? st2 : st1;
                cudaMemcpy(d[0], e.hg, e.bg, cudaMemcpyHostToDevice);
                cudaMemcpy(d[1], e.hu, e.bu, cudaMemcpyHostToDevice);
                cudaMemcpy(d[2], e.hd, e.bd, cudaMemcpyHostToDevice);
                pf_layer[0] = l;
            }
            void ** d = set_used ? st2 : st1;
            pg = d[0]; pu = d[1]; pd = d[2];
        } else if (host_exp) {
            cudaMemcpy(stg, e.hg, e.bg, cudaMemcpyHostToDevice);
            cudaMemcpy(stu, e.hu, e.bu, cudaMemcpyHostToDevice);
            cudaMemcpy(std_, e.hd, e.bd, cudaMemcpyHostToDevice);
            pg = stg; pu = stu; pd = std_;
        }
        if (e.tg == GGML_TYPE_BF16) {
            ggml_init_params cp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * cc = ggml_init(cp);
            ggml_cgraph * cg = ggml_new_graph(cc);
            ggml_build_forward_expand(cg, ggml_cpy(cc, bg, sg));
            ggml_build_forward_expand(cg, ggml_cpy(cc, bu, su));
            ggml_build_forward_expand(cg, ggml_cpy(cc, bd, sd));
            ggml_backend_graph_compute(bbe, cg);
            ggml_backend_synchronize(bbe);
            ggml_free(cc);
        } else {
        strata::kernels::iq_dequant_f16(e.tg, pg, e.n, (uint16_t *) sg->data, nullptr);
        strata::kernels::iq_dequant_f16(e.tu, pu, e.n, (uint16_t *) su->data, nullptr);
        strata::kernels::iq_dequant_f16(e.td, pd, e.nd, (uint16_t *) sd->data, nullptr);
        }
        cudaDeviceSynchronize();
        const int64_t prev = loaded_layer;
        loaded_layer = l;
        if (host_exp && exp_pf && set_used < 0 && e.res) {   // resident visit: both staging sets are free, prefetch into set 0
            const int64_t nl = (int64_t) exps.size();
            const int64_t nx = (prev < 0 || l > prev) ? (l + 1 < nl ? l + 1 : l - 1) : (l > 0 ? l - 1 : l + 1);
            if (nx >= 0 && nx < nl && nx != l && !exps[(size_t) nx].res && pf_layer[0] != nx && pf_layer[1] != nx) {
                const Exp & x = exps[(size_t) nx];
                cudaMemcpyAsync(st1[0], x.hg, x.bg, cudaMemcpyHostToDevice, pf_cs);
                cudaMemcpyAsync(st1[1], x.hu, x.bu, cudaMemcpyHostToDevice, pf_cs);
                cudaMemcpyAsync(st1[2], x.hd, x.bd, cudaMemcpyHostToDevice, pf_cs);
                cudaEventRecord(pf_ev[0], pf_cs);
                pf_layer[0] = nx; pf_layer[1] = -1;
            }
        }
        if (host_exp && exp_pf && set_used >= 0) {     // the other set is free now: copy the predicted next layer into it
            const int64_t nl = (int64_t) exps.size();
            const int64_t nx = (prev < 0 || l > prev) ? (l + 1 < nl ? l + 1 : l - 1) : (l > 0 ? l - 1 : l + 1);
            const int k = 1 - set_used;
            if (nx >= 0 && nx < nl && nx != l && !exps[(size_t) nx].res) {
                const Exp & x = exps[(size_t) nx];
                void ** d = k ? st2 : st1;
                cudaMemcpyAsync(d[0], x.hg, x.bg, cudaMemcpyHostToDevice, pf_cs);
                cudaMemcpyAsync(d[1], x.hu, x.bu, cudaMemcpyHostToDevice, pf_cs);
                cudaMemcpyAsync(d[2], x.hd, x.bd, cudaMemcpyHostToDevice, pf_cs);
                cudaEventRecord(pf_ev[k], pf_cs);
                pf_layer[k] = nx;
            } else pf_layer[k] = -1;
            pf_layer[set_used] = l;
        }
    }
    // rows of a host tensor via the mmap, dequantized
    // host tensors held in RAM (QH_EMB_RAM): PLE n-gram rows are random 136-B reads into a 21.7 GB table - on the
    // SATA-hosted GGUF that is 4 KB per read (30x amplification, measured ~2.8 s per 2048-token window).
    std::map<std::string, std::vector<uint8_t>> ram;
    bool lock_ram(const std::string & n) {
        ggml_tensor * m = q.meta(n);
        if (!m) return false;
        auto it = ram.find(n);
        if (it != ram.end()) return true;
        const size_t nb = (size_t) ggml_nbytes(m);
        std::vector<uint8_t> & v = ram[n];
        v.resize(nb);
        const bool ok = q.f && fseeko(q.f, (off_t) q.off(n), SEEK_SET) == 0 && std::fread(v.data(), 1, nb, q.f) == nb;
        if (!ok) { ram.erase(n); return false; }
        std::printf("[ram] %s locked in RAM: %.2f GiB\n", n.c_str(), nb / 1073741824.0);
        return true;
    }
    void rows(const std::string & n, const std::vector<int64_t> & ids, std::vector<float> & out) const {
        ggml_tensor * m = q.meta(n);
        const size_t rb = ggml_row_size(m->type, m->ne[0]);
        const auto * tr = ggml_get_type_traits(m->type);
        out.resize(ids.size() * (size_t) m->ne[0]);
        const auto it = ram.find(n);
        const uint8_t * base = it != ram.end() ? it->second.data() : map + q.off(n);
        for (size_t i = 0; i < ids.size(); ++i) tr->to_float(base + rb * (size_t) ids[i], &out[i * (size_t) m->ne[0]], m->ne[0]);
    }
};

// ---- adapters -------------------------------------------------------------------------------------------------
struct Ad {
    std::string name;
    int64_t layer, n_in, n_out;
    int tid;
    ggml_tensor * A = nullptr, * B = nullptr;
    std::vector<float> a, b, ma, va, mb, vb, ga, gb;
};

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <model.gguf> <targets-dir> <run-dir> [steps]\n", argv[0]); return 2; }
    const std::string tdir = std::string(argv[2]) + "/", rdir = argv[3];
    const int steps = argc > 4 ? atoi(argv[4]) : 600;
    const float lr0 = (float) atof(env("QH_LR", "1e-4"));
    const int64_t rank = atoll(env("QH_RANK", "16"));
    const float alpha = (float) atof(env("QH_ALPHA", "32"));
    const int warmup = atoi(env("QH_WARMUP", "20")), eval_every = atoi(env("QH_EVAL_EVERY", "25"));
    const int eval_n = atoi(env("QH_EVAL_N", "8")), save_every = atoi(env("QH_SAVE_EVERY", "100"));
    const float clip = (float) atof(env("QH_CLIP", "1.0"));
    const int64_t CL = 256;
    const float ls = alpha / (float) rank;
    mkdir(rdir.c_str(), 0755);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { std::fprintf(stderr, "no CUDA\n"); return 1; }
    GpuModel M;
    const char * teach = std::getenv("QH_TEACH");          // teacher mode: argv[2] = tokens (.npy uint32/int32 1-D), argv[3] = out dir
    M.host_exp = teach || (std::getenv("QH_HOST_EXPERTS") && atoi(std::getenv("QH_HOST_EXPERTS")));
    Q4File probe;
    if (!probe.open(argv[1])) return 1;
    const QfnGeom G = qfn_geom(probe.p);
    const int64_t NL = G.NL - 1, row = G.hc * G.D;
    auto t0 = std::chrono::steady_clock::now();
    if (!M.load(argv[1], be, G)) { std::fprintf(stderr, "model load failed\n"); return 1; }
    std::printf("[train] model on the GPU in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    Qwen4Ple PLE;
    PLE.read(M.q.p);
    int64_t ple_layer = -1;
    for (int64_t l = 0; l < NL; ++l) if (M.q.p.has("blk." + std::to_string((long long) l) + ".ple_key.weight")) ple_layer = l;

    // ---- data
    int64_t N = 0, TT = 0;
    if (teach) {
        TT = atoll(env("QH_T", "2048"));
    } else {
        FILE * f = std::fopen((tdir + "meta.txt").c_str(), "r");
        if (!f || std::fscanf(f, "%lld %lld", (long long *) &N, (long long *) &TT) != 2) { std::fprintf(stderr, "bad %smeta.txt\n", tdir.c_str()); return 1; }
        std::fclose(f);
    }
    auto mapf = [&](const std::string & n, size_t & len) -> const uint8_t * {
        const int fd = ::open((tdir + n).c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "cannot open %s\n", n.c_str()); std::exit(1); }
        struct stat st; fstat(fd, &st); len = (size_t) st.st_size;
        auto * p = (const uint8_t *) mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        return p;
    };
    size_t l1 = 0, l2 = 0, l3 = 0;
    const int32_t * IDS = teach ? nullptr : (const int32_t *) mapf("ids.i32", l1);
    const int32_t * TID = teach ? nullptr : (const int32_t *) mapf("tid.i32", l2);
    const uint16_t * TLP = teach ? nullptr : (const uint16_t *) mapf("tlp.f16", l3);
    const int64_t T = std::min<int64_t>(TT, atoll(env("QH_T", "100000")));
    const int64_t n_train = N - eval_n;
    std::printf("[train] %lld windows x %lld tokens (using %lld), %lld train / %d held out\n", (long long) N, (long long) TT,
                (long long) T, (long long) n_train, eval_n);

    // ---- QH_FROZEN_LST=<lst1>: a frozen LoRA stack (e.g. Sparkle+Unbound) added to every matching projection, teacher and
    // student alike, no gradients.  LST1 ids: 0 attn_qkv 1 attn_gate 2 ssm_out 3 attn_q 4 attn_k 5 attn_v 6 attn_output
    // 7 ffn_gate_shexp 8 ffn_up_shexp 9 ffn_down_shexp 10 ffn_gate_inp (the engine's order); B carries the scale.
    if (const char * fl = std::getenv("QH_FROZEN_LST")) {
        static const char * tname[11] = { "attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
                                          "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp" };
        FILE * f = std::fopen(fl, "rb");
        char mg[4]; int32_t n = 0;
        if (!f || std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "LST1", 4) != 0 || std::fread(&n, 4, 1, f) != 1) {
            std::fprintf(stderr, "QH_FROZEN_LST: cannot read %s\n", fl); return 1;
        }
        struct E { ggml_tensor * W; std::vector<float> a, b; int64_t in, out, r; };
        std::vector<E> es;
        size_t bytes = 0;
        for (int i = 0; i < n; ++i) {
            int32_t h[5];
            if (std::fread(h, 4, 5, f) != 5 || h[1] < 0 || h[1] > 10) { std::fprintf(stderr, "QH_FROZEN_LST: bad entry %d\n", i); return 1; }
            E e; e.in = h[2]; e.out = h[3]; e.r = h[4];
            e.a.resize((size_t) (e.in * e.r)); e.b.resize((size_t) (e.r * e.out));
            if (std::fread(e.a.data(), 4, e.a.size(), f) != e.a.size() || std::fread(e.b.data(), 4, e.b.size(), f) != e.b.size()) {
                std::fprintf(stderr, "QH_FROZEN_LST: truncated\n"); return 1;
            }
            const std::string nm = "blk." + std::to_string(h[0]) + "." + tname[h[1]] + ".weight";
            if (!M.q.p.has(nm)) { std::fprintf(stderr, "QH_FROZEN_LST: %s not in the model\n", nm.c_str()); return 1; }
            e.W = M.q.p.get(nm);
            if (e.W->ne[0] != e.in || e.W->ne[1] != e.out) {
                std::fprintf(stderr, "QH_FROZEN_LST: %s shape [%lld,%lld] vs LST [%lld,%lld]\n", nm.c_str(), (long long) e.W->ne[0],
                             (long long) e.W->ne[1], (long long) e.in, (long long) e.out); return 1;
            }
            bytes += (e.a.size() + e.b.size()) * 4;
            es.push_back(std::move(e));
        }
        std::fclose(f);
        ggml_init_params fp = { es.size() * 2 * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context * fctx = ggml_init(fp);
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> ab;
        for (auto & e : es) ab.emplace_back(ggml_new_tensor_2d(fctx, GGML_TYPE_F32, e.in, e.r), ggml_new_tensor_2d(fctx, GGML_TYPE_F32, e.r, e.out));
        if (!ggml_backend_alloc_ctx_tensors(fctx, be)) { std::fprintf(stderr, "QH_FROZEN_LST: VRAM\n"); return 1; }
        for (size_t i = 0; i < es.size(); ++i) {
            ggml_backend_tensor_set(ab[i].first, es[i].a.data(), 0, es[i].a.size() * 4);
            ggml_backend_tensor_set(ab[i].second, es[i].b.data(), 0, es[i].b.size() * 4);
            g_frozen()[es[i].W] = FrozenLora{ ab[i].first, ab[i].second };
        }
        std::printf("[frozen] %zu LoRA deltas from %s (%.1f MiB on the GPU), no gradients\n", es.size(), fl, bytes / 1048576.0);
    }

    // ---- adapters
    std::set<int> want_t;
    {
        const std::string ts = teach ? "" : env("QH_TARGETS", "0-10");
        int a = -1, b = -1;
        if (ts.empty()) {}
        else if (std::sscanf(ts.c_str(), "%d-%d", &a, &b) == 2) for (int i = a; i <= b; ++i) want_t.insert(i);
        else for (const char * s = ts.c_str(); *s;) { want_t.insert((int) strtol(s, (char **) &s, 10)); if (*s == ',') ++s; else break; }
    }
    std::vector<Ad> ads;
    std::mt19937 rng((unsigned) atoi(env("QH_SEED", "1")));
    for (int64_t l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string((long long) l) + ".";
        std::vector<std::pair<std::string, int>> tg;
        if (G.is_qsa(l)) tg = { { "attn_q.weight", 3 }, { "attn_k.weight", 4 }, { "attn_v.weight", 5 }, { "attn_output.weight", 6 } };
        else tg = { { "attn_qkv.weight", 0 }, { "attn_gate.weight", 1 }, { "ssm_out.weight", 2 } };
        for (auto x : std::vector<std::pair<std::string, int>>{ { "ffn_gate_shexp.weight", 7 }, { "ffn_up_shexp.weight", 8 },
                                                                 { "ffn_down_shexp.weight", 9 }, { "ffn_gate_inp.weight", 10 } })
            tg.push_back(x);
        for (auto & [t, id] : tg) {
            if (!want_t.count(id)) continue;
            Ad a;
            a.name = b + t; a.layer = l; a.tid = id;
            ggml_tensor * W = M.q.p.get(a.name);
            a.n_in = W->ne[0]; a.n_out = W->ne[1];
            std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) a.n_in));
            a.a.resize((size_t) (a.n_in * rank));
            for (auto & x : a.a) x = nd(rng);
            a.b.assign((size_t) (rank * a.n_out), 0.0f);
            a.ma.assign(a.a.size(), 0); a.va.assign(a.a.size(), 0); a.mb.assign(a.b.size(), 0); a.vb.assign(a.b.size(), 0);
            ads.push_back(std::move(a));
        }
    }
    // QH_INIT_LST=<lst1>: warm-start the adapters from an earlier export (targets must match QH_TARGETS/rank).
    // Sections of a long run then continue training instead of restarting from zero.
    if (const char * il = std::getenv("QH_INIT_LST")) {
        FILE * f = std::fopen(il, "rb");
        if (!f) { std::fprintf(stderr, "QH_INIT_LST: cannot open %s\n", il); return 1; }
        char mg[4]; int32_t n = 0;
        if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "LST1", 4) != 0 || std::fread(&n, 4, 1, f) != 1) {
            std::fprintf(stderr, "QH_INIT_LST: not LST1\n"); return 1;
        }
        int loaded = 0, skipped = 0;
        for (int i = 0; i < n; ++i) {
            int32_t h[5];
            if (std::fread(h, 4, 5, f) != 5) { std::fprintf(stderr, "QH_INIT_LST: truncated\n"); return 1; }
            const int64_t a_in = h[2], a_out = h[3], a_r = h[4];
            std::vector<float> av((size_t) (a_in * a_r)), bv((size_t) (a_r * a_out));
            if (std::fread(av.data(), 4, av.size(), f) != av.size() || std::fread(bv.data(), 4, bv.size(), f) != bv.size()) {
                std::fprintf(stderr, "QH_INIT_LST: truncated payload\n"); return 1;
            }
            Ad * t = nullptr;
            for (auto & a : ads) if (a.layer == h[0] && a.tid == h[1]) { t = &a; break; }
            if (!t || t->n_in != a_in || t->n_out != a_out || (int64_t) rank != a_r) { ++skipped; continue; }   // layout mismatch
            t->a = std::move(av);
            // export folded the scale into B; un-fold it so the trainer's own export stays consistent
            t->b = std::move(bv);
            for (auto & v : t->b) v /= ls;
            ++loaded;
        }
        std::fclose(f);
        std::printf("[train] warm start from %s: %d adapters loaded, %d skipped (of %d)\n", il, loaded, skipped, n);
    }
    ggml_init_params lip = { ads.size() * 2 * ggml_tensor_overhead() + 4096, nullptr, true };
    ggml_context * lctx = ggml_init(lip);
    for (auto & a : ads) {
        a.A = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, a.n_in, rank);
        a.B = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, rank, a.n_out);
    }
    ggml_backend_buffer_t lbuf = ggml_backend_alloc_ctx_tensors(lctx, be);
    (void) lbuf;
    auto upload = [&]() { for (auto & a : ads) { ggml_backend_tensor_set(a.A, a.a.data(), 0, a.a.size() * 4);
                                                 ggml_backend_tensor_set(a.B, a.b.data(), 0, a.b.size() * 4); } };
    upload();
    size_t n_par = 0;
    for (auto & a : ads) n_par += a.a.size() + a.b.size();
    std::printf("[train] %zu adapters (targets %s), rank %lld alpha %.0f, %.1f M params\n", ads.size(), env("QH_TARGETS", "0-10"),
                (long long) rank, alpha, n_par / 1e6);

    // adapters of layer l by target id
    auto lora_of = [&](int64_t l, int tid) -> const Ad * {
        for (auto & a : ads) if (a.layer == l && a.tid == tid) return &a;
        return nullptr;
    };
    auto wire = [&](TopLayer & L) {
        if (const Ad * a = lora_of(L.l, 0)) { L.gdn.lora_a_qkv = a->A; L.gdn.lora_b_qkv = a->B; }
        if (const Ad * a = lora_of(L.l, 1)) { L.gdn.lora_a_gate = a->A; L.gdn.lora_b_gate = a->B; }
        if (const Ad * a = lora_of(L.l, 2)) { L.gdn.lora_a_out = a->A; L.gdn.lora_b_out = a->B; }
        if (const Ad * a = lora_of(L.l, 3)) L.qsa_lora.q = { a->A, a->B };
        if (const Ad * a = lora_of(L.l, 4)) L.qsa_lora.k = { a->A, a->B };
        if (const Ad * a = lora_of(L.l, 5)) L.qsa_lora.v = { a->A, a->B };
        if (const Ad * a = lora_of(L.l, 6)) L.qsa_lora.o = { a->A, a->B };
        L.gdn.lora_alpha = alpha;
        L.gdn.lora_rank = rank;
    };
    auto lo = [&](int64_t l, int tid) -> Lora { const Ad * a = lora_of(l, tid); return a ? Lora{ a->A, a->B } : Lora{}; };
    // routed MoE (router LoRA) + gated shared expert (gate/up/down LoRAs): qfn_ffn with adapters
    static const bool old_moe = std::getenv("QH_MOE_LOOP") != nullptr;   // the per-expert graph + host routing (reference)
    // ix == nullptr: route in the graph (top-K of the router logits incl. the router LoRA); *ids_out = the selection
    auto ffn = [&](ggml_context * c, ggml_tensor * x, int64_t l, const MoeIndex * ix, ggml_tensor ** ids_out) {
        const std::string b = "blk." + std::to_string((long long) l) + ".";
        Lora lr = lo(l, 10), lg = lo(l, 7), lu = lo(l, 8), ldn = lo(l, 9);
        ggml_tensor * logits = lin(c, M.q.p.get(b + "ffn_gate_inp.weight"), x, &lr, ls);
        ggml_tensor * sel = ix ? ix->ids : ggml_top_k(c, logits, (int) G.K);
        if (ids_out) *ids_out = sel;
        ggml_tensor * moe = old_moe
            ? moe_ffn(c, x, M.q.p.get(b + "ffn_gate_inp.weight"), M.q.p.get(b + "ffn_up_exps.weight"),
                      M.q.p.get(b + "ffn_gate_exps.weight"), M.q.p.get(b + "ffn_down_exps.weight"), *ix, true, 0.0f, logits)
            : moe_ffn_mmid(c, x, M.q.p.get(b + "ffn_gate_inp.weight"), M.q.p.get(b + "ffn_up_exps.weight"),
                           M.q.p.get(b + "ffn_gate_exps.weight"), M.q.p.get(b + "ffn_down_exps.weight"), sel, true, 0.0f, logits);
        ggml_tensor * sh = lin(c, M.q.p.get(b + "ffn_down_shexp.weight"),
                               ggml_mul(c, ggml_silu(c, lin(c, M.q.p.get(b + "ffn_gate_shexp.weight"), x, &lg, ls)),
                                        lin(c, M.q.p.get(b + "ffn_up_shexp.weight"), x, &lu, ls)), &ldn, ls);
        ggml_tensor * gin = M.q.p.get(b + "ffn_gate_inp_shexp.weight");
        ggml_tensor * sgt = ggml_sigmoid(c, ggml_mul_mat(c, ggml_reshape_2d(c, gin, gin->ne[0], 1), x));
        sh = ggml_mul(c, sh, ggml_repeat_4d(c, sgt, sh->ne[0], sh->ne[1], 1, 1));
        return moe ? ggml_add(c, moe, sh) : sh;
    };
    std::vector<float> idv((size_t) (kGdnChunk * kGdnChunk), 0.0f);
    for (int i = 0; i < kGdnChunk; ++i) idv[(size_t) (i * kGdnChunk + i)] = 1.0f;
    std::vector<float> causal((size_t) (T * T), 0.0f);
    for (int64_t i = 0; i < T; ++i) for (int64_t j = i + 1; j < T; ++j) causal[(size_t) (i * T + j)] = -INFINITY;
    std::vector<int32_t> posv((size_t) T);
    for (int64_t i = 0; i < T; ++i) posv[(size_t) i] = (int32_t) i;
    auto moe_index = [&](GB & g, const std::vector<int32_t> & ids, int64_t n) {
        std::vector<std::vector<int32_t>> tok_of, pair_of;
        moe_expert_lists(ids, G.K, n, G.E, tok_of, pair_of);
        MoeIndex ix;
        std::vector<int32_t> ws((size_t) (G.K * n)), ta, pa;
        for (int64_t t = 0; t < n; ++t) for (int64_t k = 0; k < G.K; ++k) ws[(size_t) (t * G.K + k)] = (int32_t) (t * G.E + ids[(size_t) (t * G.K + k)]);
        ix.wsel = g.i32(ws);
        {
            ix.ids = ggml_new_tensor_2d(g.c, GGML_TYPE_I32, G.K, n);
            ggml_set_input(ix.ids);
            g.up.emplace_back(ix.ids, std::vector<uint8_t>((const uint8_t *) ids.data(), (const uint8_t *) (ids.data() + G.K * n)));
        }
        ix.off.assign((size_t) G.E, 0); ix.cnt.assign((size_t) G.E, 0);
        for (int64_t e = 0; e < G.E; ++e) {
            ix.off[(size_t) e] = (int64_t) ta.size();
            ix.cnt[(size_t) e] = (int64_t) tok_of[(size_t) e].size();
            ta.insert(ta.end(), tok_of[(size_t) e].begin(), tok_of[(size_t) e].end());
            pa.insert(pa.end(), pair_of[(size_t) e].begin(), pair_of[(size_t) e].end());
        }
        ix.tok_all = g.i32(ta); ix.pair_all = g.i32(pa);
        ix.tok.assign((size_t) G.E, nullptr); ix.pair.assign((size_t) G.E, nullptr);
        return ix;
    };
    auto route = [&](const std::vector<float> & lte, int64_t n) {
        std::vector<float> lt((size_t) (G.E * n));
        for (int64_t t = 0; t < n; ++t) for (int64_t e = 0; e < G.E; ++e) lt[(size_t) (e * n + t)] = lte[(size_t) (t * G.E + e)];
        std::vector<int32_t> ids; std::vector<float> w;
        moe_route(lt.data(), G.E, n, G.K, ids, w);
        return ids;
    };

    // ---- one layer graph: routing pass (ids == nullptr), forward, or VJP (gout != nullptr)
    struct LayerIO { std::vector<float> out, gx; std::vector<int32_t> ids; };

    // activations stay on the GPU: X[l] = input of layer l (X[NL] = the head's input), GH = d loss / d x ping-pong,
    // SCR = staging for the host-vector wrapper (teacher, G3)
    ggml_context * actx = nullptr;
    std::vector<ggml_tensor *> X, GH, SCR;
    {
        const int64_t nx = teach ? 0 : NL + 1;
        ggml_init_params ap = { (size_t) (nx + 5) * ggml_tensor_overhead(), nullptr, true };
        actx = ggml_init(ap);
        for (int64_t i = 0; i < nx; ++i) X.push_back(ggml_new_tensor_3d(actx, GGML_TYPE_F32, G.D, G.hc, T));
        for (int i = 0; i < (teach ? 0 : 2); ++i) GH.push_back(ggml_new_tensor_3d(actx, GGML_TYPE_F32, G.D, G.hc, T));
        for (int i = 0; i < 3; ++i) SCR.push_back(ggml_new_tensor_3d(actx, GGML_TYPE_F32, G.D, G.hc, T));
        ggml_backend_buffer_t ab = ggml_backend_alloc_ctx_tensors(actx, be);
        if (!ab) { std::fprintf(stderr, "activation buffers: VRAM\n"); return 1; }
        std::printf("[train] activations on the GPU: %.2f GiB\n", ggml_backend_buffer_get_size(ab) / 1073741824.0);
    }
    std::vector<float> gtmp;
    // one layer on device tensors: forward (gout == nullptr) writes y to out; VJP writes d/dx to out and the adapter
    // grads to the host (added to a.ga / a.gb).  ids_in == nullptr: routing in the graph, returned in io.ids.
    std::function<bool(int64_t, ggml_tensor *, const std::vector<float> *, const std::vector<int32_t> *, ggml_tensor *,
                       ggml_tensor *, LayerIO &)> layer_d;
    layer_d = [&](int64_t l, ggml_tensor * xd, const std::vector<float> * emb, const std::vector<int32_t> * ids_in,
                  ggml_tensor * goutd, ggml_tensor * outd, LayerIO & io) -> bool {
        struct PL { double t; int k; ~PL() { if (g_profon) g_prof[k] += now_s() - t; } } pl{ g_profon ? now_s() : 0, goutd ? 2 : 1 };
        pmark(-1);
        GB g;
        ggml_tensor * xin = xd;
        if (goutd) ggml_set_param(xin);
        ggml_tensor * xa = xin;
        if (l == ple_layer) xa = ggml_add(g.c, xin, qwen4_ple_block(g.c, xin, g.f32ref(emb->data(), G.D, T), M.q.p, l, G));
        g_causal_mask = G.is_qsa(l) ? g.f32ref(causal.data(), T, T) : nullptr;
        pmark(8);
        TopLayer L = qfn_top_layer(g.c, M.q.p, l, G, g.f32ref(idv.data(), kGdnChunk, kGdnChunk));
        wire(L);
        ggml_tensor * pos = g.i32(posv);
        ggml_tensor *m2, *inj2;
        ggml_tensor * res1 = qfn_attn_half(g.c, xa, L, M.q.p, G, pos, ls, &m2, &inj2);
        const std::string b = "blk." + std::to_string((long long) l) + ".";
        if (!ids_in && old_moe) {          // reference path: a routing graph first, host top-K
            Lora lr = lo(l, 10);
            ggml_tensor * lg = lin(g.c, M.q.p.get(b + "ffn_gate_inp.weight"), m2, &lr, ls);
            if (!g.run(be, nullptr, { lg })) { xin->flags &= ~GGML_TENSOR_FLAG_PARAM; return false; }
            std::vector<int32_t> hid = route(get(lg), T);
            xin->flags &= ~GGML_TENSOR_FLAG_PARAM;
            const bool ok = layer_d(l, xd, emb, &hid, goutd, outd, io);
            io.ids = hid;
            return ok;
        }
        pmark(9);
        M.experts(l);
        MoeIndex ix;
        if (ids_in) ix = moe_index(g, *ids_in, T);
        pmark(10);
        ggml_tensor * sel = nullptr;
        ggml_tensor * y = qfn_hc_combine(g.c, res1, ffn(g.c, m2, l, ids_in ? &ix : nullptr, &sel), inj2, G.hc);
        if (!goutd) {
            if (!g.run(be, nullptr, { y, sel })) return false;
            ggml_backend_tensor_copy(y, outd);
            if (!ids_in) {
                io.ids.resize((size_t) (G.K * T));
                ggml_backend_tensor_get(sel, io.ids.data(), 0, io.ids.size() * 4);
            }
            return true;
        }
        std::vector<ggml_tensor *> want;
        for (auto & a : ads) if (a.layer == l) { ggml_set_param(a.A); ggml_set_param(a.B); want.push_back(a.A); want.push_back(a.B); }
        want.push_back(xin);
        ggml_tensor * loss = ggml_sum(g.c, ggml_mul(g.c, y, goutd));
        pmark(11);
        const bool ok = g.run(be, loss, {}, want);
        pmark(12);
        if (ok) {
            ggml_backend_tensor_copy(ggml_graph_get_grad(g.gf, xin), outd);
            auto acc = [&](ggml_tensor * gt, std::vector<float> & dst) {
                if (!gt) return;
                const size_t n = (size_t) ggml_nelements(gt);
                gtmp.resize(n);
                ggml_backend_tensor_get(gt, gtmp.data(), 0, n * 4);
                dst.resize(n, 0.0f);
                for (size_t i = 0; i < n; ++i) dst[i] += gtmp[i];
            };
            for (auto & a : ads) if (a.layer == l) { acc(ggml_graph_get_grad(g.gf, a.A), a.ga); acc(ggml_graph_get_grad(g.gf, a.B), a.gb); }
        }
        for (auto & a : ads) if (a.layer == l) { a.A->flags &= ~GGML_TENSOR_FLAG_PARAM; a.B->flags &= ~GGML_TENSOR_FLAG_PARAM; }
        xin->flags &= ~GGML_TENSOR_FLAG_PARAM;
        pmark(13);
        return ok;
    };
    // host-vector wrapper (teacher mode, G3 per-layer): x / gout staged through SCR
    auto layer = [&](int64_t l, const std::vector<float> & x, const std::vector<float> * emb, const std::vector<int32_t> * ids_in,
                     const std::vector<float> * gout, LayerIO & io) -> bool {
        ggml_backend_tensor_set(SCR[0], x.data(), 0, ggml_nbytes(SCR[0]));
        if (gout) ggml_backend_tensor_set(SCR[1], gout->data(), 0, ggml_nbytes(SCR[1]));
        if (!layer_d(l, SCR[0], emb, ids_in, gout ? SCR[1] : nullptr, SCR[2], io)) return false;
        std::vector<float> & dst = gout ? io.gx : io.out;
        dst.resize((size_t) ggml_nelements(SCR[2]));
        ggml_backend_tensor_get(SCR[2], dst.data(), 0, dst.size() * 4);
        return true;
    };

    // ---- one window: KL forward (+ backward when training). Returns the mean KL per position.
    std::vector<std::vector<int32_t>> * fixed_rids = nullptr;   // G3: replay the base routing (top-8 is discrete)
    std::vector<std::vector<int32_t>> last_rids;
    auto window = [&](int64_t w, bool train, double & kl_out) -> bool {
        std::vector<int64_t> ids((size_t) T);
        for (int64_t t = 0; t < T; ++t) ids[(size_t) t] = IDS[(size_t) (w * TT + t)];
        std::vector<float> x((size_t) (T * row)), e;
        M.rows("token_embd.weight", ids, e);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t s = 0; s < G.hc; ++s) std::memcpy(&x[(size_t) (t * row + s * G.D)], &e[(size_t) (t * G.D)], (size_t) G.D * 4);
        std::vector<float> emb;
        if (ple_layer >= 0) M.rows("per_layer_token_embd.weight", PLE.ngram_ids(ids), emb);   // [T, 16 x 128]
        std::vector<std::vector<int32_t>> rids((size_t) NL);
        ggml_backend_tensor_set(X[0], x.data(), 0, ggml_nbytes(X[0]));
        for (int64_t l = 0; l < NL; ++l) {
            LayerIO f;
            if (!layer_d(l, X[(size_t) l], &emb, fixed_rids ? &(*fixed_rids)[(size_t) l] : nullptr, nullptr, X[(size_t) l + 1], f)) return false;
            rids[(size_t) l] = fixed_rids ? (*fixed_rids)[(size_t) l] : f.ids;
        }
        static std::vector<float> xl;
        xl.resize((size_t) (T * row));
        ggml_backend_tensor_get(X[(size_t) NL], xl.data(), 0, xl.size() * 4);
        // head: KL on positions [0, T-1) (the last row predicts past the window), chunks of CL
        const int64_t NP = T - 1;
        static std::vector<float> gh; gh.assign(train ? (size_t) (T * row) : 0, 0.0f);
        double kl = 0;
        for (int64_t c0 = 0; c0 < NP; c0 += CL) {
            const int64_t n = std::min(CL, NP - c0);
            GB g;
            ggml_tensor * xh = g.f32ref(&xl[(size_t) (c0 * row)], G.D, G.hc, n);
            if (train) ggml_set_param(xh);
            ggml_tensor * lg = qfn_head(g.c, xh, M.q.p, G);                                   // [V, n]
            ggml_tensor * lq = ggml_log(g.c, ggml_soft_max(g.c, lg));
            std::vector<int32_t> gi((size_t) (64 * n));
            std::vector<float> p((size_t) (64 * n)), plp((size_t) (64 * n)), rr((size_t) n), rlr((size_t) n);
            for (int64_t t = 0; t < n; ++t) {
                double ps = 0;
                for (int j = 0; j < 64; ++j) {
                    const size_t k = (size_t) (((w * TT) + c0 + t) * 64 + j);
                    gi[(size_t) (t * 64 + j)] = (int32_t) TID[k];
                    const float lpj = ggml_fp16_to_fp32(TLP[k]);
                    p[(size_t) (t * 64 + j)] = std::exp(lpj);
                    plp[(size_t) (t * 64 + j)] = std::exp(lpj) * lpj;
                    ps += std::exp(lpj);
                }
                rr[(size_t) t] = (float) std::max(1.0 - ps, 1e-6);
                rlr[(size_t) t] = rr[(size_t) t] * std::log(rr[(size_t) t]);
            }
            // batched gather [1, V, n] x [64, n]: its backward is the atomic scatter (O(64 n)); the flat [1, V*n] form's
            // CUDA GET_ROWS_BACK loops every destination row over every index (V*n x 64n: ~12 s per 256 positions)
            ggml_tensor * gidx = ggml_new_tensor_2d(g.c, GGML_TYPE_I32, 64, n);
            ggml_set_input(gidx);
            g.up.emplace_back(gidx, std::vector<uint8_t>((const uint8_t *) gi.data(), (const uint8_t *) (gi.data() + gi.size())));
            ggml_tensor * lqt = ggml_reshape_2d(g.c, ggml_get_rows(g.c, ggml_reshape_3d(g.c, lq, 1, G.n_vocab, n), gidx), 64, n);
            // KL = sum p (lp - lq) + r (log r - log qr),  qr = max(1 - sum exp(lq), 1e-6)
            ggml_tensor * qr = ggml_clamp(g.c, ggml_scale_bias(g.c, ggml_sum_rows(g.c, ggml_exp(g.c, lqt)), -1.0f, 1.0f), 1e-6f, 1.0f);
            ggml_tensor * kl_c = ggml_sum(g.c, ggml_sub(g.c, g.f32(plp.data(), 64, n), ggml_mul(g.c, g.f32(p.data(), 64, n), lqt)));
            kl_c = ggml_add(g.c, kl_c, ggml_sum(g.c, ggml_sub(g.c, g.f32(rlr.data(), 1, n),
                                                               ggml_mul(g.c, g.f32(rr.data(), 1, n), ggml_log(g.c, qr)))));
            ggml_tensor * loss = ggml_scale(g.c, kl_c, 1.0f / (float) NP);
            if (!g.run(be, train ? loss : nullptr, { loss }, train ? std::vector<ggml_tensor *>{ xh } : std::vector<ggml_tensor *>{})) return false;
            kl += get(loss)[0];
            if (train) {
                const std::vector<float> gv = get(ggml_graph_get_grad(g.gf, xh));
                std::memcpy(&gh[(size_t) (c0 * row)], gv.data(), gv.size() * 4);
            }
        }
        kl_out = kl;
        last_rids = rids;
        if (!train) return true;
        ggml_backend_tensor_set(GH[0], gh.data(), 0, ggml_nbytes(GH[0]));
        int cur = 0;
        for (int64_t l = NL - 1; l >= 0; --l) {
            LayerIO r;
            if (!layer_d(l, X[(size_t) l], &emb, &rids[(size_t) l], GH[(size_t) cur], GH[(size_t) (1 - cur)], r)) return false;
            cur = 1 - cur;
        }
        return true;
    };

    // ---- LST1 export (scale folded into B; engine layout = GGUF layout)
    auto export_lst = [&](const std::string & path) {
        FILE * f = std::fopen(path.c_str(), "wb");
        const int32_t n = (int32_t) ads.size();
        std::fwrite("LST1", 1, 4, f);
        std::fwrite(&n, 4, 1, f);
        for (auto & a : ads) {
            const int32_t h[5] = { (int32_t) a.layer, a.tid, (int32_t) a.n_in, (int32_t) a.n_out, (int32_t) rank };
            std::fwrite(h, 4, 5, f);
            // ggml A [n_in, r] (row j = r index, contiguous n_in) == LST A[r][in]; ggml B [r, n_out] -> LST B[out][r]
            std::fwrite(a.a.data(), 4, a.a.size(), f);
            std::vector<float> bt((size_t) (a.n_out * rank));
            for (int64_t o = 0; o < a.n_out; ++o) for (int64_t j = 0; j < rank; ++j) bt[(size_t) (o * rank + j)] = a.b[(size_t) (o * rank + j)] * ls;
            std::fwrite(bt.data(), 4, bt.size(), f);
        }
        std::fclose(f);
    };

    // ---- teacher mode (QH_TEACH=1): top-64 full-vocab log-probs of the frozen model (the Q8 teacher) for consecutive
    // T-token windows of a token stream, written in the targets-dir format this trainer reads (resumable: appends, skips
    // the windows already in ids.i32).  Layer-major over QH_BATCH windows so each layer's experts are staged once.
    // QH_START (first token, default 0), QH_NWIN (windows, default all).
    if (teach) {
        const std::string src = tdir.substr(0, tdir.size() - 1), od = rdir + "/";
        std::vector<int64_t> toks;
        {
            FILE * f = std::fopen(src.c_str(), "rb");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", src.c_str()); return 1; }
            char mg[10];
            if (std::fread(mg, 1, 10, f) != 10 || std::memcmp(mg, "\x93NUMPY", 6) != 0) { std::fprintf(stderr, "not a .npy\n"); return 1; }
            const size_t hl = mg[6] == 1 ? (size_t) (uint8_t) mg[8] | ((size_t) (uint8_t) mg[9] << 8) : 0;
            size_t hoff = 10;
            if (mg[6] != 1) { uint8_t b2[2]; std::fread(b2, 1, 2, f); hoff = 12; (void) b2; std::fprintf(stderr, "npy v2+ unsupported\n"); return 1; }
            std::string hdr(hl, ' ');
            std::fread(hdr.data(), 1, hl, f);
            const bool u32 = hdr.find("'<u4'") != std::string::npos, i32 = hdr.find("'<i4'") != std::string::npos;
            if (!u32 && !i32) { std::fprintf(stderr, "npy dtype must be <u4 or <i4: %s\n", hdr.c_str()); return 1; }
            fseeko(f, 0, SEEK_END);
            const size_t n = (size_t) (ftello(f) - (off_t) (hoff + hl)) / 4;
            fseeko(f, (off_t) (hoff + hl), SEEK_SET);
            std::vector<uint32_t> raw(n);
            if (std::fread(raw.data(), 4, n, f) != n) return 1;
            std::fclose(f);
            toks.assign(raw.begin(), raw.end());
        }
        const int64_t start = atoll(env("QH_START", "0"));
        int64_t nwin = ((int64_t) toks.size() - start) / T;
        if (std::getenv("QH_NWIN")) nwin = std::min<int64_t>(nwin, atoll(std::getenv("QH_NWIN")));
        const int64_t B = atoll(env("QH_BATCH", "16"));
        struct stat st;
        int64_t done = stat((od + "ids.i32").c_str(), &st) == 0 ? (int64_t) st.st_size / (T * 4) : 0;
        // a cut run may leave the three files at different lengths: trim to the windows complete in all three
        if (done > 0) {
            struct stat s2, s3;
            stat((od + "tid.i32").c_str(), &s2); stat((od + "tlp.f16").c_str(), &s3);
            done = std::min({ done, (int64_t) s2.st_size / (T * 64 * 4), (int64_t) s3.st_size / (T * 64 * 2) });
            truncate((od + "ids.i32").c_str(), (off_t) (done * T * 4));
            truncate((od + "tid.i32").c_str(), (off_t) (done * T * 64 * 4));
            truncate((od + "tlp.f16").c_str(), (off_t) (done * T * 64 * 2));
        }
        std::printf("[teach] %zu tokens, start %lld, %lld windows x %lld (%lld already done), batch %lld\n", toks.size(),
                    (long long) start, (long long) nwin, (long long) T, (long long) done, (long long) B);
        // device activations: the teacher chain needs NO host between layers (the host round trip was ~60 % of the wall:
        // 2 tensor_set + 1 tensor_get of [D,hc,T] per layer-window).  Two live layers per window, ping-pong.
        ggml_context * tactx = nullptr;
        ggml_backend_buffer_t tab = nullptr;
        std::vector<ggml_tensor *> XA((size_t) B), XBv((size_t) B);
        {
            const int64_t Bx = B < 1 ? 1 : B;
            ggml_init_params tap = { (size_t) (2 * Bx + 4) * ggml_tensor_overhead(), nullptr, true };
            tactx = ggml_init(tap);
            for (int64_t b = 0; b < Bx; ++b) {
                XA[(size_t) b] = ggml_new_tensor_3d(tactx, GGML_TYPE_F32, G.D, G.hc, T);
                XBv[(size_t) b] = ggml_new_tensor_3d(tactx, GGML_TYPE_F32, G.D, G.hc, T);
            }
            tab = ggml_backend_alloc_ctx_tensors(tactx, be);
            if (!tab) { std::fprintf(stderr, "teach activations: VRAM\n"); return 1; }
            std::printf("[teach] device activations %.2f GiB for batch %lld (2 layers live)\n",
                        ggml_backend_buffer_get_size(tab) / 1073741824.0, (long long) Bx);
        }
        // embedding tables into RAM: the PLE n-gram rows are random reads over 21.7 GB on the SATA GGUF (~2.8 s/window
        // measured at B 32).  Costs ~100 s of sequential read once, ~22 GB of RAM.  QH_EMB_RAM=0 opts out.
        if (!std::getenv("QH_EMB_RAM") || atoi(std::getenv("QH_EMB_RAM"))) {
            const auto tr0 = std::chrono::steady_clock::now();
            M.lock_ram("token_embd.weight");
            if (ple_layer >= 0) M.lock_ram("per_layer_token_embd.weight");
            std::printf("[teach] embedding tables in RAM: %.1f s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count());
        }
        FILE * fi = std::fopen((od + "ids.i32").c_str(), "ab"), * ft = std::fopen((od + "tid.i32").c_str(), "ab"),
             * fl = std::fopen((od + "tlp.f16").c_str(), "ab");
        if (!fi || !ft || !fl) { std::fprintf(stderr, "cannot write %s\n", od.c_str()); return 1; }
        const auto tt0 = std::chrono::steady_clock::now();
        int64_t made = 0;
        const bool prefetch = !std::getenv("QH_PREFETCH") || atoi(std::getenv("QH_PREFETCH"));
        auto prep = [&](int64_t pw0, int64_t pnb, std::vector<std::vector<int64_t>> & pwid,
                        std::vector<std::vector<float>> & pxb, std::vector<std::vector<float>> & peb) {
            pwid.assign((size_t) pnb, {}); pxb.assign((size_t) pnb, {}); peb.assign((size_t) pnb, {});
            auto one = [&](int64_t b) {
                auto & ids = pwid[(size_t) b];
                ids.assign(toks.begin() + start + (pw0 + b) * T, toks.begin() + start + (pw0 + b + 1) * T);
                std::vector<float> e;
                M.rows("token_embd.weight", ids, e);
                pxb[(size_t) b].resize((size_t) (T * row));
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t s = 0; s < G.hc; ++s) std::memcpy(&pxb[(size_t) b][(size_t) (t * row + s * G.D)], &e[(size_t) (t * G.D)], (size_t) G.D * 4);
                if (ple_layer >= 0) M.rows("per_layer_token_embd.weight", PLE.ngram_ids(ids), peb[(size_t) b]);
            };
            if (!prefetch) { for (int64_t b = 0; b < pnb; ++b) one(b); return; }
            const int64_t NT = std::min<int64_t>(pnb, 16);
            std::vector<std::thread> th;
            for (int64_t k = 0; k < NT; ++k) th.emplace_back([&, k] { for (int64_t b = k; b < pnb; b += NT) one(b); });
            for (auto & x : th) x.join();
        };
        std::vector<std::vector<int64_t>> nx_wid; std::vector<std::vector<float>> nx_xb, nx_eb;
        std::future<void> nx_fut;
        bool have_next = false;
        for (int64_t w0 = done; w0 < nwin; w0 += B) {
            const int64_t nb = std::min(B, nwin - w0);
            const auto tb = std::chrono::steady_clock::now();
            std::fill(g_prof, g_prof + 16, 0.0);
            // host inputs (token embedding x hc + PLE n-gram rows): s10 11 Dec - gathered on up to 16 threads, and the
            // NEXT batch is gathered in the background while this batch's layers run (the BF16 teacher reads the 38 GiB
            // PLE table from the NVMe mmap: random rows).  QH_PREFETCH=0 = the old serial, in-line gather.
            if (!have_next) prep(w0, nb, nx_wid, nx_xb, nx_eb);
            else nx_fut.wait();
            std::vector<std::vector<int64_t>> wid; std::vector<std::vector<float>> xb, eb;
            wid.swap(nx_wid); xb.swap(nx_xb); eb.swap(nx_eb);
            have_next = false;
            if (prefetch && w0 + B < nwin) {
                const int64_t w1 = w0 + B, nb1 = std::min(B, nwin - w1);
                nx_fut = std::async(std::launch::async, [&, w1, nb1] { prep(w1, nb1, nx_wid, nx_xb, nx_eb); });
                have_next = true;
            }
            const auto tl = std::chrono::steady_clock::now();
            for (int64_t b = 0; b < nb; ++b)
                ggml_backend_tensor_set(XA[(size_t) b], xb[(size_t) b].data(), 0, ggml_nbytes(XA[(size_t) b]));
            for (int64_t l = 0; l < NL; ++l) {
                for (int64_t b = 0; b < nb; ++b) {
                    LayerIO f;
                    if (!layer_d(l, XA[(size_t) b], &eb[(size_t) b], nullptr, nullptr, XBv[(size_t) b], f)) return 1;
                }
                std::swap(XA, XBv);
            }
            for (int64_t b = 0; b < nb; ++b) {
                xb[(size_t) b].resize((size_t) ggml_nelements(XA[(size_t) b]));
                ggml_backend_tensor_get(XA[(size_t) b], xb[(size_t) b].data(), 0, xb[(size_t) b].size() * 4);
            }
            const auto th = std::chrono::steady_clock::now();
            for (int64_t b = 0; b < nb; ++b) {
                std::vector<int32_t> oid((size_t) (T * 64));
                std::vector<uint16_t> olp((size_t) (T * 64));
                for (int64_t c0 = 0; c0 < T; c0 += CL) {
                    const int64_t n = std::min(CL, T - c0);
                    GB g;
                    ggml_tensor * xh = g.f32(&xb[(size_t) b][(size_t) (c0 * row)], G.D, G.hc, n);
                    ggml_tensor * lg = qfn_head(g.c, xh, M.q.p, G);                               // [V, n]
                    ggml_tensor * tk = ggml_top_k(g.c, lg, 64);                                  // [64, n] i32
                    ggml_tensor * lq = ggml_log(g.c, ggml_soft_max(g.c, lg));
                    ggml_tensor * tv = ggml_get_rows(g.c, ggml_reshape_3d(g.c, lq, 1, G.n_vocab, n), tk);   // [1, 64, n]
                    if (!g.run(be, nullptr, { tk, tv })) return 1;
                    std::vector<int32_t> ki((size_t) (64 * n));
                    ggml_backend_tensor_get(tk, ki.data(), 0, ki.size() * 4);
                    const std::vector<float> kv = get(tv);
                    for (size_t i = 0; i < ki.size(); ++i) {
                        oid[(size_t) (c0 * 64) + i] = ki[i];
                        olp[(size_t) (c0 * 64) + i] = ggml_fp32_to_fp16(std::max(kv[i], -80.0f));   // log 0 -> -inf would NaN p*lp
                    }
                }
                std::vector<int32_t> i32v(wid[(size_t) b].begin(), wid[(size_t) b].end());
                std::fwrite(i32v.data(), 4, i32v.size(), fi);
                std::fwrite(oid.data(), 4, oid.size(), ft);
                std::fwrite(olp.data(), 2, olp.size(), fl);
            }
            std::fflush(fi); std::fflush(ft); std::fflush(fl);
            made += nb;
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
            std::printf("[teach] %lld / %lld windows  %.0f tok/s\n", (long long) (w0 + nb), (long long) nwin, (double) (made * T) / dt);
            if (g_profon) {
                const auto te = std::chrono::steady_clock::now();
                const double wall = std::chrono::duration<double>(te - tb).count();
                const double lay = std::chrono::duration<double>(th - tl).count();
                const double hd = std::chrono::duration<double>(te - th).count();
                std::printf("[teach-prof] batch %lld: wall %.2f s | layers %.2f s (fwd %.2f = build %.2f alloc %.2f upload %.2f"
                            " compute %.2f | experts %.2f) | head %.2f s | max nodes %zu\n",
                            (long long) nb, wall, lay, g_prof[1], g_prof[5], g_prof[3], g_prof[6], g_prof[7], g_prof[4], hd, g_max_nodes);
            }
            std::fflush(stdout);
            FILE * mf = std::fopen((od + "meta.txt").c_str(), "w");
            std::fprintf(mf, "%lld %lld\n", (long long) (w0 + nb), (long long) T);
            std::fclose(mf);
        }
        std::fclose(fi); std::fclose(ft); std::fclose(fl);
        std::printf("[teach] done\n");
        return 0;
    }

    // ---- gate G3 (QH_FD=1): directional finite differences of the window loss vs the analytic gradient, per target id
    if (std::getenv("QH_FD")) {
        std::normal_distribution<float> nb(0.0f, 0.02f);
        for (auto & a : ads) for (auto & x : a.b) x = nb(rng);            // B != 0 so A gets a gradient too
        upload();
        double k0;
        for (auto & a : ads) { a.ga.assign(a.a.size(), 0.0f); a.gb.assign(a.b.size(), 0.0f); }
        if (!window(0, true, k0)) return 1;
        std::vector<std::vector<int32_t>> base = last_rids;
        { double k1, k2; window(0, false, k1); window(0, false, k2);
          std::printf("[g3] determinism: loss %.9f / %.9f / %.9f\n", k0, k1, k2); }
        if (!std::getenv("QH_FD_FREE_ROUTE")) fixed_rids = &base;
        // QH_FD_LAYER=l: one layer alone - surrogate S = sum(y * g) for a fixed random g, input = the base forward's x_l
        if (const char * fl = std::getenv("QH_FD_LAYER")) {
            const int64_t L0 = atoll(fl);
            std::vector<float> x((size_t) (T * row));
            {   // x_l of window 0: rerun the forward up to layer L0 with the base routing
                std::vector<int64_t> ids((size_t) T);
                for (int64_t t = 0; t < T; ++t) ids[(size_t) t] = IDS[(size_t) t];
                std::vector<float> e;
                M.rows("token_embd.weight", ids, e);
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t s2 = 0; s2 < G.hc; ++s2) std::memcpy(&x[(size_t) (t * row + s2 * G.D)], &e[(size_t) (t * G.D)], (size_t) G.D * 4);
                std::vector<float> emb0;
                if (ple_layer >= 0) M.rows("per_layer_token_embd.weight", PLE.ngram_ids(ids), emb0);
                for (int64_t l = 0; l < L0; ++l) { LayerIO f; layer(l, x, &emb0, &base[(size_t) l], nullptr, f); x = std::move(f.out); }
                std::normal_distribution<float> ng(0.0f, 1.0f);
                std::vector<float> gv((size_t) (T * row));
                for (auto & v : gv) v = ng(rng);
                for (auto & a : ads) { a.ga.assign(a.a.size(), 0.0f); a.gb.assign(a.b.size(), 0.0f); }
                LayerIO r;
                layer(L0, x, &emb0, &base[(size_t) L0], &gv, r);
                auto S = [&]() { LayerIO f; layer(L0, x, &emb0, &base[(size_t) L0], nullptr, f);
                                 double s3 = 0; for (size_t i = 0; i < gv.size(); ++i) s3 += (double) f.out[i] * gv[i]; return s3; };
                // input gradient too: direction on x
                std::vector<float> dx((size_t) (T * row));
                double anx = 0;
                for (size_t i = 0; i < dx.size(); ++i) { dx[i] = ng(rng) * 1e-2f; anx += (double) dx[i] * r.gx[i]; }
                for (float ex : { 1.0f, 0.3f, 0.1f }) {
                    for (size_t i = 0; i < x.size(); ++i) x[i] += ex * dx[i];
                    const double sp = S();
                    for (size_t i = 0; i < x.size(); ++i) x[i] -= 2 * ex * dx[i];
                    const double sm = S();
                    for (size_t i = 0; i < x.size(); ++i) x[i] += ex * dx[i];
                    std::printf("[g3L] layer %lld %s d/dx: analytic %.6e numeric %.6e (eps %.0e)\n", (long long) L0,
                                G.is_qsa(L0) ? "QSA" : "GDN", anx, (sp - sm) / (2 * ex), ex);
                }
                for (int t = 0; t <= 10; ++t) {
                    if (!want_t.count(t)) continue;
                    Ad * ap = nullptr;
                    for (auto & a : ads) if (a.layer == L0 && a.tid == t) ap = &a;
                    if (!ap) continue;
                    std::vector<float> da(ap->a.size()), db(ap->b.size());
                    double an = 0;
                    for (size_t j = 0; j < da.size(); ++j) { da[j] = ng(rng) * 0.01f; an += (double) da[j] * ap->ga[j]; }
                    for (size_t j = 0; j < db.size(); ++j) { db[j] = ng(rng) * 0.02f; an += (double) db[j] * ap->gb[j]; }
                    for (float ex : { 1.0f, 0.3f, 0.1f }) {
                        auto sh = [&](float sg) { for (size_t j = 0; j < da.size(); ++j) ap->a[j] += sg * ex * da[j];
                                                  for (size_t j = 0; j < db.size(); ++j) ap->b[j] += sg * ex * db[j]; upload(); };
                        sh(+1); const double sp = S(); sh(-2); const double sm = S(); sh(+1);
                        std::printf("[g3L] layer %lld target %d: analytic %.6e numeric %.6e (eps %.0e)\n", (long long) L0, t, an,
                                    (sp - sm) / (2 * ex), ex);
                    }
                }
            }
            std::fflush(stdout);
            return 0;
        }
        const float eps = (float) atof(env("QH_FD_EPS", "1e-2"));
        std::vector<int> groups = { -1 };
        for (int t = 0; t <= 10; ++t) if (want_t.count(t)) groups.push_back(t);
        for (int grp : groups) {
            // direction: unit-variance noise on the chosen adapters, scaled by each parameter's magnitude scale
            std::vector<std::vector<float>> da(ads.size()), db(ads.size());
            double an = 0;
            for (size_t i = 0; i < ads.size(); ++i) {
                auto & a = ads[i];
                const bool on = grp < 0 || a.tid == grp;
                da[i].assign(a.a.size(), 0.0f); db[i].assign(a.b.size(), 0.0f);
                if (!on) continue;
                std::normal_distribution<float> n1(0.0f, 1.0f);
                for (size_t j = 0; j < a.a.size(); ++j) { da[i][j] = n1(rng) * 0.01f; an += (double) da[i][j] * a.ga[j]; }
                for (size_t j = 0; j < a.b.size(); ++j) { db[i][j] = n1(rng) * 0.02f; an += (double) db[i][j] * a.gb[j]; }
            }
            auto shift = [&](float sgn) {
                for (size_t i = 0; i < ads.size(); ++i) {
                    for (size_t j = 0; j < ads[i].a.size(); ++j) ads[i].a[j] += sgn * eps * da[i][j];
                    for (size_t j = 0; j < ads[i].b.size(); ++j) ads[i].b[j] += sgn * eps * db[i][j];
                }
                upload();
            };
            double kp, km;
            shift(+1); if (!window(0, false, kp)) return 1;
            shift(-2); if (!window(0, false, km)) return 1;
            shift(+1);
            const double num = (kp - km) / (2.0 * eps);
            std::printf("[g3] targets %s: analytic %.6e  numeric %.6e  rel err %.3e  (loss %.6f)\n",
                        grp < 0 ? "ALL" : std::to_string(grp).c_str(), an, num, std::fabs(an - num) / std::max(1e-12, std::fabs(num)), k0);
            std::fflush(stdout);
        }
        return 0;
    }

    // ---- train
    FILE * metf = std::fopen((rdir + "/metrics.jsonl").c_str(), "a");
    auto mlog = [&](const char * fmt, auto... a) { std::fprintf(metf, fmt, a...); std::fputc('\n', metf); std::fflush(metf); };
    // The held-out set is the LAST QH_EVAL_N windows.  At 18 windows (2K) the KL is +-~0.01: enough to tell steep from
    // flat, not enough to separate data sizes.  QH_EVAL_N 100-200 on a 5M-token pool gives ~1 % standard error - the
    // set to judge sections with.  (It also means the last QH_EVAL_N windows are never trained on.)
    // QH_EVAL_DUMP=<file>: one jsonl line per eval, {"step":S,"w":[per-window KL...]} - two runs on the SAME pool
    // can then be compared PAIRED (window by window), which is several times tighter than comparing two means.
    auto evaluate = [&](int step) {
        double s = 0;
        std::vector<double> per;
        per.reserve((size_t) eval_n);
        // QH_EVAL_IDS=<file>: explicit window indices (one int per line), so every section of a growing pool is judged
        // on the SAME windows -> paired comparison.  The default (last QH_EVAL_N windows) moves when the pool grows.
        std::vector<int64_t> wlist;
        if (const char * ef = std::getenv("QH_EVAL_IDS")) {
            FILE * x = std::fopen(ef, "r");
            if (x) { long v; while (std::fscanf(x, "%ld", &v) == 1) if (v >= 0 && v < N) wlist.push_back(v); std::fclose(x); }
            if (wlist.empty()) { std::fprintf(stderr, "QH_EVAL_IDS: no usable indices in %s\n", ef); return -1.0; }
        } else {
            for (int64_t w = n_train; w < N; ++w) wlist.push_back(w);
        }
        for (int64_t w : wlist) {
            double k;
            if (!window(w, false, k)) return -1.0;
            s += k;
            per.push_back(k);
        }
        if (wlist.size() != (size_t) eval_n && step == 0)
            std::printf("[eval] %zu eval windows (%s)\n", wlist.size(), std::getenv("QH_EVAL_IDS") ? "QH_EVAL_IDS" : "last QH_EVAL_N");
        if (const char * ed = std::getenv("QH_EVAL_DUMP")) {
            FILE * ef = std::fopen(ed, "a");
            if (ef) {
                std::fprintf(ef, "{\"step\":%d,\"w\":[", step);
                for (size_t i = 0; i < per.size(); ++i) std::fprintf(ef, "%s%.6f", i ? "," : "", per[i]);
                std::fprintf(ef, "]}\n");
                std::fclose(ef);
            }
        }
        return s / (double) per.size();
    };
    {
        const double ev = evaluate(0);
        std::printf("[train] step 0 held-out KL %.4f\n", ev);
        mlog("{\"step\":0,\"eval_kl\":%.6f}", ev);
    }
    // QH_EVAL_IDS: those windows are held out wherever they sit in the pool (see evaluate); never train on them
    std::vector<int64_t> order;
    {
        std::set<int64_t> ev_ids;
        if (const char * ef = std::getenv("QH_EVAL_IDS")) {
            FILE * x = std::fopen(ef, "r");
            if (x) { long v; while (std::fscanf(x, "%ld", &v) == 1) ev_ids.insert(v); std::fclose(x); }
        }
        for (int64_t i = 0; i < n_train; ++i) if (!ev_ids.count(i)) order.push_back(i);
    }
    std::shuffle(order.begin(), order.end(), rng);
    if (order.empty()) { std::fprintf(stderr, "no train windows\n"); return 1; }
    std::printf("[train] %zu train windows in the order\n", order.size());
    for (int step = 1; step <= steps; ++step) {
        const auto ts = std::chrono::steady_clock::now();
        std::fill(g_prof, g_prof + 16, 0.0);
        for (auto & a : ads) { a.ga.assign(a.a.size(), 0.0f); a.gb.assign(a.b.size(), 0.0f); }
        double kl = 0;
        const int64_t w = order[(size_t) ((step - 1) % order.size())];
        if (!window(w, true, kl)) { std::fprintf(stderr, "step %d failed\n", step); return 1; }
        double gn = 0;
        for (auto & a : ads) { for (float v : a.ga) gn += (double) v * v; for (float v : a.gb) gn += (double) v * v; }
        gn = std::sqrt(gn);
        const float sc = gn > clip ? (float) (clip / gn) : 1.0f;
        const float lr = step <= warmup ? lr0 * step / warmup
                                        : lr0 * 0.5f * (1.0f + std::cos(3.14159265f * (step - warmup) / (float) std::max(1, steps - warmup)));
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.0f;
        const float c1 = 1.0f - std::pow(b1, (float) step), c2 = 1.0f - std::pow(b2, (float) step);
        auto adam = [&](std::vector<float> & p, std::vector<float> & m, std::vector<float> & v, const std::vector<float> & g) {
            for (size_t i = 0; i < p.size(); ++i) {
                const float gi = g[i] * sc;
                m[i] = b1 * m[i] + (1 - b1) * gi;
                v[i] = b2 * v[i] + (1 - b2) * gi * gi;
                p[i] -= lr * ((m[i] / c1) / (std::sqrt(v[i] / c2) + eps) + wd * p[i]);
            }
        };
        for (auto & a : ads) { adam(a.a, a.ma, a.va, a.ga); adam(a.b, a.mb, a.vb, a.gb); }
        upload();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        std::printf("[train] step %d win %lld KL %.4f gnorm %.3f lr %.2e  %.1f s (%.0f tok/s)\n", step, (long long) w, kl, gn, lr,
                    dt, (double) T / dt);
        if (g_profon) std::printf("[prof] fwd %.2f vjp %.2f (in: build %.2f backward-expand %.2f experts %.2f alloc+upload %.2f compute %.2f) s\n",
                                  g_prof[1], g_prof[2], g_prof[5], g_prof[3], g_prof[4], g_prof[6], g_prof[7]);
        if (g_profon) std::printf("[prof] vjp-parts: inputs %.2f attn-build %.2f experts+index %.2f ffn-build %.2f run %.2f grads-get %.2f\n",
                                  g_prof[8], g_prof[9], g_prof[10], g_prof[11], g_prof[12], g_prof[13]);
        std::fflush(stdout);
        mlog("{\"step\":%d,\"kl\":%.6f,\"gnorm\":%.4f,\"lr\":%.3e,\"sec\":%.2f}", step, kl, gn, lr, dt);
        if (step % eval_every == 0 || step == steps) {
            const double ev = evaluate(step);
            std::printf("[train] step %d held-out KL %.4f\n", step, ev);
            mlog("{\"step\":%d,\"eval_kl\":%.6f}", step, ev);
        }
        if (step % save_every == 0 || step == steps) export_lst(rdir + "/heal.lst");
    }
    std::printf("[train] done; adapter %s/heal.lst; peak compute buffer %.2f GiB\n", rdir.c_str(), g_alloc_peak / 1073741824.0);
    return 0;
}
