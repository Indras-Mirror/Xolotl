// src/models/deepseek41/prefill_ffn_parity.cpp - the prompt path's routed experts in NVFP4 at the real geometry (hidden
// 5120, FF 2304, SwiGLU limit 10): experts staged staged_stride apart as prefill_ffn stages them, the MMQ gate/up product,
// swiglu_split_clamped with the experts' scale tails, the MMQ down product. Every row against a CPU double reference
// (dequantized weights times the tail, the unrounded activation) and against the decode path's grouped kernel on the
// same blobs; one expert of the launch takes no rows. Without tails swiglu_split_clamped is the plain clamped SwiGLU
// (checked against a CPU float reference). Prints microbench lines.
#include "xolotl/ggml/ggml.h"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/prefill/moe_mmq.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_ffn_parity_cpu.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/prompt_host.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace xolotl::models::deepseek41;
using dstest::check;
using dstest::Dev;
namespace mmq = xolotl::prefill::mmq;
namespace kg = xolotl::kernels;
namespace kc = xolotl::kernels::cpu;

namespace {

constexpr int H = 5120, FF = 2304, T = 8, NB = 5;
constexpr float kLimit = 10.0f;

struct Expert {
    std::vector<uint8_t> blob;
    std::vector<float> wg, wu, wd;   // dequantized, times the tail's scales
};

std::vector<uint8_t> nvfp4_rows(int64_t rows, int64_t n, float sd, std::mt19937& rng) {
    const size_t rb = ggml_row_size(GGML_TYPE_NVFP4, n);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::vector<float> x((size_t) n);
    std::normal_distribution<float> nd(0.f, sd);
    for (int64_t r = 0; r < rows; ++r) {
        for (auto& v : x) v = nd(rng);
        ggml_get_type_traits(GGML_TYPE_NVFP4)->from_float_ref(x.data(), w.data() + (size_t) r * rb, n);
    }
    return w;
}

std::vector<float> deq(const uint8_t* w, int64_t rows, int64_t n, float s) {
    std::vector<float> o((size_t) rows * n);
    const size_t rb = ggml_row_size(GGML_TYPE_NVFP4, n);
    for (int64_t r = 0; r < rows; ++r) ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(w + (size_t) r * rb, o.data() + (size_t) r * n, n);
    for (float& v : o) v *= s;
    return o;
}

Expert make_expert(std::mt19937& rng) {
    std::uniform_real_distribution<float> ts(0.9f, 1.6f);
    const float t4[4] = {ts(rng), ts(rng), 0.02f * ts(rng), 0.f};
    auto g = nvfp4_rows(FF, H, 0.1f, rng), u = nvfp4_rows(FF, H, 0.1f, rng), d = nvfp4_rows(H, FF, 0.1f, rng);
    Expert e;
    e.wg = deq(g.data(), FF, H, t4[0]);
    e.wu = deq(u.data(), FF, H, t4[1]);
    e.wd = deq(d.data(), H, FF, t4[2]);
    e.blob = g;
    e.blob.insert(e.blob.end(), u.begin(), u.end());
    e.blob.insert(e.blob.end(), d.begin(), d.end());
    e.blob.insert(e.blob.end(), (const uint8_t*) t4, (const uint8_t*) t4 + 16);
    return e;
}

std::vector<double> ref_expert(const Expert& e, const float* x) {
    std::vector<double> h(FF), out(H);
    for (int r = 0; r < FF; ++r) {
        double g = 0, u = 0;
        for (int k = 0; k < H; ++k) {
            g += (double) e.wg[(size_t) r * H + k] * x[k];
            u += (double) e.wu[(size_t) r * H + k] * x[k];
        }
        g = std::min(g, (double) kLimit);
        u = std::max(std::min(u, (double) kLimit), -(double) kLimit);
        h[r] = g / (1.0 + std::exp(-g)) * u;
    }
    for (int r = 0; r < H; ++r) {
        double s = 0;
        for (int k = 0; k < FF; ++k) s += (double) e.wd[(size_t) r * FF + k] * h[k];
        out[r] = s;
    }
    return out;
}

// The Engram projection's change, at the pack's geometry: PrefillFfn::dense_rows runs the [5 * n_embd][n_cols * 256]
// Q6_K weight through the MMQ tiles, a GEMM per 1,024-token tile, where the loop it replaces ran a matrix-vector
// product per 8 tokens (dense_f32: native_quantize_q8_1 then native_mmvq). Both against a double-precision reference.
constexpr int kEngramRows = 5 * H, kEngramCols = 6144, kEngramT = 1024, kEngramCheck = 4;

std::vector<uint8_t> q6k_rows(int64_t rows, int64_t n, float sd, std::mt19937& rng) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q6_K, n);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::vector<float> x((size_t) n);
    std::normal_distribution<float> nd(0.f, sd);
    for (int64_t r = 0; r < rows; ++r) {
        for (auto& v : x) v = nd(rng);
        ggml_get_type_traits(GGML_TYPE_Q6_K)->from_float_ref(x.data(), w.data() + (size_t) r * rb, n);
    }
    return w;
}

void test_engram_dense_rows(dstest::Verdict& v, void* st) {
    std::mt19937 rng(77);
    const std::vector<uint8_t> w = q6k_rows(kEngramRows, kEngramCols, 0.05f, rng);
    const std::vector<float> x = dstest::randn((size_t) kEngramT * kEngramCols, 78, 1.f);
    Dev<uint8_t> dw(w);
    Dev<float> dx(x), dnew((size_t) kEngramT * kEngramRows), dold((size_t) kEngramT * kEngramRows);
    Dev<uint8_t> xq(mmq::q8_bytes(kEngramT, kEngramCols));
    Dev<uint8_t> xq1(kg::native_q8_1_bytes(kEngramCols, 8));
    mmq::Context ctx;
    mmq::load(GGML_TYPE_Q6_K, kEngramRows);
    // dense_rows: the q8 tiles of a 1,024-token tile, one product over all rows
    auto rows_path = [&](void* s) {
        const int32_t b[2] = {0, kEngramT};
        Dev<int32_t> sbnd(std::vector<int32_t>(b, b + 2)), ident((size_t) kEngramT);
        std::vector<int32_t> ih((size_t) kEngramT);
        for (int i = 0; i < kEngramT; ++i) ih[(size_t) i] = i;
        ident.up(ih);
        mmq::quantize(dx.p, nullptr, xq.p, GGML_TYPE_Q6_K, kEngramCols, kEngramCols, kEngramT, s);
        mmq::Product p;
        p.w = dw.p;
        p.type = GGML_TYPE_Q6_K;
        p.w_rows = kEngramRows;
        p.w_cols = kEngramCols;
        p.expert_bytes = mmq::matrix_bytes(GGML_TYPE_Q6_K, kEngramRows, kEngramCols);
        p.n = 1;
        p.xq = xq.p;
        p.bounds = sbnd.p;
        p.ids = ident.p;
        p.total_rows = kEngramT;
        p.max_rows = kEngramT;
        p.dst = dnew.p;
        p.ld_dst = kEngramRows;
        ctx.run(p, s);
    };
    rows_path(st);
    // the loop it replaces: a q8_1 vector and a matrix-vector product per 8 tokens
    for (int t0 = 0; t0 < kEngramT; t0 += 8) {
        const int nc = std::min(8, kEngramT - t0);
        kg::native_quantize_q8_1(dx.p + (size_t) t0 * kEngramCols, xq1.p, kEngramCols, nc, st);
        kg::native_mmvq(GGML_TYPE_Q6_K, dw.p, xq1.p, dold.p + (size_t) t0 * kEngramRows, kEngramCols, kEngramRows, nc, st);
    }
    check(cudaStreamSynchronize((cudaStream_t) st), "engram rows");
    const std::vector<float> gn = dnew.down(), go = dold.down();
    // the double-precision reference on the first rows of the first tokens, from the dequantized weights
    std::vector<float> wf((size_t) kEngramCheck * kEngramCols);
    const size_t rb = ggml_row_size(GGML_TYPE_Q6_K, kEngramCols);
    for (int r = 0; r < kEngramCheck; ++r)
        ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(w.data() + (size_t) r * rb, wf.data() + (size_t) r * kEngramCols, kEngramCols);
    std::vector<double> ref((size_t) kEngramCheck * kEngramCheck);
    std::vector<float> got_n, got_o;
    for (int t = 0; t < kEngramCheck; ++t)
        for (int r = 0; r < kEngramCheck; ++r) {
            double a = 0;
            for (int c = 0; c < kEngramCols; ++c) a += (double) wf[(size_t) r * kEngramCols + c] * x[(size_t) t * kEngramCols + c];
            ref[(size_t) t * kEngramCheck + r] = a;
            got_n.push_back(gn[(size_t) t * kEngramRows + r]);
            got_o.push_back(go[(size_t) t * kEngramRows + r]);
        }
    const dstest::Err en = dstest::compare(got_n, ref), eo = dstest::compare(got_o, ref);
    double big = 1;
    for (double r : ref) big = std::max(big, std::fabs(r));
    double dmax = 0, dmax_rel = 0;
    for (size_t i = 0; i < gn.size(); ++i) {
        const double d = std::fabs((double) gn[i] - (double) go[i]);
        dmax = std::max(dmax, d);
        dmax_rel = std::max(dmax_rel, d / std::max(std::fabs((double) go[i]), 1e-3));
    }
    std::printf("engram %d x %d, T=%d: MMQ tiles vs double rms_rel %.2e (max abs %.2e); per-8-token mmvq vs double %.2e "
                "(max abs %.2e); tiles vs mmvq max abs %.2e max rel %.2e\n", kEngramRows, kEngramCols, kEngramT,
                en.rms_rel, en.max_abs, eo.rms_rel, eo.max_abs, dmax, dmax_rel);
    const double bytes = (double) kEngramRows * kEngramCols * 5040.0 / kEngramCols;   // the weight bytes
    const double us_new = dstest::bench_stream_us(rows_path, 10);
    const double us_old = dstest::bench_stream_us([&](void* s) {
        for (int t0 = 0; t0 < kEngramT; t0 += 8) {
            const int nc = std::min(8, kEngramT - t0);
            kg::native_quantize_q8_1(dx.p + (size_t) t0 * kEngramCols, xq1.p, kEngramCols, nc, s);
            kg::native_mmvq(GGML_TYPE_Q6_K, dw.p, xq1.p, dold.p + (size_t) t0 * kEngramRows, kEngramCols, kEngramRows, nc, s);
        }
    }, 10);
    dstest::bench_line("  engram MMQ tiles T=1024", us_new, bytes);
    dstest::bench_line("  engram 8-token mmvq x128", us_old, bytes * (kEngramT / 8));
    // both paths quantize the activations to q8, so their error against the reference is that quantization's, not the
    // tile's: what is asserted is that the tiles are no further from the reference than the loop they replace
    v.expect(en.rms_rel <= 1.2 * eo.rms_rel, "the MMQ tiles are no further from the reference than the 8-token loop");
    v.expect(dmax < 1e-2 * big, "the tiles and the loop agree to the q8 quantization's error");
}

// The second card's STQ products over a mixed-rate PAIR1 layer at the real geometry: the same experts the main card
// would run fused (<= 24 rows) or FP16-dequant + GEMM (> 24 rows), some of their blobs on the peer card, some in
// pinned RAM, against the single-card reference over the same blobs. Skips cleanly without a second card.
void test_stq_peer_prefill(dstest::Verdict& v) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("stq peer prefill: skipped, no second card\n");
        return;
    }
    constexpr int T2 = 96;
    constexpr float kLimit2 = 10.0f;
    // six experts mixing PAIR1 rates 24/28/36: small fused rows (8, 24, 16) and large GEMM rows (64, 128, 32),
    // blobs on the peer card and in pinned RAM
    const auto p1 = [](int n) { return kc::kStqPairTypeBase + (n - 24) / 2; };
    struct PExp {
        int gu_t, d_t, rows;
        bool on_peer;
    };
    const PExp pex[6] = {
        {p1(24), p1(24), 8, true},    {p1(28), p1(28), 24, false}, {p1(36), p1(24), 64, true},
        {p1(24), p1(36), 128, false}, {p1(36), p1(36), 16, false}, {p1(28), p1(28), 32, true},
    };
    std::mt19937 rng2(4321);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> scale_d(0.25f, 4.0f);
    struct PE {
        kg::NativeExpertLayout L;
        std::vector<uint8_t> blob;              // the host copy both placements and the reference upload from
        const uint8_t* peer_blob = nullptr;     // on GPU 1 when on_peer
        const uint8_t* pin_blob = nullptr;      // pinned host RAM when !on_peer
        std::vector<int32_t> tok;
        int64_t row_off = 0;
    };
    std::vector<PE> pes(6);
    int64_t total_rows = 0;
    uint64_t max_blob = 0;
    for (int i = 0; i < 6; ++i) {
        PE& pe = pes[(size_t) i];
        pe.L = kg::exl3_expert_layout(pex[i].gu_t, pex[i].d_t, H, FF);
        pe.blob.resize(pe.L.bytes);
        // trellis bytes: the codebook's masks fix the exponent of every decoded weight, so any bytes decode to
        // finite fp16 - random bytes are valid, deterministic weights
        for (uint8_t& b : pe.blob) b = (uint8_t) byte_d(rng2);
        // the blob's six fp16 vectors (the suh/svh scales): small finite values
        {
            std::vector<__half> vec(kc::exl3_vec_bytes(H, FF) / 2);
            for (__half& h : vec) h = __float2half(scale_d(rng2));
            std::memcpy(pe.blob.data() + (pe.L.bytes - kc::exl3_vec_bytes(H, FF)), vec.data(),
                        vec.size() * sizeof(__half));
        }
        pe.tok.resize((size_t) pex[i].rows);
        for (int r = 0; r < pex[i].rows; ++r) pe.tok[(size_t) r] = (int32_t) ((i * 37 + r * 13) % T2);
        pe.row_off = total_rows;
        total_rows += pex[i].rows;
        max_blob = std::max<uint64_t>(max_blob, pe.L.bytes);
        if (pex[i].on_peer) {
            check(cudaSetDevice(1), "set device 1");
            check(cudaMalloc((void**) &pe.peer_blob, pe.L.bytes), "peer blob alloc");
            check(cudaMemcpy((void*) pe.peer_blob, pe.blob.data(), pe.L.bytes, cudaMemcpyHostToDevice), "peer blob copy");
        } else {
            check(cudaMallocHost((void**) &pe.pin_blob, pe.L.bytes), "pinned blob alloc");
            std::memcpy((void*) pe.pin_blob, pe.blob.data(), pe.L.bytes);
        }
    }
    check(cudaSetDevice(0), "set device 0");

    cudaStream_t st2;
    check(cudaStreamCreate(&st2), "peer test stream");
    const std::vector<float> x2 = dstest::randn((size_t) T2 * H, 99);
    Dev<float> dx2(x2), ref_out((size_t) total_rows * H), peer_out((size_t) total_rows * H);
    std::vector<int32_t> tok_all, ident((size_t) total_rows);
    for (int64_t i = 0; i < total_rows; ++i) ident[(size_t) i] = (int32_t) i;
    for (const PE& pe : pes) tok_all.insert(tok_all.end(), pe.tok.begin(), pe.tok.end());
    Dev<int32_t> dtok_all(tok_all), dident(ident);

    // the single-card reference over the same blobs: the fused grouped kernel for small experts, FP16 dequant +
    // clamped-SwiGLU GEMMs for large ones - the exact sequences StqPeerPrefill runs on the peer card
    cublasHandle_t blas2 = nullptr;
    v.expect(cublasCreate(&blas2) == CUBLAS_STATUS_SUCCESS, "cublasCreate in the peer parity test");
    v.expect(cublasSetStream(blas2, st2) == CUBLAS_STATUS_SUCCESS, "cublasSetStream in the peer parity test");
    const int64_t max_large = 128;
    Dev<uint16_t> dq_gu2((size_t) 2 * FF * H), dq_dn2((size_t) H * FF), xq1_2((size_t) max_large * H),
        xq2_2((size_t) max_large * FF);
    Dev<float> gu2((size_t) max_large * 2 * FF);
    void* fused_scr2 = nullptr;
    check(cudaMalloc(&fused_scr2, kg::exl3_expert_scratch_bytes(24, H, FF)), "peer test fused scratch");
    const float one = 1.0f, zero = 0.0f;
    for (int i = 0; i < 6; ++i) {
        const PE& pe = pes[(size_t) i];
        const int rows = pex[i].rows;
        uint8_t* blob0 = nullptr;
        check(cudaMalloc(&blob0, pe.L.bytes), "reference blob alloc");
        check(cudaMemcpy(blob0, pe.blob.data(), pe.L.bytes, cudaMemcpyHostToDevice), "reference blob upload");
        if (rows <= 24) {
            struct alignas(32) FusedPlan {
                unsigned long long ptr;
                int32_t start[2];
                int32_t ng;
            };
            FusedPlan hp;
            hp.ptr = (unsigned long long) blob0;
            hp.start[0] = 0;
            hp.start[1] = rows;
            hp.ng = 1;
            Dev<FusedPlan> dplan(1);
            dplan.up({hp});
            kg::exl3_expert_grouped(pe.L, &dplan.p->ptr, dplan.p->start, &dplan.p->ng, dident.p,
                                    dtok_all.p + pe.row_off, 1, rows, dx2.p, fused_scr2,
                                    ref_out.p + (size_t) pe.row_off * H, st2, 1, kLimit2);
            check(cudaStreamSynchronize(st2), "reference fused sync");
        } else {
            kg::exl3_dequant_gu_f16(pe.L, blob0, dq_gu2.p, st2);
            kg::exl3_dequant_down_f16(pe.L, blob0, dq_dn2.p, st2);
            gather_f32_to_f16(dx2.p, dtok_all.p + pe.row_off, xq1_2.p, rows, H, st2);
            v.expect(cublasGemmEx(blas2, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, rows, H, &one, dq_gu2.p, CUDA_R_16F, H,
                                  xq1_2.p, CUDA_R_16F, H, &zero, gu2.p, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                     "reference gate/up GEMM");
            swiglu_interleaved_clamped_f16(gu2.p, xq2_2.p, rows, FF, kLimit2, st2);
            v.expect(cublasGemmEx(blas2, CUBLAS_OP_T, CUBLAS_OP_N, H, rows, FF, &one, dq_dn2.p, CUDA_R_16F, FF,
                                  xq2_2.p, CUDA_R_16F, FF, &zero, ref_out.p + (size_t) pe.row_off * H, CUDA_R_32F, H,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
                     "reference down GEMM");
            check(cudaStreamSynchronize(st2), "reference large sync");
        }
        check(cudaFree(blob0), "reference blob free");
    }
    check(cudaStreamSynchronize(st2), "peer reference sync");

    // the second card over the same experts: run() + join() into the main card's row block
    StqPeerPrefill sp;
    StqPeerPrefill::Dims dims;
    dims.main_device = 0;
    dims.peer_device = 1;
    dims.n_embd = H;
    dims.n_ff = FF;
    dims.max_tokens = T2;
    dims.max_rows = total_rows;
    dims.max_blob_bytes = max_blob;
    dims.peer_reserve_bytes = 0;
    dims.enable_reduce = true;
    std::vector<StqPeerPrefill::Expert> pex_meta;
    for (int i = 0; i < 6; ++i) {
        const PE& pe = pes[(size_t) i];
        StqPeerPrefill::Expert xe;
        xe.blob = pex[i].on_peer ? pe.peer_blob : pe.pin_blob;
        xe.on_peer = pex[i].on_peer;
        xe.L = pe.L;
        xe.ebytes = pe.L.bytes;
        xe.tok = pe.tok.data();
        xe.n = pex[i].rows;
        xe.out_off = pe.row_off;
        pex_meta.push_back(xe);
    }
    Dev<uint16_t> dx2_f16((size_t) T2 * H);
    cast_f32_to_f16(dx2.p, dx2_f16.p, (int64_t) T2 * H, st2);
    std::string perr;
    const bool opened = sp.open(dims, perr);
    if (!opened) std::printf("StqPeerPrefill open failed: %s\n", perr.c_str());
    v.expect(opened, "StqPeerPrefill open");
    if (opened) {
        for (int pass = 0; pass < 2; ++pass) {   // a second back-to-back call verifies stream/event reuse
            if (!sp.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, perr)) {
                std::printf("StqPeerPrefill run failed: %s\n", perr.c_str());
                v.expect(false, "StqPeerPrefill run");
                break;
            }
            if (!sp.join(st2, perr)) {
                std::printf("StqPeerPrefill join failed: %s\n", perr.c_str());
                v.expect(false, "StqPeerPrefill join");
                break;
            }
            check(cudaStreamSynchronize(st2), "peer sync");
            const std::vector<float> got = peer_out.down();
            const dstest::Err er = dstest::compare(got, ref_out.down());
            std::printf("stq peer prefill pass %d: max abs %.2e max rel %.2e\n", pass, er.max_abs, er.max_rel);
            v.expect(er.max_abs < 1e-4, "peer rows match the single-card reference");
            v.expect(std::all_of(got.begin(), got.end(), [](float f) { return std::isfinite(f); }),
                     "peer outputs finite");
        }
        // Pre-converted FP16 activation path: cast_f32_to_f16 + StqPeerPrefill::run(..., x_f16)
        // (1) Mixed fused+large falls back cleanly to FP32 x_main and matches reference.
        {
            if (!sp.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, perr, dx2_f16.p) || !sp.join(st2, perr)) {
                v.expect(false, "StqPeerPrefill mixed fallback with x_f16");
            } else {
                check(cudaStreamSynchronize(st2), "peer mixed x_f16 sync");
                const dstest::Err er = dstest::compare(peer_out.down(), ref_out.down());
                std::printf("stq peer prefill mixed+x_f16 fallback: max abs %.2e max rel %.2e\n", er.max_abs, er.max_rel);
                v.expect(er.max_abs < 1e-4, "mixed+x_f16 fallback matches reference");
            }
        }
        // (2) All-large subset takes the half-size FP16 P2P transfer + gather_f16 path and matches bitwise.
        {
            std::vector<StqPeerPrefill::Expert> large_only;
            for (const auto& xe : pex_meta)
                if (xe.n > 24) large_only.push_back(xe);
            Dev<float> peer_large((size_t) total_rows * H);
            check(cudaMemsetAsync(peer_large.p, 0, (size_t) total_rows * H * sizeof(float), st2), "zero peer_large");
            if (!sp.run(dx2.p, T2, kLimit2, large_only, peer_large.p, st2, perr, dx2_f16.p) || !sp.join(st2, perr)) {
                v.expect(false, "StqPeerPrefill all-large FP16 x path");
            } else {
                check(cudaStreamSynchronize(st2), "peer large x_f16 sync");
                const std::vector<float> got_l = peer_large.down();
                const std::vector<float> ref_l = ref_out.down();
                double max_abs = 0.0;
                for (const auto& xe : large_only) {
                    for (int64_t r = 0; r < xe.n; ++r) {
                        for (int c = 0; c < H; ++c) {
                            const size_t idx = (size_t) (xe.out_off + r) * (size_t) H + (size_t) c;
                            max_abs = std::max(max_abs, (double) std::fabs(got_l[idx] - ref_l[idx]));
                        }
                    }
                }
                std::printf("stq peer prefill all-large FP16 x: max abs %.2e\n", max_abs);
                v.expect(max_abs < 1e-4, "all-large FP16 x matches single-card reference");
            }
        }
        // (3) Peer-side weighted-sum reduction + on_main VRAM P2P blob staging + weighted_sum_tokens(..., peer_acc)
        v.expect(sp.has_reduce(), "StqPeerPrefill allocates peer reduction buffer");
        if (sp.has_reduce()) {
            // Experts 0,1,2,4,5 have rows <= 64 < T2 with gcd(13, T2) == 1 -> strictly unique token ids per expert.
            const int red_idx[5] = {0, 1, 2, 4, 5};
            uint8_t* main_blob5 = nullptr;
            check(cudaMalloc(&main_blob5, pes[5].L.bytes), "on_main blob alloc");
            check(cudaMemcpy(main_blob5, pes[5].blob.data(), pes[5].L.bytes, cudaMemcpyHostToDevice), "on_main blob copy");
            std::vector<int32_t> pair_buf;
            std::vector<float> h_w((size_t) total_rows);
            for (int64_t r = 0; r < total_rows; ++r) h_w[(size_t) r] = 0.05f + 0.01f * (float) (r % 17);
            Dev<float> dw_main(h_w), d_peer_acc((size_t) T2 * H);
            std::vector<StqPeerPrefill::Expert> red_ex;
            std::vector<size_t> pair_off;
            for (int idx : red_idx) {
                const PE& pe = pes[(size_t) idx];
                pair_off.push_back(pair_buf.size());
                for (int r = 0; r < pex[idx].rows; ++r) pair_buf.push_back((int32_t) (pe.row_off + r));
            }
            for (size_t k = 0; k < 5; ++k) {
                const int idx = red_idx[k];
                const PE& pe = pes[(size_t) idx];
                StqPeerPrefill::Expert xe;
                if (idx == 5) {
                    xe.blob = main_blob5;
                    xe.on_main = true;
                } else {
                    xe.blob = pex[idx].on_peer ? pe.peer_blob : pe.pin_blob;
                    xe.on_peer = pex[idx].on_peer;
                }
                xe.L = pe.L;
                xe.ebytes = pe.L.bytes;
                xe.tok = pe.tok.data();
                xe.pair = pair_buf.data() + pair_off[k];
                xe.n = pex[idx].rows;
                red_ex.push_back(xe);
            }
            const std::vector<float> ref_rows = ref_out.down();
            std::vector<float> ref_acc((size_t) T2 * H, 0.0f);
            for (int idx : red_idx) {
                const PE& pe = pes[(size_t) idx];
                for (int r = 0; r < pex[idx].rows; ++r) {
                    const float wt = h_w[(size_t) (pe.row_off + r)];
                    const int t = pe.tok[(size_t) r];
                    for (int c = 0; c < H; ++c) {
                        const size_t oi = (size_t) t * H + c;
                        ref_acc[oi] = std::fmaf(wt, ref_rows[(size_t) (pe.row_off + r) * H + c], ref_acc[oi]);
                    }
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                if (!sp.run(dx2.p, T2, kLimit2, red_ex, d_peer_acc.p, st2, perr, dx2_f16.p, dw_main.p, (int) total_rows) ||
                    !sp.join(st2, perr)) {
                    std::printf("StqPeerPrefill reduce pass %d failed: %s\n", pass, perr.c_str());
                    v.expect(false, "StqPeerPrefill reduce path");
                    break;
                }
                check(cudaStreamSynchronize(st2), "peer reduce sync");
                const dstest::Err er = dstest::compare(d_peer_acc.down(), ref_acc);
                std::printf("stq peer prefill reduce+on_main pass %d: max abs %.2e max rel %.2e\n", pass, er.max_abs, er.max_rel);
                v.expect(er.max_abs < 1e-4, "peer reduced accumulator matches reference");
            }
            // Combine peer_acc with weighted_sum_tokens (slot 0 from main ref_out, slot 1 masked -1 for peer)
            std::vector<int32_t> h_map((size_t) T2 * 2, -1);
            std::vector<float> h_ws((size_t) T2 * 2, 0.0f);
            std::vector<float> ref_comb = ref_acc;
            for (int t = 0; t < T2; ++t) {
                h_map[(size_t) t * 2] = t;
                h_ws[(size_t) t * 2] = 0.25f;
                for (int c = 0; c < H; ++c) {
                    const size_t oi = (size_t) t * H + c;
                    ref_comb[oi] = std::fmaf(0.25f, ref_rows[(size_t) t * H + c], ref_comb[oi]);
                }
            }
            Dev<int32_t> d_map(h_map);
            Dev<float> d_ws(h_ws), d_comb((size_t) T2 * H);
            weighted_sum_tokens(ref_out.p, d_map.p, d_ws.p, T2, 2, H, d_comb.p, st2, d_peer_acc.p);
            check(cudaStreamSynchronize(st2), "wsum peer_acc sync");
            const dstest::Err er_c = dstest::compare(d_comb.down(), ref_comb);
            std::printf("weighted_sum_tokens+peer_acc: max abs %.2e max rel %.2e\n", er_c.max_abs, er_c.max_rel);
            v.expect(er_c.max_abs < 1e-4, "weighted_sum_tokens with peer_acc matches reference");
            check(cudaFree(main_blob5), "on_main blob free");
        }
        sp.close();
    }

    // graceful refusal when the peer reserve exceeds the peer card's free VRAM: a clean false, no leak
    {
        size_t free_b = 0, tot_b = 0;
        check(cudaSetDevice(1), "set device 1");
        check(cudaMemGetInfo(&free_b, &tot_b), "peer mem info");
        check(cudaSetDevice(0), "set device 0");
        StqPeerPrefill sp2;
        StqPeerPrefill::Dims d2 = dims;
        d2.peer_reserve_bytes = (uint64_t) free_b + (1ull << 30);
        std::string e2;
        v.expect(!sp2.open(d2, e2), "open refuses when the peer reserve exceeds free VRAM");
        v.expect(!sp2.is_open(), "refused open leaves the instance closed");
        sp2.close();   // a clean no-op on a refused open
        std::string e3;
        d2.peer_reserve_bytes = 0;
        d2.enable_reduce = false;
        v.expect(sp2.open(d2, e3), "the refused instance opens cleanly afterwards");
        v.expect(!sp2.has_reduce(), "enable_reduce=false skips peer reduction buffer");
        sp2.close();

        // Tight peer VRAM between FP16-x and FP32-x footprints: declines without allow_fp16_x, opens in fp16_x_only
        // mode with allow_fp16_x, rejects null x_f16, and matches the single-card reference.
        prefillp::StqPeerDims pd{H, FF, T2, total_rows, max_blob,
                                 kg::exl3_expert_scratch_bytes(prefillp::kStqPeerFusedRows, H, FF), 64};
        const uint64_t fp32 = prefillp::stq_peer_footprint(pd, prefillp::kStqPeerMinChunkRows, false, false);
        const uint64_t fp16 = prefillp::stq_peer_footprint(pd, prefillp::kStqPeerMinChunkRows, false, true);
        if (free_b > fp32 + prefillp::kStqPeerSlackBytes) {
            StqPeerPrefill::Dims dt = dims;
            dt.enable_reduce = false;
            dt.peer_reserve_bytes = (uint64_t) free_b - (fp16 + prefillp::kStqPeerSlackBytes + (fp32 - fp16) / 2);
            dt.allow_fp16_x = false;
            std::string et;
            v.expect(!sp2.open(dt, et), "tight peer VRAM refuses without allow_fp16_x");
            dt.allow_fp16_x = true;
            const bool ok_f16 = sp2.open(dt, et);
            v.expect(ok_f16 && sp2.fp16_x_only(), "tight peer VRAM opens in fp16_x_only mode");
            if (ok_f16) {
                v.expect(!sp2.run(dx2.p, T2, kLimit2, pex_meta, peer_out.p, st2, et, nullptr),
                         "fp16_x_only rejects null x_f16_main");
                Dev<float> f16_out((size_t) total_rows * H);
                check(cudaMemsetAsync(f16_out.p, 0, (size_t) total_rows * H * sizeof(float), st2), "zero f16_out");
                if (!sp2.run(dx2.p, T2, kLimit2, pex_meta, f16_out.p, st2, et, dx2_f16.p) || !sp2.join(st2, et)) {
                    v.expect(false, "fp16_x_only run");
                } else {
                    check(cudaStreamSynchronize(st2), "peer fp16_x_only sync");
                    const std::vector<float> got_f = f16_out.down(), ref_f = ref_out.down();
                    double large_max = 0.0;
                    for (const auto& xe : pex_meta)
                        if (xe.n > 24)
                            for (int64_t r = 0; r < xe.n; ++r)
                                for (int c = 0; c < H; ++c)
                                    large_max = std::max(large_max, (double) std::fabs(
                                        got_f[(size_t) (xe.out_off + r) * H + c] -
                                        ref_f[(size_t) (xe.out_off + r) * H + c]));
                    std::printf("stq peer prefill fp16_x_only (tight VRAM): large max abs %.2e\n", large_max);
                    v.expect(large_max < 1e-4, "fp16_x_only large experts match single-card reference");
                    v.expect(std::all_of(got_f.begin(), got_f.end(), [](float f) { return std::isfinite(f); }),
                             "fp16_x_only outputs finite");
                }
                sp2.close();
            }
        }
    }

    for (PE& pe : pes) {
        if (pe.peer_blob) {
            check(cudaSetDevice(1), "set device 1");
            check(cudaFree((void*) pe.peer_blob), "peer blob free");
        }
        if (pe.pin_blob) cudaFreeHost((void*) pe.pin_blob);
    }
    check(cudaSetDevice(0), "set device 0");
    cudaFree(fused_scr2);
    v.expect(cublasDestroy(blas2) == CUBLAS_STATUS_SUCCESS, "cublasDestroy");
    check(cudaStreamDestroy(st2), "peer test stream destroy");
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return 77;
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(41);
    // the Engram projection is the main card's dense work; on an older card (the sm_89 peer of a -DPEER_ADA=ON build)
    // only the expert checks below run, the work such a peer is given
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "device properties");
    if (prop.major >= 12)
        test_engram_dense_rows(v, st);
    else
        std::printf("engram: skipped on sm_%d%d (main-card work)\n", prop.major, prop.minor);

    ExpertLayer el;
    el.gu_type = el.d_type = GGML_TYPE_NVFP4;
    const kg::NativeExpertLayout L = kg::native_expert_layout(el.gu_type, el.d_type, H, FF);
    el.blob_bytes = L.bytes;
    const size_t stride = staged_stride(el);
    v.expect(stride % 36 == 0 && stride >= L.bytes, "the staging stride steps in whole NVFP4 blocks");
    std::vector<Expert> ex;
    for (int b = 0; b < NB; ++b) ex.push_back(make_expert(rng));
    std::vector<uint8_t> staged(stride * NB, 0);
    for (int b = 0; b < NB; ++b) std::memcpy(staged.data() + stride * b, ex[(size_t) b].blob.data(), L.bytes);
    dstest::test_cpu_rows(v, st, H, FF, kLimit, staged.data(), stride);
    Dev<uint8_t> blobs(staged);

    // rows per expert (expert 2 takes none), tokens in a mixed order
    const int rows_of[NB] = {3, 5, 0, 1, 7};
    std::vector<int32_t> tok, bounds{0};
    for (int b = 0; b < NB; ++b) {
        for (int i = 0; i < rows_of[b]; ++i) tok.push_back((int32_t) ((b * 3 + i * 5) % T));
        bounds.push_back((int32_t) tok.size());
    }
    const int rows = (int) tok.size();
    const int max_rows = *std::max_element(rows_of, rows_of + NB);
    const std::vector<float> x = dstest::randn((size_t) T * H, 7);
    Dev<float> dx(x), gu((size_t) rows * 2 * FF), h((size_t) rows * FF), out((size_t) rows * H);
    Dev<int32_t> dtok(tok), dbounds(bounds);
    std::vector<int32_t> ident_h((size_t) rows);
    for (int i = 0; i < rows; ++i) ident_h[(size_t) i] = i;
    Dev<int32_t> ident(ident_h);
    Dev<uint8_t> xq1(mmq::q8_bytes(rows, H)), xq2(mmq::q8_bytes(rows, FF));
    mmq::Context ctx;
    mmq::load(el.gu_type, 2 * FF);
    mmq::load(el.d_type, H);

    // prefill_ffn's sequence
    auto chain = [&](void* s) {
        mmq::quantize(dx.p, dtok.p, xq1.p, el.gu_type, H, H, rows, s);
        mmq::Product p;
        p.w = blobs.p;
        p.type = el.gu_type;
        p.w_rows = 2 * FF;
        p.w_cols = H;
        p.expert_bytes = stride;
        p.n = NB;
        p.xq = xq1.p;
        p.bounds = dbounds.p;
        p.ids = ident.p;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu.p;
        p.ld_dst = p.w_rows;
        ctx.run(p, s);
        ExpertTails tails;
        tails.blobs = blobs.p;
        tails.stride = stride;
        tails.tail_off = L.bytes - 16;
        tails.bounds = dbounds.p;
        tails.n = NB;
        swiglu_split_clamped(gu.p, h.p, rows, FF, kLimit, s, &tails);
        mmq::quantize(h.p, nullptr, xq2.p, el.d_type, FF, FF, rows, s);
        mmq::Product d = p;
        d.w = blobs.p + L.down_off;
        d.type = el.d_type;
        d.w_rows = H;
        d.w_cols = FF;
        d.xq = xq2.p;
        d.dst = out.p;
        d.ld_dst = H;
        ctx.run(d, s);
    };
    chain(st);
    check(cudaStreamSynchronize(st), "chain");
    const std::vector<float> got = out.down();

    // the decode path's grouped kernel on the same blobs and tokens
    std::vector<unsigned long long> gptr;
    std::vector<int32_t> gstart{0}, gdst, gtok;
    for (int b = 0; b < NB; ++b) {
        if (!rows_of[b]) continue;
        gptr.push_back((unsigned long long) (blobs.p + stride * b));
        for (int i = bounds[(size_t) b]; i < bounds[(size_t) b + 1]; ++i) {
            gdst.push_back(i);
            gtok.push_back(tok[(size_t) i]);
        }
        gstart.push_back((int32_t) gdst.size());
    }
    const int32_t ng = (int32_t) gptr.size();
    Dev<unsigned long long> dptr(gptr);
    Dev<int32_t> dstart(gstart), ddst(gdst), dgtok(gtok), dng(std::vector<int32_t>{ng});
    Dev<uint8_t> xq(kg::native_q8_1_bytes(H, T)), scr(kg::native_expert_scratch_bytes(rows, FF));
    Dev<float> dout((size_t) rows * H);
    kg::quantize_q8_1_rows(dx.p, T, H, xq.p, st);
    kg::native_expert_grouped_clamped(L, kLimit, dptr.p, dstart.p, dng.p, ddst.p, dgtok.p, ng, rows, xq.p, scr.p, dout.p, st);
    check(cudaStreamSynchronize(st), "decode");
    const std::vector<float> dec = dout.down();

    std::vector<double> ref((size_t) rows * H);
    for (int b = 0; b < NB; ++b)
        for (int i = bounds[(size_t) b]; i < bounds[(size_t) b + 1]; ++i) {
            const std::vector<double> r = ref_expert(ex[(size_t) b], x.data() + (size_t) tok[(size_t) i] * H);
            std::copy(r.begin(), r.end(), ref.begin() + (size_t) i * H);
        }
    const dstest::Err e_ref = dstest::compare(got, ref), e_dec = dstest::compare(got, dec), d_ref = dstest::compare(dec, ref);
    std::printf("NVFP4 prompt experts (%d rows, %d experts, one without rows) vs double: rel RMS %.2e max abs %.2e max rel %.2e\n",
                rows, NB, e_ref.rms_rel, e_ref.max_abs, e_ref.max_rel);
    std::printf("NVFP4 prompt experts vs the decode grouped kernel: rel RMS %.2e max abs %.2e; decode vs double: rel RMS %.2e\n",
                e_dec.rms_rel, e_dec.max_abs, d_ref.rms_rel);
    v.expect(e_ref.rms_rel < 2.5e-2, "prompt NVFP4 experts against the double reference");
    v.expect(e_dec.rms_rel < 3e-2, "prompt NVFP4 experts against the decode path");
    v.expect(std::all_of(got.begin(), got.end(), [](float f) { return std::isfinite(f); }), "finite outputs");

    // the limit binds: the tail-scaled gate/up of some rows pass it
    {
        const std::vector<float> g = gu.down();
        size_t over = 0;
        for (int b = 0; b < NB; ++b) {
            float sc[2];
            std::memcpy(sc, ex[(size_t) b].blob.data() + L.bytes - 16, 8);
            for (int i = bounds[(size_t) b]; i < bounds[(size_t) b + 1]; ++i)
                for (int k = 0; k < FF; ++k)
                    over += g[(size_t) i * 2 * FF + k] * sc[0] > kLimit || std::fabs(g[(size_t) i * 2 * FF + FF + k] * sc[1]) > kLimit;
        }
        std::printf("values past the SwiGLU limit: %zu of %d\n", over, rows * FF);
        v.expect(over > 0, "the SwiGLU limit binds in the test");
    }

    // without tails: the plain clamped SwiGLU, against a float CPU reference
    {
        const std::vector<float> gin = dstest::randn((size_t) rows * 2 * FF, 9, 6.f);
        Dev<float> dgu(gin), dh((size_t) rows * FF);
        swiglu_split_clamped(dgu.p, dh.p, rows, FF, kLimit, st);
        check(cudaStreamSynchronize(st), "swiglu");
        const std::vector<float> hg = dh.down();
        std::vector<double> hr((size_t) rows * FF);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < FF; ++k) {
                const double g = std::min((double) gin[(size_t) r * 2 * FF + k], (double) kLimit);
                const double u = std::max(std::min((double) gin[(size_t) r * 2 * FF + FF + k], (double) kLimit), -(double) kLimit);
                hr[(size_t) r * FF + k] = g / (1.0 + std::exp(-g)) * u;
            }
        const dstest::Err e = dstest::compare(hg, hr);
        std::printf("clamped SwiGLU without tails vs double: max rel %.2e\n", e.max_rel);
        v.expect(e.max_rel < 1e-5, "clamped SwiGLU without tails");
    }

    // zero-copy w_ptrs + single-pass quantize/gather_q8 + fused swiglu_clamped_quantize: bitwise identical to baseline chain
    {
        std::vector<const void*> w_gu_h((size_t) NB), w_dn_h((size_t) NB);
        for (int b = 0; b < NB; ++b) {
            w_gu_h[(size_t) b] = blobs.p + stride * (size_t) b;
            w_dn_h[(size_t) b] = blobs.p + stride * (size_t) b + L.down_off;
        }
        Dev<const void*> dw_gu(w_gu_h), dw_dn(w_dn_h);
        Dev<uint8_t> xq_tok(mmq::q8_bytes(T, H)), xq1_zc(mmq::q8_bytes(rows, H)), xq2_zc(mmq::q8_bytes(rows, FF));
        Dev<float> gu_zc((size_t) rows * 2 * FF), out_zc((size_t) rows * H);
        mmq::quantize(dx.p, nullptr, xq_tok.p, el.gu_type, H, H, T, st);
        mmq::gather_q8(xq_tok.p, T, dtok.p, xq1_zc.p, rows, H, st);
        mmq::Product p;
        p.w_ptrs = dw_gu.p;
        p.type = el.gu_type;
        p.w_rows = 2 * FF;
        p.w_cols = H;
        p.expert_bytes = stride;
        p.n = NB;
        p.xq = xq1_zc.p;
        p.bounds = dbounds.p;
        p.ids = ident.p;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_zc.p;
        p.ld_dst = p.w_rows;
        ctx.run(p, st);
        mmq::ClampedTails ct;
        ct.ptrs = reinterpret_cast<const uint8_t* const*>(dw_gu.p);
        ct.tail_off = L.bytes - 16;
        ct.bounds = dbounds.p;
        ct.n = NB;
        mmq::swiglu_clamped_quantize(gu_zc.p, nullptr, xq2_zc.p, el.d_type, rows, FF, kLimit, st, &ct);
        mmq::Product d = p;
        d.w_ptrs = dw_dn.p;
        d.type = el.d_type;
        d.w_rows = H;
        d.w_cols = FF;
        d.xq = xq2_zc.p;
        d.dst = out_zc.p;
        d.ld_dst = H;
        ctx.run(d, st);
        check(cudaStreamSynchronize(st), "zero-copy fused chain");
        const std::vector<float> got_zc = out_zc.down();
        const bool same_bits = std::memcmp(got_zc.data(), got.data(), got.size() * sizeof(float)) == 0;
        const dstest::Err e_zc = dstest::compare(got_zc, got);
        const dstest::Err e_zc_ref = dstest::compare(got_zc, ref);
        std::printf("zero-copy w_ptrs + fused swiglu_clamped_quantize vs baseline: %s (max abs %.2e max rel %.2e); vs double: rel RMS %.2e\n",
                    same_bits ? "bitwise identical" : "differs", e_zc.max_abs, e_zc.max_rel, e_zc_ref.rms_rel);
        v.expect(same_bits, "zero-copy fused chain matches baseline bitwise");

        // tail_blobs (non-ptrs fallback) produces identical quantized bytes to tail_ptrs (compare written payload, excluding guard tail)
        const size_t q8_ff_used = mmq::q8_bytes(rows, FF) - mmq::q8_bytes(0, FF);
        Dev<uint8_t> xq2_blobs(mmq::q8_bytes(rows, FF));
        mmq::ClampedTails ctb;
        ctb.blobs = blobs.p;
        ctb.stride = stride;
        ctb.tail_off = L.bytes - 16;
        ctb.bounds = dbounds.p;
        ctb.n = NB;
        mmq::swiglu_clamped_quantize(gu_zc.p, nullptr, xq2_blobs.p, el.d_type, rows, FF, kLimit, st, &ctb);
        check(cudaStreamSynchronize(st), "fused tail_blobs");
        const std::vector<uint8_t> q_ptrs = xq2_zc.down(), q_blobs = xq2_blobs.down();
        const bool blobs_same = std::memcmp(q_ptrs.data(), q_blobs.data(), q8_ff_used) == 0;
        std::printf("fused swiglu_clamped_quantize tail_blobs vs tail_ptrs: %s\n",
                    blobs_same ? "bitwise identical" : "differs");
        v.expect(blobs_same, "fused swiglu_clamped_quantize tail_blobs matches tail_ptrs bitwise");

        // separate gate/up (up != nullptr, no tails — shared FFN path) matches 2-step swiglu + quantize bitwise
        {
            const std::vector<float> g_sep = dstest::randn((size_t) rows * FF, 17, 6.f);
            const std::vector<float> u_sep = dstest::randn((size_t) rows * FF, 19, 6.f);
            std::vector<float> gu_split((size_t) rows * 2 * FF);
            for (int r = 0; r < rows; ++r) {
                std::memcpy(&gu_split[(size_t) r * 2 * FF], &g_sep[(size_t) r * FF], (size_t) FF * 4);
                std::memcpy(&gu_split[(size_t) r * 2 * FF + FF], &u_sep[(size_t) r * FF], (size_t) FF * 4);
            }
            Dev<float> dg_sep(g_sep), du_sep(u_sep), dgu_split(gu_split), dh_sep((size_t) rows * FF);
            Dev<uint8_t> xq_ref(mmq::q8_bytes(rows, FF)), xq_sep(mmq::q8_bytes(rows, FF));
            swiglu_split_clamped(dgu_split.p, dh_sep.p, rows, FF, kLimit, st);
            mmq::quantize(dh_sep.p, nullptr, xq_ref.p, el.d_type, FF, FF, rows, st);
            mmq::swiglu_clamped_quantize(dg_sep.p, du_sep.p, xq_sep.p, el.d_type, rows, FF, kLimit, st);
            check(cudaStreamSynchronize(st), "fused separate gate/up");
            const std::vector<uint8_t> q_ref = xq_ref.down(), q_sep = xq_sep.down();
            const bool sep_same = std::memcmp(q_ref.data(), q_sep.data(), q8_ff_used) == 0;
            std::printf("fused swiglu_clamped_quantize (up != nullptr, no tails) vs 2-step: %s\n",
                        sep_same ? "bitwise identical" : "differs");
            v.expect(sep_same, "fused separate gate/up matches 2-step bitwise");
        }

        // batch-width and token-position invariance: per-expert 1-row launch and reversed row order match multi-row output
        {
            bool pos_same = true;
            std::vector<int32_t> rev_tok = tok;
            for (int b = 0; b < NB; ++b)
                std::reverse(rev_tok.begin() + bounds[(size_t) b], rev_tok.begin() + bounds[(size_t) b + 1]);
            Dev<int32_t> drev_tok(rev_tok);
            Dev<uint8_t> xq1_rev(mmq::q8_bytes(rows, H)), xq2_rev(mmq::q8_bytes(rows, FF));
            Dev<float> gu_rev((size_t) rows * 2 * FF), out_rev((size_t) rows * H);
            mmq::gather_q8(xq_tok.p, T, drev_tok.p, xq1_rev.p, rows, H, st);
            mmq::Product pr = p;
            pr.xq = xq1_rev.p;
            pr.dst = gu_rev.p;
            ctx.run(pr, st);
            mmq::swiglu_clamped_quantize(gu_rev.p, nullptr, xq2_rev.p, el.d_type, rows, FF, kLimit, st, &ct);
            mmq::Product dr = d;
            dr.xq = xq2_rev.p;
            dr.dst = out_rev.p;
            ctx.run(dr, st);
            check(cudaStreamSynchronize(st), "reversed zero-copy chain");
            const std::vector<float> got_rev = out_rev.down();
            for (int b = 0; b < NB; ++b) {
                const int b0 = bounds[(size_t) b], b1 = bounds[(size_t) b + 1];
                for (int i = b0; i < b1; ++i) {
                    const int ri = b0 + (b1 - 1 - i);
                    pos_same = pos_same &&
                               std::memcmp(&got_rev[(size_t) ri * H], &got_zc[(size_t) i * H], (size_t) H * 4) == 0;
                }
            }
            // single-row launch (width=1) for one row of expert 0 must match its row inside the multi-row batch
            const std::vector<int32_t> b1_h{0, 1};
            const std::vector<int32_t> t1_h{tok[0]};
            Dev<int32_t> db1(b1_h), dt1(t1_h);
            Dev<uint8_t> xq1_s(mmq::q8_bytes(1, H)), xq2_s(mmq::q8_bytes(1, FF));
            Dev<float> gu_s((size_t) 2 * FF), out_s((size_t) H);
            mmq::gather_q8(xq_tok.p, T, dt1.p, xq1_s.p, 1, H, st);
            mmq::Product ps = p;
            ps.n = 1;
            ps.xq = xq1_s.p;
            ps.bounds = db1.p;
            ps.total_rows = 1;
            ps.max_rows = 1;
            ps.dst = gu_s.p;
            ctx.run(ps, st);
            mmq::ClampedTails cts = ct;
            cts.bounds = db1.p;
            cts.n = 1;
            mmq::swiglu_clamped_quantize(gu_s.p, nullptr, xq2_s.p, el.d_type, 1, FF, kLimit, st, &cts);
            mmq::Product ds = d;
            ds.n = 1;
            ds.xq = xq2_s.p;
            ds.bounds = db1.p;
            ds.total_rows = 1;
            ds.max_rows = 1;
            ds.dst = out_s.p;
            ctx.run(ds, st);
            check(cudaStreamSynchronize(st), "single-row zero-copy chain");
            const std::vector<float> got_s = out_s.down();
            const dstest::Err e_w1 = dstest::compare(got_s, std::vector<float>(got_zc.begin(), got_zc.begin() + H));
            std::printf("zero-copy position invariance (reversed order): %s; width=1 vs batch rel RMS %.2e max abs %.2e max rel %.2e\n",
                        pos_same ? "bitwise identical" : "differs", e_w1.rms_rel, e_w1.max_abs, e_w1.max_rel);
            v.expect(pos_same, "zero-copy chain position invariance");
            v.expect(e_w1.rms_rel < 1e-5 && e_w1.max_abs < 1e-4, "zero-copy chain width=1 vs batch");
        }

        // Engram GPU dequant parity: iq_dequant_f32 vs CPU engram_row_f32 for all GPU-supported Engram row types
        {
            constexpr int kERows = 8, kECols = 256;
            const std::vector<float> src_f = dstest::randn((size_t) kERows * kECols, 29, 1.f);
            bool engram_ok = true;
            for (int et : {kEngramQ5K, kEngramQ6K, kEngramIq4Nl, kEngramMxfp4}) {
                if (!kg::embed_type_supported(et)) continue;
                const size_t rb = engram_row_bytes(et, kECols);
                const auto* tr = ggml_get_type_traits((ggml_type) et);
                std::vector<uint8_t> raw_h((size_t) kERows * rb);
                if (tr && tr->from_float_ref) {
                    for (int r = 0; r < kERows; ++r)
                        tr->from_float_ref(src_f.data() + (size_t) r * kECols, raw_h.data() + (size_t) r * rb, kECols);
                } else {
                    // IQ4_NL has no from_float_ref: synthesize random valid 18-byte blocks (finite FP16 d + 16 nibble bytes)
                    std::mt19937 erng(42 + (uint32_t) et);
                    for (uint8_t& b : raw_h) b = (uint8_t) (erng() & 0xffu);
                    const EngramBlock eb = engram_block(et);
                    for (size_t off = 0; off + eb.bytes <= raw_h.size(); off += eb.bytes) {
                        const uint16_t d = (uint16_t) (((erng() & 1u) ? 0x8000u : 0x0000u) | 0x2c00u | (erng() & 0x3ffu));
                        std::memcpy(raw_h.data() + off, &d, 2);
                    }
                }
                std::vector<float> cpu_f((size_t) kERows * kECols);
                for (int r = 0; r < kERows; ++r)
                    engram_row_f32(et, kECols, raw_h.data() + (size_t) r * rb, cpu_f.data() + (size_t) r * kECols);
                Dev<uint8_t> draw(raw_h);
                Dev<float> dgpu((size_t) kERows * kECols);
                kg::iq_dequant_f32(et, draw.p, (int64_t) kERows * kECols, dgpu.p, st);
                check(cudaStreamSynchronize(st), "engram iq_dequant_f32");
                const dstest::Err ee = dstest::compare(dgpu.down(), cpu_f);
                engram_ok = engram_ok && ee.max_abs < 1e-6;
                std::printf("engram GPU dequant type %2d vs engram_row_f32: max abs %.2e max rel %.2e\n", et, ee.max_abs,
                            ee.max_rel);
            }
            v.expect(engram_ok, "engram GPU iq_dequant_f32 matches engram_row_f32");
        }

        dstest::bench_line("fused swiglu_clamped_quantize with tails, 16 rows", dstest::bench_stream_us([&](void* s) {
            mmq::swiglu_clamped_quantize(gu_zc.p, nullptr, xq2_zc.p, el.d_type, rows, FF, kLimit, s, &ct);
        }), (double) rows * 2 * FF * 4 + (double) mmq::q8_bytes(rows, FF));
    }

    dstest::bench_line("NVFP4 prompt chain, 16 rows", dstest::bench_stream_us(chain, 50),
                       (double) (NB - 1) * (double) L.bytes);
    {
        ExpertTails tails;
        tails.blobs = blobs.p;
        tails.stride = stride;
        tails.tail_off = L.bytes - 16;
        tails.bounds = dbounds.p;
        tails.n = NB;
        dstest::bench_line("swiglu with tails, 16 rows", dstest::bench_stream_us([&](void* s) {
            swiglu_split_clamped(gu.p, h.p, rows, FF, kLimit, s, &tails);
        }), (double) rows * 3 * FF * 4);
    }
    test_stq_peer_prefill(v);
    // Bitwise 0-ULP parity + microbench: cast_f32_to_f16 + gather_f16 vs gather_f32_to_f16 (aligned + unaligned)
    {
        for (int n_dim : {5120, 5123}) {
            const int T_g = 256, R_g = 512;
            const std::vector<float> xh = dstest::randn((size_t) T_g * (size_t) n_dim, 77 + n_dim, 1.5f);
            std::vector<int32_t> tokh((size_t) R_g);
            for (int r = 0; r < R_g; ++r) tokh[(size_t) r] = (r * 37 + 11) % T_g;
            Dev<float> dx_g(xh);
            Dev<int32_t> dtok_g(tokh);
            Dev<uint16_t> dx_f16((size_t) T_g * (size_t) n_dim), d_ref((size_t) R_g * (size_t) n_dim),
                d_got((size_t) R_g * (size_t) n_dim);
            gather_f32_to_f16(dx_g.p, dtok_g.p, d_ref.p, R_g, n_dim, st);
            cast_f32_to_f16(dx_g.p, dx_f16.p, (int64_t) T_g * (int64_t) n_dim, st);
            gather_f16(dx_f16.p, dtok_g.p, d_got.p, R_g, n_dim, st);
            check(cudaStreamSynchronize(st), "cast+gather_f16 sync");
            const std::vector<uint16_t> ref_bits = d_ref.down(), got_bits = d_got.down();
            size_t diffs = 0;
            for (size_t i = 0; i < ref_bits.size(); ++i)
                if (ref_bits[i] != got_bits[i]) ++diffs;
            std::printf("cast_f32_to_f16 + gather_f16 (n=%d): %zu bitwise diffs\n", n_dim, diffs);
            v.expect(diffs == 0, "cast_f32_to_f16 + gather_f16 is 0-ULP bitwise identical to gather_f32_to_f16");
            if (n_dim == 5120) {
                const double us_old = dstest::bench_stream_us(
                    [&](void* s) { gather_f32_to_f16(dx_g.p, dtok_g.p, d_ref.p, R_g, n_dim, s); }, 100);
                const double us_new = dstest::bench_stream_us(
                    [&](void* s) { gather_f16(dx_f16.p, dtok_g.p, d_got.p, R_g, n_dim, s); }, 100);
                dstest::bench_line("gather_f32_to_f16 (512x5120)", us_old, (double) R_g * n_dim * 6.0);
                dstest::bench_line("gather_f16        (512x5120)", us_new, (double) R_g * n_dim * 4.0);
            }
        }
    }
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
