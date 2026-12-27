// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "xolotl/core/on_device.hpp"
#include "xolotl/model/beside.hpp"
#include "xolotl/kernels/ablation.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/dequant_bf16.hpp"
#include "xolotl/kernels/window_gemm.hpp"
#include "xolotl/prefill/fp4_dense.hpp"
#include "models/museglimmer/exl3_mat.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace xolotl::models::museglimmer {

namespace wg = xolotl::kernels::wgemm;
namespace bk = xolotl::kernels;
namespace fp4d = xolotl::prefill::fp4_dense;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter) {
    const size_t C = (size_t) prompt_chunk(g), E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * kChunk);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    if (g.native) {
        gate_ = c.take<float>(C * F), up_ = c.take<float>(C * F), hidden_ = c.take<float>(C * F);
        q8_ = c.take<uint8_t>(prefill::mmq::q8_bytes(C, std::max({F, E, qd})));
        ids_ = c.take<int32_t>((g.hierarchical ? 2 : 1) * C + 1), bounds_ = c.take<int32_t>(2);
        if (g.exl3) win_ = c.take<int32_t>(3 * (kRows + 1));
        if (g.exl3) {   // one matrix decoded (int8, or fp16 for the attention's), its rotated rows and its raw products
            x3_.w = c.take<uint8_t>(std::max(E * F, 2 * E * qd)), x3_.xr = c.take<uint16_t>(C * F), x3_.x8 = c.take<int8_t>(C * F);
            x3_.z = c.take<int32_t>(C * F), x3_.scale = c.take<float>(C);
        }
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(2);
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (x3_.blas) cublasDestroy((cublasHandle_t) x3_.blas);
    if (base_ && !m_->shared_region()) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (m.geo().native) {
        mmq_ = std::make_unique<prefill::mmq::Context>();
        if (!mmq_->reserve_fixup()) {
            err = "cannot reserve GGUF prompt MMQ workspace";
            return false;
        }
        cublasHandle_t h = nullptr;
        if (m.geo().exl3 && cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the EXL3 prompt path";
            return false;
        }
        x3_.blas = h;
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_ || m_->shared_region()) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    Carve c;
    layout(c, m_->geo(), use_draft);
    base_ = m_->shared_region();
    if (!base_ && cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft);
    if (win_) {
        int32_t t[3 * (kRows + 1)];
        for (int r = 0; r <= kRows; ++r) t[r] = r, t[kRows + 1 + 2 * r] = 0, t[kRows + 2 + 2 * r] = r;
        if (cudaMemcpy(win_, t, sizeof(t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot write the window products' tables";
            return false;
        }
    }
    if (zero_) {
        const float constants[] = {0.f, 1.f};
        if (cudaMemcpy(zero_, constants, sizeof(constants), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot initialize drafter scalars";
            return false;
        }
    }
    return true;
}

void PromptPath::window_product(const Mat& m, const void* act, float* y, int rows, cudaStream_t st) {
    namespace mmq = prefill::mmq;
    float* x = hidden_;   // [kChunk][n_ff], the widest activation
    bk::to_f32(static_cast<const uint16_t*>(act), x, m.K * rows, st);
    mmq::quantize(x, nullptr, q8_, m.type, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w, p.type = m.type, p.w_rows = m.rows, p.w_cols = m.K;
    p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.K);
    p.n = 1, p.xq = q8_, p.bounds = win_ + kRows + 1 + 2 * rows, p.ids = win_, p.total_rows = p.max_rows = rows;
    p.dst = y, p.ld_dst = m.rows;
    mmq_->run(p, st);
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embedding_rows(em, io_, rows, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    const uint16_t* wb = wb_;
    if (w.type == 30) wb = reinterpret_cast<const uint16_t*>(w.w);
    else if (w.native()) bk::dequant_bf16(w.type, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.native() ? zero_ + 1 : w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    // Keep a split GGUF prompt on the same MMQ tiles and split-K boundaries. Rotate the
    // gather and scatter together so each position retains its column in the original chunk.
    const int grid = g.hierarchical ? prompt_chunk(g) : rows;
    const int shift = (int) (pos0 % grid);
    int32_t* ids = ids_;
    if (g.native) {
        prefill::mmq::iota(ids_, grid + 1, st);
        if (g.hierarchical && shift) {
            prefill::mmq::iota(ids_ + grid, grid + 1, st);
            ids += grid - shift;
        }
        cudaMemsetAsync(bounds_, 0, sizeof(int32_t), st);
        cudaMemcpyAsync(bounds_ + 1, ids_ + (ids == ids_ ? grid : 2 * grid), sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    }
    const auto mul = [&](const Mat& mat, float* x, float* y, int64_t ld) {
        if (mat.exl3()) return exl3_prompt_product(mat, x, y, ld, rows, x3_, st);
        // BF16 and scaled NVFP4 need packed rows. Q/G/K/V share a wider row before the MLP uses gate_.
        const bool packed = mat.type == 30 || mat.gguf_scale != 1.0f;
        float* dst = packed && ld != mat.rows ? gate_ : y;
        if (mat.type == 30) {
            bk::bf16_rows_dot(x, reinterpret_cast<const uint16_t*>(mat.w), dst, rows, mat.rows, mat.K, st);
        } else {
            namespace mmq = prefill::mmq;
            if (grid > rows) cudaMemsetAsync(x + rows * mat.K, 0, (grid - rows) * mat.K * sizeof(float), st);
            mmq::quantize(x, ids == ids_ ? nullptr : ids, q8_, mat.type, mat.K, mat.K, grid, st);
            mmq::Product p;
            p.w = mat.w, p.type = mat.type, p.w_rows = mat.rows, p.w_cols = mat.K;
            p.expert_bytes = mmq::matrix_bytes(mat.type, mat.rows, mat.K);
            p.n = 1, p.xq = q8_, p.bounds = bounds_, p.ids = ids, p.total_rows = p.max_rows = grid;
            p.dst = dst, p.ld_dst = packed ? mat.rows : ld;
            mmq_->run(p, st);
            if (mat.gguf_scale != 1.0f) bk::scale_inplace(dst, rows * mat.rows, mat.gguf_scale, st);
        }
        if (dst != y) {
            const size_t width = mat.rows * sizeof(float);
            if (cudaMemcpy2DAsync(y, ld * sizeof(float), dst, width, width, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                throw std::runtime_error("museglimmer prompt: failed to interleave attention rows");
        }
    };
    const auto attn_input = [&](int l) {
        if (g.native) bk::rms_norm_rows(x_, m.layer(l).attn_norm, tmp_, rows, E, g.rms_eps, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the attention's products W4A4: their inputs (the normed residual, from the layer before; the gated attention)
        // rounded to NVFP4 with per-token scales
        if (g.native) {
            mul(w.q, tmp_, qg_, QG);
            mul(w.attn_gate, tmp_, qg_ + qd, QG);
            mul(w.k, tmp_, qg_ + 2 * qd, QG);
            mul(w.v, tmp_, qg_ + 2 * qd + kd, QG);
        } else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        if (g.hierarchical && !s.window)
            zha::attend(m.hierarchy()[l], {pos, a.q, s.n_head, 1.f, a.out, nullptr, nullptr, nullptr,
                                           a.gate, a.ld_gate}, rows, st);
        else
            attn_prompt(a, rows, st);
        if (g.native) mul(w.o, att_, tmp_, E);
        else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        const bk::Abl ab = abl_on_ ? m.ablation(l) : bk::Abl{};
        // a write y whose layer is ablated: its norm into `t`, the projection, then the residual
        const auto add_ablated = [&](const float* y, const float* norm, float* t, float s1) {
            bk::rms_norm_rows(y, norm, t, rows, E, g.post_eps, st);
            bk::abl_project(t, nullptr, rows, E, ab.q, ab.k, s1, st);
            bk::add_scaled(x_, t, nullptr, (int64_t) rows * E, st);
        };
        if (ab.k > 0) add_ablated(tmp_, w.post_attn, mlp_, ab.s0);
        else add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP W4A4 as the release's recipe runs it: its input and the SwiGLU rounded to NVFP4 with the release's
        // static activation scales, gate and up in one product, their SwiGLU in fp32 rounded once
        if (g.native) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            mul(w.gate, tmp_, gate_, F);
            mul(w.up, tmp_, up_, F);
            bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, rows, F, F, st);
            mul(w.down, hidden_, mlp_, E);
        } else {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        }
        if (ab.k > 0) add_ablated(mlp_, w.post_ffw, tmp_, ab.s1);
        else {
            FfnEnd fe;
            fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
            ffn_end(fe, rows, E, st);
        }
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace xolotl::models::museglimmer
