// src/models/qwen4exp/kernels/verify_kernels.cu - see include/xolotl/models/qwen4exp/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "resident_plan.cuh"
#include "xolotl/kernels/gdn_commit.cuh"
#include "xolotl/kernels/wait_abort.hpp"
#include "xolotl/kernels/dp4a.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/core/draft_cum.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "xolotl/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "verify_kernels_common.cuh"
#include "verify_kernels_gdn.cuh"
#include "verify_kernels_rows.cuh"

namespace xolotl::kernels {

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { xolotl::log::error("xolotl", "fetch_blobs: blob size must be a multiple of 16"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { xolotl::log::error("xolotl", "ident_hits: n out of range"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    if (n <= 0) return;
    map_ids_kernel<<<(unsigned) ((n + 63) / 64), 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {
__global__ void mtp_take_row_kernel(float* R, long long rs, float* inj, long long is, float* mixed, long long ms,
                                    const int32_t* __restrict__ row_dev) {
    const int row = *row_dev;
    if (row <= 0) return;
    const long long total = rs + is + ms;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        if (i < rs) R[i] = R[(long long) row * rs + i];
        else if (i < rs + is) inj[i - rs] = inj[(long long) row * is + (i - rs)];
        else mixed[i - rs - is] = mixed[(long long) row * ms + (i - rs - is)];
    }
}
}  // namespace

void mtp_take_row(float* R, int64_t R_stride, float* inj, int64_t inj_stride, float* mixed, int64_t mixed_stride,
                  const int32_t* row_dev, void* stream) {
    const long long total = (long long) (R_stride + inj_stride + mixed_stride);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 64 ? (total + 255) / 256 : 64);
    mtp_take_row_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(R, (long long) R_stride, inj, (long long) inj_stride,
                                                                   mixed, (long long) mixed_stride, row_dev);
    check("mtp_take_row");
}

namespace {
// Whether the chain goes on past draft j (probability p, the earlier ones in hist): the same arithmetic, in the same
// order, as the host's (draft_keep with the threshold at th_bits[0], or the DraftRule that follows it when on), and
// not past the draft cap after the rule (0: none).
__device__ bool mtp_chain_keep(const float* hist, float p, int j, const int32_t* th_bits) {
    const int cap = th_bits[1 + xolotl::core::kDraftRuleWords];
    if (cap > 0 && j + 1 >= cap) return false;
    const xolotl::core::DraftRule* r = (const xolotl::core::DraftRule*) (th_bits + 1);
    if (r->on > 0.5f) {
        if (j >= xolotl::core::kDraftRuleMax) return false;
        float pr[xolotl::core::kDraftRuleMax];
        for (int i = 0; i < j; ++i) pr[i] = ((const volatile float*) hist)[i];
        pr[j] = p;
        return xolotl::core::draft_rule_keep(pr, j, *r);
    }
    float c = 1.0f;
    constexpr xolotl::core::DraftCumTable kTable = xolotl::core::DraftCumTable::Mtp;   // the MTP chain's bins
    for (int i = 0; i < j; ++i) c = c * xolotl::core::draft_cum_acc(kTable, ((const volatile float*) hist)[i]);
    c = c * xolotl::core::draft_cum_acc(kTable, p);
    return c >= __int_as_float(*th_bits);
}
}  // namespace

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
namespace {
struct CondHandles { unsigned long long h[16]; };
__global__ void mtp_draft_cond_kernel(CondHandles hs, int n, const float* __restrict__ probs,
                                      const int32_t* __restrict__ row, const int32_t* __restrict__ th_bits,
                                      const float* hist, int j) {
    const float p = probs[*row];
    const bool keep = mtp_chain_keep(hist, p, j, th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
}
}  // namespace

bool mtp_draft_cond(const unsigned long long* h, int n, const float* probs, const int32_t* row,
                    const int32_t* th_bits, void* stream, const float* hist, int j) {
    if (n < 1 || n > 16) { xolotl::log::error("xolotl", "mtp_draft_cond: n out of range"); std::exit(1); }
    CondHandles hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_draft_cond_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(hs, n, probs, row, th_bits, hist, j);
    check("mtp_draft_cond");
    return true;
}
#else
bool mtp_draft_cond(const unsigned long long*, int, const float*, const int32_t*, const int32_t*, void*, const float*,
                    int) { return false; }
#endif

namespace {
struct MtpStageArgs {
    MtpStageSeg s[6];
    int ns;
    float4* fdst;
    const volatile float4* fsrc;
    long long n4;
};
__global__ void mtp_stage_kernel(MtpStageArgs a) {
    if ((int) blockIdx.x < a.ns) {
        const MtpStageSeg g = a.s[blockIdx.x];
        for (int i = threadIdx.x; i < g.n; i += blockDim.x) g.dst[i] = ((const volatile int32_t*) g.src)[i];
        return;
    }
    const int nb = (int) gridDim.x - a.ns;
    for (long long i = (long long) (blockIdx.x - a.ns) * blockDim.x + threadIdx.x; i < a.n4;
         i += (long long) nb * blockDim.x) {
        const float4 v = const_cast<const float4*>(a.fsrc)[i];
        a.fdst[i] = v;
    }
}
}  // namespace

void mtp_stage(const MtpStageSeg* segs, int n_segs, float* f_dst, const float* f_src, int64_t n_f, void* stream) {
    if (n_segs < 0 || n_segs > 6 || n_f % 4 != 0 || ((uintptr_t) f_dst | (uintptr_t) f_src) % 16 != 0) {
        xolotl::log::error("xolotl", "mtp_stage: bad arguments");
        std::exit(1);
    }
    MtpStageArgs a{};
    for (int i = 0; i < n_segs; ++i) a.s[i] = segs[i];
    a.ns = n_segs;
    a.fdst = (float4*) f_dst;
    a.fsrc = (const volatile float4*) f_src;
    a.n4 = n_f / 4;
    const int fb = n_f > 0 ? (int) std::min<long long>((a.n4 + 255) / 256, 30) : 0;
    mtp_stage_kernel<<<n_segs + fb, 256, 0, (cudaStream_t) stream>>>(a);
    check("mtp_stage");
}

namespace {
struct StepEndCond { unsigned long long h[16]; };
__global__ void mtp_step_end_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ row_dev,
                                    int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p,
                                    StepEndCond hs, int n, const int32_t* __restrict__ th_bits,
                                    const float* hist) {
    const int row = *row_dev;
    const int32_t tok = ids[row];
    const float p = probs[row];
    *tok_dst = tok;
    ((volatile float*) out_p)[j] = p;
    __threadfence_system();
    ((volatile int32_t*) out)[j] = tok;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (n <= 0) return;
    const bool keep = mtp_chain_keep(hist, p, j, th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
#endif
}
}  // namespace

bool mtp_step_end(const int32_t* ids, const int32_t* row_dev, int32_t* tok_dst, int32_t* out, int j, const float* probs,
                  float* out_p, const unsigned long long* h, int n, const int32_t* th_bits,
                  const float* hist, void* stream) {
#if !(defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
    if (n > 0) return false;
#endif
    if (n > 16) { xolotl::log::error("xolotl", "mtp_step_end: n out of range"); std::exit(1); }
    StepEndCond hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_step_end_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ids, row_dev, tok_dst, out, j, probs, out_p, hs, n, th_bits,
                                                            hist);
    check("mtp_step_end");
    return true;
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    if (n <= 0) return;
    dense_steps_kernel<<<(unsigned) ((n + 63) / 64), 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        xolotl::log::error("xolotl", "gdn_conv_l2_multi: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_multi_kernel, dim3((unsigned) (channels / S), (unsigned) n_tok), dim3(S), 0,
               (cudaStream_t) stream, history, qkv, conv_w, h, channels, qk_heads, eps, t_begin);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_seg(const SegRow* rows, size_t hist_off, const float* qkv, const float* conv_w, float* h, int channels,
                     int qk_heads, float eps, int n_rows, void* stream) {
    if (!rows || !qkv || !conv_w || !h || channels % S != 0 || n_rows < 1) {
        xolotl::log::error("xolotl", "gdn_conv_l2_seg: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_seg_kernel, dim3((unsigned) (channels / S), (unsigned) n_rows), dim3(S), 0,
               (cudaStream_t) stream, rows, hist_off, qkv, conv_w, h, channels, qk_heads, eps);
    check("gdn_conv_l2_seg");
}

void gdn_step_norm_seg(const SegRow* rows, size_t state_off, const float* h, int conv_channels, const float* gate,
                       const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                       int n_rows, void* stream, bool silu) {
    if (!rows || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_rows < 1) {
        xolotl::log::error("xolotl", "gdn_step_norm_seg: invalid arguments");
        std::exit(1);
    }
    if (silu)
        launch_pdl(gdn_step_norm_seg_kernel<true>, dim3((unsigned) h_v, (unsigned) n_rows), dim3(S, RG), 0, (cudaStream_t) stream,
                   rows, state_off, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    else
        launch_pdl(gdn_step_norm_seg_kernel<false>, dim3((unsigned) h_v, (unsigned) n_rows), dim3(S, RG), 0, (cudaStream_t) stream,
                   rows, state_off, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    check("gdn_step_norm_seg");
}

void gdn_commit_layers_seg(const GdnCommitSeg& a, void* stream, int blocks) {
    if (a.n_layers <= 0 || a.n_rows <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_layers_seg_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers_seg");
}

void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream) {
    gdn_commit_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ctl, epoch, begun);
    check("gdn_commit_begin");
}

void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_layers_dyn_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl);
    check("gdn_commit_layers_dyn");
}

void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_finish_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, wait_abort_device_word());
    check("gdn_commit_finish");
}


void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks, const GdnLazyPf* pf) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_lazy_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, must_layers, stop, stop_value, pf != nullptr ? *pf : GdnLazyPf{});
    check("gdn_commit_lazy");
}

bool gdn_commit_lazy_none(CommitCtl* ctl) {
    const uint32_t none = 0x40000000u;
    return xolotl::core::device_copy(ctl->w + (size_t) kCtlWords * 10, &none, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}


static void gdn_ab_multi_tile(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    if (n_embd == 32 * 8 * 10) {   // rows of 2560 take the unrolled kernel (the same bits)
        if (n_tok <= 4)
            launch_pdl(gdn_ab_multi_unrolled_kernel<4, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= 6)
            launch_pdl(gdn_ab_multi_unrolled_kernel<6, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else
            launch_pdl(gdn_ab_multi_unrolled_kernel<kVerifySegMaxT, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (n_tok <= 4) {
        launch_pdl(gdn_ab_multi_kernel<4>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else {
        launch_pdl(gdn_ab_multi_kernel<kVerifySegMaxT>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    }
    check("gdn_ab_multi");
}

// A window of more rows than a segment takes runs in tiles of kVerifySegMaxT rows (each row's dots are its own, so a
// row's bits do not depend on the tile).
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        xolotl::log::error("xolotl", "gdn_ab_multi: invalid arguments");
        std::exit(1);
    }
    for (int t0 = 0; t0 < n_tok; t0 += kVerifySegMaxT)
        gdn_ab_multi_tile(x + (size_t) t0 * n_embd, w_alpha, w_beta, dt, ssm_a, gate + (size_t) t0 * h_v,
                          beta + (size_t) t0 * h_v, n_embd, h_v, std::min(kVerifySegMaxT, n_tok - t0), stream);
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, bool silu) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifySegMaxT) {
        xolotl::log::error("xolotl", "gdn_step_norm_multi: invalid arguments");
        std::exit(1);
    }
    if (n_keep != nullptr && t_out_begin >= n_tok) {
        gdn_step_commit_kernel<<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep);
    } else {
        if (silu)
            launch_pdl(gdn_step_norm_multi_kernel<true>, dim3((unsigned) h_v), dim3(S, RG), 0, (cudaStream_t) stream,
                       state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        else
            launch_pdl(gdn_step_norm_multi_kernel<false>, dim3((unsigned) h_v), dim3(S, RG), 0, (cudaStream_t) stream,
                       state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    }
    check("gdn_step_norm_multi");
}

namespace {
__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err, uint32_t* tally) {
    resident_plan_block((int) threadIdx.x, ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring,
                        plan_err, tally);
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
// Single-warp fast path for n <= 32 (e.g., T=1..4 with k=8 on 100%-resident packs): zero __syncthreads(), zero shared
// memory, bitwise identical plan to resident_plan_kernel.
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err, uint32_t* tally) {
    const int lane = (int) threadIdx.x;
    const int32_t eid = lane < n ? ids[lane] : -1;
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (lane < n && eid >= 0 && eid < n_expert && slot >= 0 && tally != nullptr) atomicAdd(&tally[eid], 1u);
    if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {
        if (lane == 0 && skip != nullptr) *skip = 0;
        if (lane == 0 && skip == nullptr) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same = __ballot_sync(0xffffffffu, lane < n);
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (eid >> bit) & 1);
        same &= ((eid >> bit) & 1) ? set : ~set;
    }
    const int first = lane < n ? __ffs(same) - 1 : 32;
    const bool is_first = lane < n && first == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
    int ent = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int fi = __shfl_sync(0xffffffffu, first, i);
        ent += (i < n && fi < first) ? 1 : 0;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (is_first) {
        const int grp = __popc(firsts & ((1u << lane) - 1u));
        ptr[grp] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp] = ent;
    }
    if (lane < n) {
        const int at = ent + __popc(same & ((1u << lane) - 1u));
        dst[at] = lane;
        tok[at] = lane / k;
    }
    if (lane == 0) {
        const int groups = __popc(firsts);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err, uint32_t* tally) {
    if (n_entries <= 32 && n_expert <= 1024) {
        resident_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert,
                                                                       cache_base, slot_off, blob, plan, capx, skip,
                                                                       ring, plan_err, tally);
    } else {
        resident_plan_kernel<<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                                blob, plan, capx, skip, ring, plan_err, tally);
    }
    check("resident_plan");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void word_copy_list_kernel(WordCopyList l) {
    const WordCopy e = l.e[blockIdx.x];
    for (int i = threadIdx.x; i < e.n; i += blockDim.x) e.dst[i] = e.src[i];
}
}  // namespace

void word_copy_list(const WordCopyList& l, void* stream) {
    if (l.n <= 0) return;
    word_copy_list_kernel<<<l.n, 128, 0, (cudaStream_t) stream>>>(l);
    check("word_copy_list");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

void ple_hist_gather(float* work, float* const* slots, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(work, slots, rows, n, 0);
    check("ple_hist_gather");
}

void ple_hist_scatter(float* const* slots, const float* work, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>((float*) work, slots, rows, n, 1);
    check("ple_hist_scatter");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler
namespace { __global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[i] = t;
} }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void hc_mean_f32_strided_kernel(const float* __restrict__ R, float* __restrict__ dst,
                                           int64_t dst_ld, int64_t n_embd, int hc) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;
    const int64_t t = (int64_t) blockIdx.y;
    const float* base = R + t * (int64_t) hc * n_embd + c;
    float s = 0.0f;
    for (int h = 0; h < hc; ++h) s += base[(int64_t) h * n_embd];
    dst[t * dst_ld + c] = s * (1.0f / (float) hc);
}
__global__ void hc_mean_bf16_to_f32_strided_kernel(const uint16_t* __restrict__ Rb, float* __restrict__ dst,
                                                   int64_t dst_ld, int64_t n_embd, int hc) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;
    const int64_t t = (int64_t) blockIdx.y;
    const uint16_t* base = Rb + t * (int64_t) hc * n_embd + c;
    float s = 0.0f;
    for (int h = 0; h < hc; ++h) s += __uint_as_float(((uint32_t) base[(int64_t) h * n_embd]) << 16);
    dst[t * dst_ld + c] = s * (1.0f / (float) hc);
}
}  // namespace

void hc_mean_f32_strided(const float* R, float* dst, int64_t dst_ld, int64_t n_embd, int hc, int n_tok, void* stream) {
    if (n_tok <= 0 || n_embd <= 0 || hc <= 0) return;
    hc_mean_f32_strided_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) n_tok), 256, 0,
                                 (cudaStream_t) stream>>>(R, dst, dst_ld, n_embd, hc);
    check("hc_mean_f32_strided");
}

void hc_mean_bf16_to_f32_strided(const uint16_t* Rb, float* dst, int64_t dst_ld, int64_t n_embd, int hc, int n_tok,
                                 void* stream) {
    if (n_tok <= 0 || n_embd <= 0 || hc <= 0) return;
    hc_mean_bf16_to_f32_strided_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) n_tok), 256, 0,
                                         (cudaStream_t) stream>>>(Rb, dst, dst_ld, n_embd, hc);
    check("hc_mean_bf16_to_f32_strided");
}

}  // namespace xolotl::kernels
