// DeepSeek-V4.1 attention, index side: window ring, KV compressor, two-level sparse indexer.
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "xolotl/models/deepseek41/attn_index.hpp"
#include "xolotl/models/deepseek41/prefill_index.hpp"
#include "cache_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <stdexcept>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

namespace xolotl::models::deepseek41 {

// ---- host: rotary table ---------------------------------------------------------------------------------------

void rope_freq_table(const RopeParams& p, float* out) {
    const int n_dims = kRopeDim;
    const float theta_scale = powf(p.freq_base, -2.0f / n_dims);
    float low = 0.f, high = (float) (n_dims - 1);
    if (p.ext_factor != 0.f) {
        const auto corr = [&](float n_rot) {
            return n_dims * logf(p.n_ctx_orig / (n_rot * 2 * 3.14159265358979323846f)) / (2 * logf(p.freq_base));
        };
        low = std::max(0.f, floorf(corr(p.beta_fast)));
        high = std::min((float) (n_dims - 1), ceilf(corr(p.beta_slow)));
    }
    for (int i = 0; i < kRopePairs; ++i) {
        const float extrap = powf(theta_scale, (float) i);
        float mix = 0.f;
        if (p.ext_factor != 0.f) {
            const float y = ((float) i - low) / std::max(0.001f, high - low);
            mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * p.ext_factor;
        }
        out[i] = extrap * (p.freq_scale * (1 - mix) + mix);
    }
}
}  // namespace xolotl::models::deepseek41

#include "attn_index_common.cuh"
#include "attn_index_window.cuh"
#include "attn_index_score.cuh"
#include "attn_index_topk.cuh"
#include "attn_index_batch.cuh"

namespace xolotl::models::deepseek41 {

// ---- launchers ------------------------------------------------------------------------------------------------

void gemv_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || in % 8) throw std::invalid_argument("gemv_bf16: bad shape");
    gemv_bf16_kernel<<<(out * n_tokens + kGemvWarps - 1) / kGemvWarps, 32 * kGemvWarps, 0, as_stream(stream)>>>(
        w, x, n_tokens, in, out, y);
    check_launch("gemv_bf16");
}

void kv_window(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
               const float* rope_freq, float* kv_out, uint8_t* ring, CacheFormat fmt, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT) throw std::invalid_argument("kv_window: bad token count");
    kv_window_kernel<<<n_tokens, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, kv_out, ring,
                                                                  fmt == CacheFormat::Fp8);
    check_launch("kv_window");
}

void kv_window_batch(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,
                     const float* rope_freq, const KvWindowBatch& batch, CacheFormat fmt, void* stream) {
    if (n_rows < 1 || n_rows > kMaxRows) throw std::invalid_argument("kv_window_batch: bad row count");
    for (int r = 0; r < n_rows; ++r) {
        if (batch.row_seg[r] >= kMaxRows || batch.ring[batch.row_seg[r]] == nullptr)
            throw std::invalid_argument("kv_window_batch: bad segment ring");
    }
    kv_window_batch_kernel<<<n_rows, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, batch,
                                                                      fmt == CacheFormat::Fp8);
    check_launch("kv_window_batch");
}

namespace {
// The index keys of the groups the call closed.
void index_keys(const CompressArgs& a, const float* pre, const int32_t* row_of, const int32_t* pos, int n_tokens,
                cudaStream_t s) {
#if XOLOTL_CUDA_CC >= 90
    index_key_kernel<<<dim3(kKeyBlocks, n_tokens), 32 * kKeyRows, 0, s>>>(pre, row_of, pos, a.ratio, a.rms_eps, a.w_idx_k,
                                                                          a.idx_k_norm_w, a.rope_freq, a.comp_ik,
                                                                          a.format == CacheFormat::Fp8);
#else
    index_key_kernel<<<n_tokens, 32 * kKeyRows, 0, s>>>(pre, row_of, pos, a.ratio, a.rms_eps, a.w_idx_k,
                                                        a.idx_k_norm_w, a.rope_freq, a.comp_ik,
                                                        a.format == CacheFormat::Fp8);
#endif
    check_launch("index_key");
}
}  // namespace

size_t compress_workspace_bytes() { return (size_t) kMaxT * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256; }

void compress(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    compress_kernel<<<1, kLatent, 0, s>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, n_tokens, a.ratio, a.rms_eps, a.norm_w,
                                          a.rope_freq, a.state_kv, a.state_score,
                                          a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}


void compress_window(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_window: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    compress_batch_kernel<<<n_tokens, kLatent, 0, s>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, a.ratio, a.rms_eps, a.norm_w,
                                                       a.rope_freq, a.state_kv, a.state_score,
                                                       a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_window");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

void compress_window_commit(const CompressArgs& a, const int32_t* pos, int n_accepted, void* workspace, void* stream) {
    if (n_accepted < 1) return;
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    compress_state_kernel<<<1, kLatent, 0, as_stream(stream)>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, n_accepted, a.ratio,
                                                                a.state_kv, a.state_score);
    check_launch("compress_window_commit");
}


namespace {
struct IdxWs {
    float* iq;
    float* iw;
    float* scores;
    float* bscore;
    uint8_t* blk_ok;
    SelState* sel;
};

// Both decode and prefill consume the row format written by put_idx.
void score_rows(const IndexerArgs& a, const IdxWs& w, const int32_t* pos, int n_tokens, int n_blk,
                float w_scale, cudaStream_t s) {
    const dim3 grid(std::min((a.n_comp + 127) / 128, kScoreBlocks), n_tokens);
    auto kernel = idx_score_kernel<CacheFormat::Fp16>;
#if XOLOTL_CUDA_CC < 100
    if (a.format == CacheFormat::Fp8) kernel = idx_score_kernel<CacheFormat::Fp8>;
#endif
    kernel<<<grid, 128, 0, s>>>(w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size,
                                a.mode == IndexMode::Level2 ? w.blk_ok : nullptr, n_blk, w_scale, w.scores);
}

size_t sel_bytes(int max_rows) {
    const size_t groups = (size_t) (max_rows + kSelThreads - 1) / kSelThreads + 1;
    return sizeof(SelState) + groups * (16 + 2) * sizeof(uint32_t);
}
// one token's state region in a window's run of them
size_t sel_stride(int max_rows) { return (sel_bytes(max_rows) + 255) / 256 * 256; }
IdxWs carve(void* base, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) kMaxT * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) kMaxT * kIdxHeads;
    w.scores = p;  p += (size_t) kMaxT * max_comp;
    w.bscore = p;  p += (size_t) kMaxT * max_comp;
    w.sel = reinterpret_cast<SelState*>(p);
    w.blk_ok = reinterpret_cast<uint8_t*>(p) + (size_t) kMaxT * sel_stride(max_comp);
    return w;
}

// The top-k of each of `n_tok` tokens over many blocks: token t's scores at t * n, its position pos[t], its list at
// out + t * out_ld, its state t * sel_stride(n) bytes after `st`. `n` rows are the buffers' capacity, the positions say
// how many each token sees.
void select_top(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
                int block_size, SelState* st, int n_tok, cudaStream_t s) {
    const size_t stride = sel_stride(n);
    const int grid = std::min((n + kSelThreads - 1) / kSelThreads, kSelBlocks);
    select_begin_kernel<<<dim3(1, n_tok), kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size,
                                                                 st, stride);
    for (int pass = 0; pass < 4; ++pass)
        select_pass_kernel<<<dim3(grid, n_tok), kSelThreads, 0, s>>>(scores, n, K, pos, ratio, block_size, pass, st, stride);
    select_mask_kernel<<<dim3(grid, n_tok), kSelThreads, 0, s>>>(scores, n, K, pos, ratio, block_size, st, stride);
    select_final_kernel<<<dim3(1, n_tok), kTopkThreads, 0, s>>>(n, out, out_ld, out_n, pos, ratio, block_size, st, stride);
}
}  // namespace

size_t indexer_workspace_bytes(int max_comp) {
    return (size_t) kMaxT * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) kMaxT * max_comp * (2 * sizeof(float) + 1) + (size_t) kMaxT * sel_stride(max_comp) + 256;
}

void top_rows(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
              int block_size, void* workspace, void* stream) {
    cudaStream_t s = as_stream(stream);
    if (workspace) select_top(scores, n, K, out, out_ld, out_n, pos, ratio, block_size, static_cast<SelState*>(workspace), 1, s);
    else topk_kernel<<<1, kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size);
}

size_t top_rows_workspace_bytes(int max_rows) { return sel_bytes(max_rows); }

void indexer_weights(const IndexerArgs& a, const float* x, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_weights: bad args");
    gemv_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, carve(workspace, a.n_comp).iw, stream);
}

void indexer_select(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                    void* workspace, void* stream) {
    indexer_weights(a, x, n_tokens, workspace, stream);
    indexer_rank(a, qr, pos, n_tokens, workspace, stream);
}

void indexer_rank(const IndexerArgs& a, const float* qr, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_rank: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve(workspace, a.n_comp);
    gemv_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, a.format == CacheFormat::Fp8);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
#if XOLOTL_CUDA_CC >= 100
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, s);
        return;
    }
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int sms = device_sms();
        if (n_tokens == 1) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            idx_score_l2_tc_kernel<<<g, kL2Threads, kL2Smem, s>>>(
                w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size, nullptr, nullptr, w_scale, w.scores);
        } else if (n_tokens == 2) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            launch_idx_score_tc<2>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else if (n_tokens <= 4) {
            const dim3 g(std::max(1, std::min(n_tiles, 4 * sms)), 1);
            launch_idx_score_tc<4>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else {
            const dim3 g(std::max(1, std::min(n_tiles, 2 * sms)), 1);
            launch_idx_score_tc<8>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        }
    } else
#endif
    {
        if (a.mode == IndexMode::Level2)
            mark_blocks_kernel<<<n_tokens, 256, 0, s>>>(a.cand_ids, a.cand_n, n_blk, pos, a.n_comp, a.ratio,
                                                        a.block_size, w.blk_ok);
        score_rows(a, w, pos, n_tokens, n_blk, w_scale, s);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        dim3 g((n_blk + 127) / 128, n_tokens);
        block_max_kernel<<<g, 128, 0, s>>>(w.scores, pos, a.n_comp, a.ratio, a.block_size, w.bscore);
        select_top(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids, kMaxCandBlocks, a.cand_n, pos, a.ratio,
                   a.block_size, w.sel, n_tokens, s);
        check_launch("cand_blocks");
    }
    select_top(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0, w.sel, n_tokens, s);
    check_launch("idx_topk");
}

// ---- batched prompt entry points ------------------------------------------------------------------------------

void gemm_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || in % kGemmK) throw std::invalid_argument("gemm_bf16: bad shape");
    gemm_bf16_kernel<<<dim3((out + kGemmN - 1) / kGemmN, (n_tokens + kGemmM - 1) / kGemmM), 128, 0, as_stream(stream)>>>(
        w, x, n_tokens, in, out, y);
    check_launch("gemm_bf16");
}

void window_stage_copy(const uint8_t* ring, uint8_t* stage, int stage_cap, int64_t p_lo, int count, CacheFormat fmt,
                       void* stream) {
    if (count <= 0) return;
    window_copy_kernel<<<count, win_row_bytes(fmt) / 16, 0, as_stream(stream)>>>(reinterpret_cast<const uint4*>(ring),
                                                                    reinterpret_cast<uint4*>(stage), stage_cap, p_lo);
    check_launch("window_stage_copy");
}

void kv_window_stage(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
                     const float* rope_freq, uint8_t* stage, int stage_cap, uint8_t* ring, int ring_from, CacheFormat fmt,
                     void* stream) {
    if (n_tokens < 1) throw std::invalid_argument("kv_window_stage: bad token count");
    kv_window_stage_kernel<<<n_tokens, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, stage,
                                                                        stage_cap, ring, ring_from, fmt == CacheFormat::Fp8);
    check_launch("kv_window_stage");
}

size_t compress_batch_workspace_bytes(int max_tokens) {
    return (size_t) max_tokens * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256;
}

void compress_batch(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_batch: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + (size_t) n_tokens * kLatent;
    float* pre = csc + (size_t) n_tokens * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + (size_t) n_tokens * kLatent);
    gemm_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemm_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    const float* sc = a.ratio > 1 ? csc : nullptr;
    compress_batch_kernel<<<n_tokens, kLatent, 0, s>>>(ckv, sc, pos, a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.state_kv,
                                                       a.state_score, a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_batch");
    compress_state_kernel<<<1, kLatent, 0, s>>>(ckv, sc, pos, n_tokens, a.ratio, a.state_kv, a.state_score);
    check_launch("compress_state");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

namespace {
IdxWs carve_batch(void* base, int T, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) T * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) T * kIdxHeads;
    w.scores = p;  p += (size_t) T * max_comp;
    w.bscore = p;  p += (size_t) T * max_comp;
    w.blk_ok = reinterpret_cast<uint8_t*>(p);
    return w;
}
}  // namespace

size_t indexer_batch_workspace_bytes(int max_tokens, int max_comp) {
    return (size_t) max_tokens * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) max_tokens * max_comp * (2 * sizeof(float) + 1) + 256;
}

void indexer_select_batch(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                          void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || a.n_comp < 1) throw std::invalid_argument("indexer_select_batch: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve_batch(workspace, n_tokens, a.n_comp);
    gemm_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, a.format == CacheFormat::Fp8);
    gemm_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, w.iw, stream);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
#if XOLOTL_CUDA_CC >= 100
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, s);
        return;
    }
#endif
    if (a.mode == IndexMode::Level2) mark_blocks_kernel<<<n_tokens, 256, 0, s>>>(a.cand_ids, a.cand_n, n_blk, pos, a.n_comp, a.ratio,
                                                          a.block_size, w.blk_ok);
#if XOLOTL_CUDA_CC >= 100
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int gy = (n_tokens + kTcTok - 1) / kTcTok;
        const int gx = std::max(1, std::min(n_tiles, gy == 1 ? 2 * device_sms() : kTcScoreBlocks));
        launch_idx_score_tc<kTcTok>(dim3(gx, gy), s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
    } else
#endif
    {
        score_rows(a, w, pos, n_tokens, n_blk, w_scale, s);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        dim3 g((n_blk + 127) / 128, n_tokens);
        block_max_kernel<<<g, 128, 0, s>>>(w.scores, pos, a.n_comp, a.ratio, a.block_size, w.bscore);
        topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids,
                                                      kMaxCandBlocks, a.cand_n, pos, a.ratio, a.block_size);
        check_launch("cand_blocks");
    }
    topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0);
    check_launch("idx_topk");
}


}  // namespace xolotl::models::deepseek41
