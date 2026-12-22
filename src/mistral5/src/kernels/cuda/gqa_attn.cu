// src/kernels/cuda/gqa_attn.cu - see include/basalt/kernels/gqa_attn.hpp.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"


// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "gqa_common.cuh"
#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_decode_mma.cuh"
#include "gqa_prompt_common.cuh"
#include "gqa_prompt_f16.cuh"
#include "gqa_prompt_i8.cuh"

namespace basalt::kernels {

void kv4_to_int8(const KvInt8& f4, const KvInt8& out, int64_t cells, int n_kv, void* stream) {
    const int64_t groups = cells * n_kv * (HD / 16);
    if (groups <= 0) return;
    kv4_to_int8_kernel<<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(f4, out, groups, n_kv);
    check("kv4_to_int8");
}

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    const int64_t chunks = (max_cells + CHUNK - 1) / CHUNK + 1;
    return (size_t) T * n_head * decode_splits(chunks) * (head_dim + 2);
}

void gqa_decode_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int T, float* scratch, int64_t max_cells, float* out, void* stream,
                     const int32_t* pos_dev, KvInt8 q8, const float* gate_q, uint16_t* gated16, KvFar far_kv,
                     const uint32_t* tree_mask) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || pos0 + T > max_cells) {
        basalt::log::error("basalt", "gqa_decode_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.cap = max_cells;
    r.pos_dev = pos_dev;
    r.tree_mask = tree_mask;
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8, gate_q, gated16,
                       far_kv);
}

void gqa_decode_attn_segs(const float* q, int n_head, int n_kv, const GqaSeg* segs, int n_seg, float* scratch,
                          int64_t max_cells, float* out, void* stream, const float* gate_q, uint16_t* gated16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX) {
        basalt::log::error("basalt", "gqa_decode_attn_segs: invalid arguments");
        std::exit(1);
    }
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaSeg& g = segs[k];
        if (g.T < 1 || g.pos0 + g.T > max_cells || d.row0[k] + g.T > kGqaMaxWindow) {
            basalt::log::error("basalt", "gqa_decode_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        d.far_kv[k] = g.far_kv;
        d.r[k].pos0 = g.pos0;
        d.r[k].cap = max_cells;
        d.r[k].pos_dev = g.pos_dev;
        d.r[k].tree_mask = g.tree_mask;
    }
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, (cudaStream_t) stream, gate_q, gated16);
}

int gqa_decode_segs_dev_ntl(int tiles1, int tiles2, int64_t max_cells, bool i8, bool f4) {
    // Two-tile CTAs pay extra per-CTA work, so only switch when NTL=2 cuts total batch tiles by more than a quarter
    // (4 * tiles2 < 3 * tiles1: always true for a single wide segment, while keeping narrow-dominated mixed batches on NTL=1).
    if (tiles1 < 1 || tiles2 < 1 || 4 * tiles2 >= 3 * tiles1 || max_cells < 1) return 1;
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    const int gx = decode_splits(n_chunks);
    if (n_chunks < 4 * gx) return 1;
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    bool ok = false;
    if (i8 && f4) ok = ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2);
    else if (i8) ok = ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2);
    else ok = ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
    return ok ? 2 : 1;
}

void gqa_decode_attn_segs_dev(const float* q, int n_head, int n_kv, int rows, int total_tiles, const AttnBatchMeta* meta,
                              const AttnSegKv* kv, int kv_stride, bool i8, bool f4, float* scratch, int64_t max_cells,
                              float* out, void* stream, const float* gate_q, uint16_t* gated16, int ntl) {
    if (rows < 1 || rows > kGqaMaxWindow || total_tiles < 1 || !meta || !kv || kv_stride < 1 || n_kv < 1 ||
        n_head % n_kv || n_head / n_kv > GMAX || max_cells < 1 || (ntl != 1 && ntl != 2)) {
        basalt::log::error("basalt", "gqa_decode_attn_segs_dev: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    const int gx = decode_splits(n_chunks);
    const float scale = 1.4426950408889634f / sqrtf(256.0f);
    const DevDecSegs segs{meta, kv, kv_stride, max_cells};
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) total_tiles);
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    if (ntl == 2) {
        const bool ok = (i8 && f4) ? ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2)
                        : i8       ? ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2)
                                   : ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
        if (!ok) {
            basalt::log::error("basalt", "gqa_decode_attn_segs_dev: NTL=2 dynamic shared-memory opt-in failed");
            std::exit(1);
        }
    }
    const size_t dyn_smem = ntl == 2 ? smem2 : 0;
    const auto run = [&](auto kernel) {
        launch_pdl(kernel, grid, dim3(128), dyn_smem, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
    };
    if (ntl == 2) {
        if (i8 && f4) run(decode_mma_kernel<256, true, true, 2, DevDecSegs>);
        else if (i8) run(decode_mma_kernel<256, true, false, 2, DevDecSegs>);
        else run(decode_mma_kernel<256, false, false, 2, DevDecSegs>);
    } else {
        if (i8 && f4) run(decode_mma_kernel<256, true, true, 1, DevDecSegs>);
        else if (i8) run(decode_mma_kernel<256, true, false, 1, DevDecSegs>);
        else run(decode_mma_kernel<256, false, false, 1, DevDecSegs>);
    }
    check("gqa decode attention dev");
    launch_pdl(decode_merge_kernel<256, DevDecSegs>, dim3((unsigned) n_head, (unsigned) rows), dim3(256), 0, s,
               (const float*) scratch, n_head, gx, out, gate_q, gated16, segs);
    check("gqa decode attention/merge dev");
}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block, KvInt8 q8, int64_t min_pos) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || window <= 0 ||
        (head_dim != 128 && head_dim != 256) || pos0 < 0 || cap <= 0 || hi < pos0 + T || min_pos < 0 || min_pos > pos0 ||
        q8.fp4) {
        basalt::log::error("basalt", "gqa_window_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.hi = hi;
    r.window = window;
    r.cap = cap;
    r.min_pos = min_pos;
    r.causal = 0;
    r.block = block ? 1 : 0;
    const int64_t lo = std::max<int64_t>(min_pos, pos0 - window + 1);
    r.base = (int) (lo / CHUNK);
    const int used = (int) ((hi + CHUNK - 1) / CHUNK) - r.base;
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    if (used > n_chunks) {
        basalt::log::error("basalt", "gqa_window_attn: the window passes its scratch");
        std::exit(1);
    }
    if (head_dim == 128) launch_window<128>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8);
    else launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8);
}

void gqa_window_attn_segs(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg,
                          float* scratch, int64_t scratch_cells, float* out, void* stream, bool wide, uint16_t* out16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX ||
        (head_dim != 128 && head_dim != 256)) {
        basalt::log::error("basalt", "gqa_window_attn_segs: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.T < 1 || g.window <= 0 || g.pos0 < 0 || g.cap <= 0 || g.hi < g.pos0 + g.T || g.min_pos < 0 ||
            g.min_pos > g.pos0 || g.q8.fp4 || (g.q8.k != nullptr) != (segs[0].q8.k != nullptr)) {
            basalt::log::error("basalt", "gqa_window_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        Range& r = d.r[k];
        r.pos0 = g.pos0;
        r.hi = g.pos_dev ? g.T : g.hi;
        r.window = g.window;
        r.cap = g.cap;
        r.min_pos = g.min_pos;
        r.causal = g.causal ? 1 : 0;
        r.block = g.block && !g.causal ? 1 : 0;
        r.pos_dev = g.pos_dev;
        // pos_dev: kernels derive the chunk base on-device from row 0's window start; the baked 0 is a placeholder.
        const int64_t lo = g.pos_dev ? 0 : std::max<int64_t>(g.min_pos, g.pos0 - g.window + 1);
        r.base = (int) (lo / CHUNK);
        const int used = g.pos_dev ? n_chunks : (int) ((g.hi + CHUNK - 1) / CHUNK) - r.base;
        if (used > n_chunks) {
            basalt::log::error("basalt", "gqa_window_attn_segs: the window passes its scratch");
            std::exit(1);
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128) launch_segs<128>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, out16, wide);
    else launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, out16, wide);
}

void gqa_prompt_plan_device(int device) { plan_device.store(device, std::memory_order_relaxed); }

void gqa_warmup() {
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    (void) ensure_decode_dyn_smem<256, false, false, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, false, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, true, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2);
}

size_t gqa_prompt_split_floats(int64_t T, int n_head, int splits) {
    return (size_t) splits * T * n_head * (HD + 2);   // the splits' rows, then their (max, sum) pairs
}

void gqa_prompt_attn_bf16(const uint16_t* q, int n_head, int n_kv, int64_t pos0, int64_t T, uint16_t* out, void* stream,
                          KvInt8 q8, float* split_scratch, size_t split_floats, KvFar far_kv) {
    if (T <= 0) return;
    if (!q8.k || q8.fp4 || n_kv < 1 || n_head % n_kv || pos0 + T > INT32_MAX) {
        basalt::log::error("basalt", "gqa_prompt_attn_bf16: an int8 cache and a supported head layout");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(q);
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
    if (q8.k8v5) {
        launch_prompt_k8v5(qb, q8, n_head, n_kv, pos0, T, ob, st);
        return;
    }
    const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
    if (p.warps == 4) launch_prompt_i8<4, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else if (p.splits == 1) launch_prompt_i8<8, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else launch_prompt_i8<8, true>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, p.splits, split_scratch, st, far_kv);
    check("gqa_prompt_attn_bf16");
}

void gqa_prompt_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int64_t T, float* out, void* stream, KvInt8 q8, float* split_scratch, size_t split_floats,
                     KvFar far_kv) {
    if (T <= 0) return;
    if (n_kv < 1 || n_head % n_kv || (!q8.k && PROWS % (n_head / n_kv)) || pos0 + T > INT32_MAX || q8.fp4) {
        basalt::log::error("basalt", "gqa_prompt_attn: unsupported head layout or cell count (an NVFP4 cache: kv4_to_int8 first)");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (q8.k8v5) {
        launch_prompt_k8v5(q, q8, n_head, n_kv, pos0, T, out, st);
    } else if (q8.k) {
        const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
        if (p.warps == 4) launch_prompt_i8<4, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else if (p.splits == 1) launch_prompt_i8<8, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else launch_prompt_i8<8, true>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, p.splits, split_scratch, st, far_kv);
    } else {
        static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
        const int dev = opt_in_device();
        if (!raised[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(prompt_f16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmem16)) !=
                cudaSuccess) {
                basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed");
                std::exit(1);
            }
            raised[dev].store(true, std::memory_order_release);
        }
        const int pb = PROWS / (n_head / n_kv);
        const dim3 grid((unsigned) ((T + pb - 1) / pb), (unsigned) n_kv);
        prompt_f16_kernel<<<grid, PNW * 32, sizeof(PromptSmem16), st>>>(q, (const __half*) k_cache, (const __half*) v_cache,
                                                                         n_head, n_kv, pos0, T, out, far_kv, q8.cs);
    }
    check("gqa_prompt_attn");
}

void kv8_rotate_rows(float* x, int64_t rows, void* stream) {
    rotate_rows(x, rows, (cudaStream_t) stream);
}
void kv8_rotate_rows(uint16_t* x, int64_t rows, void* stream) {
    rotate_rows(reinterpret_cast<__nv_bfloat16*>(x), rows, (cudaStream_t) stream);
}


}  // namespace basalt::kernels
