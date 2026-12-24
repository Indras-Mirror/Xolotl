// qsa_dec_attn_body.inc - the code of qsa_dec_attn.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/xolotl/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = Q4_SHAPE.heads / 2;            // query heads per KV head
constexpr int CHUNK = 64;        // cells per block (the reference's chunk: the partial sums depend on it)
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // int8 scales per row
// The draft kernel's cells per CTA, from the window's width: a narrow window gets more CTAs of one tile, a wide one fewer
// of up to four (the merge reads the same rule).
constexpr int DT = 64;
__device__ __forceinline__ int draft_tpc(int n_ids) {
    const int tiles = (n_ids + DT - 1) / DT;
    return tiles >= 256 ? 4 : tiles >= 96 ? 2 : 1;
}
int max_draft_chunks(int64_t cap) {
    const int64_t tiles = (cap + DT - 1) / DT;
    const int64_t m1 = tiles < 95 ? tiles : 95;
    const int64_t m2 = tiles >= 96 ? ((tiles < 255 ? tiles : 255) + 1) / 2 : 0;
    const int64_t m4 = tiles >= 256 ? (tiles + 3) / 4 : 0;
    int64_t m = m1 > m2 ? m1 : m2;
    if (m4 > m) m = m4;
    return (int) (m > 0 ? m : 1);
}

}  // namespace
}  // namespace Q4_NS

// the parts, in order: each is included once per shape, like this file
#include "qsa_dec_attn_body_chunk.inc"
#include "qsa_dec_attn_body_draft.inc"
#include "qsa_dec_attn_body_verify.inc"

namespace Q4_NS {

bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    return s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && kv_mode_of(pools) >= 0 &&
           pools.page_table != nullptr;
}

void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full,
                  float* attn_gated, void* xq, void* merge_after, bool rotate_out) {
    if (n_q <= 0) return;
    if (!Q4_NS::qsa_dec_attn_supported(pools, s) || cap <= 0 || !scratch || !ids || !steps || n_q > 65535) {
        xolotl::log::error("xolotl", "qsa_dec_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    const int mode = kv_mode_of(pools);
    AttnArgs a;
    a.q = q; a.p = pools; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.rot = rotate_out;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    if (mode == 6 && G == 8) {   // NVFP4 stores rotated keys, q arrives rotated; the merge un-turns when asked (rotate_out)
        a.n_rows = (int) n_q;
        verify_attn_launch<false, true>(a, (int) n_q, st, merge_after);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            xolotl::log::error("xolotl", "qsa_dec_attn: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 6) {
        constexpr size_t bytes = sizeof(ChunkSmem<6>);
        opt_in<6>(attn_chunk_v2<6, false>, bytes);
        launch_pdl(attn_chunk_v2<6, false>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 1 && n_q == 1 && cap >= 8192) {   // the draft layer's wide window (verify's cap is a few thousand cells)
        a.chunk = 0;
        a.n_chunks = max_draft_chunks(cap);
        constexpr size_t bytes = sizeof(DSmem);
        static std::atomic<bool> done[64];
        const int dev = opt_in_device("draft_attn");
        if (!done[dev].load(std::memory_order_acquire)) {
            opt_in_check(cudaFuncSetAttribute(draft_attn_chunk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "draft_attn");
            cudaFuncSetAttribute(draft_attn_chunk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
            done[dev].store(true, std::memory_order_release);
        }
        launch_pdl(draft_attn_chunk, dim3((unsigned) a.n_chunks, (unsigned) s.n_head_kv, 1u), dim3(DTHREADS), bytes, st, a);
    } else if (mode == 1 && G == 8) {
        a.n_rows = (int) n_q;
        verify_attn_launch<false>(a, (int) n_q, st, merge_after);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            xolotl::log::error("xolotl", "qsa_dec_attn: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 1) {
        constexpr size_t bytes = sizeof(ChunkSmem<1>);
        opt_in<1>(attn_chunk_v2<1, false>, bytes);
        launch_pdl(attn_chunk_v2<1, false>, grid, dim3(THREADS), bytes, st, a);
    } else {
        constexpr size_t bytes = sizeof(ChunkSmem<0>);
        opt_in<0>(attn_chunk_v2<0, false>, bytes);
        launch_pdl(attn_chunk_v2<0, false>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS + HD) * sizeof(float);
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    if (a.chunk == 0) {
        opt_in_merge<0>(draft_merge, mbytes);
        launch_pdl(draft_merge, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    } else {
        opt_in_merge<1>(attn_merge_v2, mbytes);
        launch_pdl(attn_merge_v2, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "qsa_dec_attn: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                      const float* q_full, float* attn_gated, void* xq, bool rotate_out) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        n_q > 65535 || t.n_rows < n_q) {
        xolotl::log::error("xolotl", "qsa_dec_attn_seg: unsupported geometry, table or buffers");
        std::exit(1);
    }
    if (mode != 0 && mode != 1 && mode != 6) {
        xolotl::log::error("xolotl", "qsa_dec_attn_seg: unsupported mode %d (0 fp16, 1 int8, 6 nvfp4)", mode);
        std::exit(1);
    }
    if (rotate_out && mode != 6) {
        xolotl::log::error("xolotl", "qsa_dec_attn_seg: rotate_out is only for NVFP4 mode 6");
        std::exit(1);
    }
    if (!rotate_out && mode == 6 && q_full != nullptr) {
        // the merge would read H·o; the gate is a function of the un-rotated value, so it cannot run there
        xolotl::log::error("xolotl", "qsa_dec_attn_seg: mode %d needs rotate_out to gate in the merge", mode);
        std::exit(1);
    }
    AttnArgs a;
    a.q = q; a.tab = t; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.rot = rotate_out;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    if ((mode == 1 || mode == 6) && G == 8) {
        if (mode == 6) verify_attn_launch<true, true>(a, (int) n_q, st, nullptr);
        else verify_attn_launch<true>(a, (int) n_q, st, nullptr);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            xolotl::log::error("xolotl", "qsa_dec_attn_seg: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    } else if (mode == 1) {   // INT8
        constexpr size_t bytes = sizeof(ChunkSmem<1>);
        opt_in<2>(attn_chunk_v2<1, true>, bytes);
        launch_pdl(attn_chunk_v2<1, true>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 6) {   // NVFP4: each row's pools from its slot, the packed blocks staged into int8 rows
        constexpr size_t bytes = sizeof(ChunkSmem<6>);
        opt_in<8>(attn_chunk_v2<6, true>, bytes);
        launch_pdl(attn_chunk_v2<6, true>, grid, dim3(THREADS), bytes, st, a);
    } else {   // FP16
        constexpr size_t bytes = sizeof(ChunkSmem<0>);
        opt_in<3>(attn_chunk_v2<0, true>, bytes);
        launch_pdl(attn_chunk_v2<0, true>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS + HD) * sizeof(float);
    opt_in_merge<1>(attn_merge_v2, mbytes);
    launch_pdl(attn_merge_v2, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "qsa_dec_attn_seg: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace Q4_NS
