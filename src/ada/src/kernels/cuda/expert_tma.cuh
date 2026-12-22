#pragma once
// src/kernels/cuda/expert_tma.cuh - expert_tile.cuh's NVFP4 products on a producer/consumer pipeline: the same work items
// (ROWS weight rows x one tile of up to TT entries of one expert over the whole K) and the same arithmetic, so an entry's
// bits are expert_tile.cuh's at any tile shape, pair count or company. Device code only; targets the a-variant of the
// architecture (see expert_tile.cuh).
//
// The schedule follows NInfer's TMA expert kernel (src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh,
// Apache-2.0): persistent blocks walk the call's work items; one producer warp fills NS shared-memory stages of K 256
// (each weight row's four 36-byte blocks of the stage, 144 bytes, and each entry's 256 activations) with 16-byte
// cp.async pieces that land on a full barrier, and runs ahead into the next item while CW consumer warps decode,
// multiply and store the last one; each consumer warp frees a stage on its empty barrier. Every row starts on a 16-byte
// boundary: the blobs are 16-byte aligned and a row is a multiple of 144 bytes. (One bulk copy a 144-byte row piece
// streams at a third of the rate: the copy engine's per-request cost.)

#include "kernels/cuda/expert_tile.cuh"

namespace xolotl::kernels::xt {


constexpr int kTmaGroupF32 = 80;                    ///< bytes of a staged FP32 16-value group (64 + 16: no bank conflicts)

/// The shape of a call: CW consumer warps of 16 weight rows each, PW producer warps (the copies of a stage split over
/// them), tiles of up to TT entries, NS stages. F32: gate/up stages
/// the FP32 rows themselves (16-value groups at kTmaGroupF32 bytes) and rounds them to f16 as it reads them, the bits
/// expert_rows gives. KS: the values of k a stage carries (the stage size shapes the copies, not the order a row's products
/// are summed in).
template<int K, int CW_, int TT_, int NS_, bool F32_ = false, int KS_ = 256, int PW_ = 1>
struct TmaCfg {
    static constexpr int CW = CW_, TT = TT_, NS = NS_, ROWS = 16 * CW_, PW = PW_, NT = 32 * (CW_ + PW_);
    static constexpr bool F32 = F32_;
    static constexpr int KS = KS_, RS = KS_ / 64 * 36;      ///< bytes of a weight row's stage
    static constexpr int ROWB = K / 64 * 36;                ///< bytes of a weight row
    static constexpr int KC = K / KS_;
    /// a staged activation row's stride (a row and 16 or 64 bytes more: no bank conflicts)
    static constexpr int AST = F32 ? KS_ / 16 * kTmaGroupF32 + 64 : 2 * KS_ + 16;
    static constexpr int W_SLOT = ROWS * RS, A_SLOT = TT * AST;
    static constexpr int SLOT = W_SLOT + A_SLOT + 16;       ///< + the item header {group, first entry, entries}
    static constexpr int SMEM = NS * SLOT + 2 * NS * 8;
    static_assert(K % KS_ == 0 && TT % 8 == 0 && TT <= 32 && ROWS <= 256 && SLOT % 16 == 0, "tile shape");
    static_assert(SMEM <= 99 * 1024, "stages fit an SM's shared memory");
};

namespace tma {

__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n" ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed (counted in the barrier's arrivals)
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
// a stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}

/// One consumer warp's products of one item: acc over the item's KC stages (from stage s), freeing each stage.
/// GU: smem rows [0, ROWS / 2) are gate rows, the rest the same up rows; A rows g and g + 8 are gate and up row 8 w + g.
/// Down: A rows g and g + 8 are channels 16 w + 2 g and the next.
template<bool GU, class C, int NB>
__device__ __forceinline__ void consume(uint8_t* smem, uint64_t* full, uint64_t* empty, int& s, uint32_t& ph,
                                        float (&acc)[NB][4][4]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? C::ROWS / 2 + 8 * w + g : 16 * w + 2 * g + 1;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(full + s, ph);
        const uint8_t* W = smem + s * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
#pragma unroll
        for (int h = 0; h < C::KS / 64; ++h) {
            uint32_t pa[8], pb[8];
            decode_row<kNvfp4>(W + ra * C::RS, 0, h, c, pa);
            decode_row<kNvfp4>(W + rb * C::RS, 0, h, c, pb);
            uint4 b[NB][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if constexpr (C::F32) {   // group 4 h + c: word j = (value j, value j + 8), as expert_rows packs it
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + (4 * h + c) * kTmaGroupF32;
                    const float4 v0 = *reinterpret_cast<const float4*>(ar), v1 = *reinterpret_cast<const float4*>(ar + 16);
                    const float4 v2 = *reinterpret_cast<const float4*>(ar + 32), v3 = *reinterpret_cast<const float4*>(ar + 48);
                    const auto pk = [](float lo, float hi) {
                        const __half2 x = __floats2half2_rn(lo, hi);
                        return *reinterpret_cast<const uint32_t*>(&x);
                    };
                    b[nb][0] = make_uint4(pk(v0.x, v2.x), pk(v0.y, v2.y), pk(v0.z, v2.z), pk(v0.w, v2.w));
                    b[nb][1] = make_uint4(pk(v1.x, v3.x), pk(v1.y, v3.y), pk(v1.z, v3.z), pk(v1.w, v3.w));
                } else {
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + 128 * h + 32 * c;
                    b[nb][0] = *reinterpret_cast<const uint4*>(ar);
                    b[nb][1] = *reinterpret_cast<const uint4*>(ar + 16);
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const uint4& bb = b[nb][m >> 1];
                    if (m & 1) mma16816<false>(acc[nb][m], a, bb.z, bb.w);
                    else mma16816<false>(acc[nb][m], a, bb.x, bb.y);
                }
            }
        }
        fence_reads();
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
}

/// The producer warp's stages of one item (tile `tile`, row block `rblk`): GU: rows [0, ROWS / 2) are gate rows
/// rblk * ROWS / 2.., the rest the same up rows, the activations the entries' token rows of X [row][K]; down: rows
/// rblk * ROWS.. of the down matrix, the activations the entries' rows of H [entry][K]. `before_act(group)` runs once
/// before the item's first activation copy (its weights may already be on their way). Returns the item's group.
template<bool GU, class C, class F>
__device__ __forceinline__ int produce_item(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P,
                                            const NativeExpertLayout& L, const void* __restrict__ X, int tile, int rblk,
                                            int& s, uint32_t& ph, int* t3, F&& before_act) {
    const int lane = threadIdx.x & 31, pw = (int) (threadIdx.x >> 5) - C::CW;
    find_tile<C::TT>(P, tile, t3);
    __syncwarp();
    const int gi = t3[0], e0 = t3[1], n = t3[2];
    __syncwarp();
    if (gi < 0) {   // past the call's tiles: the end mark, a header of group -1 for the consumers
        bar_wait(empty + s, ph ^ 1u);
        if (pw == 0 && lane == 0) {
            *reinterpret_cast<int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT) = -1;
            bar_arrive(full + s);
        }
        cp_arrive(full + s);
        return -1;
    }
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const auto rowbase = [&](int r) -> const uint8_t* {
        if (GU) {
            const bool up = r >= C::ROWS / 2;
            const int i = rblk * C::ROWS / 2 + (up ? r - C::ROWS / 2 : r);
            return blob + (up ? L.up_off : 0) + (size_t) i * C::ROWB;
        }
        return blob + L.down_off + (size_t) (rblk * C::ROWS + r) * C::ROWB;
    };
    const auto arow_of = [&](int t) { return GU ? P.tok[e0 + t] : e0 + t; };
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(empty + s, ph ^ 1u);
        uint8_t* W = smem + s * C::SLOT;
        uint8_t* A = W + C::W_SLOT;
        if constexpr (C::KC == 1 && C::PW == 1 && !C::F32) {
            static_assert(((C::ROWS * C::RS) & 15) == 0 && (!GU || (((C::ROWS / 2) * C::RS) & 15) == 0),
                          "16-byte bulk copy");
            if (pw == 0 && lane == 0) {
                int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
                hd[0] = gi; hd[1] = e0; hd[2] = n;
                const uint64_t pol = evict_first_policy();
                if constexpr (GU) {
                    constexpr uint32_t half_b = (C::ROWS / 2) * C::RS;
                    const size_t row_off = (size_t) (rblk * C::ROWS / 2) * C::ROWB;
                    bar_expect_tx(full + s, 2 * half_b);
                    bulk_g2s(W, blob + row_off, half_b, full + s, pol);
                    bulk_g2s(W + half_b, blob + L.up_off + row_off, half_b, full + s, pol);
                } else {
                    constexpr uint32_t tot_b = C::ROWS * C::RS;
                    bar_expect_tx(full + s, tot_b);
                    bulk_g2s(W, blob + L.down_off + (size_t) (rblk * C::ROWS) * C::ROWB, tot_b, full + s, pol);
                }
                bar_arrive(full + s);
            }
        } else {
            if (pw == 0 && lane == 0) {   // the header, released by its own arrival
                int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
                hd[0] = gi; hd[1] = e0; hd[2] = n;
                bar_arrive(full + s);
            }
            // the weights: 9 16-byte pieces a row, piece id = lane + 32 k over (row, piece)
            constexpr int WP = C::RS / 16, WN = C::ROWS * WP;
#pragma unroll 4
            for (int id = lane + 32 * pw; id < WN; id += 32 * C::PW) {
                const int r = id / WP, pc = id - r * WP;
                cp_async16(W + r * C::RS + 16 * pc, rowbase(r) + q * C::RS + 16 * pc);
            }
        }
        if (q == 0) before_act(gi);
        // the activations: 32 16-byte pieces an entry (64 FP32: piece p of group p / 4 at its 16 p % 4 bytes)
        if constexpr (GU && C::F32) {
            const float* XF = static_cast<const float*>(X);
            constexpr int FPC = C::KS / 4;
            for (int id = lane + 32 * pw; id < n * FPC; id += 32 * C::PW) {
                const int t = id / FPC, pc = id % FPC;
                cp_async16(A + t * C::AST + (pc >> 2) * kTmaGroupF32 + 16 * (pc & 3),
                           XF + (size_t) arow_of(t) * (C::KC * C::KS) + q * C::KS + 4 * pc);
            }
        } else {
            constexpr int APC = C::KS / 8;
            for (int id = lane + 32 * pw; id < n * APC; id += 32 * C::PW) {
                const int t = id / APC, pc = id % APC;
                cp_async16(A + t * C::AST + 16 * pc, static_cast<const uint16_t*>(X) + (size_t) arow_of(t) * (C::KC * C::KS) +
                                                         q * C::KS + 8 * pc);
            }
        }
        cp_arrive(full + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
    return gi;
}

/// The producer warps: every item of this block (item = tile * nblk + row block), stage after stage, then the end mark. `pre`: the first
/// item's first weights are issued before the wait for the previous kernel (constant data).
template<bool GU, class C, bool PDL = true>
__device__ __forceinline__ void produce(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P,
                                        const NativeExpertLayout& L, const void* __restrict__ X, int nblk, bool pre) {
    int s = 0;
    uint32_t ph = 0;
    __shared__ int t3[C::PW][3];
    bool waited = !pre;
    for (int item = blockIdx.x;; item += gridDim.x)
        if (produce_item<GU, C>(smem, full, empty, P, L, X, item / nblk, item % nblk, s, ph, t3[(int) (threadIdx.x >> 5) - C::CW],
                                [&](int) {
                                    if (!waited) {   // the first activations come from the previous kernel
                                        if constexpr (PDL) pdl_wait();
                                        waited = true;
                                    }
                                }) < 0)
            break;
    if (!waited) { if constexpr (PDL) pdl_wait(); }
}

/// The consumer warps' side of one item from stage s: its header, then the products and the stores. GU: h rows
/// (f16, xh_pos) of the entries; down: out rows dst[e] [n_embd] (fp32). Returns the item's group.
template<bool GU, class C>
__device__ __forceinline__ int consume_item(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P,
                                            const NativeExpertLayout& L, int rblk, int& s, uint32_t& ph,
                                            uint16_t* __restrict__ H, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    bar_wait(full + s, ph);   // the header of the item's first stage
    const int* hd = reinterpret_cast<const int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT);
    const int gi = hd[0], e0 = hd[1], n = hd[2];
    if (gi < 0) return -1;   // the end mark
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const float s0 = expert_scale<kNvfp4>(blob, L, GU ? 0 : 2), s1 = GU ? expert_scale<kNvfp4>(blob, L, 1) : 0.0f;
    const int pos = GU ? xh_pos(rblk * C::ROWS / 2 + 8 * w + g) : rblk * C::ROWS + 16 * w + 2 * g;
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        consume<GU, C, NB>(smem, full, empty, s, ph, acc);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t >= n) continue;
                if constexpr (GU) {
                    const float hv = swiglu(L, __fmul_rn(chains(acc[nb], p), s0), __fmul_rn(chains(acc[nb], 2 + p), s1));
                    H[(size_t) (e0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(hv));
                } else {
                    const float2 v = make_float2(__fmul_rn(chains(acc[nb], p), s0), __fmul_rn(chains(acc[nb], 2 + p), s0));
                    *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + pos) = v;
                }
            }
    };
    // the n8 blocks as a template constant (a runtime bound leaves predicated MMAs in the pipe)
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
    return gi;
}

template<class C>
__device__ __forceinline__ void init_bars(uint64_t* full, uint64_t* empty) {
    if (threadIdx.x == 0) {
        for (int s = 0; s < C::NS; ++s) {
            bar_init(full + s, 32 * C::PW + 1);   // the producer lanes' copies and the header
            bar_init(empty + s, C::CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
}

}  // namespace tma

/// Gate/up with the SwiGLU on the pipeline: writes h [entry][n_ff] (f16, xh_pos) as gate_up_kernel. X: the token rows,
/// f16 at xh_pos (expert_rows) or, C::F32, the FP32 rows. A grid of at most the
/// call's work items (tiles x 2 n_ff / ROWS); each block walks the items blockIdx.x + i gridDim.x.
template<int K, class C, bool PDL = true>
__global__ void __launch_bounds__(C::NT, 1) gate_up_tma(Plan P, NativeExpertLayout L, const void* __restrict__ X,
                                                        uint16_t* __restrict__ H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = 2 * (int) L.n_ff / C::ROWS;
    tma::init_bars<C>(full, empty);
    if constexpr (PDL) { pdl_wait(); pdl_launch_dependents(); }   // the plan
    __syncthreads();
    if ((int) (threadIdx.x >> 5) >= C::CW) {
        tma::produce<true, C, PDL>(smem, full, empty, P, L, X, nblk, false);
        return;
    }
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x;; item += gridDim.x)
        if (tma::consume_item<true, C>(smem, full, empty, P, L, item % nblk, s, ph, H, nullptr) < 0) break;
#else
    (void) P; (void) L; (void) X; (void) H;
    __trap();
#endif
}

/// Down on the pipeline: writes rows dst[e] [n_embd] (fp32) of the entries as down_kernel (no finish). A programmatic
/// dependent of gate/up: the plan and the first item's weights before its wait.
template<int K, class C, bool PDL = true>
__global__ void __launch_bounds__(C::NT, 1) down_tma(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ H,
                                                     float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = (int) L.n_embd / C::ROWS;
    tma::init_bars<C>(full, empty);   // the plan came before gate/up
    __syncthreads();
    if ((int) (threadIdx.x >> 5) >= C::CW) {
        tma::produce<false, C, PDL>(smem, full, empty, P, L, H, nblk, true);
        if constexpr (PDL) pdl_launch_dependents();
        return;
    }
    if constexpr (PDL) { pdl_wait(); pdl_launch_dependents(); }   // before any write
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x;; item += gridDim.x)
        if (tma::consume_item<false, C>(smem, full, empty, P, L, item % nblk, s, ph, nullptr, out) < 0) break;
#else
    (void) P; (void) L; (void) H; (void) out;
    __trap();
#endif
}

}  // namespace xolotl::kernels::xt
