// src/kernels/cuda/exl3_gemv.cu - EXL3 trellis decode + grouped small-batch linear (rows 1..8) for Xolotl.
//
// Format and arithmetic ported from exllamav3 (MIT, turboderp; third_party/exllamav3/NOTICE.md + LICENSE): codebook.cuh (3INST / MCG / mul1), exl3_dq.cuh
// (circular window), reconstruct.cu (in-tile tensor-core order), hadamard*.cuh (Sylvester 128).  Host oracle:
// src/core/exl3_ref.cpp (bit-exact vs exllamav3 on Ember-4 tensors).
//
// v1 (correctness first): three launches per grouped call -
//   pre : xr[r][k] = H128(x[r] * suh)                     fp32 scratch
//   main: z[r][n]  = sum_k xr[r][k] * W_hat[k][n]          one warp per 16-wide tile column per k-slice, fp32
//   post: y[r][n]  = H128(z[r]) * svh                      fp16
// Lane t of a warp decodes ring positions 8t..8t+7 of each tile, which land in tile columns t/4 and t/4 + 8 and
// tile rows 2(t%4) + {0,1,8,9} (reconstruct.cu:66-77), so a lane keeps 2 column sums per batch row and the 4
// lanes sharing columns reduce with two shuffles.
#include "strata/kernels/exl3.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::kernels::exl3 {
namespace {

constexpr int kWarpsMain = 4;   // k-slices per tile column (one warp each); 16 measured slower per window (16.5 vs 15.3 ms @16K)
constexpr int kTargetBlocks = 1024;   // split-K target: ~8 blocks of 4 warps per SM on the 4090 (128 SMs)
constexpr int kSplitMax = 32;

// job sources: a device array, or the jobs by value in the kernel parameters (graph-capture safe: no device copy)
struct JobsPtr {
    const Job* p;
    __device__ __forceinline__ const Job& operator[](int i) const { return p[i]; }
};
struct JobsVal {
    Job j[kMaxJobsByValue];
    __device__ __forceinline__ const Job& operator[](int i) const { return j[i]; }
};

// codebook.cuh:69-103 - bit-exact: fp16 add / fma round once, as the host oracle does in double.
__device__ __forceinline__ __half decode_code_h(uint32_t w, int cb) {
    if (cb == 2) {
        w *= 0x83DCD12Du;
        const uint32_t bsum = __dp4a(w, 0x01010101u, 0u);
        const __half h = __ushort_as_half((unsigned short) (0x6400u + bsum));
        return __hfma(h, __ushort_as_half((unsigned short) 0x1EEEu), __ushort_as_half((unsigned short) 0xC931u));
    }
    w = cb == 0 ? w * 89226354u + 64248484u : w * 0xCBAC1FEDu;
    w = (w & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __hadd(__ushort_as_half((unsigned short) (w & 0xFFFFu)), __ushort_as_half((unsigned short) (w >> 16)));
}
__device__ __forceinline__ float decode_code(uint32_t w, int cb) { return __half2float(decode_code_h(w, cb)); }

// end bit (exclusive) of ring position i: K*(i+1) for integer K, KA*(i+1) + (i+1)/2 for the half rates
// (step_bits: KA + 1 on odd positions, exl3_dq.cuh:267-294)
__device__ __forceinline__ int ring_end(int i, int k2) { return (k2 >> 1) * (i + 1) + (k2 & 1) * ((i + 1) >> 1); }

__device__ __forceinline__ uint32_t tile_word(const uint16_t* t, int i) {
    return (uint32_t) __ldg(t + 2 * i) | ((uint32_t) __ldg(t + 2 * i + 1) << 16);
}

// 16-bit window ending at ring bit `end` (MSB first = earliest bit; ring bit 0 = MSB of word 0)
__device__ __forceinline__ uint32_t window(const uint16_t* t, int words, int end) {
    const int bits = words * 32;
    int b = end - 16;
    if (b < 0) b += bits;
    const int wi = b >> 5, o = b & 31;
    const uint64_t v = ((uint64_t) tile_word(t, wi) << 32) | tile_word(t, wi + 1 == words ? 0 : wi + 1);
    return (uint32_t) (v >> (48 - o)) & 0xFFFFu;
}

__device__ __forceinline__ int tile_u16(int k2) { return 8 * k2; }   // 16K u16 = 16*KA + 8 for the half rates too

// v2 decode: lane t's 8 ring positions 8t..8t+7 span bits [ring_end(8t) - 16, ring_end(8t+7)) - at most 7K + 31 + 16 bits from
// a word boundary, so 4 consecutive (circular) 32-bit words hold every window.  The 4 word indices and the 8 window offsets
// are per-lane constants for a given K: computed once, then each tile is 4 loads + 8 funnel extracts + 8 code decodes
// (v1 read 2 words = 4 u16 loads per value).
struct LaneWin {
    int w[4];     // word indices (mod words)
    int s[8];     // right-shift of the 128-bit word window w0:w1:w2:w3 that leaves window q in the low 16 bits (16..112)
};

__device__ __forceinline__ LaneWin lane_win(int lane, int k2) {
    LaneWin L;
    const int words = 4 * k2;
    const int b0 = ring_end(8 * lane, k2) - 16;               // may be negative (lane 0 wraps to the ring's end)
    const int base = b0 >= 0 ? b0 >> 5 : -((-b0 + 31) >> 5);   // floor(b0 / 32)
#pragma unroll
    for (int i = 0; i < 4; ++i) L.w[i] = ((base + i) % words + words) % words;
#pragma unroll
    for (int q = 0; q < 8; ++q) L.s[q] = 112 - (ring_end(8 * lane + q, k2) - 16 - base * 32);
    return L;
}

struct LaneWords { uint32_t a, b, c, d; };

__device__ __forceinline__ LaneWords lane_load(const uint16_t* t, const LaneWin& L) {
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(t);
    return LaneWords{__ldg(tw + L.w[0]), __ldg(tw + L.w[1]), __ldg(tw + L.w[2]), __ldg(tw + L.w[3])};
}

__device__ __forceinline__ void lane_decode_words_h(const LaneWords& W, const LaneWin& L, int cb, __half w[8]) {
    const uint64_t hi = ((uint64_t) W.a << 32) | W.b;
    const uint64_t lo = ((uint64_t) W.c << 32) | W.d;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int sh = L.s[q];
        const uint64_t v = sh >= 64 ? hi >> (sh - 64) : (lo >> sh) | (hi << (64 - sh));
        w[q] = decode_code_h((uint32_t) v & 0xFFFFu, cb);
    }
}

__device__ __forceinline__ uint32_t h2u(__half a, __half b) {
    return (uint32_t) __half_as_ushort(a) | ((uint32_t) __half_as_ushort(b) << 16);
}

// d += A(16x16 f16, row-major) * B(16x8 f16, col-major), fp32 accumulate
// Turing (sm_75, issue #209) has no m16n8k16 f16 MMA: there it is two m16n8k8 MMAs on the K halves (a0/a1 + b0 = k 0-7,
// a2/a3 + b1 = k 8-15, the PTX fragment layouts of the two shapes line up), the same products accumulated in two steps.
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}


constexpr int kUnroll = 4;   // tiles whose words a lane has in flight at once (the loop is load-latency bound otherwise)

// 128-point Sylvester Hadamard over 128 threads in shared memory, orthonormal (hadamard.cu:147)
__device__ __forceinline__ float hadamard128_block(float v, float* sm) {
    const int i = threadIdx.x;
    sm[i] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float a = sm[i & ~step], b = sm[i | step];
        __syncthreads();
        sm[i] = (i & step) ? a - b : a + b;
        __syncthreads();
    }
    return sm[i] * 0.088388347648f;
}

// grid (max_k/128, n_jobs, rows), block 128
template <class P>
__global__ void pre_kernel(const __grid_constant__ P jobs, int rows, float* scratch) {
    __shared__ float sm[128];
    const Job j = jobs[blockIdx.y];
    const int kb = blockIdx.x * 128, r = blockIdx.z;
    if (kb >= j.k) return;
    const int i = kb + threadIdx.x;
    const int xi = j.in_map(i);
    const float xv = j.xf != nullptr ? j.xf[(size_t) r * j.x_stride + xi] : __half2float(j.x[(size_t) r * j.x_stride + xi]);
    const float v = xv * __half2float(j.suh[i]);
    const float h = hadamard128_block(v, sm);
    reinterpret_cast<__half*>(scratch + j.scratch_off)[(size_t) r * j.k + i] = __float2half_rn(h);   // fp16 xr (the MMA's B)
}

// grid (max_n/16, S, n_jobs), block 32 * kWarpsMain.  Split-K: block (tn, s) sums k-tiles [s*ts, (s+1)*ts) of tile column tn
// into its own partial z_s[r][n] (z = S partials of rows*n after xr); post_kernel adds the S partials (deterministic, no atomics).
// v3: one m16n8k16 MMA per tile.  A lane's 8 decoded ring positions are exactly its A fragment of W_hat^T (m = tile column
// lane/4 (+8), k = tile row 2(lane%4) + {0,1} (+8); reconstruct.cu's tensor-core order), B = 16 k x 8 batch rows of fp16 xr
// (lane loads row lane/4), so rows 1..8 cost one MMA instead of 16 FMAs + 4 loads per row.
template <class P>
__global__ __launch_bounds__(32 * kWarpsMain) void main_kernel_t(const __grid_constant__ P jobs, int rows, float* scratch, int S) {
    __shared__ float red[kWarpsMain][8][16];
    const Job j = jobs[blockIdx.z];
    const int tn = blockIdx.x, s = blockIdx.y;
    if (tn * 16 >= j.n) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int tks = j.k >> 4, tns = j.n >> 4, tw = tile_u16(j.k2);
    const int ts = (tks + S - 1) / S, tk_lo = s * ts, tk_hi = min(tks, tk_lo + ts);
    const __half* xh = reinterpret_cast<const __half*>(scratch + j.scratch_off);
    const bool live = g < rows;
    const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh + (size_t) (live ? g : 0) * j.k + 2 * c);   // (x[2c], x[2c+1])
    const LaneWin L = lane_win(lane, j.k2);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tk0 = tk_lo + warp; tk0 < tk_hi; tk0 += kWarpsMain * kUnroll) {
        LaneWords W[kUnroll];
        uint32_t B[kUnroll][2];   // issued with the weights (k 2c.. and 2c+8..; u32 = 2 halfs)
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int tk = tk0 + u * kWarpsMain;
            if (tk < tk_hi) W[u] = lane_load(j.trellis + ((size_t) tk * tns + tn) * tw, L);
            const bool ok = live && tk < tk_hi;
            B[u][0] = ok ? xg[tk * 8] : 0u;
            B[u][1] = ok ? xg[tk * 8 + 4] : 0u;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int tk = tk0 + u * kWarpsMain;
            if (tk >= tk_hi) break;
            __half w[8];
            lane_decode_words_h(W[u], L, j.cb, w);
            // q: bit0 -> k+1, bit1 -> k+8, bit2 -> m+8.  A regs: (m g, k 2c..) (m g+8, k 2c..) (m g, k 2c+8..) (m g+8, k 2c+8..)
            const uint32_t A[4] = {h2u(w[0], w[1]), h2u(w[4], w[5]), h2u(w[2], w[3]), h2u(w[6], w[7])};
            mma_16816(d, A, B[u][0], B[u][1]);
        }
    }
    // C: d0,d1 = (m g, batch rows 2c, 2c+1), d2,d3 = (m g+8, rows 2c, 2c+1)
    red[warp][2 * c][g] = d[0];
    red[warp][2 * c + 1][g] = d[1];
    red[warp][2 * c][g + 8] = d[2];
    red[warp][2 * c + 1][g + 8] = d[3];
    __syncthreads();
    if (threadIdx.x < 16 * rows) {
        const int r = threadIdx.x >> 4, cc = threadIdx.x & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsMain; ++w) v += red[w][r][cc];
        // partial s follows xr (rows*k floats reserved): z_s = scratch_off + rows*k + (s*rows + r)*n
        scratch[j.scratch_off + (size_t) rows * j.k + ((size_t) s * rows + r) * j.n + tn * 16 + cc] = v;
    }
}

// grid (max_n/128, n_jobs, rows), block 128
template <class P>
__global__ void post_kernel(const __grid_constant__ P jobs, int rows, const float* scratch, int S) {
    __shared__ float sm[128];
    const Job j = jobs[blockIdx.y];
    const int nb = blockIdx.x * 128, r = blockIdx.z;
    if (nb >= j.n) return;
    const int i = nb + threadIdx.x;
    const float* z = scratch + j.scratch_off + (size_t) rows * j.k + (size_t) r * j.n + i;
    float v = 0.0f;
    for (int s = 0; s < S; ++s) v += z[(size_t) s * rows * j.n];   // fixed order: deterministic
    const float h = hadamard128_block(v, sm);
    const float yv = h * __half2float(j.svh[i]);
    const int yi = j.out_map(i);
    if (j.yf != nullptr) j.yf[(size_t) r * j.y_stride + yi] = yv;
    else j.y[(size_t) r * j.y_stride + yi] = __float2half_rn(yv);
}

// h[r][i] = silu(g[r][i]) * u[r][i]
__global__ void swiglu_kernel(const float* g, const float* u, float* h, int n, long long gs, long long us, long long hs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    const float gv = g[(size_t) r * gs + i];
    h[(size_t) r * hs + i] = gv / (1.0f + __expf(-gv)) * u[(size_t) r * us + i];
}

// prefill: xr[t][i] = H128(x[t][in_map(i)] * suh[i]) fp16.  grid (k/128, rows), block 128
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void rows_in_kernel(const void* xp, int x_kind, const uint16_t* x_lo, long long ldx, const __half* suh, HeadMap m,
                               __half* xr, long long ldr) {
    __shared__ float sm[128];
    const int i = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    const size_t xi = (size_t) t * ldx + m(i);
    const uint16_t* x = (const uint16_t*) xp;
    float xv = x_kind == 2 ? ((const float*) xp)[xi] : x_kind == 1 ? bf16_bits_to_f32(x[xi]) : __half2float(__ushort_as_half(x[xi]));
    if (x_lo != nullptr) xv += bf16_bits_to_f32(x_lo[xi]);   // the prompt path's split-BF16 activation (hi + lo)
    const float v = xv * __half2float(suh[i]);
    xr[(size_t) t * ldr + i] = __float2half_rn(hadamard128_block(v, sm));
}

// prefill: y[t][out_map(i)] = H128(z[t])[i] * svh[i].  grid (n/128, rows), block 128
__global__ void rows_out_kernel(const float* z, long long ldz, const __half* svh, HeadMap m, float* y, long long ldy) {
    __shared__ float sm[128];
    const int i = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    y[(size_t) t * ldy + m(i)] = hadamard128_block(z[(size_t) t * ldz + i], sm) * __half2float(svh[i]);
}

// effective weight rows (head shim): w[o][i] = H128(w[o][chunk])[i] * suh[i], in place.  grid (k/128, rows), block 128
__global__ void eff_rows_kernel(__half* w, int k, const __half* suh) {
    __shared__ float sm[128];
    const int i = blockIdx.x * 128 + threadIdx.x;
    __half* row = w + (size_t) blockIdx.y * k;
    row[i] = __float2half_rn(hadamard128_block(__half2float(row[i]), sm) * __half2float(suh[i]));
}

// effective weight columns: within each 128-row block, w[o][c] = svh[n0 + o] * sum_o' H[o][o'] w[o'][c].  grid (k/32, rows/128)
__global__ void eff_cols_kernel(__half* w, int k, const __half* svh, int n0) {
    __shared__ float sm[128];
    const int o = blockIdx.y * 128 + threadIdx.x;
    const float sv = __half2float(svh[n0 + o]);
    for (int c = blockIdx.x * 32; c < blockIdx.x * 32 + 32; ++c) {
        const float v = hadamard128_block(__half2float(w[(size_t) o * k + c]), sm);
        __syncthreads();
        w[(size_t) o * k + c] = __float2half_rn(v * sv);
    }
}

// fp16 rows -> GGUF Q8_0 blocks (f16 d, 32 x int8), one warp per block of 32
__global__ void rows_q8_0_kernel(const __half* w, long long n_blocks, uint8_t* out) {
    const long long b = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = __half2float(w[b * 32 + lane]);
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    const float d = m / 127.0f;
    const int q = d > 0.0f ? __float2int_rn(v / d) : 0;
    uint8_t* blk = out + b * 34;
    if (lane == 0) *(__half*) blk = __float2half_rn(d);
    blk[2 + lane] = (uint8_t) (int8_t) q;
}

__global__ void decode_kernel(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, bool tr, int tn0 = 0) {
    const int tk = blockIdx.y, tn = blockIdx.x + tn0, lane = threadIdx.x;
    const int tns = n >> 4, tw = tile_u16(k2);
    const uint16_t* t = trellis + ((size_t) tk * tns + tn) * tw;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = lane * 8 + q;
        const int r = 2 * (lane & 3) + (q & 1) + ((q & 2) ? 8 : 0);
        const int c = (lane >> 2) + ((q & 4) ? 8 : 0);
        const __half v = __float2half_rn(decode_code(window(t, tw >> 1, ring_end(i, k2)), cb));
        if (tr) w[(size_t) ((tn - tn0) * 16 + c) * k + tk * 16 + r] = v;
        else w[(size_t) (tk * 16 + r) * n + tn * 16 + c] = v;
    }
}

// ---------------------------------------------------------------- device-driven routed experts (expert_grouped)
struct Rec {
    const uint16_t* tr;
    const __half* suh;
    const __half* svh;
    int k, n, k2, cb;
};

__device__ __forceinline__ Rec parse_rec(const uint8_t* p, const uint8_t** next) {
    Rec r;
    r.k2 = *(const uint16_t*) (p + 4);
    r.cb = *(const uint16_t*) (p + 6);
    r.k = (int) *(const uint32_t*) (p + 8);
    r.n = (int) *(const uint32_t*) (p + 12);
    r.suh = (const __half*) (p + 16);
    r.svh = (const __half*) (p + 16 + 2 * (size_t) r.k);
    r.tr = (const uint16_t*) (p + 16 + 2 * (size_t) r.k + 2 * (size_t) r.n);
    if (next) *next = p + record_bytes(r.k, r.n, r.k2);
    return r;
}

// role 0 gate, 1 up, 2 down of the expert blob at `blob`
__device__ __forceinline__ Rec blob_rec(const uint8_t* blob, int role) {
    const uint8_t* p = blob;
    Rec r = parse_rec(p, &p);
    if (role == 0) return r;
    r = parse_rec(p, &p);
    if (role == 1) return r;
    return parse_rec(p, nullptr);
}

// entry e -> its group (expert); false when e is past the device count
__device__ __forceinline__ bool entry_group(const int32_t* grp_start, const int32_t* n_groups, long long cap_groups, int e,
                                            int* g_out) {
    const int ng = min((long long) *n_groups, cap_groups);
    if (ng <= 0 || e >= grp_start[ng]) return false;
    int lo = 0, hi = ng - 1;   // largest g with grp_start[g] <= e
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid; else hi = mid - 1;
    }
    *g_out = lo;
    return true;
}

struct ExpArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_tok;
    long long cap_groups;
    const float* x;
    long long x_stride;
    int n_embd, n_ff;
    float* scratch;   // per entry: xg xu [2 n_embd] | zg zu [2 n_ff] | xd [n_ff] | zd [n_embd]
    float* out;
    // row-groups mode (expert_rows, the prompt path): rg_n >= 0 groups by value, group g = blob rg_blob[g] over entries
    // [rg_start[g], rg_start[g+1]); entry e = row e of the fp16 input xh and of out (ent_tok / ent_dst unused)
    int rg_n;
    float swiglu_limit;   // DeepSeek-V4 SwiGLU clamp (+inf: none)
    const uint8_t* rg_blob[kRowGroupsMax];
    int rg_start[kRowGroupsMax + 1];
    const __half* xh;
};

__device__ __forceinline__ const uint8_t* grp_blob(const ExpArgs& a, int g) {
    return a.rg_n >= 0 ? a.rg_blob[g] : (const uint8_t*) a.grp_ptr[g];
}

// entry e -> its group, either mode
__device__ __forceinline__ bool ent_group(const ExpArgs& a, int e, int* g_out) {
    if (a.rg_n < 0) return entry_group(a.grp_start, a.n_groups, a.cap_groups, e, g_out);
    if (a.rg_n <= 0 || e >= a.rg_start[a.rg_n]) return false;
    int g = 0;
    while (g + 1 < a.rg_n && a.rg_start[g + 1] <= e) ++g;
    *g_out = g;
    return true;
}

__device__ __forceinline__ float* ent_scratch(const ExpArgs& a, int e) {
    return a.scratch + (size_t) e * (size_t) (3 * a.n_embd + 3 * a.n_ff);
}

// 1: xg/xu = H128(x * suh) for gate and up.  grid (n_embd/128, cap_entries, 2), block 128
__global__ void exp_pre_gu(ExpArgs a) {
    __shared__ float sm[128];
    const int e = blockIdx.y, role = blockIdx.z;
    int g;
    if (!ent_group(a, e, &g)) return;
    const Rec r = blob_rec(grp_blob(a, g), role);
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float xv = a.rg_n >= 0 ? __half2float(a.xh[(size_t) e * a.x_stride + i]) : a.x[(size_t) a.ent_tok[e] * a.x_stride + i];
    const float v = xv * __half2float(r.suh[i]);
    const float h = hadamard128_block(v, sm);
    reinterpret_cast<__half*>(ent_scratch(a, e) + (size_t) role * a.n_embd)[i] = __float2half_rn(h);   // fp16 (MMA B)
}

// Weight-once tile column for one expert group: z_e[tn*16 .. +16] = xr_e . W_hat[:, tn*16 .. +16] for every entry e in [e0, e1)
// (the rows that routed to this expert).  Each decoded tile feeds up to kGrpB m16n8k16 B operands (8 rows each), so the expert's
// weights are decoded once per 8*kGrpB rows (once per verify window; ~once per prompt chunk).  xr_e = fp16 at ent_scratch(e) +
// x_off floats, z_e = fp32 at ent_scratch(e) + z_off floats.
// kGrpB B operands per decoded tile (1 for verify windows, where more cost registers; more on the prompt path), kUn tiles in flight
template <int kGrpB, int kUn = kUnroll>
__device__ __forceinline__ void tile_col_grp(const Rec& r, int tn, const ExpArgs& a, int e0, int e1, size_t x_off, size_t z_off,
                                             float (*red)[8][16]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int tks = r.k >> 4, tns = r.n >> 4, tw = tile_u16(r.k2);
    const LaneWin L = lane_win(lane, r.k2);
    bool first = true;
    for (int p0 = e0; p0 < e1; p0 += 8 * kGrpB) {
        const int nb = min(kGrpB, (e1 - p0 + 7) / 8);   // B operands in this pass
        const uint32_t* xg[kGrpB];
        bool live[kGrpB];
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            const int e = p0 + 8 * b + g;
            live[b] = b < nb && e < e1;
            xg[b] = reinterpret_cast<const uint32_t*>(reinterpret_cast<const __half*>(ent_scratch(a, live[b] ? e : e0) + x_off) + 2 * c);
        }
        float d[kGrpB][4];
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
        for (int tk0 = warp; tk0 < tks; tk0 += kWarpsMain * kUn) {
            LaneWords W[kUn];
            uint32_t B[kUn][kGrpB][2];   // every B fragment of the step issued with the weights (no load before each MMA)
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                const int tk = tk0 + u * kWarpsMain;
                if (tk < tks) W[u] = lane_load(r.tr + ((size_t) tk * tns + tn) * tw, L);
#pragma unroll
                for (int b = 0; b < kGrpB; ++b) {
                    const bool ok = tk < tks && live[b];
                    B[u][b][0] = ok ? __ldg(xg[b] + tk * 8) : 0u;
                    B[u][b][1] = ok ? __ldg(xg[b] + tk * 8 + 4) : 0u;
                }
            }
#pragma unroll
            for (int u = 0; u < kUn; ++u) {
                const int tk = tk0 + u * kWarpsMain;
                if (tk >= tks) break;
                __half w[8];
                lane_decode_words_h(W[u], L, r.cb, w);
                const uint32_t A[4] = {h2u(w[0], w[1]), h2u(w[4], w[5]), h2u(w[2], w[3]), h2u(w[6], w[7])};
#pragma unroll
                for (int b = 0; b < kGrpB; ++b)
                    if (b < nb) mma_16816(d[b], A, B[u][b][0], B[u][b][1]);   // nb uniform across the warp
            }
        }
#pragma unroll
        for (int b = 0; b < kGrpB; ++b) {
            if (b >= nb) break;
            const int c0 = p0 + 8 * b, nrow = min(8, e1 - c0);
            if (!first) __syncthreads();   // the previous reduce has read red
            first = false;
            red[warp][2 * c][g] = d[b][0];
            red[warp][2 * c + 1][g] = d[b][1];
            red[warp][2 * c][g + 8] = d[b][2];
            red[warp][2 * c + 1][g + 8] = d[b][3];
            __syncthreads();
            if (threadIdx.x < 16 * nrow) {
                const int rr = threadIdx.x >> 4, cc = threadIdx.x & 15;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarpsMain; ++w) v += red[w][rr][cc];
                (ent_scratch(a, c0 + rr) + z_off)[tn * 16 + cc] = v;
            }
        }
    }
}

// group g of the launch: false when g is past the device group count
__device__ __forceinline__ bool group_range(const ExpArgs& a, int g, int* e0, int* e1) {
    if (a.rg_n >= 0) {
        if (g >= a.rg_n) return false;
        *e0 = a.rg_start[g];
        *e1 = a.rg_start[g + 1];
        return *e1 > *e0;
    }
    const int ng = min((long long) *a.n_groups, a.cap_groups);
    if (g >= ng) return false;
    *e0 = a.grp_start[g];
    *e1 = a.grp_start[g + 1];
    return *e1 > *e0;
}

// 2: zg/zu.  grid (n_ff/16, cap_groups, 2), block 32*kWarpsMain
template <int GB, int UN = kUnroll>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_main_gu(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][16];
    const int g = blockIdx.y, role = blockIdx.z;
    int e0, e1;
    if (!group_range(a, g, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, g), role);
    tile_col_grp<GB, UN>(r, blockIdx.x, a, e0, e1, (size_t) role * a.n_embd, 2 * (size_t) a.n_embd + (size_t) role * a.n_ff, red);
}

// 3: g = H128(zg)*svh_g, u = H128(zu)*svh_u, h = silu(g)*u, xd = H128(h * suh_d).  grid (n_ff/128, cap_entries), block 128
__global__ void exp_mid(ExpArgs a) {
    __shared__ float sm[128];
    const int e = blockIdx.y;
    int g;
    if (!ent_group(a, e, &g)) return;
    const uint8_t* blob = grp_blob(a, g);
    const Rec rg = blob_rec(blob, 0), ru = blob_rec(blob, 1), rd = blob_rec(blob, 2);
    float* s = ent_scratch(a, e);
    const float* zg = s + 2 * (size_t) a.n_embd;
    const float* zu = zg + a.n_ff;
    float* xd = s + 2 * (size_t) a.n_embd + 2 * (size_t) a.n_ff;
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float gv = hadamard128_block(zg[i], sm) * __half2float(rg.svh[i]);
    __syncthreads();
    const float uv = hadamard128_block(zu[i], sm) * __half2float(ru.svh[i]);
    __syncthreads();
    const float L = a.swiglu_limit;   // +inf: fminf / fmaxf leave the values unchanged
    const float gc = fminf(gv, L), uc = fminf(fmaxf(uv, -L), L);
    const float hv = gc / (1.0f + __expf(-gc)) * uc;
    reinterpret_cast<__half*>(xd)[i] = __float2half_rn(hadamard128_block(hv * __half2float(rd.suh[i]), sm));
}

// 4: zd.  grid (n_embd/16, cap_groups), block 32*kWarpsMain
template <int GB, int UN = kUnroll>
__global__ __launch_bounds__(32 * kWarpsMain) void exp_main_d(ExpArgs a) {
    __shared__ float red[kWarpsMain][8][16];
    int e0, e1;
    if (!group_range(a, blockIdx.y, &e0, &e1)) return;
    const Rec r = blob_rec(grp_blob(a, blockIdx.y), 2);
    tile_col_grp<GB, UN>(r, blockIdx.x, a, e0, e1, 2 * (size_t) a.n_embd + 2 * (size_t) a.n_ff, 2 * (size_t) a.n_embd + 3 * (size_t) a.n_ff, red);
}

// 5: out[dst] = H128(zd) * svh_d.  grid (n_embd/128, cap_entries), block 128
__global__ void exp_post_d(ExpArgs a) {
    __shared__ float sm[128];
    const int e = blockIdx.y;
    int g;
    if (!ent_group(a, e, &g)) return;
    const Rec r = blob_rec(grp_blob(a, g), 2);
    const float* zd = ent_scratch(a, e) + 2 * (size_t) a.n_embd + 3 * (size_t) a.n_ff;
    const int i = blockIdx.x * 128 + threadIdx.x;
    a.out[(size_t) (a.rg_n >= 0 ? e : a.ent_dst[e]) * a.n_embd + i] = hadamard128_block(zd[i], sm) * __half2float(r.svh[i]);
}

}  // namespace

cudaError_t expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                           const int32_t* ent_dst, const int32_t* ent_tok, long long cap_groups, long long cap_entries,
                           const float* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                           cudaStream_t stream, float swiglu_limit, int grp_b) {
    if (cap_entries <= 0) return cudaSuccess;
    if (n_embd % 128 || n_ff % 128 || cap_entries > 65535 || cap_groups <= 0 || cap_groups > 65535) return cudaErrorInvalidValue;
    ExpArgs a{};
    a.grp_ptr = grp_ptr; a.grp_start = grp_start; a.n_groups = n_groups; a.ent_dst = ent_dst; a.ent_tok = ent_tok;
    a.cap_groups = cap_groups; a.x = x; a.x_stride = x_stride; a.n_embd = n_embd; a.n_ff = n_ff; a.scratch = scratch; a.out = out;
    a.rg_n = -1;
    a.swiglu_limit = swiglu_limit;
    const unsigned ce = (unsigned) cap_entries;
    exp_pre_gu<<<dim3(n_embd / 128, ce, 2), 128, 0, stream>>>(a);
    const unsigned cg = (unsigned) cap_groups;
    if (grp_b >= 8) exp_main_gu<8, 2><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_gu<1><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    exp_mid<<<dim3(n_ff / 128, ce), 128, 0, stream>>>(a);
    if (grp_b >= 8) exp_main_d<8, 2><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_d<1><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    exp_post_d<<<dim3(n_embd / 128, ce), 128, 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t expert_rows(const RowGroups& rg, const __half* x, long long x_stride, int n_embd, int n_ff, float* scratch, float* out,
                        cudaStream_t stream, float swiglu_limit) {
    if (rg.n <= 0) return cudaSuccess;
    const int rows = rg.start[rg.n];
    if (rg.n > kRowGroupsMax || rows <= 0 || rows > 65535 || n_embd % 128 || n_ff % 128) return cudaErrorInvalidValue;
    ExpArgs a{};
    a.cap_groups = rg.n; a.x_stride = x_stride; a.n_embd = n_embd; a.n_ff = n_ff; a.scratch = scratch; a.out = out;
    a.rg_n = rg.n; a.xh = x;
    a.swiglu_limit = swiglu_limit;
    for (int g = 0; g < rg.n; ++g) a.rg_blob[g] = rg.blob[g];
    for (int g = 0; g <= rg.n; ++g) a.rg_start[g] = rg.start[g];
    const unsigned ce = (unsigned) rows, cg = (unsigned) rg.n;
    exp_pre_gu<<<dim3(n_embd / 128, ce, 2), 128, 0, stream>>>(a);
    static const int pf_gb = [] { const char* v = std::getenv("XOLOTL_EXL3_PF_GB"); return v != nullptr ? std::atoi(v) : 8; }();   // 8: 4K random-token prompt 1,355 -> 1,317 ms vs 4
    if (pf_gb == 8) exp_main_gu<8, 2><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_gu<4><<<dim3(n_ff / 16, cg, 2), 32 * kWarpsMain, 0, stream>>>(a);
    exp_mid<<<dim3(n_ff / 128, ce), 128, 0, stream>>>(a);
    if (pf_gb == 8) exp_main_d<8, 2><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    else exp_main_d<4><<<dim3(n_embd / 16, cg), 32 * kWarpsMain, 0, stream>>>(a);
    exp_post_d<<<dim3(n_embd / 128, ce), 128, 0, stream>>>(a);
    return cudaGetLastError();
}

int split_k(const Job* jobs, int n_jobs) {
    if (n_jobs <= 0) return 1;
    int max_n = 0, min_tks = 1 << 30;
    for (int i = 0; i < n_jobs; ++i) { max_n = std::max(max_n, jobs[i].n); min_tks = std::min(min_tks, jobs[i].k >> 4); }
    static const int cap = [] {   // XOLOTL_EXL3_SPLIT=N caps S (1 = the v2 one-block-per-column kernel), for A/B
        const char* e = std::getenv("XOLOTL_EXL3_SPLIT");
        return e != nullptr && std::atoi(e) > 0 ? std::min(kSplitMax, std::atoi(e)) : kSplitMax;
    }();
    static const long long target = [] {   // XOLOTL_EXL3_TARGET=N blocks (tuning)
        const char* e = std::getenv("XOLOTL_EXL3_TARGET");
        return e != nullptr && std::atoll(e) > 0 ? std::atoll(e) : (long long) kTargetBlocks;
    }();
    const long long base = (long long) (max_n / 16) * n_jobs;
    int S = (int) std::min<long long>(cap, (target + base - 1) / std::max<long long>(1, base));
    S = std::min(S, std::max(1, min_tks / kWarpsMain));   // every warp keeps >= 1 k-tile
    return std::max(1, S);
}

size_t assign_scratch(Job* jobs, int n_jobs, int rows) {
    const int S = split_k(jobs, n_jobs);
    size_t off = 0;
    for (int i = 0; i < n_jobs; ++i) {
        jobs[i].scratch_off = (long long) off;
        off += (size_t) rows * (size_t) (jobs[i].k + (size_t) S * jobs[i].n);
    }
    return off;
}

namespace {
template <class P>
cudaError_t launch_linear(const Job* jobs_host, const P& src, int n_jobs, int rows, float* scratch, cudaStream_t stream) {
    if (n_jobs <= 0) return cudaSuccess;
    if (rows < 1 || rows > 8) return cudaErrorInvalidValue;
    int max_k = 0, max_n = 0;
    for (int i = 0; i < n_jobs; ++i) {
        const Job& j = jobs_host[i];
        if (j.k % 128 || j.n % 128 || j.k2 < 2 || j.k2 > 16 || ((j.k2 & 1) && j.cb != 2)) return cudaErrorInvalidValue;
        max_k = std::max(max_k, j.k);
        max_n = std::max(max_n, j.n);
    }
    const int S = split_k(jobs_host, n_jobs);
    pre_kernel<P><<<dim3(max_k / 128, n_jobs, rows), 128, 0, stream>>>(src, rows, scratch);
    const dim3 g(max_n / 16, S, n_jobs), b(32 * kWarpsMain);
    main_kernel_t<P><<<g, b, 0, stream>>>(src, rows, scratch, S);
    post_kernel<P><<<dim3(max_n / 128, n_jobs, rows), 128, 0, stream>>>(src, rows, scratch, S);
    return cudaGetLastError();
}
}  // namespace

cudaError_t grouped_linear(const Job* jobs_host, const Job* jobs_dev, int n_jobs, int rows, float* scratch,
                           cudaStream_t stream) {
    return launch_linear(jobs_host, JobsPtr{jobs_dev}, n_jobs, rows, scratch, stream);
}

cudaError_t grouped_linear_v(const Job* jobs_host, int n_jobs, int rows, float* scratch, cudaStream_t stream) {
    if (n_jobs > kMaxJobsByValue) return cudaErrorInvalidValue;
    JobsVal v{};
    for (int i = 0; i < n_jobs; ++i) v.j[i] = jobs_host[i];
    return launch_linear(jobs_host, v, n_jobs, rows, scratch, stream);
}

cudaError_t swiglu(const float* g, long long g_stride, const float* u, long long u_stride, float* h, long long h_stride, int n,
                   int rows, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    swiglu_kernel<<<dim3((n + 255) / 256, rows), 256, 0, stream>>>(g, u, h, n, g_stride, u_stride, h_stride);
    return cudaGetLastError();
}

cudaError_t rows_in(const void* x, int x_kind, const uint16_t* x_lo, long long ldx, const __half* suh, HeadMap m, int k,
                    int rows, __half* xr, long long ldr, cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (k % 128 || rows > 65535 || x_kind < 0 || x_kind > 2) return cudaErrorInvalidValue;
    rows_in_kernel<<<dim3(k / 128, rows), 128, 0, stream>>>(x, x_kind, x_lo, ldx, suh, m, xr, ldr);
    return cudaGetLastError();
}

cudaError_t rows_out(const float* z, long long ldz, const __half* svh, HeadMap m, int n, int rows, float* y, long long ldy,
                     cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (n % 128 || rows > 65535) return cudaErrorInvalidValue;
    rows_out_kernel<<<dim3(n / 128, rows), 128, 0, stream>>>(z, ldz, svh, m, y, ldy);
    return cudaGetLastError();
}

cudaError_t effective_rows_q8_0(const uint16_t* trellis, const __half* suh, const __half* svh, int k, int n, int k2, int cb,
                                int n0, int n1, __half* scratch, uint8_t* q8_out, cudaStream_t stream) {
    if (k % 128 || n % 128 || n0 % 128 || n1 % 128 || n0 < 0 || n1 > n || n1 <= n0 || (n1 - n0) > 65535) return cudaErrorInvalidValue;
    const int rows = n1 - n0;
    decode_kernel<<<dim3(rows / 16, k / 16), 32, 0, stream>>>(trellis, k, n, k2, cb, scratch, true, n0 / 16);
    eff_rows_kernel<<<dim3(k / 128, rows), 128, 0, stream>>>(scratch, k, suh);
    eff_cols_kernel<<<dim3(k / 32, rows / 128), 128, 0, stream>>>(scratch, k, svh, n0);
    const long long nb = (long long) rows * k / 32;
    rows_q8_0_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, stream>>>(scratch, nb, q8_out + (size_t) n0 * (k / 32) * 34);
    return cudaGetLastError();
}

cudaError_t decode_matrix(const uint16_t* trellis, int k, int n, int k2, int cb, __half* w, cudaStream_t stream,
                          bool transposed) {
    if (k % 16 || n % 16 || k2 < 2 || k2 > 16) return cudaErrorInvalidValue;
    decode_kernel<<<dim3(n / 16, k / 16), 32, 0, stream>>>(trellis, k, n, k2, cb, w, transposed);
    return cudaGetLastError();
}

}  // namespace strata::kernels::exl3
