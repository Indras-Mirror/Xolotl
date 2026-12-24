// src/models/qwen4exp/kernels/qsa_prompt_attn_body_warp.inc - the warp-tile kernel (v3) of
// qsa_prompt_attn_body.inc: included by it once per shape (Q4_NS, Q4_SHAPE), after its head's constants and helpers.
namespace Q4_NS {
namespace {

// ---- v3 (fp16, int8 or NVFP4 KV; adapted from Infernix, Apache-2.0, see THIRD_PARTY_LICENSES): each warp owns whole 16-cell tiles (cells w, w+4, ... of the list), runs q.k and p.v over all
// 256 dims with a single FP16 MMA (FP32 accumulate) and keeps its own online softmax and output accumulators in
// registers. Warps never sync during the loop; one merge at the end combines the four partial softmaxes. Each warp
// gathers its own tiles with cp.async into a private double-buffered stage. NVFP4 rows stage RAW and each lane
// decodes the code bytes its own MMA B fragments need straight into FP16, so only their scales are decoded into
// shared memory; the MMA path is then int8's with 4x the scale groups.
constexpr int TILE = 16;                   // cells per warp tile
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;               // bytes of one FP16 q row
constexpr int KROW = HD;                   // bytes of one int8 K or V row
constexpr int HALF_BYTES = TILE * KROW + TILE * 8;   // int8 K (or V) codes, then their scales (4 halves a cell)

constexpr int F16_ROW = HD * 2;                 // bytes of one fp16 K or V row
constexpr int F16_TILE_BYTES = TILE * F16_ROW;  // one fp16 K (or V) tile

// the v3 kernel's KV kinds: fp16 pools, int8 pools, NVFP4 pools (raw rows, decoded into the fragments at use)
constexpr int KV3_FP16 = 0, KV3_INT8 = 1, KV3_NVFP4 = 2;
constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // 144 B: one NVFP4 row, 8 blocks x 18 B
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;      // the raw NVFP4 tile (16 x 144 = 2304 B) cp.async stages
constexpr int NV4_SCALE_BYTES = TILE * 32;          // NVFP4: 16 FP16 scales (E4M3) per cell instead of 4
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // the raw rows, then their decoded scales
constexpr int NV4_RAW_OFF = 0;                      // the raw tile stages at the slot's start
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;        // and the scales right after it, where ksc / vsc read them

// A warp's stage is one K tile and one V tile (int8 or NVFP4 codes with their scales, or fp16 rows), each refilled as soon as it
// is consumed: the int8 block's shared memory then lets two blocks share an SM, as its registers do.
template <int KIND>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES : HALF_BYTES;
    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
    // the merge's rows overlay the stages, a slice of the dims at a time. NVFP4's slot is only its raw tile plus
    // the scales, so it takes four passes to fit the rows under it.
    static constexpr int PASSES = KIND == KV3_FP16 ? 1 : KIND == KV3_NVFP4 ? 4 : 2;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // merge row stride in floats
};
static_assert(NWARP * 12 * Smem3<KV3_FP16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_INT8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_INT8>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "merge rows overlay the stages");
// ROT (the gated NVFP4 kernel, below) parks its normalized output rows in two more slices after the merge rows and
// two more in S.q, 12 rows x HD / PASSES floats each (NVFP4 merges in four passes, so a slice is 12 x 64 floats).
static_assert((NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE + 2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES)) * 4 <=
              NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "the ROT output slices fit after the merge rows");
static_assert(2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES) * 4 <= (int) sizeof(Smem3<KV3_NVFP4>::q),
              "the ROT output slices fit in S.q");

// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t..4t+3} of a code row (what one
// ldmatrix lane receives), so q is stored in that order and the dot product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

// Four int8 codes (dims d..d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the
// FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code widened exactly and
// multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The two FP16 B registers of one 16-dim NVFP4 K group, from the four raw code bytes the lane's fragment needs (byte
// j of a block holds dim j's low nibble and dim 16 + j's high one): h = 0 for the low nibbles (group 2b), 1 for the
// high ones (group 2b + 1). b0 = {c0, c1} and b1 = {c2, c3} - the same registers widen_codes builds from the same
// four codes - each multiplied by scale, the key's FP16 scale for this group broadcast to both halves: code x scale
// is exact in FP16 (|code x scale| <= 6 x 448 = 2,688, at least 2^-10 when not zero, at most 8 significant bits), so folding it in costs
// nothing and lets every group accumulate into the same score.
__device__ __forceinline__ void nv4_k_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;   // {c0, c1} and {c2, c3} for h = 0
    const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    b0 = *reinterpret_cast<const uint32_t*>(&l);
    b1 = *reinterpret_cast<const uint32_t*>(&hh);
}

__device__ __forceinline__ void nv4_v_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& even,
                                                   uint32_t& odd) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
    const uint32_t p0 = __byte_perm(d[0], d[2], sel), p1 = __byte_perm(d[1], d[3], sel);
    const __half2 ve = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 vo = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The gate: attention's normalized value x times sigmoid of q_full's gate half y, as FP16 bits - gate_attn's
// expression, so the same bits. One definition for the merge epilogue and for ROT's, which gates after the
// rotation back.
__device__ __forceinline__ uint16_t gate_out(float x, float y) {
    return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
}

// GATE: the output gated by sigmoid of q_full's gate half and rounded to FP16 bits (gate_attn's expression) into o16, in
// place of the fp32 rows in attn. For NVFP4 (ROT below) q arrives UNROTATED and the kernel does the two FWHT-256
// rotations itself - q's in its prologue, the output's right before the gate - so the gated entry takes NVFP4 too;
// GATE is true for the fp16, int8 and NVFP4 kinds.
template <int KIND, bool GATE>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_warp_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3<KIND>& S = *reinterpret_cast<Smem3<KIND>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's first head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // NVFP4 with the gate (ROT): q arrives UNROTATED, so the warp rotates its own q rows here and rotates the
    // output back in its epilogue - what the unfused sequence does with fwht256_inplace_cuda before and after the
    // kernel. The same fwht256_regs and the same order, so the same bits.
    constexpr bool ROT = KIND == KV3_NVFP4 && GATE;
    constexpr int NQ = (G + NWARP - 1) / NWARP;   // this warp's q rows
    float qr[ROT ? NQ : 1][8];
    // q: power-of-two prescale over all 12 heads (keeps the FP16 products in range), then FP16 rows in k-step order;
    // rows 12..15 are zero. The max reads q in float4s (it is 16-byte aligned and G * HD is a multiple of 4, and the
    // max is order-independent, so the value is the same as the 4-byte loop's); ROT takes it over its rotated
    // registers, the values it stages.
    float qm = 0.0f;
    if constexpr (ROT) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;   // rows G..15 are never staged from qr (they are zero)
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qr[j][k] = r < G ? q[(size_t) r * HD + 32 * k + lane] : 0.0f;
            fwht256_regs(qr[j], lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qm = fmaxf(qm, fabsf(qr[j][k]));
        }
    } else {
        const float4* const qv = reinterpret_cast<const float4*>(q);
#pragma unroll
        for (int i = t; i < G * HD / 4; i += THREADS) {
            const float4 v = qv[i];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    if constexpr (ROT) {   // the rotated rows from the registers; d = lane + 32 * k is the element qr[j][k] holds.
                           // Two loops so the pad rows G..15 never index past qr.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = q_position(d);
                const float v = r < G ? qr[j][k] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
#pragma unroll
        for (int j = NQ; j < 16 / NWARP; ++j) {   // the pad rows: zeros
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int e = q_position(lane + 32 * k);
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(0.0f);
            }
        }
    } else {
        for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = KIND == KV3_FP16 ? d : q_position(d);
                const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
    }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE;
    unsigned char* stg = &S.stage[warp][0][0];
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n ? __ldg(ids + c) : -1;
    };
    // Gathers a tile's int8 K (or V) codes and scales into dst; cells past the list are zero-filled. r is the
    // tile's pool row (row_of, looked up an iteration ahead of the issue), -1 when the tile has no cell.
    auto issue_q8 = [&](long long r, const int8_t* codes, const void* scales, unsigned char* dst) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + (ok ? (size_t) rr * HD + c * 16 : 0), ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
            cp_async_zfill<8>(dst + TILE * KROW + lane * 8, ok ? (const void*) (sc + r * 8) : (const void*) sc, ok);
        }
    };

    // fp16 K or V rows of a tile (one 512-byte row per cell, a lane per 16-byte piece); cells past the list are zero-filled
    // (fp16 keeps its own loader flow: the page lookup sits here, at the issue point; the row-ahead pipeline
    // below only pays off for int8 and NVFP4)
    auto issue_f16 = [&](int cell, const uint16_t* pool, unsigned char* dst) {
        long long r = -1;
        if (cell >= 0) {
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, F16_ROW, lane), pool + (ok ? (size_t) rr * HD + lane * 8 : 0), ok);
        }
    };

    // NVFP4 K or V rows of a tile, staged RAW with cp.async into the stage slot (16 rows x 144 B = 2304 B; a 144-B
    // row stride spreads the fragment reads across banks, where a per-row 256-B region would put every row at bank
    // 0), so the copy overlaps the tile's own MMA work; q.k and p.v then decode the bytes their fragments need where
    // they use them, and decode_nvfp4_scales only the scales into shared memory. Rows are 16-byte aligned; a row
    // with no cell zfills to zero bytes, which decode to zero codes AND zero scales, like any other no-cell row.
    // r is the tile's pool row (row_of), -1 when the tile has no cell.
    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, unsigned char* dst) {
        constexpr int PIECES = TILE * (NV4_ROWB / 16);                  // 144 16-byte pieces, 4.5 per lane
        // fixed 5 trips for every lane: the __shfl_sync below needs all 32 lanes, and a lane-dependent trip count
        // would deadlock it; lanes past the tile clamp to the last row and skip the copy
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16), pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16,
                                   pool + (ok ? (size_t) rr * NV4_ROWB + pc * 16 : 0), ok);
            }
        }
    };

    // Decodes a staged raw NVFP4 tile's scales: the row's 16 E4M3 scales as FP16 halves (exact) in the scale
    // area above its raw rows, so q.k and p.v read the same ksc / vsc values the int8-shaped decode would give
    // (the codes decode into the MMA fragments where they are used). One (row,
    // block) item per quarter-lane (16 rows x 8 blocks = 128 items, 4 per lane); block b's two scale bytes are the
    // low half of word (18b >> 2) for b even and its high half for b odd. The reads are all of the raw area and the
    // writes all above it, so no lane can read another's write and the pass needs no barrier of its own - only the
    // trailing one, to publish the writes to the warp.
    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint32_t* const raw = reinterpret_cast<const uint32_t*>(dst + NV4_RAW_OFF);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, b = item & 7;
            const uint32_t w = raw[row * (NV4_ROWB / 4) + ((b * NV4_ROWB / 8) >> 2)];
            const uint32_t db = (b & 1) ? (w >> 16) : (w & 0xffffu);   // the two scale bytes
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * b) = nv4_scale_pair(db);   // 2b, 2b + 1
        }
        __syncwarp();
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = Smem3<KIND>::STAGE;   // the warp's V tile, after its K tile
    // r is the tile's pool row (int8 and NVFP4, row_of an iteration ahead); cell is its cell id (fp16, whose
    // issue_f16 looks the row up here from the cell)
    auto issue_k = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.k_pool, stg);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.k_q4, stg);
        else issue_q8(r, p.k_q, p.k_scale, stg);
    };
    auto issue_v = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.v_pool, stg + VOFF);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.v_q4, stg + VOFF);
        else issue_q8(r, p.v_q, p.v_scale, stg + VOFF);
    };
    // The pool row of a tile's cell in the K/V pools, -1 when the tile has no cell. One row_of per tile, an
    // iteration ahead of its use: the lookup does not sit at the issue point, where its global-load latency
    // would be paid, and K and V share one lookup. While tile j runs, r_a holds tile j + 1's row (issued after
    // tile j's q.k, so the page load has that much slack) and cell_p holds tile j + 2's cell, fetched one
    // iteration before row_of turns it into a row. int8 and NVFP4 only: fp16's issue_f16 looks the row up from
    // the cell at each issue.
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    const int c0 = my_tiles > 0 ? cell_of(warp) : -1;
    [[maybe_unused]] int cell_a = -1;   // fp16's own pipeline: tile j + 1's cell while tile j runs
    long long r0 = -1, r_a = -1;
    int cell_p = -1;
    if constexpr (KIND == KV3_FP16) {   // fp16's prologue: tile 1's cell is fetched
        if (my_tiles > 0) issue_k(r0, c0);   // AFTER the first tile's two commit groups (fetching it before them
        cp_async_commit();                   // slows fp16; int8 and NVFP4 want it earlier)
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
        cell_a = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    } else {   // int8 and NVFP4: r_a (tile j + 1's row) and cell_p (tile j + 2's cell)
        const int c1 = my_tiles > 1 ? cell_of(warp + NWARP) : -1;   // are computed before the first issue, so the
        cell_p = my_tiles > 2 ? cell_of(warp + 2 * NWARP) : -1;     // first loop iteration's issue has them ready
        r0 = row_of(c0);   // the first tile's row, computed directly
        r_a = row_of(c1);
        if (my_tiles > 0) issue_k(r0, c0);
        cp_async_commit();
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        const int SCOFF = KIND == KV3_NVFP4 ? NV4_SCALE_OFF : TILE * KROW;   // the decoded scales, after the codes
        const __half* ksc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(k_s + SCOFF);
        const __half* vsc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(v_s + SCOFF);
        cp_async_wait1();   // this tile's K is in (its V may still be coming)
        __syncwarp();
        if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg);   // only the raw K tile's scales, now

        // q.k: 16 k steps per cell pair; each 64-dim group's partial is scaled by that group's K scale
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        if constexpr (KIND == KV3_FP16) {   // K rows as stored: the B fragments of both 8-cell halves from one ldmatrix
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t a[4], b[4];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(b, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], a, b);
                mma16816(score[1], a, b + 2);
            }
        } else if constexpr (KIND == KV3_INT8) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = g * 4 + kk;
                uint32_t a[4], rb[2];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                uint32_t b[2];
                widen_codes(rb[0], b[0], b[1]);
                mma16816(acc[0], a, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816(acc[1], a, b);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ksc[key * 4 + g]), ks1 = __half2float(ksc[(key + 1) * 4 + g]);
                score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
            }
        }
        } else {   // NVFP4: each lane reads the raw code bytes its own B fragments need and builds the FP16 values
                   // straight from them, so the codes never become an int8 tile. For block b = g >> 1 the lane's
                   // four bytes are 4(lane & 3)..+3 of the block, of key rows lane >> 2 and 8 + (lane >> 2) (what
                   // ldsm_x2 handed over); their low nibbles are group 2b and their high nibbles group 2b + 1, so
                   // one read serves both groups. A B fragment belongs to the key of ITS row (lane >> 2, + 8 for
                   // the second), not to the accumulator's key 2(lane & 3), so the group scale goes into the
                   // fragment and - as in the fp16 path - all 16 groups accumulate straight into score.
            const int k_row = lane >> 2, k_off = 4 * (lane & 3);
            // two accumulator chains per n-tile, the even (h = 0) and odd (h = 1) k-steps: the 16-deep HMMA
            // dependency chain per score halves, and the chains add together before the softmax (an FP32
            // reassociation, so the score bits change, well inside the error bounds)
            float score_odd[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned char* const rb = k_s + NV4_RAW_OFF + 18 * b + 2 + k_off;
                const unsigned char* const r0 = rb + NV4_ROWB * k_row;
                const unsigned char* const r1 = rb + NV4_ROWB * (k_row + 8);
                const uint32_t w0 = *reinterpret_cast<const uint16_t*>(r0) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r0 + 2) << 16);
                const uint32_t w1 = *reinterpret_cast<const uint16_t*>(r1) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r1 + 2) << 16);
                uint32_t d0[4], d1[4];
                e2m1x8_f16x2(w0, d0);
                e2m1x8_f16x2(w1, d1);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * b + h;
                    uint32_t a[4], bb[2];
                    ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * g + (a_mat >> 1))));
                    nv4_k_frag_decoded(d0, h, __half2half2(ksc[k_row * 16 + g]), bb[0], bb[1]);
                    mma16816(h == 0 ? score[0] : score_odd[0], a, bb);
                    nv4_k_frag_decoded(d1, h, __half2half2(ksc[(k_row + 8) * 16 + g]), bb[0], bb[1]);
                    mma16816(h == 0 ? score[1] : score_odd[1], a, bb);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];
        }
        // K is consumed: the next tile's K streams in while the softmax and p.v run
        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_a, cell_a);
        cp_async_commit();

        // online softmax over the tile (log2 domain); cells past the list are masked
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : -INFINITY;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : -INFINITY;
            score[nt][2] = c < n ? score[nt][2] * qdown : -INFINITY;
            score[nt][3] = c + 1 < n ? score[nt][3] * qdown : -INFINITY;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = ex2(score[nt][0] - nm0);
            pr[nt][1] = ex2(score[nt][1] - nm0);
            pr[nt][2] = ex2(score[nt][2] - nm1);
            pr[nt][3] = ex2(score[nt][3] - nm1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == KV3_FP16) {   // p.v: p in FP16, V as stored (transposed ldmatrix gives the B fragments of two 8-dim blocks)
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        } else {
        // p.v: B = code * V scale in FP16. An int8 tile whose largest scale exceeds 256 decodes with scales
        // divided by 2^shift and p multiplied by 2^shift (exact), keeping every product finite. For NVFP4 the
        // largest |code x scale| is 6 x 448 = 2,688 < 65,504 (true E2M1 values x raw scale), so no FP16
        // product can overflow: the
        // shift is provably 0 there and the vmax scan, `up` and `down` are dead code.
        {
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg + VOFF);   // only the raw V tile's scales, now
            uint32_t pa[4];
            [[maybe_unused]] __half2 down = __float2half2_rn(1.0f);   // int8 reassigns it below
            if constexpr (KIND == KV3_NVFP4) {   // p goes into the MMA as it is
                pa[0] = pack_h2(pr[0][0], pr[0][1]);
                pa[1] = pack_h2(pr[0][2], pr[0][3]);
                pa[2] = pack_h2(pr[1][0], pr[1][1]);
                pa[3] = pack_h2(pr[1][2], pr[1][3]);
            } else {
                float vmax = 0.0f;
                const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
                vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
                for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
                int shift = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
                const float up = ldexpf(1.0f, shift);
                pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
                pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
                pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
                pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
                down = __float2half2_rn(ldexpf(1.0f, -shift));
            }
            const int key = 2 * lid;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                if constexpr (KIND == KV3_NVFP4) {   // the raw bytes this lane's fragments need: rows k, k + 1 and
                    const int v_d = 2 * (lane >> 2);   // k + 8, k + 9 at bytes d, d + 1 of block db >> 1; the low
                    const unsigned char* const rb = v_s + NV4_RAW_OFF + 18 * (db >> 1) + 2 + v_d;   // nibbles are
                    r[0] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * key);   // chunk db, the high ones
                    r[1] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 1));   // chunk db + 1, and the
                    r[2] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 8));   // rows pair as ldsm_x4_t
                    r[3] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 9));   // handed them over
                } else {
                    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
                    ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                }
                uint32_t d0[4], d1[4];
                if constexpr (KIND == KV3_NVFP4) {
                    e2m1x8_f16x2(r[0] | (r[1] << 16), d0);
                    e2m1x8_f16x2(r[2] | (r[3] << 16), d1);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    constexpr int NSC = KIND == KV3_NVFP4 ? 16 : 4;   // scales per cell
                    const int g = KIND == KV3_NVFP4 ? db + h : (db + h) >> 2;   // the 16-dim block this chunk covers
                    __half2 s01, s89;
                    if constexpr (KIND == KV3_NVFP4) {   // down is 1.0 for NVFP4, so the multiply is dropped
                        s01 = __halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]);
                        s89 = __halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]);
                    } else {
                        s01 = __hmul2(__halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]), down);
                        s89 = __hmul2(__halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]), down);
                    }
                    uint32_t e0, o0, e1, o1;
                    if constexpr (KIND == KV3_NVFP4) {   // the same pairs decode_v_pair built, from the raw bytes
                        nv4_v_frag_decoded(d0, h, s01, e0, o0);
                        nv4_v_frag_decoded(d1, h, s89, e1, o1);
                    } else {
                        decode_v_pair(r[2 * h], s01, e0, o0);
                        decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    }
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        }
        }
        __syncwarp();   // V is consumed: the next tile's V streams in while its q.k runs
        if (j + 1 < my_tiles) issue_v(r_a, cell_a);
        cp_async_commit();
        if constexpr (KIND == KV3_FP16) {   // fp16's own cell pipeline
            cell_a = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
        } else {   // tile j + 2's row for the next iteration's issues, and tile j + 3's cell one iteration further ahead
            r_a = j + 2 < my_tiles ? row_of(cell_p) : -1;
            cell_p = j + 3 < my_tiles ? cell_of(warp + (j + 3) * NWARP) : -1;
        }
    }
    cp_async_wait0();

    // merge the four partial softmaxes: row max and sum through smem, then every warp's rows, rescaled
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3<KIND>::PASSES, OSTRIDE = Smem3<KIND>::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
    // ROT: the normalized rows wait here between the merge and the rotation back - 12 rows x PD floats a slice,
    // one per pass: slices 0 and 1 right after the merge rows in the stage bytes, slices 2 and 3 in S.q (nothing
    // reads q after the main loop). The static_asserts above bound both.
    auto out_slice = [&](int pass) -> float* {
        float* const after = mrg + (size_t) NWARP * 12 * OSTRIDE;
        return pass < 2 ? after + pass * (12 * PD) : reinterpret_cast<float*>(&S.q[0]) + (pass - 2) * (12 * PD);
    };
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();   // the last slice is read
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE - pass * PD;
            float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE - pass * PD;
            if constexpr (KIND == KV3_FP16) {   // o[b][h] holds dims 16 b + 8 h + 2 lid, +1
                const int d = 16 * b + 2 * lid;
                *reinterpret_cast<float2*>(r0 + d) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                *reinterpret_cast<float2*>(r0 + d + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                if (gid + 8 < G) {
                    *reinterpret_cast<float2*>(r1 + d) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                    *reinterpret_cast<float2*>(r1 + d + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
                }
            } else {   // dims 16 b + 4 lid .. + 3: the K code order interleaves the two halves
                const int d = 16 * b + 4 * lid;
                *reinterpret_cast<float4*>(r0 + d) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                if (gid + 8 < G)
                    *reinterpret_cast<float4*>(r1 + d) =
                        make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
            }
        }
        __syncthreads();
        for (int i = t; i < G * PD / 4; i += THREADS) {
            const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            const float4 a = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
            [[maybe_unused]] const int d = pass * PD + dl;
            if constexpr (ROT) {   // unrotated and ungated: the pass below rotates and gates the whole row
                *reinterpret_cast<float4*>(out_slice(pass) + (size_t) r * PD + dl) = a;
            } else if constexpr (GATE) {
                const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                    make_ushort4(gate_out(a.x, g.x), gate_out(a.y, g.y), gate_out(a.z, g.z), gate_out(a.w, g.w));
            } else {
                *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
            }
        }
    }
    if constexpr (ROT) {
        __syncthreads();   // every slice is written
        // rotate each row back with the same fwht256_regs the q rotation used, then gate it into o16. Element
        // 32 * k + lane of the row sits in slice k / 2 at (k % 2) * 32 + lane.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
            if (r >= G) continue;   // rows G..15 were never written
            float reg[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                reg[k] = out_slice(k >> 1)[(size_t) r * PD + ((k & 1) << 5) + lane];
            fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = 32 * k + lane;
                o16[(size_t) r * HD + e] = gate_out(reg[k], qf[(size_t) r * 2 * HD + e]);
            }
        }
    }
}

}  // namespace
}  // namespace Q4_NS
