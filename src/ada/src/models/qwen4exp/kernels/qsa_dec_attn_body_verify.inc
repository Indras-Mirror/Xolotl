// src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc - the verify and batch rows on tensor cores of
// qsa_dec_attn_body.inc: included by it once per shape (Q4_NS, Q4_SHAPE), after the chunk and merge part.
namespace Q4_NS {
namespace {

// ---- verify and batch rows of an INT8 cache on tensor cores (8 query heads per KV head), after NInfer's sparse_gqa compact
// kernel (src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh and cache.cuh, Apache-2.0): the query heads are the MMA's
// eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, the INT8 codes expanded to fp16 in shared memory.
// A row's arithmetic is fixed by the row alone: its selection's entries split into spans of VSPAN, a span runs as VT-entry
// tiles with the softmax online, two warps each take 16 entries of every tile, and their two partials combine into the
// span's chunk of the merge.  A block takes up to RP rows of one sequence when all of them select their whole prefix (then they read the same
// cells and share the staged tile), else one row.  So a row's bits depend neither on the window's width nor on its neighbours.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = 128;           // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
constexpr int VROW = HD + 8;         // fp16 tile row in halves (528 B): eight ldmatrix rows land in distinct banks
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // one NVFP4 row: 8 blocks of 18 bytes
// a staged NVFP4 row's stride in shared memory: 40 words, so the four rows a warp expands start 8 banks apart and the
// 32 blocks' words of one load land in 32 distinct banks
constexpr int NV4_SROW = 160;

// NVFP4: dims [0, 32) of block b of a staged raw row (`row`: 8 blocks of two E4M3 scales then 16 code bytes, byte j =
// dim j in its low nibble and dim 16 + j in its high one) decoded once to FP16 at `out`: E2M1 value x its group's E4M3
// scale. The block's 18 bytes are read as the five aligned words around them (an odd block starts 2 bytes into a word).
__device__ __forceinline__ void nv4_expand_block(const unsigned char* row, int b, __half* out) {
    const int off = 18 * b, o = off & 3;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(row + (off - o));
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) w[i] = wp[i];
    const __half2 sp = nv4_scale_pair(o ? (w[0] >> 16) : (w[0] & 0xffffu));   // {s_2b, s_2b + 1}
    const __half2 sc[2] = {__low2half2(sp), __high2half2(sp)};
    unsigned v[2][8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t d[4];
        e2m1x8_f16x2(__funnelshift_rc(w[k], w[k + 1], 16 + 8 * o), d);   // code bytes 4 k .. 4 k + 3
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // h = 0: the low nibbles (dims 4 k ..), 1: the high ones (dims 16 + 4 k ..)
            const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
            const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
            const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc[h]);
            const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc[h]);
            v[h][2 * k] = *reinterpret_cast<const unsigned*>(&v0);
            v[h][2 * k + 1] = *reinterpret_cast<const unsigned*>(&v1);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c)
            *reinterpret_cast<uint4*>(out + h * 16 + c * 8) = make_uint4(v[h][4 * c], v[h][4 * c + 1], v[h][4 * c + 2], v[h][4 * c + 3]);
}

// STG tiles' INT8 codes in flight, one fp16 tile (K, then V)
template <int STG> struct VSmem {
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC];
    alignas(16) uint16_t vs[STG][VT][NSC];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];                  // pool row of each entry of the span, -1 masked
};
// NVFP4: STG tiles' raw rows in flight (NV4_SROW apart), one fp16 tile. The smaller staging leaves room for one more
// block on an SM than the INT8 layout does.
template <int STG> struct VSmem4 {
    alignas(16) unsigned char kr[STG][VT * NV4_SROW];
    alignas(16) unsigned char vr[STG][VT * NV4_SROW];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];
};
template <int STG, bool FP4> using VSmemOf = std::conditional_t<FP4, VSmem4<STG>, VSmem<STG>>;
__device__ __forceinline__ void v_wait(int pending) {   // cp.async groups still allowed in flight
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// eight INT8 codes times their fp16 group scale, as eight fp16 (NInfer's sparse_gqa_expand): offset-binary bytes become
// the exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product
__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// The two warps' partials of a row combined, warp 1's into warp 0's (aliases the tiles once they are read).
template <int RP> struct VCombine {
    float acc[RP][G][HD];
    float m[RP][G], l[RP][G];
};

// RP rows a block, NW warps (two a row, the rest only stage and expand), STG tiles staged ahead
// FP4: the pools are NVFP4 rows (rotated K/V, q arrives rotated): the raw 144-byte rows are staged into the int8 slots
// and each 32-value block is decoded once to the fp16 tile (E2M1 value x E4M3 scale per 16, exact in fp16)
template <int RP, int NW, int STG, bool SEG, bool FP4 = false>
__global__ void __launch_bounds__(32 * NW) verify_attn(AttnArgs a) {
    if constexpr (G == 8) {
        using Sm = VSmemOf<STG, FP4>;
        static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(Sm) && STG <= 4, "verify_attn: shape");
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Sm& sm = *reinterpret_cast<Sm*>(smem_raw);
        constexpr int NT = 32 * NW;
        pdl_launch_dependents();
        pdl_wait();
        const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        int first = 0, len = a.n_rows;
        if constexpr (SEG) {
            const QsaSeg rw = a.tab.rows[z];
            if (rw.slot < 0) return;
            first = rw.first;
            len = rw.len;
        }
        // the packet of RP rows z falls in; it runs as one block when every row selects its whole prefix
        const int leader = first + (z - first) / RP * RP;
        const int pend = min(leader + RP, first + len);
        bool all_prefix = true;
        int max_ids = 0;
        for (int r = leader; r < pend; ++r) {
            const int32_t* st = a.steps + (size_t) r * kStepCount;
            const int w = __ldg(st + kStepWidth);
            all_prefix = all_prefix && w == __ldg(st + kStepNKv);
            max_ids = max(max_ids, w);
        }
        int r0 = leader, nr = pend - leader;
        if (!all_prefix) {
            r0 = z;
            nr = 1;
            max_ids = __ldg(a.steps + (size_t) z * kStepCount + kStepWidth);
        } else if (z != leader) {
            return;
        }
        const int e0 = span * VSPAN;
        if (e0 >= max_ids) return;   // the merge reads only the spans a row's width reaches
        const int ntiles = min(VTPS, (max_ids - e0 + VT - 1) / VT);
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) r0 * a.cap;
        const int g = warp >> 1, w = warp & 1;   // this warp's row of the packet and its 16 entries of each tile
        const bool live = g < nr && g < RP;
        const int row = r0 + (live ? g : 0);
        const int n_ids = __ldg(a.steps + (size_t) row * kStepCount + kStepWidth);
        // the query heads as the B operand (dimensions x heads), fp16
        uint32_t qf[HD / 16][2];
        {
            const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                const float2 x0 = __ldg(reinterpret_cast<const float2*>(q + 16 * k));
                const float2 x1 = __ldg(reinterpret_cast<const float2*>(q + 16 * k + 8));
                qf[k][0] = pack_h2(x0.x, x0.y);
                qf[k][1] = pack_h2(x1.x, x1.y);
            }
        }
        for (int j = t; j < ntiles * VT; j += NT) {
            const int e = e0 + j;
            int r = -1;
            if (e < max_ids) {
                const int cell = all_prefix ? e : __ldg(ids + e);
                const int page = pools.page_table[cell / a.page_size];
                if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            sm.row[j] = r;
        }
        auto stage = [&](int i, bool key) {
            const int* rr = sm.row + i * VT;
            if constexpr (FP4) {
                const uint8_t* src4 = key ? pools.k_q4 : pools.v_q4;
                unsigned char* d4 = key ? sm.kr[i % STG] : sm.vr[i % STG];   // rows NV4_SROW apart
                constexpr int PIECES = NV4_ROWB / 16;
                for (int j = t; j < VT * PIECES; j += NT) {
                    const int c = j / PIECES, o = j % PIECES;
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(d4 + c * NV4_SROW + o * 16, src4 + r * NV4_ROWB + o * 16);
                    else *reinterpret_cast<uint4*>(d4 + c * NV4_SROW + o * 16) = make_uint4(0, 0, 0, 0);
                }
            } else {
                int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                uint16_t(*dsc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                const int8_t* src = key ? pools.k_q : pools.v_q;
                const uint16_t* ssc = key ? pools.k_scale : pools.v_scale;
                for (int j = t; j < VT * (HD / 16); j += NT) {
                    const int c = j / (HD / 16), o = j % (HD / 16);
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(&dst[c][o * 16], src + r * HD + o * 16);
                    else *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
                for (int c = t; c < VT; c += NT) {
                    const long long r = rr[c];
                    if (r >= 0) cp_async8(&dsc[c][0], ssc + r * NSC);
                    else *reinterpret_cast<uint2*>(&dsc[c][0]) = make_uint2(0, 0);
                }
            }
        };
        auto expand = [&](int i, bool key) {
            if constexpr (FP4) {
                const unsigned char* s4 = key ? sm.kr[i % STG] : sm.vr[i % STG];
                for (int j = t; j < VT * (HD / 32); j += NT) {
                    const int c = j / (HD / 32), b = j % (HD / 32);
                    nv4_expand_block(s4 + c * NV4_SROW, b, &sm.tile[c][b * 32]);
                }
            } else {
                const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                const uint16_t(*sc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                for (int j = t; j < VT * (HD / 8); j += NT) {
                    const int c = j / (HD / 8), o = j % (HD / 8);
                    const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                    *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                        v_expand8(packed, __ushort_as_half(sc[c][o * 8 / KV_Q8_GROUP]));
                }
            }
        };
        constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head_dim)
        const float NEG = -INFINITY;
        float acc[HD / 16][4];
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};   // heads 2 lid and 2 lid + 1, log2 domain
        __syncthreads();   // the span's rows
        // commit groups K0 V0 K1 V1 ...: tile j's K is group 2 j, its V group 2 j + 1
        const int pro = min(STG, ntiles);
        for (int j = 0; j < pro; ++j) {
            stage(j, true);
            cp_async_commit();
            stage(j, false);
            cp_async_commit();
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int issued = 2 * min(ntiles, STG + i);
            v_wait(issued - (2 * i + 1));
            __syncthreads();
            expand(i, true);
            __syncthreads();
            const bool more = i + STG < ntiles;
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
            uint32_t pb[2] = {0u, 0u};
            float al[2] = {1.0f, 1.0f};
            if (live) {
                // four independent accumulators over the dimensions (k mod 4), added pairwise
                float sq[4][4] = {};
#pragma unroll
                for (int k = 0; k < HD / 16; ++k) {
                    uint32_t af[4];
                    ldsm_x4(af, &sm.tile[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]);
                    mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
                }
                float sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
                // sc: entries (w*16 + gid, w*16 + gid + 8) x heads (2 lid, 2 lid + 1)
                const int eb = e0 + i * VT + w * 16 + gid;
                const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
                const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
                const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
                const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
                float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
                // a head with no valid entry yet keeps -inf: zero probabilities, scale one
                const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
                al[0] = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
                al[1] = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
                m_run[0] = mn0;
                m_run[1] = mn1;
                const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
                l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
                l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
                // the probabilities as the B operand (entries x heads), NInfer's compact_probabilities exchange
                const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
                const int src = lid * 8 + gid / 2;
                const unsigned sel = (gid & 1) ? 0x7632 : 0x5410;
                pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
                pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
            }
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();   // the K tile read, V's codes here
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
            if (live) {
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc[n][0] *= al[0];
                    acc[n][1] *= al[1];
                    acc[n][2] *= al[0];
                    acc[n][3] *= al[1];
                    uint32_t af[4];
                    ldsm_x4_t(af, &sm.tile[w * 16 + (lane & 7) + (lane >> 4) * 8][n * 16 + ((lane >> 3) & 1) * 8]);
                    mma_16816(acc[n], af, pb[0], pb[1]);
                }
            }
        }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
        }
        // warp 1's partial into warp 0's: weights from the larger maximum, acc0 * w0 + acc1 * w1
        VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
        __syncthreads();   // every tile read
        if (live && w == 1) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                cb.acc[g][2 * lid][16 * n + gid] = acc[n][0];
                cb.acc[g][2 * lid + 1][16 * n + gid] = acc[n][1];
                cb.acc[g][2 * lid][16 * n + gid + 8] = acc[n][2];
                cb.acc[g][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
            }
            if (gid == 0) {
                cb.m[g][2 * lid] = m_run[0]; cb.m[g][2 * lid + 1] = m_run[1];
                cb.l[g][2 * lid] = l_run[0]; cb.l[g][2 * lid + 1] = l_run[1];
            }
        }
        __syncthreads();
        if (!live || w != 0) return;
        float w0[2], w1[2], mc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float m1 = cb.m[g][2 * lid + j], l1 = cb.l[g][2 * lid + j];
            mc[j] = fmaxf(m_run[j], m1);
            w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
            w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
            l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
        }
        float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            pa[(2 * lid) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid][16 * n + gid], w1[0], acc[n][0] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid + 1][16 * n + gid], w1[1], acc[n][1] * w0[1]);
            pa[(2 * lid) * HD + 16 * n + gid + 8] = fmaf(cb.acc[g][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid + 8] =
                fmaf(cb.acc[g][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = l_run[0];
            part_l[slot * G + 2 * lid + 1] = l_run[1];
        }
    }
}

// One query head of one row: verify_attn's chunks (one a span) in ascending order, in the log2 domain.
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    float mx = -INFINITY;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl], l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) s_w[c] = s_l[c] > 0.0f ? v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    float o = L > 0.0f ? acc / L : 0.0f;
    if (a.rot) {   // rotated pools: the merged head is in the rotated domain, turned back as attn_merge_dev does
        // (the same butterflies: each warp its 32 elements' lane bits, then each thread the high bits of its column)
        __shared__ float xs[HD];
        const int lane = d & 31;
        xs[d] = xolotl::kernels::fwht256_lane_bits(o, lane, 0.0625f);
        __syncthreads();
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] = xs[j * 32 + lane];
        xolotl::kernels::fwht256_high_bits(reg);
        o = reg[d >> 5];
    }
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + d] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + d) / 32, d & 31);
    }
}


bool a16(const void* p) { return ((uintptr_t) p & 15) == 0; }
int kv_mode_of(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr || p.v_q4 != nullptr)   // NVFP4 packed blocks, staged into the int8 rows
        return (p.k_q4 != nullptr && p.v_q4 != nullptr && p.kv_fp4 && a16(p.k_q4) && a16(p.v_q4) &&
                ((uintptr_t) p.k_q4 & 7) == 0) ? 6 : -1;
    if (p.k_q != nullptr)
        return (p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr && a16(p.k_q) && a16(p.v_q) &&
                ((uintptr_t) p.k_scale & 7) == 0 && ((uintptr_t) p.v_scale & 7) == 0) ? 1 : -1;
    return (p.k_pool != nullptr && p.v_pool != nullptr && a16(p.k_pool) && a16(p.v_pool)) ? 0 : -1;
}
// the dynamic shared memory opt-in, once per device
template <int MODE> void opt_in(void (*kernel)(AttnArgs), size_t bytes) {
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (!done[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes), "qsa_dec_attn");
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
        done[dev].store(true, std::memory_order_release);
    }
}
template <int KIND> void opt_in_merge(void (*kernel)(AttnArgs), size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::atomic<size_t> cap_set[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (bytes > cap_set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (bytes > cap_set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "qsa_dec_attn");
            cap_set[dev].store(bytes, std::memory_order_release);
        }
    }
}

// The launch shapes (a row's arithmetic is the same in each): a one-row call takes one row a block with six helper warps
// and all four tiles of a span staged at once; a wider call two rows a block (one sequence's whole-prefix rows share
// the tiles), one tile staged ahead.
constexpr int VNW_ONE = 8, VSTG_ONE = 4;
constexpr int VRP_WIDE = 2, VNW_WIDE = 2 * VRP_WIDE, VSTG_WIDE = 1;
template <bool SEG, bool FP4 = false> void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st, void* merge_after) {
    a.n_chunks = v_spans(a.cap);
    const dim3 grid((unsigned) v_spans(a.cap), (unsigned) a.n_kv_heads, (unsigned) n_rows);
    if (n_rows == 1) {
        constexpr auto k = verify_attn<1, VNW_ONE, VSTG_ONE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_ONE, FP4>);
        opt_in_merge<(FP4 ? 8 : 4) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_ONE), bytes, st, a);
    } else {
        constexpr auto k = verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_WIDE, FP4>);
        opt_in_merge<(FP4 ? 10 : 6) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_WIDE), bytes, st, a);
    }
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    launch_pdl(verify_attn_merge, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
}

}  // namespace
}  // namespace Q4_NS
