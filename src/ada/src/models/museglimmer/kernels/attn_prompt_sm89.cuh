// attn_prompt below sm_90, included by attn_prompt.cu: without tensor copies or transaction barriers, every warp
// loads a tile of keys and values into one swizzled stage, then the consumer warps run the sm_90 fragment math, so
// results match it row for row. Cells past the chunks end read as zeros, like the tensor maps out-of-bounds fill.

template <int KF, int kKeys>
struct CfgAda {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr size_t smem() { return (size_t) kStage; }
};

template <int KF, int kKeys>
__global__ void __launch_bounds__(CfgAda<KF, kKeys>::kThreads, 1)
    attn_prompt_kernel_ada(const PromptArgs a, int rows, int64_t cells, int64_t scale_at) {
    using C = CfgAda<KF, kKeys>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    extern __shared__ __align__(1024) uint8_t sm[];
    __half* const tile_kv = reinterpret_cast<__half*>(sm);
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], as the sm_90+ kernel splits them (shape())
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    // tile `tile` into the stage: keys then values, every thread a share
    const auto load = [&](int tile) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const int c0 = cell0(tile);
        for (int x = tid; x < n; x += C::kThreads) {
            const int row = x / per_row, c = x - row * per_row;
            const int part = row >= kKeys, rr = row - part * kKeys;
            const int64_t cell = (int64_t) c0 + rr;
            const uint8_t* base = static_cast<const uint8_t*>(part ? cache.v : cache.k);
            const int64_t cs = part ? cache.vcs : cache.cs;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (cell < cells) {
                const uint8_t* crow = base + cell * cs;
                if constexpr (C::kDirect) {
                    out = *reinterpret_cast<const uint4*>(crow + ((int64_t) h * HD + 8 * c) * 2);
                } else if constexpr (KF == (int) KvType::N4) {
                    const uint8_t* codes = crow + (int64_t) h * C::kRowB;
                    const uint8_t* scales = crow + scale_at;
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4 * c), scales[h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {   // int8: code times group scale, rounded to fp16 once like the sm_90 path
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half* scales = reinterpret_cast<const __half*>(crow + scale_at);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
            }
            *reinterpret_cast<uint4*>(tile_kv + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
        }
    };
    const bool computes = wp < active;
    int rlo[2] = {0, 0}, rhi[2] = {0, 0}, rrow[2] = {0, 0}, rhead[2] = {0, 0};
    bool rok[2] = {false, false};
    unsigned qf[KS][4] = {};
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (computes) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        __syncthreads();   // every warp is done reading the previous tile
        load(tile);
        __syncthreads();
        if (!computes) continue;
        const __half* Kt = tile_kv;
        const __half* Vt = tile_kv + kKeys * HD;
        float s[NK][4] = {};
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

template <int KF, int kKeys>
void launch_ada(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = CfgAda<KF, kKeys>;
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const int64_t scale_at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes (int8, NVFP4)
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_kernel_ada<KF, kKeys>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    kernel<<<grid, C::kThreads, C::smem(), st>>>(a, rows, cells, scale_at);
}
