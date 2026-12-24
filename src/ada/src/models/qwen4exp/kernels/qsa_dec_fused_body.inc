// qsa_dec_fused_body.inc - the code of qsa_dec_fused.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/xolotl/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256, ID = Q4_SHAPE.idx_dim, R = 4, ROT = 64, THREADS = 256;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
// IEEE single-precision operations without flush-to-zero, as a file built without fast math emits them
__device__ __forceinline__ float abs_ieee(float x) { float y; asm("abs.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float max_ieee(float a, float b) { float y; asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float div_ieee(float a, float b) { float y; asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

// native_qsa.cu's norm<256> for one row of n_cols <= 256 (thread d holds column d, x = 0 past n_cols): the scale
__device__ __forceinline__ float norm_scale256(float x, int d, int n_cols, float epsilon, float* sums) {
    float partial = 0.0f;
    if (d < n_cols) partial += x * x;
    partial = warp_sum(partial);
    const int lane = d % 32;
    if (lane == 0) sums[d / 32] = partial;
    __syncthreads();
    partial = lane < THREADS / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    return rsqrtf(mean + epsilon);
}

struct RopeArgs {
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    const int32_t* mtab;
    RopeTab rt;
};

// native_rope.cu's apply<TAB> on a row held in shared memory (pairs below n_rot/2 rotate in place)
template <bool TAB>
__device__ __forceinline__ void rope_row(float* row, int pos, int d, const RopeArgs& ra) {
    float r0 = 0.0f, r1 = 0.0f;
    const int pair = d;
    if (pair < ROT / 2) {
        float c, s;
        if (!(TAB && rope_tab_cs(ra.rt, mrope_pos(ra.mtab, pos, pair), pair, c, s))) {
            const float theta_extrap = mrope_pos(ra.mtab, pos, pair) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, s);
        }
        const float a = row[pair], b = row[pair + ROT / 2];
        r0 = a * c - b * s;
        r1 = a * s + b * c;
    }
    __syncthreads();
    if (pair < ROT / 2) {
        row[pair] = r0;
        row[pair + ROT / 2] = r1;
    }
    __syncthreads();
}

// kv_q8.cu's kv_append_q8_kernel for one row of one KV head: thread d holds value d; groups of 64 are warp pairs.
// The same finite-scale arithmetic as that kernel (q8_1_finite + q8_group_quant), so a huge value cannot store an
// inf scale here either; this file runs with fast math, so the division keeps its pinned form.
__device__ __forceinline__ void append_q8_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size,
                                              const int32_t* table, int8_t* codes, uint16_t* scales, int8_t* host_codes,
                                              uint16_t* host_scales, float* wmax) {
    const int groups = HD / KV_Q8_GROUP, g = d / KV_Q8_GROUP, t = d % KV_Q8_GROUP;
    const float xq = xolotl::kernels::q8_1_finite(x);
    float a = abs_ieee(xq);
    for (int o = 16; o > 0; o >>= 1) a = max_ieee(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((d & 31) == 0) wmax[d >> 5] = a;
    __syncthreads();
    const float amax = max_ieee(wmax[2 * g], wmax[2 * g + 1]);
    const xolotl::kernels::q8_group gs = xolotl::kernels::q8_group_quant(amax);
    int q = 0;
    if (gs.sf > 0.0f) {
        q = __float2int_rn(div_ieee(xq, gs.sf));
        q = q < -gs.qcap ? -gs.qcap : (q > gs.qcap ? gs.qcap : q);
    }
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * n_kv_heads + h) * page_size + (pos % page_size);
        codes[row * HD + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) scales[row * groups + g] = gs.sbits;
    }
    if (host_codes != nullptr) {
        const long long row = ((pos / page_size) * n_kv_heads + h) * page_size + (pos % page_size);
        host_codes[row * HD + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) host_scales[row * groups + g] = gs.sbits;
    }
    __syncthreads();
}

// native_qsa_indexer.cu's append<TAB> for one row (pos_base 0). Thread d < ID owns column d of the tail, the dead row and
// the pooled rows (it alone reads and writes them), so the loads go out first and no barrier orders them; the RoPE angle
// is taken before the norm's reduction.
template <bool TAB>
__device__ __forceinline__ void indexer_append_row(const float* raw, int pos, const float* gamma, float epsilon,
                                                   float* tail, float* dead, float* pooled, int ps, int32_t* block_pos,
                                                   int max_cells, const RopeArgs& ra, float* values, float* partials, int rope_off) {
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    const bool fold = pos == 0 || slot == R - 1;       // the row completes a block (or is the first)
    float incoming = 0.0f, tl[R - 1] = {}, g = 0.0f, dd = 0.0f;
    if (d < ID) {
        incoming = raw[d];
        if (fold) {
#pragma unroll
            for (int j = 0; j < R - 1; ++j) tl[j] = tail[j * ID + d];
            g = gamma[d];
            if (pos != 0) dd = dead[d];
        }
    }
    if (d < ID) {
        incoming = __half2float(__float2half_rn(incoming));
        if (slot < R - 1) tail[slot * ID + d] = incoming;
    }
    if (!fold) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : R * b;
    float c = 0.0f, sn = 0.0f;
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        if (!(TAB && rope_tab_cs(ra.rt, pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos + rope_off, pair), pair, c, sn))) {
            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos + rope_off, pair)) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, sn);
        }
    }
    float mean = 0.0f;
    if (d < ID) {
        float sum = pos == 0 ? incoming : tl[0];
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tl[j]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float square_sum = 0.0f;
    if (d < ID) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / ID + epsilon);
    if (d < ID) values[d] = scale * mean * g;
    __syncthreads();
    if (d < ID) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? a * c - z * sn : a * sn + z * c;
        }
        pooled[std::size_t(b) * ps + d] = y;
        if (pos == 0) dead[d] = y;
        else pooled[std::size_t(b + 1) * ps + d] = dd;
        if (d == 0 && pos != 0) *block_pos = rope_pos;
    }
    __syncthreads();
}

// indexer_append_row on a raw value already loaded, with this thread's column of the tail (tl), the dead row (dd) and the
// norm weight (g) held in registers across the window's rows (it alone reads and writes that column); the stores and the
// arithmetic are indexer_append_row's.
template <bool TAB>
__device__ __forceinline__ void indexer_append_reg(float incoming, int pos, float (&tl)[R - 1], float& dd, float g,
                                                   float epsilon, float* tail, float* dead, float* pooled, int ps,
                                                   int32_t* block_pos, int max_cells, const RopeArgs& ra, float* values,
                                                   float* partials, int rope_off) {
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    const bool fold = pos == 0 || slot == R - 1;
    if (d < ID) {
        incoming = __half2float(__float2half_rn(incoming));
        if (slot < R - 1) {
            tail[slot * ID + d] = incoming;
#pragma unroll
            for (int j = 0; j < R - 1; ++j)
                if (j == slot) tl[j] = incoming;
        }
    }
    if (!fold) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : R * b;
    float c = 0.0f, sn = 0.0f;
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        if (!(TAB && rope_tab_cs(ra.rt, pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos + rope_off, pair), pair, c, sn))) {
            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos + rope_off, pair)) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, sn);
        }
    }
    float mean = 0.0f;
    if (d < ID) {
        float sum = pos == 0 ? incoming : tl[0];
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tl[j]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float square_sum = 0.0f;
    if (d < ID) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / ID + epsilon);
    if (d < ID) values[d] = scale * mean * g;
    __syncthreads();
    if (d < ID) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? a * c - z * sn : a * sn + z * c;
        }
        pooled[std::size_t(b) * ps + d] = y;
        if (pos == 0) {
            dead[d] = y;
            dd = y;
        } else {
            pooled[std::size_t(b + 1) * ps + d] = dd;
        }
        if (d == 0 && pos != 0) *block_pos = rope_pos;
    }
    __syncthreads();
}

// kv_post_kernel's indexer block (the tail snapshot, then the rows' appends in order) with its loads taken first: the
// first PRE rows' cells, rotary offsets and raw values, and this thread's columns of the tail, the dead row and the norm
// weight, which no other thread reads or writes. Plain loads: none may move above the caller's pdl_wait.
template <bool TAB>
__device__ __forceinline__ void indexer_rows_pre(const QsaDecKvPost& a, int n, int n_kv, const RopeArgs& ra, float* values,
                                                 float* partials) {
    constexpr int PRE = 8;
    const int d = threadIdx.x;
    const int pstride = a.pos_stride > 0 ? a.pos_stride : n_kv;
    int pos[PRE], off[PRE];
    float in[PRE];
#pragma unroll
    for (int t = 0; t < PRE; ++t) {
        pos[t] = -1;
        off[t] = 0;
        in[t] = 0.0f;
        if (t < n) {
            pos[t] = a.steps[(size_t) t * kStepCount + kStepPos];
            off[t] = a.pos_k != nullptr ? a.pos_k[(size_t) t * pstride] - pos[t] : 0;
            if (d < ID) in[t] = a.idx_raw[(size_t) t * ID + d];
        }
    }
    float tl[R - 1] = {}, dd = 0.0f, g = 0.0f;
    if (d < ID) {
#pragma unroll
        for (int j = 0; j < R - 1; ++j) tl[j] = a.tail[j * ID + d];
        dd = a.dead[d];
        g = a.idx_k_norm[d];
        if (a.tail_snap != nullptr) {
#pragma unroll
            for (int j = 0; j < R - 1; ++j) a.tail_snap[j * ID + d] = tl[j];
        }
    }
#pragma unroll
    for (int t = 0; t < PRE; ++t) {
        if (t < n) {
            indexer_append_reg<TAB>(in[t], pos[t], tl, dd, g, a.eps, a.tail, a.dead, a.pooled, a.pooled_stride,
                                    a.block_pos, a.max_cells, ra, values, partials, off[t]);
            __syncthreads();
        }
    }
    for (int t = PRE; t < n; ++t) {
        const int p = a.steps[(size_t) t * kStepCount + kStepPos];
        const int o = a.pos_k != nullptr ? a.pos_k[(size_t) t * pstride] - p : 0;
        const float x = d < ID ? a.idx_raw[(size_t) t * ID + d] : 0.0f;
        indexer_append_reg<TAB>(x, p, tl, dd, g, a.eps, a.tail, a.dead, a.pooled, a.pooled_stride, a.block_pos,
                                a.max_cells, ra, values, partials, o);
        __syncthreads();
    }
}

// Scale first, then visit the index bits in ascending order, as fwht256_kernel does: the five low bits in registers
// across each warp, then one exchange through scratch and the three high bits of each thread's column in registers.
template <int N>
__device__ __forceinline__ void fwht_row(float (&value)[N], float* scratch, int d) {
#pragma unroll
    for (int i = 0; i < N; ++i) value[i] *= 1.0f / 16.0f;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, value[i], bit);
            value[i] = (d & bit) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) scratch[i * HD + d] = value[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float reg[HD / 32];
#pragma unroll
        for (int j = 0; j < HD / 32; ++j) reg[j] = scratch[i * HD + j * 32 + (d & 31)];
#pragma unroll
        for (int step = 1; step < HD / 32; step *= 2) {   // bit 32 step
#pragma unroll
            for (int j = 0; j < HD / 32; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float x = reg[j + k], y = reg[j + k + step];
                    reg[j + k] = __fadd_rn(x, y);
                    reg[j + k + step] = __fsub_rn(x, y);
                }
            }
        }
        value[i] = reg[d >> 5];
    }
}

// Pack one NVFP4 group into the shared 144-byte row layout.
__device__ __forceinline__ void append_fp4_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size,
                                               const int32_t* table, uint8_t* pool, uint8_t* host_pool) {
    const int lane = d & 31, b = d >> 5;
    uint8_t byte;
    uint16_t sbits;
    const float amax = kv4_amax16(x);
    const uint32_t sc_byte = kv4_group_scale(amax);
    const float s = kv4_e4m3_value(sc_byte);
    const uint32_t qc = kv4_group_code(x, s);
    const uint32_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    const uint32_t d1 = __shfl_down_sync(0xffffffffu, sc_byte, 16);
    sbits = (uint16_t) (sc_byte | (d1 << 8));
    constexpr int blocks = HD / QK4_0;
    constexpr int bytes = blocks * (int) sizeof(block_q4_0);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * n_kv_heads + h) * page_size + (pos % page_size);
        block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * bytes) + b;
        if (lane == 0) blk->d = sbits;
        if (lane < 16) blk->qs[lane] = byte;
    }
    if (host_pool != nullptr) {
        const long long row = ((pos / page_size) * n_kv_heads + h) * page_size + (pos % page_size);
        block_q4_0* blk = reinterpret_cast<block_q4_0*>(host_pool + row * bytes) + b;
        if (lane == 0) blk->d = sbits;
        if (lane < 16) blk->qs[lane] = byte;
    }
}

// One block per token and KV head, followed by a block for the indexer snapshot and appends.
template <bool TAB, bool KV8>
__device__ __forceinline__ void kv_post_dev(const QsaDecKvPost& a, int n, int n_kv, int page_size, const RopeArgs& ra,
                                            int b) {
    __shared__ float row[2 * HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    if (b < n * n_kv) {
        const int t = b / n_kv, h = b % n_kv;
        const long long pos = (long long) __ldg(a.steps + (size_t) t * kStepCount + kStepPos);
        float* kp = a.kcur + ((size_t) t * n_kv + h) * HD;
        const float x = kp[d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.k_norm[d];
        __syncthreads();
        rope_row<TAB>(row, a.pos_k[t * (a.pos_stride > 0 ? a.pos_stride : n_kv) + h], d, ra);
        const float y = row[d];
        const float v = a.vcur[((size_t) t * n_kv + h) * HD + d];
        if (a.k_q80 != nullptr) {
            float kv[] = {y, v};
            fwht_row(kv, row, d);
            kp[d] = kv[0];
            const int b32 = d / K8V5_BLOCK, lane = d % K8V5_BLOCK;
            const long long blk = pos / page_size;
            const long long page = (long long) __ldg(a.page_table + blk);
            const long long rowp = (page * n_kv + h) * page_size + (pos % page_size);
            const long long hrow = (blk * n_kv + h) * page_size + (pos % page_size);
            uint16_t kd;
            const int8_t kq = kv8_q8_lane(kv[0], kd);
            if (page >= 0) kv8_store_q8(reinterpret_cast<block_q8_0_kv*>(a.k_q80 + (uint64_t) rowp * kv8_key_bytes(HD)) + b32, lane, kd, kq);
            if (a.host.k_q80 != nullptr) kv8_store_q8(reinterpret_cast<block_q8_0_kv*>(a.host.k_q80 + (uint64_t) hrow * kv8_key_bytes(HD)) + b32, lane, kd, kq);
            uint16_t vd, vm;
            uint32_t vqh;
            const uint8_t vbyte = kv8_q5_lane(kv[1], vd, vm, vqh);
            if (page >= 0) kv8_store_q5(reinterpret_cast<block_q5_1_kv*>(a.v_q51 + (uint64_t) rowp * kv8_value_bytes(HD)) + b32, lane, vd, vm, vqh, vbyte);
            if (a.host.v_q51 != nullptr) kv8_store_q5(reinterpret_cast<block_q5_1_kv*>(a.host.v_q51 + (uint64_t) hrow * kv8_value_bytes(HD)) + b32, lane, vd, vm, vqh, vbyte);
        } else if (a.k_q4 != nullptr) {
            float kv[] = {y, v};
            fwht_row(kv, row, d);
            kp[d] = kv[0];
            append_fp4_row(kv[0], d, pos, h, n_kv, page_size, a.page_table, a.k_q4, a.host.k_q4);
            append_fp4_row(kv[1], d, pos, h, n_kv, page_size, a.page_table, a.v_q4, a.host.v_q4);
        } else if (KV8) {
            kp[d] = y;
            append_q8_row(y, d, pos, h, n_kv, page_size, a.page_table, a.k_q, a.k_scale, a.host.k_q,
                          a.host.k_scale, sums);
            append_q8_row(v, d, pos, h, n_kv, page_size, a.page_table, a.v_q, a.v_scale, a.host.v_q,
                          a.host.v_scale, sums);
        } else {
            // qsa.cu's kv_append_kernel, per row: [page][kv_head][page_size][head_dim]. The value is held to the
            // finite half range, as the INT8 append and the prefill append hold it: past fp16's max it would store inf.
            kp[d] = y;
            const long long page = (long long) __ldg(a.page_table + pos / page_size);
            if (page >= 0) {
                const long long rowp = (page * n_kv + h) * page_size + (pos % page_size);
                a.k_pool[rowp * HD + d] = f16_from_f32(xolotl::kernels::q8_1_finite(y));
                a.v_pool[rowp * HD + d] = f16_from_f32(xolotl::kernels::q8_1_finite(v));
            }
            if (a.host.k_pool != nullptr) {
                const long long rowp = ((pos / page_size) * n_kv + h) * page_size + (pos % page_size);
                a.host.k_pool[rowp * HD + d] = f16_from_f32(xolotl::kernels::q8_1_finite(y));
                a.host.v_pool[rowp * HD + d] = f16_from_f32(xolotl::kernels::q8_1_finite(v));
            }
        }
        return;
    }
    // the tail as it was, a thread its own column (it alone writes that column below)
    if (a.tail_snap != nullptr && d < ID)
        for (int j = 0; j < R - 1; ++j) a.tail_snap[j * ID + d] = a.tail[j * ID + d];
    for (int t = 0; t < n; ++t) {
        const int pos = __ldg(a.steps + (size_t) t * kStepCount + kStepPos);
        // the slot's rows of the image position table: its rotary positions are staged as the table row, cell + offset
        const int rope_off = a.pos_k != nullptr ? __ldg(a.pos_k + (size_t) t * (a.pos_stride > 0 ? a.pos_stride : n_kv)) - pos : 0;
        indexer_append_row<TAB>(a.idx_raw + (size_t) t * ID, pos, a.idx_k_norm, a.eps, a.tail, a.dead, a.pooled,
                                a.pooled_stride, a.block_pos, a.max_cells, ra, row, sums, rope_off);
        __syncthreads();
    }
}

// blocks [0, n * n_head): the query heads; then n * idx_n_head blocks: the indexer query heads
template <bool TAB>
__device__ __forceinline__ void q_post_dev(const QsaDecQPost& a, int n, int n_head, int idx_heads, const RopeArgs& ra,
                                           int b) {
    __shared__ float row[HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    pdl_launch_dependents();
    if (b < n * n_head) {
        const float x = a.q_full[(size_t) b * 2 * HD + d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.q_norm[d];
        __syncthreads();
        rope_row<TAB>(row, a.pos_q[b], d, ra);
        float q[] = {row[d]};
        if (a.rot) fwht_row(q, row, d);
        a.qcur[(size_t) b * HD + d] = q[0];
        return;
    }
    b -= n * n_head;
    float* qp = a.q_idx + (size_t) b * ID;
    const float x = d < ID ? qp[d] : 0.0f;
    const float scale = norm_scale256(x, d, ID, a.eps, sums);
    if (d < ID) row[d] = scale * x * a.idx_q_norm[d];
    __syncthreads();
    rope_row<TAB>(row, a.pos_i[b], d, ra);
    if (d < ID) qp[d] = row[d];
}

template <bool TAB, bool KV8>
__global__ void __launch_bounds__(THREADS) kv_post_kernel(QsaDecKvPost a, int n, int n_kv, int page_size, RopeArgs ra) {
    kv_post_dev<TAB, KV8>(a, n, n_kv, page_size, ra, blockIdx.x + (a.part == 2 ? n * n_kv : 0));
}
// the per-sequence fields of a post call, from a slot
__device__ __forceinline__ void take_slot(QsaDecKvPost& a, const QsaSegSlot& sl) {
    a.k_q = sl.k_q; a.v_q = sl.v_q; a.k_scale = sl.k_scale; a.v_scale = sl.v_scale;
    a.k_q80 = sl.k_q80; a.v_q51 = sl.v_q51;
    a.k_q4 = sl.k_q4; a.v_q4 = sl.v_q4; a.kv_fp4 = sl.kv_fp4;   // the row's slot's own 4-bit pools, over the args'
    a.k_pool = sl.k_pool; a.v_pool = sl.v_pool; a.page_table = sl.page_table;
    a.host = sl.host; a.tail = sl.tail; a.dead = sl.dead; a.pooled = sl.pooled; a.block_pos = sl.block_pos;
    a.max_cells = sl.max_cells; a.pooled_stride = sl.pooled_stride;
}

// kv_post_kernel with each row's slot from the table: blocks [0, n * n_kv) the rows' K/V, then one block per segment
// for its indexer appends (the segment's rows, in order, on its slot's tail)
template <bool TAB, bool KV8>
__global__ void __launch_bounds__(THREADS) kv_post_seg_kernel(QsaDecKvPost a, QsaSegTable t, int n, int n_kv,
                                                              int page_size, RopeArgs ra) {
    const int b = blockIdx.x + (a.part == 2 ? n * n_kv : 0);
    if (b < n * n_kv) {
        const int sl = t.rows[b / n_kv].slot;
        if (sl < 0) return;
        take_slot(a, t.slots[sl]);
        a.tail_snap = nullptr;
        kv_post_dev<TAB, KV8>(a, n, n_kv, page_size, ra, b);
        return;
    }
    const QsaSeg sg = t.segs[b - n * n_kv];
    if (sg.slot < 0) return;   // an unused entry of the table
    const QsaSegSlot& sl = t.slots[sg.slot];
    take_slot(a, sl);
    a.tail_snap = a.tail_snap != nullptr ? sl.tail_snap : nullptr;
    a.idx_raw += (size_t) sg.first * ID;
    a.steps += (size_t) sg.first * kStepCount;
    if (a.pos_k != nullptr) a.pos_k += (size_t) sg.first * (a.pos_stride > 0 ? a.pos_stride : n_kv);   // its rows' rotary offsets
    kv_post_dev<TAB, KV8>(a, sg.len, n_kv, page_size, ra, sg.len * n_kv);
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS) q_post_kernel(QsaDecQPost a, int n, int n_head, int idx_heads, RopeArgs ra) {
    q_post_dev<TAB>(a, n, n_head, idx_heads, ra, blockIdx.x + (a.part == 2 ? n * n_head : 0));
}

// q_post_kernel's part 2 and kv_post_kernel's part 2 as one launch: blocks [0, q_blocks) the indexer query heads, then the
// indexer block (indexer_rows_pre). Programmatic: every block waits for the projections before it reads. The indexer
// block does not trigger, so the next kernel launches when it ends and its blocks take no SMs from other streams before.
template <bool TAB>
__global__ void __launch_bounds__(THREADS) idx_post_kernel(QsaDecKvPost k, QsaDecQPost q, int n, int n_kv, int n_head,
                                                           int idx_heads, int q_blocks, RopeArgs ra) {
    pdl_wait();
    if ((int) blockIdx.x < q_blocks) {
        q_post_dev<TAB>(q, n, n_head, idx_heads, ra, (int) blockIdx.x + n * n_head);
        return;
    }
    __shared__ float values[ID];
    __shared__ float partials[32];
    indexer_rows_pre<TAB>(k, n, n_kv, ra, values, partials);
}

RopeArgs rope_args(const RopeScaling& scaling) {
    RopeArgs ra;
    ra.theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    ra.freq_scale = k.freq_scale; ra.corr_low = k.corr_low; ra.corr_high = k.corr_high;
    ra.ext_factor = k.ext_factor; ra.mscale = k.attn_factor;
    ra.mtab = mrope_table();
    ra.rt = rope_table_for(scaling);
    return ra;
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        xolotl::log::error("xolotl", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool qsa_dec_fused_supported(const QsaShapes& s) {
    return s.head_dim == HD && s.idx_dim == ID && s.idx_block == R && s.n_rot == ROT && s.n_head_kv > 0 &&
           s.page_size > 0 && KV_Q8_GROUP == 64;
}

void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!Q4_NS::qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr ||
        (a.idx_raw != nullptr && a.part != 1 && a.pooled_stride < s.idx_dim)) {
        xolotl::log::error("xolotl", "qsa_dec_kv_post: unsupported geometry, scaling or pooled row stride");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned kv_blocks = a.part == 2 ? 0u : (unsigned) (n * s.n_head_kv);
    const unsigned blocks = kv_blocks + (a.idx_raw != nullptr && a.part != 1 ? 1 : 0);
    if (blocks == 0) return;
    if (ra.rt.cos != nullptr)
        kv_post_kernel<true, true><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head_kv, (int) s.page_size, ra);
    else
        kv_post_kernel<false, true><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head_kv, (int) s.page_size, ra);
    check("qsa_dec_kv_post");
}

void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s,
                         const RopeScaling& scaling, bool int8, void* stream) {
    if (n <= 0) return;
    if (!Q4_NS::qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr || t.n_seg <= 0 || t.n_seg > n) {
        xolotl::log::error("xolotl", "qsa_dec_kv_post_seg: unsupported geometry, scaling or table");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned kv_blocks = a.part == 2 ? 0u : (unsigned) (n * s.n_head_kv);
    const unsigned blocks = kv_blocks + (a.idx_raw != nullptr && a.part != 1 ? (unsigned) t.n_seg : 0u);
    if (blocks == 0) return;
    if (ra.rt.cos != nullptr) {
        if (int8)
            kv_post_seg_kernel<true, true><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, t, n, (int) s.n_head_kv, (int) s.page_size, ra);
        else
            kv_post_seg_kernel<true, false><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, t, n, (int) s.n_head_kv, (int) s.page_size, ra);
    } else {
        if (int8)
            kv_post_seg_kernel<false, true><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, t, n, (int) s.n_head_kv, (int) s.page_size, ra);
        else
            kv_post_seg_kernel<false, false><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, t, n, (int) s.n_head_kv, (int) s.page_size, ra);
    }
    check("qsa_dec_kv_post_seg");
}

void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!Q4_NS::qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr) {
        xolotl::log::error("xolotl", "qsa_dec_q_post: unsupported geometry or scaling");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned blocks = (unsigned) (n * ((a.part != 2 ? s.n_head : 0) + (a.q_idx != nullptr && a.part != 1 ? s.idx_n_head : 0)));
    if (blocks == 0) return;
    if (ra.rt.cos != nullptr)
        q_post_kernel<true><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head, (int) s.idx_n_head, ra);
    else
        q_post_kernel<false><<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head, (int) s.idx_n_head, ra);
    check("qsa_dec_q_post");
}

void qsa_dec_idx_post(const QsaDecKvPost& k, const QsaDecQPost& q, int n, const QsaShapes& s, const RopeScaling& scaling,
                      void* stream) {
    if (n <= 0) return;
    if (!Q4_NS::qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr ||
        (k.idx_raw != nullptr && k.pooled_stride < s.idx_dim)) {
        xolotl::log::error("xolotl", "qsa_dec_idx_post: unsupported geometry, scaling or pooled row stride");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const int q_blocks = q.q_idx != nullptr ? n * (int) s.idx_n_head : 0;
    const unsigned blocks = (unsigned) q_blocks + (k.idx_raw != nullptr ? 1u : 0u);
    if (blocks == 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_kv = (int) s.n_head_kv, n_head = (int) s.n_head, idx_heads = (int) s.idx_n_head;
    if (ra.rt.cos != nullptr)
        launch_pdl(idx_post_kernel<true>, dim3(blocks), dim3(THREADS), 0, st, k, q, n, n_kv, n_head, idx_heads, q_blocks, ra);
    else
        launch_pdl(idx_post_kernel<false>, dim3(blocks), dim3(THREADS), 0, st, k, q, n, n_kv, n_head, idx_heads, q_blocks, ra);
    check("qsa_dec_idx_post");
}

}  // namespace Q4_NS
