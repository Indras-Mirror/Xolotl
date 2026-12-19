// ncx_cpu_expert.cpp - thread pool, decode tables, scalar kernels and runtime ISA dispatch for the CPU expert path.
// See ncx_cpu_expert.hpp. The SIMD row kernels live in ncx_cpu_expert_avx2.cpp / ncx_cpu_expert_avx512.cpp, which
// are the only TUs compiled with AVX flags (selected at runtime).
#include "ncx_cpu_expert.hpp"

#include "ncx_cpu_expert_impl.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NCX_CPU_PAUSE() _mm_pause()
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define NCX_CPU_PAUSE() std::this_thread::yield()
#endif

namespace ncx {
// sp-itl: bounded spin -> yield -> short sleeps. The pool's waits (phase-1 -> phase-2 of a unit, the caller waiting for the last item) used to spin on
// _mm_pause forever: when other processes use the cores the thread that owns the awaited item can be descheduled while 15 spinners burn the cores
// (near-livelock seen on boxia). Uncontended waits last a few microseconds and never leave the first stage.
static inline void wait_backoff(unsigned& n) {
    ++n;
    if (n < 256) NCX_CPU_PAUSE();
    else if (n < 1024) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(30));
}
}  // namespace ncx

namespace ncx::cpux {

void Tables::build(const uint8_t* e8p) {
    std::memcpy(e8p_raw, e8p, sizeof(e8p_raw));
    for (int i = 0; i < 256; ++i) {
        for (int k = 0; k < 8; ++k) {
            e8p_mag[i][k] = (float)e8p[i * 8 + k];
            sign8[i][k] = ((i >> k) & 1) ? 0x80000000u : 0u;
            s3_hi[i][k] = ((i >> k) & 1) ? 4.0f : 0.0f;
        }
        for (int k = 0; k < 4; ++k) s3_lo[i][k] = (float)((i >> (2 * k)) & 3) - 3.5f;
        mx_one[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 127);
        mx_half[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 128);
    }
}

static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// weight t (0..255) of one 256-weight superblock (port of sb_dec in ncx_codec.cuh)
static inline float sb_dec(const Tables& T, int code, const uint8_t* sb, int t) {
    const float D = ld_half_le(sb);
    const float eff = D * ((float)sb[2 + (t >> 6)] * (1.0f / 255.0f));
    switch (code) {
        case DC_S8: return eff * (float)(int8_t)sb[6 + t];
        case DC_S6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case DC_S4: {
            const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
            return eff * ((float)q - 7.5f);
        }
        case DC_S3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case DC_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = sb[6 + 2 * b], sg = sb[7 + 2 * b];
            const float mag = (float)T.e8p_raw[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

void rows_dot_scalar(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out) {
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        float acc = 0.f;
        if (code == DC_MX) {
            const uint8_t* w = base + (size_t)r * (size_t)(K >> 1);
            const uint8_t* s = base + (size_t)rows * (size_t)(K >> 1) + (size_t)r * (size_t)(K >> 5);
            for (int b = 0; b < (K >> 5); ++b) {
                float blk = 0.f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = w[b * 16 + j];
                    blk += kE2M1[byte & 15] * x[b * 32 + 2 * j] + kE2M1[byte >> 4] * x[b * 32 + 2 * j + 1];
                }
                acc += blk * T.mx_one[s[b]];
            }
        } else {
            const int sbb = sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int s = 0; s < (K >> 8); ++s) {
                const uint8_t* sb = rowp + (size_t)s * sbb;
                for (int t = 0; t < 256; ++t) acc += sb_dec(T, code, sb, t) * x[s * 256 + t];
            }
        }
        out[i] = acc;
    }
}

// normalised 128-point Walsh-Hadamard transform in place (same butterfly order as fwht128_smem)
static inline void fwht128(float* s) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = s[j], b = s[j + len];
                s[j] = a + b;
                s[j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) s[i] *= 0.08838834764831845f;
}

void post128_scalar(float* h, int mode) {
    if (mode & 1)
        for (int i = 0; i < 128; ++i) {
            const float v = h[i];
            float r = 0.f;
            if (v > 0.f) r = 16.0f * std::tanh(v * (1.0f / 16.0f));
            h[i] = r * r;
        }
    if (mode & 2) fwht128(h);
}

}  // namespace ncx::cpux

namespace ncx {
using namespace ncx::cpux;

namespace {
constexpr int W1_ROWS = 4096, W1_COLS = 768, W2_ROWS = 768, W2_COLS = 4096;
constexpr int P1_BLK = 128;                // W1 rows per item (one FWHT block of h)
constexpr int P1_ITEMS = W1_ROWS / P1_BLK;  // 32
constexpr int P2_BLK = 16;                 // W2 rows per item
constexpr int P2_ITEMS = W2_ROWS / P2_BLK;  // 48

bool cpu_has(const char* what) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // MSVC and clang-cl: cpuid + xgetbv (no __builtin_cpu_supports runtime there)
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = (r1[2] >> 27) & 1;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6) == 6, zmm = (xcr0 & 0xE6) == 0xE6;
    const bool avx2 = ymm && ((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1) && ((r1[2] >> 29) & 1);
    if (!std::strcmp(what, "avx2")) return avx2;
    if (!std::strcmp(what, "avx512"))  // F, BW, VL, DQ + BMI2 (pext)
        return avx2 && zmm && ((r7[1] >> 16) & 1) && ((r7[1] >> 30) & 1) && ((r7[1] >> 31) & 1) && ((r7[1] >> 17) & 1) &&
               ((r7[1] >> 8) & 1);
    if (!std::strcmp(what, "avx512vnni")) return cpu_has("avx512") && ((r7[2] >> 11) & 1) && ((r7[2] >> 1) & 1);
    return false;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (!std::strcmp(what, "avx2")) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512"))
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512vnni"))
        return cpu_has("avx512") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
    return false;
#else
    (void)what;
    return false;
#endif
}
}  // namespace

struct NcxCpuExpertPool::Impl {
    Tables T;
    RowsDotFn dot = rows_dot_scalar;
    const char* isa_name = "scalar";
    int nthreads = 1;
    int spin_us = 200;
    int items_per_thread = 4;  // row-split layout: target items per thread per phase (env NCX_CPU_ITEMS)
    std::vector<std::thread> workers;

    // unclaimed items of the open batch; CLOSED (negative) between batches (see work())
    static constexpr int64_t CLOSED = -((int64_t)1 << 40);
    alignas(64) std::atomic<int64_t> ctr{CLOSED};
    int total_items = 0;
    alignas(64) std::atomic<uint32_t> wake_gen{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> done{0};

    // batch (stable while its generation runs)
    const NcxCpuExpertJob* jobs = nullptr;
    int n = 0;
    std::vector<float> zh_buf;                     // [n][768] when a job has no zh
    std::vector<const float*> x1;                  // W1 input per job
    std::vector<float> a_buf;                      // [n][4096]
    std::unique_ptr<std::atomic<int>[]> p1_left;   // per job
    int p1_cap = 0;

    // int8 activation mode (S2_E8P / S3_K kernels that take QAct)
    RowsDotQFn qdot = nullptr;
    bool use_q = false;
    uint8_t s3perm[64] = {};     // S3_K activation order of the active int8 kernels
    struct QBuf {
        std::vector<int8_t> qn, qs, qm;
        std::vector<float> d, s;
        void resize(size_t n) { qn.resize(n); qs.resize(n); qm.resize(n); d.resize(n / 64); s.resize(n / 64); }
        QAct at(size_t off) const { return QAct{qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64}; }
        void quant(const float* x, int n, size_t off, const uint8_t* perm) {
            quant_act(x, n, perm, qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64);
        }
    };
    QBuf q1, q2;                 // q1: [n][768] W1 inputs, q2: [n][4096] W2 inputs
    std::vector<int> q1idx;      // job -> row of q1


    // Units: jobs on the same slab (several tokens routed to one expert) are grouped, up to UMAX per unit, and run
    // through the multi-RHS kernels (weights decoded once). The int8 mode keeps one job per unit.
    static constexpr int UMAX = 8;
    RowsDotMFn dotm = rows_dot_m_scalar;
    Post128Fn post = post128_scalar;
    bool group = true;
    int nu = 0;
    std::vector<int> mem, ustart, ulen;          // job indices in unit order; per unit: start in mem, size
    std::vector<std::pair<const uint8_t*, int>> sortbuf;

    // item layout of the current batch: whole-unit items (many units) or row-split W1/W2 items (few units)
    bool whole = false;
    int m1 = 1, m2 = 1;          // FWHT blocks per W1 item, 16-row groups per W2 item
    int i1 = P1_ITEMS, i2 = P2_ITEMS;  // items per unit in each phase

    // W1 rows [b*128, (b+nb)*128) of unit u -> act -> FWHT -> a (and its int8 copy)
    void w1_blocks(int u, int b, int nb) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        // W1 inputs; a null x1 (whole-unit layout) means: H z is computed here, in the worker
        alignas(64) float zl[UMAX][W1_COLS];
        const float* xs[UMAX];
        for (int m = 0; m < M; ++m) {
            xs[m] = x1[(size_t)mj[m]];
            if (!xs[m]) {
                std::memcpy(zl[m], jobs[mj[m]].z, sizeof(float) * W1_COLS);
                for (int c = 0; c < W1_COLS; c += 128) post(zl[m] + c, 2);
                xs[m] = zl[m];
            }
        }
        const int pmode = 1 | ((j0.flags & 2) ? 2 : 0);
        for (int bb = b; bb < b + nb; ++bb) {
            alignas(64) float h[UMAX][P1_BLK];
            if (M == 1) {
                const int j = mj[0];
                if (use_q) qdot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], q1.at((size_t)q1idx[(size_t)j] * W1_COLS), h[0]);
                else dot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], h[0]);
            } else {
                float* outs[UMAX];
                for (int m = 0; m < M; ++m) outs[m] = h[m];
                dotm(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs, M, outs);
            }
            for (int m = 0; m < M; ++m) {
                float* hm = h[m];
                post(hm, pmode);
                const size_t off = (size_t)mj[m] * W1_ROWS + (size_t)bb * P1_BLK;
                std::memcpy(a_buf.data() + off, hm, sizeof(float) * P1_BLK);
                if (use_q) q2.quant(hm, P1_BLK, off, s3perm);
            }
        }
    }
    void w2_rows(int u, int r0, int nr) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        if (M == 1) {
            const int j = mj[0];
            if (use_q)
                qdot(T, j0.c2, j0.slab + j0.w2off, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS,
                     q2.at((size_t)j * W1_ROWS), j0.y + r0);
            else
                dot(T, j0.c2, j0.slab + j0.w2off, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS, j0.y + r0);
            return;
        }
        const float* xs[UMAX];
        float* outs[UMAX];
        for (int m = 0; m < M; ++m) { xs[m] = a_buf.data() + (size_t)mj[m] * W1_ROWS; outs[m] = jobs[mj[m]].y + r0; }
        dotm(T, j0.c2, j0.slab + j0.w2off, W2_ROWS, W2_COLS, r0, nr, xs, M, outs);
    }

    void do_item(int it) {
        if (whole) {
            w1_blocks(it, 0, P1_ITEMS);
            w2_rows(it, 0, W2_ROWS);
            return;
        }
        const int n1 = nu * i1;
        if (it < n1) {
            const int u = it / i1, b = it % i1;
            w1_blocks(u, b * m1, m1);
            p1_left[u].fetch_sub(1, std::memory_order_release);
        } else {
            const int k = it - n1;
            const int u = k / i2, b = k % i2;
            for (unsigned w = 0; p1_left[u].load(std::memory_order_acquire) != 0;) wait_backoff(w);
            w2_rows(u, b * P2_BLK * m2, P2_BLK * m2);
        }
    }

    // Claim and run items until none are left. The counter holds the number of unclaimed items of the open batch; it
    // is set (release) only after the batch fields are written and is CLOSED (negative) between batches. A worker
    // reads the batch fields only while it holds a claimed, unfinished item, so the caller cannot be rewriting them.
    void work() {
        for (;;) {
            const int64_t v = ctr.fetch_sub(1, std::memory_order_acq_rel);
            if (v <= 0) return;
            do_item(total_items - (int)v);  // claim order = item order (phase-1 items first)
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void worker_main() {
        uint32_t seen = wake_gen.load(std::memory_order_acquire);
        for (;;) {
            // spin, then sleep on wake_gen
            auto t0 = std::chrono::steady_clock::now();
            uint32_t g = seen;
            for (int it = 0;; ++it) {
                if (stop.load(std::memory_order_acquire)) return;
                g = wake_gen.load(std::memory_order_acquire);
                if (g != seen) break;
                if ((it & 63) == 63 &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    if (wake_gen.load(std::memory_order_seq_cst) == seen && !stop.load(std::memory_order_seq_cst))
                        wake_gen.wait(seen, std::memory_order_seq_cst);
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    t0 = std::chrono::steady_clock::now();
                    it = 0;
                }
                NCX_CPU_PAUSE();
            }
            seen = g;
            work();
        }
    }

    bool pending = false;  // a submitted batch not yet waited for
    void finish() {
        work();
        for (unsigned w = 0; done.load(std::memory_order_acquire) != total_items;) wait_backoff(w);
        ctr.store(CLOSED, std::memory_order_relaxed);
        pending = false;
    }
};

NcxCpuExpertPool::NcxCpuExpertPool(int threads, const uint8_t* e8p) : p_(new Impl) {
    Impl& I = *p_;
    I.T.build(e8p);
    I.nthreads = std::max(1, threads);
    if (const char* s = std::getenv("NCX_CPU_SPIN_US")) I.spin_us = std::max(0, std::atoi(s));
    if (const char* s = std::getenv("NCX_CPU_ITEMS")) I.items_per_thread = std::max(1, std::atoi(s));
    const char* force = std::getenv("NCX_CPU_ISA");
    if (!(force && force_isa(force))) {
        if (!force_isa("avx512") && !force_isa("avx2")) force_isa("scalar");
    }
    if (const char* s = std::getenv("NCX_CPU_INT8")) set_int8(std::atoi(s) != 0);
    if (const char* s = std::getenv("NCX_CPU_GROUP")) I.group = std::atoi(s) != 0;
    for (int i = 1; i < I.nthreads; ++i) I.workers.emplace_back([&I] { I.worker_main(); });
}

NcxCpuExpertPool::~NcxCpuExpertPool() {
    Impl& I = *p_;
    if (I.pending) I.finish();
    I.stop.store(true, std::memory_order_seq_cst);
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    I.wake_gen.notify_all();
    for (auto& t : I.workers) t.join();
}

int NcxCpuExpertPool::threads() const { return p_->nthreads; }
const char* NcxCpuExpertPool::isa() const { return p_->isa_name; }

bool NcxCpuExpertPool::force_isa(const char* name) {
    Impl& I = *p_;
    if (!std::strcmp(name, "scalar")) { I.dot = rows_dot_scalar; I.dotm = rows_dot_m_scalar; I.post = post128_scalar; I.isa_name = "scalar"; I.use_q = false; return true; }
#if defined(NCX_CPUX_HAVE_X86)
    if (!std::strcmp(name, "avx2") && cpu_has("avx2")) {
        I.dot = rows_dot_avx2; I.dotm = rows_dot_m_avx2; I.post = post128_avx2; I.isa_name = "avx2"; I.use_q = false; return true;
    }
    if (!std::strcmp(name, "avx512") && cpu_has("avx512")) {
        I.dot = rows_dot_avx512; I.dotm = rows_dot_m_avx512; I.post = post128_avx512; I.isa_name = "avx512"; return true;
    }
#endif
    return false;
}

bool NcxCpuExpertPool::set_int8(bool on) {
    Impl& I = *p_;
    I.use_q = false;
#if defined(NCX_CPUX_HAVE_X86)
    if (on && I.dot == rows_dot_avx512 && cpu_has("avx512vnni")) {
        I.qdot = rows_dot_q_avx512vnni;
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem(p);
        I.use_q = true;
    } else if (on && I.dot == rows_dot_avx2) {
        I.qdot = rows_dot_q_avx2;
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem_avx2(p);
        I.use_q = true;
    }
#endif
    (void)on;
    return I.use_q;
}
bool NcxCpuExpertPool::int8() const { return p_->use_q; }
void NcxCpuExpertPool::set_grouping(bool on) { p_->group = on; }

void NcxCpuExpertPool::submit(const NcxCpuExpertJob* jobs, int n) {
    Impl& I = *p_;
    if (I.pending) I.finish();
    if (n <= 0) return;
    if (n > (1 << 20)) {  // keep item indices small; run the head synchronously
        run(jobs, 1 << 20);
        submit(jobs + (1 << 20), n - (1 << 20));
        return;
    }
    // Units: group jobs on the same slab (stable by job order), at most UMAX per unit
    I.mem.clear();
    I.ustart.clear();
    I.ulen.clear();
    if (I.group && !I.use_q && n > 1) {
        I.sortbuf.resize((size_t)n);
        for (int j = 0; j < n; ++j) I.sortbuf[(size_t)j] = {jobs[j].slab, j};
        std::sort(I.sortbuf.begin(), I.sortbuf.end());
        for (int j = 0; j < n; ++j) {
            const bool same = j > 0 && I.sortbuf[(size_t)j].first == I.sortbuf[(size_t)j - 1].first && I.ulen.back() < Impl::UMAX;
            if (!same) { I.ustart.push_back(j); I.ulen.push_back(0); }
            I.mem.push_back(I.sortbuf[(size_t)j].second);
            ++I.ulen.back();
        }
    } else {
        for (int j = 0; j < n; ++j) { I.mem.push_back(j); I.ustart.push_back(j); I.ulen.push_back(1); }
    }
    const int nu = (int)I.ulen.size();
    I.nu = nu;
    // Item layout. Many units: one item = one whole unit (long sequential slab streams, no phase wait). Few units:
    // row-split items, sized for ~4 items per thread in each phase.
    const int nt = I.nthreads;
    I.whole = (nt == 1) || (nu >= 2 * nt);
    I.m1 = 1;
    I.m2 = 1;
    if (!I.whole) {
        const int want = I.items_per_thread * nt;
        while (I.m1 < 8 && nu * (P1_ITEMS / (I.m1 * 2)) >= want) I.m1 *= 2;
        for (int c : {2, 3, 4, 6, 8, 12})
            if (nu * (P2_ITEMS / c) >= want) I.m2 = c;
    }
    I.i1 = P1_ITEMS / I.m1;
    I.i2 = P2_ITEMS / I.m2;
    const int total = I.whole ? nu : nu * (I.i1 + I.i2);
    I.jobs = jobs;
    I.n = n;
    I.x1.resize((size_t)n);
    I.a_buf.resize((size_t)n * W1_ROWS);
    if (I.p1_cap < nu) {
        I.p1_left.reset(new std::atomic<int>[(size_t)nu]);
        I.p1_cap = nu;
    }
    for (int u = 0; u < nu; ++u) I.p1_left[u].store(I.i1, std::memory_order_relaxed);
    size_t need_zh = 0;
    for (int j = 0; j < n; ++j) if ((jobs[j].flags & 1) && !jobs[j].zh) ++need_zh;
    I.zh_buf.resize(need_zh * W1_COLS);
    size_t zi = 0;
    // whole-unit layout: H z is computed by the worker that runs the unit (keeps this serial setup short)
    const bool lazy_zh = I.whole && !I.use_q;
    for (int j = 0; j < n; ++j) {
        const NcxCpuExpertJob& jb = jobs[j];
        if (!(jb.flags & 1)) { I.x1[(size_t)j] = jb.z; continue; }
        if (jb.zh) { I.x1[(size_t)j] = jb.zh; continue; }
        if (lazy_zh) { I.x1[(size_t)j] = nullptr; continue; }
        // jobs sharing the same z (same token, adjacent in the list) share one transform
        const float* found = nullptr;
        for (int k = std::max(0, j - 16); k < j; ++k)
            if (jobs[k].z == jb.z && (jobs[k].flags & 1)) { found = I.x1[(size_t)k]; break; }
        if (found) { I.x1[(size_t)j] = found; continue; }
        float* d = I.zh_buf.data() + zi * W1_COLS;
        ++zi;
        std::memcpy(d, jb.z, W1_COLS * sizeof(float));
        for (int b = 0; b < W1_COLS; b += 128) I.post(d + b, 2);
        I.x1[(size_t)j] = d;
    }
    if (I.use_q) {
        // quantise each distinct W1 input once
        I.q1idx.resize((size_t)n);
        I.q1.resize((size_t)n * W1_COLS);
        I.q2.resize((size_t)n * W1_ROWS);
        int nq = 0;
        for (int j = 0; j < n; ++j) {
            int found = -1;
            for (int k = std::max(0, j - 16); k < j; ++k)
                if (I.x1[(size_t)k] == I.x1[(size_t)j]) { found = I.q1idx[(size_t)k]; break; }
            if (found < 0) {
                found = nq++;
                const size_t off = (size_t)found * W1_COLS;
                I.q1.quant(I.x1[(size_t)j], W1_COLS, off, I.s3perm);
            }
            I.q1idx[(size_t)j] = found;
        }
    }
    I.done.store(0, std::memory_order_relaxed);
    I.total_items = total;
    I.pending = true;
    I.ctr.store(total, std::memory_order_release);  // open
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    if (I.sleepers.load(std::memory_order_seq_cst) > 0) I.wake_gen.notify_all();
}

void NcxCpuExpertPool::wait() {
    if (p_->pending) p_->finish();
}

void NcxCpuExpertPool::run(const NcxCpuExpertJob* jobs, int n) {
    submit(jobs, n);
    wait();
}

}  // namespace ncx
