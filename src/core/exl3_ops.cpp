// src/core/exl3_ops.cpp - see include/strata/core/exl3_ops.hpp.
#include "strata/core/exl3_ops.hpp"

#include <algorithm>
#include <vector>

#include "strata/kernels/exl3.hpp"
#include "strata/kernels/lora_stack.hpp"

namespace strata::core::exl3ops {
namespace gk = strata::kernels::exl3;

namespace {
float* g_scratch = nullptr;        // linear scratch: 8 rows * (sum k + n) of one launch set
size_t g_scratch_floats = 0;
float* g_mid = nullptr;            // swiglu_mlp intermediates: 8 rows * 3 * n_ff
size_t g_mid_floats = 0;
PrefillBufs g_pf{};
const Exl3Model* g_model = nullptr;
std::vector<int> g_pair_ix;        // layer * n_expert + expert -> index into g_model->experts()
int g_n_expert = 0;
float* g_xs = nullptr;             // expert_grouped scratch
size_t g_xs_floats = 0;
constexpr long long kMaxFf = 8192;

gk::Job job_of(const Exl3Record& w, const float* x, long long xs, float* y, long long ys) {
    gk::Job j;
    j.trellis = w.trellis;
    j.suh = reinterpret_cast<const __half*>(w.suh);
    j.svh = reinterpret_cast<const __half*>(w.svh);
    j.k = w.k; j.n = w.n; j.k2 = w.k2; j.cb = w.cb;
    j.xf = x; j.yf = y;
    j.x_stride = (int) xs; j.y_stride = (int) ys;
    if (w.in_off >= 0) j.in_map = gk::HeadMap{w.in_off, w.map_nk, w.map_r, w.map_d};
    if (w.out_off >= 0) j.out_map = gk::HeadMap{w.out_off, w.map_nk, w.map_r, w.map_d};
    return j;
}

bool run(gk::Job* jobs, int n, int rows, cudaStream_t s, std::string& err) {
    const size_t need = gk::assign_scratch(jobs, n, rows);
    if (need > g_scratch_floats) {
        err = "EXL3: linear scratch too small (" + std::to_string(need) + " > " + std::to_string(g_scratch_floats) + " floats)";
        return false;
    }
    const cudaError_t e = gk::grouped_linear_v(jobs, n, rows, g_scratch, s);
    if (e != cudaSuccess) { err = std::string("EXL3: grouped_linear_v failed: ") + cudaGetErrorString(e); return false; }
    return true;
}
}  // namespace

bool init(long long max_kn, int n_embd, int n_ff, std::string& err) {
    if (g_scratch != nullptr) return true;
    // one launch set holds at most kMaxJobsByValue jobs; the biggest real sets are lm_head alone or 3 small projections
    g_scratch_floats = (size_t) 8 * (size_t) std::max<long long>(max_kn, 3 * (2048 + 10240));
    g_mid_floats = (size_t) 8 * 3 * kMaxFf;
    if (cudaMalloc(&g_scratch, g_scratch_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_mid, g_mid_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_xs, (g_xs_floats = gk::expert_scratch_floats(kExpertCapEntries, n_embd, n_ff)) * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(&g_pf.xr, (size_t) (g_pf.xr_halfs = kPrefillRows * 16384) * 2) != cudaSuccess ||
        cudaMalloc(&g_pf.w, (size_t) (g_pf.w_halfs = 24ll << 20) * 2) != cudaSuccess ||
        cudaMalloc(&g_pf.z, (size_t) (g_pf.z_floats = kPrefillRows * 16384) * 4) != cudaSuccess ||
        cudaMalloc(&g_pf.mid, (size_t) 3 * kPrefillRows * 4096 * 4) != cudaSuccess) {
        err = "EXL3: scratch allocation failed";
        return false;
    }
    return true;
}

bool ready() { return g_scratch != nullptr; }

PrefillBufs prefill_bufs() { return g_pf; }

void set_model(const Exl3Model* m, int n_expert) {
    g_model = m;
    g_n_expert = n_expert;
    g_pair_ix.clear();
    if (m == nullptr) return;
    int max_l = 0;
    for (const auto& p : m->experts()) max_l = std::max(max_l, p.layer);
    g_pair_ix.assign((size_t) (max_l + 1) * (size_t) n_expert, -1);
    for (size_t i = 0; i < m->experts().size(); ++i) {
        const auto& p = m->experts()[i];
        if (p.expert >= 0 && p.expert < n_expert) g_pair_ix[(size_t) p.layer * n_expert + p.expert] = (int) i;
    }
}

const Exl3ExpertPair* pair(int layer, int expert) {
    if (g_model == nullptr || expert < 0 || expert >= g_n_expert || layer < 0) return nullptr;
    const size_t k = (size_t) layer * g_n_expert + expert;
    if (k >= g_pair_ix.size() || g_pair_ix[k] < 0) return nullptr;
    return &g_model->experts()[(size_t) g_pair_ix[k]];
}

float* expert_rows_scratch(long long rows, int n_embd, int n_ff) {
    static float* buf = nullptr;
    static size_t have = 0;
    const size_t need = gk::expert_scratch_floats(rows, n_embd, n_ff);
    if (need > have) {
        if (buf != nullptr) { cudaDeviceSynchronize(); cudaFree(buf); }
        buf = nullptr; have = 0;
        if (cudaMalloc(&buf, need * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        have = need;
    }
    return buf;
}

float* expert_scratch(long long cap_entries, int n_embd, int n_ff) {
    return gk::expert_scratch_floats(cap_entries, n_embd, n_ff) <= g_xs_floats ? g_xs : nullptr;
}

bool linear_multi(const Out* outs, int n, const float* x, long long x_stride, int rows, cudaStream_t s, std::string& err) {
    if (!ready()) { err = "EXL3: exl3ops::init was not called"; return false; }
    if (n <= 0 || n > gk::kMaxJobsByValue) { err = "EXL3: linear_multi takes 1..8 outputs"; return false; }
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int rr = std::min(8, rows - r0);
        gk::Job jobs[gk::kMaxJobsByValue];
        for (int i = 0; i < n; ++i) {
            if (outs[i].w == nullptr) { err = "EXL3: null record"; return false; }
            jobs[i] = job_of(*outs[i].w, x + (size_t) r0 * x_stride, x_stride, outs[i].y + (size_t) r0 * outs[i].y_stride,
                             outs[i].y_stride);
        }
        if (!run(jobs, n, rr, s, err)) return false;
    }
    return true;
}

bool linear(const Exl3Record& w, const float* x, long long x_stride, float* y, long long y_stride, int rows, cudaStream_t s,
            std::string& err) {
    const Out o{&w, y, y_stride};
    return linear_multi(&o, 1, x, x_stride, rows, s, err);
}

bool swiglu_mlp(const Exl3Record& gate, const Exl3Record& up, const Exl3Record& down, const float* x, long long x_stride,
                float* out, long long out_stride, int rows, cudaStream_t s, std::string& err, long long ls_layer) {
    if (!ready()) { err = "EXL3: exl3ops::init was not called"; return false; }
    const int ff = gate.n;
    if (up.n != ff || down.k != ff || ff > kMaxFf || gate.k != up.k) { err = "EXL3: swiglu_mlp shape mismatch"; return false; }
    float* g = g_mid;
    float* u = g_mid + (size_t) 8 * ff;
    float* h = g_mid + (size_t) 16 * ff;
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int rr = std::min(8, rows - r0);
        const float* xr = x + (size_t) r0 * x_stride;
        const Out gu[2] = {{&gate, g, ff}, {&up, u, ff}};
        if (!linear_multi(gu, 2, xr, x_stride, rr, s, err)) return false;
        if (ls_layer >= 0) {   // XOLOTL_LORA_STACK's shared-expert deltas, where shared_expert_multi applies them (no-op unset)
            strata::kernels::lora_stack_add(xr, (int) x_stride, g, ff, ls_layer, strata::kernels::kLsShGate, rr, s);
            strata::kernels::lora_stack_add(xr, (int) x_stride, u, ff, ls_layer, strata::kernels::kLsShUp, rr, s);
        }
        const cudaError_t e = gk::swiglu(g, ff, u, ff, h, ff, ff, rr, s);
        if (e != cudaSuccess) { err = std::string("EXL3: swiglu failed: ") + cudaGetErrorString(e); return false; }
        if (!linear(down, h, ff, out + (size_t) r0 * out_stride, out_stride, rr, s, err)) return false;
        if (ls_layer >= 0)   // before the caller's gate scale, as shared_expert_multi
            strata::kernels::lora_stack_add(h, ff, out + (size_t) r0 * out_stride, (int) out_stride, ls_layer, strata::kernels::kLsShDown, rr, s);
    }
    return true;
}

}  // namespace strata::core::exl3ops
