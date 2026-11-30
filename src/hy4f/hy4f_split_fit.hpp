// src/hy4f/hy4f_split_fit.hpp - HY4F_SPLIT_FIT=1: the expert offload's per-layer CPU/PCIe miss split, fitted from
// measured lane times instead of the fixed HY4F_PCIE_FRAC.
//
// Adapted (rewritten to Xolotl-hy4's conventions) from Strata PR #7120 (sjl623), MIT:
//   engine/src/hy4flash_gguf/cpu_split_fit.hpp      (the measured fit + the probe/exploration idea)
//   engine/include/strata/hy4flash_gguf/pcie_model.hpp (least-squares CPU fit with a ridge, the `pick` balance)
//   engine/src/hy4flash_gguf/window_supply.inc `Balance` (split the misses where the two modelled times cross)
//
// Their Balance fits the CPU pool (a + c*n_cpu + d*n_pcie) and the device (g0 + g*n_pcie) by least squares and puts
// each layer's misses where max(cpu, gpu) is smallest.  Our decode step is one captured CUDA graph, so the device's
// per-layer time cannot be sampled with events; both sides are measured from what the host lane sees:
//   * its own per-request span and expert slots  -> the CPU model, cpu = a + c*slots (least squares, their ridge);
//   * the gap between its ack and the next layer's request -> the device time the lane did not overlap (g0 proxy);
//   * one host-expert record over PCIe -> stride_ms = record bytes / a pinned H2D bandwidth measured once at load.
// The split is per layer in whole host groups: k groups are read in place by the device kernels over PCIe, the rest go
// to the CPU lane (heavy groups to PCIe: one read serves every token of the group, while the lane pays per slot).
// The chosen k is a kernel argument baked into the decode graphs, so it takes effect when they are re-captured once
// the fit is ready (Impl::split_update in hy4f.cu); later measurements are kept for the report and the next run.
//
// HY4F_SPLIT_FIT=1 enables it (default OFF: with it unset nothing here runs; HY4F_PCIE_FRAC stays the only knob).
// HY4F_SPLIT_FIT_OUT=<file> writes the per-layer fit at exit; pointing HY4F_SPLIT_FIT_OUT at an existing file (or
// HY4F_SPLIT_FIT_IN=<file>) seeds the next run's a, c and k from it, like HY4F_EXPERT_PROFILE does for placement.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::hy4f {

// Per-layer CPU lane fit (ms = a + c*slots) and the PCIe group cost, with the balance `pick`.
class SplitFit {
public:
    struct Layer {
        // normal equations of cpu = a + c*slots over the lane's requests: [1, slots]
        double A[2][2] = {}, B[2] = {};
        int samples = 0;
        double a = 0, c = 0;            // ms = a + c * slots (the lane's serve span)
        double win_ms = 0, win_gap_ms = 0;
        uint64_t win_slots = 0, win_groups = 0, win_reqs = 0;
        int k = 0;                      // host groups the device reads over PCIe (baked into the graphs)
        int k_next = -1;                // -1: no decision yet
        int n_host = 0;                 // the layer's host groups (lane groups + baked k)
        size_t stride = 0;              // bytes of one host expert record in this layer
    };
    static constexpr int min_samples = 8;      // their threshold before a fit is used
    static constexpr double ridge = 1e-3;      // their ridge, relative to A[0][0]
    static constexpr double lam = 0.995;       // their ~200-layer memory for old samples

    void init(int layers, double bw_gbps) {
        on = true;
        bw = bw_gbps;
        L.assign(std::max(0, layers), Layer{});
        load();
    }
    bool enabled() const { return on; }
    double bandwidth() const { return bw; }
    void set_stride(int il, size_t bytes) { if (il >= 0 && il < (int) L.size()) L[il].stride = bytes; }
    int k(int il) const { return il >= 0 && il < (int) L.size() ? L[il].k : 0; }

    // ---- measured on the lane's boss thread, once per served request ---------------------------------------------
    // ms: the request's span (its serve()); gap: the time from the previous ack to this request was seen.
    void observe(int il, uint64_t slots, uint64_t groups, double ms, double gap_ms) {
        if (!on || il < 0 || il >= (int) L.size() || groups == 0) return;
        Layer& l = L[il];
        const double x[2] = {1.0, (double) slots};
        for (int i = 0; i < 2; ++i) {
            l.B[i] = lam * l.B[i] + x[i] * ms;
            for (int j = 0; j < 2; ++j) l.A[i][j] = lam * l.A[i][j] + x[i] * x[j];
        }
        ++l.samples;
        l.win_ms += ms, l.win_gap_ms += gap_ms, l.win_slots += slots, l.win_groups += groups, ++l.win_reqs;
        if (l.samples >= min_samples) solve(il);   // (a 2x2 solve a request: the fit is always current)
    }

    // ---- between steps -------------------------------------------------------------------------------------------
    void solve(int il) {
        Layer& l = L[il];
        if (l.samples < min_samples) return;
        double M[2][3] = {{l.A[0][0], l.A[0][1], l.B[0]}, {l.A[1][0], l.A[1][1], l.B[1]}};
        M[1][1] += ridge * M[0][0];
        const double det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
        if (std::fabs(det) < 1e-12) return;
        l.a = std::max((M[0][2] * M[1][1] - M[0][1] * M[1][2]) / det, 0.0);
        l.c = std::max((M[0][0] * M[1][2] - M[1][0] * M[0][2]) / det, 0.0);
    }
    bool fitted(int il) const { return L[il].samples >= min_samples && L[il].c > 0 && L[il].stride > 0; }
    int fitted_layers() const {
        int n = 0;
        for (int il = 0; il < (int) L.size(); ++il) n += fitted(il);
        return n;
    }

    // Recompute every ready layer's k.  Returns true when any layer wants a different split than the baked one.
    bool decide() {
        if (!on || bw <= 0) return false;
        bool moved = false;
        for (int il = 0; il < (int) L.size(); ++il) {
            Layer& l = L[il];
            if (l.win_reqs == 0 || l.win_groups == 0) { l.k_next = l.k; continue; }
            solve(il);
            if (!fitted(il)) { l.k_next = l.k; continue; }
            const double reqs = (double) l.win_reqs;
            // the layer's host groups in one request: its lane groups (mean) plus the groups the device read (+ k is
            // exact while k < n_host; a window where the lane saw nothing keeps the last full-split estimate)
            const int n_host = (int) std::lround((double) l.win_groups / reqs) + l.k;
            if (n_host < 2 || l.win_slots == 0) { l.k_next = l.k; continue; }
            l.n_host = n_host;                                                  // (reported and carried to the next run)
            const double avg = (double) l.win_slots / (double) l.win_groups;    // slots in one host group
            const double slots = avg * n_host;                                  // the layer's host slots
            const double pcie = (double) l.stride / (bw * 1e6);                 // ms for one host group over PCIe
            const double gap = l.win_gap_ms / (double) l.win_reqs;              // measured device time not overlapped
            const double dev0 = std::max(0.0, gap - (double) l.k * pcie);       // (the last k groups are in the gap)
            // their `pick`: the k with the smallest max(lane, device); a balanced split hides the work
            int best = std::min(l.k, n_host - 1);
            double best_t = 1e300;
            for (int kk = 0; kk < n_host; ++kk) {
                const double lane = l.a + l.c * slots * (double) (n_host - kk) / (double) n_host;
                const double dev = dev0 + (double) kk * pcie;
                const double t = std::max(lane, dev);
                if (t < best_t - 1e-9) best_t = t, best = kk;
            }
            // their exploration: keep both sides observed (every 64th decision moves one group over)
            if ((++explore & 63u) == 0) best = std::min(n_host - 1, best + 1);
            l.k_next = best;
            if (best != l.k) moved = true;
        }
        for (Layer& l : L) l.win_ms = l.win_gap_ms = 0, l.win_slots = l.win_groups = l.win_reqs = 0;
        ++decisions;
        return moved;
    }
    // the graphs now carry k_next: make it the baked value
    void commit() {
        for (Layer& l : L) if (l.k_next >= 0) l.k = l.k_next;
        ++commits;
    }
    uint64_t decision_count() const { return decisions; }
    uint64_t commit_count() const { return commits; }

    void report() const {
        for (int il = 0; il < (int) L.size(); ++il) {
            const Layer& l = L[il];
            if (!l.samples) continue;
            std::fprintf(stderr, "hy4f: split fit L%d: lane %.3f ms + %.5f ms a slot, %d samples, gap %.3f ms, "
                                 "n_host %d, PCIe %d groups\n", il, l.a, l.c, l.samples,
                         l.win_reqs ? l.win_gap_ms / (double) l.win_reqs : 0.0, l.n_host, l.k);
        }
    }

    // HY4F_SPLIT_FIT_OUT: one line a layer.  Reading an existing file (or HY4F_SPLIT_FIT_IN) seeds this run.
    void dump() const {
        const char* out = std::getenv("HY4F_SPLIT_FIT_OUT");
        if (!out || !*out || !on) return;
        std::FILE* f = std::fopen(out, "w");
        if (!f) return;
        std::fprintf(f, "# hy4f split fit: F <layer> <samples> <a_ms> <c_ms_a_slot> <k> <n_host> <stride>\n");
        for (int il = 0; il < (int) L.size(); ++il) {
            const Layer& l = L[il];
            if (!l.samples) continue;
            std::fprintf(f, "F %d %d %.6f %.9f %d %d %zu\n", il, l.samples, l.a, l.c, l.k, l.n_host, l.stride);
        }
        std::fclose(f);
    }
    void load() {
        const char* in = std::getenv("HY4F_SPLIT_FIT_IN");
        if (!in || !*in) in = std::getenv("HY4F_SPLIT_FIT_OUT");   // (a previous run's file, refined in place)
        if (!in || !*in) return;
        std::FILE* f = std::fopen(in, "r");
        if (!f) return;
        char kind = 0;
        int il = 0, n = 0, k = 0, n_host = 0;
        double a = 0, c = 0;
        size_t stride = 0;
        while (std::fscanf(f, " %c %d %d %lf %lf %d %d %zu", &kind, &il, &n, &a, &c, &k, &n_host, &stride) == 8)
            if (kind == 'F' && il >= 0 && il < (int) L.size() && k >= 0) {
                Layer& l = L[il];
                l.samples = std::max(l.samples, n);
                l.a = std::max(a, 0.0), l.c = std::max(c, 0.0);
                l.k = l.k_next = k, l.n_host = n_host;
                if (!l.stride) l.stride = stride;
            }
        std::fclose(f);
    }

private:
    bool on = false;
    double bw = 0;   // GB/s, pinned host -> device (measured once at load)
    uint32_t explore = 0;
    uint64_t decisions = 0, commits = 0;
    std::vector<Layer> L;
};

}  // namespace strata::hy4f
