// src/core/peer_experts_run.cpp - peer experts: planning, launching and the fetched-expert path.
#include "peer_experts_internal.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/core/load_progress.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/core/window_clock.hpp"

#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/kernels/quantize_act.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include "xolotl/log.hpp"

namespace xolotl::core {

namespace {

bool is_exl3_family(int t) {
    return xolotl::kernels::cpu::exl3_supported(t) || xolotl::kernels::cpu::stq_pair_supported(t);
}

/// Whether the current device runs the tile products for L: the tiles are built for Blackwell (an Ada peer keeps q8_1).
bool tile_layer(const xolotl::kernels::NativeExpertLayout& L) {
    if (L.gu_type == 40) return false;   // NVFP4 tile products stall in the peer context at batch shapes; the grouped path serves them
    if (!xolotl::kernels::moe::tile_layout_ok(L)) return false;
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 12;
}

/// A layer's experts for the plan block `dm` (device): the tile products on rows in `xh`, h in `scratch`, rows into `out`.
void tile_experts(const xolotl::kernels::NativeExpertLayout& L, int n_expert, const Meta* dm, int pairs, const void* xh,
                  void* scratch, float* out, cudaStream_t s) {
    namespace moe = xolotl::kernels::moe;
    const moe::TilePlan p{dm->ptr, dm->start, dm->count, dm->dst, dm->tok, pairs};
    moe::gate_up_layout(L, n_expert, p, static_cast<const uint16_t*>(xh), static_cast<uint16_t*>(scratch), s);
    moe::down_layout(L, n_expert, p, static_cast<const uint16_t*>(scratch), out, s);
}

}  // namespace

bool PeerExperts::plan(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, int& groups,
                       int& rows, std::string& err) {
    row_of_.clear();
    plan_experts_.clear();
    groups = rows = 0;
    const int64_t n = n_tok * k;
    bool ok = n <= g_cap;
    if (!ok) err = "peer experts: window too large";
    Meta& m = *(Meta*) h_meta_;
    // distinct experts in routing order; each one's entries become compact rows
    for (int64_t i = 0; ok && kind && i < n; ++i) {
        if (kind[i] != 2) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        const int32_t slot = res_[(size_t) (layer * n_expert_ + ids[i])];
        if (slot < 0) {
            err = "peer experts: an entry was planned for the peer but is not resident";
            ok = false;
            groups = rows = 0;
            row_of_.clear();
            plan_experts_.clear();
            break;
        }
        m.ptr[groups] = (unsigned long long) cache_.device_slot(slot);
        m.start[groups] = rows;
        plan_experts_.push_back(ids[i]);
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) {
                m.dst[rows] = rows;
                m.tok[rows] = (int32_t) (j / k);
                m.out_row[rows] = (int32_t) j;
                row_of_.push_back((int32_t) j);
                ++rows;
            }
        ++groups;
    }
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    experts_ += groups;
    entries_ += rows;
    return ok;
}

bool PeerExperts::launch_stq_v8(int64_t layer, void* h_meta, const void* meta_map, void* d_meta,
                                const std::vector<int32_t>& experts, int groups, int rows, cudaStream_t s,
                                std::string& err, float* out_override) {
    if (groups <= 0 || rows <= 0) return true;
    if (armed_L_.gate_softcap > 0.f || armed_L_.up_softcap > 0.f || armed_L_.gelu) {
        err = "peer experts: STQ/EXL3 peer dispatch does not support GELU or SwiGLU softcaps";
        return false;
    }
    if (groups > kMetaMax || (int) experts.size() != groups) {
        err = "peer experts: STQ group count mismatch";
        return false;
    }
    Meta* hm = (Meta*) h_meta;
    Meta* dm = (Meta*) d_meta;
    const bool has_layer_types = layer >= 0 && (size_t) layer < stq_gu_types_.size() && !stq_gu_types_[(size_t) layer].empty();
    const size_t vec_bytes = xolotl::kernels::cpu::exl3_vec_bytes(n_embd_, n_ff_);
    int gu_t_of[kMetaMax], d_t_of[kMetaMax];
    size_t up_off_of[kMetaMax];
    int n_native = 0;
    for (int g = 0; g < groups; ++g) {
        int gt = armed_L_.gu_type;
        int dt = armed_L_.d_type;
        if (has_layer_types) {
            const int32_t e = experts[(size_t) g];
            if (e < 0 || (size_t) e >= stq_gu_types_[(size_t) layer].size() ||
                (size_t) e >= stq_d_types_[(size_t) layer].size()) {
                err = "peer experts: STQ expert id out of range";
                return false;
            }
            gt = stq_gu_types_[(size_t) layer][(size_t) e];
            dt = stq_d_types_[(size_t) layer][(size_t) e];
        }
        gu_t_of[g] = gt;
        d_t_of[g] = dt;
        if (!is_exl3_family(gt)) {   // a mixed layer's ggml formats: launch_native_of runs them after the trellis groups
            ++n_native;
            continue;
        }
        if (!xolotl::kernels::exl3_expert_supported(gt, dt, n_embd_, n_ff_)) {
            err = "peer experts: unsupported STQ/EXL3 expert type";
            return false;
        }
        const xolotl::kernels::NativeExpertLayout lb = xolotl::kernels::exl3_expert_layout(gt, dt, n_embd_, n_ff_);
        hm->vec_off[g] = (uint32_t) (lb.bytes - vec_bytes);
        hm->dn_off[g] = (uint32_t) lb.down_off;
        up_off_of[g] = lb.up_off;
    }
    constexpr int kMaxRateBuckets = 32;
    xolotl::kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    uint8_t gdone[kMetaMax], ddone[kMetaMax];
    std::fill_n(gdone, groups, (uint8_t) 0);
    std::fill_n(ddone, groups, (uint8_t) 0);
    for (int g0 = 0; g0 < groups; ++g0) {
        if (!is_exl3_family(gu_t_of[g0])) continue;
        if (!gdone[g0]) {
            if (n_gu >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ gate/up rates";
                return false;
            }
            const int t = gu_t_of[g0];
            const int off = gpos;
            for (int g = g0; g < groups; ++g)
                if (!gdone[g] && gu_t_of[g] == t) {
                    gdone[g] = 1;
                    hm->gu_idx[gpos++] = g;
                }
            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
        }
        if (!ddone[g0]) {
            if (n_d >= kMaxRateBuckets) {
                err = "peer experts: too many distinct STQ down rates";
                return false;
            }
            const int t = d_t_of[g0];
            const int off = dpos;
            for (int g = g0; g < groups; ++g)
                if (!ddone[g] && d_t_of[g] == t) {
                    ddone[g] = 1;
                    hm->d_idx[dpos++] = g;
                }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }
    // the ggml formats' groups by type pair: a bucket's count, group starts and entries, in the words the trellis groups leave
    struct NativeBucket { int gt, dt, count_at, start_at, ng, r0, nr; };
    NativeBucket nb[kMaxRateBuckets];
    int n_nb = 0;
    if (n_native > 0) {
        static thread_local Meta t;
        t = *hm;
        uint8_t moved[kMetaMax];
        std::fill_n(moved, groups, (uint8_t) 0);
        int g1 = 0, r1 = 0, words = 0;
        int new_of[kMetaMax];
        const auto move = [&](int g) {
            new_of[g] = g1;
            hm->ptr[g1] = t.ptr[g];
            hm->start[g1] = r1;
            hm->vec_off[g1] = t.vec_off[g];
            hm->dn_off[g1] = t.dn_off[g];
            ++g1;
            for (int r = t.start[g]; r < t.start[g + 1]; ++r, ++r1) {
                hm->dst[r1] = r1;
                hm->tok[r1] = t.tok[r];
                hm->out_row[r1] = t.out_row[r];
            }
            moved[g] = 1;
        };
        for (int g = 0; g < groups; ++g)
            if (is_exl3_family(gu_t_of[g])) move(g);
        for (int i = 0; i < gpos; ++i) hm->gu_idx[i] = new_of[t.gu_idx[i]];
        for (int i = 0; i < dpos; ++i) hm->d_idx[i] = new_of[t.d_idx[i]];
        const int n_x3 = g1;
        hm->count[0] = n_x3;
        words = n_x3;
        for (int g0 = 0; g0 < groups; ++g0) {
            if (moved[g0]) continue;
            if (n_nb >= kMaxRateBuckets) {
                err = "peer experts: too many distinct expert formats";
                return false;
            }
            NativeBucket& b = nb[n_nb++];
            b = {gu_t_of[g0], d_t_of[g0], n_x3 + n_nb - 1, words, 0, r1, 0};
            const int first = g1;
            for (int g = g0; g < groups; ++g)
                if (!moved[g] && gu_t_of[g] == b.gt && d_t_of[g] == b.dt) move(g);
            b.ng = g1 - first;
            b.nr = r1 - b.r0;
            if (words + b.ng + 1 > kMetaMax) {
                err = "peer experts: a mixed layer's plan is too large";
                return false;
            }
            for (int g = 0; g < b.ng; ++g) hm->gu_idx[words + g] = hm->start[first + g] - b.r0;
            hm->gu_idx[words + b.ng] = b.nr;
            words += b.ng + 1;
            hm->d_idx[b.count_at] = b.ng;
        }
        hm->start[groups] = r1;
        for (int r = 0; r < rows && r < (int) row_of_.size() && hm == (Meta*) h_meta_; ++r) row_of_[(size_t) r] = hm->out_row[r];
    }
    if (meta_map != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        xolotl::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, meta_map, d_meta, kFullMetaWords, s);
    } else if (!ck(cudaMemcpyAsync(d_meta, h_meta, sizeof(Meta), cudaMemcpyHostToDevice, s), "stq plan", err)) {
        return false;
    }
    if (n_native > 0) {
        namespace bk = xolotl::kernels;
        bk::quantize_q8_1_rows(d_x_, armed_tok_, n_embd_, d_q8_, s);
        const bool dep_prev = bk::native_grouped_set_dependents(false);
        for (int i = 0, g0 = groups - n_native; i < n_nb; g0 += nb[i++].ng) {
            const NativeBucket& b = nb[i];
            const auto lb = bk::native_expert_layout(b.gt, b.dt, n_embd_, n_ff_, armed_L_.swiglu_limit);
            bk::native_expert_grouped(lb, dm->ptr + g0, dm->gu_idx + b.start_at, dm->d_idx + b.count_at, dm->dst + b.r0, dm->tok + b.r0,
                                      b.ng, b.nr, d_q8_, d_scratch_, d_out_, s);
        }
        bk::native_grouped_set_dependents(dep_prev);
    }
    if (n_gu > 0)
        xolotl::kernels::exl3_expert_grouped_v8(n_embd_, n_ff_, dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                                            dm->vec_off, dm->dn_off, dm->gu_idx, gu_b, n_gu, dm->d_idx, d_b, n_d,
                                            n_nb > 0 ? nb[0].r0 : rows, d_x_, d_scratch_, d_out_, s, armed_L_.swiglu_limit);
    if (out_override != nullptr) {
        try {
            xolotl::kernels::scatter_rows_f32(d_out_, out_override, dm->out_row, rows, n_embd_, s);
        } catch (const std::exception& e) {
            err = std::string("peer experts: scatter: ") + e.what();
            return false;
        }
    } else if (rows_map_ != nullptr) {
        xolotl::kernels::scatter_rows_f32(d_out_, rows_map_, dm->out_row, rows, n_embd_, s, dm->count + 1);
    }
    return true;
}

namespace {

/// Whether two layouts run the same grouped kernels.
bool same_kernels(const xolotl::kernels::NativeExpertLayout& a, const xolotl::kernels::NativeExpertLayout& b) {
    return a.gu_type == b.gu_type && a.up_type == b.up_type && a.d_type == b.d_type && a.n_embd == b.n_embd &&
           a.n_ff == b.n_ff && (a.swiglu_limit > 0.0f) == (b.swiglu_limit > 0.0f) &&
           (a.gate_softcap > 0.0f) == (b.gate_softcap > 0.0f) && a.gelu == b.gelu && (a.relu2_cap > 0.0f) == (b.relu2_cap > 0.0f);
}

}  // namespace

bool PeerExperts::preload_kernels(std::string& err) {
    const auto& lay = xolotl::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    if ((int64_t) lay.fmt.size() < n_layers_) {
        err = "peer experts: the expert layout has fewer layer formats than the peer was opened with";
        return false;
    }
    On on(device_);
    const cudaStream_t s = stream_;
    std::vector<kernels::NativeExpertLayout> preloaded;
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        const auto& f = lay.fmt[(size_t) layer];
        auto L = xolotl::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.swiglu_limit, f.up_type);
        L.gate_softcap = f.gate_softcap;
        L.up_softcap = f.up_softcap;
        L.gelu = f.gelu;
        if (f.relu2_cap > 0.f) xolotl::kernels::native_expert_gateless(L, f.relu2_cap);
        if (is_exl3_family(f.gu_type)) continue;   // the v8 launcher loads its own images on its first launch; native_expert_grouped would warm the non-v8 ones
        bool seen = false;
        for (const auto& o : preloaded) seen = seen || same_kernels(o, L);
        if (seen) continue;
        // the empty plan the warmups run over: the count word is 0, so no entries run, but the first launch of
        // these kernels on this device must not wait for a graph to be running beside it
        int32_t* none = nullptr;
        if (!ck(cudaMalloc(&none, 256), "preload plan", err)) return false;
        if (!ck(cudaMemsetAsync(none, 0, 256, s), "preload plan", err)) { cudaFree(none); return false; }
        const bool dep_prev = xolotl::kernels::native_grouped_set_dependents(false);   // the plain images: the peer launches run plain
        if (tile_layer(L)) {
            xolotl::kernels::PdlScope peer_plain(false);   // peer tile launches stay plain, whatever scope the caller runs in
            xolotl::kernels::moe::rows_xh(L, d_x_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            const xolotl::kernels::moe::TilePlan w{(const unsigned long long*) none, none, none, none, none, 1};
            xolotl::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            xolotl::kernels::quantize_q8_1_rows_copy(d_x_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s);
            xolotl::kernels::quantize_q8_1_rows(d_x_, 1, n_embd_, d_q8_, s);
            xolotl::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 1, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
            xolotl::kernels::native_grouped_set_mma_hint(true);   // and the tensor-core gate/up image, where it applies
            xolotl::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 1, d_q8_,
                                                   d_scratch_, d_out_, s, 1);
            xolotl::kernels::native_grouped_set_mma_hint(false);
            xolotl::kernels::native_expert_grouped(L, (const unsigned long long*) none, none, none, none, none, 1, 160, d_q8_,
                                                   d_scratch_, d_out_, s, 1);   // and the stream-wide images (160 = kStreamWide in iq_kernels.cu)
        }
        xolotl::kernels::native_grouped_set_dependents(dep_prev);
        cudaFree(none);
        preloaded.push_back(L);
    }
    float* dst = rows_map_;
    if (!dst && h_out_ != nullptr) {
        float* dev_out = nullptr;
        if (!ck(cudaHostGetDevicePointer((void**) &dev_out, h_out_, 0), "preload scatter destination", err)) return false;
        dst = dev_out;
    }
    if (n_embd_ % 4 == 0) {
        if (dst == nullptr) dst = d_out_;   // the direct path has no host destination at open: warm the scatter on a self-copy
        int32_t* idx = nullptr;
        if (!ck(cudaMalloc(&idx, sizeof(int32_t)), "preload scatter", err)) return false;
        if (!ck(cudaMemsetAsync(idx, 0, sizeof(int32_t), s), "preload scatter", err)) { cudaFree(idx); return false; }
        xolotl::kernels::scatter_rows_f32(d_out_, dst, idx, 1, n_embd_, s);
        cudaFree(idx);
    }
    return ck(cudaStreamSynchronize(s), "peer kernel preload", err);
}

bool PeerExperts::arm(const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups,
                      std::string& err) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (queued_ && !idle(err)) return false;   // the last share has read its plan and its scratch slots
    scratch_used_ = 0;
    scratch_off_ = 0;
    fetched_groups_ = fetched_rows_ = 0;
    const int64_t cap = n_tok * k;
    if (cap <= 0 || cap > g_cap) { err = "peer experts: window too large"; return false; }
    On on(device_);
    const cudaStream_t s = stream_;
    if (x != x_host_) {
        if (!ck(cudaHostGetDevicePointer((void**) &x_map_, const_cast<float*>(x), 0), "mapped activations", err)) return false;
        x_host_ = x;
    }
    const bool stq = is_exl3_family(L.gu_type) || (L.gu_type <= 0 && has_stq_layers_);
    if (stq) {
        if (L.gate_softcap > 0.f || L.up_softcap > 0.f || L.gelu) {
            err = "peer experts: STQ/EXL3 peer dispatch does not support GELU or SwiGLU softcaps";
            return false;
        }
        if (!ensure_stq_scratch(err)) return false;
        armed_ = true;
        armed_stq_ = true;
        armed_tok_ = n_tok;
        armed_k_ = k;
        armed_L_ = L;
        queued_ = false;
        return true;
    }
    armed_stq_ = false;
    Meta* dm = (Meta*) d_meta_;
    // a lazy module load of a kernel queued behind the word would wait for the card, and the card for the word: a
    // layout's kernels first run once over an empty plan (mapped words left 0)
    if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); })) {
        const int32_t* none = (const int32_t*) (go_map_ + 8);
        if (tile_layer(L)) {
            xolotl::kernels::PdlScope peer_plain(false);   // peer tile launches stay plain, like the grouped ones below
            xolotl::kernels::moe::rows_xh(L, x_map_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            const xolotl::kernels::moe::TilePlan w{dm->ptr, none, none, dm->dst, dm->tok, 1};
            xolotl::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            xolotl::kernels::quantize_q8_1_rows_copy(x_map_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s);
            const bool dep_prev = xolotl::kernels::native_grouped_set_dependents(false);
            xolotl::kernels::native_expert_grouped(L, dm->ptr, none, none, dm->dst, dm->tok, 1, 1, d_q8_, d_scratch_, d_out_, s, 1);
            xolotl::kernels::native_grouped_set_dependents(dep_prev);
        }
        xolotl::kernels::scatter_rows_f32(d_out_, rows_map_, dm->out_row, 1, n_embd_, s, none);
        loaded_.push_back(L);
    }
    // x (pinned, portable, mapped) and the plan are read where they are by the quantize launch, so the share never
    // waits behind a slot copy on the card's copy engines; the grouped kernels and the scatter read the counts
    xolotl::kernels::wait_word(go_map_, ++go_seq_, s);
    if (tile_layer(L)) {
        xolotl::kernels::PdlScope peer_plain(false);
        xolotl::kernels::moe::rows_xh(L, x_map_, (int) n_tok, (uint16_t*) d_q8_, meta_map_, d_meta_, kBaseMetaWords, s);
        tile_experts(L, (int) n_expert_, dm, (int) cap, d_q8_, d_scratch_, d_out_, s);
    } else {
        xolotl::kernels::quantize_q8_1_rows_copy(x_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_, kBaseMetaWords, s);
        const bool dep_prev = xolotl::kernels::native_grouped_set_dependents(false);   // plain launches: dependents never complete on this stream while the graph runs
        xolotl::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, cap, cap, d_q8_, d_scratch_,
                                               d_out_, s, std::min(cap, std::max<int64_t>(1, grid_groups)));
        xolotl::kernels::native_grouped_set_dependents(dep_prev);
    }
    xolotl::kernels::scatter_rows_f32(d_out_, rows_map_, dm->out_row, cap, n_embd_, s, dm->count + 1);
    armed_ = queued_ = true;
    armed_tok_ = n_tok;
    armed_k_ = k;
    armed_L_ = L;
    return true;
}

bool PeerExperts::raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err) {
    if (!armed_) return true;
    int groups = 0, rows = 0;
    bool ok = plan(layer, ids, armed_tok_, armed_k_, kind, groups, rows, err);
    if (ok && scratch_used_ > 0) ok = plan_fetched(ids, armed_tok_ * armed_k_, kind, err);
    armed_ = false;
    armed_layer_ = layer;
    launched_rows_ = rows;
    launched_direct_ = true;
    if (armed_stq_) {
        if (!ok) return false;
        if (groups == 0 && fetched_rows_ == 0) return true;
        On on(device_);
        xolotl::kernels::exl3_copy_rows(x_map_, d_x_, armed_tok_ * n_embd_, stream_);
        queued_ = true;
        if (groups > 0 && !launch_stq_v8(layer, h_meta_, meta_map_, d_meta_, plan_experts_, groups, rows, stream_, err))
            return false;
        return true;
    }
    std::atomic_thread_fence(std::memory_order_release);   // the plan before the word
    *(volatile uint32_t*) go_ = go_seq_;
    return ok;
}

bool PeerExperts::open_scratch(int n, uint64_t bytes, std::string& err) {
    On on(device_);
    const uint64_t stride = (bytes + 255) / 256 * 256;
    const bool ok = ck(cudaMalloc((void**) &scratch_base_, stride * (uint64_t) n), "scratch slots", err) &&
                    ck(cudaStreamCreateWithFlags(&fetch_, cudaStreamNonBlocking), "fetch stream", err) &&
                    ck(cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming), "fetch event", err) &&
                    ck(cudaHostAlloc(&h_fplan_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "fetched plan staging", err) &&
                    ck(cudaHostGetDevicePointer(&fplan_map_, h_fplan_, 0), "mapped fetched plan", err) &&
                    ck(cudaMalloc(&d_fplan_, sizeof(Meta)), "fetched plan", err);
    if (!ok) return false;   // no slot to fetch into; close() frees what was taken
    scratch_bytes_ = stride;
    scratch_total_bytes_ = stride * (uint64_t) n;
    scratch_off_ = 0;
    // Flat packing fits more experts into the same buffer than the old stride-per-slot scheme; the metadata vectors
    // keep room for every fetch that can fit, capped so Meta::ptr[kMetaMax] never overflows.
    const int cap = std::min<int>((int) kMetaMax, std::max<int>(n, 2 * n));
    scratch_.assign((size_t) cap, -1);
    scratch_ptr_.assign((size_t) cap, nullptr);
    return true;
}

bool PeerExperts::scratch_fits(uint64_t bytes) const {
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    return scratch_base_ != nullptr && scratch_used_ < (int) scratch_.size() &&
           aligned > 0 && scratch_off_ + aligned <= scratch_total_bytes_;
}

const uint8_t* PeerExperts::fetch(int64_t expert, const uint8_t* src, uint64_t bytes) {
    if (!scratch_fits(bytes)) return nullptr;
    const uint64_t aligned = (bytes + 255ull) & ~uint64_t(255u);
    uint8_t* dst = scratch_base_ + scratch_off_;
    On on(device_);
    cudaError_t status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, fetch_);
    if (status == cudaSuccess) {
        status = cudaEventRecord(fetch_ev_, fetch_);
        // Without a completion event the host source could be reused while the copy still reads it.
        if (status != cudaSuccess) (void) cudaStreamSynchronize(fetch_);
    }
    if (status != cudaSuccess) {
        (void) cudaGetLastError();
        static std::atomic_flag warned;
        if (!warned.test_and_set(std::memory_order_relaxed))
            xolotl::log::warn("xolotl", "peer expert fetch failed, keeping the expert on CPU: %s", cudaGetErrorString(status));
        return nullptr;
    }
    const int s = scratch_used_++;
    scratch_[(size_t) s] = expert;
    scratch_off_ += aligned;
    scratch_ptr_[(size_t) s] = dst;
    return dst;
}

bool PeerExperts::fetched(int64_t expert) const {
    for (int s = 0; s < scratch_used_; ++s)
        if (scratch_[(size_t) s] == expert) return true;
    return false;
}

bool PeerExperts::fetch_busy() const {
    return scratch_used_ > 0 && fetch_ev_ != nullptr && cudaEventQuery(fetch_ev_) == cudaErrorNotReady;
}

bool PeerExperts::plan_fetched(const int32_t* ids, int64_t n, const int32_t* kind, std::string& err) {
    Meta& m = *(Meta*) h_fplan_;
    fplan_experts_.clear();
    int groups = 0, rows = 0;
    for (int64_t i = 0; kind && i < n; ++i) {
        if (kind[i] != 3) continue;
        bool seen = false;
        for (int64_t j = 0; j < i && !seen; ++j) seen = kind[j] == 3 && ids[j] == ids[i];
        if (seen) continue;
        int s = 0;
        while (s < scratch_used_ && scratch_[(size_t) s] != ids[i]) ++s;
        if (s == scratch_used_) {
            err = "peer experts: an entry was planned in a scratch slot that holds no such expert";
            fplan_experts_.clear();
            return false;
        }
        m.ptr[groups] = (unsigned long long) scratch_ptr_[(size_t) s];
        m.start[groups] = rows;
        fplan_experts_.push_back(ids[i]);
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == 3 && ids[j] == ids[i]) {
                m.dst[rows] = rows;
                m.tok[rows] = (int32_t) (j / armed_k_);
                m.out_row[rows] = (int32_t) j;
                ++rows;
            }
        ++groups;
    }
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    experts_ += groups;
    entries_ += rows;
    fetched_groups_ = groups;
    fetched_rows_ = rows;
    return true;
}

bool PeerExperts::run_fetched(std::string& err) {
    if (fetched_rows_ == 0) return true;
    On on(device_);
    const cudaStream_t s = stream_;
    if (!ck(cudaStreamWaitEvent(s, fetch_ev_, 0), "fetched experts", err)) return false;
    if (armed_stq_) {
        if (!launch_stq_v8(armed_layer_, h_fplan_, fplan_map_, d_fplan_, fplan_experts_, fetched_groups_, fetched_rows_, s, err))
            return false;
    } else {
        Meta* dm = (Meta*) d_fplan_;
        // the plan alone (no rows to quantize: the share left its activations on the card), read where it is
        if (tile_layer(armed_L_)) {
            xolotl::kernels::PdlScope peer_plain(false);
            xolotl::kernels::moe::rows_xh(armed_L_, nullptr, 0, nullptr, fplan_map_, d_fplan_, kBaseMetaWords, s);
            tile_experts(armed_L_, (int) n_expert_, dm, fetched_rows_, d_q8_, d_scratch_, d_out_, s);
        } else {
            xolotl::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, fplan_map_, d_fplan_, kBaseMetaWords, s);
            const bool dep_prev = xolotl::kernels::native_grouped_set_dependents(false);
            xolotl::kernels::native_expert_grouped(armed_L_, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, fetched_groups_, fetched_rows_,
                                                   d_q8_, d_scratch_, d_out_, s, fetched_groups_);
            xolotl::kernels::native_grouped_set_dependents(dep_prev);
        }
        xolotl::kernels::scatter_rows_f32(d_out_, rows_map_, dm->out_row, fetched_rows_, n_embd_, s, dm->count + 1);
    }
    launched_rows_ += fetched_rows_;
    queued_ = true;
    fetched_groups_ = fetched_rows_ = 0;
    return true;
}

bool PeerExperts::launch_gateless(int64_t layer, const kernels::NativeExpertLayout& L, int groups, int rows, int64_t n_tok,
                                  float* out, std::string& err) {
    namespace bk = xolotl::kernels;
    const cudaStream_t s = stream_;
    const auto& gu = stq_gu_types_[(size_t) layer];
    const auto& dt = stq_d_types_[(size_t) layer];
    if ((int64_t) gateless_descs_.size() < n_layers_) gateless_descs_.resize((size_t) n_layers_, nullptr);
    if (!gateless_descs_[(size_t) layer]) {
        std::vector<bk::Exl3ExpertDesc> d((size_t) n_expert_);
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (!bk::cpu::exl3_supported(gu[(size_t) e])) continue;
            auto le = bk::native_expert_layout(gu[(size_t) e], dt[(size_t) e], n_embd_, n_ff_);
            bk::native_expert_gateless(le, L.relu2_cap);
            d[(size_t) e] = bk::exl3_gateless_desc(le);
        }
        void* p = nullptr;
        if (!ck(cudaMalloc(&p, d.size() * sizeof(d[0])), "expert descriptors", err)) return false;
        gateless_descs_[(size_t) layer] = (bk::Exl3ExpertDesc*) p;
        if (!ck(cudaMemcpy(p, d.data(), d.size() * sizeof(d[0]), cudaMemcpyHostToDevice), "expert descriptors", err)) return false;
    }
    // the plan again with the MXFP4 groups in front; d_idx names each row's expert
    Meta& m = *(Meta*) h_meta_;
    static thread_local Meta t;
    t = m;
    int g1 = 0, r1 = 0, n_mx = 0;
    for (const bool x3 : {false, true}) {
        for (int g = 0; g < groups; ++g) {
            const int32_t e = plan_experts_[(size_t) g];
            if (bk::cpu::exl3_supported(gu[(size_t) e]) != x3) continue;
            m.ptr[g1] = t.ptr[g];
            m.start[g1++] = r1;
            for (int r = t.start[g]; r < t.start[g + 1]; ++r, ++r1) {
                m.dst[r1] = r1;
                m.tok[r1] = t.tok[r];
                m.out_row[r1] = t.out_row[r];
                m.d_idx[r1] = e;
            }
        }
        if (!x3) n_mx = g1;
    }
    m.start[groups] = rows;
    m.count[0] = n_mx;
    m.count[1] = rows;
    m.count[2] = groups - n_mx;
    for (int r = 0; r < rows; ++r) row_of_[(size_t) r] = m.out_row[r];
    if (!ck(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "plan", err)) return false;
    const Meta* dm = (const Meta*) d_meta_;
    const bool dep_prev = bk::native_grouped_set_dependents(false);
    bk::PdlScope plain(false);
    if (n_mx > 0) {
        bk::quantize_q8_1_rows(d_x_, n_tok, n_embd_, d_q8_, s);
        bk::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, n_mx, m.start[n_mx], d_q8_, d_scratch_, d_out_, s);
    }
    if (groups > n_mx)
        bk::exl3_gateless_grouped(n_embd_, n_ff_, L.relu2_cap, gateless_descs_[(size_t) layer], dm->d_idx, dm->ptr + n_mx,
                                  dm->start + n_mx, dm->count + 2, dm->dst, dm->tok, groups - n_mx, rows, d_x_, d_scratch_, d_out_, s);
    bk::native_grouped_set_dependents(dep_prev);
    if (out) {
        try {
            bk::scatter_rows_f32(d_out_, out, dm->out_row, rows, n_embd_, s);
        } catch (const std::exception& e) {
            err = std::string("peer experts: scatter: ") + e.what();
            return false;
        }
        launched_direct_ = true;
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s), "results", err);
}

bool PeerExperts::launch_layout(int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids,
                                int64_t n_tok, int64_t k, const int32_t* kind, std::string& err, float* out) {
    const bool direct = out != nullptr;
    launched_direct_ = false;
    launched_rows_ = 0;
    int groups = 0, rows = 0;
    if (!plan(layer, ids, n_tok, k, kind, groups, rows, err)) return false;
    if (groups == 0) return true;
    launched_rows_ = rows;
    On on(device_);
    const cudaStream_t s = stream_;
    // direct: x is the verifier's pinned (portable) doorbell row block - copied from where it is
    if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * n_embd_) * sizeof(float));
    if (L.relu2_cap > 0.f && is_stq_layer(layer)) {
        if (!ensure_stq_scratch(err) ||
            !ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * n_embd_) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err))
            return false;
        return launch_gateless(layer, L, groups, rows, n_tok, direct ? out : nullptr, err);
    }
    if (is_exl3_family(L.gu_type) || (L.gu_type <= 0 && is_stq_layer(layer))) {
        armed_L_ = L;
        armed_tok_ = n_tok;
        if (!ensure_stq_scratch(err)) return false;
        if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * n_embd_) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err))
            return false;
        if (!launch_stq_v8(layer, h_meta_, nullptr, d_meta_, plan_experts_, groups, rows, s, err, direct ? out : nullptr))
            return false;
        if (direct) {
            launched_direct_ = true;
            return true;
        }
        return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
                  "results", err);
    }
    if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * n_embd_) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
        !ck(cudaMemcpyAsync(d_meta_, h_meta_, offsetof(Meta, vec_off), cudaMemcpyHostToDevice, s), "plan", err))
        return false;
    Meta* dm = (Meta*) d_meta_;
    if (tile_layer(L)) {
        xolotl::kernels::PdlScope peer_plain(false);
        xolotl::kernels::moe::rows_xh(L, d_x_, (int) n_tok, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
        tile_experts(L, (int) n_expert_, dm, rows, d_q8_, d_scratch_, d_out_, s);
    } else {
        xolotl::kernels::quantize_q8_1_rows(d_x_, n_tok, n_embd_, d_q8_, s);
        xolotl::kernels::native_grouped_set_mma_hint(rows >= 2 * groups);   // several entries per expert
        const bool dep_prev = xolotl::kernels::native_grouped_set_dependents(false);
        xolotl::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
        xolotl::kernels::native_grouped_set_dependents(dep_prev);
        xolotl::kernels::native_grouped_set_mma_hint(false);
    }
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            xolotl::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, n_embd_, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
              "results", err);
}

}  // namespace xolotl::core
