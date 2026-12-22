// src/models/deepseek41/dspark_parity_sampling.cpp - the DSpark parity program's stochastic draft sampling checks.
#include "dspark_parity_util.hpp"

#include "xolotl/core/device_copy.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/sampler.hpp"
#include "xolotl/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace xolotl::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace dspark_parity_detail {

void dspark_parity_sampling(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, cudaStream_t qs, int kV) {
    auto host_philox = [](uint64_t seed, uint64_t counter, uint32_t purpose) -> float {
        uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
        uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0;
            const uint64_t p1 = (uint64_t) 0xBB67AE85u * c2;
            const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ (uint32_t) r;
            const uint32_t n1 = (uint32_t) p1;
            const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3 ^ purpose;
            const uint32_t n3 = (uint32_t) p0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        return (float) (c0 >> 8) * (1.0f / 16777216.0f);
    };
    struct RefDraw {
        int32_t pick = 0;
        std::vector<int32_t> q_ids;
        std::vector<float> q_p;
    };
    auto cpu_sample_ref = [&](const std::vector<float>& row, const DsparkDrawMeta& m, int step_i) -> RefDraw {
        const int V = (int) row.size();
        int k = (m.top_k > 0 && m.top_k < kDsparkQMax) ? (int) m.top_k : kDsparkQMax;
        if (k > V) k = V;
        if (k < 1) k = 1;
        std::vector<std::pair<float, int32_t>> items;
        items.reserve((size_t) V);
        for (int v = 0; v < V; ++v) {
            if (row[(size_t) v] > -std::numeric_limits<float>::infinity())
                items.push_back({row[(size_t) v], v});
        }
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        const int n_valid = std::min(k, (int) items.size());
        if (n_valid > 0) std::partial_sort(items.begin(), items.begin() + n_valid, items.end(), cmp);
        RefDraw out;
        out.q_ids.assign(kDsparkQMax, -1);
        out.q_p.assign(kDsparkQMax, 0.0f);
        if (n_valid == 0) {
            out.pick = 0;
            out.q_ids[0] = 0;
            out.q_p[0] = 1.0f;
            return out;
        }
        if (!(m.temperature > 0.0f)) {
            out.pick = items[0].second;
            out.q_ids[0] = items[0].second;
            out.q_p[0] = 1.0f;
            return out;
        }
        int n_keep = n_valid;
        const float mx = items[0].first;
        if (m.top_p < 1.0f && n_keep > 1) {
            std::vector<double> ex((size_t) n_keep);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                ex[(size_t) i] = std::exp((double) items[(size_t) i].first - (double) mx);
                sum += ex[(size_t) i];
            }
            int cut = n_keep;
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[(size_t) i] / sum;
                if (cum >= (double) m.top_p) { cut = i + 1; break; }
            }
            const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
            if (cut < mk) cut = std::min(mk, n_keep);
            if (cut < n_keep) n_keep = cut;
        }
        if (m.min_p > 0.0f && n_keep > 1) {
            const float thresh = mx + std::log(m.min_p);
            for (int i = 1; i < n_keep; ++i) {
                if (items[(size_t) i].first < thresh) { n_keep = i; break; }
            }
        }
        const float inv_t = 1.0f / m.temperature;
        std::vector<float> sc((size_t) n_keep);
        for (int i = 0; i < n_keep; ++i)
            sc[(size_t) i] = inv_t != 1.0f ? items[(size_t) i].first * inv_t : items[(size_t) i].first;
        const float smx = sc[0];
        std::vector<double> ex((size_t) n_keep);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            ex[(size_t) i] = std::exp((double) sc[(size_t) i] - (double) smx);
            sum += ex[(size_t) i];
        }
        for (int i = 0; i < n_keep; ++i) {
            ex[(size_t) i] = sum > 0.0 ? ex[(size_t) i] / sum : (i == 0 ? 1.0 : 0.0);
            out.q_ids[(size_t) i] = items[(size_t) i].second;
            out.q_p[(size_t) i] = (float) ex[(size_t) i];
        }
        const float u = host_philox(m.seed, (uint64_t) (m.pos + 1 + step_i), 1u);
        double cum = 0.0;
        int pi = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[(size_t) i];
            if ((double) u < cum) { pi = i; break; }
        }
        out.pick = items[(size_t) pi].second;
        return out;
    };

    std::vector<float> s_logits(kV);
    for (float& v : s_logits) v = 2.5f * nd(rng);
    Dev<float> ds_log(s_logits);
    Dev<uint8_t> ds_ws(dspark_sample_workspace_bytes());
    Dev<DsparkDrawMeta> ds_meta(1);
    Dev<int32_t> ds_pick(1), ds_qids(kDsparkQMax);
    Dev<float> ds_qp(kDsparkQMax);

    auto check_case = [&](const char* label, const std::vector<float>& host_row, const Dev<float>& dev_row,
                          const DsparkDrawMeta& m, int step_i, cudaGraphExec_t graph = nullptr) -> bool {
        check(xolotl::core::device_copy(ds_meta.p, &m, sizeof(m), cudaMemcpyHostToDevice), "meta h2d");
        if (graph) {
            check(cudaGraphLaunch(graph, qs), "sample graph launch");
        } else {
            dspark_sample_row(dev_row.p, (int) host_row.size(), ds_meta.p, step_i, ds_pick.p, ds_qids.p, ds_qp.p,
                              ds_ws.p, qs);
        }
        check(cudaStreamSynchronize(qs), "sample sync");
        const RefDraw ref = cpu_sample_ref(host_row, m, step_i);
        const int32_t got_pick = ds_pick.down()[0];
        const std::vector<int32_t> got_ids = ds_qids.down();
        const std::vector<float> got_p = ds_qp.down();
        bool ok = got_pick == ref.pick && got_ids == ref.q_ids;
        double psum = 0.0;
        float max_dp = 0.0f;
        for (int i = 0; i < kDsparkQMax; ++i) {
            psum += got_p[(size_t) i];
            max_dp = std::max(max_dp, std::fabs(got_p[(size_t) i] - ref.q_p[(size_t) i]));
        }
        ok = ok && max_dp < 1e-6f && std::fabs(psum - 1.0) < 1e-5;
        if (!ok) {
            std::printf("  %s mismatch: pick %d (want %d) max_dp %.2e psum %.6f\n", label, got_pick, ref.pick,
                        max_dp, psum);
        }
        return ok;
    };

    bool parity_ok = true;
    parity_ok &= check_case("k64_t07", s_logits, ds_log, {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f}, 0);
    parity_ok &= check_case("k16_t10", s_logits, ds_log, {555, 999ull, 16, 1, 1.0f, 1.0f, 0.0f}, 2);
    parity_ok &= check_case("k32_t13", s_logits, ds_log, {0, 12345ull, 32, 3, 1.3f, 0.80f, 0.02f}, 4);
    parity_ok &= check_case("temp0", s_logits, ds_log, {7, 1ull, 64, 1, 0.0f, 0.95f, 0.05f}, 0);
    parity_ok &= check_case("topp0", s_logits, ds_log, {8, 2ull, 32, 2, 0.7f, 0.0f, 0.0f}, 1);
    parity_ok &= check_case("minp_hi", s_logits, ds_log, {9, 3ull, 32, 1, 0.7f, 1.0f, 1.5f}, 2);

    // Exact tie-breaking across multiple 4,096-logit blocks + all -inf edge case
    std::vector<float> tie_logits(kV, -10.0f);
    const int tie_idx[] = {17, 4096 + 3, 4096 + 4095, 8192 + 5, 65536 + 1, 129279};
    for (int idx : tie_idx) tie_logits[(size_t) idx] = 12.5f;
    Dev<float> d_tie(tie_logits);
    parity_ok &= check_case("ties", tie_logits, d_tie, {12, 77ull, 16, 1, 0.8f, 1.0f, 0.0f}, 1);

    std::vector<float> ninf_logits(kV, -std::numeric_limits<float>::infinity());
    Dev<float> d_ninf(ninf_logits);
    parity_ok &= check_case("all_ninf", ninf_logits, d_ninf, {12, 77ull, 16, 1, 0.8f, 0.95f, 0.05f}, 0);

    // CUDA graph capture once, replay with changing pos/seed/top_k/temperature/top_p/min_p
    cudaGraph_t sg = nullptr;
    cudaGraphExec_t sge = nullptr;
    check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeRelaxed), "sample capture begin");
    dspark_sample_row(ds_log.p, kV, ds_meta.p, 3, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
    check(cudaStreamEndCapture(qs, &sg), "sample capture end");
    check(cudaGraphInstantiateWithFlags(&sge, sg, 0), "sample graph instantiate");
    cudaGraphDestroy(sg);
    parity_ok &= check_case("graph_r1", s_logits, ds_log, {1000, 11ull, 64, 1, 0.7f, 0.95f, 0.05f}, 3, sge);
    parity_ok &= check_case("graph_r2", s_logits, ds_log, {2000, 22ull, 20, 1, 1.1f, 0.90f, 0.01f}, 3, sge);
    parity_ok &= check_case("graph_r3", s_logits, ds_log, {3000, 33ull, 8, 2, 0.5f, 0.85f, 0.0f}, 3, sge);
    cudaGraphExecDestroy(sge);
    std::printf("%-22s %s\n", "sample_row parity", parity_ok ? "ok" : "FAIL");
    if (!parity_ok) ++failures;

    // Microbench dspark_sample_row at DeepSeek-V4.1 vocab (129,280)
    {
        const DsparkDrawMeta bm{100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f};
        check(xolotl::core::device_copy(ds_meta.p, &bm, sizeof(bm), cudaMemcpyHostToDevice), "bm meta");
        for (int i = 0; i < 5; ++i)
            dspark_sample_row(ds_log.p, kV, ds_meta.p, 0, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
        cudaEventRecord(e0, qs);
        constexpr int kSReps = 50;
        for (int i = 0; i < kSReps; ++i)
            dspark_sample_row(ds_log.p, kV, ds_meta.p, 0, ds_pick.p, ds_qids.p, ds_qp.p, ds_ws.p, qs);
        cudaEventRecord(e1, qs);
        cudaEventSynchronize(e1);
        float sms = 0.0f;
        cudaEventElapsedTime(&sms, e0, e1);
        std::printf("bench: dspark_sample_row (V=%d, k=64) %.1f us\n", kV, 1000.0 * sms / kSReps);
    }

    // End-to-end Leviathan/Chen losslessness: dspark_sample_row -> xolotl::kernels::sample_tokens(..., n_drawn=1)
    {
        constexpr int kSV = 4096;
        constexpr int kDraws = 16000;
        std::vector<float> p_row(kSV, -20.0f), q_row(kSV, -20.0f);
        // 10 competing tokens with intentionally mismatched target p vs proposal q
        const int ids[10] = {10, 200, 511, 1024, 1500, 2048, 2500, 3001, 3500, 4090};
        const float lp[10] = {4.2f, 3.9f, 3.6f, 3.3f, 3.0f, 2.7f, 2.4f, 2.1f, 1.8f, 1.5f};
        const float lq[10] = {3.5f, 4.4f, 3.1f, 3.7f, 2.2f, 3.2f, 2.8f, 1.9f, 2.6f, 1.2f};
        for (int i = 0; i < 10; ++i) {
            p_row[(size_t) ids[i]] = lp[i];
            q_row[(size_t) ids[i]] = lq[i];
        }
        DsparkDrawMeta m_q{0, 1234567ull, 16, 1, 0.8f, 0.95f, 0.05f};
        const RefDraw p_ref = cpu_sample_ref(p_row, m_q, 0);
        const RefDraw q_ref = cpu_sample_ref(q_row, m_q, 0);
        std::map<int32_t, double> p_map, q_map;
        for (int i = 0; i < kDsparkQMax; ++i) {
            if (p_ref.q_ids[(size_t) i] >= 0) p_map[p_ref.q_ids[(size_t) i]] = p_ref.q_p[(size_t) i];
            if (q_ref.q_ids[(size_t) i] >= 0) q_map[q_ref.q_ids[(size_t) i]] = q_ref.q_p[(size_t) i];
        }
        double alpha_theory = 0.0;
        for (const auto& [tok, pv] : p_map) {
            auto it = q_map.find(tok);
            if (it != q_map.end()) alpha_theory += std::min(pv, it->second);
        }

        Dev<float> dp_log(p_row), dq_log(q_row);
        Dev<int32_t> d_draft(1), d_out(1), d_qids(kDsparkQMax);
        Dev<float> d_qp(kDsparkQMax);
        Dev<DsparkDrawMeta> d_m(1);
        int32_t* h_pair = nullptr;
        check(cudaHostAlloc((void**) &h_pair, 2 * sizeof(int32_t), cudaHostAllocPortable), "pair host");
        std::map<int32_t, int> counts;
        int accepted = 0;
        for (int n = 0; n < kDraws; ++n) {
            m_q.pos = n;
            check(cudaMemcpyAsync(d_m.p, &m_q, sizeof(m_q), cudaMemcpyHostToDevice, qs), "m_q h2d");
            dspark_sample_row(dq_log.p, kSV, d_m.p, 0, d_draft.p, d_qids.p, d_qp.p, ds_ws.p, qs);
            xolotl::kernels::SamplerParams sp{};
            sp.top_k = m_q.top_k;
            sp.top_p = m_q.top_p;
            sp.min_p = m_q.min_p;
            sp.temperature = m_q.temperature;
            sp.min_keep = m_q.min_keep;
            sp.seed = m_q.seed;
            sp.counter = (uint64_t) n;
            sp.draw_drafts = true;
            sp.drafts = d_draft.p;
            sp.q_ids = d_qids.p;
            sp.q_p = d_qp.p;
            sp.q_n = kDsparkQMax;
            sp.n_drawn = 1;
            xolotl::kernels::sample_tokens(dp_log.p, 1, kSV, nullptr, 0, sp, d_out.p, qs);
            check(cudaMemcpyAsync(h_pair + 0, d_draft.p, sizeof(int32_t), cudaMemcpyDeviceToHost, qs), "draft d2h");
            check(cudaMemcpyAsync(h_pair + 1, d_out.p, sizeof(int32_t), cudaMemcpyDeviceToHost, qs), "out d2h");
            check(cudaStreamSynchronize(qs), "draw sync");
            if (h_pair[0] == h_pair[1]) ++accepted;
            ++counts[h_pair[1]];
        }
        cudaFreeHost(h_pair);
        const double alpha_emp = (double) accepted / (double) kDraws;
        const double alpha_se = std::sqrt(alpha_theory * (1.0 - alpha_theory) / (double) kDraws);
        bool dist_ok = std::fabs(alpha_emp - alpha_theory) < 4.5 * alpha_se;
        double max_z = 0.0;
        for (const auto& [tok, cnt] : counts) {
            if (p_map.find(tok) == p_map.end()) dist_ok = false;   // zero mass outside target support
        }
        for (const auto& [tok, pv] : p_map) {
            const double emp = (double) counts[tok] / (double) kDraws;
            const double se = std::sqrt(std::max(pv * (1.0 - pv), 1e-6) / (double) kDraws);
            const double z = std::fabs(emp - pv) / se;
            max_z = std::max(max_z, z);
            if (z > 4.5) dist_ok = false;
        }
        std::printf("%-22s alpha %.4f (theory %.4f) max_z %.2f  %s\n", "drawn_drafts lossless", alpha_emp,
                    alpha_theory, max_z, dist_ok ? "ok" : "FAIL");
        if (!dist_ok) ++failures;
    }

    // Multi-row exact-geometry test (V=129280, T=6, n_drawn=5, top_k=64): verifies strided q_ids/q_p layout
    // between dspark_sample_row and sampler.cu's narrow split kernel (identical logits => 5/5 accepted).
    {
        constexpr int kRows = kDsparkBlock + 1;
        std::vector<float> win_logits((size_t) kRows * kV);
        for (float& v : win_logits) v = 2.0f * nd(rng);
        Dev<float> d_wlog(win_logits);
        Dev<int32_t> d_drafts(kDsparkBlock), d_wout(kRows), d_wqids((size_t) kDsparkBlock * kDsparkQMax);
        Dev<float> d_wqp((size_t) kDsparkBlock * kDsparkQMax);
        const DsparkDrawMeta wm{500, 314159ull, 64, 1, 0.7f, 0.95f, 0.05f};
        check(xolotl::core::device_copy(ds_meta.p, &wm, sizeof(wm), cudaMemcpyHostToDevice), "wm h2d");
        for (int i = 0; i < kDsparkBlock; ++i) {
            dspark_sample_row(d_wlog.p + (size_t) i * kV, kV, ds_meta.p, i, d_drafts.p + i,
                              d_wqids.p + (size_t) i * kDsparkQMax, d_wqp.p + (size_t) i * kDsparkQMax, ds_ws.p, qs);
        }
        xolotl::kernels::SamplerParams sp{};
        sp.top_k = wm.top_k;
        sp.top_p = wm.top_p;
        sp.min_p = wm.min_p;
        sp.temperature = wm.temperature;
        sp.min_keep = wm.min_keep;
        sp.seed = wm.seed;
        sp.counter = 500;
        sp.draw_drafts = true;
        sp.drafts = d_drafts.p;
        sp.q_ids = d_wqids.p;
        sp.q_p = d_wqp.p;
        sp.q_n = kDsparkQMax;
        sp.n_drawn = kDsparkBlock;
        xolotl::kernels::sample_tokens(d_wlog.p, kRows, kV, nullptr, 0, sp, d_wout.p, qs);
        check(cudaStreamSynchronize(qs), "window sync");
        const auto dr = d_drafts.down();
        const auto out = d_wout.down();
        bool win_ok = out[(size_t) kDsparkBlock] >= 0 && out[(size_t) kDsparkBlock] < kV;
        for (int i = 0; i < kDsparkBlock; ++i) win_ok = win_ok && out[(size_t) i] == dr[(size_t) i];
        std::printf("%-22s %s\n", "drawn window V=129280", win_ok ? "5/5 ok" : "FAIL");
        if (!win_ok) ++failures;
    }
}

}  // namespace dspark_parity_detail
