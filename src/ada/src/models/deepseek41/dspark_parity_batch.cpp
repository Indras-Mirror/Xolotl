// src/models/deepseek41/dspark_parity_batch.cpp - the DSpark parity program's batched-kernel checks.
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

void dspark_parity_batch(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, const dstest::Dev<uint8_t>& dg, const dstest::Dev<uint8_t>& du, const dstest::Dev<uint8_t>& dd, cudaStream_t qs, int kV, const dstest::Dev<uint16_t>& dw2, const dstest::Dev<float>& dcw) {
    constexpr int kS = kDsparkMaxBatchSlots;
    constexpr int kMetaStride = 4 * kT + kT * kT + 2;

    // 1. dspark_block_inputs_batch vs kS x dspark_block_inputs
    {
        std::vector<int32_t> hmeta((size_t) kS * kMetaStride);
        std::vector<float> hemb((size_t) kS * kIn), hmask((size_t) 4 * (kT - 1) * kIn);
        for (float& v : hemb) v = nd(rng);
        for (float& v : hmask) v = nd(rng);
        for (int s = 0; s < kS; ++s) {
            int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
            const int pos0 = 100 + s * 37;
            for (int t = 0; t < kT; ++t) {
                m[t] = pos0 + t;
                m[kT + t] = pos0 - (s * 7);
                m[2 * kT + t] = s * 7;
                m[3 * kT + t] = kT;
                for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
            }
            m[4 * kT + kT * kT] = 1 + (s % kT);
            m[4 * kT + kT * kT + 1] = (s + 1) * 13;
        }
        Dev<int32_t> dmeta_in(hmeta), dmeta_b((size_t) kS * kMetaStride), dpos_b((size_t) kS * kT),
            dsel_b((size_t) kS * kT * kT), dlive_b(kS), dtok_b((size_t) kS * (kT + 1));
        Dev<float> demb(hemb), dmask(hmask), dx_b((size_t) kS * kT * 4 * kIn), dcur_b((size_t) kS * kT * kIn);
        dspark_block_inputs_batch(dmeta_in.p, kMetaStride, kS, demb.p, dmask.p, kIn, kT, dmeta_b.p, dpos_b.p,
                                  dsel_b.p, dlive_b.p, dtok_b.p, dx_b.p, dcur_b.p, qs);
        Dev<int32_t> dmeta_ref((size_t) kS * kMetaStride);
        Dev<float> dx_ref((size_t) kS * kT * 4 * kIn), dcur_ref((size_t) kS * kT * kIn);
        for (int s = 0; s < kS; ++s) {
            dspark_block_inputs(dmeta_in.p + (size_t) s * kMetaStride, kMetaStride, demb.p + (size_t) s * kIn,
                                dmask.p, kIn, kT, dmeta_ref.p + (size_t) s * kMetaStride,
                                dx_ref.p + (size_t) s * kT * 4 * kIn, dcur_ref.p + (size_t) s * kT * kIn, qs);
        }
        check(cudaStreamSynchronize(qs), "batch block inputs");
        const auto got_meta = dmeta_b.down(), ref_meta = dmeta_ref.down();
        const auto got_pos = dpos_b.down(), got_sel = dsel_b.down(), got_live = dlive_b.down(),
                   got_tok = dtok_b.down();
        const auto got_x = dx_b.down(), ref_x = dx_ref.down(), got_cur = dcur_b.down(), ref_cur = dcur_ref.down();
        bool ok = got_meta == ref_meta && got_x == ref_x && got_cur == ref_cur;
        for (int s = 0; s < kS && ok; ++s) {
            const int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
            for (int t = 0; t < kT; ++t) ok = ok && got_pos[(size_t) s * kT + t] == m[t];
            for (int j = 0; j < kT * kT; ++j) ok = ok && got_sel[(size_t) s * kT * kT + j] == m[4 * kT + j];
            ok = ok && got_live[(size_t) s] == m[4 * kT + kT * kT];
            ok = ok && got_tok[(size_t) s * (kT + 1)] == m[4 * kT + kT * kT + 1];
        }
        std::printf("%-22s %s\n", "batch block inputs", ok ? "bitwise" : "FAIL");
        if (!ok) ++failures;

        // 2. dspark_compact_rows (S=8, 5 -> 3 rows/slot)
        constexpr int kDstRows = 3;
        Dev<float> dcomp((size_t) kS * kDstRows * kIn);
        dspark_compact_rows(dcur_b.p, kS, kT, kDstRows, kIn, dcomp.p, qs);
        check(cudaStreamSynchronize(qs), "compact rows");
        const auto comp = dcomp.down();
        bool cok = true;
        for (int s = 0; s < kS && cok; ++s)
            for (int t = 0; t < kDstRows && cok; ++t)
                cok = std::memcmp(comp.data() + ((size_t) s * kDstRows + t) * kIn,
                                  got_cur.data() + ((size_t) s * kT + t) * kIn, (size_t) kIn * sizeof(float)) == 0;
        std::printf("%-22s %s\n", "batch compact rows", cok ? "bitwise" : "FAIL");
        if (!cok) ++failures;
    }

    // 3. dspark_moe_gate_up & dspark_moe_down with per-slot live_stride
    {
        constexpr int kMS = 4;
        const std::vector<int32_t> live_per_slot = {1, 3, 5, 2};
        std::vector<float> bx((size_t) kMS * kT * kIn);
        for (float& v : bx) v = nd(rng);
        std::vector<int32_t> bids((size_t) kMS * kT * kK);
        for (int32_t& id : bids) id = (int32_t) (rng() % kE);
        Dev<float> dbx(bx), bdout((size_t) kMS * kT * kK * kOut), sdout((size_t) kMS * kT * kK * kOut);
        Dev<int32_t> dbid(bids), dlive_s(live_per_slot);
        Dev<uint8_t> dbxq(xolotl::kernels::native_q8_1_bytes(kIn, kMS * kT)),
            bdhq(xolotl::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1)),
            sdhq(xolotl::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1));
        xolotl::kernels::native_quantize_q8_1(dbx.p, dbxq.p, kIn, kMS * kT, qs);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p, dbid.p, kMS * kT, kK, 10.f, dlive_s.p, bdhq.p, qs, kT);
        dspark_moe_down(dd.p, kFF, kOut, bdhq.p, dbid.p, kMS * kT, kK, dlive_s.p, bdout.p, qs, kT);
        const size_t xq_slot = xolotl::kernels::native_q8_1_bytes(kIn, kT);
        const size_t hq_slot = xolotl::kernels::native_q8_1_bytes(kT * kK * kFF, 1);
        for (int s = 0; s < kMS; ++s) {
            dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p + (size_t) s * xq_slot, dbid.p + (size_t) s * kT * kK,
                               kT, kK, 10.f, dlive_s.p + s, sdhq.p + (size_t) s * hq_slot, qs);
            dspark_moe_down(dd.p, kFF, kOut, sdhq.p + (size_t) s * hq_slot, dbid.p + (size_t) s * kT * kK, kT, kK,
                            dlive_s.p + s, sdout.p + (size_t) s * kT * kK * kOut, qs);
        }
        check(cudaStreamSynchronize(qs), "batch moe live");
        const auto bo = bdout.down(), so = sdout.down();
        const bool mok = bo == so;
        std::printf("%-22s %s\n", "batch moe live_stride", mok ? "bitwise" : "FAIL");
        if (!mok) ++failures;
    }

    // 4. Batched Markov gather + bias + conf + argmax vs solo, plus CUDA graph capture & microbench
    {
        constexpr int kSteps = 3;
        std::vector<float> blogits((size_t) kS * kSteps * kV);
        for (float& v : blogits) v = nd(rng);
        // Plant exact ties across blocks on slot 3, step 1
        for (int idx : {17, 256 + 17, 4096 + 5, 65536 + 9, kV - 1})
            blogits[((size_t) 3 * kSteps + 1) * kV + idx] = 100.0f;
        std::vector<float> bhcout((size_t) kS * kT * kIn);
        for (float& v : bhcout) v = nd(rng);
        std::vector<int32_t> btok((size_t) kS * (kT + 1), 0);
        for (int s = 0; s < kS; ++s) btok[(size_t) s * (kT + 1)] = s % 8;

        Dev<float> dblog(blogits), dbhc(bhcout), dbw1p((size_t) kSteps * kS * 256), dbcol((size_t) kS * kV),
            dbconf((size_t) kS * kT);
        Dev<int32_t> dbtok(btok);
        Dev<uint8_t> dam_ws_b(dspark_argmax_batch_workspace_bytes(kS));
        check(cudaMemset(dam_ws_b.p, 0, dam_ws_b.n), "am_ws_b zero");

        // Capture batched Markov head steps into a ThreadLocal CUDA graph and run it (dw2 has kV rows of bf16[256])
        cudaGraph_t mg = nullptr;
        cudaGraphExec_t mge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "markov batch capture begin");
        for (int i = 0; i < kSteps; ++i) {
            float* wi = dbw1p.p + (size_t) i * kS * 256;
            dspark_markov_gather_batch(dw2.p, dbtok.p, kT + 1, i, kS, wi, qs);
            dspark_conf_batch(dcw.p, dbhc.p, kT, i, wi, kIn, kS, kT, dbconf.p, qs);
            dspark_markov_bias_batch(dw2.p, wi, dblog.p, kV, kS, kSteps, i, dbcol.p, qs);
            dspark_argmax_batch(dbcol.p, kV, kS, dbtok.p, kT + 1, i + 1, dam_ws_b.p, qs);
        }
        check(cudaStreamEndCapture(qs, &mg), "markov batch capture end");
        check(cudaGraphInstantiateWithFlags(&mge, mg, 0), "markov batch instantiate");
        cudaGraphDestroy(mg);
        check(cudaGraphLaunch(mge, qs), "markov batch launch");
        check(cudaStreamSynchronize(qs), "markov batch sync");
        cudaGraphExecDestroy(mge);

        // Solo reference over each slot and step
        Dev<float> sw1p(256), scol(kV), sconf(1);
        Dev<int32_t> stok(kT + 1);
        Dev<uint8_t> sam_ws(argmax_workspace_bytes());
        check(cudaMemset(sam_ws.p, 0, sam_ws.n), "sam_ws zero");
        const auto got_tok = dbtok.down();
        const auto got_w1p_all = dbw1p.down();
        const auto got_conf = dbconf.down(), got_col_last = dbcol.down();
        bool ok = true;
        for (int s = 0; s < kS && ok; ++s) {
            std::vector<int32_t> init_tok(kT + 1, 0);
            init_tok[0] = btok[(size_t) s * (kT + 1)];
            check(xolotl::core::device_copy(stok.p, init_tok.data(), (kT + 1) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice),
                  "solo tok h2d");
            for (int i = 0; i < kSteps; ++i) {
                dspark_markov_gather(dw2.p, stok.p + i, sw1p.p, qs);
                dspark_conf(dcw.p, dbhc.p + ((size_t) s * kT + i) * kIn, sw1p.p, kIn, sconf.p, qs);
                dspark_markov_bias(dw2.p, sw1p.p, dblog.p + ((size_t) s * kSteps + i) * kV, kV, scol.p, qs);
                argmax_index(scol.p, kV, stok.p + i + 1, sam_ws.p, qs);
                check(cudaStreamSynchronize(qs), "solo markov step");
                const auto ref_w1p = sw1p.down();
                ok = ok && std::memcmp(ref_w1p.data(), got_w1p_all.data() + ((size_t) i * kS + s) * 256,
                                       256 * sizeof(float)) == 0;
                const float ref_c = sconf.down()[0];
                ok = ok && std::memcmp(&ref_c, &got_conf[(size_t) s * kT + i], sizeof(float)) == 0;
                if (i == kSteps - 1) {
                    const auto ref_col = scol.down();
                    ok = ok && std::memcmp(ref_col.data(), got_col_last.data() + (size_t) s * kV,
                                           (size_t) kV * sizeof(float)) == 0;
                }
            }
            const auto ref_tok = stok.down();
            for (int i = 0; i <= kSteps; ++i)
                ok = ok && ref_tok[(size_t) i] == got_tok[(size_t) s * (kT + 1) + i];
        }
        std::printf("%-22s %s\n", "batch markov+argmax", ok ? "bitwise" : "FAIL");
        if (!ok) ++failures;

        // 5. dspark_sample_batch (mixed greedy + stochastic slots, graph-captured) vs solo dspark_sample_row
        {
            constexpr int kSS = 4;
            std::vector<DsparkDrawMeta> smeta(kSS);
            smeta[0] = {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f};
            smeta[1] = {200, 0ull, 1, 1, 0.0f, 1.0f, 0.0f};   // greedy slot in mixed batch
            smeta[2] = {300, 999ull, 32, 2, 1.1f, 0.85f, 0.02f};
            smeta[3] = {400, 777ull, 16, 1, 0.8f, 1.0f, 0.0f};
            Dev<DsparkDrawMeta> dsmeta_b(smeta);
            Dev<int32_t> dbtok_s((size_t) kSS * (kT + 1)), dbqids((size_t) kSS * kSteps * kDsparkQMax);
            Dev<float> dbqp((size_t) kSS * kSteps * kDsparkQMax);
            Dev<uint8_t> dsws_b((size_t) kSS * dspark_sample_workspace_bytes());
            cudaGraph_t bsg = nullptr;
            cudaGraphExec_t bsge = nullptr;
            check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "sample batch capture begin");
            dspark_sample_batch(dbcol.p, kV, dsmeta_b.p, 1, kSS, dbtok_s.p, kT + 1, kSteps, dbqids.p, dbqp.p,
                                dsws_b.p, qs);
            check(cudaStreamEndCapture(qs, &bsg), "sample batch capture end");
            check(cudaGraphInstantiateWithFlags(&bsge, bsg, 0), "sample batch instantiate");
            cudaGraphDestroy(bsg);
            check(cudaGraphLaunch(bsge, qs), "sample batch launch");
            check(cudaStreamSynchronize(qs), "sample batch sync");
            cudaGraphExecDestroy(bsge);
            const auto btok_s = dbtok_s.down(), bqids = dbqids.down();
            const auto bqp = dbqp.down();

            Dev<int32_t> spick(1), sqids(kDsparkQMax);
            Dev<float> sqp(kDsparkQMax);
            Dev<DsparkDrawMeta> sm1(1);
            bool sok = true;
            for (int s = 0; s < kSS && sok; ++s) {
                check(xolotl::core::device_copy(sm1.p, &smeta[(size_t) s], sizeof(DsparkDrawMeta),
                                                cudaMemcpyHostToDevice),
                      "sm1 h2d");
                dspark_sample_row(dbcol.p + (size_t) s * kV, kV, sm1.p, 1, spick.p, sqids.p, sqp.p, dsws_b.p, qs);
                check(cudaStreamSynchronize(qs), "solo sample");
                const size_t qoff = ((size_t) s * kSteps + 1) * kDsparkQMax;
                sok = sok && spick.down()[0] == btok_s[(size_t) s * (kT + 1) + 2];
                const auto rids = sqids.down();
                const auto rp = sqp.down();
                sok = sok && std::memcmp(rids.data(), bqids.data() + qoff, kDsparkQMax * sizeof(int32_t)) == 0;
                sok = sok && std::memcmp(rp.data(), bqp.data() + qoff, kDsparkQMax * sizeof(float)) == 0;
            }
            std::printf("%-22s %s\n", "batch sample mixed", sok ? "bitwise" : "FAIL");
            if (!sok) ++failures;
        }

        // 6. Microbench: serial 8 x markov_bias vs 1 x markov_bias_batch (S=8)
        {
            constexpr int kMReps = 20;
            for (int r = 0; r < 3; ++r)
                dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
            cudaEventRecord(e0, qs);
            for (int r = 0; r < kMReps; ++r)
                for (int s = 0; s < kS; ++s)
                    dspark_markov_bias(dw2.p, dbw1p.p + (size_t) s * 256, dblog.p + (size_t) s * kSteps * kV, kV,
                                       dbcol.p + (size_t) s * kV, qs);
            cudaEventRecord(e1, qs);
            cudaEventSynchronize(e1);
            float ms_serial = 0.0f;
            cudaEventElapsedTime(&ms_serial, e0, e1);
            cudaEventRecord(e0, qs);
            for (int r = 0; r < kMReps; ++r)
                dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
            cudaEventRecord(e1, qs);
            cudaEventSynchronize(e1);
            float ms_batch = 0.0f;
            cudaEventElapsedTime(&ms_batch, e0, e1);
            std::printf("bench: markov_bias x%d serial %.1f us vs batch %.1f us (%.2fx)\n", kS,
                        1000.0 * ms_serial / kMReps, 1000.0 * ms_batch / kMReps,
                        ms_batch > 0.0f ? ms_serial / ms_batch : 0.0f);
        }
    }
}

}  // namespace dspark_parity_detail
