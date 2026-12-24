#include "run.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/kernels/ngram.hpp"
#include "xolotl/models/qwen4exp/kernels/ple.hpp"
#include "xolotl/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <exception>
#include <string>
#include <vector>
#include <future>

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::ple_gather(int64_t c0, int buf, std::string& e) {
    const int64_t T = chunk_len(c0);
    auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
    // tokens [a, b): their rows' ids, then the rows.  A long chunk's share runs on several threads: the first chunk's
    // gather runs beside layer 0 alone, and one thread's random reads of the table outlast that layer several times
    auto part = [&](int64_t a, int64_t b, std::string& pe) {
        int32_t pv[2] = {at(c0 + a), at(c0 + a + 1)};
        uint32_t* const ids = m.ple_rows[buf].data();
        for (int64_t t = a; t < b; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            xolotl::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts, ids + t * xolotl::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_rows(ids + a * xolotl::kernels::PLE_N_HEADS, (size_t) (b - a),
                                         m.ple_emb_host[buf] + a * N, pe);
    };
    constexpr int64_t kPerThread = 2048;
    const int nt = (int) std::clamp<int64_t>(T / kPerThread, 1, 8);
    if (nt == 1) return part(0, T, e);
    std::vector<std::string> errs((size_t) nt);
    std::vector<std::future<bool>> fut;
    for (int w = 1; w < nt; ++w)
        fut.push_back(std::async(std::launch::async, part, T * w / nt, T * (w + 1) / nt, std::ref(errs[(size_t) w])));
    bool ok = part(0, T / nt, errs[0]);
    for (std::future<bool>& f : fut) ok = f.get() && ok;
    if (!ok)
        for (const std::string& x : errs)
            if (!x.empty()) { e = x; break; }
    return ok;
}

// the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
bool Prefill::Run::Chunk::ple_land(bool side) {
    if (!ple_pending) return true;
    ple_pending = false;
    const auto tp = Clock::now();
    if (!ple_next.get()) {
        err = ple_next_err;
        return false;
    }
    // (a pinned buffer only: a pageable copy stages through the host)
    side = side && m.ple_go != nullptr && m.ple_pageable[ple_buf].empty();
    cudaStream_t const up = side ? m.copy : m.cs;
    const size_t bytes = (size_t) T * N * sizeof(float);
    const auto check = [&](cudaError_t status, const char* step) {
        if (status == cudaSuccess) return true;
        err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(status) +
              " (" + step + ", chunk at " + std::to_string(c0) + ", " + std::to_string(bytes) + " bytes)";
        return false;
    };
    if (side && (!check(cudaEventRecord(m.ple_go, m.cs), "record start") ||
                 !check(cudaStreamWaitEvent(m.copy, m.ple_go), "wait for start"))) return false;
    if (!check(cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], bytes, cudaMemcpyHostToDevice, up), "copy") ||
        !check(cudaEventRecord(m.ple_copied[ple_buf], up), "record completion")) return false;
    if (c0 + T < n) {
        // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
        if (!check(cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]), "wait for previous buffer")) return false;
        ple_next = std::async(std::launch::async, [&run = run, c1 = c0 + T, b = ple_buf ^ 1] {
            return run.ple_gather(c1, b, run.ple_next_err);
        });
    }
    if (side) ple_wait = m.ple_copied[ple_buf];
    ple_buf ^= 1;
    if (m.warm.pending && m.warm.run_pos0 == pos0) {
        m.warm.pending = false;
        if (m.warm.fut.valid()) {
            m.warm.stop.store(true, std::memory_order_release);
            m.warm.fut.wait();
        }
        m.warm.stop.store(false, std::memory_order_relaxed);
        const auto consts = m.ss->ple.consts;
        auto* const table = m.ss->ple.table;
        if (table != nullptr) {
            m.warm.fut = std::async(std::launch::async, [&m = m, consts, table] {
                try {
                    constexpr size_t kSlice = 2048;   // tokens per request, so the reader is shared with the chunk reads
                    const std::vector<int64_t>& w = m.warm.tok;
                    std::vector<uint32_t> rows;
                    std::string e;
                    for (size_t a = 2; a < w.size(); a += kSlice) {
                        if (m.warm.stop.load(std::memory_order_acquire)) return;
                        const size_t b = std::min(a + kSlice, w.size());
                        rows.resize((b - a) * xolotl::kernels::PLE_N_HEADS);
                        for (size_t i = a; i < b; ++i) {
                            const int32_t tok = (int32_t) w[i];
                            const int32_t pv[2] = {(int32_t) w[i - 2], (int32_t) w[i - 1]};
                            xolotl::kernels::ngram_rows(&tok, pv, 1, consts,
                                                        rows.data() + (i - a) * xolotl::kernels::PLE_N_HEADS);
                        }
                        if (!table->warm_rows(rows.data(), b - a, e)) return;
                    }
                } catch (const std::exception&) {}   // only a warm-up: the later read fetches what is missing
            });
        }
    }
    owner.stats_.ms_ple += ms_since(tp);
    return true;
}

bool Prefill::Run::Chunk::ple_layer(int64_t l) {
    if (l != 1 || !ple_on) return true;
    // the PLE block works on the FP32 rows
    r_widen(m.Rb, T * D, m.cs);
    const bool ok = ple_rows();
    r_narrow(m.Rb, T * D, m.cs);
    return ok;
}

bool Prefill::Run::Chunk::ple_rows() {
    if (ple_batch) {
        // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
        // projections as GEMMs (a token at a time they re-read the whole BF16 key per token), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
        const auto tp = Clock::now();
        const xolotl::kernels::PleWeights& pw = ss.ple.w;
        const int64_t HD = xolotl::kernels::ple_hc_dim();
        const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * 2 + 4096;
        const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
        for (int64_t s0 = 0; s0 < T; s0 += SB) {
            const int64_t nb = std::min(SB, T - s0);
            uint8_t* q = m.region;
            auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
            float* key = carve_f((size_t) nb * HD);
            float* qn = carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
            const float* emb = m.ple_emb + s0 * N;
            if (pw.key_bf16 != nullptr) {
                to_bf16(emb, e16, nb * N, m.cs);
                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
            } else {
                to_f16(emb, e16, nb * N, m.cs);
                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                to_bf16(emb, e16, nb * N, m.cs);
            }
            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
            try {
                xolotl::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gate, (int) nb, m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
        }
        owner.stats_.ms_ple += ms_since(tp);
    } else {
        const auto tp = Clock::now();
        for (int64_t t = 0; t < T; ++t) {
            xolotl::kernels::PleOut po;
            po.normalized = m.ple_norm;
            po.result = m.R + t * D;
            try {
                xolotl::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                           ss.ple.scratch, m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
            xolotl::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
        }
        owner.stats_.ms_ple += ms_since(tp);
    }
    return true;
}

}  // namespace xolotl::prefill
