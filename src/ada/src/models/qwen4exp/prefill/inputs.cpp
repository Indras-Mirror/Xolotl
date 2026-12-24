#include "run.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/kernels/qsa.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <chrono>
#include <future>

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::Chunk::inputs() {
    if (first_stage && !owner.df_taps_ring_.empty())
        owner.df_taps_ = owner.df_taps_ring_[owner.df_tap_slot_];
    // ---- the QSA step records of every position in the chunk, first on the stream: this copy comes from pageable memory,
    // so it reaches the copy engine only when the stream does, and the expert stream's copies (started right after the
    // inputs) would be ahead of it there - the layer would wait for a whole layer of experts before its first kernel
    // ---- the QSA step records of every position in the chunk
    for (int64_t t = 0; t < T; ++t) xolotl::kernels::qsa_step_fill(m.steps_host.data() + t * xolotl::kernels::kStepCount, p0 + t, s);
    cudaMemcpyAsync(m.steps_dev, m.steps_host.data(), (size_t) T * xolotl::kernels::kStepCount * 4,
                    cudaMemcpyHostToDevice, m.cs);
    // a chunk whose PLE gather is done (read ahead during the previous chunk) lands its rows here too, ahead of the expert
    // stream's copies: queued after them on the one H2D engine, the rows' upload would wait for all the experts they
    // started (the first chunk's gather is still running: its rows land before layer 1)
    if (ple_on && ple_pending && ple_next.valid() && ple_next.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
        !ple_land(true))
        return false;
    // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
    // previous stage handed on
    if (owner.hand_in_ != nullptr) {
        if (cudaMemcpyAsync(m.R, owner.hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
            cudaSuccess) {
            err = "prefill: the layer split's hand-off upload failed";
            return false;
        }
    }
    // the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
    // same bits); a chunk with picture rows, or a token outside the table, takes the mixed per-run path
    bool can_batch_text = first_stage && m.tok_dev != nullptr;
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (can_batch_text && nemb == nullptr &&
        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        can_batch_text = false;
    bool batched = can_batch_text;
    for (int64_t t = 0; batched && t < T; ++t) {
        const int64_t tok = tokens[c0 + t];
        if ((owner.embd_rows && owner.embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
        else m.tok_host[(size_t) t] = (int32_t) tok;
    }
    const auto gather_text_run = [&](int64_t t, int64_t k) -> bool {
        if (cudaMemcpyAsync(m.tok_dev + t, m.tok_host.data() + t, (size_t) k * sizeof(int32_t), cudaMemcpyHostToDevice,
                            m.cs) != cudaSuccess) {
            err = "prefill: the token id upload failed";
            return false;
        }
        if (nemb) {
            nemb->gather_dev(m.tok_dev + t, k, m.emb + t * N, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            xolotl::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev + t, (int) k, wemb->ne0,
                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb + t * N, m.cs);
        }
        return true;
    };
    if (batched) {
        if (!gather_text_run(0, T)) return false;
    }
    for (int64_t t = 0; first_stage && !batched && t < T;) {
        const float* row = owner.embd_rows ? owner.embd_rows[p0 + t] : nullptr;
        if (row) {
            int64_t k = 1;
            while (t + k < T && owner.embd_rows[p0 + t + k] == row + (size_t) k * (size_t) N) ++k;
            if (cudaMemcpyAsync(m.emb + t * N, row, (size_t) k * (size_t) N * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                err = "prefill: the image embedding upload failed";
                return false;
            }
            t += k;
        } else {
            int64_t k = 0;
            if (can_batch_text) {
                while (t + k < T) {
                    if (owner.embd_rows && owner.embd_rows[p0 + t + k]) break;
                    const int64_t tok = tokens[c0 + t + k];
                    if (tok < 0 || (wemb && tok >= wemb->ne1)) break;
                    m.tok_host[(size_t) (t + k)] = (int32_t) tok;
                    ++k;
                }
            }
            if (k >= 2) {
                if (!gather_text_run(t, k)) return false;
                t += k;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
    }
    if (first_stage) gr_broadcast(m.emb, m.Rb, T, m.cs);
    else r_narrow(m.Rb, T * D, m.cs);   // the rows handed on, or left by the run before (FP32): BF16 inside the chunk
    // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
    // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
    // layer 1 on, and gathering them here first would leave the GPU idle for the whole read
    if (ple_on && !ple_next.valid())
        ple_next = std::async(std::launch::async, [&run = run, c0 = c0, b = ple_buf] {
            return run.ple_gather(c0, b, run.ple_next_err);
        });
    for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
    for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    return true;
}

}  // namespace xolotl::prefill
