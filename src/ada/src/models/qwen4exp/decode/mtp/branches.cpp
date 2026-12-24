#include "common.hpp"

namespace xolotl::core {

using namespace mtp_detail;

// The attention projections' weights (fc_embedding, k, v, o) into L2 by the prefetch stream, from this point of
// `from` on, while the chain's latency-bound kernels run; joined back by end_branches.  The query projection reads its
// own weights right after the hc read, beside the K/V append.
void MtpDrafter::pf_fork(cudaStream_t from) {
    if (!par_) return;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    auto q8_bytes = [&](int64_t rows, int64_t cols) { return (size_t) (rows * (cols / 32) * 34); };
    auto pf = [&](const void* w, size_t bytes) { xolotl::kernels::dense_tc_l2_prefetch(w, bytes, cs3_); };
    cudaEventRecord(ev_pf_, from);
    cudaStreamWaitEvent(cs3_, ev_pf_, 0);
    pf(q8("fc_embedding.weight"), q8_bytes(N, N));
    pf(q8("self_attn.k_proj.weight"), q8_bytes(NKV * HD, N));
    pf(q8("self_attn.v_proj.weight"), q8_bytes(NKV * HD, N));
    pf(q8("self_attn.o_proj.weight"), q8_bytes(N, NH * HD));
    pf_open_ = true;
}

void MtpDrafter::prefetch_end(cudaStream_t cs) {
    if (!pf_open_) return;
    cudaEventRecord(ev_pfj_, cs3_);
    cudaStreamWaitEvent(cs, ev_pfj_, 0);
    pf_open_ = false;
}

// The end of chain step j: its token and probability to the mapped outputs and the next step's token, in one launch
// that also sets the conditional handles this step ends with (the next step's input residual is the hidden input
// already computed beside the head, so the residual is not carried).
bool MtpDrafter::step_end(int j) {
    using namespace xolotl::kernels;
    const CondTail* c = ctail_;
    if (!mtp_step_end(out_ids_, row_ + 1, tok_, m_out_, j, probs_, m_prob_, c ? c->h : nullptr, c ? c->n : 0, row_ + 3,
                      m_prob_, cs_))
        return false;
    ctail_done_ = c != nullptr;
    return true;
}

void MtpDrafter::end_branches() {
    if (fork_open_ || kv_open_) join(cs_);
    kv_open_ = false;
    prefetch_end(cs_);
    fork_open_ = par_ = pre_next_ = have_pre_ = false;
}


}
