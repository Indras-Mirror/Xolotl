#include "common.hpp"

namespace xolotl::core {

using namespace mtp_detail;

void MtpDrafter::kv_restore(int64_t upto) {
    if (dead_) return;
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const xolotl::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    auto restore = [&](int64_t r0, int64_t r1) {
        if (r1 > r0) xolotl::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), r0, r1, st_.n_slots, s, cs_);
    };
    if (n_stores_ > 0) {
        // batch stores: every sequence appends to the one host copy, so it holds the main sequence's cells only where
        // no other sequence wrote since.  The ring keeps the main sequence's blocks it holds (swapped in from its
        // store); only those a later block took the page of, or it never held, come from the host copy
        std::string e;
        if (!use_main(e)) { xolotl::log::error("xolotl mtp", "%s", e.c_str()); return; }
        const int64_t hi = store_hi_[(size_t) cur_], bh = hi > 0 ? (hi - 1) / s.page_size : -1;   // its last block
        restore(b0, std::min(b1, bh - st_.n_slots + 1));
        restore(std::max(b0, bh + 1), b1);
    } else {
        restore(b0, b1);
    }
    cudaStreamSynchronize(cs_);
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (!use_main(err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err, first_needed());
}

bool MtpDrafter::prefill_store(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                               std::string& err, int64_t first_needed) {
    if (!use_store(id, err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err, first_needed);
}

bool MtpDrafter::prefill_cur(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                             std::string& err, int64_t first_needed) {
    if (dead_) { err = kDeadMsg; return false; }
    if (n <= 0 || cell0 + n <= first_needed) return true;
    const int64_t batch = prefill_group();
    const int64_t skip = split_bounce_first_row(first_needed, cell0, n, batch);
    const OnDevice on_device(device_);
    note_cells(cell0 + skip, cell0 + n);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // Every group's token / step / position records are uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end.
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell + rope_off();
        }
        if (cudaMemcpyAsync(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        int64_t blk0 = -1;   // the first row of the block in `relay_` (rows on another GPU come over in blocks)
        for (int64_t c = skip; c < n; c += batch) {
            const int T = (int) std::min<int64_t>(batch, n - c);
            const float* rows = R_rows + (size_t) c * HCN;
            if (relay_ != nullptr && R_rows != own_R_ && R_rows != relay_) {
                if (blk0 < 0 || c + T > blk0 + kRelayRows) {
                    blk0 = c;
                    const int64_t nb = std::min<int64_t>(kRelayRows, n - c);
                    if (const cudaError_t re = cudaMemcpyAsync(relay_, R_rows + (size_t) c * HCN, (size_t) nb * HCN * sizeof(float),
                                                               cudaMemcpyDefault, cs_); re != cudaSuccess) {   // (or pinned host rows)
                        err = std::string("mtp prefill: relaying the rows failed: ") + cudaGetErrorString(re);
                        return false;
                    }
                }
                rows = relay_ + (size_t) (c - blk0) * HCN;
            }
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(Rin_, rows, (size_t) T * HCN * sizeof(float), cudaMemcpyDefault,   // (or pinned host rows)
                                cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    ms_prefill += ms_since(t0);
    return true;
}


}
