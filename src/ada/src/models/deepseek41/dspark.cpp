// src/models/deepseek41/dspark.cpp - the DsparkDrafter members (injection, staging, drafting) and the kept-experts helper.
#include "models/deepseek41/dspark_internal.hpp"

namespace xolotl::models::deepseek41 {



DsparkDrafter::DsparkDrafter(std::unique_ptr<Impl> i) : p_(std::move(i)) {}

DsparkDrafter::~DsparkDrafter() {
    const Impl& d = *p_;
    if (d.blocks == 0) return;
    xolotl::log::info("xolotl deepseek41", "drafter: %lld blocks, %.2f ms each (stages %.2f, head %.2f)", (long long) d.blocks,
                      (d.ms_body + d.ms_head) / (double) d.blocks, d.ms_body / (double) d.blocks, d.ms_head / (double) d.blocks);
}

std::vector<std::vector<int>> dspark_kept_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked, int stages, int experts,
                                                  int keep) {
    std::vector<std::vector<int>> out((size_t) stages);
    std::vector<uint8_t> taken((size_t) stages * (size_t) experts, 0);
    const auto take = [&](int s, int e) {
        if (s < 0 || s >= stages || e < 0 || e >= experts || (int) out[(size_t) s].size() >= keep) return;
        uint8_t& t = taken[(size_t) s * (size_t) experts + (size_t) e];
        if (t) return;
        t = 1;
        out[(size_t) s].push_back(e);
    };
    for (const auto& [s, e] : ranked) take(s, e);
    for (int s = 0; s < stages; ++s) {
        for (int e = 0; e < experts; ++e) take(s, e);
        std::sort(out[(size_t) s].begin(), out[(size_t) s].end());
    }
    return out;
}

std::unique_ptr<DsparkDrafter> DsparkDrafter::create(const DsModel& main, int device, const std::string& ranking, int keep,
                                                     int windows, std::string& err) {
    core::OnDevice g(device);
    auto i = std::make_unique<Impl>(main);
    i->device = device;
    const int n_win = std::max(windows, 1);
    i->ring_pos.resize((size_t) n_win);
    i->batch_cap = std::clamp(n_win, 1, kDsparkMaxBatchSlots);
    i->mws_rows = std::min(i->batch_cap * kT, 20);
    try {
        if (!i->load(main.pack().dspark, ranking, keep, err)) return nullptr;
    } catch (const std::exception& e) {
        err = std::string("dspark: ") + e.what();
        return nullptr;
    }
    return std::unique_ptr<DsparkDrafter>(new DsparkDrafter(std::move(i)));
}

int DsparkDrafter::feature_floats() const { return kN * (int) p_->target_layers.size(); }

void DsparkDrafter::attach_vhead_proxy(bool allow_owned) {
    Impl& d = *p_;
    core::OnDevice g(d.device);
    const size_t wsb = kernels::q6k_vhead_scratch_bytes();
    if (d.head_on_main) {
        if (!d.main.vhead_proxy() || d.vhead_ws) return;
        if (cudaMalloc(&d.vhead_ws, wsb) != cudaSuccess || cudaMemset(d.vhead_ws, 0, wsb) != cudaSuccess) {
            if (d.vhead_ws) {
                cudaFree(d.vhead_ws);
                d.vhead_ws = nullptr;
            }
            cudaGetLastError();
        }
        return;
    }
    if (!allow_owned || d.owned_vproxy || !d.head.p || d.head.type != 14) return;
    const int V = d.main.geo().n_vocab;
    if (!kernels::q6k_vhead_supported(kN, V, 1)) return;
    const size_t pb = kernels::q6k_vproxy_bytes(kN, (int64_t) V);
    if (cudaMalloc(&d.owned_vproxy, pb) != cudaSuccess || cudaMalloc(&d.vhead_ws, wsb) != cudaSuccess ||
        cudaMemset(d.vhead_ws, 0, wsb) != cudaSuccess) {
        if (d.vhead_ws) {
            cudaFree(d.vhead_ws);
            d.vhead_ws = nullptr;
        }
        if (d.owned_vproxy) {
            cudaFree(d.owned_vproxy);
            d.owned_vproxy = nullptr;
        }
        cudaGetLastError();
        return;
    }
    kernels::q6k_vproxy_pack(d.head.p, kN, V, d.owned_vproxy, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d.vhead_ws);
        cudaFree(d.owned_vproxy);
        d.vhead_ws = nullptr;
        d.owned_vproxy = nullptr;
        cudaGetLastError();
        return;
    }
    xolotl::log::info("xolotl deepseek41", "dspark q6k_vhead proxy: %.0f MiB on GPU %d",
                      (double) pb / (1024.0 * 1024.0), d.device);
}

int DsparkDrafter::feature_slot(int il) const {
    for (size_t k = 0; k < p_->target_layers.size(); ++k)
        if (p_->target_layers[k] == il) return (int) k;
    return -1;
}
int DsparkDrafter::device() const { return p_->device; }
uint64_t DsparkDrafter::device_bytes() const { return p_->bytes_taken; }
const std::string& DsparkDrafter::kept() const { return p_->kept_note; }

int DsparkDrafter::open_window() { return p_->opened < (int) p_->ring_pos.size() ? p_->opened++ : -1; }

void DsparkDrafter::forget_from(int w, int64_t pos) {
    for (int64_t& rp : p_->ring_pos[(size_t) w])
        if (rp >= pos) rp = -1;
}

void DsparkDrafter::reset(int w) { std::fill(p_->ring_pos[(size_t) w].begin(), p_->ring_pos[(size_t) w].end(), -1); }

bool DsparkDrafter::inject(int w, int64_t pos0, int n_rows, const float* features, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    try {
        const size_t ff = (size_t) feature_floats();
        for (int r = 0; r < n_rows; r += kInjectRows) {
            const int n = std::min(kInjectRows, n_rows - r);
            core::window_sync::host_sync(d.st);   // the staging is reused
            std::memcpy(d.h_feat, features + (size_t) r * ff, (size_t) n * ff * 4);
            for (int j = 0; j < n; ++j) {
                const int64_t p = pos0 + r + j;
                d.h_pos[j] = (int32_t) p;
                ring_pos[(size_t) (p % kWindowSlots)] = p;
            }
            d.inject_staged(w, n);
        }
    } catch (const std::exception& e) {
        err = std::string("dspark inject: ") + e.what();
        return false;
    }
    return true;
}

bool DsparkDrafter::inject_device(int w, int64_t pos0, int n_rows, const float* dev_features, void* ready_stream,
                                  std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (w < 0 || (size_t) w >= d.ring_pos.size()) {
        err = "dspark inject_device: window out of range";
        return false;
    }
    if (n_rows < 1) return true;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    if (ready_stream) {
        if (cudaEventRecord(d.ev_inject, (cudaStream_t) ready_stream) != cudaSuccess ||
            cudaStreamWaitEvent(d.st, d.ev_inject, 0) != cudaSuccess) {
            err = "dspark inject_device: cannot order stream dependency";
            return false;
        }
    }
    uint16_t* const rings[kStages] = {d.ring_of(w, 0), d.ring_of(w, 1), d.ring_of(w, 2)};
    const size_t ff = (size_t) feature_floats();
    try {
        for (int r = 0; r < n_rows; r += kInjectRows) {
            const int n = std::min(kInjectRows, n_rows - r);
            dspark_fill_positions(d.dpos1, pos0 + r, n, d.st);
            d.project(dev_features + (size_t) r * ff, d.dpos1, n, rings, kWindowSlots, d.st);
            for (int j = 0; j < n; ++j) {
                const int64_t p = pos0 + r + j;
                ring_pos[(size_t) (p % kWindowSlots)] = p;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("dspark inject_device: ") + e.what();
        return false;
    }
    if (cudaEventRecord(d.ev_staged, d.st) != cudaSuccess) {
        err = "dspark inject_device: cannot record completion event";
        return false;
    }
    d.staging_used = true;
    return true;
}

bool DsparkDrafter::stage(int w, int64_t pos0, int n_rows, const float* features, void* ready, std::string& err) {
    Impl& d = *p_;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev != d.device || n_rows < 1 || n_rows > kInjectRows) return false;
    // the staging reuses the block's scratch: it starts after the drafter stream's last work
    if (cudaEventRecord(d.ev_free, d.st) != cudaSuccess || cudaStreamWaitEvent(d.stage_st, d.ev_free, 0) != cudaSuccess ||
        cudaStreamWaitEvent(d.stage_st, (cudaEvent_t) ready, 0) != cudaSuccess) {
        err = "dspark stage: cannot order the staging";
        return false;
    }
    uint16_t* const rows[kStages] = {d.staged, d.staged + (size_t) kInjectRows * kLatent, d.staged + (size_t) 2 * kInjectRows * kLatent};
    try {
        dspark_fill_positions(d.s_pos, pos0, n_rows, d.stage_st);
        d.project(features, d.s_pos, n_rows, rows, kInjectRows, d.stage_st);
    } catch (const std::exception& e) {
        err = std::string("dspark stage: ") + e.what();
        return false;
    }
    // the drafter stream's later work (the commit, an inject, a block) shares the scratch: it runs after the staging
    if (cudaEventRecord(d.ev_staged, d.stage_st) != cudaSuccess || cudaStreamWaitEvent(d.st, d.ev_staged, 0) != cudaSuccess) {
        err = "dspark stage: cannot order its end";
        return false;
    }
    d.staged_w = w;
    d.staged_pos0 = pos0;
    d.staged_n = n_rows;
    d.staging_used = true;
    return true;
}

bool DsparkDrafter::commit(int w, int64_t pos0, int n_rows, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (d.staged_w != w || d.staged_pos0 != pos0 || n_rows > d.staged_n) return false;
    d.staged_w = -1;
    if (n_rows < 1) return true;
    std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    try {
        dspark_commit_rows(d.staged, kInjectRows, d.ring_of(w, 0), d.ring_of(w, 1), d.ring_of(w, 2), kWindowSlots, pos0,
                           n_rows, d.st);
    } catch (const std::exception& e) {
        err = std::string("dspark commit: ") + e.what();
        return false;
    }
    for (int j = 0; j < n_rows; ++j) ring_pos[(size_t) ((pos0 + j) % kWindowSlots)] = pos0 + j;
    return true;
}

void DsparkDrafter::after_staging(void* stream) {
    if (p_->staging_used) cudaStreamWaitEvent((cudaStream_t) stream, p_->ev_staged, 0);
}

bool DsparkDrafter::draft_begin(int w, int32_t anchor, int64_t pos, int n_out, std::string& err,
                                const DsparkDrawMeta* draw) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (w < 0 || (size_t) w >= d.ring_pos.size()) {
        err = "dspark draft: window out of range";
        return false;
    }
    const std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) w];
    n_out = std::clamp(n_out, 1, kT);
    // An abandoned block may still be reading the mapped host staging on d.st.
    if (d.block_live) {
        const cudaError_t se = cudaStreamSynchronize(d.st);
        d.block_live = false;
        if (se != cudaSuccess) {
            err = std::string("dspark draft: ") + cudaGetErrorString(se);
            return false;
        }
    }
    try {
        // the block's host inputs: the anchor's embedding (the block copies it into the four hyper-connection streams),
        // then the index arrays (the last block, which read them, has ended; an inject before this block may still run)
        if (!d.main.embedding_row(anchor, d.h_emb, err)) return false;
        // the window is the run of positions before `pos` the rings hold
        int64_t start = pos;
        while (start > 0 && pos - start < kDsparkWindow && ring_pos[(size_t) ((start - 1) % kWindowSlots)] == start - 1) --start;
        int32_t* m = d.h_meta;
        for (int t = 0; t < kT; ++t) {
            m[t] = (int32_t) (pos + t);
            m[kT + t] = (int32_t) start;
            m[2 * kT + t] = (int32_t) (pos - start);
            m[3 * kT + t] = kT;
            for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
        }
        m[4 * kT + kT * kT] = n_out;
        m[4 * kT + kT * kT + 1] = anchor;
        const bool stochastic = draw != nullptr && draw->temperature > 0.0f;
        d.bind(w);
        if (stochastic) {
            *d.h_draw_meta = *draw;
            if (cudaMemcpyAsync(d.d_draw_meta, d.h_draw_meta, sizeof(DsparkDrawMeta), cudaMemcpyHostToDevice, d.st) !=
                cudaSuccess) {
                err = "dspark draft: cannot upload draw meta";
                return false;
            }
        }
        cudaEventRecord(d.ev0, d.st);
        if (!d.launch(d.g_body, [&] { d.run_body(); }, err)) return false;
        cudaEventRecord(d.ev_body, d.st);
        cudaGraphExec_t& head_g = stochastic ? d.g_head_draw[n_out] : d.g_head[n_out];
        if (!d.launch(head_g, [&] { d.run_head(n_out, stochastic); }, err)) return false;
        cudaEventRecord(d.ev1, d.st);
        d.block_live = true;
        d.block_drawn = stochastic;
        d.block_pos = pos;
        d.block_anchor = anchor;
        d.n_out = n_out;
    } catch (const std::exception& e) {
        err = std::string("dspark draft: ") + e.what();
        return false;
    }
    return true;
}

bool DsparkDrafter::draft_end(DsparkDraft& out, std::string& err) {
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (!d.block_live) {
        err = "dspark draft: no block was started";
        return false;
    }
    d.block_live = false;
    const cudaError_t e = cudaStreamSynchronize(d.st);
    if (e != cudaSuccess) {
        err = std::string("dspark draft: ") + cudaGetErrorString(e);
        return false;
    }
    float body = 0, all = 0;
    cudaEventElapsedTime(&body, d.ev0, d.ev_body);
    cudaEventElapsedTime(&all, d.ev0, d.ev1);
    ++d.blocks;
    d.ms_body += body;
    d.ms_head += all - body;
    out.n = d.n_out;
    out.drawn = d.block_drawn;
    out.pos = d.block_pos;
    out.anchor = d.block_anchor;
    for (int i = 0; i < d.n_out; ++i) {
        out.token[i] = d.h_out[i];
        out.conf[i] = d.h_conf[i];
        if (d.block_drawn) {
            std::memcpy(out.q_ids[i], d.h_q_ids + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(out.q_p[i], d.h_q_p + (size_t) i * kDsparkQMax, (size_t) kDsparkQMax * sizeof(float));
        }
    }
    return true;
}

bool DsparkDrafter::draft_batch(const DsparkBatchItem* items, int count, DsparkDraft* out, std::string& err) {
    if (count <= 0) return true;
    core::OnDevice g(p_->device);
    Impl& d = *p_;
    if (d.block_live) {
        const cudaError_t se = cudaStreamSynchronize(d.st);
        d.block_live = false;
        if (se != cudaSuccess) {
            err = std::string("dspark draft_batch: ") + cudaGetErrorString(se);
            return false;
        }
    }
    try {
        for (int base = 0; base < count; ) {
            const int S = std::min(d.batch_cap, count - base);
            if (S == 1) {
                const DsparkBatchItem& it = items[base];
                if (!draft_begin(it.window, it.anchor, it.pos, it.n_out, err, it.draw) || !draft_end(out[base], err))
                    return false;
                base += 1;
                continue;
            }
            int max_n = 1;
            bool any_stochastic = false;
            int n_outs[kDsparkMaxBatchSlots] = {};
            for (int s = 0; s < S; ++s) {
                const DsparkBatchItem& it = items[base + s];
                if (it.window < 0 || (size_t) it.window >= d.ring_pos.size()) {
                    err = "dspark draft_batch: window out of range";
                    return false;
                }
                const int no = std::clamp(it.n_out, 1, kT);
                n_outs[s] = no;
                if (no > max_n) max_n = no;
                if (it.draw && it.draw->temperature > 0.0f) any_stochastic = true;
                if (!d.main.embedding_row(it.anchor, d.h_emb_b + (size_t) s * kN, err)) return false;
                const std::vector<int64_t>& ring_pos = d.ring_pos[(size_t) it.window];
                int64_t start = it.pos;
                while (start > 0 && it.pos - start < kDsparkWindow &&
                       ring_pos[(size_t) ((start - 1) % kWindowSlots)] == start - 1)
                    --start;
                int32_t* m = d.h_meta_b + (size_t) s * kMetaUpload;
                for (int t = 0; t < kT; ++t) {
                    m[t] = (int32_t) (it.pos + t);
                    m[kT + t] = (int32_t) start;
                    m[2 * kT + t] = (int32_t) (it.pos - start);
                    m[3 * kT + t] = kT;
                    for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
                }
                m[4 * kT + kT * kT] = no;
                m[4 * kT + kT * kT + 1] = it.anchor;
            }
            if (any_stochastic) {
                for (int s = 0; s < S; ++s) {
                    const DsparkBatchItem& it = items[base + s];
                    if (it.draw && it.draw->temperature > 0.0f) {
                        d.h_draw_b[s] = *it.draw;
                    } else {
                        d.h_draw_b[s] = DsparkDrawMeta{};
                        d.h_draw_b[s].top_k = 1;
                        d.h_draw_b[s].temperature = 0.0f;
                    }
                }
                if (cudaMemcpyAsync(d.d_draw_meta, d.h_draw_b, (size_t) S * sizeof(DsparkDrawMeta),
                                    cudaMemcpyHostToDevice, d.st) != cudaSuccess) {
                    err = "dspark draft_batch: cannot upload draw meta";
                    return false;
                }
            }
            cudaEventRecord(d.ev0, d.st);
            if (!d.launch(d.g_body_b[S][0], [&] { d.run_body_batch_seg(S, 0); }, err)) return false;
            d.run_mqa_batch(S, 0, items + base);
            if (!d.launch(d.g_body_b[S][1], [&] { d.run_body_batch_seg(S, 1); }, err)) return false;
            d.run_mqa_batch(S, 1, items + base);
            if (!d.launch(d.g_body_b[S][2], [&] { d.run_body_batch_seg(S, 2); }, err)) return false;
            d.run_mqa_batch(S, 2, items + base);
            if (!d.launch(d.g_body_b[S][3], [&] { d.run_body_batch_seg(S, 3); }, err)) return false;
            cudaEventRecord(d.ev_body, d.st);
            cudaGraphExec_t& head_g = any_stochastic ? d.g_head_draw_b[S][max_n] : d.g_head_b[S][max_n];
            if (!d.launch(head_g, [&] { d.run_head_batch(S, max_n, any_stochastic); }, err)) return false;
            cudaEventRecord(d.ev1, d.st);
            const cudaError_t se = cudaStreamSynchronize(d.st);
            if (se != cudaSuccess) {
                err = std::string("dspark draft_batch: ") + cudaGetErrorString(se);
                return false;
            }
            float body = 0, all = 0;
            cudaEventElapsedTime(&body, d.ev0, d.ev_body);
            cudaEventElapsedTime(&all, d.ev0, d.ev1);
            d.blocks += S;
            d.ms_body += body;
            d.ms_head += all - body;
            for (int s = 0; s < S; ++s) {
                const DsparkBatchItem& it = items[base + s];
                DsparkDraft& o = out[base + s];
                const int no = n_outs[s];
                const bool slot_drawn = it.draw != nullptr && it.draw->temperature > 0.0f;
                o.n = no;
                o.drawn = slot_drawn;
                o.pos = it.pos;
                o.anchor = it.anchor;
                const int32_t* tok_row = d.h_out_b + (size_t) s * (kT + 1) + 1;
                const float* conf_row = d.h_conf_b + (size_t) s * kT;
                for (int i = 0; i < no; ++i) {
                    o.token[i] = tok_row[i];
                    o.conf[i] = conf_row[i];
                    if (slot_drawn) {
                        const size_t q_off = ((size_t) s * max_n + i) * kDsparkQMax;
                        std::memcpy(o.q_ids[i], d.h_q_ids_b + q_off, (size_t) kDsparkQMax * sizeof(int32_t));
                        std::memcpy(o.q_p[i], d.h_q_p_b + q_off, (size_t) kDsparkQMax * sizeof(float));
                    }
                }
            }
            base += S;
        }
    } catch (const std::exception& e) {
        err = std::string("dspark draft_batch: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace xolotl::models::deepseek41
