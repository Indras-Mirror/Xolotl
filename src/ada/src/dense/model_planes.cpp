// src/dense/model_planes.cpp - the dense stack's weights in the forms decode windows read: the block drafter's matrices and a
// routed-expert model's dense matrices as planes on the window gemm.
#include "internal.hpp"

#include "xolotl/core/device_copy.hpp"
#include "xolotl/kernels/moe_ffn.hpp"
#include "xolotl/kernels/nvfp4_planes.hpp"

#include <algorithm>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace xolotl::dense {

// The block drafter as decode windows run it, on the window gemm: q, o, gate, up and down rounded to NVFP4 planes in place
// and the convolutions repacked to Q8 planes in place (prompt chunks never read them); k and v (NVFP4) and the feature
// projection (Q8 planes), which prompt chunks read as blocks, get copies.  Then the window gemm's workspace grows to its
// calls if they need more.
bool decode_drafter(Model& m, std::string& err) {
    m.bd_dec = m.w.dflash;
    BlockDrafter& bd = m.bd_dec;
    if (!bd.present || m.o.drafter != Drafter::Block) return true;
    // the memory and the new forms now (later sizing sees them); the kernels that make them once the weights have landed
    // (attach_drafter), in this order, through one scratch buffer of the largest matrix
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    size_t& tmp_bytes = m.drafter_tmp;
    auto q8 = [](const Linear& l) { return l.type == 8 && l.cols % 256 == 0 && l.rows > 0; };
    auto bytes = [](const Linear& l) { return (size_t) l.rows * (size_t) l.cols / 32 * 34; };
    auto in_place = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (xolotl::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::wgemm::q8_planes(tmp, rows, cols, w, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.type = kTypeQ8P;
        return true;
    };
    auto copy = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes(l)) != cudaSuccess) return false;
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
        return true;
    };
    // The drafter's big products (gate, up, down, q, o) in NVFP4 planes, rounded from its Q8_0 at load: the drafts' precision
    // only (every draft is verified exactly, so the output does not change); about half the bytes a pass reads.
    auto to_fp4 = [&](Linear& l) -> bool {
        if (!q8(l) || !kernels::nvfp4p::fits(l.rows, l.cols)) return in_place(l);
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* sc = nullptr;
        if (cudaMalloc(&sc, 16) != cudaSuccess) return false;
        m.owned.push_back(sc);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (xolotl::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::nvfp4p::from_q8(tmp, rows, cols, w, (float*) sc, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.scale = (const float*) sc;
        l.type = kTypeNvfp4Planes;
        return true;
    };
    bool ok = true;
    for (BlockDrafter::Layer& D : bd.layers) {
        for (Linear* l : {&D.gate, &D.up, &D.down, &D.q, &D.o}) ok = ok && to_fp4(*l);
        for (Linear* l : {&D.conv_a, &D.conv_f}) ok = ok && in_place(*l);
        if (kernels::nvfp4p::fits(D.k.rows, D.k.cols) && kernels::nvfp4p::fits(D.v.rows, D.v.cols)) {
            // k and v as NVFP4 copies (prompt chunks read their blocks), so q, k and v stay one call
            for (Linear* l : {&D.k, &D.v}) {
                void* p = nullptr;
                void* sc = nullptr;
                if (!q8(*l) || cudaMalloc(&p, kernels::nvfp4p::bytes(l->rows, l->cols)) != cudaSuccess ||
                    cudaMalloc(&sc, 16) != cudaSuccess) {
                    ok = false;
                    break;
                }
                m.owned.push_back(p);
                m.owned.push_back(sc);
                const void* w = l->w;
                const int rows = l->rows, cols = l->cols;
                steps.push_back([=](void*) {
                    kernels::nvfp4p::from_q8(w, rows, cols, p, (float*) sc, nullptr);
                    return true;
                });
                l->w = p;
                l->scale = (const float*) sc;
                l->type = kTypeNvfp4Planes;
            }
        } else {
            ok = ok && copy(D.k) && copy(D.v);
        }
    }
    for (Linear& l : bd.fc) ok = ok && copy(l);
    if (!ok) {
        err = m.o.arch + ": laying out the block drafter for decode windows failed";
        return false;
    }
    // the workspace for the drafter's calls (each matrix, q + k + v, k + v)
    namespace wg = kernels::wgemm;
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P && l->type != kTypeNvfp4Planes) return;
            c.fmt = l->type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        if (ls.size() == 2 && c.fmt == wg::Format::Nvfp4) c.epi = wg::Epilogue::SwiGLU;   // the FFN pair
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    for (const BlockDrafter::Layer& D : bd.layers) {
        for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f}) need({l});
        need({&D.q, &D.k, &D.v});
        need({&D.k, &D.v});
        need({&D.gate, &D.up});
    }
    for (const Linear& l : bd.fc) need({&l});
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the drafter's workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    return true;
}

// A routed-expert model's dense matrices (Q8_0 blocks, which prompt chunks read through MMQ) as Q8 planes on the window gemm for
// decode windows, which it reads in a fraction of MMQ's time: copies, made once the weights have landed (attach_drafter).  Other
// models read the weights as they are.
bool decode_planes(Model& m, std::string& err) {
    if (m.g.moe_experts > 0) {   // each routed-expert layer's blob addresses, for the decode windows' expert plans
        const size_t E = (size_t) m.g.moe_experts, blob = kernels::moe::blob_bytes(m.g.n_embd, m.g.moe_ff);
        auto table = [&](Layer& L) {
            if (!L.experts) return true;
            std::vector<unsigned long long> t(E);
            for (size_t e = 0; e < E; ++e)
                t[e] = m.g.moe_exl3 && L.expert_at[e] == Layer::kElsewhere ? 0 : (unsigned long long) (uintptr_t) (L.experts + (m.g.moe_exl3 ? L.expert_at[e] : e * blob));
            void* p = nullptr;
            if (cudaMalloc(&p, E * 8) != cudaSuccess || cudaMemcpy(p, t.data(), E * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (p) cudaFree(p);
                return false;
            }
            m.owned.push_back(p);
            L.expert_blobs = (const unsigned long long*) p;
            if (!m.g.moe_exl3) return true;
            const size_t n = L.expert_desc.size() * sizeof(kernels::Exl3ExpertDesc);
            void* d = nullptr;
            if (cudaMalloc(&d, n) != cudaSuccess || cudaMemcpy(d, L.expert_desc.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                return false;
            }
            m.owned.push_back(d);
            L.expert_descs = (const kernels::Exl3ExpertDesc*) d;
            return true;
        };
        bool ok = true;
        for (Layer& L : m.w.layers) ok = ok && table(L);
        if (m.w.mtp.present) ok = ok && table(m.w.mtp.layer);
        if (!ok) {
            err = m.o.arch + ": out of device memory for the experts' tables";
            return false;
        }
    }
    m.wd = m.w;
    if (m.g.moe_experts <= 0) return true;
    namespace wg = kernels::wgemm;
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    bool ok = true;
    auto conv = [&](Linear& l) {
        const size_t n = l.w ? (size_t) q8_planes_bytes(l.type, l.rows, l.cols) : 0;
        if (n == 0) return;
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            ok = false;
            return;
        }
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
    };
    auto layer = [&](Layer& L) {
        for (Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) conv(*l);
    };
    for (Layer& L : m.wd.layers) layer(L);
    if (m.o.drafter == Drafter::Mtp) {
        conv(m.wd.mtp.fc);
        layer(m.wd.mtp.layer);
        // the drafter's head rows from the F8 head as NVFP4 planes: the drafts' precision only (every draft is verified
        // exactly, so the output does not change); a bit over half the bytes each draft step's head reads
        const Linear& hd = m.w.head;
        const int64_t nv = mtp_vocab(m);
        if (hd.type == kTypeF8 && hd.row_scales && nv < m.g.n_vocab && kernels::nvfp4p::fits(nv, hd.cols)) {
            void *p = nullptr, *sc = nullptr;
            if (cudaMalloc(&p, kernels::nvfp4p::bytes(nv, hd.cols)) != cudaSuccess || cudaMalloc(&sc, 16) != cudaSuccess) {
                if (p) cudaFree(p);
                err = m.o.arch + ": out of device memory for the drafter's head";
                return false;
            }
            m.owned.push_back(p);
            m.owned.push_back(sc);
            const void* w = hd.w;
            const float* rs = hd.row_scales;
            const int64_t cols = hd.cols;
            steps.push_back([=](void*) {
                kernels::nvfp4p::from_f8(w, rs, nv, cols, p, (float*) sc, nullptr);
                return true;
            });
            m.mtp_head = hd;
            m.mtp_head.w = p;
            m.mtp_head.rows = nv;
            m.mtp_head.type = kTypeNvfp4Planes;
            m.mtp_head.scale = (const float*) sc;
            m.mtp_head.row_scales = nullptr;
        }
    }
    // the window gemm's workspace for these calls (each matrix alone and the groups a layer runs together)
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P) return;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    auto needs = [&](const Layer& L) {
        for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) need({l});
        need({&L.qkv, &L.z});
        need({&L.q, &L.k, &L.v});
        need({&L.gate, &L.up});
    };
    for (const Layer& L : m.wd.layers) needs(L);
    if (m.o.drafter == Drafter::Mtp) {
        need({&m.wd.mtp.fc});
        needs(m.wd.mtp.layer);
    }
    if (m.mtp_head.w) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.mtp_head.cols;
        c.m[0].rows = m.mtp_head.rows;
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    }
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the decode windows' workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    if (!ok) err = m.o.arch + ": out of device memory for the decode windows' Q8 planes";
    return ok;
}

}  // namespace xolotl::dense
