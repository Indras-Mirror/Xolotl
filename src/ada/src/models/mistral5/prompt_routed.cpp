// src/models/mistral5/prompt_routed.cpp - a chunk's experts by what its router chose, for packs that mix MXFP4 and EXL3
// experts: the card's own in place, the others with many rows copied in a batch at a time, those with few rows computed by
// the CPU pool from the RAM tier meanwhile (prompt_split.hpp). The CPU's rows join behind the block's mixer (join).
#include "models/mistral5/prompt.hpp"

#include "xolotl/core/card_link.hpp"
#include "xolotl/core/expert_tier.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/kernels/cpu/exl3_cpu.hpp"
#include "xolotl/kernels/cpu/pool.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/memory.hpp"
#include "models/mistral5/prompt_routed.hpp"
#include "models/mistral5/prompt_split.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace xolotl::models::mistral5 {
namespace bk = xolotl::kernels;
namespace cpu = xolotl::kernels::cpu;
namespace mx = xolotl::prefill::mxfp8;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt experts: ") + cudaGetErrorString(e));
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

PromptPath::Routed::~Routed() {
    if (job.valid()) job.wait();
    for (void* p : {(void*) choices, (void*) x, (void*) y, (void*) map})
        if (p) cudaFreeHost(p);
    if (acts) platform::free_aligned(acts);
    if (in) cudaEventDestroy(in);
}

bool PromptPath::Routed::init(const Geometry& g, std::string& err) {
    const size_t rows = (size_t) kCpuPairs * g.n_latent * sizeof(float);
    if (cudaHostAlloc((void**) &choices, (size_t) kMaxChunk * g.n_used * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &x, rows, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &y, rows, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &map, (size_t) 2 * kCpuPairs * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&in, cudaEventDisableTiming) != cudaSuccess ||
        !(acts = (uint8_t*) platform::alloc_aligned((size_t) kCpuPairs * cpu::kNativeActBytes, 64))) {
        cudaGetLastError();
        err = "cannot pin the prompt's CPU rows";
        return false;
    }
    // the link's speed, to the nearest quarter of its power of two so that every start splits alike
    if (const double gbs = core::probe_h2d_gbps(); gbs > 0) bus_gbs = std::exp2(std::round(std::log2(gbs) * 4) / 4);
    cudaGetLastError();
    return true;
}

// The CPU's pairs of layer l: their rows' latents out of `lat`, then the pool on them in a thread of its own.
void PromptPath::cpu_start(int l, const float* lat, const std::vector<int32_t>& start, const std::vector<int32_t>& pair,
                           const int32_t* of, int n, cudaStream_t st) {
    Routed& r = *rt_;
    const Geometry& g = m_.geo();
    core::ExpertTier& tier = *m_.tier();
    const int width = g.n_latent, k = g.n_used;
    r.jobs.clear();
    r.slot.assign((size_t) rows_, -1);
    r.quant.clear();
    int inputs = 0, pairs = 0;
    for (int i = 0; i < n; ++i) {
        const int e = of[i];
        const uint8_t* blob = tier.host_blob(l, e);
        if (!blob) throw std::runtime_error("prompt experts: no host copy of an expert");
        const bool floats = cpu::exl3_supported(m_.pack().experts[(size_t) l].at(e).gu_type);
        for (int32_t p = start[(size_t) e]; p < start[(size_t) e + 1]; ++p) {
            if ((p - start[(size_t) e]) % cpu::MAXT == 0) {
                r.jobs.emplace_back();
                r.jobs.back().blob = blob;
                r.jobs.back().fmt = &tier.fmt(l, e);
            }
            cpu::ExpertJobMulti& j = r.jobs.back();
            int32_t& s = r.slot[(size_t) (pair[(size_t) p] / k)];
            if (s < 0) {
                r.map[inputs] = pair[(size_t) p] / k;
                s = inputs++;
                r.quant.push_back(0);
            }
            if (!floats) r.quant[(size_t) s] = 1;
            j.nact[j.nt] = floats ? (const void*) (r.x + (size_t) s * width) : r.acts + (size_t) s * cpu::kNativeActBytes;
            j.out[j.nt++] = r.y + (size_t) pairs * width;
            r.map[kCpuPairs + pairs++] = pair[(size_t) p];
        }
    }
    check(cudaMemcpyAsync(cpu_map_, r.map, (size_t) inputs * 4, cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(cpu_map_ + kCpuPairs, r.map + kCpuPairs, (size_t) pairs * 4, cudaMemcpyHostToDevice, st));
    bk::gather_rows(reinterpret_cast<const uint8_t*>(lat), (int64_t) width * 4, cpu_map_, inputs, reinterpret_cast<uint8_t*>(cpu_rows_), st);
    check(cudaMemcpyAsync(r.x, cpu_rows_, (size_t) inputs * width * 4, cudaMemcpyDeviceToHost, st));
    check(cudaEventRecord(r.in, st));
    r.pairs = pairs;
    r.job = std::async(std::launch::async, [&r, &tier, l, inputs, width, dev = m_.device()] {
        const core::OnDevice od(dev);
        check(cudaEventSynchronize(r.in));
        const auto t = std::chrono::steady_clock::now();
        const cpu::NativeFmt& f = tier.fmt(l);
        for (int i = 0; i < inputs; ++i)
            if (r.quant[(size_t) i]) cpu::native_quant_act(f, r.x + (size_t) i * width, r.acts + (size_t) i * cpu::kNativeActBytes);
        tier.pool()->run_split_multi_native(f, r.jobs.data(), (int) r.jobs.size());
        r.cpu_ms += ms_since(t);
    });
}

void PromptPath::join(float* out, cudaStream_t st) {
    if (!rt_ || rt_->pairs == 0) return;
    Routed& r = *rt_;
    const int pairs = r.pairs;
    r.pairs = 0;
    const auto t = std::chrono::steady_clock::now();
    r.job.get();
    r.wait_ms += ms_since(t);
    const size_t width = (size_t) m_.geo().n_latent;
    check(cudaMemcpyAsync(cpu_rows_, r.y, (size_t) pairs * width * 4, cudaMemcpyHostToDevice, st));
    scatter_rows(cpu_rows_, cpu_map_ + kCpuPairs, pairs, (int) width, out, st);
}

void PromptPath::routed_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    core::ExpertTier& tier = *m_.tier();
    Routed& r = *rt_;
    const int NE = g.n_expert, pairs = rows * g.n_used;
    if (r.job.valid()) r.job.wait();   // a chunk that failed left it
    r.pairs = 0;
    check(cudaMemcpyAsync(r.choices, ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    // the pairs by expert
    std::vector<int32_t> start((size_t) NE + 1, 0), pair((size_t) pairs);
    for (int p = 0; p < pairs; ++p) {
        if (r.choices[p] < 0 || r.choices[p] >= NE) throw std::runtime_error("prompt router returned an invalid expert");
        ++start[(size_t) r.choices[p] + 1];
    }
    for (int e = 0; e < NE; ++e) start[(size_t) e + 1] += start[(size_t) e];
    std::vector<int32_t> at(start.begin(), start.end() - 1);
    for (int p = 0; p < pairs; ++p) pair[(size_t) at[(size_t) r.choices[p]]++] = p;
    const auto count = [&](int e) { return start[(size_t) e + 1] - start[(size_t) e]; };
    std::vector<int32_t> chosen((size_t) NE);
    for (int e = 0; e < NE; ++e) chosen[(size_t) e] = count(e);
    tier.prompt_uses(l, chosen.data(), rows);
    const auto x3 = [&](int e) { return cpu::exl3_supported(layer.at(e).gu_type); };

    // batches: the card's MXFP4 experts in one, its EXL3 ones and those copied in kX3Batch at a time, a format each
    struct Batch {
        bool x3, copied;
        int pairs = 0;
        std::vector<int32_t> id;
    };
    std::vector<Batch> batches;
    std::vector<split::Expert> off;
    const auto add = [&](int e, bool copied) {
        const bool f = x3(e);
        const size_t cap = copied ? (size_t) std::min(stage_n_, kX3Batch) : f ? (size_t) kX3Batch : (size_t) NE;
        auto b = std::find_if(batches.rbegin(), batches.rend(), [&](const Batch& t) { return t.x3 == f && t.copied == copied; });
        if (b == batches.rend() || b->id.size() >= cap) {
            batches.push_back({f, copied});
            b = batches.rbegin();
        }
        b->id.push_back(e);
        b->pairs += count(e);
    };
    for (int e = 0; e < NE; ++e) {
        if (count(e) == 0) continue;
        ++used_;
        if (tier.locate(l, e).dev) add(e, false);
        else off.push_back({e, count(e), (double) layer.bytes_of(e) / r.bus_gbs * 1e-3});
    }
    const size_t n_cpu = r.cpu ? split::cpu_part(off, tier.pool()->active_workers() + 1, kCpuPairs) : 0;
    if (n_cpu < off.size() && !staging_) throw std::runtime_error("prompt experts: no staging");
    std::vector<int32_t> on_cpu;
    for (size_t i = 0; i < off.size(); ++i) {
        if (i < n_cpu) on_cpu.push_back(off[i].id);
        else add(off[i].id, true);
    }
    if (n_cpu > 0) cpu_start(l, lat, start, pair, on_cpu.data(), (int) n_cpu, st);
    r.n_cpu += (int64_t) n_cpu;
    transfers_ += (int64_t) (off.size() - n_cpu);

    // where each batch's experts are read: the tables of this layer, written once for all its batches
    const uint64_t slot = m_.stage_slot();
    const size_t unit = x3_unit(g), down = (size_t) g.n_ff_exp * (g.n_latent / 128) * 132;
    std::vector<const void*> up((size_t) NE, nullptr), dn((size_t) NE, nullptr);
    std::vector<int32_t> part((size_t) NE, -1);
    std::vector<std::vector<const void*>> blob(batches.size());
    int copies = 0;
    for (size_t i = 0; i < batches.size(); ++i) {
        const Batch& b = batches[i];
        const int half = b.copied ? copies++ & 1 : 0;
        for (size_t j = 0; j < b.id.size(); ++j) {
            const int e = b.id[j];
            const uint8_t* p = b.copied ? staging_ + ((size_t) half * stage_n_ + j) * slot : tier.locate(l, e).dev;
            blob[i].push_back(p);
            const uint8_t* w = b.x3 ? dec_ + j * unit : p;
            up[(size_t) e] = w;
            dn[(size_t) e] = w + (b.x3 ? down : (size_t) layer.at(e).down_off);
            part[(size_t) e] = (int32_t) i;
        }
    }
    const void** d_up = up_ptrs_ + (size_t) l * NE;
    const void** d_dn = dn_ptrs_ + (size_t) l * NE;
    int32_t* d_part = x3_batch_ + (size_t) l * NE;
    check(cudaMemcpyAsync((void*) d_up, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync((void*) d_dn, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(d_part, part.data(), part.size() * 4, cudaMemcpyHostToDevice, st));
    mx::quantize_tokens(lat, rows, g.n_latent, g.n_latent, xq_lat_, st);

    // the copies of a batch go out as soon as its half of the staging is free, ahead of the products before it
    std::vector<size_t> order;
    for (size_t i = 0; i < batches.size(); ++i)
        if (batches[i].copied) order.push_back(i);
    size_t sent = 0;
    const auto send = [&] {
        if (sent == order.size()) return;
        const int half = (int) (sent & 1);
        const size_t i = order[sent++];
        check(cudaStreamWaitEvent(copy_, done_[half], 0));
        for (size_t j = 0; j < batches[i].id.size(); ++j) {
            const int e = batches[i].id[j];
            const uint8_t* src = tier.host_blob(l, e);
            if (!src) throw std::runtime_error("prompt experts: no host copy of an expert");
            if (tier.pinned_blob(l, e)) {
                batch_dst_.push_back(const_cast<void*>(blob[i][j]));
                batch_src_.push_back(src);
                batch_len_.push_back(layer.bytes_of(e));
            } else {
                check(cudaMemcpyAsync(const_cast<void*>(blob[i][j]), src, layer.bytes_of(e), cudaMemcpyHostToDevice, copy_));
            }
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        check(cudaEventRecord(copied_[half], copy_));
    };
    const auto run = [&](size_t i) {
        const Batch& b = batches[i];
        if (b.x3) {
            bk::Exl3ExpertDesc desc[kX3Batch];
            uint8_t *ud[kX3Batch], *dd[kX3Batch];
            const int n = (int) b.id.size();
            for (int j = 0; j < n; ++j) {
                desc[j] = bk::exl3_gateless_desc(layer.at(b.id[(size_t) j]));
                ud[j] = dec_ + (size_t) j * unit;
                dd[j] = ud[j] + down;
            }
            bk::exl3_gateless_to_mxfp8(desc, blob[i].data(), ud, n, g.n_latent, g.n_ff_exp, false, st);
            bk::exl3_gateless_to_mxfp8(desc, blob[i].data(), dd, n, g.n_latent, g.n_ff_exp, true, st);
        }
        choices_of_part(ids, pairs, d_part, (int) i, ids_part_, st);
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(d_up), reinterpret_cast<const unsigned long long*>(d_dn),
                        xq_lat_, rows, ids_part_, rows, b.pairs, out, st, !b.x3);
    };
    check(cudaEventRecord(done_[0], st));
    check(cudaEventRecord(done_[1], st));
    send();
    send();
    for (size_t i = 0; i < batches.size(); ++i)
        if (!batches[i].copied) run(i);
    for (size_t c = 0; c < order.size(); ++c) {
        const int half = (int) (c & 1);
        check(cudaStreamWaitEvent(st, copied_[half], 0));
        run(order[c]);
        // the prompt's hot experts stay on the card for the answer: the products that read the slots' old ones are queued
        for (size_t j = 0; j < batches[order[c]].id.size(); ++j)
            r.n_kept += tier.keep_prompt_copy(l, batches[order[c]].id[j], static_cast<const uint8_t*>(blob[order[c]][j]), st);
        check(cudaEventRecord(done_[half], st));
        send();
    }
}

}  // namespace xolotl::models::mistral5
