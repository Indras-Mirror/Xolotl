#include "experts.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/models/qwen4exp/prefill/prefill.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/prefill/moe_fused.hpp"
#include "xolotl/prefill/moe_fp4.hpp"
#include "xolotl/log.hpp"
#include <algorithm>

namespace xolotl::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::fp4_fused() {
    if (static bool said = false; !said) {
        said = true;
        xolotl::log::info("xolotl", "prompt experts on the fused flat NVFP4 kernels (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Fp4FusedPtrs fp = fp4_fused_ptrs(m.Xq, m.Hq, m.GU, m.T, E);
    if (m.mixed32_ok) fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
    else fp4::quantize_tokens_f16(m.mixed_h, T, N, N, fp.a4x, fp.gsx, m.cs);
    fused::group(m.ids, T * K, (int) K, E, fp.grp, m.slot_dev, m.src_dev, m.cs);
    // Tables layout in moe_fused.cu: cnt[E] at offset 0, off[E + 1] immediately after at offset E.
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(fp.grp) + E;
    fp4::plan_blocks(off_dev, E, fp.tile_off, fp.blk_off, m.cs, fp.blk_gate);
    // the TMA down product leaves BF16 slot rows in Dm's region
    const bool tma = fp4::tma_fits((int) N, (int) FF);
    const auto& f = lay.fmt[(size_t) l];
    const size_t per = (size_t) std::min<int>(fp4::kMaxBatch, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    for (int32_t e = 0; e < E;) {
        fp4::Batch b;
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < fp4::kMaxBatch; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                b.blob[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                b.blob[e - e0] = m.cache->device_slot(rs);
                if (b.blob[e - e0] == nullptr) {
                    err = "prefill: a resident expert's slot is past the expert cache's live end";
                    return false;
                }
                ++owner.stats_.experts_resident;
            }
        }
        b.n = e - e0;
        b.bounds = off_dev + e0;
        b.tile_off = fp.tile_off + e0;
        b.blk_off = fp.blk_off + e0;
        b.blk_gate = fp.blk_gate + e0;
        b.ids = m.src_dev;
        b.a4x = fp.a4x;
        b.gsx = fp.gsx;
        b.tokens = T;
        b.total_rows = T * K;
        b.down_off = f.down_off;
        b.tail_off = f.bytes - f.tail;
        b.h_bf16 = reinterpret_cast<uint16_t*>(m.H);
        b.a4h = fp.a4h;
        b.gsh = fp.gsh;
        b.dm = m.Dm;
        b.n_embd = (int) N; b.ff = (int) FF;
        if (tma) b.dm16 = reinterpret_cast<uint16_t*>(m.Dm);
        if (k > k0) {
            wait_issued(k - 1);
            cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
        }
        core::progress_beat();
        fp4::run_batch(b, m.cs);
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            cudaEventRecord(m.used[rel], m.cs);
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::fp4_flush() {
    if (fp4_n == 0) return;
    if (gg_nslots > 0) cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
    const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
    // runs of consecutive experts of at most the rows H holds: H indexes a run's own rows, the
    // layer's Dm and row -> token table the absolute ones
    fp4::Group fg;
    fg.n = fp4_n;
    for (int i = 0; i < fp4_n; ++i) fg.blob[i] = fp4_blob[i];
    fg.bounds_host = m.bounds_host.data() + fp4_j0;
    fg.bounds_dev = m.bounds_dev + fp4_j0;
    fg.ids = m.src_dev; fg.a4x = fp.a4x; fg.gsx = fp.gsx; fg.tokens = T;
    fg.down_off = lay.fmt[(size_t) l].down_off;
    fg.tail_off = lay.fmt[(size_t) l].bytes - lay.fmt[(size_t) l].tail;
    fg.h = m.H; fg.dm = m.Dm;
    fg.n_embd = (int) N; fg.ff = (int) FF;
    fg.a4h = fp.a4h; fg.gsh = fp.gsh; fg.toh = fp.toh; fg.rel = fp.rel;
    fp4::run_group(fg, (int64_t) group_rows_cap((size_t) m.T), m.cs);
    if (gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel_slot = gg_slots[gg_nslots - 1];
        cudaEventRecord(m.used[rel_slot], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp4(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    // groups of MMQ_GROUP experts: the streamed walk's, and the staged walk's, whose ring
    // holds two groups (each copy is waited for before its expert joins the group)
    if ((group_gather || !stream_all) && j % MMQ_GROUP != MMQ_GROUP - 1 && j + 1 < order.size())
        return true;
    fp4_flush();
    return true;

}

}  // namespace xolotl::prefill
