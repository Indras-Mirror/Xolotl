// src/models/qwen4exp/serve/vision.cpp - pictures on Flash-Next's slots: the encoder on the expert cache's lent tail, the
// pictures' rows through the prompt path, and every slot's own rows of the image position table.
//
// The rope kernels read a cell's (t, h, w) from one table (xolotl/kernels/mrope.hpp).  It holds an identity range, which
// every slot without a picture reads, and ranges for the slots whose prompt reads take picture rows (kMropeSlots of them):
// a slot's windows stage their rotary positions as `offset + cell`, and its prompt reads select the rows from `offset` on
// as the table.  With a range the offset is `range * cells`.  A text cell past a slot's pictures rotates by the cell
// shifted by what its pictures take away, which the identity rows hold too: once its prompt is read, a slot gives its
// range back and its offset is that shift, so ranges are held only while pictures are read.  Both follow from the slot's
// pictures alone (their rows, their grids), which is what its running state names, so a conversation parked, restored
// or continued finds its positions again.
#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/gpu_mem_info.hpp"
#include "xolotl/models/qwen4exp/shared_names.hpp"
#include "xolotl/models/qwen4exp/vision_geometry.hpp"
#include "image_refusal.hpp"
#include "session.hpp"

#include <cstring>

namespace xolotl::models::qwen4exp::serve {

using xolotl::model::Result;
using xolotl::model::Status;

// ---- the table's rows

bool Engine::vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e) {
    SlotVision& sv = vis_slot[(size_t) b];
    const int64_t cells = mrope_cells();
    const int ranges = (int) ((int64_t) mrope_host.size() / 3 / cells);
    if (!rows || imgs.empty()) {   // the identity rows, shifted past the pictures; the range it leaves is the next read's
        int64_t shift = 0;
        for (const VisImg& im : imgs)
            if (im.grid()) shift += std::max(im.nx, im.ny) - im.n;
        sv.imgs = std::move(imgs);
        sv.range = 0;
        sv.off = (int32_t) shift;
        sv.dirty_from = 0;
        sv.uploaded_to = 0;
        sv.needs_sync = false;
        ver.set_slot_rope_offset(b, sv.off);
        if (mtp_on) mtp.set_rope_offset(b, sv.off);
        return true;
    }
    int range = sv.range;
    if (range == 0) {
        std::vector<uint8_t> used((size_t) ranges, 0);
        for (const SlotVision& o2 : vis_slot) used[(size_t) o2.range] = 1;
        int r = 1;
        while (r < ranges && used[(size_t) r]) ++r;
        if (r >= ranges) {
            e = "no free rows of the image position table: " + std::to_string(ranges - 1) + " slots read pictures";
            return false;
        }
        range = r;
        sv.dirty_from = 0;
        sv.uploaded_to = 0;
        sv.needs_sync = true;   // newly acquired range: sync once before overwriting any prior owner's device rows
    } else {
        size_t same = 0;
        while (same < sv.imgs.size() && same < imgs.size() &&
               sv.imgs[same].start == imgs[same].start && sv.imgs[same].n == imgs[same].n &&
               sv.imgs[same].nx == imgs[same].nx && sv.imgs[same].ny == imgs[same].ny)
            ++same;
        int64_t diff_pos = cells;
        if (same < sv.imgs.size()) diff_pos = std::min<int64_t>(diff_pos, sv.imgs[same].start);
        if (same < imgs.size()) diff_pos = std::min<int64_t>(diff_pos, imgs[same].start);
        if (diff_pos < sv.uploaded_to) {
            sv.needs_sync = true;   // overwriting cells previously uploaded to device
            sv.uploaded_to = diff_pos;
        }
        sv.dirty_from = std::min(sv.dirty_from, diff_pos);
    }
    sv.imgs = std::move(imgs);
    sv.range = range;
    sv.off = (int32_t) (range * cells);
    ver.set_slot_rope_offset(b, sv.off);
    if (mtp_on) mtp.set_rope_offset(b, sv.off);
    return true;
}

bool Engine::vis_ensure(int b, int64_t need_end, bool sync_upload, std::string& e) {
    if (mrope_host.empty()) return true;
    SlotVision& sv = vis_slot[(size_t) b];
    if (sv.range == 0) return true;
    const int64_t cells = mrope_cells();
    const int64_t target = std::clamp<int64_t>(need_end, 0, cells);
    const int64_t from = std::clamp<int64_t>(std::min(sv.dirty_from, sv.uploaded_to), 0, cells);
    if (from >= target) return true;

    // the rows: the identity shifted by the pictures before a cell, and a picture's own (t, h, w) = (p, p + y, p + x)
    int32_t* t = mrope_host.data() + (size_t) sv.range * (size_t) cells * 3;
    int64_t delta = 0;
    size_t idx = 0;
    while (idx < sv.imgs.size() && (int64_t) sv.imgs[idx].start + sv.imgs[idx].n <= from) {
        const VisImg& im = sv.imgs[idx++];
        if (im.grid()) delta += std::max(im.nx, im.ny) - im.n;
    }
    int64_t c = from;
    const auto text_to = [&](int64_t end) {
        const int64_t stop = std::min(end, target);
        for (; c < stop; ++c) t[c * 3] = t[c * 3 + 1] = t[c * 3 + 2] = (int32_t) (c + delta);
    };
    for (; idx < sv.imgs.size() && c < target; ++idx) {
        const VisImg& im = sv.imgs[idx];
        text_to(im.start);
        if (c >= target) break;
        const int64_t p = im.start + delta;
        const bool grid = im.grid();
        const int64_t j0 = std::max<int64_t>(0, c - im.start);
        const int64_t j_end = std::min<int64_t>(im.n, target - im.start);
        for (int64_t j = j0; j < j_end; ++j, ++c) {
            t[c * 3] = (int32_t) (grid ? p : p + j);
            t[c * 3 + 1] = (int32_t) (grid ? p + j / im.nx : p + j);
            t[c * 3 + 2] = (int32_t) (grid ? p + j % im.nx : p + j);
        }
        if (c >= (int64_t) im.start + im.n && grid) delta += std::max(im.nx, im.ny) - im.n;
    }
    text_to(target);

    if (sv.needs_sync) {
        {
            const xolotl::core::OnDevice on0(0);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        for (auto& st : stages) {
            const xolotl::core::OnDevice on(st->dev);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        sv.needs_sync = false;
    }

    const size_t off = ((size_t) sv.range * (size_t) cells + (size_t) from) * 3;
    const size_t bytes = (size_t) (target - from) * 3 * sizeof(int32_t);
    bool ok = true;
    {
        const xolotl::core::OnDevice on0(0);
        ok = (sync_upload
                  ? xolotl::core::device_copy(d_mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpyAsync(d_mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice, main_stream)) ==
             cudaSuccess;
    }
    for (auto& st : stages) {
        const xolotl::core::OnDevice on(st->dev);
        ok = ok &&
             (sync_upload
                  ? xolotl::core::device_copy(st->mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpyAsync(st->mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice, st->stream)) ==
                 cudaSuccess;
    }
    if (!ok) { e = "the image position upload failed"; return false; }
    sv.dirty_from = target;
    sv.uploaded_to = target;
    return true;
}

// the prompt path's rope kernels read the slot's rows as their table, until vis_unselect.  A shift (a negative offset)
// starts the table before the identity rows, but a read takes text cells past the slot's pictures only, and those
// pictures hold at least as many cells as the shift takes away, so no cell reads before the table's start.
void Engine::vis_table_shift(int32_t off) {
    const int64_t shift = (int64_t) off * 3;
    {
        const xolotl::core::OnDevice on0(0);
        xolotl::kernels::mrope_table_set(d_mrope + shift);
    }
    for (auto& st : stages) {
        const xolotl::core::OnDevice on(st->dev);
        xolotl::kernels::mrope_table_set(st->mrope + shift);
    }
}

void Engine::vis_select(int b) {
    const int32_t off = vis_rope_offset(b);
    vis_table_shift(off);
    vis_sel_off_ = off;
}

void Engine::vis_unselect() {
    vis_table_shift(0);
    vis_sel_off_ = 0;
}

// the pictures a running state at `pos` names: those that start before it
std::vector<Engine::VisImg> Engine::vis_head_imgs(int b, int64_t pos) const {
    std::vector<VisImg> out;
    if (mrope_host.empty()) return out;
    for (const VisImg& im : vis_slot[(size_t) b].imgs)
        if (im.start < pos && out.size() < (size_t) kVisMaxImages) out.push_back(im);
    return out;
}

// ---- the picture rows through the prompt path

Result Engine::slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, xolotl::model::ImageGrid grid) {
    if (mrope_host.empty()) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    if (n_rows <= 0) return {};
    if (pos < 0 || pos + n_rows > o.max_context) return {Status::Error, "qwen4exp: the picture passes the context"};
    std::string e;
    if (pos == 0 && !zero_slot(b, e)) return {Status::Error, e};
    std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
    imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= pos; }), imgs.end());
    const std::vector<VisImg> previous_imgs = imgs;
    const bool previous_rows = vis_slot[(size_t) b].range != 0;
    if ((int) imgs.size() >= kVisMaxImages)
        return {Status::Refused, "the conversation holds " + std::to_string(kVisMaxImages) + " pictures already"};
    imgs.push_back({(int32_t) pos, n_rows, grid.nx, grid.ny});
    if (!vis_set(b, std::move(imgs), true, e)) return {Status::Refused, e};
    // the rows by position, for the prompt path; the tokens are pads (the path takes the rows in their place)
    row_ptr.assign((size_t) (pos + n_rows), nullptr);
    for (int j = 0; j < n_rows; ++j) row_ptr[(size_t) (pos + j)] = rows + (size_t) j * (size_t) g.n_embd;
    std::vector<int32_t> pads((size_t) (pos + n_rows + 1), grid.pad_id >= 0 ? grid.pad_id : (int32_t) o.image_pad_id);
    xolotl::model::PrefillRequest r;
    r.tokens = pads.data() + pos;
    r.n_tokens = n_rows;
    r.pos = pos;
    r.total_tokens = n_rows;
    r.more = true;
    sp.embd_rows = row_ptr.data();
    embedding_read_ = true;
    const int64_t bad = slot_read(b, r, e);
    embedding_read_ = false;
    sp.embd_rows = nullptr;
    if (bad != 0) {
        std::string restore_error;
        if (!vis_set(b, previous_imgs, previous_rows, restore_error))
            e += "; restoring image state failed: " + restore_error;
        return {Status::Error, e};
    }
    return {};
}

// ---- the encoder

// The encoder works in the last slots of the expert cache, as a prompt read's buffers do: the experts there are marked
// missing meanwhile, and vis_detach gives each its expert back from RAM or the mapped experts file.
bool Engine::vis_attach(int64_t tokens, std::string& e) {
    if (!o.vision_in_engine) { e = "this engine was started without --vision"; return false; }
    if (pf_parts.empty()) { e = "the in-engine image encoder needs an expert cache"; return false; }
    if (vis_attached_tokens >= tokens) return true;
    if (vis_attached_tokens > 0) vis_detach();
    ba_join();
    // the encoder runs on the main card: make it current for the whole borrow, refill and table upload (the caller's
    // thread may have been left on a stage's device).  The stage cards are touched only by the res_upload below.
    const xolotl::core::OnDevice on_main(0);
    // Load once per server, before borrowing any slots. A failed read or allocation leaves text serving intact.
    if (!vis_enc.staged()) {
        xolotl::vision::Mmproj mp;
        if (!mp.open(model_file.range("vision/mmproj"), e, "qwen3vl_merger", true) || !vis_enc.stage(mp, true, e)) {
            e = "the image encoder could not stage its weights: " + e;
            return false;
        }
    }
    if (!ver.wait_commit(e) || !finish_loan_return(true, e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("device: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    PfPart& p = pf_parts[0];
    for (const PfPart& q : pf_parts)
        if (!q.lent.empty()) { e = "a prompt's loan is still out (transient; the next read returns it)"; return false; }
    const uint64_t need = vis_enc.arena_bytes(tokens);
    // The room: prefer the main card's cache tail down to the first slot whose expert has no RAM copy (or the prompt
    // path's loan), and fall back to the mapped experts file when the live cache holds the encode. A layer split keeps
    // only its own layers in this cache (the others' host_res values are another cache's slot numbers), so the floor
    // is read over this card's rows alone.
    std::vector<uint8_t> in_ram;
    if (srcp == &src && src.complement_ready()) {
        in_ram.resize(host_res.size());
        for (size_t i = 0; i < host_res.size(); ++i) {
            const int64_t l = (int64_t) i / g.n_expert;
            in_ram[i] = src.resident_blob(l, (int64_t) i % g.n_expert) != nullptr;
        }
    }
    const size_t row0 = (size_t) std::max<int64_t>(0, p.lb) * (size_t) g.n_expert;
    const size_t row1 = (size_t) std::max<int64_t>(0, p.le) * (size_t) g.n_expert;
    // The prompt path may hold no loan at all (a split's main card often keeps its own buffers), so `first` is -1 and
    // the whole tail down to the floor is lendable.
    const bool file_refill = srcp == &src;
    auto lendable = [&](bool allow_file) {
        const int64_t floor = xolotl::program::image_lend_floor_rows(host_res, in_ram, p.cache->slots(), row0, row1);
        return xolotl::program::image_lend_room(p.cache->slots(), floor, p.first, allow_file);
    };
    auto need_kv_giveback = [&](int64_t need_slots, int64_t ram_room) {
        return xolotl::program::image_kv_giveback_needed(need_slots, p.cache->slots(), ram_room, host_res, in_ram,
                                                         row0, row1, file_refill);
    };
    int64_t k = serve_loans::cache_slots_for(*p.cache, need), room = lendable(false);
    if (need_kv_giveback(k, room) && kv_floor > 0 && p.cache->segmented() && need <= (uint64_t) p.cache->full_bytes()) {
        // The encoder is on CUDA0. Return only the backing beyond its sessions' live cells, then regrow
        // the cache after each trim so there is no need to touch a different card's KV or evict a conversation.
        std::vector<xolotl::program::KvHold> holds;
        holds.reserve(vis_kv_holds.size());
        for (size_t b = 0; b < vis_kv_holds.size(); ++b) {
            auto& s = slot_state((int) b);
            const auto& hold = vis_kv_holds[b];
            holds.push_back({xolotl::core::session_kv_cells(s),
                             std::min<int64_t>(s.max_cells, hold.positions + (hold.active ? kKvWindowCells : 0)),
                             hold.active});
        }
        int64_t given = 0;
        for (const auto& [b, keep] : xolotl::program::kv_giveback_order(holds, o.batch > 0 ? 0 : kv_floor)) {
            auto& s = slot_state(b);
            if (!kv_release(s, keep, e)) return false;
            given += holds[(size_t) b].backed - xolotl::core::session_kv_cells(s);
            // Per-expert slot sizes can vary, so both room and the required slot count depend on the live tail.
            k = serve_loans::cache_slots_for(*p.cache, need);
            room = lendable(false);
            if (!need_kv_giveback(k, room)) break;
        }
        if (given > 0)
            xolotl::log::info("xolotl serve", "image encoder: %lld spare KV cells given back for the encode", (long long) given);
    }
    const int64_t usable = file_refill ? lendable(true) : room;
    if (k <= 0 || k > usable) {
        e = image_lend_refusal(k, usable, need, p.cache->slots(), p.cache->bytes());
        return false;
    }
    const int32_t first = (int32_t) (p.cache->slots() - k);
    for (int64_t l = p.lb; l < p.le; ++l)
        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
            const size_t i = (size_t) (l * g.n_expert + ex);
            if (host_res[i] >= first) {
                p.lent.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = xolotl::core::kNotResident;
            }
        }
    res_upload();
    std::string eerr;
    if (!vis_enc.attach(p.cache->device_slot(first), part_bytes(p, first), (int) tokens, eerr)) {
        e = eerr.empty() ? "the encoder could not be placed" : eerr;
        vis_detach();
        return false;
    }
    vis_attached_tokens = tokens;
    return true;
}

// the lent slots get their experts back from RAM or the mapped file, in the same slots, then the table goes up again
void Engine::vis_detach() {
    if (pf_parts.empty()) return;
    // the refill targets the main card's cache: its own device must be current while the copies are queued
    const xolotl::core::OnDevice on_main(0);
    PfPart& p = pf_parts[0];
    if (vis_attached_tokens > 0) vis_enc.detach();
    vis_attached_tokens = 0;
    std::string e;
    for (const auto& [i, slot] : p.lent) {
        const uint8_t* b = srcp->blob(i / g.n_expert, i % g.n_expert);
        const int64_t nb = (int64_t) xolotl::kernels::cpu::expert_layout().blob_size(i / g.n_expert, i % g.n_expert);
        if (b == nullptr || !p.cache->fill_slot_queued(slot, b, e, nb)) {
            xolotl::log::error("xolotl serve", "image encoder: refilling the expert cache failed: %s", e.c_str());
            return;
        }
        host_res[(size_t) i] = slot;
    }
    if (!p.lent.empty() && !p.cache->sync_queued(e)) {
        xolotl::log::error("xolotl serve", "image encoder: refilling the expert cache failed: %s", e.c_str());
        return;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    p.first_now = -1;   // the prompt path lays its buffers out again at its next loan
    res_upload();
}

bool Engine::vis_encode(const std::vector<float>& patches, xolotl::vision::Size sz, std::vector<float>& rows, std::string& e) {
    if (!vis_attach(std::max<int64_t>((int64_t) (sz.w / 16) * (sz.h / 16) / 4, 1), e)) return false;
    if (!vis_enc.encode(patches, sz, rows)) {
        e = "the vision encoder failed: " + vis_enc.last_error();
        return false;
    }
    return true;
}

// ---- the session's side

bool Session::reads_patches() const { return e_.o.vision_in_engine; }

Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, xolotl::model::ImageGrid& grid) {
    if (!e_.o.vision_in_engine) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    xolotl::vision::Image img;
    std::string err;
    if (!xolotl::vision::decode_image(data, bytes, img, err)) return {Status::Error, err};
    const xolotl::vision::Geometry geo = vision_geometry();
    const xolotl::vision::Size sz = xolotl::vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    xolotl::vision::normalize_planar(xolotl::vision::to_canvas(img, sz), planar);
    xolotl::vision::patchify(planar, sz, geo, patches);
    if (Result r = encode_patches(patches, sz.w, sz.h, rows); !r.ok()) return r;
    n_rows = (int) (rows.size() / (size_t) e_.g.n_embd);
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
    return {};
}

Result Session::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    std::string err;
    if (!e_.vis_encode(patches, xolotl::vision::Size{w, h}, rows, err)) return {Status::Error, err};
    return {};
}

void Session::images_done() {
    e_.vis_detach();
    e_.vis_kv_holds.clear();
}

Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, xolotl::model::ImageGrid grid,
                                   const xolotl::model::PrefillCallbacks&) {
    clear_drawn();
    reading_ = true;
    return e_.slot_embeddings(b_, rows, n_rows, pos, grid);
}

}  // namespace xolotl::models::qwen4exp::serve
