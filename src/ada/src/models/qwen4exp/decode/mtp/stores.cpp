#include "xolotl/core/device_copy.hpp"
#include "xolotl/core/vmm.hpp"
#include "common.hpp"

#include <cstring>

namespace xolotl::core {

using namespace mtp_detail;

int MtpDrafter::kv_layout(KvArr* out) const {
    const xolotl::kernels::QsaShapes s = shapes_of(*g_);
    const uint64_t rows = (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const uint64_t hd = (uint64_t) s.head_dim;
    if (st_.kv_hybrid) return 0;
    if (st_.kv_q4) {
        const uint64_t q4 = rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        out[0] = {st_.k_q4, q4};
        out[1] = {st_.v_q4, q4};
        return 2;
    }
    if (st_.kv_int8) {
        const uint64_t sc = rows * (hd / xolotl::kernels::KV_Q8_GROUP) * 2;
        out[0] = {st_.k_q, rows * hd};
        out[1] = {st_.v_q, rows * hd};
        out[2] = {st_.k_scale, sc};
        out[3] = {st_.v_scale, sc};
        return 4;
    }
    out[0] = {st_.k_pool, rows * hd * 2};
    out[1] = {st_.v_pool, rows * hd * 2};
    return 2;
}

MtpDrafter::StoreLayout MtpDrafter::store_layout(const ModelGeometry& g, int64_t max_cells, int64_t cells, int max_t, int64_t window) {
    const xolotl::kernels::QsaShapes s = shapes_of(g);
    const uint64_t rows = (uint64_t) s.n_head_kv * (uint64_t) s.page_size, hd = (uint64_t) s.head_dim;
    // the drafter's state format (load: K8V4 and K8V5 draft as INT8), the arrays kv_layout lays side by side in a page
    const bool q4 = qsa_kv_fp4(), int8 = qsa_kv_int8() || qsa_kv_hybrid() || qsa_kv_k8v5();
    StoreLayout l;
    if (q4) l.page_bytes = 2 * rows * xolotl::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    else if (int8) l.page_bytes = 2 * rows * hd + 2 * rows * (hd / xolotl::kernels::KV_Q8_GROUP) * 2;
    else l.page_bytes = 2 * rows * hd * 2;
    const int64_t n_pages = (max_cells + s.page_size - 1) / s.page_size;   // the state's pages (kv_plan)
    const bool windowed = window > 0 && window < max_cells;
    const int64_t ring = windowed ? (window + kStoreRollback + 4 * (int64_t) max_t + 64 + s.page_size - 1) / s.page_size + 1 : n_pages;
    const int64_t pages = cells < 0 ? n_pages : std::min<int64_t>(n_pages, (cells + s.page_size - 1) / s.page_size);
    l.pages = std::min(pages, ring);
    l.page_cells = s.page_size;
    l.ahead = 4 * (int64_t) max_t + 64 + 2 * s.page_size;
    return l;
}

bool MtpDrafter::view_stores_possible(int64_t max_cells, int64_t window, int stores) {
    return stores >= 2 && (window <= 0 || window >= max_cells) && (qsa_kv_int8() || qsa_kv_hybrid() || qsa_kv_k8v5()) &&
           !qsa_kv_fp4() && xolotl::core::vmm::supported() && xolotl::core::vmm::granularity() > 0;
}

uint64_t MtpDrafter::store_floor_bytes(const ModelGeometry& g, int64_t max_cells, int64_t cells, int max_t, int64_t window, uint64_t gran,
                                       int64_t positions, bool view) {
    const StoreLayout l = store_layout(g, max_cells, cells, max_t, window);
    if (view) {
        const auto s = shapes_of(g);
        const uint64_t code = (uint64_t) s.n_head_kv * s.page_size * s.head_dim;
        const uint64_t scale = code / xolotl::kernels::KV_Q8_GROUP * 2;
        return 2 * (KvArena::array_bytes(code, 0, l.pages, l.page_cells, l.ahead, gran, positions) +
                    KvArena::array_bytes(scale, 0, l.pages, l.page_cells, l.ahead, gran, positions));
    }
    return l.page_bytes ? KvArena::array_bytes(l.page_bytes, 0, l.pages, l.page_cells, l.ahead, gran, positions) : 0;
}

uint64_t MtpDrafter::stores_bytes(const ModelGeometry& g, int64_t max_cells, int64_t cells, int stores, int max_t, int64_t window) {
    if (stores <= 0) return 0;
    const uint64_t gran = KvArena::map_granularity();
    const int64_t every = int64_t{1} << 40;   // past any ring: load maps a store's every page (map(max_cells()))
    return (uint64_t) stores * store_floor_bytes(g, max_cells, cells, max_t, window, gran, every,
                                                view_stores_possible(max_cells, window, stores)) +
           store_floor_bytes(g, max_cells, -1, max_t, window, gran, every);
}

uint64_t MtpDrafter::store_floor_bytes(int id, uint64_t gran, int64_t positions) const {
    if (store_arena(id) == nullptr) return 0;
    const int64_t cells = id < n_stores_ && (size_t) id < store_cells_.size() ? store_cells_[(size_t) id] : -1;
    return store_floor_bytes(*g_, st_.n_pages * shapes_of(*g_).page_size, cells, max_t_, window_, gran, positions, in_place(id));
}

uint64_t MtpDrafter::working_floor_bytes(uint64_t gran, int64_t positions) const {
    if (st_.kv_arena == nullptr) return 0;
    return qsa_kv_floor_bytes(*g_, st_.n_pages * shapes_of(*g_).page_size, 1, false, gran, positions, true, -1);
}

int64_t MtpDrafter::store_mapped(int id) const {
    const KvArena* a = store_arena_[(size_t) id];
    if (in_place(id))   // codes and scales back with the sequence
        return (int64_t) std::min<uint64_t>({a->mapped_bytes(0) / view_pb_[0], a->mapped_bytes(1) / view_pb_[1],
                                             a->mapped_bytes(2) / view_pb_[2], a->mapped_bytes(3) / view_pb_[3],
                                             (uint64_t) store_ring_[(size_t) id]});
    return store_ps_ ? (int64_t) std::min<uint64_t>(a->mapped_bytes() / store_ps_, (uint64_t) store_ring_[(size_t) id]) : 0;
}

void MtpDrafter::note_cells(int64_t lo, int64_t hi, bool wrote) {
    hi = std::min(hi, st_.max_cells);
    if (hi <= lo) return;
    if (dirty_hi_ <= dirty_lo_) { dirty_lo_ = lo; dirty_hi_ = hi; }
    else { dirty_lo_ = std::min(dirty_lo_, lo); dirty_hi_ = std::max(dirty_hi_, hi); }
    if (store_hi_.empty()) return;
    // the sequence ends where its latest write ends; a write that starts well below the end (another prompt, a
    // rolled-back turn) starts it again there, past the cells a window writes ahead of its position
    int64_t& end = store_hi_[(size_t) cur_];
    end = lo + 4 * (int64_t) max_t_ + 64 < end ? hi : std::max(end, hi);
    const size_t c = (size_t) cur_;
    if (wrote) store_lo_[c] = held_from(store_lo_[c], lo, hi, store_ring_[c], store_pages_[c], shapes_of(*g_).page_size);
}

void MtpDrafter::restored_main(int64_t cells, int64_t held) {
    if (dead_) return;
    if (!store_lo_.empty()) store_lo_[(size_t) n_stores_] = restored_held_from(held, cells);
}

bool MtpDrafter::copy_pages(int to, bool to_work, int from, bool from_work, int64_t a, int64_t b, const KvArr* lay,
                            int na) {
    // the working state holds every page in place, or its ring (`block % n_slots`), which reaches as
    // far back as any store (load)
    const int64_t work_ring = st_.kv_mode == 2 ? st_.n_slots : 0;
    // a side's page p of array i: the working state's pages are contiguous per array, a store's one range, page-major
    auto at = [&](int id, bool work, int i, int64_t p) {
        const int64_t ring = work ? work_ring : store_ring_[(size_t) id];
        const int64_t q = ring > 0 ? p % ring : p;
        return work ? (uint8_t*) lay[i].p + (uint64_t) q * lay[i].page_bytes : store_at(id, i, q);
    };
    auto pitch = [&](int id, bool work, int i) { return (size_t) (work ? lay[i].page_bytes : store_pitch(id, i)); };
    auto run = [&](int id, bool work, int64_t p) {   // pages from p before that side's ring wraps
        const int64_t ring = work ? work_ring : store_ring_[(size_t) id];
        return ring > 0 ? ring - p % ring : b - p;
    };
    for (int64_t p = a; p < b;) {
        const int64_t n = std::min({b - p, run(to, to_work, p), run(from, from_work, p)});
        for (int i = 0; i < na; ++i)
            if (cudaMemcpy2DAsync(at(to, to_work, i, p), pitch(to, to_work, i), at(from, from_work, i, p), pitch(from, from_work, i),
                                  (size_t) lay[i].page_bytes, (size_t) n, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess)
                return false;
        p += n;
    }
    return true;
}

bool MtpDrafter::spill() {
    if (!view_ && dirty_hi_ > dirty_lo_) {   // the written pages go back to the sequence that held them, as far as its ring reaches
        KvArr lay[4];
        const int na = kv_layout(lay);
        const int64_t ps = shapes_of(*g_).page_size;
        const size_t c = (size_t) cur_;
        const int64_t pg1 = std::min<int64_t>({store_pages_[c], (std::min(dirty_hi_, store_hi_[c]) + ps - 1) / ps, store_mapped(cur_) < store_ring_[c] ? store_mapped(cur_) : INT64_MAX});
        if (!copy_pages(cur_, false, cur_, true, std::max<int64_t>(dirty_lo_ / ps, pg1 - store_ring_[c]), pg1, lay, na))
            return false;
    }
    dirty_lo_ = dirty_hi_ = 0;
    return true;
}

bool MtpDrafter::view_holds(int id, int64_t lo) const {
    // the store's own cells reach `lo`: none below it left to another sequence's bytes
    return in_place(id) && store_lo_[(size_t) id] <= 0 && store_hi_[(size_t) id] >= lo;
}

bool MtpDrafter::view_ok(int id, int64_t lo, int64_t hi) const {
    if (!view_holds(id, lo)) return false;
    const int64_t ps = shapes_of(*g_).page_size;
    hi = std::min(hi, st_.max_cells);
    // what the call writes is backed and inside the store's pages (a page past them would wrap onto its first)
    return hi <= store_ring_[(size_t) id] * ps && store_mapped(id) * ps >= hi;
}

bool MtpDrafter::enter_view(int id, std::string& err) {
    if (view_ && id == cur_) return true;
    const OnDevice on_device(device_);
    if (!spill()) { err = "mtp: spilling the working K/V failed"; return false; }
    if (cudaMemcpyAsync(st_.page_table, view_tabs_ + (size_t) (id + 1) * (size_t) st_.n_pages, (size_t) st_.n_pages * 4,
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: pointing the draft K/V at a store failed";
        return false;
    }
    view_ = true;
    cur_ = id;
    return true;
}

bool MtpDrafter::use_store(int id, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (work_holds(id)) return true;
    if (id < 0 || id > n_stores_) { err = "mtp: no such K/V store"; return false; }
    const OnDevice on_device(device_);
    KvArr lay[4];
    const int na = kv_layout(lay);
    const int64_t ps = shapes_of(*g_).page_size;
    if (view_) {   // the sequence held in place is in its store already: st_'s table back to the working K/V
        if (cudaMemcpyAsync(st_.page_table, view_tabs_, (size_t) st_.n_pages * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: pointing the draft K/V back at its working pages failed";
            return false;
        }
        view_ = false;
        dirty_lo_ = dirty_hi_ = 0;
    }
    if (!spill()) { err = "mtp: spilling the working K/V failed"; return false; }
    // the new sequence's last pages: all its window reads
    const int64_t n1 = std::min<int64_t>({store_pages_[(size_t) id], (store_hi_[(size_t) id] + ps - 1) / ps, store_mapped(id) < store_ring_[(size_t) id] ? store_mapped(id) : INT64_MAX});
    if (!copy_pages(id, true, id, false, std::max<int64_t>(0, n1 - store_ring_[(size_t) id]), n1, lay, na)) {
        err = "mtp: swapping the K/V failed";
        return false;
    }
    cur_ = id;
    dirty_lo_ = dirty_hi_ = 0;
    if (cudaGetLastError() != cudaSuccess) { err = "mtp: swapping the K/V failed"; return false; }
    return true;
}

bool MtpDrafter::can_copy_store(int from, int64_t cells) const {
    if (dead_ || from < 0 || (size_t) from >= store_lo_.size()) return false;
    const size_t f = (size_t) from;
    const int64_t ps = shapes_of(*g_).page_size;
    const int64_t pages = (cells + ps - 1) / ps;
    if (pages > store_pages_[f] || store_mapped(from) < std::min(pages, store_ring_[f])) return false;
    int64_t low = store_lo_[f];
    if (const int64_t end = kept_end(from); end >= 0)
        low = held_from(low, pend_cell0_[f], std::min(end, st_.max_cells), store_ring_[f], store_pages_[f], ps);
    return store_span(cells, low, ps, window_, 0).ok;
}

bool MtpDrafter::copy_store(int from, int to, int64_t cells, std::string& err, bool held) {
    if (dead_) { err = kDeadMsg; return false; }
    if (n_stores_ == 0 || from == to) return true;
    if (from < 0 || from > n_stores_ || to < 0 || to > n_stores_) { err = "mtp: no such K/V store"; return false; }
    if (!flush(from, err)) return false;
    pend_tok_[(size_t) to].clear();
    const OnDevice on_device(device_);
    KvArr lay[4];
    const int na = kv_layout(lay);
    const int64_t ps = shapes_of(*g_).page_size;
    const int64_t n1 = std::min<int64_t>({store_pages_[(size_t) from], store_pages_[(size_t) to], (cells + ps - 1) / ps,
                                          work_holds(from) || store_mapped(from) >= store_ring_[(size_t) from] ? INT64_MAX : store_mapped(from),
                                          work_holds(to) || store_mapped(to) >= store_ring_[(size_t) to] ? INT64_MAX : store_mapped(to)});
    // the last pages both sides keep (a store its ring, the working state all)
    const int64_t keep = std::min(work_holds(from) ? n1 : store_ring_[(size_t) from], work_holds(to) ? n1 : store_ring_[(size_t) to]);
    int64_t first = std::max<int64_t>(0, n1 - keep);
    if (held) {   // a sequence past `cells` keeps only its last ring of pages (the working state a store's ring back)
        if (cells > n1 * ps) { err = "mtp: the copy's draft cells are not backed"; return false; }
        const StoreSpan s = store_span(cells, store_lo_[(size_t) from], ps, window_, keep);
        if (!s.ok) { err = "mtp: the source sequence's draft window has left its store"; return false; }
        first = s.first;   // the pages below are never read: the window starts above them
    }
    if (!copy_pages(to, work_holds(to), from, work_holds(from), first, n1, lay, na)) {
        err = "mtp: copying the K/V failed";
        return false;
    }
    if (work_holds(to)) note_cells(0, cells);
    store_hi_[(size_t) to] = std::min<int64_t>({cells, st_.max_cells, store_pages_[(size_t) to] * ps});
    store_lo_[(size_t) to] = std::max(first * ps, store_lo_[(size_t) from]);   // the pages copied, as the source held them
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: copying the K/V failed"; return false; }
    return true;
}

bool MtpDrafter::save_store(int id, int64_t cells, ConversationKv& out, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (n_stores_ == 0) return conversation_kv_save(out, st_, *g_, cells, false, err);
    if (id < 0 || id > n_stores_) { err = "mtp: no such K/V store"; return false; }
    const int prev = cur_;
    if (!pend_tok_[(size_t) id].empty()) {
        // its deferred rows are computed in the working state; the sequence there comes back whole within its ring
        note_cells(0, store_hi_[(size_t) prev], false);
        if (!flush(id, err)) return false;
    }
    // the image comes from the host copy, which a ring shares with every sequence: the one it holds puts its pages
    // back first (another sequence's come from its store, below)
    if (work_holds(id) && !ring_to_host(err)) return false;
    if (!conversation_kv_save(out, st_, *g_, cells, false, err)) return false;
    {
        const int64_t ps = shapes_of(*g_).page_size, ring = store_ring_[(size_t) id];
        const int64_t n1 = std::min<int64_t>({store_pages_[(size_t) id], (cells + ps - 1) / ps, store_mapped(id) < ring ? store_mapped(id) : INT64_MAX});
        out.held_from = image_held_from(store_lo_[(size_t) id], !work_holds(id), n1, ring, ps);
    }
    if (!work_holds(id)) {   // the pages the store keeps, over the working state's
        const OnDevice on_device(device_);
        KvArr lay[4];
        const int na = kv_layout(lay);
        ConversationBuffer* dst[4] = {&out.k, &out.v, &out.k_scale, &out.v_scale};
        const int64_t ps = shapes_of(*g_).page_size, ring = store_ring_[(size_t) id];
        const int64_t n1 = std::min<int64_t>({store_pages_[(size_t) id], (cells + ps - 1) / ps, store_mapped(id) < ring ? store_mapped(id) : INT64_MAX});
        for (int64_t p = std::max<int64_t>(0, n1 - ring); p < n1;) {
            const int64_t n = std::min(n1 - p, ring - p % ring);
            for (int i = 0; i < na; ++i) {
                const size_t off = (size_t) ((uint64_t) p * lay[i].page_bytes);
                const uint64_t pb = lay[i].page_bytes;
                if (!dst[i]->visit(off, (size_t) ((uint64_t) n * pb), [&](uint8_t* q, size_t m, size_t at) {
                        // bytes [at - off, at - off + m) of the run's pages
                        for (size_t done = 0; done < m;) {
                            const size_t rel = at - off + done, pg = rel / pb, in = rel % pb, w = std::min<size_t>(pb - in, m - done);
                            if (xolotl::core::device_copy(q + done, store_at((int) id, i, p % ring + (int64_t) pg) + in, w,
                                                          cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                            done += w;
                        }
                        return true;
                    })) {
                    err = "mtp: saving the K/V failed";
                    return false;
                }
            }
            p += n;
        }
    }
    return cur_ == prev || use_store(prev, err);
}

bool MtpDrafter::store_source(int id, int64_t cells, ConversationKvSource& out, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (n_stores_ == 0) return conversation_kv_source(out, st_, *g_, cells, false, err);
    if (id < 0 || id > n_stores_) { err = "mtp: no such K/V store"; return false; }
    const int prev = cur_;
    if (!pend_tok_[(size_t) id].empty()) {
        // its deferred rows are computed in the working state, which then goes back to the sequence it held
        note_cells(0, store_hi_[(size_t) prev]);
        if (!flush(id, err) || !use_store(prev, err)) return false;
        // the readers copy on other streams than the one those rows and page copies run on
        const OnDevice on_device(device_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
    }
    // The sequence is read from its own store, which keeps the pages a window reads: its pages go back there, and the
    // working state (a whole K/V, or the ring over the host copy that every sequence shares) moves to another
    // sequence, which the windows do anyway.
    if (cur_ == id && !use_store(id == n_stores_ ? 0 : n_stores_, err)) return false;
    if (!conversation_kv_source(out, st_, *g_, cells, false, err)) return false;
    KvArr lay[4];
    const int na = kv_layout(lay);
    const int64_t ps = shapes_of(*g_).page_size, ring = store_ring_[(size_t) id];
    const int64_t n1 = std::min<int64_t>({store_pages_[(size_t) id], (cells + ps - 1) / ps, store_mapped(id) < ring ? store_mapped(id) : INT64_MAX});
    // The pages below the store's ring are past the drafter's window and read as zeros, which no window changes; a tail
    // the store has not mapped is read from the working state, where the windows write.
    out.shared = n1 < (cells + ps - 1) / ps;
    out.held_from = image_held_from(store_lo_[(size_t) id], true, n1, ring, ps);   // as save_store: its store is not the working state
    const int64_t below = std::max<int64_t>(0, n1 - ring);
    for (int i = 0; i < na; ++i) {
        ConversationBytes& part = out.parts[(size_t) i];
        if (const uint64_t z = (uint64_t) below * lay[i].page_bytes; z > 0)
            part.read = [read = std::move(part.read), z](uint64_t o, uint8_t* d, uint64_t n) {
                const uint64_t k = o < z ? std::min(n, z - o) : 0;
                std::memset(d, 0, (size_t) k);
                return k == n || read(o + k, d + k, n - k);
            };
        part = conversation_bytes_over_ring(std::move(part), store_at(id, i, 0), lay[i].page_bytes, store_pitch(id, i), ring, below, n1);
        part.read = [read = std::move(part.read), device = device_](uint64_t o, uint8_t* d, uint64_t n) {
            const OnDevice on_device(device);
            return read(o, d, n);
        };
    }
    return true;
}

bool MtpDrafter::ring_to_host(std::string& err) {
    if (st_.kv_mode != 2 || n_stores_ == 0) return true;
    const OnDevice on_device(device_);
    const xolotl::kernels::QsaShapes s = shapes_of(*g_);
    const size_t c = (size_t) cur_;
    const int64_t n1 = std::min<int64_t>(store_pages_[c], (store_hi_[c] + s.page_size - 1) / s.page_size);
    xolotl::kernels::kv_ring_save(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_),
                                  std::max<int64_t>(0, n1 - store_ring_[c]), n1, st_.n_slots, s, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: saving the draft ring failed"; return false; }
    return true;
}

bool MtpDrafter::kv_state_for_store(int id, QsaState*& out, std::string& err) {
    if (!use_store(id, err)) return false;
    out = &st_;
    return true;
}


}
