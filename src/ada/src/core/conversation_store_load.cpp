// src/core/conversation_store_load.cpp - reading a conversation back from the store: checked files, K/V reads left in their files, load.
#include "xolotl/core/conversation_store.hpp"
#include "conversation_store_format.hpp"

#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>


namespace xolotl::core {

namespace {

// a file of a read, checked: its descriptor, header, section table and block hashes
struct Opened {
    std::string name;
    std::unique_ptr<ReadFd> rf;
    Header h{};
    std::vector<Section> tab;
    std::vector<uint64_t> hashes;
};

using KvSizes = std::vector<std::array<uint64_t, 5>>;

uint64_t kv_size(const KvSizes& sizes, size_t layer, int part) {
    return layer < sizes.size() && part >= 0 && part < 5 ? sizes[layer][(size_t) part] : 0;
}

}  // namespace

// The K/V of a read left in its files: they stay open, and the parts point into their tables, until it is read.
class ConversationStore::KvFileRead final : public ConversationKvRead {
public:
    KvFileRead(ConversationStore& store, std::string name, uint64_t entry_id, std::vector<Opened>&& opened,
               std::vector<Part>&& parts, KvSizes&& sizes)
        : store_(store), name_(std::move(name)), entry_id_(entry_id), opened_(std::move(opened)),
          parts_(std::move(parts)), sizes_(std::move(sizes)) {
        std::lock_guard<std::mutex> lk(store_.mu_);
        for (const auto& f : opened_) ++store_.reading_[f.name];
    }
    ~KvFileRead() override { release(); }
    size_t layers() const override { return sizes_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return kv_size(sizes_, layer, part); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        if (released_) { error = "conversation store: the K/V was read already"; return false; }
        for (Part& p : parts_)
            p.dst = [&sink, layer = p.layer, kind = p.kind, base = p.base](uint64_t o, const uint8_t* src, uint64_t n) {
                return sink(layer, kind, base + o, src, n);
            };
        std::vector<Source> sources;
        for (const auto& f : opened_) sources.push_back({f.rf->fd, &f.hashes});
        uint64_t got = 0;
        size_t bad = SIZE_MAX;
        std::string why;
        const Read end = read_parts(sources, parts_, got, why, bad, store_.read_bufs_);
        release();
        if (end != Read::kDone) {
            error = "conversation store: " + name_ + ": " + why;
            const std::string part = bad > 0 && bad < opened_.size() ? opened_[bad].name : "";
            if (end == Read::kFault) store_.drop_read(name_, entry_id_, part, error);
            return false;
        }
        for (const auto& f : opened_) xolotl::platform::touch_file(store_.dir_ + "/" + f.name);
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.stats_.read_bytes += got;
        return true;
    }

private:
    // closes the files; a removal that waited for them happens now
    void release() {
        if (released_) return;
        released_ = true;
        for (auto& f : opened_) f.rf->close();
        std::lock_guard<std::mutex> lk(store_.mu_);
        for (const auto& f : opened_) {
            auto it = store_.reading_.find(f.name);
            if (it != store_.reading_.end() && --it->second <= 0) store_.reading_.erase(it);
        }
        try {   // (run from the destructor as well: a failed allocation leaves the files to a later pass)
            store_.unlink_unread_locked();
            // the block and state files that waited for it too, once no write is queued or in progress
            if (store_.queue_.empty() && !store_.busy_) store_.gc_locked(0);
        } catch (const std::bad_alloc&) {
        }
    }

    ConversationStore& store_;
    std::string name_;
    uint64_t entry_id_;
    std::vector<Opened> opened_;
    std::vector<Part> parts_;
    KvSizes sizes_;
    bool released_ = false;
};

// The K/V of a read out of the write queue: the image stays in RAM, held here, until it is read.
class ConversationStore::KvQueuedRead final : public ConversationKvRead {
public:
    KvQueuedRead(std::shared_ptr<Job> job, KvSizes&& sizes) : job_(std::move(job)), sizes_(std::move(sizes)) {}
    size_t layers() const override { return sizes_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return kv_size(sizes_, layer, part); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        const auto& kv = job_->image.kv;
        for (size_t i = 0; i < sizes_.size(); ++i) {
            const ConversationBuffer* from[5] = {&kv[i].k, &kv[i].v, &kv[i].k_scale, &kv[i].v_scale, &kv[i].pooled};
            for (int b = 0; b < 5; ++b)
                if (!from[b]->visit(0, sizes_[i][(size_t) b], [&](const uint8_t* p, size_t n, size_t at) {
                        return sink(i, b, at, p, n);
                    })) {
                    error = "conversation store: copying the K/V out of the write queue failed";
                    return false;
                }
        }
        return true;
    }

private:
    std::shared_ptr<Job> job_;
    KvSizes sizes_;
};

// A read of `name` (the entry of `entry_id`) failed a check: the entry goes, with the block or state file `part`
// that did not check out and every conversation on disk that refers to it.  A later entry of the same name is not
// the one read, and stays unless it refers to `part`; the file goes even when the entry read has left the index
// since.
void ConversationStore::drop_read(const std::string& name, uint64_t entry_id, const std::string& part,
                                  std::string& error) {
    if (!part.empty()) error += " (" + part + ")";
    std::lock_guard<std::mutex> lk(mu_);
    if (!part.empty()) {
        xolotl::platform::remove_file(dir_ + "/" + part);
        parts_.erase(part);
    }
    bool dropped_self = false;
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = *entries_[i];
        const bool is_self = e.name == name && e.id == entry_id && !e.job;
        const bool uses_bad = !part.empty() && !e.job && std::find(e.refs.begin(), e.refs.end(), part) != e.refs.end();
        if (is_self || uses_bad) {
            dropped_self = dropped_self || is_self;
            drop_locked(i);
            ++stats_.dropped;
            continue;
        }
        ++i;
    }
    if (!dropped_self) ++stats_.dropped;
    gc_locked(0);
}

bool ConversationStore::load(const Match& m, SavedConversation& out, std::string& error,
                             std::unique_ptr<ConversationKvRead>* kv_read) {
    try {
        return load_checked(m, out, error, kv_read);
    } catch (const std::bad_alloc&) {
        // Windows refuses an allocation once the commit limit is reached, whatever RAM is free: the image is not
        // read, its files stay, and the request reads its prompt.
        out = SavedConversation{};
        if (kv_read) kv_read->reset();
        error = "conversation store: allocation failed";
        return false;
    }
}

bool ConversationStore::load_checked(const Match& m, SavedConversation& out, std::string& error,
                                     std::unique_ptr<ConversationKvRead>* kv_read) {
    std::shared_lock<std::shared_mutex> publication(publish_mu_);   // the files are the indexed ones while they open
    std::shared_ptr<Job> job;
    std::string name;
    uint64_t entry_id = 0;
    Header head{};
    std::vector<Section> table;
    std::vector<int32_t> all_ids, ids;
    std::vector<ConversationImageKey> all_imgs, imgs;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys, blocks;
    std::vector<uint8_t> kinds;
    {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* ep = m.tokens > 0 ? find_entry_locked(m) : nullptr;
        if (ep == nullptr) { error = "conversation store: no such entry"; return false; }
        Entry& e = *ep;
        e.used = ++clock_;
        job = e.job;
        name = e.name;
        entry_id = e.id;
        head = e.head;
        table = e.table;
        all_ids = e.ids;
        all_imgs = e.imgs;
        checks = e.checks;
        check_keys = e.check_keys;
        kinds = e.sources;
        blocks = e.blocks;
    }
    ids.assign(all_ids.begin(), all_ids.begin() + std::min<size_t>(all_ids.size(), (size_t) m.tokens));
    imgs = imgs_below(all_imgs, m.tokens);
    const int64_t P = m.tokens;
    if ((size_t) P != ids.size()) { error = "conversation store: the match is longer than the image"; return false; }
    SavedConversation img;
    img.live.ids = ids;
    img.live.imgs = imgs;
    if (job) {
        // still queued: the parts come out of the image in RAM (the writer only reads it too)
        const SavedConversation& src = job->image;
        KvSizes sizes;
        const int64_t n_ids = (int64_t) src.live.ids.size();
        std::vector<int64_t> lens;
        for (const auto& c : src.checkpoints) lens.push_back((int64_t) c.ids.size());
        const Cut cut = plan_cut(lens, P);
        if (P != n_ids && cut.live < 0) { error = "conversation store: no state at the match"; return false; }
        const ConversationCheckpoint& state = cut.live < 0 ? src.live : src.checkpoints[(size_t) cut.live];
        auto copy_state = [&](const ConversationCheckpoint& from, ConversationCheckpoint& to) {
            to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
        };
        copy_state(state, img.live);
        img.geometry = src.geometry;
        img.layer_lo = src.layer_lo;
        img.layer_hi = src.layer_hi;
        img.cvec = src.cvec;
        if (cut.root >= 0) {
            ConversationCheckpoint root = src.checkpoints[(size_t) cut.root];
            root.used = 0;
            img.checkpoints.push_back(std::move(root));
        }
        if (cut.live >= 0) {
            ConversationCheckpoint at;
            at.ids = img.live.ids;
            at.imgs = img.live.imgs;
            at.source = state.source;
            copy_state(state, at);
            img.checkpoints.push_back(std::move(at));
        }
        const int64_t ib = std::max<int64_t>(1, row_cells_);
        for (const ConversationKv& kv : src.kv) {
            ConversationKv k;
            k.format = kv.format; k.heads = kv.heads; k.head_dim = kv.head_dim; k.page_size = kv.page_size;
            k.idx_dim = kv.idx_dim;
            k.held_from = kv.held_from;
            if (kv.page_size > 0 && P > std::numeric_limits<int64_t>::max() - (kv.page_size - 1)) {
                error = "conversation store: K/V cell count overflows";
                return false;
            }
            k.cells = kv.page_size > 0 ? (P + kv.page_size - 1) / kv.page_size * kv.page_size : 0;
            k.pooled_rows = kv.pooled_rows > 0 ? P / ib + 1 : 0;
            const ConversationBuffer* from[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            sizes.emplace_back();
            for (int b = 0; b < 5; ++b) {
                const uint64_t n = kv_part_bytes((uint32_t) (kK + b), from[b]->size(), kv.cells, kv.pooled_rows,
                                                 k.cells, k.pooled_rows);
                if (n > from[b]->size()) { error = "conversation store: K/V shorter than the match"; return false; }
                sizes.back()[(size_t) b] = n;
                if (kv_read) continue;
                to[b]->resize_for_overwrite(n);
                to[b]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) { return from[b]->read(p, at, c); });
            }
            img.kv.push_back(std::move(k));
        }
        if (kv_read) *kv_read = std::make_unique<KvQueuedRead>(job, std::move(sizes));
        out = std::move(img);
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.restored;
        return true;
    }
    // the files of the read: the conversation's, then each block and state file it needs
    std::vector<Opened> opened;
    opened.reserve(3 + blocks.size());   // no reallocation: parts point into the tables
    auto fail = [&](const std::string& why, size_t bad) {
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + name + ": " + why;
        drop_read(name, entry_id, bad > 0 && bad < opened.size() ? opened[bad].name : "", error);
        return false;
    };
    auto open_file = [&](const std::string& fname, uint32_t kind, uint64_t key) -> bool {
        Opened f;
        f.name = fname;
        const std::string path = dir_ + "/" + fname;
        f.rf = std::make_unique<ReadFd>(path);
        uint64_t file_bytes = 0;
        std::string why;
        const bool ok = f.rf->fd >= 0 && xolotl::platform::file_size(path, file_bytes) &&
                        read_index(f.rf->fd, file_bytes, f.h, f.tab, f.hashes, why) && f.h.identity == identity_ &&
                        f.h.file_kind == kind && f.h.key == key;
        opened.push_back(std::move(f));
        if (!ok) error = why.empty() ? "a file of the read does not check out" : why;
        return ok;
    };
    if (!open_file(name, kConversationFile, head.key)) return fail(error, SIZE_MAX);
    const Header h = opened[0].h;
    if (std::memcmp(&h, &head, sizeof h) != 0) return fail("changed on disk", SIZE_MAX);
    const Cut cut = plan_cut(checks, P);
    if (P != h.n_ids && cut.live < 0) return fail("no state at the match", SIZE_MAX);
    std::copy(std::begin(h.geometry), std::end(h.geometry), img.geometry.begin());
    img.layer_lo = h.layer_lo;
    img.layer_hi = h.layer_hi;
    img.cvec = h.cvec != 0;
    const bool cvec = h.cvec != 0;
    // a block or state file checks out against the token prefix it belongs to as well as its bytes
    auto open_part = [&](char kind, uint64_t key, int64_t prefix_tokens, int64_t position) -> bool {
        if (!open_file(part_name(identity_, kind, key), kind == 'b' ? kBlockFile : kStateFile, key)) return false;
        const Opened& f = opened.back();
        const uint64_t prefix = key_of(all_ids.data(), (size_t) prefix_tokens, all_imgs, cvec);
        if (f.h.prefix_key != prefix || f.h.position != position ||
            content_key(f.tab, f.hashes, prefix) != key) {
            error = "its bytes or its tokens do not match its key";
            return false;
        }
        return true;
    };
    // the root, and the state at the match: the live one, and a checkpoint of the chain too
    ConversationCheckpoint root, at;
    if (cut.root >= 0) {
        root.ids.assign(ids.begin(), ids.begin() + checks[(size_t) cut.root]);
        root.imgs = imgs_below(imgs, checks[(size_t) cut.root]);
    }
    std::vector<Part> parts;
    auto state_field = [](ConversationCheckpoint& c, uint32_t kind) -> CheckpointBytes& {
        switch (kind) {
            case kGdn: return c.state_a;
            case kPle: return c.state_b;
            case kTails: return c.state_c;
            case kDead: return c.state_d;
            default: return c.state_e;
        }
    };
    auto read_state = [&](size_t file, uint32_t index, ConversationCheckpoint& c) -> bool {
        uint8_t seen = 0;
        for (const Section& s : opened[file].tab) {
            if (s.kind < kGdn || s.kind > kBlockPos || s.index != index) continue;
            const uint8_t bit = (uint8_t) (1u << (s.kind - kGdn));
            if (seen & bit) return false;
            seen |= bit;
            CheckpointBytes& d = state_field(c, s.kind);
            d.resize(s.bytes);
            parts.push_back({file, &s, s.bytes, [&d](uint64_t o, const uint8_t* p, uint64_t n) {
                                 std::memcpy(d.data() + o, p, n);
                                 return true;
                             }});
        }
        return true;
    };
    if (cut.live < 0) {
        bool live = false;
        for (const Section& s : opened[0].tab) live = live || (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive);
        if (!live) return fail("no state at the match", SIZE_MAX);
        if (!read_state(0, kLive, img.live)) return fail("duplicate state section", SIZE_MAX);
    }
    else {
        if (!open_part('s', check_keys[(size_t) cut.live], checks[(size_t) cut.live], checks[(size_t) cut.live]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, img.live)) return fail("duplicate state section", opened.size() - 1);
    }
    if (cut.root >= 0) {
        if (!open_part('s', check_keys[(size_t) cut.root], checks[(size_t) cut.root], checks[(size_t) cut.root]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, root)) return fail("duplicate state section", opened.size() - 1);
    }
    // the K/V: each layer's shapes and rates, then its bytes from the blocks below the tail and from the tail
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t B = h.block_cells;
    if (h.n_blocks > 0) {
        if (B <= 0) return fail("blocks of no size", SIZE_MAX);
        if (B % ib != 0 || (int64_t) blocks.size() != h.n_blocks) return fail("inconsistent blocks", SIZE_MAX);
        if (h.n_blocks > std::numeric_limits<int64_t>::max() / B) return fail("inconsistent blocks", SIZE_MAX);
    }
    const int64_t tail_from = h.n_blocks > 0 ? h.n_blocks * B : 0;
    if (tail_from > h.n_ids || (size_t) h.n_ids != all_ids.size()) return fail("inconsistent blocks", SIZE_MAX);
    img.kv.resize((size_t) h.n_kv);
    std::vector<int64_t> kv_cells((size_t) h.n_kv, -1), kv_rows((size_t) h.n_kv, -1);
    std::vector<Rate> rates((size_t) h.n_kv);
    std::vector<uint8_t> rated((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind == kKvHead) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            ConversationKv& k = img.kv[s.index];
            k.format = (int) s.meta[0];
            k.heads = s.meta[2]; k.head_dim = s.meta[3]; k.page_size = s.meta[4]; k.idx_dim = s.meta[6];
            kv_cells[s.index] = s.meta[1];
            kv_rows[s.index] = s.meta[5];
            if (k.page_size <= 0 || s.meta[1] < tail_from || s.meta[5] < 0 || k.idx_dim < 0 || s.meta[7] < 0 ||
                P > std::numeric_limits<int64_t>::max() - (k.page_size - 1)) {
                return fail("bad K/V extents", SIZE_MAX);
            }
            k.held_from = s.meta[7] - 1;
            k.cells = (P + k.page_size - 1) / k.page_size * k.page_size;
            k.pooled_rows = s.meta[5] > 0 ? P / ib + 1 : 0;
            if (k.cells > s.meta[1] || k.pooled_rows > s.meta[5]) return fail("K/V shorter than the match", SIZE_MAX);
        } else if (s.kind == kKvRate) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0)
                return fail("bad K/V rates", SIZE_MAX);
            Rate& r = rates[s.index];
            for (int b = 0; b < 4; ++b) r.cell[b] = (uint64_t) s.meta[b];
            r.row = (uint64_t) s.meta[4];
            rated[s.index] = 1;
        }
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        if (kv_cells[(size_t) i] < 0 || !rated[(size_t) i]) return fail("a K/V layer without its shapes", SIZE_MAX);
    // Compute destination buffer sizes and validate every block/tail section before allocating K/V buffers (none are
    // allocated when the K/V stays in its files).
    std::vector<std::array<ConversationBuffer*, 5>> dsts((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> want_bytes((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> covered_bytes((size_t) h.n_kv);
    for (int64_t i = 0; i < h.n_kv; ++i) {
        ConversationKv& k = img.kv[(size_t) i];
        const Rate& r = rates[(size_t) i];
        dsts[(size_t) i] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        covered_bytes[(size_t) i] = {0, 0, 0, 0, 0};
        for (int b = 0; b < 4; ++b) {
            if (!mul_u64(r.cell[b], (uint64_t) k.cells, want_bytes[(size_t) i][(size_t) b]))
                return fail("K/V size overflows", SIZE_MAX);
        }
        if (!mul_u64(r.row, (uint64_t) k.pooled_rows, want_bytes[(size_t) i][4]))
            return fail("K/V size overflows", SIZE_MAX);
    }
    std::vector<Part> kv_parts;
    // `kind`'s bytes of layer `i` in [from_unit, to_unit) (cells, or pooled rows) of the destination: the start of a
    // section of `file` that begins at unit `from_unit`
    auto take = [&](size_t file, const Section& s, int64_t i, int kind, int64_t from_unit, int64_t to_unit) -> bool {
        const Rate& r = rates[(size_t) i];
        const uint64_t unit = kind < 4 ? r.cell[kind] : r.row;
        if (to_unit <= from_unit || unit == 0) return true;
        uint64_t need = 0, base = 0;
        if (!mul_u64((uint64_t) (to_unit - from_unit), unit, need) ||
            !mul_u64((uint64_t) from_unit, unit, base) || need > s.bytes) {
            return false;
        }
        const uint64_t total = want_bytes[(size_t) i][(size_t) kind];
        if (base > total || need > total - base) return false;
        uint64_t next_covered = 0;
        if (!add_u64(covered_bytes[(size_t) i][(size_t) kind], need, next_covered) || next_covered > total) return false;
        covered_bytes[(size_t) i][(size_t) kind] = next_covered;
        ConversationBuffer* d = dsts[(size_t) i][(size_t) kind];
        if (kv_read) {
            kv_parts.push_back({file, &s, need, nullptr, (size_t) i, kind, base});
            return true;
        }
        parts.push_back({file, &s, need, [d, base](uint64_t o, const uint8_t* p, uint64_t c) {
                             return d->visit(base + o, c, [&](uint8_t* q, size_t m2, size_t at) {
                                 std::memcpy(q, p + (at - base - o), m2);
                                 return true;
                             });
                         }});
        return true;
    };
    for (int64_t b = 0; b < h.n_blocks; ++b) {
        // whether the match reaches into this block (cells, or the pooled row past the last whole one)
        const int64_t c0 = b * B;
        bool needed = false;
        for (int64_t i = 0; i < h.n_kv; ++i) {
            const ConversationKv& k = img.kv[(size_t) i];
            needed = needed || c0 < k.cells || (k.pooled_rows > 0 && c0 / ib < k.pooled_rows);
        }
        if (!needed) break;
        if (!open_part('b', blocks[(size_t) b], (b + 1) * B, b)) return fail(error, opened.size() - 1);
        const size_t file = opened.size() - 1;
        const Opened& f = opened[file];
        if (f.h.n_kv != h.n_kv || f.h.block_cells != B) return fail("a block of another shape", file);
        std::vector<uint8_t> seen_block((size_t) h.n_kv, 0);
        for (const Section& s : f.tab) {
            if (s.kind < kK || s.kind > kPooled || s.index >= (uint32_t) h.n_kv) return fail("a block of another shape", file);
            const int64_t i = s.index;
            const int kind = (int) (s.kind - kK);
            const uint8_t bit = (uint8_t) (1u << kind);
            if (seen_block[(size_t) i] & bit) return fail("a block of another shape", file);
            seen_block[(size_t) i] |= bit;
            const ConversationKv& k = img.kv[(size_t) i];
            const Rate& r = rates[(size_t) i];
            uint64_t expect = 0;
            const bool expect_ok = kind < 4 ? mul_u64(r.cell[kind], (uint64_t) B, expect)
                                            : mul_u64(r.row, (uint64_t) (B / ib), expect);
            const bool ok = expect_ok && s.bytes == expect &&
                            (kind < 4 ? take(file, s, i, kind, c0, std::min<int64_t>(k.cells, c0 + B))
                                      : take(file, s, i, kind, c0 / ib, std::min<int64_t>(k.pooled_rows, (c0 + B) / ib)));
            if (!ok) return fail("a block of another shape", file);
        }
    }
    std::vector<uint8_t> seen_tail((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind < kK || s.kind > kPooled) continue;
        if (s.index >= (uint32_t) h.n_kv) return fail("K/V data before its layer", SIZE_MAX);
        const int64_t i = s.index;
        const int kind = (int) (s.kind - kK);
        const uint8_t bit = (uint8_t) (1u << kind);
        if (seen_tail[(size_t) i] & bit) return fail("K/V sizes do not line up", SIZE_MAX);
        seen_tail[(size_t) i] |= bit;
        const ConversationKv& k = img.kv[(size_t) i];
        const bool ok = kind < 4 ? take(0, s, i, kind, tail_from, k.cells) : take(0, s, i, kind, tail_from / ib, k.pooled_rows);
        if (!ok) return fail("K/V sizes do not line up", SIZE_MAX);
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        for (int kind = 0; kind < 5; ++kind)
            if (covered_bytes[(size_t) i][(size_t) kind] != want_bytes[(size_t) i][(size_t) kind])
                return fail("K/V sections do not cover the match", SIZE_MAX);
    if (!kv_read)
        for (int64_t i = 0; i < h.n_kv; ++i)
            for (int kind = 0; kind < 5; ++kind)
                dsts[(size_t) i][(size_t) kind]->resize_for_overwrite(want_bytes[(size_t) i][(size_t) kind]);
    uint64_t read = 0;
    size_t bad = SIZE_MAX;
    std::vector<Source> sources;
    for (const auto& f : opened) sources.push_back({f.rf->fd, &f.hashes});
    const Read end = read_parts(sources, parts, read, error, bad, read_bufs_);
    if (end == Read::kStopped) {   // no read buffer: the files are as good as they were and stay
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + name + ": " + error;
        return false;
    }
    if (end != Read::kDone) return fail(error, bad);
    auto source_of = [&](int j) {
        return j >= 0 && (size_t) j < kinds.size() ? (ConversationCheckpoint::Source) kinds[(size_t) j]
                                                      : ConversationCheckpoint::kTurnEnd;
    };
    root.source = source_of(cut.root);
    at.source = source_of(cut.live);
    if (cut.root >= 0) img.checkpoints.push_back(std::move(root));
    if (cut.live >= 0) {
        at.ids = img.live.ids;
        at.imgs = img.live.imgs;
        at.state_a = img.live.state_a; at.state_b = img.live.state_b; at.state_c = img.live.state_c; at.state_d = img.live.state_d;
        at.state_e = img.live.state_e;
        img.checkpoints.push_back(std::move(at));
    }
    out = std::move(img);
    if (kv_read) {
        *kv_read = std::make_unique<KvFileRead>(*this, name, entry_id, std::move(opened), std::move(kv_parts),
                                                std::move(want_bytes));
    } else {
        for (auto& f : opened) {
            f.rf->close();
            xolotl::platform::touch_file(dir_ + "/" + f.name);
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (Entry* e = find_entry_locked(m)) e->mtime = xolotl::platform::file_time_now();   // touched above
    ++stats_.restored;
    if (kv_read && *kv_read) ++stats_.kv_in_files;   // its K/V came to no image: a ConversationKvRead hands it over
    stats_.read_bytes += read;
    return true;
}

}  // namespace xolotl::core
