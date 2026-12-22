// src/core/conversation_store_write.cpp - writing a conversation into the store: entries, put, the writer thread and the container writes.
#include "basalt/core/conversation_store.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>


namespace basalt::core {

// ------------------------------------------------------------------------------------------------ writing

namespace {

using Checks = std::vector<const ConversationCheckpoint*>;

// The same live prefix can be saved with different checkpoint boundaries or kinds.
std::string snapshot_name(uint64_t identity, uint64_t key, const Checks& checks) {
    for (const auto* c : checks) {
        const uint64_t boundary[] = {c->ids.size(), (uint64_t) c->source};
        key = conversation_store_hash(boundary, sizeof boundary, key);
    }
    return conversation_name(identity, key);
}

Checks refs_of(const std::vector<ConversationCheckpoint>& v) {
    Checks r;
    for (const auto& c : v) r.push_back(&c);
    return r;
}

// Whether a conversation can be stored: live tokens, and checkpoints that are prefixes of them with their pictures.
bool storable(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, const Checks& checks) {
    if (ids.empty()) return false;
    for (const ConversationCheckpoint* c : checks)
        if (c->ids.empty() || c->ids.size() > ids.size() || !std::equal(c->ids.begin(), c->ids.end(), ids.begin()) ||
            c->imgs != imgs_below(imgs, (int64_t) c->ids.size()) || !c->stage_parts.empty())
            return false;
    return true;
}

// The live end a reply past the last checkpoint: stored as of that checkpoint (the next turn goes on from there; a
// reply sent back as it was is read again), whose state file then stands in for the live state.  The tokens it is
// stored with, or 0 when the live end is stored.
size_t stored_end(const std::vector<int32_t>& ids, const Checks& checks) {
    size_t deepest = 0;
    for (const ConversationCheckpoint* c : checks) deepest = std::max(deepest, c->ids.size());
    return deepest >= 2 && deepest < ids.size() && ids.size() - deepest <= (size_t) kLiveSlack ? deepest : 0;
}

}  // namespace

// The entry of a conversation of `bytes`, not indexed yet: what its indexing allocates, allocated.
std::unique_ptr<ConversationStore::Entry> ConversationStore::entry_of(const ConversationSource& c, uint64_t bytes) const {
    auto e = std::make_unique<Entry>();
    e->key = key_of(*c.ids, *c.imgs, c.cvec);
    e->name = snapshot_name(identity_, e->key, c.checkpoints);
    e->bytes = bytes;
    e->cvec = c.cvec;
    e->ids = *c.ids;
    e->imgs = *c.imgs;
    for (const ConversationCheckpoint* k : c.checkpoints) {
        e->checks.push_back((int64_t) k->ids.size());
        e->sources.push_back((uint8_t) k->source);
    }
    return e;
}

// Indexes `e`.  With room for one more entry reserved, nothing here allocates.
ConversationStore::Entry& ConversationStore::place_locked(std::unique_ptr<Entry> e) {
    ++revision_;
    e->used = ++clock_;
    e->mtime = basalt::platform::file_time_now();
    e->id = ++next_id_;
    entries_.push_back(std::move(e));
    return *entries_.back();
}

// A rewrite replaces only the same snapshot. Other checkpoint sets still serve older branches.
void ConversationStore::drop_previous_locked(const Entry& fresh, bool keep_file) {
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& old = *entries_[i];
        if (&old != &fresh && old.mine && old.name == fresh.name) {
            drop_locked(i, keep_file);
            return;
        }
    }
}

bool ConversationStore::put(SavedConversation&& image, uint64_t queue_cap) {
    if (!open_ || !image.stage_images.empty()) return false;
    const Checks checks = refs_of(image.checkpoints);
    if (!storable(image.live.ids, image.live.imgs, checks)) return false;
    if (const size_t end = stored_end(image.live.ids, checks); end > 0) {
        image.live.ids.resize(end);
        image.live.imgs = imgs_below(image.live.imgs, (int64_t) end);
        image.live.state_a = {};
        image.live.state_b = {};
        image.live.state_c = {};
        image.live.state_d = {};
        image.live.state_e = {};
    }
    const uint64_t bytes = image.bytes();
    if (!within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    std::unique_lock<std::mutex> lk(mu_);
    if (const uint64_t queued = queue_bytes_ + writing_bytes_; !conversation_queue_takes(queued, bytes, queue_cap)) {
        lk.unlock();
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %zu tokens (%llu MiB) is not written "
                          "to disk: %llu MiB still wait for the writer, whose queue holds %llu MiB "
                          "(--conversation-cache-disk-queue-mib)", image.live.ids.size(),
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queued >> 20),
                          (unsigned long long) (queue_cap >> 20));
        return false;
    }
    // Refuse without draining the LRU when even the reclaimable files cannot fund the incoming image.
    // Otherwise trim the LRU before queuing; a write or read in progress cannot be evicted.
    if (const uint64_t counted = counted_bytes_locked(); counted > budget_ - bytes) {
        if (projected_budget_locked(bytes, counted)) evict_locked(bytes);
        const uint64_t have = counted_bytes_locked();
        if (have > budget_ - bytes) {
            ++refused_budget_;
            const bool say = !over_said_.exchange(true);
            lk.unlock();
            if (say)
                basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to "
                                  "disk: the folder holds %llu MiB of %llu MiB and no eviction can make room "
                                  "(--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                                  (unsigned long long) (have >> 20), (unsigned long long) (budget_ >> 20));
            return false;
        }
    }
    auto job = std::make_shared<Job>();
    job->image = std::move(image);
    auto fresh = entry_of(image_source(job->image), bytes);
    Entry& e = place_locked(std::move(fresh));
    drop_previous_locked(e, false);
    job->key = e.key;
    job->name = e.name;
    job->bytes = bytes;
    e.job = job;
    queue_.push_back(job);
    queue_bytes_ += bytes;
    cv_.notify_all();
    return true;
}

uint64_t ConversationStore::write_bytes(size_t tokens) {
    // the write buffer, the files' tables (a hash per MiB, a section per part), the tokens as stored and as indexed
    return kStage + (2ull << 20) + (uint64_t) tokens * 8;
}

bool ConversationStore::may_take(uint64_t bytes) const {
    // a write from the source holds no image in the writer's queue, so the queue's cap does not apply to it
    return bytes <= budget_ && fits(bytes, std::numeric_limits<uint64_t>::max());
}

namespace {
thread_local const ConversationStore* t_writing = nullptr;   // the store whose write() runs on this thread
}

bool ConversationStore::writing_here() const {
    return t_writing == this;
}

bool ConversationStore::write(const ConversationSource& src, std::string& error,
                              const std::function<void()>& progress) try {
    if (!open_ || !src.ids || !src.imgs) { error = "conversation store: nothing to write"; return false; }
    // from its own progress it would wait for write_mu_, which it holds or will take next
    if (writing_here()) { error = "conversation store: a write is in progress on this thread"; return false; }
    struct Here {
        const ConversationStore* was;
        ~Here() { t_writing = was; }
    } here{t_writing};
    t_writing = this;
    // what put() stores of an image: its checkpoints, and the live end as of the last one when it is a reply
    // past it
    ConversationSource img = src;
    if (!storable(*src.ids, *src.imgs, img.checkpoints)) {
        error = "conversation store: its checkpoints are not prefixes of it";
        return false;
    }
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    if (const size_t end = stored_end(*src.ids, img.checkpoints); end > 0) {
        ids.assign(src.ids->begin(), src.ids->begin() + (std::ptrdiff_t) end);
        imgs = imgs_below(*src.imgs, (int64_t) end);
        img.ids = &ids;
        img.imgs = &imgs;
        img.live = {};
    }
    Job job;
    job.key = key_of(*img.ids, *img.imgs, img.cvec);
    job.name = snapshot_name(identity_, job.key, img.checkpoints);
    job.bytes = img.bytes();
    if (job.bytes > budget_) {   // the eviction after it would remove it again
        char text[160];
        std::snprintf(text, sizeof text, "conversation store: %.2f GiB of state do not fit the %.2f GiB budget",
                      (double) job.bytes / 1073741824.0, (double) budget_ / 1073741824.0);
        error = text;
        return false;
    }
    if (progress) {
        const auto note = [&progress](ConversationBytes& b) {
            if (!b.read) return;
            b.read = [read = std::move(b.read), &progress](uint64_t o, uint8_t* d, uint64_t n) {
                progress();
                return read(o, d, n);
            };
        };
        for (auto& part : img.live) note(part);
        for (auto& layer : img.kv)
            for (auto& part : layer.parts) note(part);
    }
    {   // after a write in progress on the writer thread, before the queued ones
        std::lock_guard<std::mutex> lk(mu_);
        ++direct_waiting_;
    }
    std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
    while (!wl.try_lock_for(std::chrono::seconds(1)))
        if (progress) progress();
    uint64_t revision = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        --direct_waiting_;
        if (!projected_budget_locked(job.bytes, counted_bytes_locked())) {
            ++refused_budget_;
            cv_.notify_all();
            error = "conversation store: the disk budget has no room for the write";
            return false;
        }
        revision = revision_;
        active_write_ = &job;
    }
    // The conversation file stays beside its name until it has been checked: the index and the files it names are
    // as they were while this can still fail.  What a write that is not published holds goes whichever way it ends.
    std::string staged;
    struct End {
        ConversationStore& st;
        Job& job;
        const std::string& staged;
        bool published = false;
        ~End() {
            // a failed allocation here leaves the files to a later pass
            try {
                if (!published && !staged.empty()) basalt::platform::remove_file(staged);
            } catch (const std::bad_alloc&) {
            }
            std::lock_guard<std::mutex> lk(st.mu_);
            st.active_write_ = nullptr;
            if (!published) {
                st.release_locked(job.held);
                ++st.stats_.dropped;
            }
            try {
                if (st.queue_.empty()) st.gc_locked(0);
                st.unlink_unread_locked();
            } catch (const std::bad_alloc&) {
            }
            basalt::platform::unlock_file(st.writer_lock_);
            st.cv_.notify_all();
        }
    } end{*this, job, staged};
    uint64_t wrote = 0, whole = 0, file_bytes = 0;
    std::string why;
    Header head{};
    std::vector<Section> table;
    bool ok = write_now(job, img, wrote, whole, why, &staged);
    if (ok) {
        ReadFd rf(staged);
        std::vector<uint64_t> hashes;
        ok = rf.fd >= 0 && basalt::platform::file_size(staged, file_bytes) &&
             read_index(rf.fd, file_bytes, head, table, hashes, why);
        if (!ok && why.empty()) why = "cannot read " + staged;
    }
    // its entry before the file takes its name: from there to the index taking it, nothing allocates
    std::unique_ptr<Entry> fresh;
    if (ok) {
        fresh = entry_of(img, file_bytes);
        fresh->head = head;
        fresh->table = std::move(table);
        fresh->blocks = std::move(job.blocks);
        fresh->check_keys = std::move(job.check_keys);
    }
    std::unique_lock<std::shared_mutex> publication(publish_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    DirLock dl(*this);
    stats_.written_bytes += wrote;
    if (ok && revision != revision_) {
        ok = false;
        why = "the index changed during the write";
    }
    if (ok) {
        entries_.reserve(entries_.size() + 1);
        // what the budget keeps once it has evicted every other conversation: this one's files against the whole
        // budget — the queued images count against it too, and files larger than it are not put in place
        std::vector<std::string> held = job.held;
        std::sort(held.begin(), held.end());
        held.erase(std::unique(held.begin(), held.end()), held.end());
        uint64_t kept = file_bytes;
        for (const std::string& name : held)
            if (auto it = parts_.find(name); it != parts_.end()) kept += it->second.bytes;
        if (kept > budget_) {   // its eviction would follow every other one's
            char text[160];
            std::snprintf(text, sizeof text, "its files, %.2f GiB, do not fit the %.2f GiB budget",
                          (double) kept / 1073741824.0, (double) budget_ / 1073741824.0);
            ok = false;
            why = text;
        }
    }
    if (ok && !basalt::platform::rename_replace(staged, dir_ + "/" + job.name)) {
        ok = false;
        why = "cannot replace " + job.name;
    }
    if (ok) {
        fresh->refs = std::move(job.held);
        Entry& e = place_locked(std::move(fresh));
        const uint64_t entry_id = e.id;
        end.published = true;
        active_write_ = nullptr;
        ++stats_.written;
        ++stats_.streamed;   // the caller-thread path: no image of it was ever in RAM
        stats_.streamed_bytes += wrote;
        stats_.whole_bytes += whole;
        try {   // indexed: an allocation that fails from here leaves the rest to a later write's eviction
            drop_previous_locked(e, true);
            evict_locked();
        } catch (const std::bad_alloc&) {
        }
        ok = std::any_of(entries_.begin(), entries_.end(), [&](const auto& k) { return k->id == entry_id; });
        if (!ok) why = "the budget did not hold it: evicted as it was written";
    }
    if (!ok) error = "conversation store: " + why;
    return ok;
} catch (const std::bad_alloc&) {
    error = "conversation store: allocation failed";
    return false;
}

void ConversationStore::writer() {
    for (;;) {
        std::shared_ptr<Job> job;
        // one write at a time: a write() holds the files until it has finished, and one that waits goes first
        std::unique_lock<std::timed_mutex> wl(write_mu_, std::defer_lock);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || (!queue_.empty() && direct_waiting_ == 0); });
            if (queue_.empty()) return;   // stop_ with nothing left
            lk.unlock();
            wl.lock();
            lk.lock();
            if (queue_.empty()) {   // dropped meanwhile
                idle_.notify_all();
                continue;
            }
            if (direct_waiting_ > 0 && !stop_) continue;
            job = std::move(queue_.front());
            queue_.pop_front();
            queue_bytes_ -= job->bytes;
            writing_bytes_ = job->bytes;
            active_write_ = job.get();
            busy_ = true;
        }
        std::string why;
        uint64_t wrote = 0, whole = 0;
        const bool ok = write_now(*job, image_source(job->image), wrote, whole, why, nullptr);
        if (!ok) basalt::log::warn("basalt serve", "conversation cache: %s", why.c_str());
        std::unique_lock<std::mutex> lk(mu_);
        writing_bytes_ = 0;
        active_write_ = nullptr;
        stats_.written_bytes += wrote;
        Entry* mine = nullptr;
        for (auto& e : entries_) if (e->job == job) mine = e.get();
        if (mine == nullptr) {
            // dropped while it was being written: the file is nobody's
            if (ok) basalt::platform::remove_file(dir_ + "/" + job->name);
            release_locked(job->held);
        } else if (!ok) {
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
            release_locked(job->held);
            ++stats_.dropped;
        } else {
            // the index switches to the file: header and table as written
            std::string why2;
            ReadFd rf(dir_ + "/" + job->name);
            uint64_t file_bytes = 0;
            std::vector<uint64_t> hashes;
            if (rf.fd >= 0 && basalt::platform::file_size(dir_ + "/" + job->name, file_bytes) &&
                read_index(rf.fd, file_bytes, mine->head, mine->table, hashes, why2)) {
                mine->bytes = file_bytes;
                mine->blocks = job->blocks;
                mine->check_keys = job->check_keys;
                mine->refs = std::move(job->held);
                mine->job.reset();
                ++stats_.written;
                over_said_ = false;
                queue_said_ = false;
                stats_.whole_bytes += whole;
            } else {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
                rf.close();
                basalt::platform::remove_file(dir_ + "/" + job->name);
                release_locked(job->held);
                ++stats_.dropped;
            }
        }
        if (queue_.empty()) gc_locked(0);   // between bursts: the files the writes left behind
        evict_locked();
        unlink_unread_locked();
        basalt::platform::unlock_file(writer_lock_);
        lk.unlock();
        job.reset();   // its image's RAM is free before a flush returns
        lk.lock();
        busy_ = false;
        idle_.notify_all();
    }
}

// Writes `job` from `src`; false with the reason when the volume is short of room or the write failed.
bool ConversationStore::write_now(Job& job, const ConversationSource& src, uint64_t& wrote, uint64_t& whole,
                                  std::string& why, std::string* staged) {
    const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir_);
    if (free_bytes >= kSpaceFloor && job.bytes <= free_bytes - kSpaceFloor)
        return write_job(job, src, wrote, whole, why, staged);
    char text[512];
    std::snprintf(text, sizeof text, "%s has %.1f GiB free, not written (%.1f GiB image, %.0f GiB kept free)",
                  dir_.c_str(), (double) free_bytes / 1073741824.0, (double) job.bytes / 1073741824.0,
                  (double) kSpaceFloor / 1073741824.0);
    why = text;
    return false;
}

// `staged`: the conversation file is left written under a temporary name, given there, for the caller to put in place.
bool ConversationStore::write_job(Job& job, const ConversationSource& img, uint64_t& wrote, uint64_t& whole,
                                  std::string& error, std::string* staged) {
    for (const ConversationKvSource& kv : img.kv)   // the head section keeps held_from + 1, 0 when not known
        if (kv.held_from < -1 || kv.held_from == std::numeric_limits<int64_t>::max()) {
            error = "conversation store: a K/V layer's held cell is out of range";
            return false;
        }
    const std::vector<int32_t>& ids = *img.ids;
    const std::vector<ConversationImageKey>& imgs = *img.imgs;
    const int64_t n_ids = (int64_t) ids.size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    // each layer's bytes per cell and per pooled row; whole blocks need every layer's buffers to divide evenly
    std::vector<Rate> rates(img.kv.size());
    bool blocky = !img.kv.empty() && kBlockCells % ib == 0;
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        for (int k = 0; k < 4; ++k) {
            const uint64_t size = kv.parts[(size_t) k].size;
            rates[i].cell[k] = kv.cells > 0 ? size / (uint64_t) kv.cells : 0;
            if (kv.cells <= 0 || size % (uint64_t) kv.cells) blocky = false;
        }
        const uint64_t pooled = kv.parts[4].size;
        rates[i].row = kv.pooled_rows > 0 ? pooled / (uint64_t) kv.pooled_rows : 0;
        if ((kv.pooled_rows > 0 && pooled % (uint64_t) kv.pooled_rows) || (kv.pooled_rows == 0 && pooled != 0))
            blocky = false;
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < n_ids ||
            (kv.pooled_rows > 0 && kv.pooled_rows < n_ids / ib))
            blocky = false;
    }
    const int64_t nb = blocky ? n_ids / kBlockCells : 0;
    const int64_t tail_from = nb * kBlockCells;
    Aligned stage(kStage);
    if (!stage.p) { error = "no write buffer"; return false; }
    // One process writes at a time: from here until the index has the conversation (the caller then lets go), no other
    // removes a file this one finds there.
    {
        basalt::platform::FileLock taken;
        if (!basalt::platform::lock_file(dir_ + "/" + kWriterName, taken)) {
            error = "cannot lock the conversation store for writing";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        writer_lock_ = taken;
        DirLock dl(*this);
        refresh_locked();
    }
    // A part file (block or state): named by its prefix and bytes; written unless it is there already.
    auto part = [&](char kind, Srcs& srcs, Header h, uint64_t& key) -> bool {
        number_blocks(srcs);
        std::vector<uint64_t> hashes;
        if (!hash_srcs(srcs, stage, hashes)) {
            error = "cannot read the state to write";
            return false;
        }
        key = content_key(table_of(srcs), hashes, h.prefix_key);
        const std::string name = part_name(identity_, kind, key);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(name);
            job.held.push_back(name);
            if (it != parts_.end()) {   // there (or being written by this job): one more reference
                ++it->second.refs;
                whole += it->second.bytes;
                return true;
            }
            PartFile& p = parts_[name];
            p.refs = 1;
            p.mtime = basalt::platform::file_time_now();
        }
        h.identity = identity_;
        h.key = key;
        h.cvec = img.cvec ? 1 : 0;
        std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
        h.layer_lo = img.layer_lo;
        h.layer_hi = img.layer_hi;
        uint64_t file_bytes = 0;
        const std::string path = dir_ + "/" + name, tmp = temp_path(path);
        auto unnamed = [&] {   // not written: the name goes, or a later write takes the file for there
            std::lock_guard<std::mutex> lk(mu_);
            parts_.erase(name);
            job.held.pop_back();
        };
        bool placed = false;
        try {
            placed = write_container(tmp, h, srcs, &hashes, stage, file_bytes, error) && place(tmp, path, error);
        } catch (const std::bad_alloc&) {
            unnamed();
            throw;
        }
        if (!placed) {
            unnamed();
            return false;
        }
        wrote += file_bytes;
        whole += file_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        parts_[name].bytes = file_bytes;
        return true;
    };
    // the K/V blocks below the tail
    job.blocks.clear();
    const uint64_t prefix_seed = img.cvec ? 1 : 2;
    Xxh64Stream prefix_stream(prefix_seed);
    for (int64_t b = 0; b < nb; ++b) {
        Srcs srcs;
        const int64_t c0 = b * kBlockCells;
        prefix_stream.update(ids.data() + c0, (size_t) kBlockCells * sizeof(int32_t));
        for (size_t i = 0; i < img.kv.size(); ++i) {
            const ConversationKvSource& kv = img.kv[i];
            for (int k = 0; k < 5; ++k) {
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t base = unit * (uint64_t) (k < 4 ? c0 : c0 / ib);
                const uint64_t n = unit * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
                add(srcs, kK + k, (uint32_t) i, n, kv.parts[(size_t) k], base);
            }
        }
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kBlockFile;
        h.prefix_key = key_from_ids_hash(prefix_stream.digest(), (size_t) (c0 + kBlockCells), imgs);
        h.n_kv = (int64_t) img.kv.size();
        h.block_cells = kBlockCells;
        h.position = b;
        uint64_t key = 0;
        if (!part('b', srcs, h, key)) return false;
        job.blocks.push_back(key);
    }
    // the checkpoints' states
    job.check_keys.clear();
    Xxh64Stream ck_stream(prefix_seed);
    size_t ck_hashed = 0;
    for (const ConversationCheckpoint* c : img.checkpoints) {
        Srcs srcs;
        add_state(srcs, state_bytes(*c), 0);
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kStateFile;
        if (c->ids.size() >= ck_hashed) {
            ck_stream.update(ids.data() + ck_hashed, (c->ids.size() - ck_hashed) * sizeof(int32_t));
            ck_hashed = c->ids.size();
            h.prefix_key = key_from_ids_hash(ck_stream.digest(), ck_hashed, imgs);
        } else {
            h.prefix_key = key_of(ids.data(), c->ids.size(), imgs, img.cvec);
        }
        h.n_ids = 0;
        h.position = (int64_t) c->ids.size();
        uint64_t key = 0;
        if (!part('s', srcs, h, key)) return false;
        job.check_keys.push_back(key);
    }
    // the conversation file: tokens, pictures, the live state, the checkpoints, the K/V shapes and its tail
    Srcs srcs;
    srcs.reserve(16 + img.checkpoints.size() + img.kv.size() * 7);
    add(srcs, kIds, 0, ids.size() * 4, host_bytes(ids.data(), ids.size() * 4));
    add(srcs, kImgs, 0, imgs.size() * sizeof(ConversationImageKey),
        host_bytes(imgs.data(), imgs.size() * sizeof(ConversationImageKey)));
    bool live_checked = false;   // a checkpoint at the live end: its state file holds the live state
    for (const ConversationCheckpoint* c : img.checkpoints)
        live_checked = live_checked || (int64_t) c->ids.size() == n_ids;
    if (!live_checked) add_state(srcs, img.live, kLive);
    for (size_t j = 0; j < img.checkpoints.size(); ++j) {
        Section& s = add(srcs, kCheck, (uint32_t) j, 0);
        s.meta[0] = (int64_t) img.checkpoints[j]->ids.size();
        s.meta[1] = (int64_t) img.checkpoints[j]->imgs.size();
        s.meta[2] = (int64_t) job.check_keys[j];
        s.meta[3] = (int64_t) img.checkpoints[j]->source;
    }
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKvSource& kv = img.kv[i];
        Section& s = add(srcs, kKvHead, (uint32_t) i, 0);
        const int64_t meta[8] = {kv.format, kv.cells, kv.heads, kv.head_dim, kv.page_size, kv.pooled_rows, kv.idx_dim,
                                 kv.held_from + 1};
        std::copy(meta, meta + 8, s.meta);
        Section& r = add(srcs, kKvRate, (uint32_t) i, 0);
        for (int k = 0; k < 4; ++k) r.meta[k] = (int64_t) rates[i].cell[k];
        r.meta[4] = (int64_t) rates[i].row;
        r.meta[5] = kv.cells;
        for (int k = 0; k < 5; ++k) {
            const ConversationBytes& buf = kv.parts[(size_t) k];
            // with no blocks the rates are not needed: the whole buffer is the tail
            const uint64_t base = nb == 0 ? 0 : (k < 4 ? rates[i].cell[k] * (uint64_t) tail_from
                                                       : rates[i].row * (uint64_t) (tail_from / ib));
            const uint64_t n = buf.size > base ? buf.size - base : 0;
            add(srcs, kK + k, (uint32_t) i, n, buf, base);
        }
    }
    add(srcs, kRefs, 0, job.blocks.size() * 8, host_bytes(job.blocks.data(), job.blocks.size() * 8));
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kConversationFile;
    h.identity = identity_;
    h.key = job.key;
    std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
    h.layer_lo = img.layer_lo;
    h.layer_hi = img.layer_hi;
    h.cvec = img.cvec ? 1 : 0;
    h.n_ids = n_ids;
    h.n_imgs = (int64_t) imgs.size();
    h.n_checks = (int64_t) img.checkpoints.size();
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = nb > 0 ? kBlockCells : 0;
    h.n_blocks = nb;
    uint64_t conv_bytes = 0;
    const std::string path = dir_ + "/" + job.name, tmp = temp_path(path);
    if (!write_container(tmp, h, srcs, nullptr, stage, conv_bytes, error)) return false;
    if (staged) {
        *staged = tmp;
    } else {   // placed under the directory's lock: another process's removal sees it or does not run meanwhile
        std::lock_guard<std::mutex> lk(mu_);
        DirLock dl(*this);
        if (!place(tmp, path, error)) return false;
    }
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

}  // namespace basalt::core
