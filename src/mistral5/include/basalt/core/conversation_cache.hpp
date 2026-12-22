// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "basalt/core/conversation_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <mutex>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// Monotonic nanoseconds for the value policy's idle-time weight (SavedConversation's parked_at / last_hit).
inline uint64_t conversation_monotonic_ns() {
    return (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
}

/// Locks a range of host memory against the OS paging it out, and releases it.  `lock` answers with the bytes it
/// really locked - fewer than asked when the OS refused part of the range, whose rest then stays ordinary memory -
/// and `unlock` gives back what `lock` was handed for the same range.  Supplied by the code that owns the OS call,
/// as `HostPin` is of the GPU runtime's.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes);
    void (*unlock)(const void* p, size_t bytes);
};

/// The `HostRangeLock` of the OS page lock (`mlock` on Linux, the working-set minimum plus `VirtualLock` on
/// Windows), through the platform helper: a range the OS refuses is ordinary memory, not an error.
extern const HostRangeLock kMlockRange;

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
                for (size_t i = 0; i < p.blocks.size(); ++i) {
                    const Block& c = p.blocks[i];
                    if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
                    if (at == p.blocks.size()) { at = i; continue; }
                    const Block& o = p.blocks[at];
                    const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
                    if (cl != ol ? cl : c.bytes < o.bytes) at = i;
                }
                if (at < p.blocks.size()) {
                    Block& c = p.blocks[at];
                    T* r = static_cast<T*>(c.ptr);
                    const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
                    if (c.bytes >= take && c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                        c.ptr = static_cast<uint8_t*>(c.ptr) + take;
                        c.bytes -= take;
                        p.out[r] = take;
                    } else {
                        if (c.bytes != bytes) p.out[r] = c.bytes;
                        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                    }
                    return r;
                }
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    // No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB
    // checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocator_traits constructs from
    // arguments by placement new itself.
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (in(p.reserved, p.blocks[i].ptr)) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (const auto& r : p.reserved) n += r.second;
        return n;
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        std::mutex mu;
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
    };
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    /// What took the checkpoint: the end of a prompt, a fixed stride inside a long one, or the end of the system prompt.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    /// The turn end where the chain's latest run of exact continuations began (a request that resumed from a
    /// checkpoint, or read from the start): a template that keeps a turn's reasoning while tool calls go on and drops
    /// it once the next user message comes renders that next turn's history the same only up to here.  A slot keeps it
    /// beside its root and latest turn ends.  Not stored by the disk tier.
    bool anchor = false;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity() +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// A shared root alone is not a continuation of the outgoing turn.
inline bool conversation_keeps_latest_turn(const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept) {
    int64_t root = 0, turn = 0;
    for (const auto& c : checkpoints) {
        const int64_t pos = (int64_t) c.ids.size();
        if (pos > kept) return false;
        if (c.source == ConversationCheckpoint::kRoot) root = std::max(root, pos);
        if (c.source == ConversationCheckpoint::kTurnEnd) turn = std::max(turn, pos);
    }
    return turn > root;
}

// The first `kept` tokens of a prompt, which the chain's conversation holds, reach the chain's anchor
// (ConversationCheckpoint::anchor): the next user turn after a run of tool calls whose reasoning the template has since
// dropped.  It continues that conversation from the anchor, though turn ends past it (the tool calls' own) are not on
// its path.
inline bool conversation_keeps_anchor(const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept) {
    for (const auto& c : checkpoints)
        if (c.anchor && c.source == ConversationCheckpoint::kTurnEnd && (int64_t) c.ids.size() <= kept) return true;
    return false;
}

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    /// A draft layer whose pages may hold another sequence's cells below some cell: the first cell they hold as
    /// written (-1: not known; such an image proves no draft window)
    int64_t held_from = -1;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    for (auto& c : checks) {
        const bool whole = c.stage_parts.size() == stages;
        out.complete.push_back(whole);
        if (!whole) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part = std::move(c.stage_parts[k]);
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.stage_parts.clear();
            out.parts[k].push_back(std::move(part));
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): counted against the global
    /// budget like every other park, but kept past the budgeted-park count limit while the budget has room
    bool from_slot = false;
    bool recycle_segments = false; // an untiered park with an interchangeable fresh-capture layout
    // Value-eviction bookkeeping (the RAM tier only): how many requests took it since it first parked, and the
    // monotonic nanoseconds it parked and was last taken (0: never stamped)
    uint64_t hits = 0, parked_at = 0, last_hit = 0;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return n == 0 || std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(c.ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

// The returning request must still follow the shared turn, not just the shared system prompt.
inline bool untiered_shares_turn(const std::vector<ConversationCheckpoint>& outgoing,
                                 const std::vector<ConversationCheckpoint>& incoming,
                                 const std::vector<int32_t>& prompt, const std::vector<ConversationImageKey>& images,
                                 int64_t restored) {
    int64_t root = 0;
    for (const auto* chain : {&outgoing, &incoming})
        for (const auto& c : *chain)
            if (c.source == ConversationCheckpoint::kRoot) root = std::max(root, (int64_t) c.ids.size());
    for (const auto& c : incoming) {
        const int64_t pos = (int64_t) c.ids.size();
        if (c.source != ConversationCheckpoint::kTurnEnd || pos <= root || pos > restored ||
            !conversation_prefix(c, prompt, images)) continue;
        for (const auto& old : outgoing)
            if (old.source == ConversationCheckpoint::kTurnEnd && old.ids == c.ids && old.imgs == c.imgs) return true;
    }
    return false;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots, bool value_eviction = false)
        : budget_(budget), slots_(slots), value_eviction_(value_eviction) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    std::shared_ptr<std::atomic<size_t>> prefault_counter() {
        if (!prefault_reserved_) prefault_reserved_ = std::make_shared<std::atomic<size_t>>(0);
        return prefault_reserved_;
    }
    size_t prefault_bytes() const {
        return prefault_reserved_ ? prefault_reserved_->load() + segment_pool_.bytes() : 0;
    }
    size_t prefault_room() const {
        const size_t held = bytes() + prefault_bytes();
        return held < budget_ ? budget_ - held : 0;
    }
    size_t size() const { return entries_.size(); }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_bytes_; }
    /// First-tier reclaimable bytes: every parked conversation's, idle slots' included - a global accounting lets
    /// the caller shed either kind.  Retained K/V is excluded (the RAM-shed contract).
    size_t evictable_bytes() const { return bytes_; }
    size_t evictions() const { return evictions_; }
    /// Accounted bytes of destroyed parks and retained buffers since the last call, excluding recycled segments
    /// and images moved to the disk tier. A nonzero figure tells the serve path to release its free heap.
    size_t take_freed() { const size_t f = freed_; freed_ = 0; return f; }
    ConversationSegmentPool& segment_pool() { return segment_pool_; }
    const ConversationSegmentPool& segment_pool() const { return segment_pool_; }
    bool has_recyclable_slot() const {
        return std::any_of(entries_.begin(), entries_.end(), [](const auto& image) { return image.recycle_segments; });
    }
    // Full 16 MiB segments drop_untiered_park() will recycle from the sole parked untiered image.
    size_t recyclable_slot_segments() const {
        if (enabled() || spill_ || entries_.size() != 1 || slot_count_ != 1) return 0;
        const auto& image = entries_.front();
        if (!image.from_slot || !image.recycle_segments) return 0;
        size_t n = 0;
        for (const auto& layer : image.kv)
            n += layer.k.full_segments() + layer.v.full_segments() + layer.k_scale.full_segments() +
                 layer.v_scale.full_segments() + layer.pooled.full_segments();
        return n;
    }
    // Segments the untiered prefault pool still needs beyond the recyclable segments already held by the parked slot.
    size_t untiered_prefault_target(size_t full_segments) const {
        const size_t reuse = recyclable_slot_segments();
        return full_segments > reuse ? full_segments - reuse : 0;
    }
    // A replacement capture can supplement its prefaulted pool up to the same limit.
    void recycle_slot(SavedConversation&& image, size_t limit, bool replace_pool = true) {
        if (!image.from_slot || !image.recycle_segments || enabled() || spill_) return;
        image.recycle_segments = false;
        if (replace_pool) { freed_ += segment_pool_.bytes(); segment_pool_.clear(false); }
        const size_t before = segment_pool_.bytes();
        if (limit < ConversationBuffer::segment_bytes || before >= limit) return;
        const size_t image_before = image.bytes();
        for (auto& layer : image.kv) {
            segment_pool_.recycle(layer.k, limit);
            segment_pool_.recycle(layer.v, limit);
            segment_pool_.recycle(layer.k_scale, limit);
            segment_pool_.recycle(layer.v_scale, limit);
            segment_pool_.recycle(layer.pooled, limit);
        }
        const size_t removed = image_before - image.bytes();
        freed_ += removed - std::min(removed, segment_pool_.bytes() - before);
    }
    /// Record reuse for the value policy. Out-of-range indices are ignored.
    void note_hit(size_t index) {
        if (index >= entries_.size()) return;
        entries_[index].hits += 1;
        entries_[index].last_hit = conversation_monotonic_ns();
    }

    /// A parked conversation is the engine's one large host region that nothing else pins: the expert arena and the
    /// checkpoint pool are page-locked, the parked K/V is not, so the OS writes it to swap and a restore pays for
    /// that back in major faults - a GiB a second of them on a box with a full RAM tier.  `rl` locks a parked
    /// image's K/V pages for as long as the image stays parked, and `cap` (or `cap_of`, read again for every park)
    /// is the most bytes held locked at once: the tier's own size is the ceiling, since `budget_` already promises
    /// no more can be parked, and what the machine has to spare can only lower it.  Without a hook nothing is
    /// locked, and a range the OS refuses stays ordinary memory, so a box that cannot afford the lock behaves as it
    /// did.  A ceiling fixed at construction is fixed at the machine's most crowded instant - an engine starting
    /// beside the one it replaces - so a served cache wants `cap_of`, not a number.
    void set_lock(const HostRangeLock* rl, size_t cap) { cap_of_ = [cap] { return cap; }; range_lock_ = rl; }
    /// The same with a callable ceiling, so a numeric `cap` and a lambda pick the right one without a cast.
    template <class CapOf, class = std::enable_if_t<std::is_invocable_r_v<size_t, CapOf>>>
    void set_lock(const HostRangeLock* rl, CapOf&& cap_of) { cap_of_ = std::forward<CapOf>(cap_of); range_lock_ = rl; }
    /// `set_lock` with the OS page lock and the ceiling every serving cache wants, read at each park: the tier's own
    /// size, less whatever `platform::ram_budget()` will not spare right now.  Both places that build a cache for a
    /// served model call this, so the policy is in one spot.  Nothing happens unless the cache is enabled.
    void enable_default_lock();
    /// The bytes of parked K/V page-locked now.
    size_t locked_bytes() const { return locked_; }
    /// Bytes parks have asked to page-lock and not got since startup: the lock cap's leftover or the OS's refusal.
    /// The image parks either way, only slower to bring back; without this count the difference is invisible.
    size_t lock_skipped_bytes() const { return skipped_; }

    // Retain restored K/V (including later split stages) for this session without evicting parked conversations.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const void* owner = nullptr) {
        drop_reuse();
        reuse_owner_ = owner;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}});
        // Retained buffers are admitted into what remains after every park, including idle slots.
        if (enabled() && bytes_ <= budget_ && prefault_bytes() <= budget_ - bytes_ &&
            candidate.bytes() <= budget_ - bytes_ - prefault_bytes()) reuse_ = std::move(candidate);
        else freed_ += candidate.bytes();
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) drop_reuse();
    }
    // Buffers retained for another session are dropped, never passed to this session's capture.
    void drop_reuse_unless(const void* owner) {
        if (owner != reuse_owner_) drop_reuse();
    }
    ConversationKvReuse take_reuse(const void* owner = nullptr) {
        drop_reuse_unless(owner);
        return std::exchange(reuse_, {});
    }
    const ConversationKvReuse* peek_reuse(const void* owner) const {
        return owner == reuse_owner_ && !reuse_.kv.empty() ? &reuse_ : nullptr;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() - slot_count_ < slots_ && prefault_bytes() <= budget_ - held - incoming &&
               accounted_bytes() <= budget_ - held - incoming - prefault_bytes();
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// Index of a budgeted park that can restore the outgoing conversation and its checkpoints.
    /// A longer image needs a checkpoint at the exact live boundary; matching a slice of its tokens is not enough.
    std::optional<size_t> covers_park(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                     const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        if (ids.empty()) return std::nullopt;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.from_slot || e.cvec != cvec || e.live.ids.size() < ids.size()) continue;
            const auto live_key = [&](const ConversationCheckpoint& c) { return c.ids == ids && c.imgs == images; };
            if (!live_key(e.live) && !std::any_of(e.checkpoints.begin(), e.checkpoints.end(), live_key)) continue;
            if (std::all_of(checkpoints.begin(), checkpoints.end(), [&](const ConversationCheckpoint& wanted) {
                    return std::any_of(e.checkpoints.begin(), e.checkpoints.end(), [&](const ConversationCheckpoint& c) {
                        return c.source == wanted.source && c.ids == wanted.ids && c.imgs == wanted.imgs;
                    });
                })) return i;
        }
        return std::nullopt;
    }

    /// Re-park the image found by covers_park without copying its payload or losing its hits.
    size_t refresh_park(size_t index, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                        const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        const auto at = entries_.begin() + (std::ptrdiff_t) index;
        std::rotate(at, at + 1, entries_.end());
        auto& newest = entries_.back();
        newest.parked_at = newest.last_hit = conversation_monotonic_ns();
        return drop_superseded(ids, images, checkpoints, cvec, /*recycle_limit=*/0, /*keep_newest=*/true);
    }

    /// Each parked conversation with no pictures and the control-vector state `cvec`: its live tokens, the model's own
    /// pieces.  A prompt that spells a reply in other pieces is respelled against these before `best` matches it by
    /// ids (Request::respell_prompt); the references hold until the cache next changes.
    template <class F>
    void each_live_ids(bool cvec, F&& f) const {
        for (const auto& e : entries_)
            if (e.cvec == cvec && e.live.imgs.empty() && !e.live.ids.empty()) f(e.live.ids);
    }

    /// `m` reaches its entry through a checkpoint the entry holds a deeper one than: the prompt shares the
    /// conversation's start (a system prompt) and leaves it before its last turn boundary, so it is another
    /// conversation by the rule drop_superseded keeps one by.  A request copies that checkpoint out and the entry
    /// stays parked; a match through the deepest checkpoint, or the live tokens, is the conversation itself.
    bool shares_start_only(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size()) return false;
        for (const auto& c : entries_[m.index].checkpoints)
            if ((int64_t) c.ids.size() > m.tokens) return true;
        return false;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        forget(out);
        return out;
    }

    // Release the old one-slot park before allocating its replacement.
    bool drop_untiered_park(size_t recycle_limit = 0) {
        if (enabled() || spill_ || entries_.size() != 1 || slot_count_ != 1) return false;
        SavedConversation gone = take(0);
        drop_image(gone, recycle_limit, /*replace_pool=*/false);
        ++evictions_;
        return true;
    }

    /// The longest parked conversation `leaves` accepts, out of the cache (an idle slot's or a budgeted one alike);
    /// none when it accepts no entry.
    template<class Fn> std::optional<SavedConversation> take_oldest(Fn leaves) {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (leaves(std::as_const(entries_[i]))) return take(i);
        return std::nullopt;
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // Every parked conversation counts toward the budget, idle slots' included: over it, the oldest leaves
    // first across both kinds (the budgeted ones before the slots'), to the tier below when spilling.
    bool make_room(size_t incoming, size_t held = 0, size_t warm_credit = 0) {
        const size_t warm = prefault_bytes();
        const size_t extra = warm - std::min(warm, warm_credit);
        if (extra > SIZE_MAX - held) return false;
        held += extra;
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        // Retained K/V is optional active storage: dropped FIRST, before any parked conversation is evicted (the
        // RAM-shed contract). Eviction then runs on the same currency admission uses - accounted_bytes(), retained
        // K/V included - so a slot whose K/V was accounted at admission is counted when making room.
        if (accounted_bytes() > budget_ - held - incoming) drop_reuse();
        while (entries_.size() - slot_count_ >= slots_ || accounted_bytes() > budget_ - held - incoming) {
            if (evict_oldest(false)) continue;
            if (evict_oldest(true)) continue;
            break;
        }
        return true;
    }

    /// One park's lock figures, independent of locked pages evicted from other images.
    struct LockFigures {
        size_t locked = 0, skipped = 0;
    };

    /// Whether the RAM tier could hold this slot image after evicting other parks. Warm bytes used by the capture
    /// are already counted as part of the image.
    bool can_fit_slot(size_t incoming, size_t warm_credit = 0) const {
        if (!enabled()) return true;
        const size_t warm = prefault_bytes();
        const size_t extra = warm - std::min(warm, warm_credit);
        return incoming <= budget_ && extra <= budget_ - incoming;
    }

    /// An idle batch slot's conversation, out of VRAM: kept up to `keep` slots when the cache is disabled (the caller
    /// has admitted its RAM), and when the cache is enabled (`conversation-cache-mib > 0`) up to `max(keep, slots_)`
    /// distinct conversations within `budget_` so serial multi-session workflows (e.g. planner/worker hand-offs with
    /// `max-running=1`) keep waiting conversations parked; the longest parked leaves first (to disk when spilling).
    /// With the cache enabled every slot park counts toward the global budget: over it, the oldest parked
    /// conversation leaves first across both kinds (budgeted before slots'), to the tier below when spilling.
    /// What the park's page-lock got, nothing when the image went straight to the tier below.
    LockFigures put_slot(SavedConversation&& image, size_t keep, size_t recycle_limit = 0) {
        const size_t limit = keep == 0 ? 0 : (enabled() ? std::max(keep, slots_) : keep);
        const size_t n = image.bytes();
        image.from_slot = true;
        // Refuse or spill an image which cannot fit before evicting unrelated parks.
        if (limit != 0 && !can_fit_slot(n)) {
            if (spill_) spilled_.push_back(std::move(image));
            return {};
        }
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, recycle_limit);
        if (limit == 0) {   // the slot tier is not kept: the idle slots' own conversations leave, the incoming one with them
            while (slot_count_ > 0 && evict_oldest(true, recycle_limit)) {}
            if (spill_) spilled_.push_back(std::move(image));
            return {};
        }
        // Over the count limit the idle slots' own oldest leaves; over the global budget once this park is added,
        // the oldest parked conversation leaves, the budgeted ones before the slots', to the tier below when spilling.
        // Admission and eviction speak the same currency (accounted_bytes(), retained K/V included): the retained
        // buffers are dropped - never spilled - to make room, and a single image larger than the budget is refused
        // rather than inserted over it, so the budget stays a true bound (both reviewers' cases).
        while (slot_count_ >= limit && evict_oldest(true, recycle_limit)) {}
        // Retained K/V is optional active storage: dropped FIRST, before any parked conversation (the RAM-shed
        // contract). Eviction then runs on accounted_bytes() - the same currency admission uses - so a slot whose
        // K/V was accounted at admission is counted when making room for this park.
        const size_t room = enabled() ? budget_ - n - prefault_bytes() : 0;
        if (enabled() && accounted_bytes() > room) drop_reuse();
        while (enabled() && accounted_bytes() > room) {
            if (evict_oldest(false, recycle_limit)) continue;
            if (evict_oldest(true, recycle_limit)) continue;
            break;
        }
        image.parked_at = image.last_hit = conversation_monotonic_ns();
        entries_.push_back(std::move(image));
        bytes_ += n;
        slot_bytes_ += n;
        ++slot_count_;
        return lock_image(entries_.back(), true);
    }

    /// The caller's own PHYSICAL-RAM admission of a snapshot `need` it knows
    /// and the cache does not: shed the oldest parked conversations, the
    /// budgeted ones first and then the idle slots' (a shared KV pool parks
    /// only those, and its keep rule counts slots, not RAM), until the caller's
    /// recheck passes or the park tier is gone; returns how many were shed.
    /// make_room evicts this way for the CONTAINER budget; without this loop
    /// the RAM gate refuses every new session while every old park stays.
    template <class Fits>
    size_t evict_until_fits(Fits fits) { return evict_until_fits(fits, [] {}); }

    /// With spilling on, evict_oldest only MOVES the park into spilled_ (which otherwise
    /// waits for the RAM guard to drain it), so the RAM this gate is short of comes back
    /// only once drain() hands those parks to the tier below; without that the loop can
    /// empty the park tier and free nothing.
    template <class Fits, class Drain>
    size_t evict_until_fits(Fits fits, Drain drain) {
        size_t n = 0;
        while (!fits()) {
            if (!evict_oldest(false) && !evict_oldest(true)) break;
            ++n;
            if (spill_) drain();
        }
        return n;
    }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept. keep_newest preserves the image being re-parked.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           size_t recycle_limit = 0, bool keep_newest = false) {
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i + size_t(keep_newest) < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec == cvec && deepest && !deepest->ids.empty() && held(*deepest)) {
                SavedConversation gone = std::move(entries_[i]);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                forget(gone);
                drop_image(gone, recycle_limit);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    size_t superseded() const { return superseded_; }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear() {
        const size_t freed = bytes();
        for (const auto& e : entries_) lock_image(e, false);   // a spilled one lives on in spilled_, unlocked
        if (spill_) for (auto& e : entries_) spilled_.push_back(std::move(e));
        else freed_ += bytes_;
        entries_.clear();
        freed_ += segment_pool_.bytes();
        segment_pool_.clear(false);
        bytes_ = 0;
        slot_bytes_ = 0;
        slot_count_ = 0;
        drop_reuse();
        reuse_owner_ = nullptr;
        return freed;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        image.from_slot = false;
        image.parked_at = image.last_hit = conversation_monotonic_ns();   // a re-park after take() keeps `hits`
        entries_.push_back(std::move(image));
        bytes_ += n;
        lock_image(entries_.back(), true);
        return true;
    }

private:
    /// All budgeted and idle-slot parks, plus retained K/V admitted into the remaining space.
    size_t accounted_bytes() const { return bytes_ + reuse_.bytes(); }
    std::shared_ptr<std::atomic<size_t>> prefault_reserved_;
    /// Every K/V range of an image, segment by segment: the buffers a restore copies back into the device.
    template <class Fn>
    static void each_kv_range(const SavedConversation& e, Fn fn) {
        auto layers = [&fn](const std::vector<ConversationKv>& kv) {
            auto one = [&fn](const ConversationBuffer& b) {
                if (b.empty()) return;
                b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { fn(p, n); return true; });
            };
            for (const auto& l : kv) { one(l.k); one(l.v); one(l.k_scale); one(l.v_scale); one(l.pooled); }
        };
        layers(e.kv);
        for (const auto& stage : e.stage_images) layers(stage.kv);
    }
    /// Page-locks an image's K/V, up to `lock_cap_` in total across the parked set, or releases exactly the bytes
    /// that image had locked.  What the OS refuses, or what the cap leaves no room for, stays ordinary memory: the
    /// image is parked the same either way, only slower to bring back - and releasing it asks for no unlock at all.
    /// The return is that image's own lock; releasing one locks nothing, so it comes back empty.
    LockFigures lock_image(const SavedConversation& e, bool on) {
        LockFigures img;
        if (range_lock_ == nullptr) return img;
        if (on) {
            const size_t cap = cap_of_ ? cap_of_() : 0;   // what the tier may hold locked, as the machine stands
            bool refused = false;
            each_kv_range(e, [&](const void* p, size_t n) {
                if (refused || locked_ >= cap) { skipped_ += n; img.skipped += n; return; }
                const size_t ask = std::min(n, cap - locked_);
                const size_t bytes = range_lock_->lock(p, ask);
                skipped_ += n - bytes;
                img.skipped += n - bytes;
                img.locked += bytes;
                if (bytes == 0) {
                    // The OS refused to lock any bytes; stop asking for the rest of this park so a refusal
                    // does not repeat the failing syscall for every chunk.
                    refused = true;
                    return;
                }
                locked_ranges_[p] = bytes;
                locked_ += bytes;
            });
            return img;
        }
        each_kv_range(e, [&](const void* p, size_t) {
            const auto it = locked_ranges_.find(p);
            if (it == locked_ranges_.end()) return;
            range_lock_->unlock(p, it->second);
            locked_ = locked_ > it->second ? locked_ - it->second : 0;
            locked_ranges_.erase(it);
        });
        return img;
    }
    // A retained set destroyed instead of handed back to a session.
    void drop_reuse() { freed_ += reuse_.bytes(); reuse_ = {}; }
    void drop_image(SavedConversation& gone, size_t recycle_limit, bool replace_pool = true) {
        recycle_slot(std::move(gone), recycle_limit, replace_pool);
        freed_ += gone.bytes();
    }
    // Remove an entry's accounting and unlock its ranges on any kind of departure.
    void forget(const SavedConversation& e) {
        lock_image(e, false);
        const size_t n = e.bytes();
        bytes_ -= n;
        if (e.from_slot) { slot_bytes_ -= n; --slot_count_; }
    }
    // Evict the oldest (LRU) or lowest-value entry of the requested kind; false if none exists.
    bool evict_oldest(bool from_slot, size_t recycle_limit = 0) {
        size_t pick = entries_.size();
        double best = 0;
        if (value_eviction_) {
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].from_slot != from_slot) continue;
                const double score = eviction_score(entries_[i]);
                if (pick == entries_.size() || score < best) { pick = i; best = score; }
            }
        } else {
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].from_slot != from_slot) continue;
                pick = i;
                break;
            }
        }
        if (pick == entries_.size()) return false;
        SavedConversation gone = std::move(entries_[pick]);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) pick);
        forget(gone);
        if (spill_) spilled_.push_back(std::move(gone));
        else drop_image(gone, recycle_limit);
        ++evictions_;
        return true;
    }
    /// the value policy's eviction score: expected prefill tokens saved per MiB of RAM kept, damped by idle time
    static double eviction_score(const SavedConversation& e) {
        const double hours = (double) (conversation_monotonic_ns() - e.last_hit) / 3600e9;
        const double weight = (double) (1 + e.hits) / (1.0 + hours);
        const double mib = (double) e.bytes() / (1024.0 * 1024.0);
        return mib > 0 ? weight * (double) e.live.ids.size() / mib : 0;
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, freed_ = 0;
    size_t slot_bytes_ = 0, slot_count_ = 0;
    const HostRangeLock* range_lock_ = nullptr;   // parks K/V out of the OS's reach while it stays parked
    std::function<size_t()> cap_of_;              // the most bytes held locked at once, read at each park
    size_t locked_ = 0;
    size_t skipped_ = 0;
    std::map<const void*, size_t> locked_ranges_;   // what is locked now, by range start: what to hand back
    bool value_eviction_ = false;
    std::deque<SavedConversation> entries_; // oldest first; the value policy removes budgeted entries by score
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    ConversationSegmentPool segment_pool_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
};

} // namespace basalt::core
