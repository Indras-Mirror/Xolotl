// src/core/conversation_store_format.cpp - the conversation store container format: file names and keys, the section table, writing a container, reading its index and parts.
#include "conversation_store_format.hpp"

#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <system_error>
#include <thread>


namespace xolotl::core {

namespace {

constexpr uint64_t P1 = 11400714785074694791ull;
constexpr uint64_t P2 = 14029467366897019727ull;
constexpr uint64_t P3 = 1609587929392839161ull;
constexpr uint64_t P4 = 9650029242287828579ull;
constexpr uint64_t P5 = 2870177450012600261ull;

inline uint64_t load64(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline uint32_t load32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline uint64_t round1(uint64_t acc, uint64_t in) noexcept {
    return std::rotl(acc + in * P2, 31) * P1;
}
inline uint64_t merge(uint64_t acc, uint64_t v) noexcept {
    return (acc ^ round1(0, v)) * P1 + P4;
}
inline uint64_t finalize(uint64_t h, const uint8_t* p, size_t rem) noexcept {
    while (rem >= 8) {
        h = std::rotl(h ^ round1(0, load64(p)), 27) * P1 + P4;
        p += 8;
        rem -= 8;
    }
    if (rem >= 4) {
        h = std::rotl(h ^ static_cast<uint64_t>(load32(p)) * P1, 23) * P2 + P3;
        p += 4;
        rem -= 4;
    }
    while (rem > 0) {
        h = std::rotl(h ^ static_cast<uint64_t>(*p) * P5, 11) * P1;
        ++p;
        --rem;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

// Consumes full 32-byte XXH64 stripes (2x unrolled for 64-byte iterations), advancing `p` and `rem`.
inline const uint8_t* consume_stripes(const uint8_t* p, size_t& rem,
                                      uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d) noexcept {
    uint64_t v1 = a, v2 = b, v3 = c, v4 = d;
    const uint8_t* const end = p + rem;
    if (rem >= 64) {
        const uint8_t* const limit64 = end - 64;
        do {
            v1 = round1(v1, load64(p));
            v2 = round1(v2, load64(p + 8));
            v3 = round1(v3, load64(p + 16));
            v4 = round1(v4, load64(p + 24));
            v1 = round1(v1, load64(p + 32));
            v2 = round1(v2, load64(p + 40));
            v3 = round1(v3, load64(p + 48));
            v4 = round1(v4, load64(p + 56));
            p += 64;
        } while (p <= limit64);
        rem = static_cast<size_t>(end - p);
    }
    if (rem >= 32) {
        v1 = round1(v1, load64(p));
        v2 = round1(v2, load64(p + 8));
        v3 = round1(v3, load64(p + 16));
        v4 = round1(v4, load64(p + 24));
        p += 32;
        rem -= 32;
    }
    a = v1;
    b = v2;
    c = v3;
    d = v4;
    return p;
}

// a segmented buffer's bytes: in place where a piece lies in one segment
ConversationBytes buffer_bytes(const ConversationBuffer& buf) {
    ConversationBytes b;
    b.size = buf.size();
    b.read = [&buf](uint64_t o, uint8_t* d, uint64_t c) { return buf.read(d, o, c); };
    b.view = [&buf](uint64_t o, uint64_t c) -> const uint8_t* {
        const uint8_t* r = nullptr;
        buf.visit(o, c, [&](const uint8_t* p, size_t got, size_t) {
            if (got == c) r = p;
            return false;   // the first piece only: contiguous or not
        });
        return r;
    };
    return b;
}

bool read_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    return xolotl::platform::pread_all(fd, dst, n, off);
}

}  // namespace

namespace conversation_store_format {

void Xxh64Stream::reset(uint64_t seed) noexcept {
    total_len_ = 0;
    seed_ = seed;
    v1_ = seed + P1 + P2;
    v2_ = seed + P2;
    v3_ = seed;
    v4_ = seed - P1;
    buf_len_ = 0;
}

void Xxh64Stream::update(const void* data, size_t n) noexcept {
    if (n == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_len_ += static_cast<uint64_t>(n);
    if (n < 32 - buf_len_) {
        std::memcpy(buf_ + buf_len_, p, n);
        buf_len_ += static_cast<uint32_t>(n);
        return;
    }
    if (buf_len_ > 0) {
        const size_t fill = 32 - buf_len_;
        std::memcpy(buf_ + buf_len_, p, fill);
        v1_ = round1(v1_, load64(buf_));
        v2_ = round1(v2_, load64(buf_ + 8));
        v3_ = round1(v3_, load64(buf_ + 16));
        v4_ = round1(v4_, load64(buf_ + 24));
        p += fill;
        n -= fill;
        buf_len_ = 0;
    }
    p = consume_stripes(p, n, v1_, v2_, v3_, v4_);
    if (n > 0) {
        std::memcpy(buf_, p, n);
        buf_len_ = static_cast<uint32_t>(n);
    }
}

uint64_t Xxh64Stream::digest() const noexcept {
    uint64_t h;
    if (total_len_ >= 32) {
        h = std::rotl(v1_, 1) + std::rotl(v2_, 7) + std::rotl(v3_, 12) + std::rotl(v4_, 18);
        h = merge(h, v1_);
        h = merge(h, v2_);
        h = merge(h, v3_);
        h = merge(h, v4_);
    } else {
        h = seed_ + P5;
    }
    h += total_len_;
    return finalize(h, buf_, buf_len_);
}

uint64_t key_from_ids_hash(uint64_t ids_hash, size_t n, const std::vector<ConversationImageKey>& imgs) {
    uint64_t h = ids_hash;
    for (const auto& k : imgs) {
        if (k.start >= (int64_t) n) continue;
        h = conversation_store_hash(&k.start, sizeof k.start, h);
        h = conversation_store_hash(&k.hash, sizeof k.hash, h);
    }
    return h;
}

uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    return key_from_ids_hash(conversation_store_hash(ids, n * sizeof(int32_t), cvec ? 1 : 2), n, imgs);
}

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    return key_of(ids.data(), ids.size(), imgs, cvec);
}

// the images of `all` that start before `tokens`
std::vector<ConversationImageKey> imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    std::vector<ConversationImageKey> v;
    for (const auto& k : all) if (k.start < tokens) v.push_back(k);
    return v;
}

size_t count_imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    size_t n = 0;
    for (const auto& k : all)
        if (k.start < tokens) ++n;
    return n;
}

// a part file's key: its token prefix and its bytes (the sections' shapes and their block hashes)
uint64_t content_key(const std::vector<Section>& table, const std::vector<uint64_t>& hashes, uint64_t prefix_key) {
    uint64_t h = 17;
    for (const Section& s : table) {
        const uint64_t shape[3] = {s.kind, s.index, s.bytes};
        h = conversation_store_hash(shape, sizeof shape, h);
    }
    h = conversation_store_hash(hashes.data(), hashes.size() * 8, h);
    return conversation_store_hash(&h, sizeof h, prefix_key);
}

Section& add(Srcs& v, uint32_t kind, uint32_t index, uint64_t n, ConversationBytes from, uint64_t base) {
    Src s;
    std::memset(&s.s, 0, sizeof s.s);
    s.s.kind = kind;
    s.s.index = index;
    s.s.bytes = n;
    s.from = std::move(from);
    s.base = base;
    v.push_back(std::move(s));
    return v.back().s;
}

// bytes in host memory, read in place
ConversationBytes host_bytes(const void* data, uint64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    ConversationBytes b;
    b.size = n;
    b.read = [p](uint64_t o, uint8_t* d, uint64_t c) {
        std::memcpy(d, p + o, c);
        return true;
    };
    b.view = [p](uint64_t o, uint64_t) -> const uint8_t* { return p + o; };
    return b;
}

std::array<ConversationBytes, 5> state_bytes(const ConversationCheckpoint& c) {
    return {host_bytes(c.state_a.data(), c.state_a.size()), host_bytes(c.state_b.data(), c.state_b.size()),
            host_bytes(c.state_c.data(), c.state_c.size()), host_bytes(c.state_d.data(), c.state_d.size()),
            host_bytes(c.state_e.data(), c.state_e.size())};
}

uint64_t state_size(const ConversationCheckpoint& c) {
    return c.state_a.size() + c.state_b.size() + c.state_c.size() + c.state_d.size() + c.state_e.size();
}

// an image in RAM as a write reads it
ConversationSource image_source(const SavedConversation& img) {
    ConversationSource s;
    s.geometry = img.geometry;
    s.layer_lo = img.layer_lo;
    s.layer_hi = img.layer_hi;
    s.cvec = img.cvec;
    s.ids = &img.live.ids;
    s.imgs = &img.live.imgs;
    for (const auto& c : img.checkpoints) s.checkpoints.push_back(&c);
    s.live = state_bytes(img.live);
    for (const ConversationKv& kv : img.kv) {
        ConversationKvSource k;
        k.format = kv.format;
        k.cells = kv.cells;
        k.heads = kv.heads;
        k.head_dim = kv.head_dim;
        k.page_size = kv.page_size;
        k.pooled_rows = kv.pooled_rows;
        k.idx_dim = kv.idx_dim;
        k.held_from = kv.held_from;
        k.parts = {buffer_bytes(kv.k), buffer_bytes(kv.v), buffer_bytes(kv.k_scale), buffer_bytes(kv.v_scale),
                   buffer_bytes(kv.pooled)};
        s.kv.push_back(std::move(k));
    }
    return s;
}

void add_state(Srcs& v, const std::array<ConversationBytes, 5>& state, uint32_t index) {
    for (int k = 0; k < 5; ++k) add(v, kGdn + k, index, state[(size_t) k].size, state[(size_t) k]);
}

// the table of `srcs` with each section's first block hash; the number of block hashes
uint64_t number_blocks(Srcs& srcs) {
    uint64_t n = 0;
    for (auto& s : srcs) { s.s.first_hash = n; n += blocks_of(s.s.bytes); }
    return n;
}

std::vector<Section> table_of(const Srcs& srcs) {
    std::vector<Section> t;
    for (const auto& s : srcs) t.push_back(s.s);
    return t;
}

// the block hashes of `srcs` (numbered): read in place where the source is contiguous, else copied to `stage`; false
// when a copy failed. Independent contiguous blocks above the parallel threshold are hashed across worker threads.
bool hash_srcs(const Srcs& srcs, Aligned& stage, std::vector<uint64_t>& hashes) {
    uint64_t n_hashes = 0;
    for (const auto& s : srcs) n_hashes += blocks_of(s.s.bytes);
    hashes.assign(n_hashes, 0);
    if (n_hashes == 0) return true;

    struct ViewJob {
        const uint8_t* p;
        size_t n;
        uint64_t seed;
        uint64_t dst;
    };
    std::vector<ViewJob> jobs;
    uint64_t view_bytes = 0;

    for (const auto& s : srcs) {
        const uint64_t seed = s.s.kind * 131u + s.s.index;
        for (uint64_t from = 0; from < s.s.bytes; from += kBlock) {
            const uint64_t n = std::min(kBlock, s.s.bytes - from);
            const uint64_t dst = s.s.first_hash + from / kBlock;
            const uint8_t* p = s.view(from, n);
            if (p != nullptr) {
                if (jobs.empty()) jobs.reserve(static_cast<size_t>(n_hashes));
                jobs.push_back({p, static_cast<size_t>(n), seed, dst});
                view_bytes += n;
            } else {
                if (!s.copy(from, stage.data(), n)) return false;
                hashes[dst] = conversation_store_hash(stage.data(), static_cast<size_t>(n), seed);
            }
        }
    }

    if (jobs.empty()) return true;

    constexpr uint64_t kBytesPerThread = 2ull << 20;
    constexpr size_t kMaxHashThreads = 8;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t cap = hw > 1u ? std::min<size_t>(hw, kMaxHashThreads) : 1;
    const size_t by_bytes = static_cast<size_t>(std::min<uint64_t>(view_bytes / kBytesPerThread, kMaxHashThreads));
    const size_t n_threads =
        (jobs.size() >= 2 && by_bytes >= 2 && cap > 1) ? std::min<size_t>({jobs.size(), cap, by_bytes}) : 1;

    if (n_threads <= 1) {
        for (const ViewJob& j : jobs) hashes[j.dst] = conversation_store_hash(j.p, j.n, j.seed);
        return true;
    }

    std::atomic<size_t> next{0};
    auto work = [&] {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= jobs.size()) break;
            const ViewJob& j = jobs[i];
            hashes[j.dst] = conversation_store_hash(j.p, j.n, j.seed);
        }
    };
    struct Pool {
        std::vector<std::thread> threads;
        ~Pool() {
            for (std::thread& t : threads)
                if (t.joinable()) t.join();
        }
    } pool;
    try {
        pool.threads.reserve(n_threads - 1);
        for (size_t t = 1; t < n_threads; ++t) pool.threads.emplace_back(work);
    } catch (const std::system_error&) {
    } catch (const std::bad_alloc&) {
    }
    work();
    return true;
}

// the temporary file a write of `path` goes through, in the same directory
std::string temp_path(const std::string& path) {
    return path + "." + std::to_string((long long) xolotl::platform::process_id()) + ".tmp";
}

// `tmp`, written whole, becomes `path`
bool place(const std::string& tmp, const std::string& path, std::string& error) {
    if (xolotl::platform::rename_replace(tmp, path)) return true;
    xolotl::platform::remove_file(tmp);
    error = "cannot write " + tmp;
    return false;
}

// Writes `srcs` (numbered) under `h` (kind, identity, keys and counts set) to the temporary file `tmp`, which the
// caller puts in place.  `hashes`: the block hashes when known, else computed on the way.  The file's size in
// `file_bytes`.
bool write_container(const std::string& tmp, Header h, Srcs& srcs, std::vector<uint64_t>* known, Aligned& stage,
                     uint64_t& file_bytes, std::string& error) {
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kConversationFormat;
    h.header_bytes = kAlign;
    h.n_sections = (uint32_t) srcs.size();
    h.table_offset = kAlign;
    h.table_bytes = (uint64_t) srcs.size() * sizeof(Section);
    h.hash_offset = align_up(h.table_offset + h.table_bytes, kAlign);
    h.hash_count = number_blocks(srcs);
    uint64_t at = align_up(h.hash_offset + h.hash_count * 8, kAlign);
    const uint64_t payload_at = at;
    for (auto& s : srcs) { s.s.offset = at; at = align_up(at + s.s.bytes, kAlign); }
    h.file_bytes = at;
    file_bytes = at;
    struct File {   // closed, and removed unless it was written whole, whichever way this ends
        int fd = -1;
        const std::string& path;
        bool whole = false;
        ~File() {
            if (fd < 0) return;
            xolotl::platform::close_fd(fd);
            try {   // a failed allocation leaves the file to the orphan pass of a later open
                if (!whole) xolotl::platform::remove_file(path);
            } catch (const std::bad_alloc&) {
            }
        }
    } file{xolotl::platform::open_write_unbuffered(tmp), tmp};
    if (file.fd < 0) file.fd = xolotl::platform::open_write_utf8(tmp);
    const int fd = file.fd;
    if (fd < 0) { error = "cannot create " + tmp; return false; }
    std::vector<uint64_t> own;
    std::vector<uint64_t>& hashes = known ? *known : own;
    if (!known) hashes.assign(h.hash_count, 0);
    bool ok = stage.p != nullptr && hashes.size() == h.hash_count, copied = true;
    for (const auto& s : srcs) {
        for (uint64_t from = 0; ok && from < s.s.bytes; from += kStage) {
            const uint64_t n = std::min(kStage, s.s.bytes - from), len = align_up(n, kAlign);
            if (!s.copy(from, stage.data(), n)) { ok = copied = false; break; }
            if (len > n) std::memset(stage.data() + n, 0, len - n);
            if (!known)
                for (uint64_t b = 0; b < n; b += kBlock)
                    hashes[s.s.first_hash + (from + b) / kBlock] =
                        conversation_store_hash(stage.data() + b, std::min(kBlock, n - b), s.s.kind * 131 + s.s.index);
            ok = xolotl::platform::pwrite_all(fd, stage.data(), len, s.s.offset + from);
        }
    }
    const std::vector<Section> table = table_of(srcs);
    h.table_hash = conversation_store_hash(table.data(), h.table_bytes, 11);
    h.hashes_hash = conversation_store_hash(hashes.data(), h.hash_count * 8, 13);
    h.header_hash = 0;
    h.header_hash = conversation_store_hash(&h, sizeof h, 7);
    if (ok) {
        Aligned meta(payload_at);
        ok = meta.p != nullptr;
        if (ok) {
            std::memset(meta.data(), 0, payload_at);
            std::memcpy(meta.data(), &h, sizeof h);
            std::memcpy(meta.data() + h.table_offset, table.data(), h.table_bytes);
            std::memcpy(meta.data() + h.hash_offset, hashes.data(), h.hash_count * 8);
            ok = xolotl::platform::pwrite_all(fd, meta.data(), payload_at, 0);
        }
    }
    file.whole = ok && xolotl::platform::sync_fd(fd);
    if (!file.whole) error = copied ? "cannot write " + tmp : "cannot read the state to write";
    return file.whole;
}

// header, table and hashes of an open file; false when any check fails
bool read_index(int fd, uint64_t file_bytes, Header& h, std::vector<Section>& table, std::vector<uint64_t>& hashes,
                std::string& error) {
    Aligned buf(kAlign);
    if (!buf.p || !read_exact(fd, buf.data(), kAlign, 0)) { error = "unreadable header"; return false; }
    std::memcpy(&h, buf.data(), sizeof h);
    Header z = h;
    z.header_hash = 0;
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0 || h.version != kConversationFormat || h.header_bytes != kAlign ||
        conversation_store_hash(&z, sizeof z, 7) != h.header_hash) { error = "not a conversation file"; return false; }
    const bool conv = h.file_kind == kConversationFile;
    const uint64_t max_imgs = file_bytes / sizeof(ConversationImageKey);
    const uint64_t max_blocks = file_bytes / 8;
    if (h.file_bytes != file_bytes || h.n_sections == 0 || h.n_sections > 100000 || h.file_kind > kStateFile ||
        h.table_offset != kAlign || h.table_bytes != (uint64_t) h.n_sections * sizeof(Section) ||
        h.hash_offset != align_up(h.table_offset + h.table_bytes, kAlign) || h.hash_count > file_bytes / 8 ||
        (conv && (h.n_ids <= 0 || (uint64_t) h.n_ids > file_bytes / 4)) ||
        h.n_imgs < 0 || (uint64_t) h.n_imgs > max_imgs ||
        h.n_checks < 0 || (uint64_t) h.n_checks > h.n_sections ||
        h.n_kv < 0 || (uint64_t) h.n_kv > h.n_sections ||
        h.n_blocks < 0 || (uint64_t) h.n_blocks > max_blocks || h.block_cells < 0) {
        error = "inconsistent header";
        return false;
    }
    uint64_t hash_end = 0;
    if (!add_u64(h.hash_offset, h.hash_count * 8, hash_end) || hash_end > file_bytes ||
        hash_end > std::numeric_limits<uint64_t>::max() - (kAlign - 1)) {
        error = "truncated file";
        return false;
    }
    const uint64_t meta_end = align_up(hash_end, kAlign);
    if (meta_end > file_bytes) { error = "truncated file"; return false; }
    const uint64_t span = meta_end - kAlign;
    Aligned meta(span);
    if (!meta.p || !read_exact(fd, meta.data(), span, kAlign)) { error = "unreadable section table"; return false; }
    table.resize(h.n_sections);
    std::memcpy(table.data(), meta.data(), h.table_bytes);
    hashes.resize(h.hash_count);
    std::memcpy(hashes.data(), meta.data() + (h.hash_offset - kAlign), h.hash_count * 8);
    if (conversation_store_hash(table.data(), h.table_bytes, 11) != h.table_hash ||
        conversation_store_hash(hashes.data(), h.hash_count * 8, 13) != h.hashes_hash) {
        error = "section table hash mismatch";
        return false;
    }
    uint64_t at = meta_end, next_hash = 0;
    for (const Section& s : table) {
        if (s.offset % kAlign || s.offset < at || s.bytes > file_bytes || s.offset > file_bytes - s.bytes ||
            s.offset + s.bytes > std::numeric_limits<uint64_t>::max() - (kAlign - 1) ||
            s.first_hash != next_hash || blocks_of(s.bytes) > h.hash_count - next_hash) {
            error = "inconsistent section table";
            return false;
        }
        next_hash += blocks_of(s.bytes);
        at = align_up(s.offset + s.bytes, kAlign);
        if (at > file_bytes) { error = "truncated payload"; return false; }
    }
    if (next_hash != h.hash_count) { error = "inconsistent block hashes"; return false; }
    return true;
}

// Reads the parts with a few threads (each its own aligned buffer of kPiece bytes from `bufs`, allocated on first
// use and kept; one that could not be allocated is tried again on the next read), up to the first failure; a fault
// names the file it was in.
Read read_parts(const std::vector<Source>& files, const std::vector<Part>& parts, uint64_t& bytes_read,
                std::string& error, size_t& bad_file, std::vector<std::unique_ptr<Aligned>>& bufs) {
    struct Piece { const Part* part; uint64_t from, to; };   // [from, to): whole blocks of one section
    std::vector<Piece> pieces;
    for (const Part& p : parts) {
        if (p.need == 0) continue;
        const uint64_t end = std::min(p.s->bytes, blocks_of(p.need) * kBlock);
        for (uint64_t from = 0; from < end; from += kPiece) pieces.push_back({&p, from, std::min(end, from + kPiece)});
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false}, fault{false};
    std::atomic<uint64_t> got{0};
    std::mutex emu;
    const int n_threads = (int) std::min<size_t>(kReaders, std::max<size_t>(1, pieces.size()));
    while ((int) bufs.size() < n_threads) bufs.push_back(std::make_unique<Aligned>(kPiece));
    for (int t = 0; t < n_threads; ++t)
        if (!bufs[(size_t) t]->p) bufs[(size_t) t] = std::make_unique<Aligned>(kPiece);
    auto fail = [&](const char* why, size_t file) {   // `file`: at fault, SIZE_MAX when none is
        failed = true;
        if (file != SIZE_MAX) fault = true;
        std::lock_guard<std::mutex> lk(emu);
        error = why;
        bad_file = file;
    };
    auto work = [&](int t) {
        Aligned& buf = *bufs[(size_t) t];
        if (!buf.p) { fail("no read buffer", SIZE_MAX); return; }
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (failed || i >= pieces.size()) break;
            const Piece& pc = pieces[i];
            const Section& s = *pc.part->s;
            const Source& f = files[pc.part->file];
            const uint64_t n = pc.to - pc.from, len = align_up(n, kAlign);
            if (!read_exact(f.fd, buf.data(), len, s.offset + pc.from)) { fail("read failed", pc.part->file); return; }
            for (uint64_t b = 0; b < n; b += kBlock) {
                const uint64_t bn = std::min(kBlock, n - b);
                const uint64_t idx = s.first_hash + (pc.from + b) / kBlock;
                if (conversation_store_hash(buf.data() + b, bn, s.kind * 131 + s.index) != (*f.hashes)[idx]) {
                    fail("payload hash mismatch", pc.part->file);
                    return;
                }
            }
            const uint64_t want = std::min(pc.to, pc.part->need);
            if (want > pc.from && !pc.part->dst(pc.from, buf.data(), want - pc.from)) {
                fail("copy failed", SIZE_MAX);
                return;
            }
            got += len;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& t : pool) t.join();
    bytes_read += got;
    return !failed ? Read::kDone : fault ? Read::kFault : Read::kStopped;
}

NameKind name_kind(const std::string& name, const std::string& prefix) {
    if (name.rfind(prefix, 0) != 0) return NameKind::kOther;
    const size_t base = prefix.size();
    if (name.size() == base + 16 + 4) return NameKind::kConversation;
    if (name.size() == base + 17 + 4 && name[base] == 'b') return NameKind::kBlock;
    if (name.size() == base + 17 + 4 && name[base] == 's') return NameKind::kState;
    return NameKind::kOther;
}

}  // namespace conversation_store_format

uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = n;
    uint64_t h;
    if (rem >= 32) {
        uint64_t a = seed + P1 + P2;
        uint64_t b = seed + P2;
        uint64_t c = seed;
        uint64_t d = seed - P1;
        p = consume_stripes(p, rem, a, b, c, d);
        h = std::rotl(a, 1) + std::rotl(b, 7) + std::rotl(c, 12) + std::rotl(d, 18);
        h = merge(h, a);
        h = merge(h, b);
        h = merge(h, c);
        h = merge(h, d);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint64_t>(n);
    return finalize(h, p, rem);
}

}  // namespace xolotl::core
