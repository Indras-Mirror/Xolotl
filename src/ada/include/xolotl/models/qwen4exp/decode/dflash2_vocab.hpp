// include/xolotl/models/qwen4exp/decode/dflash2_vocab.hpp - the DFlash 2 head's draft vocabulary (host only): which rows
// the head scores, the pack's list as bind accepts it, the context rows a conversation adds to it, and a list given
// on its own (--draft-vocab) read and checked once for every drafter.
#pragma once

#include "xolotl/core/model_file.hpp"
#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::core {

/// What the drafter's head scores: every row, or the draft vocabulary's rows by id.
enum class Dflash2Head { Whole, Listed };

/// The head's mode: a pack's draft vocabulary of `list_bytes` (0: none) decides Listed. Bind refuses a list it cannot
/// read (of any size, a wrong one included) rather than treating it as absent.
inline Dflash2Head dflash2_head_mode(uint64_t list_bytes) { return list_bytes > 0 ? Dflash2Head::Listed : Dflash2Head::Whole; }

/// The base tier of a draft vocabulary of `n` int32 ids (its ids up to the first descent; an added tier may follow) the
/// head scores: its length, when the list holds 1 .. n_vocab ids and the tier's ids are strictly ascending (so distinct),
/// inside [0, n_vocab) and at least `top_k` of them; else 0 and `why`.
inline int64_t dflash2_list_base(const int32_t* ids, int64_t n, int64_t n_vocab, int top_k, std::string& why) {
    if (n < 1 || n > n_vocab) { why = "holds no ids or more ids than the vocabulary"; return 0; }
    int64_t n_base = n;
    for (int64_t i = 1; i < n; ++i)
        if (ids[i] <= ids[i - 1]) {
            if (ids[i] == ids[i - 1]) { why = "repeats a token id"; return 0; }
            n_base = i;
            break;
        }
    if (ids[0] < 0 || ids[n_base - 1] >= n_vocab) { why = "holds a token id outside the vocabulary"; return 0; }
    if (n_base < top_k) { why = "lists fewer tokens than the head's candidates"; return 0; }
    return n_base;
}

/// Bind's read of the draft vocabulary at `r`: its base tier (dflash2_list_base), or false with `err`.
inline bool dflash2_read_list(const FileRange& r, int64_t n_vocab, int top_k, std::vector<int32_t>& base, std::string& err,
                              const char* tag = "dflash2") {
    const uint64_t bytes = r.size();
    if (bytes == 0 || bytes % 4 != 0 || bytes / 4 > (uint64_t) n_vocab) {
        err = std::string(tag) + ": the draft vocabulary is not 1 .. n_vocab int32 token ids";
        return false;
    }
    std::vector<int32_t> ids((size_t) (bytes / 4));
    if (!read_range_at(r, 0, ids.data(), bytes, err)) return false;
    std::string why;
    const int64_t n_base = dflash2_list_base(ids.data(), (int64_t) ids.size(), n_vocab, top_k, why);
    if (n_base == 0) { err = std::string(tag) + ": the draft vocabulary " + why; return false; }
    ids.resize((size_t) n_base);
    base = std::move(ids);
    return true;
}

/// The context rows after the listed ones: tokens the list lacks that the conversations used, the oldest replaced
/// first.  The ring is the host's; `stage` copies its rows into a staging buffer the device copies from, and the
/// staging is not rewritten until `released`, so a prompt noted while a copy is pending cannot change what it reads.
/// Not locked: the caller serializes.
class Dflash2CtxRows {
public:
    static constexpr int64_t kRows = 1024;
    static constexpr int64_t kPromptRows = 768;   ///< the most a prompt takes

    /// The ring positions a staged upload covers (at most two spans: the ring wraps) and the count of notes it reaches.
    struct Upload {
        int64_t first[2] = {0, 0}, n[2] = {0, 0};
        int spans = 0;
        int64_t upto = 0;
    };

    /// A vocabulary of `n_vocab` with the listed `base` ids; every row unused (-1).
    void reset(int64_t n_vocab, const int32_t* base, int64_t n_base) {
        scored_.assign((size_t) n_vocab, 0);
        for (int64_t i = 0; i < n_base; ++i) scored_[(size_t) base[i]] = 1;
        ring_.assign((size_t) kRows, -1);
        at_ = sent_ = 0;
        busy_ = false;
    }

    /// A token the scored rows lack takes the next row, in place of the oldest.
    void note(int32_t t) {
        if (t < 0 || (size_t) t >= scored_.size() || scored_[(size_t) t] != 0) return;
        int32_t& slot = ring_[(size_t) (at_ % kRows)];
        if (slot >= 0) scored_[(size_t) slot] = 0;
        slot = t;
        scored_[(size_t) t] = 2;
        ++at_;
    }

    /// A prompt: its latest kPromptRows tokens the rows lack at entry (marked 3 while counted), noted in prompt order;
    /// no other token takes a row, so a prompt takes at most kPromptRows.
    void note_prompt(const int32_t* ids, int64_t n) {
        const int64_t nv = (int64_t) scored_.size();
        int64_t from = 0, distinct = 0;
        for (int64_t i = n - 1; i >= 0; --i) {
            const int32_t t = ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 0) continue;
            if (distinct == kPromptRows) { from = i + 1; break; }
            scored_[(size_t) t] = 3;
            ++distinct;
        }
        for (int64_t i = from; i < n; ++i) {
            const int32_t t = ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 3) continue;
            scored_[(size_t) t] = 0;
            note(t);
        }
    }

    /// The rows noted since the last upload, copied into `stage` (kRows ids, each at its ring position); nothing while
    /// the staging is in use.  The staging is then in use until `released`.
    Upload stage(int32_t* stage) {
        Upload u;
        const int64_t n = std::min(at_ - sent_, kRows);
        if (busy_ || n == 0) return u;
        const int64_t first = (at_ - n) % kRows, n1 = std::min(n, kRows - first);
        u.first[0] = first;
        u.n[0] = n1;
        u.spans = 1;
        if (n > n1) {
            u.n[1] = n - n1;
            u.spans = 2;
        }
        for (int k = 0; k < u.spans; ++k)
            std::copy(ring_.begin() + u.first[k], ring_.begin() + u.first[k] + u.n[k], stage + u.first[k]);
        u.upto = at_;
        busy_ = true;
        return u;
    }
    /// The upload's copies are queued: its rows count as sent.
    void sent(const Upload& u) { sent_ = std::max(sent_, u.upto); }
    /// The upload's copies have run (or never will): the staging may be rewritten.
    void released() { busy_ = false; }
    bool busy() const { return busy_; }

    int32_t row(int64_t i) const { return ring_[(size_t) i]; }
    /// 0 unscored, 1 listed, 2 in a context row.
    int scored(int32_t t) const { return scored_[(size_t) t]; }
    int64_t noted() const { return at_; }

private:
    std::vector<uint8_t> scored_;   ///< token id -> 0, 1, 2 (3 only inside note_prompt)
    std::vector<int32_t> ring_;
    int64_t at_ = 0, sent_ = 0;     ///< tokens noted, and noted before the last upload
    bool busy_ = false;
};

/// The positions the head scores for a list of `n_base` tokens: those and the context rows, in whole 128-row producers.
inline int64_t dflash2_listed_rows(int64_t n_base) { return (n_base + Dflash2CtxRows::kRows + 127) / 128 * 128; }

/// What a draft vocabulary given on its own must be: int32 token ids (the converter's --draft-vocab form), a base tier in
/// strictly ascending order, then optionally an added tier in strictly ascending order (the tiers part at the one
/// descent), no id twice, every id inside the vocabulary of `n_vocab`, and at most n_vocab - Dflash2CtxRows::kRows ids,
/// so any drafter's context rows fit beside them in a row per vocabulary token.  Empty when `bytes` is such a list,
/// else what is wrong.
inline std::string draft_list_check(const std::vector<uint8_t>& bytes, int64_t n_vocab) {
    if (bytes.empty() || bytes.size() % 4 != 0) return "not a file of int32 token ids";
    const int64_t n = (int64_t) (bytes.size() / 4);
    if (n > n_vocab - Dflash2CtxRows::kRows)
        return std::to_string(n) + " ids: more than the " + std::to_string(n_vocab - Dflash2CtxRows::kRows) +
               " a vocabulary of " + std::to_string(n_vocab) + " leaves beside the context rows";
    std::vector<int32_t> ids((size_t) n);
    std::memcpy(ids.data(), bytes.data(), bytes.size());
    std::vector<uint8_t> seen((size_t) n_vocab, 0);
    int descents = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = ids[(size_t) i];
        if (t < 0 || t >= n_vocab) return "token id " + std::to_string(t) + " is outside the vocabulary";
        if (seen[(size_t) t] != 0) return "token id " + std::to_string(t) + " is listed twice";
        seen[(size_t) t] = 1;
        if (i > 0 && t < ids[(size_t) i - 1] && ++descents > 1) return "the ids are not one or two ascending runs";
    }
    return "";
}

/// Reads the draft vocabulary file `path` once and checks it (draft_list_check): `out` is a range over the bytes read,
/// which every drafter then reads in place of the pack's section.  False with `err` otherwise.
inline bool draft_list_read(const std::string& path, int64_t n_vocab, FileRange& out, std::string& err) {
    FileRange file(path);
    uint64_t sz = 0;
    if (!platform::file_size(path, sz)) { err = "cannot open " + path; return false; }
    const uint64_t most = (uint64_t) std::max<int64_t>(n_vocab - Dflash2CtxRows::kRows, 0) * 4;
    if (sz == 0 || sz % 4 != 0) { err = "not a file of int32 token ids"; return false; }
    if (sz > most) {
        err = std::to_string(sz) + " bytes: more than the " + std::to_string(most) + " a list for a vocabulary of " +
              std::to_string(n_vocab) + " can take";
        return false;
    }
    file.bytes = sz;   // read the size checked, not what the file holds by then
    auto bytes = std::make_shared<std::vector<uint8_t>>();
    if (!read_range(file, *bytes, err)) return false;
    err = draft_list_check(*bytes, n_vocab);
    if (!err.empty()) return false;
    file.held = std::move(bytes);
    out = std::move(file);
    return true;
}

}  // namespace xolotl::core
