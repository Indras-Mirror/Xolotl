// include/xolotl/program/tokenizer.hpp - the byte-level BPE tokenizer the engine runs on request text.
//
// Tables load from the pack's tokenizer files (vocab.json, merges.txt, token_type.json). encode() splits the text at
// special-token literals, pre-tokenizes the plain spans with the qwen35 rules, and merges each piece by lowest rank
// first. The ids equal tools/tokenizer.py's. Nothing here knows a GPU or an OS. One thread encodes at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xolotl::program {

class Tokenizer {
public:
    /// A byte range of the text in which special-token literals stay ordinary text.
    struct Span {
        size_t begin = 0;
        size_t end = 0;
    };

    Tokenizer() {
        for (int32_t& id : byte_id_) id = -1;
        for (int32_t& id : spm_ascii_) id = -1;
    }

    /// `vocab_json` is {"token text": id}, `merges_txt` one "left right" pair per line, best rank first, `types_json`
    /// one type per id (3 control, 4 user-defined). False with `err` on a malformed table.
    /// The rule that splits text into pieces: byte offsets of the pieces' ends. Set before encode().
    using PreTokenize = void (*)(const char* text, size_t size, std::vector<size_t>& ends);
    void set_pretokenize(PreTokenize fn) { pretokenize_ = fn; }
    /// A piece that is itself a vocabulary entry becomes that token whole, not merged from its bytes (Hugging Face
    /// BPE's ignore_merges). Set before load().
    void set_ignore_merges(bool on) { ignore_merges_ = on; }
    /// SentencePiece's BPE (Hugging Face BPE with byte_fallback after a space -> U+2581 normalizer): a piece starts as its
    /// characters, a character that is no vocabulary entry as its bytes' byte-fallback tokens (type 6), and U+2581 in the
    /// text is a space. The tables then spell the space mark as a space. Set before load().
    void set_sentencepiece(bool on) { spm_ = on; }

    bool load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json, std::string& err);
    bool loaded() const { return !raw_.empty(); }
    size_t vocab_size() const { return raw_.size(); }

    /// Tokenizes UTF-8 `text` into `out`. Type-4 literals always become their token, type-3 ones only with
    /// `parse_special`; a literal that starts inside a `plain` span is text. At each byte offset of `cuts` (ascending)
    /// pre-tokenizing starts afresh, as if the text on each side were tokenized on its own (an encoder's segments).
    /// False with `err` if a piece cannot be built from the vocabulary.
    bool encode(std::string_view text, bool parse_special, const std::vector<Span>& plain,
                const std::vector<size_t>& cuts, std::vector<int32_t>& out, std::string& err);

    /// The raw bytes one token stands for (empty for an id without a token).
    const std::string& token_bytes(int32_t id) const { return raw_[(size_t) id]; }
    /// Whether `id` is a special/control token (token_type 3 or 4).
    bool is_special(int32_t id) const { return id >= 0 && (size_t) id < special_.size() && special_[(size_t) id] != 0; }

private:
    struct Merge {
        uint64_t key = ~0ull;
        uint32_t rank = 0;
        int32_t result = -1;
    };
    struct Literal {
        std::string text;
        int32_t id = -1;
        bool control = false;   // type 3: a literal only when parse_special is set
    };
    struct LiteralSet {
        std::vector<Literal> lits;
        std::vector<uint32_t> by_first[256];   // indexes into lits, longest first
        bool first[256] = {};
        int distinct_first = 0;
        int single_first = -1;
    };
    struct StringIdMap {
        struct Slot {
            uint32_t tag = 0;   // upper 32 bits of 64-bit hash
            int32_t id = -1;    // index into raw_; -1: empty slot
        };
        std::vector<Slot> slots;
        size_t mask = 0;
        size_t used = 0;

        bool empty() const { return used == 0; }
        size_t size() const { return used; }
        void clear() { slots.clear(); mask = 0; used = 0; }
        void reserve(size_t count, const std::vector<std::string>& raw);
        int32_t find(std::string_view key, const std::vector<std::string>& raw) const;
        int32_t* try_emplace(int32_t id, const std::vector<std::string>& raw, bool& inserted);
        void emplace_unique(int32_t id, const std::vector<std::string>& raw);
        void erase_slot(size_t s, const std::vector<std::string>& raw);
    };
    struct MemoEntry {
        uint64_t key = 0;       // key_len <= 8: packed piece bytes; > 8: low 32 = memo_keys_ offset, high 32 = hash tag
        int32_t id_or_off = 0;  // ids_len == 1: single token id; ids_len > 1: offset into memo_ids_
        uint8_t key_len = 0;    // 0: empty slot
        uint8_t ids_len = 0;
        uint16_t pad = 0;
    };
    struct HeapItem {
        uint32_t rank;
        uint32_t pos;
        int32_t left;
        int32_t right;
        int32_t result;
    };

    int32_t find_merge(int32_t left, int32_t right, uint32_t& rank) const;
    void merge_scan(int32_t* sym, size_t count, std::vector<int32_t>& out) const;
    bool merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err);
    bool encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err);
    void memo_grow();
    static void build_literals(LiteralSet& set, const std::vector<Literal>& all);

    std::vector<std::string> raw_;          // token id -> bytes
    std::vector<uint8_t> special_;          // 1 for control/user-defined special tokens (type 3 or 4)
    int32_t byte_id_[256];                  // byte -> its single-byte token, or -1
    int32_t spm_ascii_[128];                // sentencepiece: ASCII byte -> single-char token (or byte fallback), or -1
    int32_t spm_space_id_ = -1;             // sentencepiece: space (" ") token id for U+2581 normalization, or -1
    std::vector<Merge> merges_;             // open addressing, power-of-two size
    uint64_t merge_mask_ = 0;
    LiteralSet always_, all_;               // type 4 only, and types 3 and 4

    std::vector<MemoEntry> memo_;
    size_t memo_used_ = 0;
    std::string memo_keys_;
    std::vector<int32_t> memo_ids_;

    PreTokenize pretokenize_ = nullptr;
    bool ignore_merges_ = false;
    bool spm_ = false;
    StringIdMap chars_;   // sentencepiece: a one-character entry's bytes (in raw_) -> its id
    StringIdMap whole_;   // with ignore_merges: a plain entry's bytes (in raw_) -> its id
    // scratch for the pre-tokenizer and the merger, kept between calls
    std::vector<size_t> ends_;
    std::vector<int32_t> sym_;
    std::vector<int32_t> next_;
    std::vector<int32_t> prev_;
    std::vector<uint8_t> dead_;
    std::vector<HeapItem> heap_;
    std::vector<Span> plain_spans_;
};

}  // namespace xolotl::program
