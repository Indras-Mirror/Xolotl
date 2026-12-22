// include/basalt/artifact/gguf_reader.hpp - the GGUF reader.  Header-only on purpose: the reader is one translation unit's worth of
// code with no state to hide, and a header-only split cannot introduce a duplicate-symbol or
// missing-declaration bug in code that is already validated.
#pragma once
// src/artifact/gguf_reader.cpp - GGUF v3 reader, mmap, no ggml dependency.
//
// The C++ counterpart of tools/gguf_reader.py (written
// because gguf-py cannot represent type 42 / Q2_0). It must:
//   * mmap the file and parse header, metadata KV (ALL value types incl. arrays), tensor directory
//   * be multi-shard aware (split.* keys)
//   * expose general.architecture; the model adapter registry (basalt/model/adapter.hpp) decides
//     which architectures are accepted
//   * have no ggml dependency
//
// This file is the reader plus a `--check` mode that validates it the way the Python one is
// validated: parse the tiny model AND both real shards, and report counts that other harnesses have
// already established independently (1,223 / 1 tensors; 202 Q2_0 in shard 1). Agreement with those
// numbers is the test.
//
// Target: basalt-gguf (CMake).  Run: basalt-gguf <file.gguf> [--check]

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>
#include <algorithm>

#include "basalt/artifact/gguf_split.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"

namespace basalt {

// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
    case 0:
        return "F32";
    case 1:
        return "F16";
    case 2:
        return "Q4_0";
    case 3:
        return "Q4_1";
    case 6:
        return "Q5_0";
    case 7:
        return "Q5_1";
    case 8:
        return "Q8_0";
    case 9:
        return "Q8_1";
    case 10:
        return "Q2_K";
    case 11:
        return "Q3_K";
    case 12:
        return "Q4_K";
    case 13:
        return "Q5_K";
    case 14:
        return "Q6_K";
    case 15:
        return "Q8_K";
    case 16:
        return "IQ2_XXS";
    case 17:
        return "IQ2_XS";
    case 18:
        return "IQ3_XXS";
    case 19:
        return "IQ1_S";
    case 20:
        return "IQ4_NL";
    case 21:
        return "IQ3_S";
    case 22:
        return "IQ2_S";
    case 23:
        return "IQ4_XS";
    case 24:
        return "I8";
    case 29:
        return "IQ1_M";
    case 30:
        return "BF16";
    case 34:
        return "TQ1_0";
    case 35:
        return "TQ2_0";
    case 39:
        return "MXFP4";
    case 40:
        return "NVFP4";
    case 41:
        return "Q1_0";
    case 42:
        return "Q2_0";
    case 44:
        return "F8_E4M3";
    case 45:
        return "NVFP4_PLANES";
    case 46:
        return "MXFP8";
    // EXL3 mul1 experts (kernels/cpu/exl3_cpu.hpp): 160 + 2 K
    case 162:
        return "EXL3_1";
    case 163:
        return "EXL3_1_5";
    case 164:
        return "EXL3_2";
    case 165:
        return "EXL3_2_5";
    case 166:
        return "EXL3_3";
    case 167:
        return "EXL3_3_5";
    case 168:
        return "EXL3_4";
    case 170:
        return "EXL3_5";
    case 172:
        return "EXL3_6";
    case 174:
        return "EXL3_7";
    case 176:
        return "EXL3_8";
    // EXL3 n-gram rows (kernels/ngram.hpp): 180 + K
    case 181:
        return "EXL3R_1";
    case 182:
        return "EXL3R_2";
    case 183:
        return "EXL3R_3";
    case 184:
        return "EXL3R_4";
    case 185:
        return "EXL3R_5";
    case 186:
        return "EXL3R_6";
    case 187:
        return "EXL3R_7";
    case 188:
        return "EXL3R_8";
    // STQ-Trellis PAIR1 experts (kernels/cpu/exl3_cpu.hpp): 192 + (n - 24) / 2
    case 192: return "STQ_P1_N24";
    case 193: return "STQ_P1_N26";
    case 194: return "STQ_P1_N28";
    case 195: return "STQ_P1_N30";
    case 196: return "STQ_P1_N32";
    case 197: return "STQ_P1_N34";
    case 198: return "STQ_P1_N36";
    case 199: return "STQ_P1_N38";
    case 200: return "STQ_P1_N40";
    case 201: return "STQ_P1_N42";
    case 202: return "STQ_P1_N44";
    case 203: return "STQ_P1_N46";
    case 204: return "STQ_P1_N48";
    case 205: return "STQ_P1_N50";
    case 206: return "STQ_P1_N52";
    case 207: return "STQ_P1_N54";
    case 208: return "STQ_P1_N56";
    case 209: return "STQ_P1_N58";
    case 210: return "STQ_P1_N60";
    case 211: return "STQ_P1_N62";
    case 212: return "STQ_P1_N64";
    default:
        return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18, from the file's own offset brackets.
inline bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:
        elems = 1;
        bytes = 4;
        return true;
    case 1:
    case 30:
        elems = 1;
        bytes = 2;
        return true;
    case 2:
        elems = 32;
        bytes = 18;
        return true;
    case 3:
        elems = 32;
        bytes = 20;
        return true;
    case 6:
        elems = 32;
        bytes = 22;
        return true;
    case 7:
        elems = 32;
        bytes = 24;
        return true;
    case 8:
        elems = 32;
        bytes = 34;
        return true;
    case 9:
        elems = 32;
        bytes = 36;
        return true;
    case 10:
        elems = 256;
        bytes = 84;
        return true;
    case 11:
        elems = 256;
        bytes = 110;
        return true;
    case 12:
        elems = 256;
        bytes = 144;
        return true;
    case 13:
        elems = 256;
        bytes = 176;
        return true;
    case 14:
        elems = 256;
        bytes = 210;
        return true;
    case 15:   // Q8_K
        elems = 256;
        bytes = 292;
        return true;
    case 16:
        elems = 256;
        bytes = 66;
        return true;
    case 17:
        elems = 256;
        bytes = 74;
        return true;
    case 18:
        elems = 256;
        bytes = 98;
        return true;
    case 19:   // IQ1_S
        elems = 256;
        bytes = 50;
        return true;
    case 20:
        elems = 32;
        bytes = 18;
        return true;
    case 21:   // IQ3_S
        elems = 256;
        bytes = 110;
        return true;
    case 22:   // IQ2_S
        elems = 256;
        bytes = 82;
        return true;
    case 23:
        elems = 256;
        bytes = 136;
        return true;
    case 29:   // IQ1_M
        elems = 256;
        bytes = 56;
        return true;
    case 24:   // I8: raw bytes
        elems = 1;
        bytes = 1;
        return true;
    case 39:   // MXFP4: 1 E8M0 scale + 16 packed E2M1 bytes per 32 values
        elems = 32;
        bytes = 17;
        return true;
    case 40:   // NVFP4
        elems = 64;
        bytes = 36;
        return true;
    case 42:
        elems = 64;
        bytes = 18;
        return true;
    case 44:   // F8_E4M3: one E4M3 code per value, its FP32 tensor scale a separate `<name>.scale`
        elems = 1;
        bytes = 1;
        return true;
    case 45:   // NVFP4_PLANES: NVFP4 as a code plane then tiled scales (kernels/nvfp4_planes.hpp), 36 bytes per 64 values
        elems = 64;
        bytes = 36;
        return true;
    case 46:   // MXFP8: 128 values in four 32-value sub-blocks (4 UE8M0 scales + 128 E4M3 codes)
        elems = 128;
        bytes = 132;
        return true;
    case 181: case 182: case 183: case 184: case 185: case 186: case 187: case 188:   // EXL3 n-gram row: fp16 scale + 160 steps of K bits
        elems = 160;
        bytes = 2 + 20 * (int) (t - 180);
        return true;
    default:
        return false;
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("GGUF: unexpected end of file in header");
    }
    void skip(uint64_t n) {
        if (n > (uint64_t) (size_ - pos_)) throw std::runtime_error("GGUF: unexpected end of file in header");
        pos_ += (size_t) n;
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        if (n > (uint64_t) (size_ - pos_)) throw std::runtime_error("GGUF: unexpected end of file in header");
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t) n);
        pos_ += (size_t) n;
        return s;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const {
        if (type == MetaType::F32 || type == MetaType::F64) return f;
        if (type == MetaType::I8 || type == MetaType::I16 || type == MetaType::I32 || type == MetaType::I64)
            return (double) (int64_t) u;
        return (double) u;
    }
};

inline void skip_value(Cursor& c, MetaType t, int depth = 0) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    switch (t) {
    case MetaType::U8:
    case MetaType::I8:
    case MetaType::BOOL:
        c.skip(1);
        break;
    case MetaType::U16:
    case MetaType::I16:
        c.skip(2);
        break;
    case MetaType::U32:
    case MetaType::I32:
    case MetaType::F32:
        c.skip(4);
        break;
    case MetaType::U64:
    case MetaType::I64:
    case MetaType::F64:
        c.skip(8);
        break;
    case MetaType::STRING:
        c.skip(c.read<uint64_t>());
        break;
    case MetaType::ARRAY: {
        const MetaType elem = (MetaType) c.read<uint32_t>();
        const uint64_t count = c.read<uint64_t>();
        if (count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        for (uint64_t i = 0; i < count; ++i) skip_value(c, elem, depth + 1);
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
}

inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>() ? 1 : 0;
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        v.count = c.read<uint64_t>();
        if (v.count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        v.items.reserve((size_t)std::min<uint64_t>(v.count, 64));
        for (uint64_t i = 0; i < v.count; ++i) {
            if (i < 64) v.items.push_back(read_value(c, v.elem, depth + 1)); // keep a sample; the count is what matters
            else skip_value(c, v.elem, depth + 1);
        }
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

// A GGUF-shaped view of a file that is not a GGUF: the metadata and the tensor directory come from elsewhere
// (a .basalt model file's `meta` section) and every tensor offset is an absolute file offset.  Registered under the
// file's path, so everything that opens `GgufFile(path)` reads the tensors in place from it.  A pack in parts is
// registered under its first part's path, and `data_path` names the part whose bytes the offsets index (the one that
// holds the `gguf` section).
struct VirtualGguf {
    std::map<std::string, MetaValue> meta;
    std::vector<TensorInfo> tensors;   // offset: absolute, from the start of the data file
    std::string data_path;             // the file the offsets index; empty: the path it is registered under
};

inline std::map<std::string, std::shared_ptr<const VirtualGguf>>& gguf_virtual_registry() {
    static std::map<std::string, std::shared_ptr<const VirtualGguf>> r;
    return r;
}

inline void gguf_register_virtual(const std::string& path, std::shared_ptr<const VirtualGguf> v) {
    gguf_virtual_registry()[path] = std::move(v);
}

class GgufFile {
public:
    explicit GgufFile(const std::string& path) : path_(path) {
        try { open(); }
        catch (...) { close(); throw; }
    }
    /// A GGUF stored whole inside a larger file: `bytes` bytes at `offset`.
    GgufFile(const std::string& path, uint64_t offset, uint64_t bytes) : path_(path), range_off_(offset), range_bytes_(bytes) {
        try { open(); }
        catch (...) { close(); throw; }
    }
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return size_; }
    uint64_t alignment() const { return alignment_; }
    const std::string& path() const { return path_; }
    /// A view over a registered non-GGUF file (see VirtualGguf): tensor offsets are absolute, data_start() is 0.
    bool is_virtual() const { return virtual_; }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }

private:
    void open() {
        // A read-only view: the pages are the cache manager's or page cache's, demand faulted, and nothing here writes
        // to them.
        std::string why;
        const auto& reg = gguf_virtual_registry();
        const auto it = range_bytes_ ? reg.end() : reg.find(path_);
        const bool is_virtual = it != reg.end();
        auto m = platform::MappedFile::open_ro(is_virtual && !it->second->data_path.empty() ? it->second->data_path : path_, &why);
        if (!m) throw std::runtime_error(why);
        map_ = std::move(*m);
        base_ = map_.data();
        size_ = map_.size();
        if (range_bytes_) {
            if (range_off_ > size_ || range_bytes_ > size_ - range_off_) throw std::runtime_error("GGUF: range past the end of " + path_);
            base_ += range_off_;
            size_ = range_bytes_;
            parse();
            return;
        }
        if (is_virtual) {
            virtual_ = true;
            meta_ = it->second->meta;
            tensors_ = it->second->tensors;
            version_ = 3;
            data_start_ = 0;
            alignment_ = 1;
            return;
        }
        parse();
    }
    void close() {
        map_.reset();
        base_ = nullptr;
    }

    void parse() {
        Cursor c(base_, size_);
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        version_ = c.read<uint32_t>();
        if (version_ != 3)
            throw std::runtime_error("GGUF v" + std::to_string(version_) + ", this reader handles v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        if (n_kv > (size_ - c.pos()) / 13)
            throw std::runtime_error("GGUF: unexpected end of file in metadata");

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            MetaType t = (MetaType)c.read<uint32_t>();
            meta_.emplace(std::move(key), read_value(c, t));
        }
        if (n_tensors > (size_ - c.pos()) / 32)
            throw std::runtime_error("GGUF: unexpected end of file in tensor directory");
        tensors_.reserve((size_t)n_tensors);
        // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
        // duplicate would silently win by position.  Refuse the file at open instead, naming both.
        std::set<std::string> names;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.str();
            if (!names.insert(t.name).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            const uint32_t nd = c.read<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
            t.type = c.read<uint32_t>();
            t.offset = c.read<uint64_t>();
            tensors_.push_back(std::move(t));
        }
        uint64_t align = 32;
        if (const MetaValue* a = get("general.alignment")) {
            if (a->type == MetaType::I8 || a->type == MetaType::I16 || a->type == MetaType::I32 || a->type == MetaType::I64) {
                if ((int64_t) a->u <= 0) throw std::runtime_error("GGUF: invalid general.alignment");
            }
            if (a->u) align = a->u;
        }
        alignment_ = align;
        const uint64_t pos = c.pos();
        const uint64_t rem = pos % align;
        if (rem != 0 && align - rem > size_ - pos)
            throw std::runtime_error("GGUF: data section starts past EOF");
        data_start_ = rem == 0 ? pos : pos + (align - rem);
        if (data_start_ > size_) throw std::runtime_error("GGUF: data section starts past EOF");
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32;
    uint64_t range_off_ = 0, range_bytes_ = 0;
    uint32_t version_ = 0;
    platform::MappedFile map_;
    bool virtual_ = false;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, MetaValue> meta_;
};

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
inline uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !block_geometry(t.type, be, bb) || t.shape[0] % (uint64_t) be) return 0;
    uint64_t elements = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / (uint64_t) be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) bb) return 0;
    return blocks * (uint64_t) bb;
}

// The shards of one model (basalt::gguf_split_paths), opened together; tensors are looked up across all of them.
// Split-key validation is a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// model keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, and output.weight, token_embd.weight and the PLE table live in shard 2.  So the architecture is checked
// on `meta()` and a tensor is read from the shard that holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family), a split model whose tensor directories do not add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).
class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
        validate_split();
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                             shards_[ins.first->second.first]->path() + " and " +
                                             shards_[i]->path() + ")");
            }
    }
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const {
        const GgufFile& g = *shards_[s];
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t payload = g.file_size() - g.data_start();
        return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
    }

private:
    void validate_split() const {
        if (shards_[0]->is_virtual()) return;   // one file holds the whole model
        const size_t n = shards_.size();
        const MetaValue* count0 = shards_[0]->get("split.count");
        if (n == 1) {
            if (count0 && count0->u > 1)
                throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                         ", but it was opened as a whole model");
            return;
        }
        if (!shards_[0]->get("general.architecture"))
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        const MetaValue* total = shards_[0]->get("split.tensors.count");
        uint64_t tensors = 0;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const MetaValue* count = g.get("split.count");
            const MetaValue* no = g.get("split.no");
            const MetaValue* tc = g.get("split.tensors.count");
            if (!count || !no || count->u != n || no->u != i || (total && (!tc || tc->u != total->u)))
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                         " of " + std::to_string(n) + " of this model (split.count / split.no / "
                                         "split.tensors.count)");
            tensors += g.tensors().size();
        }
        if (total && tensors != total->u)
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
    }

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};

} // namespace basalt
