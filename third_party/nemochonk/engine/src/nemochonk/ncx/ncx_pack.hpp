// ncx_pack.hpp - self-contained reader for NemoChonk .strata v3.1 packs (header, Section 0 manifest,
// Section 1 trunk tensors, Section 3 expert directory, Section 4 slabs, Section 5 golden vectors).
// Written against the REAL packs (nc-cuda lane): tensor names, formats and the Section 5 layout come
// from the shipped Compact pack, not from the docs.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncx {

// ---- tiny JSON value (enough for the manifest, Section 5 header and prompt files) ----
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const std::string& k) const;  // defined after the struct: libstdc++ 14 needs Json complete to iterate vector<pair<string, Json>>
    int64_t i64() const { return (int64_t)num; }
    Json();
    ~Json();
    Json(const Json&);
    Json(Json&&) noexcept;
    Json& operator=(const Json&);
    Json& operator=(Json&&) noexcept;
};
inline Json::Json() = default;
inline Json::~Json() = default;
inline Json::Json(const Json&) = default;
inline Json::Json(Json&&) noexcept = default;
inline Json& Json::operator=(const Json&) = default;
inline Json& Json::operator=(Json&&) noexcept = default;
inline const Json* Json::get(const std::string& k) const {
    for (auto& kv : obj) if (kv.first == k) return &kv.second;
    return nullptr;
}
bool json_parse(const char* s, size_t n, Json& out, std::string& err);

enum Code : int {
    C_S2_K = 2, C_S3_K = 3, C_S4_K = 4, C_S5_K = 5, C_S6_K = 6, C_S2_E8P = 7, C_S8_K = 8, C_MXFP4 = 9,
    C_BF16 = 16, C_F32 = 17, C_I32 = 18, C_I16 = 19, C_U16 = 20, C_U8 = 21
};
int code_from_name(const std::string& n);
// bytes of one [rows, cols] matrix in this codec (0 for unknown)
uint64_t matrix_bytes(int code, uint64_t rows, uint64_t cols);

struct Tensor {
    std::string name, fmt;
    int code = 0;
    std::vector<int64_t> shape;
    uint64_t off = 0;    // absolute file offset
    uint64_t bytes = 0;
    bool fwht = false;
    int64_t rows() const { return shape.size() >= 2 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
    int64_t numel() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

struct Expert {
    uint8_t c1 = 0, c2 = 0;   // codec of w1 [4096,768] and w2 [768,4096]
    uint16_t flags = 0;       // bit0 w1 fwht128, bit1 w2 fwht128
    uint64_t off = 0;         // absolute file offset of the slab
    uint32_t bytes = 0, w2off = 0, lid = 0;
    float p_hit = 0;
};

struct S5Record {
    std::string code;
    int code_id = 0;
    int n_elems = 0;
    uint64_t enc_off = 0, enc_bytes = 0, dec_off = 0;
    double dot_f32 = 0, dot_fwht = 0;
};

struct Pack {
    std::string path;
    const uint8_t* map = nullptr;
    uint64_t size = 0;
    int fd = -1;
    void* win_file = nullptr;  // Windows: file HANDLE and mapping HANDLE (unused on POSIX)
    void* win_map = nullptr;
    uint16_t profile = 0;
    uint64_t sec_off[6] = {}, sec_len[6] = {};
    std::string manifest_text;
    Json manifest;
    std::vector<Tensor> tensors;
    std::unordered_map<std::string, int> index;
    std::vector<int> layer_ids, moe_ids;
    int n_experts = 0;
    std::vector<Expert> experts;  // moe_slot * n_experts + e
    uint8_t e8p[256 * 8] = {};
    bool have_e8p = false;
    std::vector<S5Record> s5;
    const uint8_t* s5_blob = nullptr;  // base of the Section 5 binary blob
    uint64_t s5_x_off = 0;

    bool open(const std::string& p, std::string& err);
    void close();
    ~Pack() { close(); }
    const Tensor* find(const std::string& name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[(size_t)it->second];
    }
    // Section 1 is read once, sequentially, into RAM (read_sec1) instead of being faulted in page by page
    uint8_t* sec1buf = nullptr;
    const uint8_t* ptr(const Tensor& t) const {
        if (sec1buf && t.off >= sec_off[1] && t.off + t.bytes <= sec_off[1] + sec_len[1]) return sec1buf + (t.off - sec_off[1]);
        return map + t.off;
    }
    bool read_sec1(std::string& err, int threads = 4);
    void release_sec1();
    // read [off, off+n) of the file with pread (sequential/large requests, no page-fault storm)
    bool pread_all(void* dst, uint64_t off, uint64_t n) const;
    const Expert& expert(int moe_slot, int e) const { return experts[(size_t)moe_slot * (size_t)n_experts + (size_t)e]; }
};

}  // namespace ncx
