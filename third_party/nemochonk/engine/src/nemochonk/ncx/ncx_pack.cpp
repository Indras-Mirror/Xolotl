#include "ncx_pack.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "zstd.h"

namespace ncx {

// ------------------------------- JSON -------------------------------
namespace {
struct P {
    const char* s;
    const char* e;
    std::string err;
    void ws() { while (s < e && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t')) ++s; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }
    bool lit(const char* w) {
        size_t n = std::strlen(w);
        if ((size_t)(e - s) >= n && std::memcmp(s, w, n) == 0) { s += n; return true; }
        return false;
    }
    bool str(std::string& out) {
        if (s >= e || *s != '"') return fail("string expected");
        ++s;
        out.clear();
        while (s < e && *s != '"') {
            if (*s == '\\') {
                ++s;
                if (s >= e) return fail("bad escape");
                switch (*s) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case '/': out += '/'; break;
                    case '\\': out += '\\'; break;
                    case '"': out += '"'; break;
                    case 'u': {
                        if (e - s < 5) return fail("bad \\u");
                        unsigned cp = (unsigned)std::strtoul(std::string(s + 1, 4).c_str(), nullptr, 16);
                        s += 4;
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
                        break;
                    }
                    default: out += *s;
                }
                ++s;
            } else out += *s++;
        }
        if (s >= e) return fail("unterminated string");
        ++s;
        return true;
    }
    bool val(Json& j) {
        ws();
        if (s >= e) return fail("eof");
        char c = *s;
        if (c == '{') {
            ++s; j.type = Json::Obj;
            ws();
            if (s < e && *s == '}') { ++s; return true; }
            while (true) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (s >= e || *s != ':') return fail("':' expected");
                ++s;
                Json v;
                if (!val(v)) return false;
                j.obj.emplace_back(std::move(k), std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == '}') { ++s; return true; }
                return fail("',' or '}' expected");
            }
        }
        if (c == '[') {
            ++s; j.type = Json::Arr;
            ws();
            if (s < e && *s == ']') { ++s; return true; }
            while (true) {
                Json v;
                if (!val(v)) return false;
                j.arr.push_back(std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == ']') { ++s; return true; }
                return fail("',' or ']' expected");
            }
        }
        if (c == '"') { j.type = Json::Str; return str(j.str); }
        if (lit("true")) { j.type = Json::Bool; j.b = true; return true; }
        if (lit("false")) { j.type = Json::Bool; j.b = false; return true; }
        if (lit("null")) { j.type = Json::Null; return true; }
        if (lit("NaN")) { j.type = Json::Num; j.num = 0; return true; }
        if (lit("Infinity")) { j.type = Json::Num; j.num = 1e300; return true; }
        if (lit("-Infinity")) { j.type = Json::Num; j.num = -1e300; return true; }
        char* endp = nullptr;
        double d = std::strtod(s, &endp);
        if (endp == s) return fail("number expected");
        s = endp;
        j.type = Json::Num; j.num = d;
        return true;
    }
};
}  // namespace

bool json_parse(const char* s, size_t n, Json& out, std::string& err) {
    P p{s, s + n, {}};
    out = Json();
    if (!p.val(out)) { err = "json: " + p.err; return false; }
    return true;
}

int code_from_name(const std::string& n) {
    if (n == "S2_K") return C_S2_K;
    if (n == "S3_K") return C_S3_K;
    if (n == "S4_K") return C_S4_K;
    if (n == "S5_K") return C_S5_K;
    if (n == "S6_K") return C_S6_K;
    if (n == "S2_E8P") return C_S2_E8P;
    if (n == "S8_K") return C_S8_K;
    if (n == "MXFP4") return C_MXFP4;
    if (n == "BF16") return C_BF16;
    if (n == "F32") return C_F32;
    if (n == "I32") return C_I32;
    if (n == "I16") return C_I16;
    if (n == "U16") return C_U16;
    if (n == "U8") return C_U8;
    return 0;
}

uint64_t matrix_bytes(int code, uint64_t rows, uint64_t cols) {
    const uint64_t n = rows * cols;
    switch (code) {
        case C_S2_K: case C_S2_E8P: return n / 256 * 70;
        case C_S3_K: return n / 256 * 102;
        case C_S4_K: return n / 256 * 134;
        case C_S5_K: return n / 256 * 166;
        case C_S6_K: return n / 256 * 198;
        case C_S8_K: return n / 256 * 262;
        case C_MXFP4: return n / 2 + n / 32;
        case C_BF16: case C_I16: case C_U16: return n * 2;
        case C_F32: case C_I32: return n * 4;
        case C_U8: return n;
        default: return 0;
    }
}

static uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

#if defined(_WIN32)
// Windows: ReadFile with an explicit offset (OVERLAPPED on a synchronous handle), VirtualAlloc for the anonymous Section 1 buffer,
// CreateFileMapping / MapViewOfFile for the read-only view of the pack.
bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        const DWORD want = (DWORD)std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!::ReadFile((HANDLE)win_file, d, want, &got, &ov) || got == 0) return false;
        d += got;
        off += got;
        n -= got;
    }
    return true;
}
static void* anon_alloc(uint64_t n) { return ::VirtualAlloc(nullptr, (SIZE_T)n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
static void anon_free(void* p, uint64_t) { if (p) ::VirtualFree(p, 0, MEM_RELEASE); }
#else
static void* anon_alloc(uint64_t n) {
    void* m = mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}
static void anon_free(void* p, uint64_t n) { if (p) munmap(p, (size_t)n); }
bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        ssize_t r = ::pread(fd, d, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
}
#endif

bool Pack::read_sec1(std::string& err, int threads) {
    if (sec1buf) return true;
    void* m = anon_alloc(sec_len[1]);
    if (m == nullptr) { err = "cannot allocate Section 1 buffer"; return false; }
    const uint64_t CH = 64ull << 20;
    std::vector<std::thread> th;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> ok{true};
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&]() {
            while (true) {
                const uint64_t o = next.fetch_add(CH);
                if (o >= sec_len[1]) break;
                const uint64_t n = std::min<uint64_t>(CH, sec_len[1] - o);
                if (!pread_all((uint8_t*)m + o, sec_off[1] + o, n)) ok = false;
            }
        });
    for (auto& x : th) x.join();
    if (!ok) { anon_free(m, sec_len[1]); err = "Section 1 read failed"; return false; }
    sec1buf = (uint8_t*)m;
    return true;
}

void Pack::release_sec1() {
    if (sec1buf) anon_free(sec1buf, sec_len[1]);
    sec1buf = nullptr;
}

void Pack::close() {
    release_sec1();
#if defined(_WIN32)
    if (map) ::UnmapViewOfFile(map);
    map = nullptr;
    if (win_map) ::CloseHandle((HANDLE)win_map);
    win_map = nullptr;
    if (win_file) ::CloseHandle((HANDLE)win_file);
    win_file = nullptr;
#else
    if (map) munmap((void*)map, size);
    map = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
#endif
}

bool Pack::open(const std::string& p, std::string& err) {
    close();
    path = p;
#if defined(_WIN32)
    HANDLE hf = ::CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "cannot open " + p; return false; }
    win_file = hf;
    LARGE_INTEGER li;
    if (!::GetFileSizeEx(hf, &li)) { err = "stat failed"; return false; }
    size = (uint64_t)li.QuadPart;
    HANDLE hm = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) { err = "CreateFileMapping failed"; return false; }
    win_map = hm;
    void* m = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (m == nullptr) { err = "MapViewOfFile failed"; return false; }
    map = (const uint8_t*)m;
#else
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { err = "stat failed"; return false; }
    size = (uint64_t)st.st_size;
    void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { err = "mmap failed"; return false; }
    map = (const uint8_t*)m;
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    if (size < 16384 || std::memcmp(map, "STRATA\0\1", 8) != 0) { err = "not a .strata file"; return false; }
    profile = rd16(map + 12);
    const int nsec = rd16(map + 14);
    if (nsec != 6 || rd64(map + 0x10) >= 4096) { err = "unexpected section table (nsec=" + std::to_string(nsec) + ")"; return false; }
    for (int i = 0; i < 6; ++i) {
        const uint8_t* e = map + 0x20 + 64 * i;
        sec_off[i] = rd64(e);
        sec_len[i] = rd64(e + 8);
        if (sec_off[i] + sec_len[i] > size) { err = "section " + std::to_string(i) + " beyond end of file"; return false; }
    }
    // Section 0: zstd manifest (+ skippable padding frame)
    {
        const uint8_t* s0 = map + sec_off[0];
        size_t csz = ZSTD_findFrameCompressedSize(s0, (size_t)sec_len[0]);
        if (ZSTD_isError(csz)) { err = "zstd frame size error"; return false; }
        unsigned long long dsz = ZSTD_getFrameContentSize(s0, csz);
        std::string out;
        if (dsz == ZSTD_CONTENTSIZE_UNKNOWN || dsz == ZSTD_CONTENTSIZE_ERROR) dsz = 64ull << 20;
        out.resize((size_t)dsz);
        size_t r = ZSTD_decompress(&out[0], out.size(), s0, csz);
        if (ZSTD_isError(r)) { err = std::string("zstd: ") + ZSTD_getErrorName(r); return false; }
        out.resize(r);
        manifest_text = std::move(out);
        if (!json_parse(manifest_text.data(), manifest_text.size(), manifest, err)) return false;
    }
    if (const Json* a = manifest.get("all_megatron_layer_ids")) for (auto& v : a->arr) layer_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("moe_layer_ids")) for (auto& v : a->arr) moe_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("num_experts_per_layer")) n_experts = (int)a->i64();
    else if (const Json* a2 = manifest.get("num_experts")) n_experts = (int)a2->i64();  // DMTP5 pack
    if (moe_ids.empty() && n_experts > 0 && sec_len[3] > 0) moe_ids.push_back(0);  // single MTP MoE block
    // Section 1 trunk tensors
    if (const Json* tt = manifest.get("trunk_tensors")) {
        for (auto& j : tt->arr) {
            Tensor t;
            if (const Json* v = j.get("name")) t.name = v->str;
            if (const Json* v = j.get("format")) t.fmt = v->str;
            t.code = code_from_name(t.fmt);
            if (const Json* v = j.get("shape")) for (auto& d : v->arr) t.shape.push_back(d.i64());
            if (const Json* v = j.get("offset")) t.off = sec_off[1] + (uint64_t)v->i64();
            if (const Json* v = j.get("bytes")) t.bytes = (uint64_t)v->i64();
            if (const Json* v = j.get("fwht128")) t.fwht = v->b;
            if (t.off + t.bytes > size) { err = "tensor " + t.name + " beyond end of file"; return false; }
            index[t.name] = (int)tensors.size();
            tensors.push_back(std::move(t));
        }
    }
    if (const Tensor* e8 = find("sq.e8p_tables")) {
        if (e8->bytes == sizeof(e8p)) { std::memcpy(e8p, map + e8->off, sizeof(e8p)); have_e8p = true; }
    }
    // Section 3 expert directory (32 B records) - only when the pack has routed experts
    if (n_experts > 0 && !moe_ids.empty() && sec_len[3] > 0) {
        const size_t n = moe_ids.size() * (size_t)n_experts;
        if (sec_len[3] < n * 32) { err = "expert directory too small"; return false; }
        experts.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* r = map + sec_off[3] + i * 32;
            Expert& x = experts[i];
            x.c1 = r[2]; x.c2 = r[3];
            x.flags = rd16(r + 6);
            x.off = sec_off[4] + rd64(r + 8);
            x.bytes = rd32(r + 0x10);
            x.w2off = rd32(r + 0x14);
            x.lid = rd32(r + 0x18);
            uint32_t pb = rd32(r + 0x1C);
            std::memcpy(&x.p_hit, &pb, 4);
            if (x.off + x.bytes > sec_off[4] + sec_len[4]) { err = "expert slab beyond Section 4"; return false; }
        }
    }
    // nc-vast: the routing prior used for the residency order is the Section 2 blob `strp_prior_f32` (float32 [moe layers x experts],
    // listed in the manifest's section2_preknowing / section2_layout / section2_tensors); Section 3 bytes 0x18..0x1F are byte lengths,
    // not a probability. A bare float32[experts] Section 2 is the DMTP5 pack's prior.
    if (!experts.empty() && sec_len[2] > 0) {
        const uint64_t need = (uint64_t)experts.size() * 4;
        const Json* s2 = manifest.get("section2_preknowing");
        if (!s2) s2 = manifest.get("section2_layout");
        if (!s2) s2 = manifest.get("section2_tensors");
        bool done = false;
        auto try_blob = [&](const Json& item, const std::string& name) {
            if (name != "strp_prior_f32") return;
            const Json* of = item.get("offset");
            const Json* by = item.get("bytes");
            const uint64_t o = of ? (uint64_t)of->i64() : 0, nb = by ? (uint64_t)by->i64() : 0;
            if (nb != need || o + nb > sec_len[2]) return;
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + o + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        };
        if (s2) {
            if (s2->type == Json::Arr) {
                for (auto& item : s2->arr) if (const Json* nm = item.get("name")) try_blob(item, nm->str);
            } else if (s2->type == Json::Obj) {
                for (auto& kv : s2->obj) try_blob(kv.second, kv.first);
            }
        } else if (sec_len[2] >= need && n_experts > 0 && moe_ids.size() == 1) {
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        }
        std::fprintf(stderr, "[ncx] routing prior: %s\n", done ? "Section 2 strp_prior_f32" : "NOT FOUND (Section 3 aux field, unreliable)");
    }
    // Section 5: u32 json_len + json + blob
    if (sec_len[5] > 4) {
        const uint8_t* s5p = map + sec_off[5];
        uint32_t jl = rd32(s5p);
        if (jl > 0 && jl < sec_len[5]) {
            Json h;
            std::string e2;
            if (json_parse((const char*)s5p + 4, jl, h, e2)) {
                s5_blob = s5p + 4 + jl;
                if (const Json* x = h.get("x_offset")) s5_x_off = (uint64_t)x->i64();
                if (const Json* rs = h.get("records")) {
                    for (auto& r : rs->arr) {
                        S5Record s;
                        if (const Json* v = r.get("code")) s.code = v->str;
                        if (const Json* v = r.get("code_id")) s.code_id = (int)v->i64();
                        if (const Json* v = r.get("n_elems")) s.n_elems = (int)v->i64();
                        if (const Json* v = r.get("enc_offset")) s.enc_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("enc_bytes")) s.enc_bytes = (uint64_t)v->i64();
                        if (const Json* v = r.get("dec_f16_offset")) s.dec_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("dot_f32")) s.dot_f32 = v->num;
                        if (const Json* v = r.get("dot_fwht128")) s.dot_fwht = v->num;
                        s5.push_back(s);
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace ncx
