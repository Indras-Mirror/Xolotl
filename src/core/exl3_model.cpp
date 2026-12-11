// src/core/exl3_model.cpp - parse/validate/upload the EXL3 artifact (M4a plumbing; no arithmetic here).
#include "strata/core/exl3_model.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <system_error>
#include <utility>

#include <cuda_runtime.h>

#include "strata/core/expert_cache.hpp"

namespace strata::core {
namespace {

constexpr uint64_t kRecordHeader = 16;

uint64_t pad256(uint64_t n) { return (n + 255) / 256 * 256; }

/// The record's padded bytes: header, suh f16[k], svh f16[n], then the trellis tiles (16 * k2 bytes each).
uint64_t record_bytes(int k, int n, int k2) {
    const uint64_t tiles = (uint64_t) (k / 16) * (uint64_t) (n / 16);
    return pad256(kRecordHeader + 2ull * (uint64_t) k + 2ull * (uint64_t) n + tiles * 16ull * (uint64_t) k2);
}

struct Header {
    char magic[4] = {};
    uint16_t k2 = 0, cb = 0;
    uint32_t k = 0, n = 0;
};

Header parse_header(const uint8_t* p) {
    Header h;
    std::memcpy(h.magic, p, 4);
    std::memcpy(&h.k2, p + 4, 2);
    std::memcpy(&h.cb, p + 6, 2);
    std::memcpy(&h.k, p + 8, 4);
    std::memcpy(&h.n, p + 12, 4);
    return h;
}

bool read_at(std::ifstream& f, uint64_t off, void* dst, size_t n) {
    f.clear();
    f.seekg((std::streamoff) off, std::ios::beg);
    if (!f) return false;
    f.read((char*) dst, (std::streamsize) n);
    return (size_t) f.gcount() == n;
}

std::vector<std::string> words_of(const std::string& line) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && std::isspace((unsigned char) line[i])) ++i;
        const size_t b = i;
        while (i < line.size() && !std::isspace((unsigned char) line[i])) ++i;
        if (i > b) w.emplace_back(line.substr(b, i - b));
    }
    return w;
}

/// One role record inside a blob: validate the header against the table and fill `rec`'s shape fields.
bool parse_record(std::ifstream& f, uint64_t off, uint64_t table_bytes, int want_k, int want_n, int want_k2,
                  int want_cb, const char* what, Exl3Record& rec, std::string& err) {
    uint8_t raw[kRecordHeader];
    if (!read_at(f, off, raw, sizeof raw)) {
        err = std::string("EXL3: cannot read the header of ") + what;
        return false;
    }
    const Header h = parse_header(raw);
    if (std::memcmp(h.magic, "EXL3", 4) != 0) {
        err = std::string("EXL3: ") + what + " has no EXL3 magic";
        return false;
    }
    if ((int) h.k2 != want_k2 || (int) h.cb != want_cb || (int) h.k != want_k || (int) h.n != want_n) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "EXL3: %s header k2=%u cb=%u k=%u n=%u disagrees with the table (k2=%d cb=%d k=%d n=%d)", what,
                      (unsigned) h.k2, (unsigned) h.cb, (unsigned) h.k, (unsigned) h.n, want_k2, want_cb, want_k,
                      want_n);
        err = buf;
        return false;
    }
    if (want_cb != 2) {
        err = std::string("EXL3: ") + what + " uses a codebook other than mul1 (the engine's EXL3 path is mul1 only)";
        return false;
    }
    if (want_k2 < 2 || want_k2 > 16 || want_k <= 0 || want_n <= 0 || want_k % 16 || want_n % 16) {
        err = std::string("EXL3: ") + what + " has a shape the kernel cannot take";
        return false;
    }
    const uint64_t bytes = record_bytes(want_k, want_n, want_k2);
    if (bytes != table_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "EXL3: %s sizes to %llu B, the table says %llu B", what,
                      (unsigned long long) bytes, (unsigned long long) table_bytes);
        err = buf;
        return false;
    }
    rec.trellis = nullptr;
    rec.suh = nullptr;
    rec.svh = nullptr;
    rec.k = want_k;
    rec.n = want_n;
    rec.k2 = want_k2;
    rec.cb = want_cb;
    rec.bytes = bytes;
    return true;
}

}  // namespace

namespace {
bool g_exl3_active = false;
}

bool exl3_active() { return g_exl3_active; }
void set_exl3_active(bool on) { g_exl3_active = on; }

Exl3Model::~Exl3Model() {
    if (dense_dev_ != nullptr) cudaFree(dense_dev_);
    dense_dev_ = nullptr;
    if (host_arena_ != nullptr) cudaFreeHost(host_arena_);
    host_arena_ = nullptr;
}

bool Exl3Model::load(const std::string& dir, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                     std::string& err) {
    dir_ = dir;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    dense_.clear();
    experts_.clear();

    std::error_code ec;
    const std::filesystem::path root(dir);
    const std::string dense_table = (root / "exl3_dense.txt").string();
    const std::string experts_table = (root / "exl3_experts.txt").string();
    const std::string dense_file = (root / "dense.exl3").string();
    const std::string experts_file = (root / "experts.exl3").string();
    for (const std::string& p : {dense_table, experts_table, dense_file, experts_file}) {
        if (!std::filesystem::exists(p, ec)) {
            err = "EXL3: " + p + " is missing";
            return false;
        }
    }
    dense_bytes_ = (uint64_t) std::filesystem::file_size(dense_file, ec);
    const uint64_t dense_file_bytes = dense_bytes_;
    expert_bytes_ = (uint64_t) std::filesystem::file_size(experts_file, ec);
    const uint64_t experts_file_bytes = expert_bytes_;

    // ---- the dense table + every record header
    std::ifstream df(dense_file, std::ios::binary);
    std::ifstream dt(dense_table);
    if (!df || !dt) {
        err = "EXL3: cannot open " + dense_file + " / " + dense_table;
        return false;
    }
    uint64_t next = 0;
    std::string line;
    std::set<std::string> seen;
    while (std::getline(dt, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto w = words_of(line);
        if (w.size() != 7) {
            err = "EXL3: exl3_dense.txt: bad row '" + line + "'";
            return false;
        }
        Exl3Dense d;
        d.name = w[0];
        d.offset = std::strtoull(w[1].c_str(), nullptr, 10);
        d.bytes = std::strtoull(w[2].c_str(), nullptr, 10);
        const int k = std::atoi(w[3].c_str()), n = std::atoi(w[4].c_str());
        const int k2 = std::atoi(w[5].c_str()), cb = std::atoi(w[6].c_str());
        if (d.offset != next) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "EXL3: %s starts at %llu, the previous record ended at %llu (the file "
                                           "is not contiguous)", d.name.c_str(), (unsigned long long) d.offset,
                          (unsigned long long) next);
            err = buf;
            return false;
        }
        if (!parse_record(df, d.offset, d.bytes, k, n, k2, cb, d.name.c_str(), d.rec, err)) return false;
        if (!seen.insert(d.name).second) {
            err = "EXL3: the dense table names " + d.name + " twice";
            return false;
        }
        next = d.offset + d.bytes;
        dense_.push_back(std::move(d));
    }
    if (dense_.empty() || next != dense_file_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "EXL3: dense.exl3 is %llu B, the table describes %llu B",
                      (unsigned long long) dense_file_bytes, (unsigned long long) next);
        err = buf;
        return false;
    }

    // ---- the expert table + every blob's three record headers
    std::ifstream ef(experts_file, std::ios::binary);
    std::ifstream et(experts_table);
    if (!ef || !et) {
        err = "EXL3: cannot open " + experts_file + " / " + experts_table;
        return false;
    }
    next = 0;
    experts_.reserve((size_t) (n_layers * n_expert));
    while (std::getline(et, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto w = words_of(line);
        if (w.size() != 8) {
            err = "EXL3: exl3_experts.txt: bad row '" + line + "'";
            return false;
        }
        Exl3ExpertPair p;
        p.layer = std::atoi(w[0].c_str());
        p.expert = std::atoi(w[1].c_str());
        p.offset = std::strtoull(w[2].c_str(), nullptr, 10);
        p.bytes = std::strtoull(w[3].c_str(), nullptr, 10);
        p.gk2 = std::atoi(w[4].c_str());
        p.uk2 = std::atoi(w[5].c_str());
        p.dk2 = std::atoi(w[6].c_str());
        p.cb = std::atoi(w[7].c_str());
        const int64_t want_i = (int64_t) experts_.size();
        if (p.layer != want_i / n_expert || p.expert != want_i % n_expert) {
            err = "EXL3: exl3_experts.txt is not in (layer, expert) order at row " + std::to_string(want_i);
            return false;
        }
        if (p.offset != next) {
            err = "EXL3: expert blob " + std::to_string(p.layer) + "/" + std::to_string(p.expert) +
                  " does not start where the previous one ended";
            return false;
        }
        char what[96];
        std::snprintf(what, sizeof what, "blk.%d.experts[%d].gate", p.layer, p.expert);
        {
            uint8_t raw[kRecordHeader];
            if (!read_at(ef, p.offset, raw, sizeof raw) || std::memcmp(raw, "EXL3", 4) != 0) {
                err = std::string("EXL3: cannot read the gate header of ") + what;
                return false;
            }
            const Header h = parse_header(raw);
            if ((int) h.k != (int) n_embd || (int) h.n != (int) n_ff || (int) h.k2 != p.gk2 || (int) h.cb != p.cb) {
                err = std::string("EXL3: ") + what + " disagrees with the table";
                return false;
            }
            p.gate = Exl3Record{};
            p.gate.k = (int) h.k; p.gate.n = (int) h.n; p.gate.k2 = (int) h.k2; p.gate.cb = (int) h.cb;
            p.gate.bytes = record_bytes(p.gate.k, p.gate.n, p.gate.k2);
        }
        uint64_t at = p.offset + p.gate.bytes;
        std::snprintf(what, sizeof what, "blk.%d.experts[%d].up", p.layer, p.expert);
        {
            uint8_t raw[kRecordHeader];
            if (!read_at(ef, at, raw, sizeof raw) || std::memcmp(raw, "EXL3", 4) != 0) {
                err = std::string("EXL3: cannot read the up header of ") + what;
                return false;
            }
            const Header h = parse_header(raw);
            if ((int) h.k != (int) n_embd || (int) h.n != (int) n_ff || (int) h.k2 != p.uk2 || (int) h.cb != p.cb) {
                err = std::string("EXL3: ") + what + " disagrees with the table";
                return false;
            }
            p.up = Exl3Record{};
            p.up.k = (int) h.k; p.up.n = (int) h.n; p.up.k2 = (int) h.k2; p.up.cb = (int) h.cb;
            p.up.bytes = record_bytes(p.up.k, p.up.n, p.up.k2);
        }
        at += p.up.bytes;
        std::snprintf(what, sizeof what, "blk.%d.experts[%d].down", p.layer, p.expert);
        {
            uint8_t raw[kRecordHeader];
            if (!read_at(ef, at, raw, sizeof raw) || std::memcmp(raw, "EXL3", 4) != 0) {
                err = std::string("EXL3: cannot read the down header of ") + what;
                return false;
            }
            const Header h = parse_header(raw);
            if ((int) h.k != (int) n_ff || (int) h.n != (int) n_embd || (int) h.k2 != p.dk2 || (int) h.cb != p.cb) {
                err = std::string("EXL3: ") + what + " disagrees with the table";
                return false;
            }
            p.down = Exl3Record{};
            p.down.k = (int) h.k; p.down.n = (int) h.n; p.down.k2 = (int) h.k2; p.down.cb = (int) h.cb;
            p.down.bytes = record_bytes(p.down.k, p.down.n, p.down.k2);
        }
        const uint64_t sum = p.gate.bytes + p.up.bytes + p.down.bytes;
        if (sum != p.bytes) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "EXL3: expert blob %d/%d is %llu B, its three headers total %llu B",
                          p.layer, p.expert, (unsigned long long) p.bytes, (unsigned long long) sum);
            err = buf;
            return false;
        }
        next = p.offset + p.bytes;
        experts_.push_back(p);
    }
    if ((int64_t) experts_.size() != n_layers * n_expert || next != experts_file_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "EXL3: experts.exl3 has %zu pairs (expected %lld) and the table describes "
                                       "%llu of %llu B", experts_.size(), (long long) (n_layers * n_expert),
                      (unsigned long long) next, (unsigned long long) experts_file_bytes);
        err = buf;
        return false;
    }
    return true;
}

bool Exl3Model::upload_dense(std::string& err) {
    if (dense_dev_ != nullptr) {
        err = "EXL3: dense.exl3 is already uploaded";
        return false;
    }
    if (cudaMalloc((void**) &dense_dev_, (size_t) dense_bytes_) != cudaSuccess) {
        dense_dev_ = nullptr;
        (void) cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        err = "EXL3: cudaMalloc(" + std::to_string(dense_bytes_ >> 20) + " MiB) for dense.exl3 failed: " +
              std::to_string(free_b >> 20) + " of " + std::to_string(total_b >> 20) + " MiB VRAM free";
        return false;
    }
    std::ifstream f((std::filesystem::path(dir_) / "dense.exl3").string(), std::ios::binary);
    if (!f) {
        err = "EXL3: cannot reopen dense.exl3";
        return false;
    }
    constexpr uint64_t kChunk = 64ull << 20;
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(kChunk, dense_bytes_));
    for (uint64_t off = 0; off < dense_bytes_;) {
        const uint64_t n = std::min<uint64_t>(kChunk, dense_bytes_ - off);
        f.clear();
        f.seekg((std::streamoff) off, std::ios::beg);
        f.read((char*) buf.data(), (std::streamsize) n);
        if ((uint64_t) f.gcount() != n) {
            err = "EXL3: short read of dense.exl3 at " + std::to_string(off);
            return false;
        }
        if (cudaMemcpy(dense_dev_ + off, buf.data(), (size_t) n, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "EXL3: dense.exl3 upload failed at " + std::to_string(off);
            return false;
        }
        off += n;
        if ((off & (512ull << 20)) == 0 || off == dense_bytes_)
            std::fprintf(stderr, "strata generate: EXL3 dense.exl3 upload: %llu / %llu MiB\n",
                         (unsigned long long) (off >> 20), (unsigned long long) (dense_bytes_ >> 20));
    }
    for (auto& d : dense_) {
        const uint8_t* base = dense_dev_ + d.offset;
        d.rec.suh = (const uint16_t*) (base + kRecordHeader);
        d.rec.svh = (const uint16_t*) (base + kRecordHeader + 2ull * (uint64_t) d.rec.k);
        d.rec.trellis = (const uint16_t*) (base + kRecordHeader + 2ull * (uint64_t) d.rec.k +
                                           2ull * (uint64_t) d.rec.n);
    }
    dense_vram_bytes_ = dense_bytes_;
    return true;
}

bool Exl3Model::inject_dense(WeightTable& wt, std::string& err) const {
    for (const auto& d : dense_) {
        WeightRef r;
        r.data = nullptr;   // the pack carries no canonical bytes for it
        r.bytes = d.bytes;
        r.ne0 = d.rec.k;
        r.ne1 = d.rec.n;
        r.elements = (int64_t) d.rec.k * (int64_t) d.rec.n;
        r.kind = WeightKind::Verbatim;
        r.native_data = &d.rec;   // the map's marker: `native_of`/`need` accept it unchanged
        r.native_type = kExl3Type;
        r.exl3 = &d.rec;
        r.resident = true;
        if (!wt.add_external(d.name, r)) {
            err = "EXL3: " + d.name + " is already a resident tensor of the pack";
            return false;
        }
    }
    return true;
}

void Exl3Model::expert_slot_sizes(std::vector<int64_t>& out) const {
    out.clear();
    out.reserve(experts_.size());
    for (const auto& p : experts_) out.push_back((int64_t) p.bytes);
}

void Exl3Model::expert_slot_sizes(std::vector<int64_t>& out, const std::vector<char>& in_vram) const {
    out.clear();
    for (size_t i = 0; i < experts_.size(); ++i)
        if (i < in_vram.size() && in_vram[i]) out.push_back((int64_t) experts_[i].bytes);
}

bool Exl3Model::upload_experts_tiered(ExpertCache& cache, const std::vector<char>& in_vram, std::vector<uint64_t>& host_dev_ptr,
                                      std::string& err) {
    if (in_vram.size() != experts_.size()) { err = "EXL3: the VRAM pick has the wrong length"; return false; }
    std::ifstream f((std::filesystem::path(dir_) / "experts.exl3").string(), std::ios::binary);
    if (!f) { err = "EXL3: cannot open experts.exl3"; return false; }
    host_dev_ptr.assign(experts_.size(), 0);
    // the host arena: every RAM-tier pair at a 256-byte boundary (the records inside a blob are already 256-aligned)
    std::vector<uint64_t> hoff(experts_.size(), 0);
    uint64_t hb = 0;
    for (size_t i = 0; i < experts_.size(); ++i)
        if (!in_vram[i]) { hoff[i] = hb; hb += (experts_[i].bytes + 255) & ~(uint64_t) 255; }
    uint8_t* hdev = nullptr;
    if (hb > 0) {
        if (cudaHostAlloc((void**) &host_arena_, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &hdev, host_arena_, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "EXL3: the pinned RAM tier (" + std::to_string(hb >> 20) + " MiB) could not be allocated";
            return false;
        }
        host_bytes_ = hb;
    }
    uint64_t max_blob = 0;
    for (const auto& p : experts_) max_blob = std::max(max_blob, p.bytes);
    std::vector<uint8_t> buf((size_t) max_blob);
    int32_t next_slot = 0;
    uint64_t done = 0;
    for (size_t i = 0; i < experts_.size(); ++i) {
        auto& p = experts_[i];
        const uint8_t* base = nullptr;
        if (in_vram[i]) {
            const int32_t slot = cache.admit(p.layer, p.expert);
            if (slot != next_slot) {
                err = "EXL3: the expert cache admitted VRAM pair " + std::to_string(i) + " into slot " + std::to_string(slot) +
                      " (expected " + std::to_string(next_slot) + ")";
                return false;
            }
            ++next_slot;
            if (!read_at(f, p.offset, buf.data(), (size_t) p.bytes)) { err = "EXL3: short read of experts.exl3"; return false; }
            if (!cache.fill_slot_blocking(slot, buf.data(), err, (int64_t) p.bytes)) return false;
            base = cache.device_slot(slot);
        } else {
            if (!read_at(f, p.offset, host_arena_ + hoff[i], (size_t) p.bytes)) { err = "EXL3: short read of experts.exl3"; return false; }
            base = hdev + hoff[i];
            host_dev_ptr[i] = (uint64_t) (uintptr_t) base;
        }
        uint64_t at = 0;
        auto attach = [&](Exl3Record& r) {
            r.suh = (const uint16_t*) (base + at + kRecordHeader);
            r.svh = (const uint16_t*) (base + at + kRecordHeader + 2ull * (uint64_t) r.k);
            r.trellis = (const uint16_t*) (base + at + kRecordHeader + 2ull * (uint64_t) r.k + 2ull * (uint64_t) r.n);
            at += r.bytes;
        };
        attach(p.gate);
        attach(p.up);
        attach(p.down);
        done += p.bytes;
        if ((i & 2047) == 2047 || i + 1 == experts_.size())
            std::fprintf(stderr, "strata generate: EXL3 experts: %zu / %zu pairs (%.2f GiB; %d in VRAM, RAM tier %.2f GiB)\n", i + 1,
                         experts_.size(), (double) done / 1073741824.0, next_slot, (double) host_bytes_ / 1073741824.0);
    }
    return true;
}

bool Exl3Model::upload_experts(ExpertCache& cache, std::string& err) {
    std::ifstream f((std::filesystem::path(dir_) / "experts.exl3").string(), std::ios::binary);
    if (!f) {
        err = "EXL3: cannot open experts.exl3";
        return false;
    }
    uint64_t max_blob = 0;
    for (const auto& p : experts_) max_blob = std::max(max_blob, p.bytes);
    std::vector<uint8_t> buf((size_t) max_blob);
    uint64_t done = 0;
    for (size_t i = 0; i < experts_.size(); ++i) {
        auto& p = experts_[i];
        const int32_t slot = cache.admit(p.layer, p.expert);
        if (slot < 0) {
            err = "EXL3: the expert cache refused slot " + std::to_string(i) + " (it was sized for every pair)";
            return false;
        }
        if ((size_t) slot != i) {
            err = "EXL3: the expert cache admitted pair " + std::to_string(i) + " into slot " + std::to_string(slot);
            return false;
        }
        if (!read_at(f, p.offset, buf.data(), (size_t) p.bytes)) {
            err = "EXL3: short read of experts.exl3 at " + std::to_string(p.offset);
            return false;
        }
        if (!cache.fill_slot_blocking(slot, buf.data(), err, (int64_t) p.bytes)) return false;
        const uint8_t* base = cache.device_slot(slot);
        uint64_t at = 0;
        auto attach = [&](Exl3Record& r) {
            r.suh = (const uint16_t*) (base + at + kRecordHeader);
            r.svh = (const uint16_t*) (base + at + kRecordHeader + 2ull * (uint64_t) r.k);
            r.trellis = (const uint16_t*) (base + at + kRecordHeader + 2ull * (uint64_t) r.k +
                                           2ull * (uint64_t) r.n);
            at += r.bytes;
        };
        attach(p.gate);
        attach(p.up);
        attach(p.down);
        if (cache.slot_of(p.layer, p.expert) != slot) {
            err = "EXL3: the cache lost its residency entry for pair " + std::to_string(i);
            return false;
        }
        done += p.bytes;
        if ((i & 1023) == 1023 || i + 1 == experts_.size())
            std::fprintf(stderr, "strata generate: EXL3 experts.exl3 upload: %zu / %zu pairs (%.2f GiB)\n", i + 1,
                         experts_.size(), (double) done / 1073741824.0);
    }
    return true;
}

void Exl3Model::set_v_head_maps(int n_k, int n_v, int d_k, int d_v) {
    if (n_k <= 0 || n_v == n_k || n_v % n_k) return;   // no reorder when every K head has one V head
    const int r = n_v / n_k;
    auto ends = [](const std::string& a, const char* b) {
        const size_t n = std::strlen(b);
        return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
    };
    for (auto& d : dense_) {
        Exl3Record& rec = d.rec;
        rec.map_nk = n_k; rec.map_r = r; rec.map_d = d_v;
        if (ends(d.name, ".attn_qkv.weight")) rec.out_off = 2 * n_k * d_k;
        else if (ends(d.name, ".attn_gate.weight")) rec.out_off = 0;
        else if (ends(d.name, ".ssm_out.weight")) rec.in_off = 0;
    }
}

}  // namespace strata::core
