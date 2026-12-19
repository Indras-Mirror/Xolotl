// engine/src/nemochonk/nc_safetensors.hpp - Fast multi-shard safetensors reader reusing Strata safetensors_lite.hpp.
#pragma once

#include "support/image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <exception>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct TensorLoc {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset = 0;  // byte offset from start of shard file
    uint64_t nbytes = 0;
};

struct SafetensorsDir {
    std::string dir;
    static constexpr size_t kMaxTensors = 1u << 20;
    std::vector<std::string> shard_paths;
    std::vector<uint64_t> shard_sizes;
    std::vector<int> shard_fds;  // persistent read-only fds for fast thread-safe pread()
    std::unordered_map<std::string, TensorLoc> tensors;

    SafetensorsDir() = default;
    ~SafetensorsDir() { close(); }
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    void close() {
#if !defined(_WIN32)
        for (int fd : shard_fds) {
            if (fd >= 0) ::close(fd);
        }
#endif
        shard_fds.clear();
        shard_paths.clear();
        shard_sizes.clear();
        tensors.clear();
    }

    bool open(const std::string& model_dir, std::string& err) {
        close();
        dir = model_dir;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            err = "model path is not a directory: " + dir;
            return false;
        }
        std::vector<std::string> files;
        for (auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string fn = ent.path().filename().string();
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                files.push_back(ent.path().string());
            }
        }
        if (files.empty()) {
            err = "no .safetensors files in " + dir;
            return false;
        }
        std::sort(files.begin(), files.end());
        shard_paths = std::move(files);
        shard_sizes.assign(shard_paths.size(), 0);
        shard_fds.assign(shard_paths.size(), -1);
        tensors.reserve(65536);

        for (size_t s = 0; s < shard_paths.size(); ++s) {
            const uint64_t fsz = (uint64_t)fs::file_size(shard_paths[s], ec);
            if (ec) {
                err = "cannot stat safetensors shard: " + shard_paths[s];
                close();
                return false;
            }
            shard_sizes[s] = fsz;

            strata::image::StFile st;
            std::string serr;
            try {
                serr = strata::image::st_read_header(shard_paths[s], st);
            } catch (const std::exception& ex) {
                serr = std::string("malformed safetensors header: ") + ex.what();
            }
            if (!serr.empty()) {
                err = "safetensors header error (" + shard_paths[s] + "): " + serr;
                close();
                return false;
            }
            if (st.data_start > fsz) {
                err = "safetensors data_start exceeds file size (" + shard_paths[s] + ")";
                close();
                return false;
            }
            if (tensors.size() + st.tensors.size() > kMaxTensors) {
                err = "safetensors tensor count exceeds safety cap";
                close();
                return false;
            }
#if !defined(_WIN32)
            int fd = ::open(shard_paths[s].c_str(), O_RDONLY);
            if (fd < 0) {
                err = "cannot open shard: " + shard_paths[s];
                close();
                return false;
            }
            shard_fds[s] = fd;
#endif
            const uint64_t data_avail = fsz - st.data_start;
            for (const auto& kv : st.tensors) {
                if (kv.second.end < kv.second.begin || kv.second.begin > data_avail || kv.second.end > data_avail) {
                    err = "safetensors tensor offset out of bounds: " + kv.first;
                    close();
                    return false;
                }
                int64_t elem_prod = 1;
                for (int64_t d : kv.second.shape) {
                    if (d < 0 || (d > 0 && elem_prod > INT64_MAX / d)) {
                        err = "safetensors tensor shape overflow: " + kv.first;
                        close();
                        return false;
                    }
                    elem_prod *= d;
                }
                TensorLoc loc;
                loc.shard_idx = (int)s;
                loc.dtype = kv.second.dtype;
                loc.shape = kv.second.shape;
                loc.abs_offset = st.data_start + kv.second.begin;
                loc.nbytes = kv.second.end - kv.second.begin;
                tensors.emplace(kv.first, std::move(loc));
            }
        }
        return true;
    }

    const TensorLoc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(const TensorLoc& loc, void* dst, size_t expected_bytes, std::string& err) const {
        if (loc.shard_idx < 0 || (size_t)loc.shard_idx >= shard_paths.size()) {
            err = "invalid safetensors shard index";
            return false;
        }
        if (loc.nbytes != expected_bytes) {
            err = "size mismatch: got " + std::to_string(loc.nbytes) + " expected " + std::to_string(expected_bytes);
            return false;
        }
        const uint64_t fsz = shard_sizes[(size_t)loc.shard_idx];
        if (loc.abs_offset > fsz || (uint64_t)expected_bytes > fsz - loc.abs_offset) {
            err = "safetensors read exceeds shard file size";
            return false;
        }
#if !defined(_WIN32)
        int fd = shard_fds[(size_t)loc.shard_idx];
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = expected_bytes;
        uint64_t off = loc.abs_offset;
        while (rem > 0) {
            ssize_t r = ::pread(fd, p, rem, (off_t)off);
            if (r <= 0) {
                err = "pread failed in " + shard_paths[(size_t)loc.shard_idx];
                return false;
            }
            p += r;
            off += (uint64_t)r;
            rem -= (size_t)r;
        }
        return true;
#else
        FILE* f = std::fopen(shard_paths[(size_t)loc.shard_idx].c_str(), "rb");
        if (!f) { err = "fopen failed"; return false; }
        if (_fseeki64(f, (long long)loc.abs_offset, SEEK_SET) != 0) { std::fclose(f); err = "seek failed"; return false; }
        size_t got = std::fread(dst, 1, expected_bytes, f);
        std::fclose(f);
        if (got != expected_bytes) { err = "short fread"; return false; }
        return true;
#endif
    }

    bool read_named_raw(const std::string& name, void* dst, size_t expected_bytes, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) {
            err = "missing tensor: " + name;
            return false;
        }
        if (!read_into(*loc, dst, expected_bytes, err)) {
            err = name + ": " + err;
            return false;
        }
        return true;
    }

    bool read_as_f32(const std::string& name, std::vector<float>& out, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        if (expected_elems > SIZE_MAX / sizeof(float)) { err = name + ": element count overflow"; return false; }
        out.resize(expected_elems);
        if (loc->dtype == "F32") {
            return read_into(*loc, out.data(), expected_elems * sizeof(float), err);
        } else if (loc->dtype == "BF16") {
            std::vector<uint16_t> raw(expected_elems);
            if (!read_into(*loc, raw.data(), expected_elems * sizeof(uint16_t), err)) return false;
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return true;
        } else {
            err = name + ": unsupported dtype for f32 load: " + loc->dtype;
            return false;
        }
    }

    bool read_bf16(const std::string& name, void* dst, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        if (expected_elems > SIZE_MAX / sizeof(float)) { err = name + ": element count overflow"; return false; }
        if (loc->dtype == "BF16") {
            return read_into(*loc, dst, expected_elems * 2, err);
        }
        if (loc->dtype == "F32") {
            std::vector<float> f32(expected_elems);
            if (!read_into(*loc, f32.data(), expected_elems * 4, err)) return false;
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u;
                std::memcpy(&u, &f32[i], 4);
                uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
                out[i] = static_cast<uint16_t>((u + round_bias) >> 16);
            }
            return true;
        }
        err = name + ": expected BF16/F32, got " + loc->dtype;
        return false;
    }
};

}  // namespace strata::nemochonk
