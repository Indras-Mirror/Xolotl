// src/models/qwen4exp/load/dense_patch.cpp - see dense_patch.hpp.
#include "dense_patch.hpp"

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/conversation_store.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

namespace xolotl::models::qwen4exp {

namespace {

// the deltas' targets, by the number an LST1 entry carries
constexpr const char* kTargets[] = {"attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
                                    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};
constexpr int32_t kNamed = (int32_t) (sizeof kTargets / sizeof *kTargets);
constexpr int32_t kMaxRank = 1024;
constexpr uint32_t kQ8_0 = 8;
constexpr uint64_t q8_row_bytes(uint64_t in) { return in / 32 * 34; }

float fp16_value(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return (sign ? -1.0f : 1.0f) * (float) m * 0x1p-24f;
    const uint32_t bits = sign | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | m << 13;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::string file_name(const std::string& path) { return std::filesystem::path(path).filename().string(); }

/// A read-only descriptor for the heads of a file.
struct Fd {
    int fd;
    explicit Fd(const std::string& path) : fd(xolotl::platform::open_fd_utf8(path)) {}
    ~Fd() { if (fd >= 0) xolotl::platform::close_fd(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

}  // namespace

void dense_patch_q8_0(const uint8_t* blocks, uint64_t values, float* out) {
    for (uint64_t i = 0; i < values; i += 32, blocks += 34) {
        uint16_t h;
        std::memcpy(&h, blocks, 2);
        const float d = fp16_value(h);
        const int8_t* q = (const int8_t*) blocks + 2;
        for (int k = 0; k < 32; ++k) out[i + (uint64_t) k] = d * (float) q[k];
    }
}

bool dense_patch_row(float* x, uint64_t in, const float* b_row, const float* a, uint64_t r, int8_t* codes, float* scale) {
    for (uint64_t j = 0; j < r; ++j) {
        const float w = b_row[j];
        const float* aj = a + j * in;
        for (uint64_t i = 0; i < in; ++i) x[i] += w * aj[i];
    }
    float top = 0.0f, bad = 0.0f;
    for (uint64_t i = 0; i < in; ++i) {
        bad += x[i] * 0.0f;   // 0, or NaN once a value is not finite
        top = std::max(top, std::fabs(x[i]));
    }
    if (bad != 0.0f || !std::isfinite(top)) return false;   // NaN != 0 holds
    const float s = top / 127.0f;
    *scale = s;
    if (!(s > 0.0f)) {
        std::memset(codes, 0, (size_t) in);
        return true;
    }
    for (uint64_t i = 0; i < in; ++i) codes[i] = (int8_t) std::clamp(std::nearbyintf(x[i] / s), -127.0f, 127.0f);
    return true;
}

bool DensePatch::open_env(const std::vector<DenseI8::Tensor>& tensors, std::string& err) {
    const char* stack = std::getenv("XOLOTL_LORA_STACK");
    const char* whole = std::getenv("XOLOTL_TENSOR_OVERRIDE");
    return open(stack != nullptr ? stack : "", whole != nullptr ? whole : "", tensors, err);
}

bool DensePatch::open(const std::string& lora_stack, const std::string& tensor_override,
                      const std::vector<DenseI8::Tensor>& tensors, std::string& err) {
    by_name_.clear();
    hashes_.clear();
    batches_.clear();
    deltas_ = whole_ = 0;
    stack_ = lora_stack;
    override_ = tensor_override;
    if (stack_.empty() && override_.empty()) return true;
    std::map<std::string, const DenseI8::Tensor*> have;
    for (const DenseI8::Tensor& t : tensors)
        if (t.layer >= 0) have[t.name] = &t;
    if (have.empty()) {
        err = "XOLOTL_LORA_STACK and XOLOTL_TENSOR_OVERRIDE change a pack's int8 projections, and this pack has none";
        return false;
    }

    if (!override_.empty()) {
        const std::string at = "XOLOTL_TENSOR_OVERRIDE: " + override_ + ": ";
        try {
            const xolotl::GgufFile f(override_);
            for (const xolotl::TensorInfo& t : f.tensors()) {
                // one tensor of the file is one projection, or a hybrid layer's qkv rows and then its gate rows
                std::vector<std::string> parts = {t.name};
                constexpr const char* kJoined = ".attn_qkv_gate.weight";
                if (t.name.ends_with(kJoined)) {
                    const std::string blk = t.name.substr(0, t.name.size() - std::strlen(kJoined));
                    parts = {blk + ".attn_qkv.weight", blk + ".attn_gate.weight"};
                }
                uint64_t row = 0;
                const uint64_t in = t.shape.empty() ? 0 : t.shape[0], rows = t.shape.size() == 2 ? t.shape[1] : 0;
                if (t.type != kQ8_0 || in == 0 || in % 32 != 0 || rows == 0) {
                    err = at + t.name + " is not a Q8_0 matrix";
                    return false;
                }
                const uint64_t bytes = rows * q8_row_bytes(in), off = f.data_start() + t.offset;
                if (off > f.file_size() || bytes > f.file_size() - off) {
                    err = at + t.name + " lies past the end of the file";
                    return false;
                }
                for (const std::string& n : parts) {
                    const auto it = have.find(n);
                    if (it == have.end()) { err = at + "the pack has no int8 projection " + n; return false; }
                    if (it->second->in != in || row + it->second->out > rows) { row = ~0ull; break; }
                    Source& s = by_name_[n];
                    if (s.q8_bytes != 0) { err = at + n + " is in it twice"; return false; }
                    s.q8_off = off + row * q8_row_bytes(in);
                    s.q8_bytes = it->second->out * q8_row_bytes(in);
                    row += it->second->out;
                    ++whole_;
                }
                if (row != rows) {
                    err = at + t.name + " is " + std::to_string(rows) + " x " + std::to_string(in) + ", not the pack's shape";
                    return false;
                }
            }
        } catch (const std::exception& e) {
            err = at + e.what();
            return false;
        }
        if (whole_ == 0) { err = at + "no tensors"; return false; }
    }

    if (!stack_.empty()) {
        const std::string at = "XOLOTL_LORA_STACK: " + stack_ + ": ";
        uint64_t size = 0;
        const Fd f(stack_);
        struct { char magic[4]; int32_t n; } head;
        if (f.fd < 0 || !xolotl::platform::file_size(stack_, size) || size < sizeof head ||
            !xolotl::platform::pread_all(f.fd, &head, sizeof head, 0)) {
            err = at + "cannot be read";
            return false;
        }
        if (std::memcmp(head.magic, "LST1", 4) != 0 || head.n < 1) { err = at + "not an LST1 file"; return false; }
        uint64_t pos = sizeof head;
        for (int32_t i = 0; i < head.n; ++i) {
            int32_t h[5];   // layer, target, in, out, rank
            const std::string entry = at + "entry " + std::to_string(i);
            if (size - pos < sizeof h || !xolotl::platform::pread_all(f.fd, h, sizeof h, pos)) { err = entry + ": short file"; return false; }
            pos += sizeof h;
            if (h[0] < 0 || h[1] < 0 || h[2] < 1 || h[3] < 1 || h[4] < 1 || h[4] > kMaxRank) { err = entry + ": bad head"; return false; }
            const uint64_t in = (uint64_t) h[2], out = (uint64_t) h[3], r = (uint64_t) h[4], bytes = (in + out) * r * 4;
            if (bytes > size - pos) { err = entry + ": short file"; return false; }
            if (h[1] >= kNamed) {
                err = entry + ": target " + std::to_string(h[1]) + " (the router) is not a projection this engine changes";
                return false;
            }
            const std::string n = "blk." + std::to_string(h[0]) + "." + kTargets[h[1]] + ".weight";
            const auto it = have.find(n);
            if (it == have.end()) { err = entry + ": the pack has no int8 projection " + n; return false; }
            if (it->second->in != in || it->second->out != out) {
                err = entry + ": " + n + " is " + std::to_string(out) + " x " + std::to_string(in) + ", not the pack's shape";
                return false;
            }
            Source& s = by_name_[n];
            if (s.r != 0) { err = entry + ": " + n + " is in it twice"; return false; }
            s.r = r;
            s.a_off = pos;
            s.b_off = pos + r * in * 4;
            pos += bytes;
            ++deltas_;
        }
        if (pos != size) { err = at + "bytes after the last entry"; return false; }
    }
    return true;
}

std::string DensePatch::describe() const {
    std::string s = std::to_string(by_name_.size()) + " projections:";
    if (whole_ > 0) s += " " + std::to_string(whole_) + " from " + file_name(override_);
    if (deltas_ > 0) s += (whole_ > 0 ? ", " : " ") + std::to_string(deltas_) + " deltas from " + file_name(stack_);
    return s;
}

const uint8_t* DensePatch::Batch::add(const DenseI8::Tensor& t, const Source& s, xolotl::core::LoadPlan& reads) {
    Job j;
    j.t = &t;
    j.s = s;
    // the memory stays untouched, so uncommitted, until the reads land in it
    const auto read = [&](const std::string& path, uint64_t off, uint64_t bytes, void* to) {
        xolotl::core::LoadItem it;
        it.file = reads.file(path);
        it.off = off;
        it.bytes = bytes;
        it.host = (uint8_t*) to;
        reads.add(it);
    };
    if (s.q8_bytes > 0) {
        j.base = std::make_unique_for_overwrite<uint8_t[]>((size_t) s.q8_bytes);
        read(patch_->override_, s.q8_off, s.q8_bytes, j.base.get());
    } else {
        j.base = std::make_unique_for_overwrite<uint8_t[]>((size_t) t.bytes());
        read(pack_, section_ + t.offset, t.in * t.out, j.base.get());
        read(pack_, section_ + t.scales_offset, t.out * 4, j.base.get() + t.codes_bytes());
    }
    if (s.r > 0) {
        j.a = std::make_unique_for_overwrite<float[]>((size_t) (s.r * t.in));
        j.b = std::make_unique_for_overwrite<float[]>((size_t) (s.r * t.out));
        read(patch_->stack_, s.a_off, s.r * t.in * 4, j.a.get());
        read(patch_->stack_, s.b_off, s.r * t.out * 4, j.b.get());
    }
    j.out = std::make_unique_for_overwrite<uint8_t[]>((size_t) t.bytes());
    jobs_.push_back(std::move(j));
    return jobs_.back().out.get();
}

bool DensePatch::Batch::run(std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kRows = 64;   // what a thread takes at once
    struct Piece { size_t job; uint64_t row; };
    std::vector<Piece> pieces;
    for (size_t i = 0; i < jobs_.size(); ++i)
        for (uint64_t r = 0; r < jobs_[i].t->out; r += kRows) pieces.push_back({i, r});
    std::atomic<size_t> next{0}, hash_next{0};
    std::atomic<int64_t> bad{-1};
    std::vector<uint64_t> hash(jobs_.size());
    const unsigned n = std::clamp(std::thread::hardware_concurrency(), 1u, 64u);
    const auto on_all = [n](const auto& work) {
        std::vector<std::thread> th;
        for (unsigned i = 1; i < n; ++i) th.emplace_back(work);
        work();
        for (std::thread& t : th) t.join();
    };
    on_all([&] {
        std::vector<float> x;
        for (size_t p; (p = next.fetch_add(1)) < pieces.size() && bad.load(std::memory_order_relaxed) < 0;) {
            const Job& j = jobs_[pieces[p].job];
            const DenseI8::Tensor& t = *j.t;
            x.resize((size_t) t.in);
            const uint64_t end = std::min(t.out, pieces[p].row + kRows);
            for (uint64_t r = pieces[p].row; r < end; ++r) {
                if (j.s.q8_bytes > 0) {
                    dense_patch_q8_0(j.base.get() + r * q8_row_bytes(t.in), t.in, x.data());
                } else {
                    const int8_t* c = (const int8_t*) j.base.get() + r * t.in;
                    float s;
                    std::memcpy(&s, j.base.get() + t.codes_bytes() + r * 4, 4);
                    for (uint64_t i = 0; i < t.in; ++i) x[i] = (float) c[i] * s;
                }
                float scale = 0.0f;
                if (!dense_patch_row(x.data(), t.in, j.s.r > 0 ? j.b.get() + r * j.s.r : nullptr, j.a.get(), j.s.r,
                                     (int8_t*) j.out.get() + r * t.in, &scale)) {
                    bad.store((int64_t) pieces[p].job);
                    return;
                }
                std::memcpy(j.out.get() + t.codes_bytes() + r * 4, &scale, 4);
            }
        }
    });
    if (const int64_t b = bad.load(); b >= 0) {
        err = "mixing " + jobs_[(size_t) b].t->name + " with " + patch_->describe() + ": a non-finite value";
        return false;
    }
    on_all([&] {
        for (size_t i; (i = hash_next.fetch_add(1)) < jobs_.size();) {
            const Job& j = jobs_[i];
            const uint64_t h = xolotl::core::conversation_store_hash(j.out.get(), (size_t) (j.t->in * j.t->out), 3);
            hash[i] = xolotl::core::conversation_store_hash(j.out.get() + j.t->codes_bytes(), (size_t) j.t->out * 4, h);
        }
    });
    {
        const std::lock_guard<std::mutex> lock(patch_->mu_);
        for (size_t i = 0; i < jobs_.size(); ++i) patch_->hashes_[jobs_[i].t->name] = hash[i];
    }
    for (Job& j : jobs_) {   // the copies read only the result
        j.base.reset();
        j.a.reset();
        j.b.reset();
    }
    xolotl::log::info("xolotl generate", "fine-tunes mixed into %zu int8 projections in %.1f s", jobs_.size(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

DensePatch::Batch* DensePatch::batch(const std::string& pack_path, uint64_t section_offset) const {
    batches_.push_back(std::make_unique<Batch>(*this, pack_path, section_offset));
    return batches_.back().get();
}

void DensePatch::release() const { batches_.clear(); }

uint64_t DensePatch::identity() const {
    uint64_t h = 0;
    for (const auto& [name, v] : hashes_) {
        h = xolotl::core::conversation_store_hash(name.data(), name.size(), h);
        h = xolotl::core::conversation_store_hash(&v, sizeof v, h);
    }
    return h;
}

}  // namespace xolotl::models::qwen4exp
