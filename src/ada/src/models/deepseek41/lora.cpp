// src/models/deepseek41/lora.cpp - a LoRA adapter on a DeepSeek-V4.1 pack's dense products (XOLOTL_LORA), and its strengths while serving.
#include "models/deepseek41/model.hpp"

#include "xolotl/artifact/gguf_reader.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/log.hpp"
#include "xolotl/models/deepseek41/attn.hpp"

#include <cuda_runtime.h>
#include <sys/stat.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace xolotl::models::deepseek41 {
namespace {
const char* const kSites[kLoraSites] = {"attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"};

uint16_t to_bf16(float v) {   // to the nearest, ties to even
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float) (m + 1024), e - 25);
    return h & 0x8000 ? -v : v;
}

// [n][rank] in the file (GGUF order: rank fastest), or [rank][n] when `turned` -> [n][padded rank] BF16
bool values(const GgufFile& g, const TensorInfo& t, int64_t n, int rank, int padded, bool turned, std::vector<uint16_t>& out) {
    out.assign((size_t) (n * padded), 0);
    const uint8_t* p = g.tensor_data(t);
    const uint64_t bytes = (uint64_t) n * (uint64_t) rank * (t.type == 0 ? 4 : 2);
    if (t.type != 0 && t.type != 1 && t.type != 30) return false;   // F32, F16, BF16
    if (g.data_start() + t.offset + bytes > g.file_size()) return false;
    for (int64_t i = 0; i < n; ++i)
        for (int j = 0; j < rank; ++j) {
            const size_t at = turned ? (size_t) j * (size_t) n + (size_t) i : (size_t) i * (size_t) rank + (size_t) j;
            uint16_t v = 0;
            if (t.type == 0) {
                float f;
                std::memcpy(&f, p + at * 4, 4);
                if (!std::isfinite(f)) return false;
                v = to_bf16(f);
            } else {
                std::memcpy(&v, p + at * 2, 2);
                if (t.type == 1) v = to_bf16(half(v));
                if ((v & 0x7f80) == 0x7f80) return false;
            }
            out[(size_t) i * (size_t) padded + (size_t) j] = v;
        }
    return true;
}

long long stamp(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 ? (long long) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec : 0;
}
}  // namespace

// FILE[:SCALE], a llama.cpp LoRA adapter GGUF: blk.<layer>.<product>.weight.lora_a [n_in, rank] and .lora_b [rank, n_out].
bool DsModel::load_lora(const std::string& spec, std::string& err) {
    std::string path = spec;
    float scale = 1.0f;
    if (const size_t c = spec.rfind(':'); c != std::string::npos && c + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + c + 1, &end);
        if (end && *end == '\0' && std::isfinite(v)) scale = v, path = spec.substr(0, c);
    }
    const Geometry& g = pack_.geo;
    const int64_t n = g.n_embd, nf = (int64_t) g.n_ff_exp * std::max(g.n_shared, 1);
    const int64_t dims[kLoraSites][2] = {{n, kAttnQRank}, {kAttnQRank, kAttnHeads * kAttnHeadDim}, {n, kLatent}, {kAttnGroupIn, (int64_t) kAttnGroups * kAttnOutRank},
                                         {(int64_t) kAttnGroups * kAttnOutRank, n}, {n, nf}, {n, nf}, {nf, n}};
    try {
        const GgufFile f(path);
        const MetaValue* type = f.get("adapter.type");
        if (!type || type->s != "lora") {
            err = path + ": not a LoRA adapter GGUF";
            return false;
        }
        float alpha = 0.0f;
        if (const MetaValue* a = f.get("adapter.lora.alpha")) alpha = (float) a->f;
        lora_.assign((size_t) g.n_layers * kLoraSites, {});
        lora_unit_.assign(lora_.size(), 0.0f);
        size_t used = 0, bytes = 0;
        int count = 0, rank_max = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            core::OnDevice here(card_device(card_of(l)));
            for (int s = 0; s < kLoraSites; ++s) {
                const std::string name = "blk." + std::to_string(l) + "." + kSites[s] + ".weight";
                const TensorInfo *a = f.find(name + ".lora_a"), *b = f.find(name + ".lora_b");
                if (!a && !b) continue;
                const int64_t rank = b && b->shape.size() == 2 ? (int64_t) b->shape[0] : 0;
                if (!a || !b || a->shape.size() != 2 || (int64_t) a->shape[0] != dims[s][0] || (int64_t) a->shape[1] != rank ||
                    (int64_t) b->shape[1] != dims[s][1] || rank < 1 || rank > kernels::kLoraMaxRank) {
                    err = path + ": " + name + " does not fit this model (rank at most " + std::to_string(kernels::kLoraMaxRank) + ")";
                    return false;
                }
                const int padded = rank <= 8 ? 8 : rank <= 16 ? 16 : 32;
                std::vector<uint16_t> va, vb;
                if (!values(f, *a, dims[s][0], (int) rank, padded, true, va) || !values(f, *b, dims[s][1], (int) rank, padded, false, vb)) {
                    err = path + ": " + name + " is cut short, holds no finite values or is not F32, F16 or BF16";
                    return false;
                }
                void* p = nullptr;
                const size_t na = va.size() * 2, nb = vb.size() * 2;
                if (cudaMalloc(&p, na + nb + 256) != cudaSuccess || cudaMemcpy((char*) p + 256, va.data(), na, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy((char*) p + 256 + na, vb.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "out of device memory for the LoRA adapter";
                    return false;
                }
                const size_t i = (size_t) l * kLoraSites + (size_t) s;
                lora_[i] = {(const uint16_t*) ((char*) p + 256), (const uint16_t*) ((char*) p + 256 + na), padded, (const float*) p};
                lora_unit_[i] = scale * (alpha != 0.0f ? alpha : (float) rank) / (float) rank;
                used += 2, bytes += na + nb, ++count, rank_max = std::max(rank_max, (int) rank);
            }
        }
        if (used != f.tensors().size()) {   // a part left out would be another adapter than the one asked for
            err = path + ": " + std::to_string(f.tensors().size() - used) + " of its " + std::to_string(f.tensors().size()) + " tensors have no place in this engine (it takes the attention's and the shared expert's products)";
            return false;
        }
        if (!set_lora_gains({}, err)) return false;
        xolotl::log::info("xolotl deepseek41", "LoRA: %s x%g on %d products, rank %d, %.0f MiB", path.c_str(), scale, count, rank_max, (double) bytes / 1048576.0);
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    return true;
}

bool DsModel::set_lora_gains(const std::vector<float>& by, std::string& err) {
    for (size_t i = 0; i < lora_.size(); ++i) {
        if (!lora_[i]) continue;
        const float v = lora_unit_[i] * (by.empty() ? 1.0f : by[i]);
        core::OnDevice here(card_device(card_of((int) (i / kLoraSites))));
        if (cudaMemcpy((void*) lora_[i].gain, &v, sizeof v, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "the LoRA strengths could not be copied to the card";
            return false;
        }
    }
    return true;
}

void DsModel::refresh_lora() {
    static const char* const path = std::getenv("XOLOTL_LORA_GAINS");
    if (lora_.empty() || !path || !*path) return;
    const long long now = stamp(path);
    if (now == 0 || now == lora_stamp_) return;
    std::ifstream f(path);
    std::vector<float> v;
    for (float x; f >> x;) v.push_back(x);
    std::string err = v.size() == lora_.size() ? "" : std::string(path) + ": " + std::to_string(v.size()) + " numbers, not " + std::to_string(lora_.size());
    if (err.empty() && set_lora_gains(v, err)) lora_stamp_ = now;
    else xolotl::log::warn("xolotl deepseek41", "LoRA strengths not changed: %s", err.c_str());
}

}  // namespace xolotl::models::deepseek41
