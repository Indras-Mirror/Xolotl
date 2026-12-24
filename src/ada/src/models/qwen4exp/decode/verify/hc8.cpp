#include "common.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/decode/native_head.hpp"
#include "xolotl/models/qwen4exp/decode/gdn_head_split.hpp"
#include "xolotl/core/on_device.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fused.hpp"
#include "xolotl/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "xolotl/kernels/pdl.hpp"
#include "xolotl/core/progress.hpp"
#include "xolotl/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace xolotl::core {
using namespace verify_detail;

const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const Hc8Copy* c = hc8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = xolotl::kernels::hc8_register(w, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) return key;
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t nq = (uint64_t) rows * cols, ns = (uint64_t) rows * c->srow * 2;
    for (const auto& [from, to, n] : {std::make_tuple((const uint8_t*) c->q(), (void*) q, nq),
                                      std::make_tuple((const uint8_t*) c->s(), (void*) s, ns)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = n;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

namespace {
// a copy's bytes on a device: the codes, padded to 256 bytes, then the BF16 row scales
uint64_t fp8_codes_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols + 255) & ~255ull; }
uint64_t fp8_room(const HcFp8Copy& c) { return fp8_codes_room(c) + (((uint64_t) c.rows * 2 + 255) & ~255ull); }
// the copies a card's table holds: the layers [lb, le) and every matrix outside the layers but the draft layer's
bool fp8_held(const std::string& name, int64_t lb, int64_t le) {
    if (name.rfind("mtp.", 0) == 0) return false;
    if (name.rfind("blk.", 0) != 0) return true;
    const int64_t l = std::atoll(name.c_str() + 4);
    return l >= lb && l < le;
}
// queue the copy's reads into `at` and register it with hc_fp8 (keyed by its codes)
void fp8_read_into(const HcFp8Copy& c, uint8_t* at, LoadPlan& reads) {
    int dev = 0;
    cudaGetDevice(&dev);
    LoadItem it;
    it.file = reads.file(c.path);
    it.off = c.codes;
    it.bytes = (uint64_t) c.rows * c.cols;
    it.dev = at;
    it.device = dev;
    reads.add(it);
    it.off = c.scales;
    it.bytes = (uint64_t) c.rows * 2;
    it.dev = at + fp8_codes_room(c);
    reads.add(it);
    xolotl::kernels::hc_fp8_mix_register(at, at, (const uint16_t*) (at + fp8_codes_room(c)));
}
}  // namespace

uint64_t hc_fp8_bytes(int64_t lb, int64_t le) {
    uint64_t total = 0;
    for (const auto& [name, c] : hc_fp8_all())
        if (fp8_held(name, lb, le)) total += fp8_room(c);
    return total;
}

bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err) {
    const uint64_t bytes = hc_fp8_bytes(lb, le);
    if (at == nullptr && bytes > 0 && cudaMalloc((void**) &at, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: no room for " + std::to_string(bytes >> 20) + " MiB of FP8 hyper-connection matrices";
        return false;
    }
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        uint8_t* codes = nullptr;
        if (fp8_held(name, lb, le)) {
            codes = at;
            fp8_read_into(c, codes, reads);
            at += fp8_room(c);
        }
        if (!wt.add_fp8(name, c.cols, c.rows, codes, codes ? codes + fp8_codes_room(c) : nullptr)) {
            err = "hc_fp8: " + name + " is in the dense pool too";
            return false;
        }
    }
    return true;
}

const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads) {
    const HcFp8Copy* c = hc_fp8_find(name, rows, cols);
    uint8_t* at = nullptr;
    if (c == nullptr || cudaMalloc((void**) &at, fp8_room(*c)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    fp8_read_into(*c, at, reads);
    return at;
}

namespace {
/// The hyper-connection matrices, by name: (name, rows, cols).
struct Hc8Tensor { std::string name; int rows, cols; };
std::vector<Hc8Tensor> hc8_tensors(const ModelGeometry& g) {
    const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
    std::vector<Hc8Tensor> v;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        for (const char* p : {"hc_attn_", "hc_ffn_"}) {
            const std::string s(p);
            v.push_back({blk + s + "down.weight", LR, D});
            v.push_back({blk + s + "up.weight", D, LR});
            v.push_back({blk + s + "inject.weight", HCn, D});
        }
    }
    v.push_back({"output_hc_down.weight", LR, D});
    v.push_back({"output_hc_up.weight", D, LR});
    return v;
}
// the copies' size: the int8 codes and one fp16 scale per 32 values
uint64_t hc8_copy_bytes(const Hc8Tensor& t) { return (uint64_t) t.rows * (uint64_t) t.cols * 9 / 8; }
}  // namespace

uint64_t Verifier::hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g) {
    uint64_t total = 0;
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the FP8 copies are the matrices' only form
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) != 0 && has(name)) total += fp8_room(c);
        return total;
    }
    if (!xolotl::kernels::hc8_enabled()) return 0;
    for (const Hc8Tensor& t : hc8_tensors(g))
        if (has(t.name)) total += hc8_copy_bytes(t);
    return total;
}

bool Verifier::prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err) {
    if (hc_fp8_loaded() || !xolotl::kernels::hc8_enabled()) return true;   // (hc_fp8_place placed the FP8 rows)
    const std::vector<Hc8Tensor> tensors = hc8_tensors(g);
    for (const Hc8Tensor& t : tensors) {
        const WeightRef* r = wt.find(t.name);
        if (r == nullptr || r->data == nullptr) continue;   // not held on this device
        if (hc8_table_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads) == nullptr) {
            err = "hc8: no 8-bit copy of " + t.name;
            return false;
        }
    }
    xolotl::log::info("xolotl hc8", "8-bit hyper-connection copies, %.0f MiB of VRAM",
                 (double) xolotl::kernels::hc8_bytes() / 1048576.0);
    return true;
}

}  // namespace xolotl::core
