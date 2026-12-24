// src/models/qwen4exp/load/dense_i8.cpp - see dense_i8.hpp.
#include "dense_i8.hpp"

#include "dense_patch.hpp"
#include "xolotl/core/loader.hpp"
#include "xolotl/core/weights.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/models/qwen4exp/decode/native_dense.hpp"

namespace xolotl::models::qwen4exp {

bool DenseI8::place(const xolotl::core::ModelFile& mf, xolotl::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
                    bool outside, int dev, void* q8_1, xolotl::core::LoadPlan& reads, std::string& err) const {
    const xolotl::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_i8: the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    DensePatch::Batch* mixed = nullptr;   // the tensors a fine-tune changes: mixed in host memory, then copied
    for (const Placed& p : place_plan(lb, le, outside)) {
        const Tensor& t = *p.t;
        const xolotl::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_i8: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out || t.in % 128 != 0 || t.out % 128 != 0) {
            err = "dense_i8: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in the index, " +
                  std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        uint8_t* codes = block + p.at;
        uint8_t* scales = codes + t.codes_bytes();
        xolotl::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.in * t.out;
        c.dev = codes;
        c.device = dev;
        xolotl::core::LoadItem sc = c;
        sc.off = r.offset + t.scales_offset;
        sc.bytes = t.out * 4;
        sc.dev = scales;
        if (const DensePatch::Source* s = patch_ != nullptr ? patch_->find(t.name) : nullptr; s != nullptr) {
            if (mixed == nullptr) mixed = patch_->batch(r.path, r.offset);
            c.from = mixed->add(t, *s, reads);
            sc.from = c.from + t.codes_bytes();
        }
        reads.add(c);
        reads.add(sc);
        wt.set_i8(t.name, codes, scales);
        // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
        if (q8_1 != nullptr && xolotl::core::NativeDense::projection_name(t.name) &&
            !wt.set_native(t.name, codes, xolotl::kernels::kNativeI8Row, q8_1)) {
            err = "dense_i8: " + t.name + " also has GGUF blocks loaded";
            return false;
        }
    }
    if (mixed != nullptr) reads.after_reads([mixed](std::string& e) { return mixed->run(e); });
    return true;
}

}  // namespace xolotl::models::qwen4exp
