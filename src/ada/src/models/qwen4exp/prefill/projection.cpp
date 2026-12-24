#include "state.hpp"
#include "layout.hpp"
#include "xolotl/models/qwen4exp/decode/mtp.hpp"
#include "xolotl/models/qwen4exp/decode/layout.hpp"
#include "xolotl/models/qwen4exp/prefill/gemm.hpp"
#include "xolotl/models/qwen4exp/prefill/kernels.hpp"
#include "xolotl/log.hpp"
#include <string>

namespace xolotl::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}
template void up_mix<float>(Gemm&, const uint16_t*, const uint16_t*, float*, const float*, const float*, const float*,
                            float*, uint16_t*, uint16_t*, int64_t, void*);
template void up_mix<uint16_t>(Gemm&, const uint16_t*, const uint16_t*, float*, const uint16_t*, const float*,
                               const float*, float*, uint16_t*, uint16_t*, int64_t, void*);

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi,
                const uint16_t* X_bf16) {
    // which form each output takes: the pack's int8 copies or native GGUF blocks (`native` picks which), or a BF16
    // matrix a pack keeps there
    Gemm::I8Out i8o[5];
    const DenseOut* nato[5];
    const DenseOut* bfo[5];
    int ni = 0, nn = 0, nb = 0;
    int64_t K = 0;
    for (const DenseOut& p : outs) {
        if (ni + nn + nb == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        if (!native && p.w->i8 != nullptr) {
            i8o[ni++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
        } else if (native && p.w->native_data != nullptr) {
            nato[nn++] = &p;
        } else if (p.w->kind == core::WeightKind::Bf16InF32 && p.w->data != nullptr) {
            if (epi == prefill::i8::Epilogue::Add) {
                err = "prefill: " + v.name(p.suffix) + ": a BF16 matrix product has no add epilogue";
                return false;
            }
            bfo[nb++] = &p;
        } else {
            err = "prefill: " + v.name(p.suffix) +
                  (native ? " has no GGUF blocks (the pack has no dense_i8 section)" : " has no int8 copy (the pack's dense_i8 section)");
            return false;
        }
    }
    if (nb > 0 && X_bf16 == nullptr) {
        err = "prefill: " + v.name(bfo[0]->suffix) + ": a BF16 matrix needs its BF16 rows";
        return false;
    }
    // int8 copies: X rounded once, one launch (X null: the bound plane already holds it)
    if (ni > 0) gm.i8_multi(X, 1, T, K, i8o, ni, epi);
    // native GGUF blocks: Q8_0 on the int8 tensor cores (the FP16 rows rounded per 32 values), Q6_K dequantized to FP16
    // once, against the FP16 rows
    if (nn > 0) {
        if (X == nullptr) {
            err = "prefill: " + v.name(nato[0]->suffix) + ": a native product needs its FP16 rows";
            return false;
        }
        bool all_q8 = true;
        for (int i = 0; i < nn; ++i) all_q8 = all_q8 && nato[i]->w->native_type == 8;
        if (all_q8) {   // X rounded once for every output
            Gemm::Q8Out q[5];
            for (int i = 0; i < nn; ++i)
                q[i] = {nato[i]->w->native_data, nato[i]->w->ne1, nato[i]->Y, nato[i]->ldy};
            const prefill::q8::Epilogue qe = epi == prefill::i8::Epilogue::StoreBF16 ? prefill::q8::Epilogue::StoreBF16
                                             : epi == prefill::i8::Epilogue::Add     ? prefill::q8::Epilogue::Add
                                                                                     : prefill::q8::Epilogue::Store;
            gm.q8_multi(X, T, K, q, nn, qe);
        } else {
            for (int i = 0; i < nn; ++i) {
                const core::WeightRef& w = *nato[i]->w;
                if (epi == prefill::i8::Epilogue::StoreBF16)
                    gm.native_bf16(X, w.native_type, w.native_data, static_cast<uint16_t*>(nato[i]->Y), T, w.ne1, w.ne0,
                                   nato[i]->ldy);
                else
                    gm.native(X, w.native_type, w.native_data, static_cast<float*>(nato[i]->Y), T, w.ne1, w.ne0, nato[i]->ldy);
            }
        }
    }
    // BF16 matrices: the BF16 activation's product, the rows leaving FP32 or rounded once to BF16
    for (int i = 0; i < nb; ++i) {
        const core::WeightRef& w = *bfo[i]->w;
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.bf16_bf16(X_bf16, (const uint16_t*) w.data, static_cast<uint16_t*>(bfo[i]->Y), T, w.ne1, w.ne0, bfo[i]->ldy);
        else
            gm.bf16_w(X_bf16, (const uint16_t*) w.data, static_cast<float*>(bfo[i]->Y), T, w.ne1, w.ne0, bfo[i]->ldy);
    }
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->i8 != nullptr) {
        gm.i8(X, 2, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
        return true;
    }
    if (X == nullptr) { err = "prefill: " + name + " has no input rows (null operand)"; return false; }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace xolotl::prefill
