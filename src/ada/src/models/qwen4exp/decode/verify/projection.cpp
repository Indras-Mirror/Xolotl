#include "common.hpp"
#include "xolotl/models/qwen4exp/decode/verify.hpp"
#include "xolotl/models/qwen4exp/kernels/dense_tc.hpp"
#include "xolotl/kernels/bf16_gemv.hpp"
#include "xolotl/kernels/native_mmvq.hpp"
#include "xolotl/kernels/pdl.hpp"
#include <cmath>
#include <exception>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

namespace xolotl::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        xolotl::log::warn("xolotl verify", "fallback: %s (types %d / %d)", what, a, b);
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T).  A 2048-wide model also
// takes the GDN z and the QSA k/v projections on dense_tc: its batch windows run them faster there.
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    const int mask = kernels::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    if ((mask & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else {
        if (mask & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

// A QSA projection in either engine form: native GGUF blocks through `dense_proj`, or a resident BF16 matrix
// through the BF16 GEMV.  The BF16 path takes the FP32 activation; the quantized path takes its q8_1 image.
bool dense_proj_weight(int bit, const WeightRef& w, const void* xq, const float* xf, float* y, int n_in, int n_out,
                       int n, void* s, const std::string& name, std::string& err) {
    if (w.native_data != nullptr) {
        dense_proj(bit, w.native_type, w.native_data, xq, y, n_in, n_out, n, s);
        return true;
    }
    if (w.kind == WeightKind::Bf16InF32 && w.data != nullptr) {
        if (xf == nullptr || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": BF16 projection requires matching FP32 input";
            return false;
        }
        try {
            kernels::bf16_gemv_fp32_mmvf_multi(xf, n_in, (const uint16_t*) w.data, y, n_out, n_in, n_out, n, s);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    err = name + ": no native GGUF blocks and not a BF16 matrix";
    return false;
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace xolotl::core::verify_detail
