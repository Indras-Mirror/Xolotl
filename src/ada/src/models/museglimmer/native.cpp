// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths; EXL3 ones take the fp32 rows.
#include "models/museglimmer/exl3_mat.hpp"
#include "models/museglimmer/model.hpp"
#include "xolotl/kernels/dense_ops.hpp"
#include "xolotl/kernels/elementwise.hpp"
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/native_mmvq.hpp"

namespace xolotl::models::museglimmer {
namespace bk = xolotl::kernels;

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_products(const NativeOut* out, int n, const void* act, int rows, float* work, cudaStream_t st) {
    const int64_t K = out[0].m->K;
    int exl3 = 0;
    for (int i = 0; i < n; ++i) exl3 += out[i].m->exl3() != 0;
    float* x = work;
    bk::to_f32(static_cast<const uint16_t*>(act), x, K * rows, st);
    work += K * rows;
    if (exl3 < n) {
        void* q = work;
        bk::quantize_q8_1_rows(x, rows, K, q, st);
        for (int i = 0; i < n; ++i)
            if (!out[i].m->exl3()) product(*out[i].m, q, out[i].y, rows, st);
        work += (K / 32 * 9 * rows + 63) & ~(int64_t) 63;   // Q8_1: 36 bytes per 32 values
    }
    if (exl3 > 0) exl3_window_products(out, n, x, rows, work, st);
}

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    const NativeOut out{&m, y};
    native_products(&out, 1, act, rows, ws.partial, st);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    const NativeOut out[] = {{&gate, g}, {&up, u}};
    native_products(out, 2, act, rows, u + gate.rows * rows, st);
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace xolotl::models::museglimmer
