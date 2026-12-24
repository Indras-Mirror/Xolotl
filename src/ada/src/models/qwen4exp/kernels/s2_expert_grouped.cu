// src/models/qwen4exp/kernels/s2_expert_grouped.cu - R4's grouped GPU expert.  Read the header first.
//
// THE ARITHMETIC IS `src/kernels/cpu/expert.cpp`'s, over the same bytes, one warp per output row.
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` is fp16 (one per 32 elements), so the float work is one multiply-add per
// 32-element chunk rather than one per element.
//
// **THE SUMMATION ORDER IS NOT THE CPU's AND CANNOT BE.**  Lane `L` takes chunks `L, L+32, ...` and the
// partials are reduced through shuffle; the CPU walks every chunk in order with its own accumulator shape.
// The two agree to float rounding and not to the bit, which is the same contract `s_gemv_parity` carries for
// the same reason.  `moe_hit_parity` is the check.
#include "xolotl/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "xolotl/kernels/dp4a.hpp"
#include "xolotl/kernels/packed_byte.hpp"

#include "xolotl/kernels/quantize_act.hpp"
#include "xolotl/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "xolotl/log.hpp"

#include "xolotl/models/qwen4exp/shape.hpp"

namespace xolotl::kernels {
// the code once for each (hidden, expert) width: Flash-Next's copy is the code it always had; Qwen4-MoE's and Qwen4-35B-A3B's
// widths (2048, 512) share the other
#define S2_NS s2_flash
#define S2_SHAPE models::qwen4exp::kFlash
#include "s2_expert_grouped_body.inc"
#undef S2_NS
#undef S2_SHAPE
#define S2_NS s2_2048
#define S2_SHAPE models::qwen4exp::kMoe
#include "s2_expert_grouped_body.inc"
#undef S2_NS
#undef S2_SHAPE

constexpr bool s2_widths_built() {
    for (const models::qwen4exp::Shape& s : models::qwen4exp::kShapes)
        if (!(s.embd == 2560 && s.ff == 640) && !(s.embd == 2048 && s.ff == 512)) return false;
    return true;
}
static_assert(s2_widths_built(), "each shape's expert widths have a copy above");
static bool s2_wide() { return models::qwen4exp::active_shape().embd == 2560; }
#define S2_CALL(f, ...) (s2_wide() ? s2_flash::f(__VA_ARGS__) : s2_2048::f(__VA_ARGS__))

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    return s2_flash::moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff);   // the widths are its arguments
}
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits,
                        int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out, void* stream, const float* x_scales) {
    S2_CALL(moe_hit_grouped_s2, blob_base, slot_index, dst_index, n_hits, blob_bytes, x_q8_0, scratch, out, stream, x_scales);
}
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    S2_CALL(moe_hit_select, ids, res_row, k, n_expert, slot, dst, count, stream);
}
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    S2_CALL(moe_hit_grouped_s2_dev, blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out, stream, x_scales);
}
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    S2_CALL(moe_hit_add, parts, hit_out, dst, count, cap, n_embd, stream);
}
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    S2_CALL(moe_grouped_s2, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales, scratch, out, stream);
}
void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream, const unsigned long long* ptr_table, uint32_t* hit_counts) {
    S2_CALL(moe_group_resident, ids, n, k_per_tok, base, blob, grp_ptr, grp_start, counts, ent_dst, ent_tok, stream, ptr_table, hit_counts);
}
void moe_grouped_select_old(int old) {
    s2_flash::moe_grouped_select_old(old);
    s2_2048::moe_grouped_select_old(old);
}
int moe_grouped_last_path() { return S2_CALL(moe_grouped_last_path); }
#undef S2_CALL

}  // namespace xolotl::kernels
