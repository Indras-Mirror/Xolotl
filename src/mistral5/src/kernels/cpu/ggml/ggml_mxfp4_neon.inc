// SPDX-License-Identifier: MIT
// MXFP4 row . Q8_0 row on NEON with the dot product: Basalt's own, the Arm64 counterpart of ggml_vec_dot_mxfp4_q8_0 in
// ggml_cpu_dots.c.  Included by ggml_cpu_dots_neon.c.

// MXFP4 x Q8_0: each 32-value block has one E8M0 scale and meets one Q8_0 block (QK_MXFP4 == QK8_0).
// Four blocks per step accumulate into four fp32 lanes via vfmaq_f32; any 1..3 block tail follows in scalar block order.
static void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0  * GGML_RESTRICT y = vy;
    const int nb = n / QK_MXFP4;

    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0.0f);
    int ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        int32x4_t p[4];
        float sc[4];
        for (int k = 0; k < 4; ++k) {
            const uint8x16_t q4 = vld1q_u8(x[ib + k].qs);
            const int8x16_t w0 = vqtbl1q_s8(values, vandq_u8(q4, m4b));
            const int8x16_t w1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
            const int8x16_t a0 = vld1q_s8(y[ib + k].qs);
            const int8x16_t a1 = vld1q_s8(y[ib + k].qs + 16);
            p[k] = vdotq_s32(vdotq_s32(zero, w0, a0), w1, a1);
            sc[k] = GGML_CPU_FP16_TO_FP32(y[ib + k].d) * GGML_E8M0_TO_FP32_HALF(x[ib + k].e);
        }
        const int32x4_t sumi = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), vld1q_f32(sc));
    }
    float sumf = vaddvq_f32(acc);
    for (; ib < nb; ++ib) {
        const uint8x16_t q4 = vld1q_u8(x[ib].qs);
        const int8x16_t w0 = vqtbl1q_s8(values, vandq_u8(q4, m4b));
        const int8x16_t w1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
        const int8x16_t a0 = vld1q_s8(y[ib].qs);
        const int8x16_t a1 = vld1q_s8(y[ib].qs + 16);
        const int32x4_t p = vdotq_s32(vdotq_s32(zero, w0, a0), w1, a1);
        sumf += GGML_CPU_FP16_TO_FP32(y[ib].d) * GGML_E8M0_TO_FP32_HALF(x[ib].e) * (float) vaddvq_s32(p);
    }
    *s = sumf;
}
