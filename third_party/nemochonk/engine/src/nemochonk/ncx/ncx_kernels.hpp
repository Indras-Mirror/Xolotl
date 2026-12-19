// ncx_kernels.hpp - host-callable launchers of the ncx kernels (ncx_kernels.cu)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ncx {

struct ExpDesc {
    const uint8_t* base;  // device pointer to the expert slab (w1 at +0, w2 at +w2off)
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // bit0 w1 fwht128, bit1 w2 fwht128
};

struct ExpertScratch {
    float* zp = nullptr;  // [T,768]
    float* zh = nullptr;  // [T,768]
    float* h = nullptr;   // [P,4096]
    float* a = nullptr;   // [P,4096] (unused since the activation is fused into the w2 kernel)
    const __nv_bfloat16* z = nullptr;  // latent input of the current call
    float* y = nullptr;   // [P,768]
    int8_t* aq = nullptr; // [P,8192] activation planes of the second matrix (Ampere int8 expert path, ncx_sm86_experts.cuh)
    float* as = nullptr;  // [P,32] its per-128 scales
};

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st);
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p, float* out,
                       cudaStream_t st);
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st);
extern void (*g_probe)(const char*);
extern int g_expert_mode;
extern int g_trunk_dp;  // Ampere class: dp4a single-token trunk GEMV (ncx_sm86_trunk.cuh)
extern int g_expert_i8;  // Ampere class (ncx_sm86_experts.cuh): 1 = int8 activations, 2 = 16-bit activations (two int8 planes); needs ExpertScratch::aq / as
void set_expert_shapes(int w1r, int w2p, int int8);
void set_grouped_prefill(bool on);
void set_grouped_i8(int mode);  // sp-pp: 0 TF32 grouped experts, 1 / 2 INT8 mma grouped experts (ncx_expert_grouped_i8.inc)
void set_grouped_f16(bool on);  // sp-pp-old: FP16 wmma grouped experts (sm_70 / sm_75)
void set_bw_experts(bool on);  // sp-pp-bw: sm_120 block-scaled MXFP4 MMA experts for the grouped prefill path (no-op elsewhere)
void set_expert_rows(int t);  // rows of the forward call about to launch experts (grouped TF32 path: only chunks of >= 32 rows)
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st);
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st);
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st);
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st);
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st);
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st);
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st);
bool gemv_fused_supported(int K);
int gemv_bench_main();
void set_gemm_wmma(bool on);  // AMD: f16 WMMA GEMM of the int8 trunk for M > 8 (ncx_hip_gemm.cuh)
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st);
bool gemv_dm_supported(int K);
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st);
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st);
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st);
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st);
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st);
// sp-trunk: GEMV whose epilogue applies the residual write of the 3 wide streams (T == 1; streams [3][N], N = hidden size), same arithmetic as nc_wide_write
struct WrArgs {
    float* streams = nullptr;
    const float* wp = nullptr;   // write_logit [3]
    const float* rp = nullptr;   // retention_logit [3]
    const __nv_bfloat16* extra = nullptr;  // optional second update row, added in float before the update
    float mf = 0.f;              // max_forget
};
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st);
void dm_init_slots(cudaStream_t second_st);  // sp-trunk: plane scratch of the dp4a trunk GEMV
void dm_set_global(bool on);                 // arch table dm_global / NCX_DM_SMEM=1: false keeps the shared-memory kernel
// sp-pp-trunk: INT8 tensor-core prefill GEMM of the S8_K trunk (M >= 32 rows, sm_80+). Needs pp_trunk_init once (plane scratch for max_rows x max_k).
bool pp_trunk_init(int max_rows, int max_k, int x16);
bool pp_trunk_ready(int M, int K);
void launch_pp_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                         __nv_bfloat16* y, cudaStream_t st);
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st);
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st);
// sp-pp-old (sm_70 / sm_75, NVIDIA): FP16 tensor-core prefill of the trunk (ncx_oldtc.cuh)
#if !defined(STRATA_USE_HIP)
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st);
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st);
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st);
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st);
#endif
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st);
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st);

}  // namespace ncx
