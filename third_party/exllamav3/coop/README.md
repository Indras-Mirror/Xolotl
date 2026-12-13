# exllamav3 fused decode MoE kernels (vendored)

Source: exllamav3 (MIT, turboderp - https://github.com/turboderp-org/exllamav3; licence in ../LICENSE), files from
exllamav3/exllamav3_ext at fork commit 6794b382 (upstream v1.7.3 base), vendored 13 Dec 2026 for Xolotl's routed EXL3
experts (src/kernels/cuda/exl3_coop.cu, exl3::expert_coop).

Changes from upstream (all marked "Xolotl" in the files):
- the torch front end is compiled out (EXL3_COOP_NO_TORCH): exl3_moe_coop_prepare / _run / exl3_moe_coop; Xolotl fills
  MoeCoopParams itself and calls exl3_moe_coop_launch.
- shim/c10/util/Exception.h: TORCH_CHECK without libtorch (throws std::runtime_error).
- quant/exl3_devctx.cu: the c10 device guard replaced by cudaSetDevice + restore.
- the fp32 single-slot path (exl3_gemv_fp32.cu) and graph.cuh are not vendored; single slots take the dp4a path.
- MOE_COOP_ACT_DS4 (5): DeepSeek-V4 clamped SwiGLU, silu(min(g, L)) * clamp(u, -L, L), the formula of
  src/kernels/cuda/exl3_gemv.cu (upstream's SILU + limit clamps after the silu).
- EXL3_COOP_MUL1_ONLY: integer-K instances for the mul1 codebook only (every XQ-EXL3 record), a quarter of the build.

Build flags as upstream: -O3 --use_fast_math --expt-relaxed-constexpr.
