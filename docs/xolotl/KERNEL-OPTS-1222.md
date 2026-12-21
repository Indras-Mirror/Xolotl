# EXL3 kernel optimizations (22 Dec 2026)

Measured in isolation (kernel tests); the serve-level effect on 1214 is not in this document.

## Changes

### 1. Shared EXL3 CUDA kernels (`src/kernels/cuda/exl3_gemv.cu`)
Affects DeepSeek-V4.1 1214 (EXL3 dense projections, prompt chunks, the fallback `expert_grouped`) and Glimmer EXL3.

| # | Change | Exactness | Risk / notes |
| --- | --- | --- | --- |
| 1a | Replace shared-memory `hadamard128_block` (15 `__syncthreads()`/transform; 45 in `exp_mid`) with register-shuffle warp `had128_warp` (4 floats/lane, 5 `__shfl_xor_sync`, 0 barriers, 0 smem) across `pre_kernel`, `post_kernel`, `rows_in_kernel`, `rows_out_kernel`, `eff_rows_kernel`, `exp_pre_gu`, `exp_mid`, `exp_post_d`. (`eff_cols_kernel` keeps block Hadamard since it rotates across rows.) | Same math modulo butterfly summation order (~1e-7 fp32). | Check `exl3_gemv_check` + `test_ds41_exl3_dense` + `test_ds41_exl3_coop`. |
| 1b | Rewrite `decode_kernel` (`decode_matrix` / `effective_rows_q8_0`): when `tr == true && k % 128 == 0 && n % 128 == 0`, launch `decode_kernel_tr_smem` (256 threads / 8 warps per 128x128 tile, `LaneWin` + vectorized `__half2` decode, padded smem transpose `[128][136]`, coalesced `uint2` stores). Upgrade fallback `decode_kernel` from v1 `window()` (32 `u16` loads/lane) + f32 roundtrip to `LaneWin` + `decode_code_h()`. | Bit-exact. | Same fp16 rounding in `decode_code_h`. |
| 1c | Specialize `K == 4` (`k2 == 8`, integer rate 4.0) inside `lane_load` / `lane_decode_words_h` using a single `uint32_t` load per lane + `__shfl_sync` from `(lane + 31) & 31` (matches `src/dsv41/vendor/exl3.cu:states4` bit-for-bit). Vectorize `decode_code2_h` with `__hfma2`/`__hadd2` for `cb == 0/1/2`. Add `__ldg` on `xg` reads in `main_kernel_t`. | Bit-exact. | Verify `K=4` (`k2=8`) against host oracle in `exl3_gemv_check` and `test_ds41_exl3_coop`. |
| 1d | Skip the second `red` `__syncthreads()`? Kept `if (!first)` (already block-uniform) in `tile_col_grp` to avoid increasing register pressure before sm_86/sm_89 occupancy can be measured. | Unchanged. | Revisit after profiling `GB=8` prompt chunks. |

### 2. DeepSeek-V4.1 1214 coop and CPU paths

| # | File | Change | Exactness |
| --- | --- | --- | --- |
| 2a | `third_party/exllamav3/coop/quant/exl3_moe_coop.cu` | Add `static std::mutex` around `moe_coop_smem_optin`'s `done` map (fixes concurrent data race between 4090 main thread at `ds41_moe.cpp:4987` and 3060 remote thread at `ds41_moe.cpp:1753`). | Bug fix, bit-exact. |
| 2b | `third_party/exllamav3/coop/quant/exl3_moe_coop.cu` | Log once when `EXL3_MOE_COOP_KSPLIT` is clamped by `p.slots_max / slots` (previously silently clamped to 1 for 33-64 entries when `coop_cap = 64`). Do **not** bypass the clamp (scratch is sized for `slots_max`). | Diagnostic only. |
| 2c | `tools/v41/engine/ds41_moe.cpp` | Add opt-in `STRATA_EXL3_COOP_CAP` (default 64, clamped to `[64, 256]`) so `EXL3_MOE_COOP_KSPLIT=2|4` can split safely at 33-64 entries when scratch allows. | Exact. |
| 2d | `third_party/exllamav3/coop/quant/exl3_moe_coop.cuh`, `exl3_moe_coop.cu`, `src/kernels/cuda/exl3_coop.cu` | Add `bool pre_rotated` (default `false` via zero-init) to `MoeCoopParams`. Fuse `coop_prep` + `exl3_moe_coop_rot_kernel` into `coop_prep_rot` (builds `tabs`, `sel`, `rw`, `p.runs` directly from `grp_start`, and rotates fp32 `x` rounded once through `__half` directly into `had_g`/`had_u` using warp `had128`, skipping `x16` round-trip and saving 1 kernel launch/layer for `n_entries > 1`). Opt-out: `XOLOTL_COOP_PREP_FUSE=0`. | Bit-exact vs `coop_prep` + `rot_kernel` (retains fp16 round before `suh`). |
| 2e | `tools/v41/engine/ds41_moe.cpp` | Replace pageable `cudaMemcpyAsync` of `gptr` / `meta` in `exl3_chunk_launch` with a cursor-indexed pinned host staging buffer (grows / syncs only on wrap, so back-to-back window copies never overwrite in-flight DMA). | Bit-exact. |
| 2f | `src/dsv41/vendor/exl3_cpu.cpp` | Replace per-call `std::vector<float*> ab((size_t) n);` in `band_gemm_avx512` and `band_gemm_avx2` with `thread_local std::vector<float*> ab;`. | Bit-exact. |

## Checks

```bash
ninja -C build-xolotl ds41_generate test_ds41_exl3_coop test_ds41_exl3_dense exl3_gemv_check
build-xolotl/test_ds41_exl3_dense
build-xolotl/test_ds41_exl3_coop --cache <dir with EXL3 expert records> --device 0 --iters 200
XOLOTL_COOP_PREP_FUSE=0 build-xolotl/test_ds41_exl3_coop --cache <dir> --device 0 --iters 200   # the old prep path
```

`decode_matrix(tr=1)`, 5120 x 2304, 200 iterations, bit-exact against the host oracle for `k2` 3-16 and `cb` 0-2:

| rate | RTX 3060 before | after | speedup | RTX 4090 before | after | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k2=3 (1.5 bpw) | 258.5 us | 106.1 us | 2.44x | 81.8 us | 16.5 us | 4.96x |
| k2=6 (3.0 bpw) | 259.3 us | 109.8 us | 2.36x | 89.1 us | 16.3 us | 5.47x |
| k2=8 (4.0 bpw) | 254.6 us | 111.4 us | 2.29x | 88.8 us | 15.7 us | 5.66x |

`test_ds41_exl3_coop` on 1214 expert records: the fused prep gives the same relative errors as the old path in all 15 cases, and most
shapes are a little faster (4090: `4_3 decode8` 126.4 -> 110.6 us, `6_3 verify5x8` 166.3 -> 153.5 us; 3060: `4_3 verify5x8`
551.0 -> 536.3 us). `WIDE=0` was slower on both cards.
