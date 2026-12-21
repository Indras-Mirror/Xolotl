# Kernel Optimizations Ready for GPU Verification (22 Dec 2026)

Static audit + implementations prepared while the GPUs were occupied (3060 at 85% / 4090 at 5.6 GiB used).
**No GPU benchmarks or GPU parity tests were run.** Compile-verified only; run the checks below on a free GPU
before treating any change as a measured speedup or flipping defaults.

Related queue: [PERF-QUEUE-1214.md](PERF-QUEUE-1214.md).

## Inventory

### 1. Shared EXL3 CUDA kernels (`src/kernels/cuda/exl3_gemv.cu`)
Affects DSV4.1 1214 (`ds41_exl3_dense`, prompt chunks, fallback `expert_grouped`), Glimmer EXL3, and Mistral 5 / Nemochonk Nano EXL3 (`nc_exl3`).

| # | Change | Exactness | Risk / notes |
| --- | --- | --- | --- |
| 1a | Replace shared-memory `hadamard128_block` (15 `__syncthreads()`/transform; 45 in `exp_mid`) with register-shuffle warp `had128_warp` (4 floats/lane, 5 `__shfl_xor_sync`, 0 barriers, 0 smem) across `pre_kernel`, `post_kernel`, `rows_in_kernel`, `rows_out_kernel`, `eff_rows_kernel`, `exp_pre_gu`, `exp_mid`, `exp_post_d`. (`eff_cols_kernel` keeps block Hadamard since it rotates across rows.) | Same math modulo butterfly summation order (~1e-7 fp32). | Check `exl3_gemv_check` + `test_ds41_exl3_dense` + `test_ds41_exl3_coop`. |
| 1b | Rewrite `decode_kernel` (`decode_matrix` / `effective_rows_q8_0`): when `tr == true && k % 128 == 0 && n % 128 == 0`, launch `decode_kernel_tr_smem` (256 threads / 8 warps per 128x128 tile, `LaneWin` + vectorized `__half2` decode, padded smem transpose `[128][136]`, coalesced `uint2` stores). Upgrade fallback `decode_kernel` from v1 `window()` (32 `u16` loads/lane) + f32 roundtrip to `LaneWin` + `decode_code_h()`. | Bit-exact. | Same fp16 rounding in `decode_code_h`. |
| 1c | Specialize `K == 4` (`k2 == 8`, integer rate 4.0) inside `lane_load` / `lane_decode_words_h` using a single `uint32_t` load per lane + `__shfl_sync` from `(lane + 31) & 31` (matches `src/dsv41/vendor/exl3.cu:states4` bit-for-bit). Vectorize `decode_code2_h` with `__hfma2`/`__hadd2` for `cb == 0/1/2`. Add `__ldg` on `xg` reads in `main_kernel_t`. | Bit-exact. | Verify `K=4` (`k2=8`) against host oracle in `exl3_gemv_check` and `test_ds41_exl3_coop`. |
| 1d | Skip the second `red` `__syncthreads()`? Kept `if (!first)` (already block-uniform) in `tile_col_grp` to avoid increasing register pressure before sm_86/sm_89 occupancy can be measured. | Unchanged. | Revisit after profiling `GB=8` prompt chunks. |

### 2. DSV4.1 1214 coop & CPU paths (main repo)

| # | File | Change | Exactness |
| --- | --- | --- | --- |
| 2a | `third_party/exllamav3/coop/quant/exl3_moe_coop.cu` | Add `static std::mutex` around `moe_coop_smem_optin`'s `done` map (fixes concurrent data race between 4090 main thread at `ds41_moe.cpp:4987` and 3060 remote thread at `ds41_moe.cpp:1753`). | Bug fix, bit-exact. |
| 2b | `third_party/exllamav3/coop/quant/exl3_moe_coop.cu` | Log once when `EXL3_MOE_COOP_KSPLIT` is clamped by `p.slots_max / slots` (previously silently clamped to 1 for 33-64 entries when `coop_cap = 64`). Do **not** bypass the clamp (scratch is sized for `slots_max`). | Diagnostic only. |
| 2c | `tools/v41/engine/ds41_moe.cpp` | Add opt-in `STRATA_EXL3_COOP_CAP` (default 64, clamped to `[64, 256]`) so `EXL3_MOE_COOP_KSPLIT=2|4` can split safely at 33-64 entries when scratch allows. | Exact. |
| 2d | `third_party/exllamav3/coop/quant/exl3_moe_coop.cuh`, `exl3_moe_coop.cu`, `src/kernels/cuda/exl3_coop.cu` | Add `bool pre_rotated` (default `false` via zero-init) to `MoeCoopParams`. Fuse `coop_prep` + `exl3_moe_coop_rot_kernel` into `coop_prep_rot` (builds `tabs`, `sel`, `rw`, `p.runs` directly from `grp_start`, and rotates fp32 `x` rounded once through `__half` directly into `had_g`/`had_u` using warp `had128`, skipping `x16` round-trip and saving 1 kernel launch/layer for `n_entries > 1`). Opt-out: `XOLOTL_COOP_PREP_FUSE=0`. | Bit-exact vs `coop_prep` + `rot_kernel` (retains fp16 round before `suh`). |
| 2e | `tools/v41/engine/ds41_moe.cpp` | Replace pageable `cudaMemcpyAsync` of `gptr` / `meta` in `exl3_chunk_launch` with a cursor-indexed pinned host staging buffer (grows / syncs only on wrap, so back-to-back window copies never overwrite in-flight DMA). | Bit-exact. |
| 2f | `src/dsv41/vendor/exl3_cpu.cpp` | Replace per-call `std::vector<float*> ab((size_t) n);` in `band_gemm_avx512` and `band_gemm_avx2` with `thread_local std::vector<float*> ab;`. | Bit-exact. |

### 3. Nemochonk Nano / Mistral 5 (`worktrees/nano-exl3`)

Note: uncommitted files `nc_cpu_mxfp4.cpp`, `nc_engine.cu`, and `nc_sampling.hpp` in `worktrees/nano-exl3` were **not touched**.

| # | File | Change | Exactness |
| --- | --- | --- | --- |
| 3a | `src/mistral5/nc_exl3.cu` | `band_n`: change `std::vector<float> xh` to `thread_local` (eliminates heap alloc on every 128-output band on the CPU lane). | Bit-exact. |
| 3b | `src/mistral5/nc_exl3.cu` | `nc_exl3_experts_gpu`: cursor-indexed pinned host staging buffer for packed `[jobs1, jobs2, tok, wt]` (eliminates pageable `cudaMemcpyAsync` driver staging per bucket without overwrite races). | Bit-exact. |
| 3c | `src/mistral5/nc_exl3.cu` | `nc_exl3_linear`: skip redundant `k_f32_to_out` copy on the GEMM path when `c_f32 == true` (write `rows_out` directly to `C`). Vectorize `k_bf16_to_f32` / `k_f32_to_out` with `uint4`/`float4` fast paths. | Bit-exact. |
| 3d | `src/mistral5/nc_exl3.cu` | `nc_exl3_experts_rows`: fuse `k_gather_idx` + `rows_in` (reads bf16 `latent_in` directly into fp16 rotated `s.rr`, skipping fp32 `s.rx` write/read + 1 launch) and fuse `rows_out` + `k_act` (writes clamped-ReLU^2 output directly into `s.rh`, skipping 1 launch). Vectorize `k_scatter_idx` with `float4` reads where aligned. Saves **2 launches/expert** + fp32 `s.rx` round-trip. | Bit-exact (same rounding, butterfly order ~1e-7). |
| 3e | `src/mistral5/nc_kernels.cu` | `k_mxfp4_w1_act_grouped` & `k_mxfp4_w2_accum_grouped`: hoist `sc_half` out of the 4x `u` loop (scale the 32-element block accumulator once per block, 4x fewer scale FMULs; E8M0 is a power of 2, matching `dot32_mxfp4_bf16`). | Exact (power-of-2 scale, modulo subnormal edge). |
| 3f | `src/mistral5/nc_kernels.cu` | `k_mxfp4_w1_tc_grouped` & `k_mxfp4_w2_tc_grouped` (Ampere/Ada `sm_80..sm_90` WMMA path): replace serial nibble `d_e2m1_2x_reg` + `nc_f32_to_bf16_dev` + 16 scalar 2-byte `s_W` stores with branchless `prmt.b32` E2M1 -> BF16x2 LUT + `uint2`/`uint4` smem stores, and double-buffer `s_A`/`s_W` (~6 KB total) to cut `__syncthreads()` in half inside the `blk` loop. | Bit-exact (exact same E2M1 * E8M0 -> BF16 values). |
| 3g | `src/mistral5/nc_kernels.cu` | `k_mqa_attn_split`: double-buffer `s_dot[2][8]` to drop the trailing `__syncthreads()` (4,096 -> 2,048 barriers/block at `topk=2048`). | Bit-exact. |
| 3h | `src/mistral5/nc_kernels.cu` | Vectorize elementwise/layout kernels (`k_add_bf16`, `k_add_f32`, `k_bf16_to_f16`, `k_f16_to_bf16`, `k_bf16_to_f32_cvt`, `k_f32_to_bf16_cvt`) with `uint4`/`float4` fast paths + scalar tail. | Bit-exact. |

Also note: `worktrees/nano-exl3/src/kernels/cuda/exl3_gemv.cu` was identical to main before these edits; mirror `src/kernels/cuda/exl3_gemv.cu` into `worktrees/nano-exl3` when rebasing/merging so Mistral 5 gets items 1a-1c too.

## How to verify when a GPU frees up

### Main repo (`build-xolotl/`)
```bash
# Build (already compile-checked without GPU)
ninja -C build-xolotl ds41_generate test_ds41_exl3_coop test_ds41_exl3_dense exl3_gemv_check

# Parity + microbench: coop vs grouped (check prep fuse on/off + KSPLIT with larger cap)
build-xolotl/test_ds41_exl3_coop --cache ~/v41-work/perf-1221/exl3cache --device 0 --iters 200
XOLOTL_COOP_PREP_FUSE=0 build-xolotl/test_ds41_exl3_coop --cache ~/v41-work/perf-1221/exl3cache --device 0 --iters 200
EXL3_MOE_COOP_WIDE=0 EXL3_MOE_COOP_KSPLIT=2 build-xolotl/test_ds41_exl3_coop --cache ~/v41-work/perf-1221/exl3cache --device 0 --iters 200

# Dense EXL3 kernel check (had128_warp, decode_kernel_tr_smem, K=4 fast path)
build-xolotl/test_ds41_exl3_dense
build-xolotl/exl3_gemv_check <dump-dir>   # if dump dir available

# Full 1214 serve A/B (TEMP=0, see PERF-QUEUE-1214.md)
STRATA_EXL3_COOP_CAP=128 EXL3_MOE_COOP_KSPLIT=2 bash ~/v41-work/perf-1221/next_arms.sh coop128k2
```

### `worktrees/nano-exl3`
```bash
# Configure/build xolotl-mistral + xolotl-mistral-exl3-test in its build dir
./<build>/xolotl-mistral-exl3-test --dense
# Also run existing Mistral 5 unit test suite (nc_unit_test.cpp) for MXFP4 grouped + WMMA + MQA split + elementwise parity
./<build>/xolotl-mistral-test
```

## Build & RTX 3060 (`sm_86`) verification results (22 Dec 2026)

All GPU runs pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (RTX 3060, 28 SMs). GPU 1 (RTX 4090) was not touched.

### Main repo (`build-xolotl/`)
- Build: `ninja -C build-xolotl ds41_generate test_ds41_exl3_coop test_ds41_exl3_dense exl3_gemv_check` — **EXIT 0**.
- `test_ds41_exl3_dense` (K 1.5 / 5.0 / 6.0 / 8.0, G 1–3, T 1–600): **PASS**.
- `test_exl3_k4` (scratch test comparing new `exl3_gemv.cu` vs `HEAD:src/kernels/cuda/exl3_gemv.cu` across `k2={3,4,5,6,7,8,10,12,16} x cb={0,1,2}`):
  - `decode_matrix(tr=0,1)`: **BIT-EXACT** vs host oracle (`exl3_ref.cpp`).
  - `grouped_linear_v`: **PASS** (`rel <= 2e-3`).
  - `decode_matrix(tr=1)` `5120x2304` on RTX 3060 (200 iters):
    | rate | HEAD (us) | new (us) | speedup | out BW |
    | --- | ---: | ---: | ---: | ---: |
    | k2=3 (1.5 bpw) | 258.5 | **106.1** | **2.44x** | 91 -> 222 GB/s |
    | k2=6 (3.0 bpw) | 259.3 | **109.8** | **2.36x** | 91 -> 215 GB/s |
    | k2=8 (4.0 bpw) | 254.6 | **111.4** | **2.29x** | 93 -> 212 GB/s |
- `test_ds41_exl3_coop` on real 1214 fixtures (`3_3`, `4_3`, `6_3`, symlinked from `~/v41-work/perf-1221/exl3cache` as `e00i_<k2g>_3.bin`, 200 iters): **PASS** (`non-mul1 records seen: 0`).
  - `XOLOTL_COOP_PREP_FUSE=1` vs `=0`: **identical** `rel max` / `rms` on all 15 cases; `coop` time improved across most shapes (`3_3 decode6` 402.9 -> 396.9 us, `3_3 decode8` 539.8 -> 530.2 us, `4_3 verify5x8` 551.0 -> 536.3 us, `6_3 verify3x6` 407.1 -> 400.2 us, `6_3 verify5x8` 570.3 -> 559.4 us).
  - `WIDE` / `KSPLIT` sweep on RTX 3060 (28 SMs): `WIDE=1 KSPLIT=1` (default) won every case; `WIDE=0` was 25–50% slower; `KSPLIT=2|4` were slower on the 28-SM 3060 (new clamp warning fired as expected at 40 entries with `coop_cap=64`).

### `worktrees/nano-exl3`
- Compile: `nc_exl3.cu` and `nc_kernels.cu` compiled cleanly with `nvcc` for `sm_86;sm_89`.
- `test_nc_opts` (scratch parity + microbench comparing new `nc_kernels.cu` vs `HEAD:src/mistral5/nc_kernels.cu` on RTX 3060, 200 iters):
  | kernel | parity | HEAD (us) | new (us) | delta |
  | --- | --- | ---: | ---: | ---: |
  | `nc_add_bf16` & `nc_add_f32` (aligned + unaligned + odd tails) | **PASS** (exact) | - | - | - |
  | `nc_mxfp4_experts_gpu_grouped(tc=0)` | **PASS** (`max_abs=9.77e-4`, identical) | 22.25 | 22.18 | -0.3% |
  | `nc_mxfp4_experts_gpu_grouped(tc=1)` | **PASS** (`max_abs=1.95e-3`, identical) | 19.98 | **17.98** | **-10.0%** |
  | `nc_mqa_attention(topk=1024, BF16)` | **PASS** (`max_abs=6.06e-5`, identical) | 63.93 | **61.00** | **-4.6%** |
- `test_nc_exl3` (scratch parity test of all `nc_exl3.cu` changes vs `exl3_ref.cpp` on RTX 3060, `L=256 I=512 rows=32`):
  - `nc_exl3_experts_rows` (fused `k_gather_rows_in`, fused `k_rows_out_act`, vectorized `k_scatter_idx`): **PASS** (`rel max 2.623e-03`).
  - `nc_exl3_experts_gpu` (pinned cursor staging ring, 2 groups x 5 rows): **PASS** (`rel max 2.335e-03`).
  - `nc_exl3_linear` (GEMM path `c_f32=1` direct `rows_out` + `c_f32=0`): **PASS** (`rel max 3.920e-04` / `2.693e-03`).

### RTX 4090 (`sm_89`, 128 SMs) verification & measured A/Bs (22 Dec 2026)

Run in parallel inside the 14 GiB headroom during Nano Kintsugi (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, 1 CPU core, < 1 GiB VRAM; `/media/mal/NVME1TB/xol-nano-exl3-build` untouched).

- **`test_exl3_k4` (`decode_matrix(tr=1)` `5120x2304`, BIT-EXACT across `k2={3,4,5,6,7,8,10,12,16} x cb={0,1,2}`):**
  | rate | HEAD (us) | new (us) | speedup | out BW |
  | --- | ---: | ---: | ---: | ---: |
  | k2=3 (1.5 bpw) | 81.8 | **16.5** | **4.96x** | 288 -> **1,426 GB/s** |
  | k2=6 (3.0 bpw) | 89.1 | **16.3** | **5.47x** | 265 -> **1,447 GB/s** |
  | k2=8 (4.0 bpw) | 88.8 | **15.7** | **5.66x** | 266 -> **1,503 GB/s** |
- **`test_nc_opts` (`nc_kernels.cu` vs `HEAD`, exact parity):**
  | kernel | HEAD (us) | new (us) | delta |
  | --- | ---: | ---: | ---: |
  | `nc_add_bf16` & `nc_add_f32` | PASS | PASS | exact |
  | `nc_mxfp4_experts_gpu_grouped(tc=0)` | 11.79 | 11.48 | -2.6% |
  | `nc_mxfp4_experts_gpu_grouped(tc=1)` | 17.04 | **13.32** | **-21.8%** |
  | `nc_mqa_attention(topk=1024, BF16)` | 43.56 | **41.63** | **-4.4%** |
- **`test_nc_exl3`:** `nc_exl3_experts_rows` PASS (`2.623e-03`), `nc_exl3_experts_gpu` PASS (`2.335e-03`), `nc_exl3_linear` GEMM `c_f32=1` / `0` PASS (`3.920e-04` / `2.693e-03`).
- **`test_ds41_exl3_coop` (real 1214 `3_3`, `4_3`, `6_3` fixtures, 200 iters):** ALL PASS (`non-mul1 records seen: 0`).
  - `PREP_FUSE=1` vs `=0`: identical `rel max`/`rms` across all 15 cases (e.g. `4_3 decode6` 90.6 -> 85.1 us, `4_3 decode8` 126.4 -> 110.6 us, `6_3 verify5x8` 166.3 -> 153.5 us; some cases noisy due to concurrent CPU load).
  - `WIDE=0` was slower than `WIDE=1` on the 4090 too (e.g. `3_3 verify5x8` 212.1 vs 125.8 us, `3_3 decode6` 132.7 vs 99.7 us).
  - `WIDE=1 KSPLIT=2` helped `decode6`/`decode8`/`verify3x6` on a few shapes (`3_3 decode6` 83.1 us, `3_3 decode8` 111.4 us, `4_3 verify3x6` 82.9 us, `6_3 verify3x6` 85.3 us), with the clamp warning firing at 40 entries (`coop_cap=64`). Re-run `WIDE=1 KSPLIT=2` with `STRATA_EXL3_COOP_CAP=128` on an idle 4090.

### Sync status & still pending
- Synced `src/kernels/cuda/exl3_gemv.cu` and `src/dsv41/vendor/exl3_cpu.cpp` from main into `worktrees/nano-exl3` (verified `exl3_cpu.cpp` diff is only our 2-line `thread_local` change).
- `src/mistral5` lives on branch `nano-exl3` (not `public`), and both worktrees hold other uncommitted work (`perf-1221` DSpark fix on `public`; `nc_cpu_mxfp4.cpp` / `nc_engine.cu` / `nc_sampling.hpp` on `nano-exl3`), so nothing was committed or merged to `public` yet.
- Pending on an idle 4090:
  1. Rebuild `/media/mal/NVME1TB/xol-nano-exl3-build` after `nano_kintsugi.py` finishes.
  2. Re-run `test_ds41_exl3_coop` with `STRATA_EXL3_COOP_CAP=128 EXL3_MOE_COOP_KSPLIT=2` and run the queued 1214 serve A/Bs from [PERF-QUEUE-1214.md](PERF-QUEUE-1214.md) (`TEMP=0`).
