# Fused NVFP4 prefill attention for DS4.1

**This is a precision change, not a speed-up that keeps the text.** It is opt-in
(`STRATA_ATTN_FUSED_MIN_ROWS`, default off) and runs on prompt rows only. With the switch unset the
engine is byte-identical to the path without it. With it on, PV accumulates in FP32 instead of FP16,
which changes logits slightly:

| Checkpoint (RTX 5080, 12K-token one-shot) | Prefill, end to end | PPL off -> on | Top-1 agreement | Mean KL |
|---|---|---|---|---|
| DS4.1 1017 (2026-11-29) | **-2.7%** (8,126-token prompt, live settings, 4 interleaved pairs) | 7.5215 -> 7.5006 | 94.73% | 0.0107 |
| DS4.1 1214 XQ-EXL3 (2026-12-19) | ~-1 to -2% (one run each, within noise) | 7.6263 -> 7.6269 | 93.09% | 0.0213 |
| Control, 1214: dense q6_K vs q5_K requant (an accepted precision choice) | - | 7.7076 vs 7.6263 | 90.46% | 0.0366 |

The gain depends on how much of the prompt time is attention. On the 1214 run above the routed
experts took 46-49 s of 60 s (about 31 s of it waiting on the expert file), so attention is a small slice;
setups that keep more experts resident leave more of the prompt to attention.

The production path (CUR) gathers selected NVFP4 cache rows into an FP16 buffer before
flash attention. The fused path decodes NVFP4 inside the K/V tile load and reuses the
decoded tile in shared memory. Both paths use the same selected IDs, sliding-window
rows, causal masks, Q scaling, and per-head sinks. Fused uses FP16 operands and FP32
accumulators for both QK and PV. CUR's 512-wide CUDA MMA uses FP16 PV accumulation.
Fused keeps the online softmax state and split merge in FP32. The custom op
runs on the ggml graph stream, depends on the compressed cache write, and
returns FP32 output to the same inverse RoPE.

## Dispatch

Set `STRATA_ATTN_FUSED_MIN_ROWS=64` before starting the engine to opt in.
`ds41_generate` also accepts `XOLOTL_ATTN_FUSED_MIN_ROWS`,
`XOLOTL_ATTN_FUSED_SPLITS`, and `XOLOTL_ATTN_STATS`. When both forms are set,
the `XOLOTL_` value takes precedence. The standalone benchmark reads its
environment directly without alias translation.

The threshold applies to the actual width of each marked prefill or prompt chunk.
With the threshold unset or invalid, the engine uses the existing production
attention graph and kernels. Single-token decode, lookup verification, DSpark
verification, and shared rows-mode or mixed-slot graphs use CUR at every threshold.
Prompt replay or seeding can opt in because it consumes known prompt tokens.

Fused requires NVIDIA CUDA with the patched ggml custom-op hook and a ready device.
The existing `STRATA_KV_GATHER=1` path must be enabled and F16 gather must stay
enabled (the CUDA default). Fused uses 64 query heads of width 512, a 128-row
sliding window, and up to 512 selected compressed slots in a contiguous NVFP4 cache. Window-only
layers, CPU, widths above 2,048, and unsupported layouts use CUR. Device readiness
is an eligibility check. A CUDA error during launch checking or stream
synchronization can abort the process through ggml, with no fused-to-CUR retry.

With a positive threshold, `attn_router` disables graph caching, small-pass caching,
and tail graph eligibility for passes marked by the coarse prefill predicate.
This happens before the per-layer and device checks, so a marked pass can use
CUR math with a different graph lifecycle or submission behavior. The VRAM fit
estimator sizes CUR graphs only.

- `STRATA_ATTN_STATS=1` reports `ATTNSTATS` graph-node counts for CUR and fused
  attention by row count after successful submission or compute. Shared graphs
  can be counted for each participating request. Asynchronous submission confirms
  enqueueing. Kernel completion is separate.
- `STRATA_ATTN_FUSED_SPLITS=1..10` forces a split count for diagnostics. Allocation
  and launch share the value cached on first use. The default uses 10 splits for
  1–3 rows, 4 for 4–16, and 1 above 16. At 2,048 rows and 10 splits, the additional
  scratch alone is about 2.50 GiB.
- Unset the threshold and its alias and restart to return to CUR.

## Measured attention speed

The historical stage C canary on the frozen RTX 5080 build used live DSpark and
lookup settings. For an 8,126-token prompt, mean prefill fell 2.7%, from 15.70 s
off to 15.28 s on. Fused was faster in three of four interleaved pairs. Mean TTFT
was 18.34 s off and 17.57 s on. DSpark accepted 2.516 versus 2.484 tokens per
pass, and lookup accepted 0.885 versus 0.904. Decode throughput was within
run-to-run variation. Vision, resumed chat, concurrent requests, and tool calls
passed the live smoke checks. Live observation was ongoing.

The earlier pre-fix stage X run gives historical context for the upper end of
the observed prefill reductions. At threshold 64, the same prompt length averaged
1.97 s (12%) faster across three pairs after excluding the initial cold pair.
The historical VRAM check saw minimum cap-free memory of 5.88 GiB off and
5.85 GiB on, with identical prompt-cap decisions and no graph allocation failures.
Clean-port performance is pending measurement.

Historical microbench results. Speedup is CUR time divided by fused
time. The RTX 5060 Ti full sweep used occupied contexts from 4K through 128K and 20
repeats. The RTX 5080 quick sweep used 4K and 128K and 10 repeats. Both used
compression ratios 1 and 2. Cold runs evicted L2 between samples.

| Rows | RTX 5060 Ti warm (×) | RTX 5060 Ti cold (×) | RTX 5080 warm (×) | RTX 5080 cold (×) |
|---|---:|---:|---:|---:|
| 1 | 0.84 | 0.53 | 0.53–0.66 | 0.37 |
| 24 | 1.03 | 0.79 | 0.96 | 0.65–0.71 |
| 32 | 1.32 | 1.03 | 1.22–1.27 | 0.84–0.90 |
| 48 | 1.59 | 1.32 | 1.01 | 0.80–0.83 |
| 64 | 2.26 | 1.86 | 1.36–1.38 | 1.11–1.16 |
| 128–512 (5080 measured at 512) | 2.25–2.47 | 2.19–2.29 | 2.2–2.5 | 2.2–2.4 |

The quick split sweeps tested counts 1 through 10. These are the recorded fastest
counts per GPU and cache state. Several 5060 Ti cold results were effectively tied
(at most 1.02× gain over the default). On the 5080, forcing four splits at 24 and
48 rows improved fused cold time by 1.47× and 1.30× versus its default split count.
At 512 rows the 5080 favored one split.

| Rows | RTX 5060 Ti cold (36 SMs) | RTX 5060 Ti warm | RTX 5080 cold (84 SMs) | RTX 5080 warm |
|---|---:|---:|---:|---:|
| 1 | 8 | 1 | 10 | 10 |
| 4 | 1 | 2 | 10 | 10 |
| 7 | 4 | 1 | 10 | 10 |
| 16 | 6 | 2 | 5 | 4 |
| 24 | 10 | 1 | 4 | 4 |
| 32 | 10 | 1 | 7 | 4 |
| 48 | 5 | 3 | 4 | 4 |
| 64 | 3 | 2 | 3 | 3 |
| 512 | 6 | 4 | 1 | 1 |

## Numerics and limits

The post-fix RTX 5060 Ti fixture passed all 36 cases. At 64, 128 and 512 rows,
relative L2 against FP64 was 3.4–3.6e-4 for fused and 6.8–7.3e-4 for CUR.
Fused versus CUR was 6.5–7.0e-4. On the RTX 5080 12K-token one-shot quality
run with `--route-bias-file 0` and DSpark off, PPL moved from 7.5215 to 7.5006.
Argmax agreement was 94.73% and mean KL was 0.010692. Enabling fused attention
changes numerical results and can change tokens, routing, and downstream
speculative acceptance. Repeat the historical canary checks on this clean
production-base build.

DS4.1 1214 XQ-EXL3 on the same RTX 5080 (Windows, 12,000 tokens of this repository's docs, the
production serve arguments as a one-shot with `--ppl --dump-logits`, exact routing, DSpark off):
with the switch unset this branch and the base build wrote byte-identical logits (`cmp`, KL 0, top-1
1.0000). With `STRATA_ATTN_FUSED_MIN_ROWS=64`, `ATTNSTATS` counted 912 fused and 48 CUR attention
nodes (row widths 224 and 512), PPL moved 7.6263 -> 7.6269, top-1 agreement was 93.09% and mean KL
0.0213 (p99 0.185). For scale, changing only the dense requant on that run (q6_K vs q5_K) gives
90.46% and KL 0.0366. `tools/v41/logits_kl.py` computes these from two `--dump-logits` files.

The rule that decode, DSpark verify and prompt-lookup verify never take the fused path is a test, not
only this page: `pass_v` callers name `kPromptPass` or `kVerifyPass` (no default), and
`test_ds41_attn_dispatch` (no model, no GPU) checks `ds41_attn::eligible` over thresholds 0 to 1M and
0 to 4,096 rows; a copy with the prefill term removed fails 506 of its checks.

The production MMA kernel handles fully masked leading tiles with a
negative-infinity sink. The legacy benchmark WMMA kernel keeps its original
behavior and can produce a NaN for that case. Production causal attention always
exposes the current window token. The standalone split merge assumes at least
one partition has a finite LSE.

Both fused kernel variants widen the Q row and packed-cache byte offset
expressions before multiplication. The legacy WMMA kernel also uses the Q
offset for output. Other index products and the benchmark references retain
their existing bounds and rely on valid visible IDs and storage.

## How to test

Use the pinned llama.cpp tree with the Xolotl ggml patch
(`tools/xolotl/ggml/xolotl-ggml.patch`), applied by
`bash tools/xolotl/fetch-llama.sh`. Configure the normal NVIDIA CUDA build with
`-DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_MMQ_KQUANTS=ON`,
`-DSTRATA_GGML_DIR=<path-to-patched-llama.cpp>`, and
`-DCMAKE_CUDA_ARCHITECTURES=<your-SM>` (120 for the measured Blackwell GPUs).
Production fused attention builds when ggml-cpu, NVIDIA ggml-cuda and the
custom-op hook are available. CPU-only and HIP builds skip it. The standalone
benchmark defaults to OFF. Enable it with `-DSTRATA_BENCH_DS41_ATTN=ON` and
the patched backend, including its DS4.1 ops. Build validation covers Windows
SM120 and CPU-only. Linux and other CUDA architectures remain unverified.

Unset `STRATA_ATTN_FUSED_MIN_ROWS` for the host-only dry dispatch check. It
compares synthetic graphs. Engine entry points and model output parity require
separate checks.

```powershell
cmake --build build-attn --target ds41_generate bench_ds41_attn
.\build-attn\bench_ds41_attn.exe --dispatch-dry
.\build-attn\bench_ds41_attn.exe --dry-run --quick
```

The benchmark uses the first visible CUDA device. The runner's optional
`-Device` value sets `CUDA_VISIBLE_DEVICES` for the benchmark invocation
and accepts a CUDA ordinal or GPU UUID. Without it, the runner inherits
the current visibility setting.

```powershell
.\tools\v41\engine\run_bench_ds41_attn.ps1 -Device 0 -DispatchTest
.\tools\v41\engine\run_bench_ds41_attn.ps1 -Device 0 -Quick
```

When invoking the executable directly for GPU tests, set
`GGML_CUDA_MXFP4_WMMA=1` and unset `GGML_CUDA_INDEXER_VEC`.
`STRATA_BENCH_DS41_ATTN_LEGACY=1` selects the legacy WMMA kernel in a
single-case run for diagnostics.

For a deployment canary, first compare deterministic switch-off output bytes
(such as dumped logits or token IDs) on the old and rebuilt binaries with the
same inputs. Leave the threshold and stats switches and their aliases unset.
Confirm fused dispatch separately with
`STRATA_ATTN_STATS=1`. Then interleave threshold unset and 64 on the rebuilt
binary with the real lookup and DSpark settings. Cover cold and reused prompts,
short and long prompts, and the deployed context caps. Compare prefill, TTFT,
available VRAM, fit decisions, completion, decode throughput, and speculative
acceptance.
