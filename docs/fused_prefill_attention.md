# Fused NVFP4 prefill attention for DS4.1

The production path (CUR) gathers selected NVFP4 cache rows into an FP16 buffer before
flash attention. The fused path decodes NVFP4 inside the K/V tile load and reuses the
decoded tile in shared memory. Both paths use the same selected IDs, sliding-window
rows, causal masks, Q scaling, and per-head sinks. Fused uses FP16 operands and FP32
accumulators for both QK and PV. CUR's 512-wide CUDA MMA uses FP16 PV accumulation.
Fused keeps the online softmax state and split merge in FP32. The custom op
runs on the ggml graph stream, depends on the compressed cache write, and
returns FP32 output to the same inverse RoPE.

## Dispatch

Set `STRATA_ATTN_FUSED_MIN_ROWS=64` before starting the engine to opt in. The
threshold applies to the actual width of each marked prefill or prompt chunk.
With the threshold unset or invalid, the engine uses the existing production
attention graph and kernels. Single-token decode, lookup verification, DSpark
verification, and shared rows-mode or mixed-slot graphs use CUR at every threshold.
Prompt replay or seeding can opt in because it consumes known prompt tokens.

Fused requires NVIDIA CUDA with the patched ggml custom-op hook and a ready device.
The existing `STRATA_KV_GATHER=1` path must be enabled and F16 gather must stay
enabled (the CUDA default). Fused uses 64 query heads of width 512, a 128-row
sliding window, and up to 512 selected compressed slots in a contiguous NVFP4 cache. Window-only
layers, CPU, widths above 2,048, and unsupported layouts use CUR. CUDA launch errors
fail the active request. The VRAM fit estimator still sizes a CUR graph.

- `STRATA_ATTN_STATS=1` reports executed CUR and fused nodes by row count. Shared
  graphs can be counted for each participating request.
- `STRATA_ATTN_FUSED_SPLITS=1..10` forces a split count for diagnostics. Allocation
  and launch share the value cached on first use. The default policy uses 10 splits for 1–3
  rows, 4 for 4–16, and 1 above 16. The split sweep below is measurement data.
- Remove the threshold and restart to return to CUR.

## Measured attention speed

Historical BWL-12 step 3 microbench results. Speedup is CUR time divided by fused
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

In the pre-fix RTX 5080 interleaved serve A/B at threshold 64, the 8,126-token
prompt averaged 1.97 s (12%) faster over three pairs after excluding the initial
cold pair. Decode throughput showed no systematic change. The historical VRAM
check saw minimum cap-free memory of 5.88 GiB off and 5.85 GiB on, with identical
prompt-cap decisions and no graph allocation failures.

The later RTX 5080 canary on the frozen bwl3 build used live DSpark and lookup
settings. Four interleaved pairs averaged 15.70 s off and 15.28 s on for prefill
(2.7% faster), with mean TTFT of 18.34 s off and 17.57 s on. DSpark accepted
2.516 versus 2.484 tokens per pass, and lookup acceptance was 0.885 versus
0.904. Decode throughput was within run-to-run variation. Vision, resumed
chat, concurrent requests, and tool calls passed the historical live smoke.

## Numerics and limits

The post-fix RTX 5060 Ti fixture passed all 36 cases. At 64, 128 and 512 rows,
relative L2 against FP64 was 3.4–3.6e-4 for fused and 6.8–7.3e-4 for CUR.
Fused versus CUR was 6.5–7.0e-4. On the RTX 5080 12K-token one-shot quality
run with `--route-bias-file 0` and DSpark off, PPL moved from 7.5215 to 7.5006.
Argmax agreement was 94.73% and mean KL was 0.010692. Enabling fused attention
changes numerical results and can change tokens, routing, and downstream
speculative acceptance. Repeat the historical canary checks on this clean
production-base build.

The kernel handles fully masked leading tiles with a negative-infinity sink.
Production causal attention always exposes the current window token. The
standalone split merge assumes at least one partition has a finite LSE.

## How to test

Configure the normal patched CUDA build with `-DCMAKE_CUDA_ARCHITECTURES=120`
and `-DSTRATA_BENCH_DS41_ATTN=ON`. The benchmark target defaults to OFF.
Run the dry modes with both the threshold and `BWL12_ALLOW_5080` unset.

```powershell
cmake --build build-attn --target ds41_generate bench_ds41_attn
.\build-attn\bench_ds41_attn.exe --dispatch-dry
.\build-attn\bench_ds41_attn.exe --dry-run --quick
```

The PowerShell runner retains the original two-GPU lab layout and lock path.
On that setup, run the following on the idle RTX 5060 Ti with
`BWL12_ALLOW_5080` unset.

```powershell
.\tools\v41\engine\run_bench_ds41_attn.ps1 -DispatchTest
.\tools\v41\engine\run_bench_ds41_attn.ps1 -Quick
```

For a deployment canary, first compare switch-off output bytes on the old and
rebuilt binaries with the same inputs. Confirm fused dispatch separately with
`STRATA_ATTN_STATS=1`. Then interleave threshold unset and 64 on the rebuilt
binary with the real lookup and DSpark settings. Cover cold and reused prompts,
short and long prompts, and the deployed context caps. Compare prefill, TTFT,
available VRAM, fit decisions, completion, decode throughput, and speculative
acceptance.
