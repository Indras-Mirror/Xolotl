# Fast mode: a 2-bit shadow of DeepSeek-V4.1's biggest experts

> **Opt-in and lossy (7 Nov 2026).** Faster decode for a measurable quality cost. Off unless you turn it on; the model
> file is never changed.

DeepSeek-V4.1 V4 keeps its experts in four formats. The two biggest, the 1,056 hottest experts in MXFP4 (18.8 MB each)
and the 1,778 Q3_K experts (15.2 MB), are about half of the bytes that cross the slow lanes (the RAM bus and the
NVMe drive) on every decode pass. Fast mode reads a 2-bit copy (Q2_K, ~12 MB) of each of those experts instead,
from a sidecar file next to the model. Smaller experts mean ~320 more fit in VRAM, more fit in the RAM arena, and the
file tier shrinks.

## What it does

V4, RTX 4090, Q6_K dense, 80 GiB RAM arena, 8K prompt, 512 tokens; short34 = agreement with the full model's next
token over our 34-text quality set:

|                                   | decode tok/s               | short34 top-1 | short34 NLL |
| --------------------------------- | -------------------------- | ------------- | ----------- |
| normal                            | 26.1                       | 87.01 %       | 0.512       |
| **fast (Q2_K shadow, default)**   | **33.0 (+27 %)**           | **86.16 %**   | **0.540**   |
| fast, first version (Q2_0 shadow) | 34.1 - 36.7 (+29 to +43 %) | 84.46 %       | 0.566       |

- The quality cost is under a point of top-1 agreement with the full model (the first Q2_0 version lost 2.5). Use it
  when speed matters more than the last bit of quality (long agent runs, drafts, chat); keep the normal mode for work
  where every token counts.
- Q2_K is llama.cpp's 2-bit k-quant: a scale and a minimum for every 16 weights, so its weight error is 0.27 of
  the expert's (Q2_0 with one scale per 64: 0.35, even with a searched scale). It is ~15 % bigger than Q2_0, hence a
  little less speed for much less loss.
- Also measured, and dropped: a shadow of only the MXFP4 experts (85.73 %, +24 %), the 1,000 best-ranked experts
  kept exact (85.40 %, +15 %), an imatrix-weighted Q2_0 (84.04 %, +42 %).
- Speed is one 8K run per arm, same window (the decoded text moves how many drafted tokens are accepted, so single
  runs swing by ~5 %).

Agentic coding, the [Gauntlet](../tools/gauntlet/README.md) v3-small (6 hard tasks graded by hidden tests, 10 turns,
thinking on, served settings):

|          | Gauntlet score (of 6) | Decode during the tasks |
| -------- | :-------------------: | ----------------------: |
| normal   |          4.99         |              32.6 tok/s |
| **fast** |        **4.99**       |  **41.1 tok/s (+26 %)** |

The same tasks solved and missed in both modes (04 is missed sometimes in each; 03 stays half-done every time).

## Use it

1. **Build the sidecar once** (~30 min on the CPU, ~40 GB on disk; the model is only read):

   ```bash
   CUDA_VISIBLE_DEVICES= build/ds41_generate -m /path/to/V41-XQ-1017-v4.gguf --build-shadow /fast/drive/V4.fast.x41s
   ```

   It writes `V4.fast.x41s` plus a few companion files and `V4.fast.x41s.list`, and prints the relative error per
   expert type. Put it on an NVMe drive: it is read during decode like the model itself.

   *Optional, what our numbers used:* an importance matrix, so the 2-bit copy is most exact where the inputs are
   large. Serve a set of your typical prompts once with `XOLOTL_IMATRIX_OUT=/fast/drive/V4.x41i` (it is written when
   the engine exits), then build with `XOLOTL_SHADOW_IMATRIX=/fast/drive/V4.x41i`. We used 120 prompts of
   ~500 tokens, mostly code and agent work (code 58, long agent sessions 30, reasoning 14, the rest tool calls, web,
   chat).

2. **Serve with it:**

   ```bash
   XOLOTL_SHADOW=$(cat /fast/drive/V4.fast.x41s.list)  <your usual Xolotl serve command>
   ```

   At startup the log says `shadow: N experts from ... as q2_K / q2_K`. The engine checks the sidecar was built from
   this exact model file; if it was not (or a file is damaged), it says `shadow: NOT used (...)` and serves the normal
   experts.

| switch                             | what                                                                                   |
| ---------------------------------- | -------------------------------------------------------------------------------------- |
| `XOLOTL_SHADOW=<file>[:<file>...]` | the sidecar files (the `.list`); on Windows `;` between files, as `--engram` (a drive's `:` must not split) |
| `XOLOTL_SHADOW_FROM=39,11`         | when building: which expert types get a 2-bit copy (39 = MXFP4, 11 = Q3_K)             |
| `XOLOTL_SHADOW_TYPE=10`            | when building: the 2-bit format (10 = Q2_K, the default; 42 = Q2_0, the first version) |
| `XOLOTL_SHADOW_IMATRIX=<file>`     | when building: weight the 2-bit fit by an importance matrix                            |
| `XOLOTL_IMATRIX_OUT=<file>`        | when serving: record that importance matrix (measurement only, output unchanged)       |
| `XOLOTL_SHADOW_THREADS=16`         | when building: CPU threads                                                             |

**Turn it off:** unset `XOLOTL_SHADOW`.

On Windows both names work too (`set XOLOTL_SHADOW=C:\fast\V4.fast.x41s.g10d42;C:\fast\V4.fast.x41s`); a `.list`
written by `--build-shadow` uses the platform's separator. A Windows `.list` built before 24 Nov 2026 is `:`-joined:
replace the `:` between files with `;` (a one-file list works either way).

## 1214 on Xolotl-Ada

The shadow above belongs to the V4 GGUF and its engine. DeepSeek-V4.1-Flash-1214 on [Xolotl-Ada](../src/ada/README.md) has a fast mode without a second copy:
`--route-prior 1.0`. The router then prefers experts that a card already holds, so fewer of them come from RAM and the drive.

RTX 4090 + RTX 3060, 512K context, 22 Dec 2026, one run each (long: four 300-token replies to one-sentence questions; short: 60-token replies in a ten-turn chat);
accuracy against DeepSeek's API on 15 prompts:

| `--route-prior` | Same top token | KL (API top 20) | Long replies | Short replies in a chat |
| ---: | ---: | ---: | ---: | ---: |
| off | 92.6 % | 0.126 | 15 tok/s | |
| 0.3 | 92.3 % | 0.150 | | |
| 0.5 | 91.1 % | 0.191 | 26 tok/s | 55 tok/s |
| **0.7** | 90.1 % | 0.272 | 30 tok/s | 63 tok/s |
| 1.0 | 85.4 % | 0.425 | 37 tok/s | 90 tok/s |

The V4 shadow costs under a point of agreement, this one about five points against 0.7 and seven against the model's own routing: use 1.0 for drafts, chat and long
agent runs, 0.5 or less when every token counts. The 1214's Gauntlet score of 4.50 (the API's own score) was measured at 1.0 on our previous engine, not yet on Xolotl-Ada.
