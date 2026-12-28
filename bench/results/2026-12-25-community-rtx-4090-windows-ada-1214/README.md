# DeepSeek-V4.1-Flash-1214 on Xolotl-Ada, one RTX 4090 on Windows 11, Ryzen 7 5800X3D, 128 GB RAM

Measured by [trojy13](https://github.com/trojy13) on 24 and 25 December 2026 and reported in [issue #250](https://github.com/Indras-Mirror/Xolotl/issues/250). These are two days of real agent work read from the server log,
not the standard benchmark. One machine, one model, 60 % of the experts on the SSD, `--route-prior 0.5`.

- **Build:** Xolotl-Ada builds on native Windows 11 without source changes.
- **Writing:** median 39.4 tok/s over 208 replies, with little change between 40K and 207K tokens of context.
- **Reading:** seven of nine long new prompts at 1,000 to 2,100 tok/s, two slower. A normal follow-up turn starts answering after 7.7 s (median).
- **Problems:** three thinking loops in long chats, and several waits for free RAM. See the end for what has changed since.

## Machine and build

| | |
| --- | --- |
| Commit | `c71cd14d5c4b` (24 Dec 2026), unmodified |
| OS | Windows 11 Pro, build 26300, no WSL |
| GPU | one RTX 4090 24 GB, PCIe 4.0 x16, driver 621.40 |
| CPU, RAM | Ryzen 7 5800X3D (8 cores), 128 GB DDR4-3200 |
| Drive | Samsung 990 PRO 2 TB (NVMe, NTFS) |
| Toolchain | MSVC 14.44 (VS 2022 Build Tools), CUDA 13.0 (nvcc 13.0.88), Ninja |
| Build | `cmake -S src/ada -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DXOLOTL_MODELS=deepseek41 -DXOLOTL_PYTHON_ENV=OFF -DBUILD_TESTING=OFF` (339 steps) |
| Model | 1214 XQ-EXL3 with the 20 Dec Kintsugi update, `ds41-1214.abl2`, `DSpark-1214-192x2bit` |

I converted the pack on this PC from the GGUF release with the code in `tools/convert`. The dense, expert, tokenizer and vision sections match the hashes of the published pack. The 192x2-bit drafter is stored inside my pack.

## Settings

```text
xolotl-ada serve PACK.xolotl --max-context 524288 --kv fp8 --vision dynamic --route-prior 0.5 \
  --ablate ds41-1214.abl2 --ram-reserve-mib 20480 --resident-budget-gib 60 --reasoning-effort max --stall-seconds 240
```

One slot, temperature 1. I start the same server from a small Python wrapper. After loading, 10.4 GiB of experts are in VRAM and 59.8 GiB in RAM. The other 9,160 of 15,360 experts (67.8 GiB) stay on the SSD. The server is ready after about 50 s.

## Method

The numbers are the engine's own, from the server log of normal agent chats with tools. The prompts are private. [requests.csv](requests.csv) has one row per reply, including the cancelled ones.

Its columns follow the server's log line: tokens of the prompt, how many were reused and how many were new; seconds and tok/s for reading; tokens and tok/s for writing; accepted drafts (%) and tokens per window; seconds to the
first token; how the reply ended; expert cache hits, routed experts over PCIe and from the SSD (%); and what the reply waited for (GPU, CPU, drive, other, in %). SSD figures in GiB come from the engine log.

## Results

209 replies finished and 3 were cancelled. Prompts were 279 to 207,314 tokens long, and 96.5 % of all prompt tokens were reused from the previous turn.

**Writing** (208 replies of at least 50 tokens): median **39.4 tok/s**, 10th to 90th percentile 33.2 to 47.1. Median draft acceptance 80 %, 2.8 tokens per window.

| Context | Replies | Median |
| ---: | ---: | ---: |
| under 50K | 23 | 38.8 tok/s |
| 50K to 100K | 54 | 41.0 tok/s |
| 100K to 150K | 66 | 40.7 tok/s |
| 150K to 207K | 65 | 38.2 tok/s |

**Follow-up turns** (197 replies that reused more than half of the prompt): median 713 new tokens, first token after **7.7 s** (median) and 12.3 s (90th percentile).

| New tokens | Replies | Median time to first token |
| ---: | ---: | ---: |
| under 500 | 78 | 5.5 s |
| 500 to 1,000 | 33 | 7.2 s |
| 1,000 to 3,000 | 54 | 10.5 s |
| 3,000 to 10,000 | 31 | 11.9 s |

**Long new prompts** (every one with at least 20K new tokens):

| New tokens | Time | Speed | |
| ---: | ---: | ---: | --- |
| 24,542 | 22.0 s | 1,116 tok/s | |
| 25,154 | 34.4 s | 731 tok/s | |
| 26,993 | 55.1 s | 490 tok/s | about 32 s of this was a wait for free RAM |
| 37,613 | 24.4 s | 1,542 tok/s | |
| 37,863 | 36.8 s | 1,029 tok/s | first request after loading |
| 47,765 | 25.1 s | 1,903 tok/s | |
| 59,811 | 34.2 s | 1,749 tok/s | |
| 106,791 | 50.8 s | 2,102 tok/s | |
| 192,444 | 102.2 s | 1,883 tok/s | |

**Where the time goes:** on a follow-up turn the engine reads a median of 32.5 GiB of experts from the SSD, at about 4.3 GiB/s. SSD reads run for nearly all of the reading time, but the engine waits for them in only 70 to 80 % of it (the issue first said 96 %, corrected there on 27 December). For whole replies, the `time=` line gives these medians: GPU 44 %, drive 26 %, other 20 %, CPU 9 %.

## Problems

1. **Three thinking loops.** In one chat, at 207K, 140K and 166K tokens of context, the thinking repeated one phrase until it reached the 24,576-token thinking budget. The same 12-word sequence came back about 3,800 to 8,000 times. These replies took 361, 169 and 200 s of writing. The other 205 replies did not reach the budget.
2. **Waits for free RAM.** With the 20 GiB reserve, the log has 148 low-RAM warnings. Ten requests waited before reading, 173 s in total, five of them for about 30 s. The lowest free RAM was 18.0 GiB. Two small requests (261 and 285 tokens) also waited 30 s and were cancelled by the client. 16 GiB was still too tight on this PC: with an editor and a browser open, 14.0 GiB stayed free on 26 December and a small request waited 30 s. I now use 12 GiB. That has run without a warning so far, but only for a short time.
3. **Automatic RAM sizing took too much here.** In an earlier test without `--resident-budget-gib`, 68.4 GiB of experts went to RAM, free RAM fell to 15.2 GiB and one request waited 30 s. That is why I set 60.

Three first-token times in the CSV (187, 505 and 535 s) are not engine speed. Those requests were queued behind a long background summary from my own client, because there is one slot.

## Compared with `ds41_generate` on the same PC

Same weights, thinking off, temperature 0, one run each on 24 December. `ds41_generate` was built from `48376fa8`. Times are for the whole request.

| Request | `ds41_generate` | Xolotl-Ada |
| --- | ---: | ---: |
| Writing, median of three 192-token replies | 23.2 tok/s | 47.1 tok/s |
| 4.1K-token prompt, short answer | 10.3 s | 6.6 s |
| 21.4K-token prompt, short answer | 24.5 s | 9.8 s |
| 33.6K-token prompt, short answer | 31.9 s | 11.4 s |
| All six requests | 103.0 s | 45.4 s |

## Validation

- **Passed:** build, loading with the Engram table in two files, OpenAI and Anthropic tool calls, one test image, unload and reload. No engine crash, and Windows logged no GPU driver or hardware errors in this period.
- **Failed:** nothing beyond the problems above.
- **Not run:** `xolotl-ada-bench`, `throughput.py`, `taskeval`, exact routing, `--route-prior 0.7`, more than one slot, prompts above 207K tokens, longer work with large pictures.

## Since this report

- **Thinking loops:** on `1a5c4bc8` the server ends a thinking that repeats itself. Of six replays of the three places, two looped again and were ended after 1,040 and 763 thinking tokens instead of 24,576.
- **Waits for RAM:** the guard now acts below the reserve. With about 11 GiB free and a reserve of 12 GiB, a request with 8,147 new tokens started answering after 6.0 s on `1a5c4bc8`, 36.6 and 36.0 s before.
- **Automatic RAM sizing:** the free RAM had gone into Windows' file cache. [#260](https://github.com/Indras-Mirror/Xolotl/pull/260) reads around it: the lowest free RAM is 25 GiB instead of 17 GiB, with a reserve of 20 GiB.
- **Xolotl Focus** on the same PC is compared in the comments of the [issue](https://github.com/Indras-Mirror/Xolotl/issues/250).

<sub>The numbers were extracted from the logs with a script, with help from an AI assistant.</sub>
