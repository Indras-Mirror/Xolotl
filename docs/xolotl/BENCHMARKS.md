# Xolotl benchmarks

[Back to the README](../../README.md) · [How it works](HOW_IT_WORKS.md)

## HumanEval / tool calls / agentic (`tools/taskeval`)

Every number below is measured on **one RTX 4090 (24 GB) + Ryzen 7 5700X + 90 GB DDR4 + NVMe**, through the real
server, on real tasks: 21 HumanEval problems, 10 tool-call tasks and 3 agentic bug-fix loops (mock repo, hidden
tests), greedy, **thinking on with a 32K-token thinking budget** (the way every model is served). The speeds are the
server's own per-request timings **during those tasks**, not a synthetic benchmark. The harness is in
[`tools/taskeval`](../../tools/taskeval) - run it yourself.

| Model | Size | File (quant) | Context | HumanEval (21) | Tool calls (10) | Agentic (3) | Prompt (short, see below) | Writes answer |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1-Flash** | 552B MoE | [GSQ mixed 1.75-3.4 bpw, uncensored](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-GSQ-Uncensored) (152 GiB) | 512K | 21/21 | 10/10 | 3/3 | 26 tok/s | 26.4 tok/s |
| **GLM-5.3-Flash** | 320B MoE | Maya-S-v2 IQ2_XXS + abliteration LoRA (96 GB), soft prune + route bias 0.25 | 512K | 19/21 | 10/10 | 3/3 | | 25.3 tok/s |
| **Qwen3.8-Flash-Next** | 125B MoE | Swift 1.5 SC117 GSQ-RCO IQ3_XXS, abliterated | 200K | 21/21 | 10/10 | 3/3 | 475 tok/s | 127.8 tok/s |
| **Qwen3.8-27B** (dense) | 27B | Swift 1.5 uncensored IQ3_S + MTP head (13 GB) | 200K | 21/21 | 10/10 | 3/3 | 1,097 tok/s | 98.5 tok/s |

DeepSeek-V4.1-Flash is complete: 21/21 HumanEval, 10/10 tool calls, 3/3 agentic, 63,402 answer tokens in 2,973 s,
prefill 26 tok/s (short HumanEval prompts - not a representative prefill figure), decode **26.4 tok/s**. GLM-5.3-Flash
(soft prune + `--route-bias 0.25`, `tools/glm/serve/strata-glm-maya-abl-512k-bias.json`): 19/21, 10/10, 3/3, 101,269
tokens in 4,263 s, decode **25.3 tok/s**; the two misses are HE/32 (a wrong answer after 25.8K tokens of thinking) and
HE/160 (it reached its 33,792-token ceiling). Qwen3.8-Flash-Next: 21/21, 10/10, 3/3, 30,809 answer tokens in 275 s, decode
**127.8 tok/s**; Qwen3.8-27B: 21/21, 10/10, 3/3, 30,722 answer tokens in 319 s, decode **98.5 tok/s** (2026-10-17;
the prefill column is again short HumanEval prompts).

Also built and verified: the earlier **DeepSeek-V4-Flash (0731)** engine (`ds4_generate`, 284B MoE, Q2 GGUF):
19.4 tok/s decode, 600-token perplexity 10.39 (the previous engine's runs: 10.41-10.51).

**Exactness.** Unifying four engines into one tree was checked against each engine's own previous build, not just
"it still answers": DeepSeek-V4.1's logits are bit-identical, GLM-5.3 and Qwen3.8-Flash-Next give the same greedy
tokens (within each engine's own run-to-run variation), the 27B's teacher-forced log-probabilities differ by 0.015
nats on average, and the server builds byte-identical engine prompts for every model.


### The README's main table until 8 Nov 2026

Same harness (21 HumanEval, 10 tool calls, 3 agentic loops, greedy, 32K thinking budget), one row per model as served
then; the 1017 V4 row has its dense half at Q8_0. The README now leads with the Gauntlet v3-small instead, because
every model scores 19-21/21, 10/10, 3/3 here. Hardware: the 4090 box with 90 GB DDR4 (110 GB since 1 Nov).

| Model | Size | Prefill | Decode | HumanEval | Tool calls | Agentic | Context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **[DeepSeek-V4.1-Flash](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-GSQ-Uncensored)** | 552B MoE | **180-320 tok/s** | **26.8 tok/s** | 21/21 | 10/10 | 3/3 | 512K |
| **[DeepSeek-V4.1-Flash-1017 V4](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored)** (XQ) | 552B MoE | **289-409 tok/s** | **25.7 tok/s** | 21/21 | 10/10 | 3/3 | 512K |
| **GLM-5.3-Flash** | 320B MoE | **290-375 tok/s** | **25.3 tok/s** | 19/21 | 10/10 | 3/3 | 512K |
| **Qwen3.8-Flash-Next** | 125B MoE | **3,000-3,430 tok/s** | **127.8 tok/s** | 21/21 | 10/10 | 3/3 | 200K |
| **Qwen3.8-27B** (dense) | 27B | **1,240-1,390 tok/s** | **98.5 tok/s** | 21/21 | 10/10 | 3/3 | 200K |
| **[LFM3-Omni-2B](https://huggingface.co/IndrasMirror/LFM3-Omni-2B-XQ-Uncensored)** (XQ-6.0, omni) | 2B | **26,000-32,800 tok/s** | **~300 tok/s** | 13/21 | 9/10 | 0/3 | 32K |

<sub>Decode = generation speed during those tasks. Prefill = a fresh 6K-17K-token prompt through the server
(`tools/throughput.py`; Qwen3.8-Flash-Next: 3,430 / 3,005 tok/s at 6.5K / 16.7K, Qwen3.8-27B: 1,385 / 1,244 tok/s,
DeepSeek-V4.1: 178 / 268 tok/s at 6.1K / 16.5K - its prompt batch is sized from free VRAM, ~6-9K tokens per sweep
on a 24 GB card with the speculative-decode draft loaded).
DeepSeek-V4.1 with the speculative-decode draft off the card during long prompts (the default since 2026-10-17):
187 / 317 tok/s at 6.4K / 16.7K. GLM-5.3-Flash: soft prune + `--route-bias 0.25`
(`tools/glm/serve/strata-glm-maya-abl-512k-bias.json`), prefill 301 / 374 tok/s at 6.1K / 15.6K and 368-376 on fresh
30K / 44K prompts. DeepSeek-V4.1-Flash-1017 V4 (25 Oct): dense half Q8_0, `rank-1017-v4.bin` + `--tier-batch-pcie 0.25`,
prefill 289-297 / 395-409 tok/s at 6.1K / 16.5K; full HumanEval (164) 162/164. How close the DeepSeek quant gets to DeepSeek's own API on the same tasks:
[below](#deepseek-v41-quant-vs-the-deepseek-api).
LFM3-Omni-2B (2 Nov, `xolotl-lfm3`, alone on the card): a non-reasoning model, so thinking off; prefill 32,796 / 26,049
tok/s at 5.3K / 14K, decode 292-310 tok/s; it also hears, sees and speaks (speech out at 12x real time) - see
[docs/LFM3.md](../LFM3.md). Its agentic 0/3 is the 2B model calling a tool the agent does not have.</sub>

## Prefill on a real prompt (`tools/throughput.py`)

The prompt column above is HumanEval's short prompts (a few hundred new tokens each, where the fixed per-request
cost dominates). The probe below sends a **fresh** long prompt (no prefix reuse), then a 256-token decode on top of
it, then a ~160-token agent turn on the cached context; the speeds are the server's own timings. Quiet box (desktop
only, <1 GB VRAM used).

| Model | Prefill, ~6K fresh | Prefill, ~16.5K fresh | Decode after 6K / 16.5K | +160-token turn on 6K / 16.5K |
| --- | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1-Flash** (2026-10-17) | 178 tok/s | 268 tok/s | 23.5 / 21.2 tok/s | 7.9 s / 8.9 s |
| **DeepSeek-V4.1-Flash**, draft off the card during long prompts (default, 2026-10-17 eve) | 187 tok/s | 317 tok/s | 22.6-26.0 / 21.6-24.4 tok/s | 8.4-8.7 s / 8.6-9.3 s |
| **GLM-5.3-Flash** (route bias 0.25) | 301 tok/s | 374 tok/s | 22.7 / 21.7 tok/s | |
| **Qwen3.8-Flash-Next** | 3,430 tok/s | 3,005 tok/s | | 0.7-0.8 s (+300) |
| **Qwen3.8-27B** | 1,385 tok/s | 1,244 tok/s | | 0.4-0.6 s (+300) |

DeepSeek-V4.1's prompt batch is sized from free VRAM: ~9,000 tokens per sweep on the first prompt, ~5,900 once the
speculative-decode draft model (2.9 GB) is on the card (since 2026-10-17 the draft is dropped for prompts of 4,096+
tokens and reloaded after them, 2.6-3.8 s: `STRATA_SERVE_DSPARK_EVICT`, 0 = keep it) - a desktop app holding VRAM (a browser, a video call)
lowers it further (10 GiB free: 190 tok/s at 16.5K). Its decode here follows a 6-16K context, so it is below the
26.8 tok/s of the short HumanEval contexts. The Qwen3.8-Flash-Next row is a freshly started server; after an hour of agent work
(the expert cache warm) the same probe gives 3,139 tok/s at 6K and 3,903 tok/s at 16.4K.

## Speed log

Engine speed-ups, newest first, each measured before/after on the same box (normally RTX 4090, Ryzen 7 5700X,
110 GB RAM; other hardware is marked), the same prompt and settings, one change at a time. Hardware exceptions are
stated in their rows. "Runs" = repeats per arm, with a second run of the old build as the noise control.

| Date | Change | Model | Test | Before | After | Control (old build again) | Quality |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 22 Dec | Xolotl-Ada: experts stay in VRAM through a prompt, second card's longer queue; then `XOLOTL_NVME_DIRECT=512` on top (opt-in, kernel modules) | DeepSeek-V4.1-Flash-1214 XQ-EXL3 pack, 4090 + 3060 (x4), 512K, `--route-prior 0.5` | 12.9K prompt, then ten turns of 140 to 2,700 new tokens, 60 written each | waits 50.5 s, whole chat 61.9 s | without NVMe direct **45.9 / 57.1 s**; with it **43.0 / 53.9 s** | - (one run each; 2 to 3 s is near the noise) | prompt path with the window on / off: NLL 0.184 / 0.194, same top-1 |
| 22 Dec | Xolotl-Ada: `XOLOTL_NVME_DECODE=96`, drive -> VRAM while writing (opt-in) | the same, `--route-prior 0.7` | four 300-token replies to one-sentence questions, cold and warm, two rounds | 28.3 / 30.8, 31.3 / 32.2 tok/s | 31.5 / 33.9, 31.1 / 33.5 tok/s | - (one of four pairs a tie) | 908 positions: NLL 0.377 on, 0.369 off; top-1 vs API 91.9 / 92.2 % |
| 17 Dec | `xolotl-inkling`: flush the drafter's queued taps when a request ends (ADAPT turns; default on) | Inkling-2-Mini XQ 14 GB, k8v4, DSpark, `XOLOTL_DSPARK_ADAPT=1` | served agent session, 378-408K context, the turns whose previous reply re-renders exactly (the append path) | 400.1 / 420.6 / 428.5 s prompt, 0 reused: the drafter trailed by the queued plain taps, the rewind refused, the state reset and the whole prompt was read again | **1.75 s prompt, 384,691 of 385,454 reused (99.8 %), first engine token 1.9 s** | - (the before is the same session on the pre-fix binary, `XOLOTL_INKLING_RESUME_DEBUG` lines) | greedy text unchanged (the flush only feeds the drafter context it was owed) |
| 17 Dec | `XOLOTL_DSPARK_ADAPT=1` (opt-in env): plain steps while drafting does not pay | Inkling-2-Mini XQ 14 GB, k8v4, DSpark, 32,768 window | one 380,945-token prompt (repo docs), same text, always-draft vs adaptive | 30.2 tok/s, 65.4 ms a step (always-draft) | **40.1 tok/s (the adaptive mix)** | 30.2 tok/s (the always-draft arm, same session) | a plain step is the non-speculative decode; the policy only chooses modes |
| 17 Dec | `XOLOTL_DSPARK_WINDOW` 65,536 and 131,072 (measured, not adopted) | Inkling-2-Mini XQ 14 GB, k8v4, DSpark | the same 381K prompt, always-draft (65,536); a live 401K session (131,072) | 30.2 tok/s, 1.00 accepted a step (32,768) | 23.9 tok/s, 1.01 accepted (65,536); 8.4 tok/s (131,072, live) | - | no acceptance gain either way; the drafter's ring cost grows super-linearly at depth |
| 22 Nov | `xolotl-inkling`: fused loop controllers (BF16), per-expert scales folded into SiTU / MoE finish, BF16 router (default on; `XOLOTL_INKLING_CTRL_FUSED=0`, `_SCALE_FOLD=0`, `_ROUTER_F32=1` = old) | Inkling-2-Mini XQ 14 GB, k8v4, no drafter | served, 400 tokens after the prompt / in-process 256 tokens after 300 | 7.3K 118 / 30K 108 / 117K 93 / 477K 55 tok/s; in-process 119.1-119.2 | **127 / 118 / 100 / 56 tok/s; in-process 130.2-130.5** | in-process off arms 126.6-126.8 (folds) / 119.1-119.2 (controllers) | 8K NLL in 16-token steps at the floor; scale folds bit-identical |
| 22 Nov | `xolotl-inkling`: lane-per-cell decode attention + parallel split merge + positional global masks (default on; `XOLOTL_INKLING_DECATTN_LANE/RED2/POS/STREAM=0` = old) | Inkling-2-Mini XQ 14 GB, k8v4, `--context 524288`, no drafter | served, wikitext + Vedas prompt, 400 tokens after the prompt | 7.3K 108 / 30K 93 / 117K 65 / 477K 30 tok/s | **118 / 108 / 93 / 55 tok/s** | - | 8K NLL in 16-token steps at the f16 floor (f16 0.0372, k8v4 0.0423 per-token \|dNLL\|); positional == arrays bit for bit; 477K needle exact |
| 22 Nov | `xolotl-inkling`: one-chunk decode plan at any context + decode splits capped at 512 (online softmax across a split's 64-cell chunks) | Inkling-2-Mini XQ 14 GB, `--context 524288 --kv-type k8v4`, DSpark + image tower loaded | 477,603-token prompt (needle at 10 % depth) + 400 tokens, served | decode failed: 17 GB graph buffer, then a 278 MB one (VRAM full) | **~27 tok/s decode at 477K** (prefill ~218 s, ~2.2K tok/s) | - | needle quoted exactly; <= 32K context bit-identical; splits forced to 32 chunks: per-token \|dNLL\| 0.0368 vs f16 floor 0.0359 |
| 22 Nov | `xolotl-inkling`: decode prepare kernel writes q8_0 / q4_0 rows with the Hadamard in-kernel; only the q4_0 leg rotated (default on) | Inkling-2-Mini XQ 14 GB, k8v4 | 8K / 32K `--dump` prompt + 256 greedy tokens | 8K 101.6, 101.9 / 32K 86.6 tok/s | **8K 102.8, 100.3 / 32K 90.0 tok/s** (f16: 103.4, 102.9 / 89.2) | 8K 102.1, 102.0 | per-token \|dNLL\| vs f16, 32K: none 0.0483, K+V 0.0459, V only 0.0454 (floor 0.0395) |
| 22 Nov | `xolotl-inkling`: q8_0 / q4_0 K/V caches on the tensor-core prompt kernel and the split-K decode kernel (was the reference chain) | Inkling-2-Mini XQ 14 GB, k8v4, 160K context | 107,800-token prompt, served | ~130 tok/s prefill | **29 s (~3.7K tok/s)** | - | fast vs chain KL 3.1e-3 (f16 run-to-run floor 2.0e-3); 107K summary correct |
| 22 Nov | `xolotl-inkling`: tensor-core prompt attention (Basalt port) + MoE weighted-sum kernel + auto 2048-row prompt chunks (default on; `XOLOTL_INKLING_PROMPT_ATTN=0` = old) | Inkling-2-Mini XQ 14 GB | served 32K-token prompt / 8K `--dump` prefill GPU time | 32K ~27 s (~1,210 tok/s) / 8K 3,679 ms | **32K 7.8 s (4,190 tok/s) / 8K 1,397 ms** | old path at 512 rows: 3,666 ms | prefill-path NLL vs the NVFP4 parent 1.1967 -> 1.1987, KL-parent 0.0364 -> 0.0369 (noise) |
| 22 Nov | `xolotl-inkling`: split-K decode attention, attention prepare / MoE finish fusions, relative bias in-kernel (default on) | Inkling-2-Mini XQ 14 GB | 2,802-token prompt + 256 greedy tokens, plain / `--dspark` | 93.5 / 113 tok/s | **113.2 / 136.7 tok/s** | 93-94 tok/s | decode-path KL to the parent 0.0372 -> 0.0377, paired NLL 1.1962 -> 1.1924 (noise) |
| 19 Nov | Keisawaakira's decode set in `ds41-engine.sh` (default on; `XOLOTL_KEIS_DECODE=0` = old). With `STRATA_RB_PROTECT` 7 of the 11 switches engage | DeepSeek-V4.1-Flash-1017 V4 XQ, dense Q6_K, fast mode, served config | 8K prompt + 512 tokens / Gauntlet v3-small tasks 01+03 (one run against two 7 Nov runs) | 98.8 ms per verify pass (34.3 tok/s) / 39.6, 40.8 tok/s | **89.1 ms (37.4 tok/s, -10 %) / 42.7 tok/s (+5-8 %)** | baselines across one afternoon 96.1-103.8 ms per pass | short34 0.4651 / 88.61 % inside 0.4614-0.4653 / 88.42-88.65 %; 01 solved, 03 0.50 as before |
| 14 Nov | `xolotl-dense`: 2-8 column GEMVs on the interleaved q8_1 copy + an RTX 4090 5-8 column table (default on; `STRATA_MMVQ_IL=0` = old) | Qwen3.8-27B XQ 13.7 GiB, DFlash2 k7, k8v4 | synthetic 2K prompt + 256, same binary, il / off / off / il | decode 181.8 / 190.2 tok/s | **decode 205.9 / 202.2 tok/s (+9.7 %)** | (off twice) | 512 greedy tokens identical on / off / plain / previous build; selftest ok |
| 14 Nov | `xolotl-dense` takes `STRATA_B6_MMVQ_ROWS` from the card's default table (default on; `=0` = old) | Qwen3.8-27B XQ 13.7 GiB, DFlash2 k7, k8v4 | synthetic 2K prompt + 256, same binary, 4 rounds each, both orders | decode 167.1 / 177.4 / 169.8 / 170.7 tok/s | **decode 180.3 / 193.4 / 182.4 / 183.1 tok/s (+7.9 %)** | (off four times) | 512 greedy tokens identical on / off / plain / previous build; selftest ok |
| 11 Nov | Manual `--pool-cores LIST --host-core first` (opt-in), 64 physical workers across 12 L3 domains on EPYC 9654 + RTX 5090 | DeepSeek-V4.1-Flash-1017 heretic Q3_K, same hybrid/MTP settings | same binary, 4 fresh ABBA processes, 4K / 16K / 32K prose + 8069-token code, 5120 output tokens per arm | decode 49.417 tok/s pooled | **decode 51.236 tok/s (+3.68%)** | OFF processes 48.700 / 50.155 tok/s. ON 51.465 / 51.010 | 44 HTTP requests and operational checks passed. 3 strict literal FAIL. Numerical/greedy parity unverified. Default host affinity inherited |
| 11 Nov | Prompt ingest of the MTP draft block writes its K/V rows only (default on; `STRATA_DENSE_MTP_KV_ONLY=0` = old) | Qwen3.8-27B IQ3_S + MTP 3, k8v4 | synthetic 2K / 30K prompt, same binary, switch off / on, 2 rounds interleaved | read-in 1,646 / 1,067 tok/s | **read-in 1,972 / 1,394 tok/s (+19 / +29 %)** | 1,716 / 1,106 | same text and draft cycles (4 greedy answers) |
| 10 Nov | Reopen uniform cache after explicit-slot release ([record](measurements/ds41-fixed-slots-reopen.json)) | DeepSeek-V4.1-Flash-1017, uniform Q3_K experts | RTX 5090 + EPYC 9654; `--slots 780`; ABBA, 2 prompts/group/process; prose 4K + 256 tokens / code 8K + 512 tokens | pooled decode 40.47 / 41.96 tok/s | **48.15 / 53.33 tok/s (+18.98 / +27.10%)** | A2: 40.10 / 41.14 tok/s | Greedy continuations differ; quality parity untested |
| 8 Nov | CPU i-quant down rows: one decode for all of an expert's tokens (default on) + GLM CPU split 0.3 -> 0.4 | GLM-5.3-Flash Maya 512K | `kq_cpu_bench` 4 / 8 tokens an expert; tool-output turns on a 25K conversation | 4.47 / 8.23 ms an expert; +246 / +1,877 tokens 4.79 / 7.54 s (split 0.3) | **3.02 / 5.61 ms; 4.63 / 7.46 s** | | exact ppl chat 5.305 / code 3.617 (no split 5.516 / 3.624); 1 token unchanged |
| 8 Nov | Prompt-chunk CPU split (`STRATA_CHUNK_CPU=1`, FRAC 0.3, served configs) | GLM-5.3-Flash Maya 512K | tool-output turns on a 25K conversation (+246 / +642 / +1,877 tokens) | 5.47 / 6.30 / 8.02 s | **4.79 / 5.89 / 7.54 s** | | exact ppl chat 5.516 -> 5.362, code 3.624 -> 3.600 |
| 8 Nov | Prompt-chunk CPU split (`STRATA_CHUNK_CPU=1`, FRAC 0.5, served Q6 config) | DeepSeek-V4.1-Flash-1017 V4 XQ `--fast`, dense Q6_K | tool-output turns on a 30K conversation (+161 / +514 / +906 / +1,866 tokens) | 4.40 / 6.00 / 7.46 / 10.32 s | **3.83 / 5.47 / 7.01 / 9.80 s** | | short34: NLL 0.4889 -> 0.4924, top-1 87.15 -> 87.29 % |
| 8 Nov | `--ngram-chain`: MTP proposal + n-gram continuation (up to 7 drafts) | Qwen3.8-27B IQ3_S + MTP, 200K k8v4 | rewrite a 140-line file, greedy, thinking off | decode 137.3 tok/s | **decode 173.0 tok/s (+26 %)** | | same text |
| 8 Nov | the same | the same | new code / prose | 127.0 / 88.9 tok/s | **140.4 / 90.4 tok/s** | | same text |
| 8 Nov | Verify attention over all columns in one launch + register RMS norm (default on) | Qwen3.8-27B IQ3_S + MTP 3 | synthetic 2K / 30K prompt + 256 tokens, 2 rounds each | decode 134.0 / 89.4 tok/s | **decode 144.0 / 98.2 tok/s (+7 / +10 %)** | 133.1 / 89.2 tok/s | MTP == plain text; selftest 0 bits off |
| 8 Nov | MTP kept on with a presence / repetition penalty (thinking-off requests) | Qwen3.8-27B IQ3_S + MTP 3 | fresh 2K / 6K / 16K prompts, thinking off | decode 52.3 / 52.0 / 47.8 tok/s | **decode 105.3 / 110.7 / 102.7 tok/s** | 52.5 / 52.0 / 47.9 tok/s | same greedy text |
| 7 Nov | Fast mode: 2-bit (Q2_K + imatrix) copy of the MXFP4 and Q3_K experts (`XOLOTL_SHADOW`, **opt-in, lossy**) | DeepSeek-V4.1-Flash-1017 V4 XQ, dense Q6_K | Gauntlet v3-small, 2 runs each / 8K prompt + 512 tokens | decode 32.6 tok/s on the tasks / 26.1 on the probe | **41.1 tok/s (+26 %) / 33.0 (+27 %)** | | short34 top-1 87.01 -> 86.16 %; Gauntlet 8/12 in both modes ([XOLOTL_FAST](../XOLOTL_FAST.md)) |
| 6 Nov | RTX 40 (sm_89) speed switches (`STRATA_SM89_PERF`, default on) | Qwen3.8-Flash-Next XQ 45 GB | 16,383-token prompt + 1,024 tokens, 3 runs | decode 138.96 tok/s | **decode 150.21 tok/s (+8.1 %)** | 138.72 tok/s (-0.2 %) | bit-exact switches; the same text in every arm |
| 6 Nov | Engram read-ahead + late shared expert (`STRATA_DS41_ENGRAM_AHEAD`, `STRATA_DS41_SHEXP_LATE`, default on) | DeepSeek-V4.1-Flash-1017 V4 XQ, dense Q8_0 | 26,622-token prompt, 3 interleaved rounds | prefill 456 tok/s | **prefill 506 tok/s (+11.1 %)** | | identical: NLL 0.5152 / top-1 86.11 % vs the DeepSeek API both ways, logits bit-identical |
| 6 Nov | the same | the same | 8K prompt + 512 tokens, 3 interleaved rounds | decode 25.74 tok/s | **decode 26.45 tok/s (+2.7 %)** | | the same text and expert counts in round 1 |
| 6 Nov | IQ1_M experts on MMQ for prompts (`STRATA_MMQ_IQ1M`, default on) | Qwen3.8-Flash-Next XQ 45 GB | 16,383-token prompt + 1,024 tokens, 3 runs | prefill 3,239 tok/s | **prefill 3,796 tok/s (+17.2 %)** | 3,281 tok/s (+1.3 %) | closer to Q8_0: prompt KL 0.224 -> 0.184 (20 prompts), top-1 90 % both |
| 6 Nov | the same, recheck on the public build (default on vs `STRATA_MMQ_IQ1M=0`) | Qwen3.8-Flash-Next XQ 45 GB | the same, 2 runs | prefill 3,430 tok/s | **prefill 3,890 tok/s (+13.4 %)** | | |

The 10 Nov row uses one RTX 5090 (32 GB) + EPYC 9654 and recovers a broken explicit `--slots 780` configuration:
the control loses its cache; the fix reseeds 780 slots. Before/after pool both A/B processes, with three warmups per
process excluded. This is not the default RTX 4090/AUTO profile or a Maya speed claim. Prefill falls 3.19 / 3.26%;
median client first-token latency rises 4880 to 5039 / 7394 to 7674 ms with cache reopening/seeding work.
Greedy continuations differ; broad quality was not tested. The [per-request record](measurements/ds41-fixed-slots-reopen.json)
retains output hashes, native route/pass counts, individual rates and process ranges without request/output text.

Decode for the IQ1_M rows: 130.8 / 124.5 / 127.1 tok/s (before / after / control), then 135.9 / 132.9 (before /
after). The time per verify window was 3-4 % higher with it in both A/Bs, while a rerun of the old build alone moved 3 %:
inside the noise of these runs, and the decode kernels are not the ones this change touches. Details:
[CHANGELOG](CHANGELOG.md#iq1_m-prompts-on-mmq-6-nov).

## Measured negatives

Changes that were built behind an opt-in, measured, and did not earn their place, so they are not proposed as
defaults. Recorded so the experiment is not repeated. The three DeepSeek-V4.1 verification prototypes below were
built and screened by NektoDron (#127) on main at `c823766d7`, on one RTX 5090 (32 GB) + EPYC 9654, Q3_K target / FP8 Engram /
MXFP4-BF16 DSpark, CPU64, native4 slots, one active request, 524288 context. **None is in the tree: there is no flag
to set.** They were tried against a measured 19.3-21.7 ms per output versus 15.2-16.0 for Maya on the same 4K / 16K /
32K and code-8K requests (`3acedc4`); the counter comparison also showed 3-8 % more physical target rows and 20-35 %
more amortised generation time per row, so the gap was never one component's to close.

| Change (issue) | Gate that passed | Screen that failed |
| --- | --- | --- |
| Bounded admission of repeated CPU misses into VRAM, independent of speculative prefetch (#127) | GPU copy/ownership at widths 1 / 2 / 8 / 16 | AUTO cache, 7 requests: prose4K 49.32 -> 46.67 tok/s, code8K 54.88 -> 49.43. A stricter 3-miss trial still lost to its fresh disabled control: 49.02 -> 46.27 and 58.12 -> 51.73 |
| Bounded warm asynchronous dense/router handoff (#127) | 312 target-logit rows over 99 verify passes byte-identical and finite, rejected rows included; slots 0/1/2/3/0, widths 1-6 | 2,650 warm handoffs of 3,960 calls; normal-cache decode -5.6 % prose, +2.9 % code |
| Compressor pair restored from saved window projections instead of refeeding the rejected draft through the trunk (#127) | accepted-pair and natural-pair copy / replay | the fresh OFF/OFF control itself diverges at slot reuse, first difference before that request's restore: unchanged-width state equivalence is not established, and it is not attributed to rounding. No-refeed mode was not enabled, so there is no speed figure |

Earlier screens in the same effort, also negative and also absent from the tree: changing CPU worker count, the PCIe
fraction, graph metadata capacity, Q8 small-window dispatch, and CPU-worker timing. These are ordered exploratory
screens with individual runs retained in the issue, not statistical estimates. The one reproducible fault found
along the way, uniform `--slots N` losing its cache after prompt release and not reopening it, is fixed (#130) and
has its own speed-log row above; that gain applies to the broken explicit-slot configuration, not to AUTO or
default serving.

## DeepSeek-V4.1 quant vs the DeepSeek API

The same tasks, the same prompts, temperature 0. API = DeepSeek's `deepseek-flash` endpoint (full precision, default
reasoning effort, `max_tokens` 36,864 covering thinking + answer); local = the GSQ quant (uncensored) through the Xolotl
server, default x0.5 routing bias.

**Gauntlet v2** ([`tools/gauntlet`](../../tools/gauntlet): 7 multi-turn agentic coding tasks, tools in a sandbox,
hidden tests graded every turn; SCORE 0-10 weighs solved, progress and turns):

| Run | Solved | SCORE | Tokens | Decode | Per task (progress on unsolved ones, solved@turn) |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek API | 5/7 | 6.41 | 106,792 | - | 01@4 02@3 03 0.50 06 0.91 07@9 10@4 14@4 |
| **DeepSeek-V4.1 GSQ (local)** | 4/7 | 6.20 | 104,648 | 23.4 tok/s | 01 0.92 02@3 03 0.50 06@3 07 0.77 10@7 14@3 |
| Qwen3.8-27B (local) | 4/7 | 5.41 | 118,145 | 56.6 tok/s | 01@6 02@3 03 0.50 06@3 07 0.91 10@4 14 0.00 |
| Qwen3.8-Flash-Next (local) | 5/7 | 5.50 | 144,246 | 151.2 tok/s | 01@8 02@8 03 0.50 06@3 07@8 10 0.00 14@3 |

**LiveCodeBench v6** (`verify/bench/codebench.py`: LCB's generic prompt, extractor and grader, one shot, pass@1). The
API scored 54/60 = **90.0%** on the fixed 60-problem stratified slice (`lcb60`; 91.7% in the agentic variant with
test runs). Locally, 15 of those problems (7 hard, 7 medium, 1 easy; all ones the API answered in <= 8K tokens,
including its two cheap misses) run one at a time, paired with the API's answers:

| Problem | API | Local |
| --- | --- | --- |
| abc398_f (hard) | fail (stopped on its own after 2,426 tokens) | **pass**, 27,844 tokens (thinking capped at 27.6K) |
| 3751 (medium) | pass, 2,420 tokens | pass, 27,825 tokens (capped at 27.6K) |
| abc395_e (hard) | pass, 2,130 tokens | pass, 6,457 tokens |
| the other 12 | 11/12 pass | running with a 93K thinking allowance |

The quant reasons 3-12x longer than the API on one-shot problems, while on the Gauntlet both sides spend about the
same tokens. Not yet separated: how much of that comes from the quantization, the abliteration or the routing bias.

## DeepSeek-V4.1-Flash-1017 V4 (25 Oct)

**V4 speed update (25 Oct, late): it's caught up, and prefill is way up.** On the coding tasks at the top of this page (21 HumanEval, 10
tool calls, 3 agentic loops) V4 solved **21/21, 10/10, 3/3** and decoded at **25.7 tok/s** (29.0 with the newer
conversation-seeded VRAM cache). On the **full HumanEval (all 164)** it got **162/164** (98.8%, greedy, 32K thinking budget,
decoding at 40 tok/s across the run). Prefill on a fresh prompt is **289-297 tok/s at 8K and 395-409 at 20K** (dense half at
Q8_0), up from 192 / 271 that morning, and decode is 21.7-21.8 / 22.6-24.5 tok/s after 8K / 20K prompts. Short follow-up messages got a lot quicker too: a 32-token
message now takes ~3.9 s instead of ~7.4. With the default Q6_K re-quant prefill is 298-300 / 385-388 and decode
23.5-23.9 / 25.3-25.6. It's all engine work, none of it costs quality: the route bias refreshing as you go, zero-copy NVMe reads,
read-ahead per layer, MMQ for the experts staged from RAM, DSpark staying loaded when the prompt fits anyway, and short
turns going through the prompt batch, and the VRAM cache reloading with this conversation's experts after each
prompt. Pull the latest Xolotl (25 Oct or newer) and use
`--rank v4/rank-1017-v4.bin --tier-batch-pcie 0.25`.

**Coding speed depends on the kind of coding (2 Nov).** A user on a 3090 Ti + 128 GB asked why they see ~35 tok/s
while coding when our tables say ~24. Same machine, same served settings (V4, Q6_K dense, arena 80 GiB, DSpark depth 4
with prompt-lookup drafts), an 8K code prompt, 256 tokens out:

| context | writing new code | repeating the code with comments added |
|---|---|---|
| 524K (as served) | 23.6 tok/s | **35.3 tok/s** |
| 131K | 24.2 tok/s | 34.4 tok/s |
| 131K + `STRATA_PRESTAGE_GIB=1.5` | 24.6 tok/s | 33.6 tok/s |

Context size and prestaging barely move it. What moves it is the work: when the answer repeats or edits code that is
already in the conversation (refactors, adding comments, patching a file), the prompt-lookup drafts get accepted far
more often and decode goes up by about half. Writing new code from scratch stays around 24 tok/s. One probe per cell.

## Gauntlet v3-small notes (the README table)

**Mistral 5 Nano (NemoChonk 95B-A7B), 1 Jan 2027:** XQ-EXL3 3.0 bpw with its ablation, Xolotl-Ada, RTX 4090 + 3060 with the card-to-card link, MTP,
effort high, sampled as the release recommends (temperature 1.0, min_p 0.005). With Concise v2 + HalfWit as trunk overlays: 6.0, 5.5, 6.0 = 5.83, 22.8K
tokens, 122 s and 219 tok/s decode a run. Concise v2 alone 5.50 (33.5K tokens), HalfWit alone 5.17 (46.8K), three runs each. As released: one run, 4.50
(03-raytracer at 0.50, 04-log-needle at 0), 113.4K tokens, 601 s, 197 tok/s. The README's "6 of 7" before it was the older 7-task core set (22 Dec, greedy).

Moved from the README on 4 Dec 2026, as written:

Inkling-2-Mini: one run on 22 Nov (solved 3/6, 09-dst-scheduler at 0.92), k8v4 K/V, plain decode, decode averaged over
193K generated tokens; on the full 7-task Gauntlet v3 it solved 4/7. It is not on OpenRouter.
ERNIE-5.5-Flash XQT: one run on 29 Nov, solved 5/6 (03-raytracer at 0.50) in 61.6K generated tokens and 51 min, on two cards (RTX 4090 dense half + RTX 3060 expert tier, `--pcie 0.8`; one 4090 decodes ~15 tok/s); its prefill is the in-run Gauntlet figure, not `tools/throughput.py`. Ternary Bonsai 2.5 27B: one run on 29 Nov, Q2_0 with the MTP head (3 drafts), k8v4 K/V at 262K, solved 4/6 (03 at 0.50, 04 at 0) in 148.8K tokens and 24 min; prefill from its [speed table](docs/bonsai/README.md#speed-and-the-gauntlet).
Score (of 6) = each task's progress summed (1 per solve, partial credit from the hidden tests), averaged over the runs.
API score = each model's own full-precision API through OpenRouter (DeepSeek-V4.1-Flash-1017, GLM-5.3-Flash, Qwen3.8-Flash,
Qwen3.8-27B), the same tasks and turns, reasoning on (8 Nov).
Qwen3.8-27B: one run on 8 Nov after that day's decode fixes (MTP with thinking off, one-pass verify attention,
`--ngram-chain`); before them it scored 4.47 twice at 89 tok/s. Qwen3.8-27B Swift-1.5 XQ 14 GB: our XQ quant (3.8 bpw) of UkisAI's Swift 1.5 after our own ARA abliteration, MTP 3 + n-gram, 15 Nov: 6/6 solved in 73K tokens and 10.4 min, the first 27B run to solve task 04; our 13.4 GB XQ of the same model scored 4.44 (3/6, 127K tokens), so 3.8 is the served default. The Gauntlet decodes greedily (temperature 0), so a rerun repeats the same tokens (three runs: 73,190 tokens each, 118-123 tok/s): every Gauntlet row here is one greedy run per model. `TASKEVAL_TEMPERATURE=served TASKEVAL_SEED=N` gives sampled runs to average. It fits 200K context, MTP and the vision encoder on the 24 GB card at once (peak 23.7 GB). Muse Glimmer 30B: one run on 14 Nov with `--ngram 8 --dflash`, as served. GLM-5.3-Flash: no Gauntlet run yet (score to come); its decode is from an agent replay on 8 Nov (a 25K-token
conversation with tool-output turns, Maya 512K as served; since the RAM upgrade every expert sits in RAM, 23 tok/s before it),
prefill 454 tok/s on a fresh 25K prompt.
Prefill = a fresh 6K-17K-token prompt (`tools/throughput.py`), DeepSeek-V4.1's with its dense half at Q8_0. In the
Gauntlet DeepSeek-V4.1 runs with its dense half at Q6_K, as it is served. More numbers, the Q8_0 references, the speed log and the older HumanEval table (every model 19-21/21
there, so it no longer separates them): [docs/xolotl/BENCHMARKS.md](docs/xolotl/BENCHMARKS.md).
Qwen4-Max on OpenRouter (16 Nov, the same 6 tasks / 10 turns as below): **5.50/6** greedy and **5.50/6** at
temperature 1.0, 47K completion tokens, 56.8 tok/s e2e, ~$0.34 a run — the baseline the local Qwen4 quant will be
scored against. Reaching for `reasoning_effort=max` made it *worse* (4.50/6, 145K tokens, 3.4x the wall time: it
reasoned over `04-log-needle` for all ten turns and never wrote the answer file):
[arms, raw JSON and throughput](docs/benchmarks/2026-11-16-qwen4-max-openrouter-gauntlet-v3-small.md).

## Measuring it yourself

```bash
python3 tools/taskeval/taskeval.py run http://127.0.0.1:<port> out && python3 tools/taskeval/taskeval.py score out
python3 tools/taskeval/taskeval.py speed out          # prefill / decode tok/s during those tasks
python3 tools/throughput.py http://127.0.0.1:<port> --prompt 20000 --decode 256   # fresh prefill, decode, a small turn
python3 tools/turnbench.py http://127.0.0.1:<port>    # the cost of a small agent turn on a long context
```
