<p align="center"><img src="docs/brand/assets/readme-header-1200.png" alt="Xolotl - frontier MoE models on one gaming PC" width="100%"></p>

<h1 align="center">Xolotl</h1>

<p align="center"><b>DeepSeek-V4.1-Flash 1214, all 552 billion parameters, on one gaming PC at about 60 tok/s</b> (RTX 4090 + 3060, DSpark; the quant has the same Gauntlet score as DeepSeek's own API), Mistral 5 Nano (95B) at about 200 tok/s in agent tasks on the same two cards, and Qwen4-35B-A3B at 214-264 tok/s with the full 1M context on one 4090, alongside ERNIE-5.5-Flash, GLM-5.3-Flash, Hy4-flash, Qwen3.8-Flash-Next, Qwen3.8-27B, Inkling-2-Mini, Muse Glimmer 30B, Ternary Bonsai 2.5 27B, LFM3-Omni and EXL3 models, all behind one OpenAI- and Anthropic-compatible server. One-line install that tunes itself to your PC. Linux · NVIDIA · MIT.</p>

> **Built from [Strata](https://github.com/Niko1221/Strata), and grown a long way past it.** Niko1221's engine, server
> and core kernels are still at the heart of it; Xolotl adds more than 150,000 lines on top: its own engines for
> DeepSeek-V4.1, Qwen4-35B-A3B, GLM-5.3-Flash, ERNIE-5.5-Flash, Hy4-flash, Inkling-2-Mini, Muse Glimmer, LFM3-Omni and
> the dense Qwen3.8-27B (grown from Mirko Perrone's port), native EXL3 (exllamav3's trellis format) beside GGUF, plus the
> XQ / XQ-EXL3 quantisation, Kintsugi healing, expert tiering, run-time LoRAs and serving behind every model here.

> **New this week**
> - **Mistral 5 Nano (95B) runs on [one RTX 3060 12GB](src/ada/docs/models/mistral5.md#one-12-gb-card)** with about 36 GB of RAM at **39-40 tok/s**, and **[thinks less](src/ada/docs/models/mistral5.md#trunk-overlays)** with two small add-ons: **5.83 / 6** on Gauntlet v3-small at 22.8K tokens a run (mean of 3), 4.50 at 113.4K as released (1 run).
> - **[Xolotl-Ada](src/ada/README.md) now runs on RTX 30 (Ampere, `sm_86`) as well as RTX 40/50**: branchless FP16 tensor-core E4M3 kernels (`e4m3_sm86.cuh`) run our **[Agent-Venus-35B-A3B XQ-EXL3](https://huggingface.co/IndrasMirror/Agent-Venus-35B-A3B-XQ-EXL3)** 15 GiB pack on a single RTX 3060 12GB + RAM at **71.5 tok/s** decode and **809 tok/s** prefill (and **5.92 / 6** on Gauntlet v3-small on one RTX 4090 at 280 tok/s).
> - **[MiniCPM-o 5.5](src/ada/docs/models/minicpm-o-5.5.md) on Xolotl-Ada**: 35B MoE that hears, sees, speaks and calls tools live (`/v1/live` + speaker diarisation) alongside normal text requests, 262K context on one 4090 (102 tok/s at 248K).
> - **DeepSeek-V4.1-Flash-1214 + Mistral 5 Nano** on Xolotl-Ada, RTX 4090 + 3060: Nano at about 200 tok/s in agent tasks, DeepSeek 1214 at ~60 tok/s (37K prompt at 2,267 tok/s), plus **Xolotl Focus v2** (`5.42 / 6` at 28K tokens).
> - **[xol-release](#xol-release-a-local-model-that-can-use-its-own-gpu)** & **[Xolotl Direct](docs/XOLOTL_DIRECT.md)**: the model steps off the cards for a job and comes back warm; direct NVMe-to-VRAM and card-to-card transfers on Linux.

> **Good to know**
> - **XQ, XQT and XQ-EXL3 files need Xolotl's engines**, not upstream llama.cpp, Ollama or LM Studio: they use trellis-coded, ternary or EXL3 experts.
> - **A second card holds experts, it does not split the layers** (`--remote-device 1` for DeepSeek-V4.1 and ERNIE, `--gpu 0,1` in Xolotl-Ada): keep it free while
>   serving. `--layer-split` runs, but drafts are accepted far less often under it ([#210](https://github.com/Indras-Mirror/Xolotl/issues/210), being fixed).
> - **Keep models on NVMe.** What fits neither in VRAM nor in RAM is read from the drive while the model runs.

## Install

One line on Linux (x86_64, NVIDIA):

```sh
curl -fsSL https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.sh | sh
```

Windows 10/11 (PowerShell 5.1+, x86_64, NVIDIA):

```powershell
irm https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.ps1 | iex
```

It sets up the `xolotl` command, walks you through picking a model for your PC, downloads it from Hugging Face, builds
its engine and writes an `xol-<model>` launcher that re-tunes itself to your hardware on every start. Models, hardware
needs, launchers, extras and uninstall: [docs/XOLOTL_INSTALL.md](docs/XOLOTL_INSTALL.md).

## Latest

Short version; full numbers, PR links and credits in the [changelog](docs/xolotl/CHANGELOG.md) and the
[full entries](docs/history/LATEST-2026-11-12.md).

| | |
| --- | --- |
| **1 Jan** | **Mistral 5 Nano thinks less: trunk overlays.** Xolotl-Ada loads a fine-tune or a LoRA as small files over a pack (`XOLOTL_TRUNK`), without a second pack and without a cost in speed. With [Concise v2](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise) and [HalfWit](https://huggingface.co/commonsensei/NemoChonk-Nano-95B-A7B-HalfWit) stacked, six agent tasks took 22.8K tokens and 2 minutes at 5.83 / 6 (mean of 3 runs); as released 113.4K tokens, 10 minutes and 4.50 (1 run). [How and numbers](src/ada/docs/models/mistral5.md#trunk-overlays) |
| **1 Jan** | **Mistral 5 Nano (95B) on one RTX 3060 12GB** with about 36 GB of RAM: 39-40 tok/s, and answers start 2 to 6 times sooner than before (a 420-token message is read in 2.0 s instead of 11.7 s). [How to run it](src/ada/docs/models/mistral5.md#one-12-gb-card) |
| **31 Dec** | **Xolotl-Ada on RTX 30 (`sm_86`) + [Agent-Venus-35B-A3B XQ-EXL3](https://huggingface.co/IndrasMirror/Agent-Venus-35B-A3B-XQ-EXL3).** Xolotl-Ada now builds and runs natively on Ampere (`-DCMAKE_CUDA_ARCHITECTURES=86`) with a 5-instruction branchless E4M3 -> FP16 tensor-core fallback (`e4m3_sm86.cuh`, 2.16x faster prefill on RTX 3060): our Venus 15 GiB `.xolotl` pack runs on one **RTX 3060 12GB + RAM** at **71.5 tok/s** decode and **809 tok/s** prefill (DFlash 2, `87.47 %` top-1 / `7.655` PPL parity vs 4090). On one RTX 4090, Venus 19 GiB scores **5.70 / 6** clean and **5.92 / 6** (5/6) with Sparkle+Unbound LoRA (`60K` tokens, 280 tok/s), with an optional 656 KB rank-2 uncensor sidecar (`0/30` JBB thinking refusals). Also landed: Windows MSVC `st_mtim` fix ([#287](https://github.com/Indras-Mirror/Xolotl/issues/287)), PRs `#281`–`#286`, and `config.json` download tracking in `xolotl_models.hub`. |
| **30 Dec** | **[MiniCPM-o 5.5](https://huggingface.co/IndrasMirror/MiniCPM-o-5.5-XQ-EXL3-Uncensored) on Xolotl-Ada**: a 35B MoE that hears, sees, speaks and calls tools at the same time (`--live`, `/v1/live`, speaker diarisation) alongside regular text requests. All 262K of context fit on one RTX 4090 with the 16 GB pack (102 tok/s at 248K); hearing/vision/voice helpers run on a 3060. [Guide](src/ada/docs/models/minicpm-o-5.5.md) |
| **28 Dec** | **Muse Glimmer 1.5 30B on Xolotl-Ada**: runs our XQ-EXL3 file with DFlash 2 and a per-prompt `GATE` ablation switch (232 tok/s code, 103 tok/s chat on one 4090), plus `--vram-reserve-mib` coexistence fixes and Windows RAM-guard / V100 peer improvements. [Notes](docs/GLIMMER.md#on-xolotl-ada) |
| **27 Dec** | **Xolotl Focus v2 + per-request Focus + thinking-loop and RAM-guard fixes.** New 160 KB Focus v2 file (`focus/ds41-1214-focus-v2.str`, 8 layers) pushes down post-answer sanity loops alongside the end-of-thinking direction: six agent tasks, mean of three runs, **5.42 score** (including a 6/6 run) at **28.0K tokens** against 4.83 / 37.0K for v1 Strong and 4.83 / 84.9K off, 23 % faster wall time than v1 Strong on the same engine; `"focus"` in a request now switches strength per answer. Also landed from [#250](https://github.com/Indras-Mirror/Xolotl/issues/250): repeated-passage thinking loops closed automatically, gentler serving RAM guard, and a fix for a rare prompt read-ring stall. [Focus v2](src/ada/docs/models/deepseek41.md#xolotl-focus-shorter-thinking) |
| **25 Dec** | **Xolotl Focus: DeepSeek-V4.1-Flash-1214 thinks less.** A 120 KB file that Xolotl-Ada applies while the model runs, no training, off by default. Six agent tasks, mean of three runs: 37.0K tokens and 554 s instead of 84.9K and 1,251 s, at the same score. On 30 hard maths problems it got as many right as without it (28). [How and numbers](src/ada/docs/models/deepseek41.md#xolotl-focus-shorter-thinking) |
| **25 Dec** | **Qwen4-35B-A3B in EXL3 on Xolotl-Ada**: [two packs](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored), every expert at its own bitrate (15.4 or 19.0 GiB of experts), about 340 tok/s in conversation and 700 to 770 on structured output on one RTX 4090, prompts at 12,000 to 13,000 tok/s. Closer to Q8_0 than Basalt's NVFP4 file, which is 6 % faster in conversation. The engine code is Basalt-Ada's, mixed bitrates inside a layer are ours. Sparkle, Unbound and Swift load on it too, mixed into the weights at the start (2.7 s, no extra VRAM, nothing per token). [Numbers](src/ada/docs/models/qwen4-35b-a3b.md) |
| **24 Dec** | **DeepSeek-V4.1-Flash-1214 on Xolotl-Ada, two days on**: a 20K prompt is read at 1,959 tok/s (22 Dec: 1,226) and answered at 65 tok/s (37.4), a short next message starts after 2 s. The faster reading changes the answers a little and can be turned off. Also fixed: a freeze after long prompts with drafting off. [Numbers](src/ada/README.md#speed-deepseek-v41-flash-1214) |
| **24 Dec** | **A better drafter for DeepSeek-V4.1-Flash-1214 in the same room**: 192 experts at 2 bits (1.6 GB) guess as well as all 384 at 4 bits (6.8 GB); tokens a pass on agent work 2.98 -> 3.60 with five guesses. In the server so far 53.0 -> 54.4 tok/s on the same chats, and 56 tok/s in a real session at 86K to 95K of context. [Numbers](src/ada/README.md#speed-deepseek-v41-flash-1214), [how it is made](tools/draft_train/README.md) |
| **24 Dec** | **DeepSeek-V4.1-Flash-1214 writes about 1.3x faster on Xolotl-Ada**: the bus now helps the CPU with the experts in RAM. A real session on a 4090 + 3060: 57 tok/s on average over 11 answers (47 to 75), a turn that adds 0.5K to 6K tokens is read in 3 to 7.5 s. Also fixed: with NVMe direct on, an expert could be partly wiped after a prompt, which made some answers loop. [Numbers](src/ada/README.md#speed-deepseek-v41-flash-1214) |
| **22 Dec** | **[xol-release](#xol-release-a-local-model-that-can-use-its-own-gpu)**: a local model lends its cards to a job and comes back when the job is done, stuck or off course. [Tool, skill and hook](tools/xol-lease/README.md) |
| **22 Dec** | **DeepSeek-V4.1-Flash-1214 on Xolotl-Ada**: 552B parameters on a 4090 + 3060 at 512K context, 37.4 tok/s decode and 1,226 tok/s prompt reading at 20K (`--route-prior 0.7` and [Xolotl Direct](docs/XOLOTL_DIRECT.md); previous engine 27.2 and 728), next turn 2.4 s, load 40 s. One `.xolotl` pack [on Hugging Face](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored) beside the GGUF release. [Notes](src/ada/README.md#speed-deepseek-v41-flash-1214) |
| **22 Dec** | **Mistral 5 Nano (NemoChonk 95B-A7B)**: [our XQ-EXL3 3.0 bpw pack](https://huggingface.co/IndrasMirror/NemoChonk-Nano-95B-A7B-XQ-EXL3-Uncensored) (44.6 GB) on the new engine, 130-152 tok/s decode and 4,437-6,165 tok/s prompt reading at 512K context; KL to the original 0.018 on the text the model writes, top-1 98.0 %. Built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). [Notes](src/ada/README.md) |
| **15-20 Dec** | **[DeepSeek-V4.1-Flash-1214 XQ-EXL3](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored)**: mixed XQ + EXL3 experts in 126 GiB, uncensored at run time (0/100 refusals), Gauntlet v3-small **4.50, the same as the 1214 API**, ~42-45 tok/s on a 4090 + 3060 with DSpark. Healed with Kintsugi on 20 Dec. Along the way: 2.3-3.4x faster CPU kernels for half-bit EXL3 experts, EXL3 dense layers, and RTX 20 builds again ([#209](https://github.com/Indras-Mirror/Xolotl/issues/209)). [Notes](docs/DEEPSEEK_V41.md#latest-2026-12-15-deepseek-v41-flash-1214) |
| **12 Dec** | **[Swift-Qwen4](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)** (ukisai) runs on our 29 GB Qwen4 file as a run-time tensor override: MATH 89 -> 92 % at 18 % fewer tokens. [Notes](docs/QWEN4.md#12-dec-2026-swift-qwen4) |
| **11-12 Dec** | **EXL3 models run on Xolotl** ([exllamav3](https://github.com/turboderp-org/exllamav3)'s trellis format, native on the GPU). Ember-4-35B-A3B: 285 tok/s decode, ~4,750 tok/s prefill on one 4090. [Notes](docs/QWEN4.md#11-dec-2026-exl3-models-run-on-xolotl-ember-4-35b-a3b) |
| **11 Dec** | **Sparkle + Unbound** run-time LoRA for Qwen4 (Gauntlet 5.51 vs 5.09) and a **heal LoRA trained inside the engine** (59 % of an experimental 1.6-bit file's KL gap closed). [Notes](docs/QWEN4.md#11-dec-2026-sparkle--unbound-and-the-heal-lora) |
| **10 Dec** | **[Qwen4-35B-A3B XQ 29 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)**: ~70 % of the remaining gap to Q8_0 closed. [Notes](docs/QWEN4.md#10-dec-2026-the-29-gb-file-and-sparkle-21) |
| **8-9 Dec** | Trellis **TQP4 / TQP3** (experts down to ~2 bpw), and why Qwen4 compresses badly: its routing sits on a knife edge. |
| **4-8 Dec** | **Qwen4-35B-A3B day 0**: 24 GB XQ file, 214-264 tok/s and the full 1M context on one 4090; new MTP head, Unbound head fix in situ. [Notes](docs/QWEN4.md) |
| **Earlier** | [Looped adapters](docs/LOOPED_ADAPTERS.md) + [think-less edits](docs/WSP.md), [ERNIE-5.5-Flash](docs/ERNIE.md), [Bonsai 2.5](docs/BONSAI.md), [Inkling-2-Mini](docs/INKLING.md), DeepSeek-V4.1 [fast mode](#fast-mode-deepseek-v41) + [Xolotl Direct](docs/XOLOTL_DIRECT.md), [LoRA training](docs/LORA_TRAINING.md) on one 4090. |

## xol-release: a local model that can use its own GPU

A big local model fills both cards and most of the RAM. Ask it for a picture, a training run or a build, and there is no room left to do it. With **xol-release** the
model steps aside for the job and comes back afterwards:

1. it unloads (6 to 10 s) and new requests are held off,
2. the job has the whole PC,
3. the model loads again (30 to 40 s) and reads how it went. Its conversation was kept on disk: with a 73K-token chat the next turn took 2.6 s instead of 47 s.

**The model sets the conditions itself**: which file must appear, when the goal is reached, which output means it is broken, how long it may take. The job is closed as
soon as the goal is reached or a condition breaks, and the model is told which. If the job hangs, or the session is killed, the model still comes back.

```bash
xol-lease --goal "render, then fit" -- bash -c '
  xol-lease --done-when "test -s frames/3.png" --fail-on Traceback -- python render.py    # never exits by itself
  xol-lease --expect out/best.pt --fail-on "loss nan" --ttl 900   -- python fit.py'       # two jobs, one swap
```

What our models did with it on 22 Dec (4090 + 3060; asked in plain words, told what to do and not how to use the cards):

| Model | Asked for | What happened |
| --- | --- | --- |
| **Mistral 5 Nano** | results from two GPU scripts that never end by themselves | set a goal, a failure and a time limit for each, closed them after 7 s and 18 s, checked the files; 58 s with both swaps |
| **DeepSeek 1214** | two pictures, and an honest opinion | rendered them in ComfyUI in two swaps, looked at the results and named the flaws |
| **DeepSeek 1214 leading Nano** | a small Python library with tests, written by Nano | wrote the brief, stepped aside for Nano (81 s), found a bug in the review and sent it back; 49 tests pass |

Nano's first try was a plain `timeout`: the instructions listed the conditions without saying when to use which. The skill now does.

With more than one card it looks first: what fits on a card the model does not hold runs there, and the model stays loaded.

It works with any agent that can run a shell command. The [skill](tools/xol-lease/SKILL.md) tells the agent when a swap is worth it, and an optional hook catches GPU
commands by itself. Linux, any model served by Xolotl. **[Setup and details](tools/xol-lease/README.md)**

## Opt-in extras

Off unless you pass them. Measured on our files; the linked page has every number.

| What | Model | Measured | How |
|---|---|---|---|
| **[Fast mode, 1214](docs/XOLOTL_FAST.md#1214-on-xolotl-ada)** | DeepSeek 1214 (Xolotl-Ada) | +24 % decode on long replies, +43 % on short ones; less exact (below) | `--route-prior 1.0` |
| [Fast mode, V4](docs/XOLOTL_FAST.md) | DeepSeek-V4.1 V4 | +26 % decode, same Gauntlet score | `XOLOTL_SHADOW=$(cat V4.fast.x41s.list)` |
| [Looped adapters](docs/LOOPED_ADAPTERS.md) | DeepSeek-V4.1, Qwen3.8-Flash-Next | DeepSeek hard coding 4/9 -> 6/9, about 2x the time | `--loop-adapter <file> --loop-passes 2` |
| [Sparkle + Unbound LoRA](docs/QWEN4.md#11-dec-2026-sparkle--unbound-and-the-heal-lora) | Qwen4-35B-A3B | Gauntlet 5.27 -> 5.51, -9 % tokens | `XOLOTL_LORA_STACK=Qwen4-35B-A3B-Sparkle-Unbound-r64.lst` |
| [Swift attention](docs/QWEN4.md#12-dec-2026-swift-qwen4) | Qwen4-35B-A3B | same scores within noise, -6 to -24 % tokens | `XOLOTL_TENSOR_OVERRIDE=Qwen4-35B-A3B-Swift-attn.override.gguf` |
| [Concept think-less edit](docs/WSP.md) | Qwen3.8-27B | AIME 11/12 -> 12/12, -35 % tokens | `xolotl-dense --lora qwen38-27b-concept-r1-lora.gguf` |
| **[Concise v2 + HalfWit](src/ada/docs/models/mistral5.md#trunk-overlays)** | Mistral 5 Nano (Xolotl-Ada) | Gauntlet 5.83 at 22.8K tokens (3 runs); as released 4.50 at 113.4K (1 run) | `XOLOTL_TRUNK=concise.trunk,halfwit-on-concise.trunk` |
| [Looped 27B](docs/WSP.md#looped-qwen38-27b) | Qwen3.8-27B | AIME 12/12 together with Concept | `xolotl-dense --looped looped-v31-T3.gguf` |
| [Think-less vectors](docs/WSP.md#inkling-2-mini-and-qwen38-flash-next-ports) | Inkling-2-Mini, Qwen3.8-Flash-Next | -28 % and -18 % tokens, AIME no worse | `XOLOTL_INKLING_OVERRIDE` / `--control-vector-scaled` |

The Qwen4 LoRA and the Swift file work on both engines: the main one and [Xolotl-Ada](src/ada/docs/models/qwen4-35b-a3b.md#fine-tunes-mixed-in-while-loading) with the EXL3 packs.

Made by others. Apache-2.0: Sparkle-2.1 (Egzakta AI Lab) and Unbound v1.2 ([nokeep](https://nokeep.ai)); [Swift-Qwen4](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (ukisai); [HalfWit](https://huggingface.co/commonsensei/NemoChonk-Nano-95B-A7B-HalfWit) (commonsensei). Mistral 5 Ecosystem Open-Weight License: [Concise v2](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise) (detectivevoke).

### Fast mode (DeepSeek-V4.1)

| | Setting | Decode (tok/s) | Same next token as the original | Gauntlet |
|---|---|---:|:---:|:---:|
| **1214**, RTX 4090 + 3060 | `--route-prior 0.7` (ours) | 29.7 long, 62.9 short replies | 90.1 % | |
| | **fast: `--route-prior 1.0`** | **36.7 long, 89.8 short** | **85.4 %** | 4.50 (previous engine) |
| **V4**, RTX 4090 | normal | 32.6 agent, 26.1 after an 8K prompt | 87.0 % | 4.99 |
| | **fast: `XOLOTL_SHADOW`** | **41.1 agent, 33.0 after 8K** | **86.2 %** | 4.99 |

- **1214** on [Xolotl-Ada](src/ada/README.md): the router prefers experts a card already holds. No extra file. It costs more accuracy than V4's.
- **V4**: reads a 2-bit copy of the two biggest expert formats (~40 GB). Download it from `v4-fast/`, or build it once in about 30 minutes on the CPU:
  `build-xolotl/ds41_generate -m V41-XQ-1017-v4.gguf --build-shadow /nvme/V4.fast.x41s`

Details: [docs/XOLOTL_FAST.md](docs/XOLOTL_FAST.md). V4's idea is compress-then-correct from [PROMETHEVS](https://github.com/Magnvs7/Promethevs) (Ryan Flavell).

## What one PC can do

**One RTX 4090 (24 GB) · Ryzen 7 5700X · 110 GB DDR4 · one NVMe drive.** Every number is measured on that machine,
through the real server, while the model works through the [Gauntlet](tools/gauntlet/README.md) v3-small: 6 hard
agentic coding tasks graded by hidden tests, 10 turns each, thinking on (32K-token budget), each model as it is
served. Decode is the generation speed during those tasks.

| Model                                                                                                             | Size      | Score (of 6) | Decode (tok/s) | Prefill (tok/s) | Context | API score |
| ----------------------------------------------------------------------------------------------------------------- | --------- | :----------: | :------------: | :-------------: | :-----: | :-------: |
| **[Qwen3.8-27B Swift-1.5 XQ 14 GB](https://huggingface.co/IndrasMirror/Qwen3.8-27B-Swift-1.5-XQ-Uncensored)** (ours, uncensored) | 27B dense |     6.00     |      120       |   1,840-2,120   |   200K  |     -     |
| **Qwen3.8-27B** (Swift-1.5 GSQ-RCO, 13.2 GB)                                                                      | 27B dense |     5.50     |      105       |   1,420-1,630   |   200K  |    4.47   |
| **[Agent-Venus-35B-A3B XQ-EXL3 19 GiB](https://huggingface.co/IndrasMirror/Agent-Venus-35B-A3B-XQ-EXL3)** (ours, DFlash 2 + Sparkle + Unbound, [Xolotl-Ada](src/ada/README.md), sampled; clean MTP **5.70/6**; 15 GiB pack **71.5 tok/s** on one RTX 3060 12GB) | 35B MoE, 3B active | **5.92** | 280 | ~4,600 | 512K | - |
| **[ERNIE-5.5-Flash XQT 93 GB](https://huggingface.co/IndrasMirror/ERNIE-5.5-Flash-XQT-Uncensored)** (ours, uncensored, [engine](docs/ERNIE.md); 4090 + 3060) | 280B MoE, 14B active | **5.50** | 21.6 | ~113 | 64K | - |
| **[Qwen4-35B-A3B XQ 24 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)** (ours, uncensored via `--abl-proj`, Loop add-on + DFlash2, [notes](docs/QWEN4.md)) | 35B MoE, 3B active | 5.00 | 198 | 4,995 | 1M | - |
| **[Qwen4-35B-A3B XQ-EXL3 19 GiB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored)** (ours, uncensored, with Swift + Sparkle + Unbound, [Xolotl-Ada](src/ada/docs/models/qwen4-35b-a3b.md), mean of 8 sampled runs; the 15 GiB pack 4.53 at 441 tok/s) | 35B MoE, 3B active | 4.69 | 396 | 9,574 | 512K | - |
| **[DeepSeek-V4.1-Flash-1017 V4](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored)**     | 552B MoE  |     4.99     |      32.6      |     289-409     |   512K  |    4.49   |
| **[DeepSeek-V4.1-Flash-1214 XQ-EXL3 126 GiB](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored)** (ours, uncensored via `--lora`; 4090 + 3060) | 552B MoE | **4.50** | 41.9 | 91-95 | 512K | 4.50 |
| **DeepSeek-V4.1 V4, [fast mode](#fast-mode-deepseek-v41)**                                                        | 552B MoE  |     4.99     |      41.1      |     258-439     |   512K  |     -     |
| **[Muse Glimmer 1.5 30B XQ-EXL3 15.9 GB](https://huggingface.co/IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored)** (ours, uncensored by a per-prompt switch, DFlash 2, [notes](docs/GLIMMER.md)) | 30B dense | **4.50** | 142 | 2,480 | 512K | - |
| **[NemoChonk Nano 95B-A7B XQ-EXL3 44.6 GB](https://huggingface.co/IndrasMirror/NemoChonk-Nano-95B-A7B-XQ-EXL3-Uncensored)** (Mistral 5 Nano; ours, uncensored, [Xolotl-Ada](src/ada/README.md); 4090 + 3060; with [Concise v2 + HalfWit](src/ada/docs/models/mistral5.md#trunk-overlays), mean of 3 sampled runs; as released 4.50 at 197 tok/s, one run\*; 39-40 tok/s on one RTX 3060 12GB) | 95B MoE, 7B active | **5.83** | 219 | 4,800-6,200 | 512K | - |
| **[Ternary Bonsai 2.5 27B](docs/bonsai/README.md)** (PrismML Q2_0 + AtomicChat uncensor LoRA x1.25) | 27B dense | 4.50 | 107 | 2,050 | 262K | - |
| **[Qwen3.8-Flash-Next XQ 45 GB](https://huggingface.co/IndrasMirror/Qwen3.8-Flash-Next-Swift-1.5-XQ-Uncensored)** | 125B MoE  |     4.49     |      157       |   3,800-4,070   |   200K  |    3.90   |
| **Ember-4-35B-A3B EXL3 16.6 GB** (Kryzern's encode, read natively with `--exl3`, Sparkle + Unbound + `--abl-proj`, [notes](docs/QWEN4.md#11-dec-2026-exl3-models-run-on-xolotl-ember-4-35b-a3b)) | 35B MoE, 3B active | 4.91\*\* | ~250 | 4,770 | 128K | - |
| **[Qwen4-35B-A3B XQ 29 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) + [Sparkle-2.1](#opt-in-extras)** (ours, layers 0-11 at Q8, no Loop add-on, [notes](docs/QWEN4.md#10-dec-2026-the-29-gb-file-and-sparkle-21)) | 35B MoE, 3B active | 4.44 | 247 | 4,765 | 1M | - |
| **[Inkling-2-Mini XQ Unbound 13.9 GB](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored)** (ours, uncensored, [engine](docs/INKLING.md)) | 26B looped MoE, 3B active | 4.42 | 116.5 | 3,500-4,190 | 512K | - |
| **GLM-5.3-Flash**                                                                                                 | 320B MoE  |   to come    |     28.5-29    |     312-450     |   512K  |    5.87   |

<sub>One greedy Gauntlet run per model (temperature 0, so a rerun repeats the same tokens), except the rows marked as sampled. Score = each task's
progress summed (1 per solve, partial credit from the hidden tests). API score = the model's own full-precision API
through OpenRouter, same tasks and turns (8 Nov). ERNIE runs on two cards (4090 + 3060 expert tier; one 4090 decodes
~15 tok/s). Qwen4 rows: prefill of a fresh 32K prompt (inside the agent tasks, where each turn adds a few
hundred tokens to a cached context, both Qwen4 files run ~1,000-1,350 tok/s). Qwen4-Max's API scores 5.50/6 on the same tasks, the bar a local Qwen 4 quant will be read against. \*NemoChonk row: 1 Jan, sampled as Mistral recommends, with [Xolotl Direct](docs/XOLOTL_DIRECT.md)'s card-to-card link; the runs scored 6.0 / 5.5 / 6.0, and one run moves by up to a point. Its prefill is from the [engine's own table](src/ada/README.md#speed-nano). \*\*Ember row: mean of 6 sampled runs (4.80 / 5.21 / 6.00 / 4.76 / 3.89 / 4.79), the 29 GB file with the same add-on and sampling 5.48 over 6. Per-model
notes, dates, token counts and the Q8_0 references: [docs/xolotl/BENCHMARKS.md](docs/xolotl/BENCHMARKS.md#gauntlet-v3-small-notes-the-readme-table).</sub>

**Smaller cards.** The engine fits the work to the card, and what doesn't fit lives in RAM and on the SSD, so RAM
matters as much as VRAM. Measured on 12 GB cards: **Mistral 5 Nano** (95B) at
**39-40 tok/s** (RTX 3060 12GB + 36 GB RAM), **Agent-Venus-35B-A3B XQ-EXL3 15 GiB** at **71.5 tok/s** code decode
and **809 tok/s** prefill (RTX 3060 12GB + 17.5 GiB RAM, Xolotl-Ada `sm_86`, DFlash 2), DeepSeek-V4.1 at 8-10 tok/s
(RTX 3060, 46 GB RAM), Qwen3.8-Flash-Next at 39-48 tok/s (RTX 3060 / 4070). The runs, and what your machine needs:
[docs/WILL_IT_RUN.md](docs/WILL_IT_RUN.md).

## Quick start

Linux (or Windows 11 for DeepSeek-V4.1, [docs/WINDOWS.md](docs/WINDOWS.md)), an NVIDIA GPU, CUDA 12.x/13.x, and as much RAM as you can.

```bash
git clone https://github.com/Indras-Mirror/Xolotl.git xolotl && cd xolotl
bash tools/xolotl/fetch-llama.sh   # llama.cpp at the pinned commit + tools/xolotl/ggml/xolotl-ggml.patch -> third_party/llama.cpp
cmake -S . -B build-xolotl -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON \
  -DSTRATA_MMQ_KQUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp -DSTRATA_DSV41_FQ_OP=ON \
  -DSTRATA_DSV41_HC_MIX=ON
ninja -C build-xolotl      # strata + its xolotl name, xolotl-dense, glm_generate, ds41_generate, ds4_generate
                           # (the picture reader is strata-vision, also as xolotl-vision beside it)
```

Get a model:

- **DeepSeek-V4.1-Flash-1214:** the **[XQ-EXL3 build](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored)** of the December checkpoint. With an RTX 40
  as the main card take the one-file `.xolotl` pack + the Engram tables and run them on [Xolotl-Ada](src/ada/README.md): on that card alone, or with any RTX 30 or 40 card
  as a helper (3060, 3090 ...). Without an RTX 40 in the PC take the GGUF in `DeepSeek-V4.1-Flash-1214-XQ-EXL3-GGUF/` (same quant, slower) and run it on `ds41_generate`.
- **Mistral 5 Nano:** the **[XQ-EXL3 3.0 bpw pack](https://huggingface.co/IndrasMirror/NemoChonk-Nano-95B-A7B-XQ-EXL3-Uncensored)** (44.6 GB, RTX 40 as the main card, any
  RTX 30 or 40 card can help; also on [one RTX 3060 12GB](src/ada/docs/models/mistral5.md#one-12-gb-card) with 40 GB of free RAM). Build and serve: [src/ada](src/ada/README.md#build).
- **Qwen4-35B-A3B** with an RTX 40 card: one of the **[XQ-EXL3 packs](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored)** (32.8 or 36.7 GB) on [Xolotl-Ada](src/ada/docs/models/qwen4-35b-a3b.md). Without one: the GGUF files below.
- **DeepSeek-V4.1-Flash:** the **[1017 builds](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored)**
  of the October checkpoint (V4 recommended, with `v4/rank-1017-v4.bin`), or the earlier
  [GSQ build](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-GSQ-Uncensored) (152 GiB, mixed ternary /
  2-bit / 3-bit). Both cards have the download and Engram steps. Optional for V4: the
  [fast-mode](#fast-mode-deepseek-v41) sidecar (~40 GB), built once with `ds41_generate --build-shadow`.
- **Qwen4-35B-A3B:** **[XQ 24 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)** (the `.gguf`,
  `--abl-proj` sidecar, `mtp-rt/` and `qwen4exp-40x256.bin`; pack once with `tools/iq_pack.py --compat-bf16` and keep the
  GGUF on NVMe). Config: [docs/QWEN4.md](docs/QWEN4.md#long-context-the-full-1m-on-one-4090-5-dec).
- **Qwen3.8-Flash-Next:** **[XQ 45 GB](https://huggingface.co/IndrasMirror/Qwen3.8-Flash-Next-Swift-1.5-XQ-Uncensored)**
  (the two `.gguf` shards plus `pack-qfn45/`).
- **Qwen3.8-27B:** any dense Qwen3.8-27B GGUF. `python tools/dense_setup.py --download UD-Q4_K_M --build --arch 89` fetches
  one and writes its run config; add `--mtp --ngram-chain` to its engine args for the fast (still exact) decode.

Then serve it (edit the model paths in the DeepSeek and GLM configs first):

```bash
python3 tools/v41/serve/serve_ds41.py --engine strata --config tools/v41/serve/strata-ds41.json --port 8150           # DeepSeek-V4.1-Flash
XOLOTL_SHADOW=$(cat /nvme/V4.fast.x41s.list) python3 tools/v41/serve/serve_ds41.py ...                                # the same in fast mode (V4)
python3 tools/glm/serve/serve_glm.py  --engine strata --config tools/glm/serve/strata-glm-maya-abl-512k.json --port 8144  # GLM-5.3-Flash
python3 -m serve.server --engine strata --config <your-qwen4.json> --port 8162                                       # Qwen4-35B-A3B (1M context)
./scripts/xol-qfn.sh --serve-only --model <shard 1 .gguf> --pack <pack-qfn45>                                       # Qwen3.8-Flash-Next (port 8099)
python3 -m serve.server --engine strata --config <your-27b.json> --port 8090                                          # Qwen3.8-27B (exe: build-xolotl/xolotl-dense)
```

Then point any OpenAI- or Anthropic-compatible client at `http://127.0.0.1:<port>/v1`.

## How it works, in one paragraph

A mixture-of-experts model only uses a few experts per token. Xolotl keeps every expert somewhere - the hottest in
VRAM, tens of GiB in a pinned RAM arena the GPU reads by DMA, the rest on NVMe read at the drive's ceiling - and
moves the ones each token's router asks for, a layer ahead. Each model adds its own tricks: DeepSeek-V4.1 gets a
calibrated mixed-precision quantisation, speculative decoding with exact sampling, a bit-exact 4-bit KV cache for 512K
context, an arena that adapts to the conversation, an opt-in fast mode that reads a 2-bit copy of its biggest experts,
and Xolotl Direct, which lets the NVMe drive write experts straight into VRAM; GLM-5.3-Flash gets its abliteration LoRA on every path and soft
pruning; the Qwen models get MTP speculative decoding, and Qwen4-35B-A3B streams its 1M-token K/V from RAM. **[Read the full write-up](docs/xolotl/HOW_IT_WORKS.md).**

## Read more

| Doc                                                | What's in it                                                                      |
| -------------------------------------------------- | --------------------------------------------------------------------------------- |
| [How Xolotl works](docs/xolotl/HOW_IT_WORKS.md)    | the three memory tiers, per-model engines, the server, the agent-loop work        |
| [Will it run on my machine?](docs/WILL_IT_RUN.md)  | GPU, RAM and disk needs for DeepSeek-V4.1                                         |
| [Benchmarks](docs/xolotl/BENCHMARKS.md)            | every measured number, exactness checks, how to measure your own PC               |
| [Qwen 4](docs/QWEN4.md)                            | Qwen4-35B-A3B: our XQ file, speed, 1M context, how to run it, why it quantises badly |
| [Think-less edits](docs/WSP.md)                    | Concept's weight-space programming, our MoE fits, Looped-Qwen3.8-27B              |
| [Looped adapters](docs/LOOPED_ADAPTERS.md)         | recurrent-depth adapters for DeepSeek-V4.1 and Qwen3.8-Flash-Next: port, gates, results |
| [Changelog](docs/xolotl/CHANGELOG.md)              | everything that landed, newest first, with the PR numbers and who did it          |
| [DeepSeek-V4.1-Flash engine](docs/DEEPSEEK_V41.md) | GSQ quantisation, DSpark, the fp4 KV cache, Engram                                |
| [Xolotl-Ada engine](src/ada/README.md)             | Mistral 5 Nano, DeepSeek 1214, Qwen4-35B-A3B, Muse Glimmer and MiniCPM-o on RTX 30 and 40 cards: build, serve, speeds |
| [Xolotl Direct](docs/XOLOTL_DIRECT.md)             | drive to VRAM and card to card on the stock driver: setup, numbers, safety        |
| [xol-release](tools/xol-lease/README.md)           | lend the cards of a loaded model to a job and get the model back: conditions, a hook and a skill for agents |
| [DeepSeek-V4.1 fast mode](docs/XOLOTL_FAST.md)     | the 2-bit expert sidecar: build, serve, switches, what it costs and what we tried |
| [DeepSeek-V4.1 on Windows](docs/WINDOWS.md)        | native MSVC + CUDA build, configs, RTX 50 notes                                   |
| [GLM-5.3-Flash engine](docs/glm)                   | KDA + MLA attention, the LoRA on routed experts, soft pruning                     |
| [Prune masking](docs/EXPERT_KEEP.md)               | `STRATA_EXPERT_KEEP` task profiles: keep lists, how to build and gate one, results |
| [LFM3-Omni engine](docs/LFM3.md)                   | pictures, audio, video and speech on a 2B model, park/unpark beside a big one     |
| [Muse Glimmer engine](docs/GLIMMER.md)             | Meta's dense 30B at 512K on 24 GB, its channel / ATEM tool-call format, pictures and video |
| [Pointer model](docs/POINTER.md)                   | Dexter-1 0.8B: a small model that moves the mouse, 1.6 GB, without torch          |
| [Inkling-2-Mini engine](docs/INKLING.md)           | Thinking Machines' looped MoE: 512K on 24 GB, DSpark drafter, pictures, our quant |
| [Ternary Bonsai 2.5 27B](docs/BONSAI.md)           | PrismML's ternary 27B on xolotl-dense: Hadamard-folded weights, MTP, pictures, LoRA adapters |
| [ERNIE-5.5-Flash engine (preview)](docs/ERNIE.md)  | Baidu's 280B latent MoE: our [XQ file on HF](https://huggingface.co/IndrasMirror/ERNIE-5.5-Flash-XQ-Uncensored), which GGUFs it reads, flags |
| [Qwen3.8-27B dense howto](docs/dense/HOWTO.md)     | dense vs MoE paths, binaries, configs, MTP (by Mirko Perrone, also in Italian)    |
| [Setting up with an agent](AGENTS.md)              | the build-and-serve steps for an AI agent (or a person) setting Xolotl up         |
| [Qwen3.8 / upstream Strata](README.strata.md)      | the Strata engine this grew from                                                  |
| [History](docs/history/README.md)                  | earlier session notes, kept as written                                            |
| [Brand kit](docs/brand/XOLOTL_BRAND.md)            | logo, banner, palette                                                             |

## Credits

<img src="docs/brand/assets/logo-circle-400.png" alt="Xolotl" width="110" align="right">

Built on **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp),
the EXL3 kernels ported from [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp (MIT),
with the Qwen3.8-27B dense port by [perronemirko](https://github.com/perronemirko/Strata), Xolotl-Ada grown from
[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), and the looped adapters by
Alexey Fateev (alesha-pro) and Jason Titus (sliderforthewin). Model weights by DeepSeek,
Mistral AI, Zhipu AI, Baidu, Qwen, Liquid AI, Meta and Thinking Machines, with quants, fine-tunes and refusal edits by peasantsmith, ukisai,
d0xin, gcsa-abliterix, nokeep, unsloth and Kryzern (Ember-4). Thanks to
every contributor: Pybsama, NektoDron, Xiaomi2008, ElXreno, AlexeyMatskevich, paul123637-lab, kelheor, exye137, penink-WH, cpacsm75,
jesdga95 (Basalt) and Ryan Flavell (PROMETHEVS). Who did what: **[CREDITS.md](CREDITS.md)**.

*Xolotl* is Quetzalcoatl's dark twin, who carries the dead up from the underworld - as the engine carries experts up
from RAM and NVMe. Research code from one developer, measured on one PC; reports from other hardware welcome. MIT.

## Support

If Xolotl's been useful to you and you want to help support what I do, you can shout me a coffee on
[Ko-fi](https://ko-fi.com/indrasmirror). Every bit helps keep this going :)

Write-ups, benchmarks and news about Xolotl: **[indrasmirror.au](https://indrasmirror.au/blog-xolotl-frontier-models-one-gaming-pc)**. Custom quants, abliteration sidecars and local hardware setups: **[indrasmirror.au/quantisation-abliteration](https://indrasmirror.au/quantisation-abliteration)**.
