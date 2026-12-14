<p align="center"><img src="docs/brand/assets/readme-header-1200.png" alt="Xolotl - frontier MoE models on one gaming PC" width="100%"></p>

<h1 align="center">Xolotl</h1>

<p align="center"><b>DeepSeek-V4.1-Flash, all 552 billion parameters, on one gaming PC at 33 tok/s on real agent tasks (41 in fast mode)</b>, alongside Qwen4-35B-A3B (1M context, 124-264 tok/s on one 4090), ERNIE-5.5-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen3.8-27B, Inkling-2-Mini, Muse Glimmer 30B, Ternary Bonsai 2.5 27B and LFM3-Omni, all behind one OpenAI- and Anthropic-compatible server. Linux · NVIDIA · MIT.</p>

> **Built from [Strata](https://github.com/Niko1221/Strata), and grown a long way past it.** Niko1221's engine, server
> and core kernels are still at the heart of it; Xolotl adds more than 70,000 lines on top: its own engines for
> DeepSeek-V4.1, GLM-5.3-Flash, ERNIE-5.5-Flash, Inkling-2-Mini, LFM3-Omni and the dense Qwen3.8-27B (grown from Mirko
> Perrone's port), plus the quantisation, expert tiering and serving behind every model here.

> **Notices (8 Dec)**
> - **Qwen4-35B-A3B runs at 214-264 tok/s decode and 5.5-8.2K tok/s prefill on one RTX 4090** (5 Dec, MTP with
>   `--mtp-q4 all`, GGUF on NVMe), and **its full 1M context fits the same card**: a 1.02M-token prompt reads at
>   4,456 tok/s, all 8 needles recalled, then decodes at 124 tok/s ([table](docs/QWEN4.md#long-context-the-full-1m-on-one-4090-5-dec)). Our abliterated 24 GB XQ-Abl file is up at
>   [IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored).
>   Keep the GGUF on NVMe and leave `--ple-io` unset (Qwen4 reads PLE rows every token).
>   Status and plan: [docs/QWEN4.md](docs/QWEN4.md).
> - **A second card is an expert tier, not a layer split** (`--remote-device 1`, DeepSeek-V4.1 and ERNIE): keep it free
>   while serving; a 12 GB card already running another model aborts the start.
> - **XQT files are trellis-coded** (TQP3/4/5/6/7): they need Xolotl's engines, not upstream llama.cpp. Plain XQ files use
>   standard GGUF types.

## Latest

Every item with its numbers, PR links and credits: [docs/xolotl/CHANGELOG.md](docs/xolotl/CHANGELOG.md).

- **15 Dec** - **DeepSeek-V4.1-Flash-1214 ready.** DeepSeek's December checkpoint has the same architecture, tensor names and weight format as 1017 (FP8 dense, FP4 routed experts, the same Engram tables), so the converter and engine take it as is. The one numerics change in its reference `model.py` (the attention output is FP8-rounded before `wo_a`, also in the DSpark block) is now in the engine: on with the GGUF key `deepseek41.attention.output_fp8`, which `v41_gguf` writes when the checkpoint's own `inference/model.py` does it, or by hand with `--o-fp8` / `STRATA_O_FP8=1`; 1017 files are unchanged. Its indexer change (owner layers always publish their index keys) is what the engine already did, and its prompt text is byte-identical to 1017 (only control-token boundaries in user / tool text are kept now). **Coming: our DeepSeek-V4.1-Flash-1214 XQ-EXL3 build** (quantized from the untouched 1214 parent, EXL3 experts and, new, EXL3 dense projections, uncensored by a run-time adapter), target the weekend of 19-20 Dec. [Notes](docs/DEEPSEEK_V41.md#latest-2026-12-15-deepseek-v41-flash-1214).
- **12 Dec** - **Swift-Qwen4** ([Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), ukisai's attention-only fine-tune, Apache-2.0) runs on our 29 GB Qwen4 file as a **run-time tensor override**: a 1.28 GB side file holds its 100 attention tensors (Q8_0) and replaces ours at load, no merge, no requant (`XOLOTL_TENSOR_OVERRIDE`). With Sparkle + Unbound, paired n=100: MATH 89 % -> 92 % at 18 % fewer tokens, MMLU 85 % -> 83 % at 6 % fewer (both within noise), three.js 6/8 vs 6/8 at 24 % fewer tokens. [On Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored), [notes](docs/QWEN4.md#12-dec-2026-swift-qwen4).
- **11-12 Dec** - **EXL3 models run on Xolotl**: the trellis format of [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT) is read natively on the GPU, experts and dense projections stay EXL3. First model: [Ember-4-35B-A3B](docs/QWEN4.md#11-dec-2026-exl3-models-run-on-xolotl-ember-4-35b-a3b) (Kryzern's ~16.6 GB EXL3 encode of Qwen4-35B-A3B): **285 / 264 tok/s** decode at 16K / 32K and ~4,750 tok/s prefill on one 4090, 127K prompt with 8/8 recall at 228 tok/s, KL to Q8_0 0.181 (exllamav3 itself: 0.184). Gauntlet v3-small, 6 sampled seeds: Ember 4.91 vs our 29 GB XQ file 5.48 - the 29 GB stays the quality pick, Ember the speed / VRAM pick. Serve with `--exl3 <dir>` (`tools/exl3/ember_to_xolotl.py` converts).
- **11 Dec** - **Sparkle + Unbound** replaces Sparkle-2.1 as our Qwen4-35B-A3B run-time add-on: one in-situ LoRA (Egzakta's Kvark-Sparkle-2.1 + the v1.2 update of Qwen4-35B-A3B-Unbound by [nokeep](https://nokeep.ai)), Gauntlet v3-small sampled on the 29 GB file 5.51 over 3 seeds at 101K tokens vs Sparkle alone 5.09 at 143K, [on Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored). **Heal LoRA, trained in the engine**: the Qwen4 trainer now runs inside Xolotl (~17x the PyTorch one per token); on Rayn, our experimental ~1.6-bit-expert XQ + XQT file, an 83 MB rank-16 heal LoRA on ~6M tokens takes held-out KL to Q8_0 from 0.476 to 0.246 (59 % of the gap; harmful flips 8.45 % -> 5.31 %), [experimental release](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQT-EXP-TrellisMix-1.6bit). Engine LoRA rank cap 64 -> 256. [Notes](docs/QWEN4.md#11-dec-2026-sparkle--unbound-and-the-heal-lora).
- **10 Dec** - **Qwen4-35B-A3B XQ 29 GB**: the 24 GB file with layers 0-11 experts and the PLE table at Q8_0 removes ~70 % of its remaining gap to Q8_0 (held-out KL 0.129 -> 0.0996; Q8_0 vs Q8_0 across two cards = 0.087), on [Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) with the **Sparkle-2.1** think-less LoRA (Egzakta AI Lab) as a run-time add-on. [Notes](docs/QWEN4.md#10-dec-2026-the-29-gb-file-and-sparkle-21).
- **8-9 Dec** - **Trellis TQP4 / TQP3** (2.125 / 1.625 bpw) join TQP5/6/7: mixed XQ + XQT files down to ~2 bpw of experts (first one: Qwen4-35B at ~10 GB core, PPL 6.464 vs 6.376). **Why Qwen4 compresses badly**: its top-8 routing sits on a knife edge; route dump/replay hooks (`XOLOTL_ROUTE_DUMP` / `_REPLAY`, off by default) measure it: Q8_0's routes forced on the 24 GB file cut KL 0.075 -> 0.015, and the same Q8_0 on two GPUs already differs by KL 0.10 at equal perplexity. Load time 38 -> 18 s. [CHANGELOG](docs/xolotl/CHANGELOG.md)
- **8 Dec** - **Qwen4-35B-A3B:** Qwen's updated MTP head (1207) packs and serves; DFlash2 stays the drafter (it beats MTP on prose and code alike, 227-272 vs 193-238 tok/s multi-turn). nokeep's **Unbound** output-head fix runs **in situ on our XQ file** - no merge, no requant: CJK leak 10/30 replies -> **1/30** at +0.002 KL (`XOLOTL_HEAD_LORA`); its refusal bake loads as an `--abl-proj` sidecar (new per-site and stacked formats). KV formats measured on Qwen4: int8 stays the default. [docs/QWEN4.md](docs/QWEN4.md)
- **4-6 Dec** - **Qwen4-35B-A3B, day 0 to one main quant:** a clean 24 GB XQ file (KL 0.081 vs the original) with the uncensoring as a run-time sidecar (0/100 refused, KL 0.102); **214-264 tok/s** decode and the **full 1M context on one 4090** (1.02M-token prompt at 4,456 tok/s, 8/8 needles); DFlash2 drafting; pictures and native video. [docs/QWEN4.md](docs/QWEN4.md)
- **2-4 Dec** - [Looped adapters](docs/LOOPED_ADAPTERS.md) and [think-less edits](docs/WSP.md) at run time (Concept's 0.8 MB Qwen3.8-27B LoRA: AIME 12/12 at 35 % fewer tokens); Qwen3.8-27B long context on the tensor cores (115K decode 29.6 -> 61 tok/s); Hy4-flash with a second card as an expert tier (+19 %).
- **26-29 Nov** - [ERNIE-5.5-Flash](docs/ERNIE.md) on its own engine (XQT-93 scores **5.50/6**, level with Qwen4-Max's API); [Ternary Bonsai 2.5 27B](docs/BONSAI.md) on `xolotl-dense`.
- **7-28 Nov** - [Inkling-2-Mini](docs/INKLING.md) at 127 tok/s and 512K on one card; DeepSeek-V4.1 at 42.7 tok/s on agent tasks with [fast mode](#fast-mode-deepseek-v41) and [Xolotl Direct](docs/XOLOTL_DIRECT.md); Qwen3.8-27B + DFlash2 at 204 tok/s; [Muse Glimmer 30B](docs/GLIMMER.md) at 512K; [LoRA training](docs/LORA_TRAINING.md) on one 4090.

## Opt-in extras

Nothing here changes a model unless you pass it. Each is measured on our files; the doc has every number.

| What | Models | What it does (measured) | How |
|---|---|---|---|
| [Sparkle + Unbound LoRA](docs/QWEN4.md#11-dec-2026-sparkle--unbound-and-the-heal-lora) (Egzakta AI Lab Kvark-Sparkle-2.1 + Qwen4-35B-A3B-Unbound v1.2 by [nokeep](https://nokeep.ai), Apache-2.0) | Qwen4-35B-A3B | one rank-64 LoRA, loaded in situ (no merge, no requant): shorter thinking, Gauntlet v3-small sampled on the 29 GB file 5.51 over 3 seeds at 101K tokens (none 5.27 / 111K, Sparkle alone 5.09 / 143K); replaces the Sparkle-only file | `XOLOTL_LORA_STACK=Qwen4-35B-A3B-Sparkle-Unbound-r64.lst` |
| [Swift-Qwen4 attention override](docs/QWEN4.md#12-dec-2026-swift-qwen4) ([Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) by ukisai, Apache-2.0) | Qwen4-35B-A3B | its attention-only fine-tune as a run-time tensor override, no merge, no requant (exact: same logits as a patched full copy); on the 29 GB file with Sparkle + Unbound, paired n=100: MATH 89 % -> 92 % at -18 % tokens, MMLU 85 % -> 83 % at -6 % (both within noise), three.js 6/8 vs 6/8 at -24 % tokens | `XOLOTL_TENSOR_OVERRIDE=Qwen4-35B-A3B-Swift-attn.override.gguf` |
| [Concept think-less edit](docs/WSP.md) | Qwen3.8-27B | 0.8 MB LoRA: AIME first 12, 11/12 -> 12/12 at 35 % fewer tokens | `xolotl-dense --lora qwen38-27b-concept-r1-lora.gguf` |
| [Think-less vectors](docs/WSP.md#inkling-2-mini-and-qwen38-flash-next-ports) (our fits) | Inkling-2-Mini, Qwen3.8-Flash-Next | Inkling AIME 24 -> 26 of 30, -28 % tokens; QFN 27/30 both, -18 % tokens | `XOLOTL_INKLING_OVERRIDE` / `--control-vector-scaled` |
| [Looped-Qwen3.8-27B](docs/WSP.md#looped-qwen38-27b) | Qwen3.8-27B | layers 24-39 run 3 times; stacks with Concept (12/12, 3708 tokens) | `xolotl-dense --looped looped-v31-T3.gguf` |
| [Looped adapters](docs/LOOPED_ADAPTERS.md) | DeepSeek-V4.1, Qwen3.8-Flash-Next | the middle layers run twice with tiny per-pass LoRAs: DS4.1 hard coding 4/9 -> 6/9 (first 9 of 13), fewer tokens, ~2x wall | `--loop-adapter <file> --loop-passes 2` |
| [Fast mode](docs/XOLOTL_FAST.md) | DeepSeek-V4.1 V4 | a 2-bit copy of the biggest experts: +26 % decode, same Gauntlet score | `XOLOTL_SHADOW=$(cat V4.fast.x41s.list)` |

### Fast mode (DeepSeek-V4.1)

Decode speed is set by how many expert bytes cross the RAM bus and the NVMe drive per token. Fast mode keeps a 2-bit
(Q2_K) copy of the two biggest expert formats in a ~40 GB sidecar and reads that instead; the model file is unchanged.

| DeepSeek-V4.1 V4, RTX 4090 | Decode, agent tasks (tok/s) | Decode, 8K prompt (tok/s) | Gauntlet score | Next-token agreement |
| -------------------------- | --------------------------: | ------------------------: | :------------: | :------------------: |
| normal                     |                        32.6 |                      26.1 |      4.99      |        87.0 %        |
| **fast mode**              |            **41.1 (+26 %)** |          **33.0 (+27 %)** |    **4.99**    |      **86.2 %**      |

```bash
build-xolotl/ds41_generate -m V41-XQ-1017-v4.gguf --build-shadow /nvme/V4.fast.x41s   # once, ~30 min CPU (or download v4-fast/)
XOLOTL_SHADOW=$(cat /nvme/V4.fast.x41s.list)  <your usual serve command>
```

It changes about one token in a hundred, so it is opt-in. The idea is compress-then-correct from
[PROMETHEVS](https://github.com/Magnvs7/Promethevs) (Ryan Flavell). Details: [docs/XOLOTL_FAST.md](docs/XOLOTL_FAST.md).

## What one PC can do

**One RTX 4090 (24 GB) · Ryzen 7 5700X · 110 GB DDR4 · one NVMe drive.** Every number is measured on that machine,
through the real server, while the model works through the [Gauntlet](tools/gauntlet/README.md) v3-small: 6 hard
agentic coding tasks graded by hidden tests, 10 turns each, thinking on (32K-token budget), each model as it is
served. Decode is the generation speed during those tasks.

| Model                                                                                                             | Size      | Score (of 6) | Decode (tok/s) | Prefill (tok/s) | Context | API score |
| ----------------------------------------------------------------------------------------------------------------- | --------- | :----------: | :------------: | :-------------: | :-----: | :-------: |
| **[Qwen3.8-27B Swift-1.5 XQ 14 GB](https://huggingface.co/IndrasMirror/Qwen3.8-27B-Swift-1.5-XQ-Uncensored)** (ours, uncensored) | 27B dense |     6.00     |      120       |   1,840-2,120   |   200K  |     -     |
| **Qwen3.8-27B** (Swift-1.5 GSQ-RCO, 13.2 GB)                                                                      | 27B dense |     5.50     |      105       |   1,420-1,630   |   200K  |    4.47   |
| **[ERNIE-5.5-Flash XQT 93 GB](https://huggingface.co/IndrasMirror/ERNIE-5.5-Flash-XQT-Uncensored)** (ours, uncensored, [engine](docs/ERNIE.md); 4090 + 3060) | 280B MoE, 14B active | **5.50** | 21.6 | ~113 | 64K | - |
| **[Qwen4-35B-A3B XQ 24 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)** (ours, uncensored via `--abl-proj`, Loop add-on + DFlash2, [notes](docs/QWEN4.md)) | 35B MoE, 3B active | 5.00 | 198 | 4,995 | 1M | - |
| **[DeepSeek-V4.1-Flash-1017 V4](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored)**     | 552B MoE  |     4.99     |      32.6      |     289-409     |   512K  |    4.49   |
| **DeepSeek-V4.1 V4, [fast mode](#fast-mode-deepseek-v41)**                                                        | 552B MoE  |     4.99     |      41.1      |     258-439     |   512K  |     -     |
| **[Muse Glimmer 30B](docs/GLIMMER.md)** (heretic IQ4_NL)                                                          | 30B dense |     4.89     |      148       |   3,330-3,410   |   512K  |     -     |
| **[Ternary Bonsai 2.5 27B](docs/bonsai/README.md)** (PrismML Q2_0 + AtomicChat uncensor LoRA x1.25) | 27B dense | 4.50 | 107 | 2,050 | 262K | - |
| **[Qwen3.8-Flash-Next XQ 45 GB](https://huggingface.co/IndrasMirror/Qwen3.8-Flash-Next-Swift-1.5-XQ-Uncensored)** | 125B MoE  |     4.49     |      157       |   3,800-4,070   |   200K  |    3.90   |
| **Ember-4-35B-A3B EXL3 16.6 GB** (Kryzern's encode, read natively with `--exl3`, Sparkle + Unbound + `--abl-proj`, [notes](docs/QWEN4.md#11-dec-2026-exl3-models-run-on-xolotl-ember-4-35b-a3b)) | 35B MoE, 3B active | 4.91\*\* | ~250 | 4,770 | 128K | - |
| **[Qwen4-35B-A3B XQ 29 GB](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) + [Sparkle-2.1](#opt-in-extras)** (ours, layers 0-11 at Q8, no Loop add-on, [notes](docs/QWEN4.md#10-dec-2026-the-29-gb-file-and-sparkle-21)) | 35B MoE, 3B active | 4.44 | 247 | 4,765 | 1M | - |
| **[Inkling-2-Mini XQ Unbound 13.9 GB](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored)** (ours, uncensored, [engine](docs/INKLING.md)) | 26B looped MoE, 3B active | 4.42 | 116.5 | 3,500-4,190 | 512K | - |
| **[Qwen4-35B-A3B XQT EXP TrellisMix 1.6-bit ("Rayn", ~10 GB core)](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQT-EXP-TrellisMix-1.6bit) + heal LoRA** (ours, experimental: how far an 83 MB heal LoRA repairs a heavily quantised file, [notes](docs/QWEN4.md#11-dec-2026-sparkle--unbound-and-the-heal-lora)) | 35B MoE, 3B active | 3.82* | 346 | - | 128K | - |
| **GLM-5.3-Flash**                                                                                                 | 320B MoE  |   to come    |     28.5-29    |     312-450     |   512K  |    5.87   |

<sub>One greedy Gauntlet run per model (temperature 0, so a rerun repeats the same tokens). Score = each task's
progress summed (1 per solve, partial credit from the hidden tests). API score = the model's own full-precision API
through OpenRouter, same tasks and turns (8 Nov). ERNIE runs on two cards (4090 + 3060 expert tier; one 4090 decodes
~15 tok/s). Qwen4 rows: prefill of a fresh 32K prompt (inside the agent tasks, where each turn adds a few
hundred tokens to a cached context, both Qwen4 files run ~1,000-1,350 tok/s). Qwen4-Max's API scores 5.50/6 on the same tasks, the bar a local Qwen 4 quant will be read against. \*Rayn row: the published heal LoRA (rank 16, ~6M tokens), mean of 2 sampled runs (3.43 / 4.21), not a greedy run; the same file without the heal scores 1.00 greedy at 846K tokens. Decode = Rayn + a rank-16 heal, greedy. \*\*Ember row: mean of 6 sampled runs (4.80 / 5.21 / 6.00 / 4.76 / 3.89 / 4.79), the 29 GB file with the same add-on and sampling 5.48 over 6. Per-model
notes, dates, token counts and the Q8_0 references: [docs/xolotl/BENCHMARKS.md](docs/xolotl/BENCHMARKS.md#gauntlet-v3-small-notes-the-readme-table).</sub>

**Smaller cards.** The engine fits the work to the card, and what doesn't fit lives in RAM and on the SSD, so RAM
matters as much as VRAM. Community runs on 12 GB cards: DeepSeek-V4.1 at 8-10 tok/s (RTX 3060, 46 GB RAM),
Qwen3.8-Flash-Next at 39-48 tok/s (RTX 3060 / 4070). The runs, and what your machine needs:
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
| [DeepSeek-V4.1 fast mode](docs/XOLOTL_FAST.md)     | the 2-bit expert sidecar: build, serve, switches, what it costs and what we tried |
| [DeepSeek-V4.1 on Windows](docs/WINDOWS.md)        | native MSVC + CUDA build, configs, RTX 50 notes                                   |
| [GLM-5.3-Flash engine](docs/glm)                   | KDA + MLA attention, the LoRA on routed experts, soft pruning                     |
| [Prune masking](docs/EXPERT_KEEP.md)               | `STRATA_EXPERT_KEEP` task profiles: keep lists, how to build and gate one, results |
| [LFM3-Omni engine](docs/LFM3.md)                   | pictures, audio, video and speech on a 2B model, park/unpark beside a big one     |
| [Muse Glimmer engine](docs/GLIMMER.md)             | Meta's dense 30B at 512K on 24 GB, its channel / ATEM tool-call format, pictures  |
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
with the Qwen3.8-27B dense port by [perronemirko](https://github.com/perronemirko/Strata), and the looped adapters by
Alexey Fateev (alesha-pro) and Jason Titus (sliderforthewin). Model weights by DeepSeek,
Zhipu AI, Baidu, Qwen, Liquid AI, Meta and Thinking Machines, with quants, fine-tunes and refusal edits by peasantsmith, ukisai,
d0xin, gcsa-abliterix, nokeep, unsloth and Kryzern (Ember-4). Thanks to
every contributor: Pybsama, NektoDron, Xiaomi2008, ElXreno, AlexeyMatskevich, paul123637-lab, kelheor, exye137, penink-WH, cpacsm75,
jesdga95 (Basalt) and Ryan Flavell (PROMETHEVS). Who did what: **[CREDITS.md](CREDITS.md)**.

*Xolotl* is Quetzalcoatl's dark twin, who carries the dead up from the underworld - as the engine carries experts up
from RAM and NVMe. Research code from one developer, measured on one PC; reports from other hardware welcome. MIT.

## Support

If Xolotl's been useful to you and you want to help support what I do, you can shout me a coffee on
[Ko-fi](https://ko-fi.com/indrasmirror). Every bit helps keep this going :)

Write-ups, benchmarks and news about Xolotl: **[indrasmirror.au](https://indrasmirror.au/blog-xolotl-frontier-models-one-gaming-pc)**.
