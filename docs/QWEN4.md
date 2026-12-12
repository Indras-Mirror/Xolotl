# Qwen 4

## 12 Dec 2026: Swift-Qwen4

[Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) by ukisai (Apache-2.0) is an attention-only fine-tune of Qwen4-35B-A3B: all 100 attention tensors change (about
0.1 % relative, flat spectrum), the experts, router and everything else are untouched.  So instead of a new quant it
ships as a **run-time tensor override**: `Qwen4-35B-A3B-Swift-attn.override.gguf` on
[Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) (1.28 GB, the 100 attention tensors at Q8_0) replaces the matching tensors of our 29 GB file
when the engine loads it.  No merge, no requant, and it stacks with Sparkle + Unbound.

    XOLOTL_TENSOR_OVERRIDE=Qwen4-35B-A3B-Swift-attn.override.gguf

The engine (`src/core/native_dense.cpp`) uploads every natively served dense tensor that the side file also has (same
name after the shared-input split, same type and shape; the 100 side tensors become 130 after the split) and refuses
to start unless every side tensor matched, so a wrong file cannot half-apply.  Exactness: override vs a patched full
copy of the model, eval16 KL 0.00000.  Against the current serve: KL 0.037, PPL 5.738 -> 5.638.  A rank-256 LoRA of the
same change only gets ~14 % of the way (KL 0.032 left), which is why it is a tensor override and not a LoRA.

Measured on the 29 GB file with Sparkle + Unbound on both arms (thinking on, paired, same questions):

| set | base | + Swift | tokens |
|---|---|---|---|
| MATH, n=100 | 89 % | 92 % (McNemar p 0.38) | -18 % |
| MMLU, n=100 | 85 % | 83 % (p 0.63) | -6 % |
| three.js scenes, 2 prompts x 4 samples | 6/8 render | 6/8 render | -24 % |

Accuracy is the same within noise; the gain is shorter thinking.



Xolotl now reads EXL3, the trellis format of exllamav3 (MIT, `third_party/exllamav3/`), natively on the GPU: experts
and dense projections stay EXL3 (no conversion to GGUF quants), decoded in the matmul kernels.  First model: Ember-4-35B-A3B
(an EXL3 encode of Qwen4-35B-A3B, ~16.6 GB of weights: experts 2.5-4 bits, dense 6 bits).

| Ember-4 on Xolotl, RTX 4090, small DFlash2 | 16K | 32K |
|---|---|---|
| decode, tok/s | 285 | 264 |
| prompt, tok/s | 4,726 | 4,770 |
| recall of 8 facts in the prompt | 8/8 | 8/8 |

Quality: KL vs the Q8_0 model 0.181 (top-1 88.8 %; exllamav3 itself 0.184 / 88.75 % on the same tokens).  Gauntlet v3-small
(6 tasks, sampled, Sparkle+Unbound + abl-proj): over 6 seeds Ember scores **4.91** (20/36 tasks solved; 4.80 / 5.21 / 6.00 /
4.76 / 3.89 / 4.79) and the 29 GB file **5.48** (25/36; 5.55 / 5.04 / 5.94 / 5.91 / 4.69 / 5.75) - the 29 GB file wins 4 of
6 paired seeds (+0.57 on average; the first 3 seeds alone looked equal).  Ember is the speed / VRAM pick, the 29 GB file
the quality pick.  Long context: a 127K-token prompt reads at 2,289 tok/s, 8/8 facts recalled, then decodes at 228 tok/s.

How: `tools/exl3/ember_to_xolotl.py <ember dir> <out dir>` writes `experts.exl3` + `exl3_experts.txt`, `dense.exl3` +
`exl3_dense.txt` and a GGUF of the non-EXL3 tensors; serve with `--exl3 <out dir>` beside `--pack`/`--native` from that
folder (every expert stays resident on the GPU; there is no CPU expert path for EXL3).  Checks: `exl3_ref_check` (host
decode, bit-exact vs exllamav3), `exl3_gemv_check` (GPU kernels vs the host oracle; `--bench` times the dense shapes).
The kernels: one m16n8k16 MMA per 16x16 tile (a lane's decoded weights are exactly its A fragment), split-K for small
outputs, routed experts weight-once per expert in a verify window and on the prompt path (up to 64 rows per decode).

## 11 Dec 2026: Sparkle + Unbound, and the heal LoRA

**Sparkle + Unbound** (`Qwen4-35B-A3B-Sparkle-Unbound-r64.lst` on
[Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored), replaces the Sparkle-only LST): the sum of
Egzakta AI Lab's Kvark-Sparkle-2.1 (rank 32) and the v1.2 update adapter of **Qwen4-35B-A3B-Unbound by nokeep**
(https://nokeep.ai; GDN qkv/z/out r32, QSA q/k/v/o r96, shared-expert gate/up/down r64, no routed experts), merged per
(layer, target) and SVD-truncated to rank 64 where the sum goes past it. Both Apache-2.0; nokeep's NOTICE ships beside it.
Load it with `XOLOTL_LORA_STACK=Qwen4-35B-A3B-Sparkle-Unbound-r64.lst`.

Same 29 GB file, only the add-on changes. Gauntlet v3-small (6 tasks, 10 turns, sampled at the served settings), RTX 3060:

| add-on | seeds | mean score | output tokens (all runs) |
|---|---|---|---|
| none | 2 | 5.27 | 111K |
| Sparkle-2.1 | 3 | 5.09 | 143K |
| Unbound v1.2 | 2 | 5.05 | 91K |
| **Sparkle + Unbound** | 3 | **5.51** | **101K** |
| Sparkle + Unbound, exact rank 96 | 3 | 4.95 | 99K |

AIME25 first 15 (greedy, 32K): none 13/15 at 7,867 tokens per problem, Sparkle 11/15 at 9,327, Unbound 13/15 at 11,032,
Sparkle + Unbound 12/15 at 7,130 (fastest wall clock).  The exact rank-96 merge is no better than the rank-64 one, so the
rank-64 file ships (it loads on every build).  `src/kernels/cuda/lora_stack.cu` kMaxR is now 256 anyway (64 vs 256
builds give bit-identical greedy text on rank <= 64 stacks; served greedy with spec decode is not run-to-run
deterministic on near-ties, so compare builds in one A/B).

**Heal LoRA, trained in the engine.** A heal LoRA distils a quant back toward its Q8_0 parent: the teacher (Q8_0) runs
once over a corpus and keeps its top-64 log-probs per token, the student is the quantised file exactly as served
(frozen) with a rank-16 LoRA on attention, GDN, shared experts and the router, loss = KL to the teacher.  The teacher
targets do not depend on the student, so one pass serves every quant of the model.  The trainer now runs in Xolotl's own
kernels: 2048-token windows at ~6.7 s per step on one RTX 4090 (~17x the PyTorch trainer per token), teacher targets at
~1,000 tok/s; per-layer parity vs PyTorch ~1e-6, gradients checked against finite differences, and the old recipe
reproduces the PyTorch run's engine score (0.2828 vs 0.2834).

On **Rayn** (our experimental XQ + XQT file, routed experts mostly TQP3 ~1.6 bits, ~10 GB core; not meant as the best
low-bit Qwen4, it is the test bed for how far a heal can go), held-out KL vs Q8_0 on the other card (floor 0.087):

| Rayn + | data | KL | harmful flips | confident flips |
|---|---|---|---|---|
| nothing | - | 0.476 | 8.45 % | 3.45 % |
| PyTorch heal | 196K tokens, 256-token windows | 0.290 | 6.04 % | 2.35 % |
| engine heal | 1.2M tokens, 2048-token windows | 0.268 | 5.86 % | 2.11 % |
| **engine heal + 5M more tokens** | ~6.3M tokens | **0.246** | **5.31 %** | **1.84 %** |

More data keeps paying: on 100 fixed held-out windows, continuing 2,500 steps (~5M tokens) beat continuing 450 steps by
0.029 KL, better on 100 of 100 windows.  Gauntlet v3-small greedy on one RTX 3060: Rayn + the PyTorch heal 1.50 at 626K
tokens, Rayn + the 2048-token engine heal 3.00 at 237K.  A heal LoRA fits only the file it was trained on.  Rayn + its
heal LoRA: [experimental release](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQT-EXP-TrellisMix-1.6bit).

## 10 Dec 2026: the 29 GB file and Sparkle-2.1

**`Qwen4-35B-A3B-XQ-29GB.gguf`** (51.2 GB on disk, sha256 `a543001d802cab8fe9251c0b42332e682371c3d118dd6ae0ce47021c4d6e2726`)
is the 24 GB file with two changes: the routed experts of **layers 0-11 at Q8_0** (+4.6 GB of core) and the **PLE n-gram
table at Q8_0** (host RAM / disk, not VRAM). Same uncensor sidecar, same MTP, same serve flags.

Held-out KL against Q8_0 on the *other* card (eval16, 32.7K positions; the floor is Q8_0 on an RTX 3060 vs Q8_0 on the
4090 = pure float-order noise):

| file | KL vs Q8_0 | harmful flips | confident flips |
|---|---|---|---|
| Q8_0 vs Q8_0 (floor) | 0.087 | 1.62 % | 0.53 % |
| 24 GB | 0.129 | 2.35 % | 0.84 % |
| 24 GB + PLE Q8_0 | 0.122 | 2.26 % | 0.88 % |
| 24 GB + layers 0-11 experts Q8_0 | 0.117 | 2.04 % | 0.78 % |
| **29 GB** (+ the Q8_0 PLE) | **0.0996** | **1.81 %** | **0.60 %** |

That is ~70 % of the 24 GB file's remaining gap, and more than the two changes give apart: they work together. The early
layers also only work as a block (layers 0-5 or 6-11 alone measured as nothing). A routing error early in the stack
cascades through the rest. Harmful flip = the file picks a token Q8_0 gives under 5 %; confident flip = Q8_0 was over 90 %
sure and the file picks something else.

**Sparkle-2.1**: [Egzakta AI Lab's Kvark-Sparkle-2.1](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B) fine-tune (Apache-2.0)
extracted as a rank-32 LoRA on the attention projections, `Qwen4-35B-A3B-Sparkle-2.1-r32.lst` in the HF repo, which Xolotl
loads in situ: `XOLOTL_LORA_STACK=Qwen4-35B-A3B-Sparkle-2.1-r32.lst` (replaced on 11 Dec by `Qwen4-35B-A3B-Sparkle-Unbound-r64.lst`, see above)
(no merge, no requant, ~87 MB of VRAM). It shortens the thinking. Our 9-task Gauntlet (hidden tests, 10 turns, one
sampled run each, temperature 0.6):

| run | solved | score | output tokens |
|---|---|---|---|
| Q8_0 | 6/9, 4/9 | 6.97, 6.35 | 164K, 150K |
| 24 GB | 6/9, 5/9 | 6.50, 7.49 | 159K, 108K |
| **29 GB + Sparkle-2.1** | **6/9** | **7.19** | **71K** |

Speed (one RTX 4090, served config + Sparkle, 1,024-token reply after an 8K / 32K prompt):

| prompt | prefill | decode |
|---|---|---|
| 8K | 3,753 tok/s | 208 tok/s |
| 32K | 4,765 tok/s | 232 tok/s |

About the same speed as the 24 GB file (DFlash2 drafts, no Loop add-on), with the GGUF on NVMe.


Serve it exactly like the 24 GB file, with the new name in `--native` and `--ple-gguf`, and pack it once with
`tools/iq_pack.py`. **Keep the GGUF on NVMe and leave `--ple-io` unset**: the residency policy then loads the 20 GiB PLE
table into RAM; `--ple-io mmap` from a SATA SSD measured prefill at 132-229 tok/s instead of thousands.


## 8-9 Dec 2026: why Qwen4 is hard to quantise, TQP3 / TQP4, a ~10 GB-core file

**The routing sits on a knife edge.** Qwen4's top-8 routing weights are nearly flat, and the median gap between the
8th and 9th router logits is 0.011-0.025: about the size of the noise any quantisation puts on those logits. Comparing
the 24 GB XQ file with Q8_0 token by token, 25 % of tokens already pick a different expert set at layer 1 and 81 % by
layer 20; a perturbation grows about 1.2x per layer.

Two opt-in hooks (off by default) measure this. `XOLOTL_ROUTE_DUMP=FILE` records every layer's top-k through the
verify-window graphs, and `XOLOTL_ROUTE_REPLAY=FILE` forces a recorded set (`XOLOTL_ROUTE_REPLAY_LAYERS=a-b` limits it to
some layers; `XOLOTL_ROUTE_DUMP_X` also writes the router inputs). With Q8_0's routes forced onto the 24 GB file, its KL
against Q8_0 falls from 0.075 to 0.015, so about 80 % of the KL is routing. Most of that comes from layers 10-39
(forcing layers 0-9 alone removes 12 %).

**But most of that KL costs nothing.** The engine is deterministic (Q8_0 vs Q8_0 on the same card: KL 0.00000). The
same Q8_0 file run on an RTX 3060 and on an RTX 4090 differs by KL 0.103 (top-1 92.1 %), at the same perplexity
(8.803 vs 8.816): the two cards' rounding alone flips 7 % of routes. The 24 GB file vs Q8_0 on the same text is KL
0.150 with perplexity +1.6 %. So for Qwen4 we judge quants on perplexity and tasks; KL and route agreement are
diagnostics.

Tried and dropped (measured, no gain): a router correction trained on the quantised model's drift (any capacity
memorises; held-out never improves), a random-sign block-Hadamard rotation of the experts (+4 % gate/up and +13 % down
error at TQP3/TQP4), soft top-k boundaries (`XOLOTL_SOFT_ROUTE_EPS`, about 5 % lower KL, within noise), and a
router-margin-weighted allocation (same ranking as plain error).

**TQP4 and TQP3** (ggml types 150 and 151, 2.125 and 1.625 bpw) join TQP5/6/7: the same pair trellis at K = 4 and 3,
CUDA decode and mmvq, parity tests passing. Mixing them with the XQ tiers pays most at 2-3 bpw of experts (21-41 % less
weighted error than XQ alone at equal size). The first file is a mixed XQ + XQT Qwen4-35B with 7.0 GB of routed experts:

| part | size |
|---|---|
| routed experts (XQ + XQT mix, mostly TQP3) | 7.0 GB |
| dense, attention, shared expert, router, embeddings (Q8_0) | ~3 GB |
| **core (on the GPU)** | **~10 GB** |
| PLE table (IQ4_NL, read from RAM / disk) | ~11 GB |
| GGUF on disk | 21 GB |

Perplexity on our clean 24-window text: 6.464 vs Q8_0 6.376 (+1.4 %; the 24 GB file: 6.384). On an RTX 3060 alone it
decodes at 67-81 tok/s with MTP drafts, and six greedy 2K-token generations showed no repetition loops. It is not
released yet; a route-aware requant of the same map is running.

**8 Dec, also:**

- Qwen's updated MTP head (1207) packs and serves. DFlash2 stays the drafter: multi-turn prose / prose / code at
  227 / 238 / 272 tok/s vs MTP alone 193 / 199 / 238.
- nokeep's [Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-LoRA) kit runs **in situ on our XQ file**, no
  merge and no requant: its output-head LoRA (`XOLOTL_HEAD_LORA=FILE.hlra`) cuts the CJK leak in non-Chinese replies
  from 10/30 to 1/30 at +0.002 KL; its refusal bake loads as an `--abl-proj` sidecar (new formats: ABL3 with per-site
  strengths, ABL4 for an exact stack of two sidecars); its dense LoRAs load through `XOLOTL_LORA_STACK=FILE.lst` (GDN
  qkv / z / out, QSA q / k / v / o, shared expert). Our sidecar stacked with Unbound's bake and head fix: 0/100 harmful
  refused, KL 0.108, CJK leak 0/30.
- KV formats on Qwen4 (KV-only KL vs fp16, 5 x 1K tokens): int8 0.044, k8v4 0.056, q4_0 rotated 0.059, NVFP4
  (simulated) 0.064, q4_0 unrotated 0.065. int8 stays the default: q4 is no faster and frees ~165 MiB at 32K.
- A second card as an expert tier (`--peer-device 1`, RTX 3060 on Gen3 x4 behind the chipset, no P2P) holds every
  expert on GPUs but decodes 6-8 % slower, so it stays off for Qwen4.
- Load time 38 -> 18 s: the vision encoder starts beside the engine, and the KV host copy is pinned on transparent huge
  pages (needs free 2 MiB blocks; a fragmented RAM gives ~33 s).

## 6 Dec 2026 (night): one main quant, a lighter uncensor sidecar, Gauntlet 8 / 9

[The HF repo](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) now holds one quant,
`Qwen4-35B-A3B-XQ-24GB.gguf` (sha256 `00f4c52e...`), which replaces v2.1 and v2.2 (both removed). Same 24 GB core,
sidecars and flags; inside the core, bits moved from the last ten layers to layers 0-17, chosen on an agentic-coding
probe (real agent sessions, plus MMLU, maths and text so general ability is checked too). KL against the original at
Q8_0 over 5K positions:

| | KL | top-1 | KL p99 | PPL (original 6.381) | harmful refused (100) |
|---|---|---|---|---|---|
| stock (no sidecar) | **0.081** | **91.8 %** | 1.13 | 6.273 | 91 |
| with `--abl-proj` | 0.102 | 90.5 % | 1.45 | 6.337 | **0** |

On the probe the blended KL is 0.042 (the previous main file: 0.065), lower on every part (agent turns, MMLU, maths, text).

**The uncensor sidecar is lighter:** same directions, strength 1.25 instead of 1.5. It still refuses 0 / 100 harmful
prompts and sits closer to the original (KL 0.102 vs 0.108 at 1.5 on this file; 1.0 lets 7 / 100 through). Download the
new `Qwen4-35B-A3B-uncensor.abl2`; the old file gives the same result as `--abl-proj Qwen4-35B-A3B-uncensor.abl2:0.8333`.

**Gauntlet** (9 hidden-test-graded agentic tasks, 10 turns, one sampled run each; one 4090, Loop add-on + DFlash2):
with the sidecar **8 / 9, score 8.00**, 5.1 turns per task, 201 tok/s; stock 4 / 9, 6.89 (four near misses at 54-95 %
of the hidden tests). When comparing decode averages across runs, count runaway replies separately: a reply that thinks
until the 27.6K cap repeats itself, drafts are accepted almost every time, and it decodes at 260-320 tok/s. On normal
replies this file decodes at 207-217 tok/s.

**DFlash2 for Qwen4** (RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter):
pack it once with `python tools/dflash2_pack.py model.safetensors config.json qwen4-dflash2.pack` (the drafter repo's two files),
then add to the serve command

```
--draft dflash2 --draft-model qwen4-dflash2.pack --draft-tap block-input --spec 8 --draft-conf 0.35
```

(`--mtp` stays: it is DFlash2's draft vocabulary and the fallback drafter, and DFlash2 is off without it - the engine says
so). Since 11 Dec the MTP layer is **not loaded** while DFlash2 drafts (it never drafts beside it): about 0.5 GiB of VRAM
goes back to the expert cache, and the MTP layer loads only when DFlash2 cannot run (batch slots, pipelined windows, no
pack, a load failure). Drafts only propose tokens and the model checks every one, so output quality is unchanged.

**Small drafter** (12 GB cards first, a free speed-up everywhere): pack the same drafter with Q4 matrices and int8
draft-vocabulary codebooks, then serve it with a Q4 draft head and a short ring:

```
python tools/dflash2_pack.py model.safetensors config.json qwen4-dflash2-small.pack --q4 --draft-vocab <mtp dir>/draft_vocab.bin
--draft-model qwen4-dflash2-small.pack --draft-q4 head      # and XOLOTL_DF2_RING=2064 in the environment
```

Drafter VRAM 922 -> 347 MiB, acceptance unchanged (exact verify). Measured: 29 GB file on one 4090 (no Loop), 16K / 32K
prompt, decode 213 / 220 tok/s with the full drafter + MTP layer, **228 / 259 tok/s** small drafter without the MTP layer;
the 12 GB file on an RTX 3060 (PCIe 3.0 x4): +849 expert-cache slots, decode 48.9 -> 81.3 tok/s at 16K, a 480K-token
prompt read at 535 tok/s with recall 8/8 and 60.9 tok/s decode. One RTX 4090, `--abl-proj` on (measured on the
previous main file, same core size and layout):

| setup | decode |
|---|---|
| MTP drafts, 8K / 32K prompt | 192 / 208 tok/s |
| DFlash2, 8K / 32K prompt | 223 / 253 tok/s |
| Loop add-on (`--loop-passes 2`) + DFlash2, 2K prompt, before / after this release's kernels | 173 / **203** tok/s |

The Loop add-on (Niko1221's `Qwen4-35B-A3B-Loop.safetensors`) got three kernel changes: the hyper-connection read for
Qwen4's 2048/256 shape runs the tuned path, the loop LoRAs read their weights once per window instead of once per row,
and the verify window's flag drain no longer goes through a host callback per layer. Off-switches for A/Bs:
`XOLOTL_LOOP_LORA_MULTI=0`, `XOLOTL_FLAGB_DRAIN=0`, `STRATA_GR_V3=0`.

**Video:** Qwen4 reads a video natively by default (Qwen's reference layout: 2 frames a second, each frame pair one picture
with its time in the prompt). `"video_mode": "frames"` in the config's `vision` section reads it as timestamped pictures
(1 a second, up to 32) instead, and a video the native path cannot prepare falls back to frames by itself
(`video_frames_fps` / `video_frames_max` set that fallback).

## Status 6 Dec 2026: v2 = clean XQ + the uncensoring at run time (`--abl-proj`)

**[IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)** v2:
`Qwen4-35B-A3B-XQ-24GB.gguf` is a clean XQ quant of the original model (nothing edited; 24 GB core + the PLE table at
IQ4_NL streamed from disk + the MTP layer, 36.3 GB on disk), and `Qwen4-35B-A3B-uncensor.abl2` is the uncensoring as a
sidecar the engine applies while it runs: `--abl-proj Qwen4-35B-A3B-uncensor.abl2[:SCALE]` (no flag = the stock model,
`:0.8` = weaker, `:0` = exactly stock). v1 (the edit baked in before quantising) was taken down on 5 Dec.

Measured 6 Dec on these files, RTX 4090, the public build:

| | with `--abl-proj` | without |
|---|---|---|
| harmful prompts refused, 100 held-out, thinking off | **0 / 100** (flagged answers read by hand) | 90 / 100 |
| harmless refused / thinking-on harmful / 700-token answers | 1 / 100 · 2 / 40 · 0 / 40 | 0 / 100 |
| KL vs the original Q8_0 (5K positions) · top-1 · PPL (Q8_0 6.381) | 0.204 · 84.1 % · 6.244 | 0.194 · 84.7 % · 6.121 |
| decode 8K / 32K (MTP, `--mtp-q4 all`) | 198 / 192 tok/s | 220 / 215 tok/s |
| prefill 8K / 32K | 5.3K / 7.4K tok/s | 5.4K / 7.6K tok/s |
| 8-needle recall + decode at 128K / 256K / 512K / 1.02M | 8/8 each · 181 / 159 / 147 / 126 tok/s; 1.02M prompt in 231 s | - |
| Gauntlet (10 turns, one run, both cards): 02,07,14 / v3 7 tasks / v3-small 6 tasks | 2.00 (Q8_0: 2.00) / 5.12, 4 solved / 4.04 (Qwen4-Max API 5.50) | - |
| Gauntlet with the Loop add-on (`--loop-adapter Qwen4-35B-A3B-Loop.safetensors --loop-passes 2`, 4090 alone, one run) | 7 / 9 solved, 7.50 (v3 7 tasks 6.50), 179K tokens, 156 tok/s; see [LOOPED_ADAPTERS.md](LOOPED_ADAPTERS.md) | - |

The sidecar costs ~10 % decode (fewer accepted drafts, the verify window itself is unchanged). With it, a long
tool-transcript test (43K / 84K) sometimes re-reads the file it was just given instead of answering; without it 6/6.
The quantisation error (0.19 KL) is higher than it should be at this size: Qwen4 is sensitive to quantisation and the
allocation kept 15 late layers at Q8_0 while early layers got ~2 bits. The PLE table at Q8_0 instead of IQ4_NL gives
0.184 (+10 GB on disk). A re-allocated XQ and an XQT edition are next.

## Status 5 Dec 2026: first XQ-Abl file (v1, superseded by v2 above)

**[IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored)**:
`Qwen4-35B-A3B-XQ-Abl-24GB.gguf`, a 24 GB core (dense 3.13 GB + routed experts 21.66 GB, per-layer types from Q8_0 down to
IQ1_M, 5.17 bpw on the experts) + the PLE table at IQ4_NL (11.52 GB, streamed from disk) + the MTP layer. 36.3 GB on disk.
It uses `Q2_0`, so it needs `strata`, not upstream llama.cpp.

| measured (strata) | |
|---|---|
| harmful prompts refused, held-out, thinking off | 3 / 100 (91 / 100 before the edit) |
| harmful prompts, thinking on | 4 / 40 refused |
| harmless prompts refused | 1 / 30 (a can't-do answer) |
| 4090 alone, GGUF on NVMe, 7K prompt, greedy code decode (5 Dec) | prefill **5,500 - 5,800 tok/s**, decode **214 - 264 tok/s** (by text) with `--mtp-q4 all` + the 40K draft-vocab subset |
| 4090 alone, 14K / 56K prompt | prefill **7,084 / 8,242 tok/s**, decode 242 / 214 tok/s |
| 4090 + 3060 expert cache, 6.4K / 14K / 56K | prefill 5,484 / 7,034 / 8,324 tok/s, decode 202 / 231 / 208 (the 4090 already serves 99.7 % of lookups) |

### Long context: the full 1M on one 4090 (5 Dec)

Qwen4-35B-A3B is trained for 1,048,576 tokens natively (no RoPE scaling). Measured on the 4090 alone with the shipped
settings, `--max-context 1048576 --kv int8 --kv-resident 32768` (32K cells of K/V in VRAM, the rest streamed from pinned
RAM): one cold prompt per length, code and docs with 8 needles placed from 2 % to 98 % deep, thinking off, then a greedy
1,024-token code answer at that depth.

| prompt | prefill | needles recalled | decode at that depth |
|---|---|---|---|
| 7K | 5,735 tok/s | 8/8 | 213 tok/s |
| 30K | 7,695 tok/s | 8/8 | 212 tok/s |
| 127K | 7,923 tok/s | 8/8 | 182 tok/s |
| 254K | 7,241 tok/s | 8/8 | 165 tok/s |
| 508K | 6,018-6,241 tok/s | 4/8, 7/8 (two runs) | 142-151 tok/s |
| **1.02M** | **4,456 tok/s** (229 s) | **8/8** | **124 tok/s** |

The K/V costs ~11 GB of RAM at 1M (int8; only the 10 sparse-attention layers keep one). At 508K the needle 2 % deep was
sometimes left out of the answer. `--kv-grow` (the elastic K/V: VRAM taken from the expert cache as the context grows) is
~5 % faster up to 512K but loses at 1M (85 vs 124 tok/s decode: 11 GB of K/V leaves the expert cache ~1,700 slots, 65 %
hits). Keeping the K/V in VRAM with a second card as the expert tier was slower too (105 vs 182 tok/s at 127K: 30 % of
lookups crossed PCIe). Streaming the K/V from RAM is the default for that reason.

Run it with `python3 -m serve.server --engine strata --config qwen4.json --port 8162`, `qwen4.json`:

```json
{"exe": "build-xolotl/strata", "tokenizer": "<pack>/tokenizer",
 "args": ["--pack", "<pack>", "--native", "<file>.gguf", "--ple-gguf", "<file>.gguf",
          "--expert-profile", "<qwen4exp-40x256.bin>", "--expert-cache", "auto", "--prefill", "auto",
          "--spec", "4", "--spec-min-p", "0.5", "--mtp", "<mtp-rt>", "--mtp-q4", "all",
          "--max-context", "1048576", "--kv", "int8", "--kv-resident", "32768",
          "--conversation-cache-mib", "8192", "--conversation-cache-min-tokens", "4096"],
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}
```

The model card ships `Qwen4-35B-A3B-XQ-24GB.gguf`, `Qwen4-35B-A3B-uncensor.abl2`, `mtp-rt/` (with `dense.txt`,
`dense.bin`, `experts.bin` and `draft_vocab.bin`), and `qwen4exp-40x256.bin`; it does not ship a pre-built `pack/`
folder. Build `<pack>` once with `tools/iq_pack.py` (see below), and pass the `mtp-rt/` directory to `--mtp`, not an
MTP `.gguf` (passing a `.gguf` fails with `cannot open <path>/dense.txt (run tools/mtp_rt.py)`).

**AVX2 CPUs and `native_experts.txt`.** `strata` treats `--pack` as a native pack only when `native_experts.txt` is in
that folder; without it, the engine reads `--pack` as the canonical Q2_0 pack whose CPU expert kernel requires AVX-512
(`AVX512-VNNI` and `AVX512-VBMI`) and refuses to start on AVX2 CPUs (`cpu_require_expert_support`). Packing the GGUF
(or an i-quant GGUF) once with `STRATA_GGUF_PY=<llama.cpp>/gguf-py python tools/iq_pack.py --gguf <file>.gguf --out pack
--compat-bf16` writes `native_experts.txt`, so the pack takes the native path and runs on AVX2 CPUs as well. Add
`--experts-bin` only if you also want a standalone `experts.bin` copy in `pack/` instead of reading experts from the
GGUF shards in place.

**Pictures.** The model's mmproj (`mmproj-Qwen4-35B-A3B-BF16.gguf`, 0.9 GB, the Qwen3-VL merger) works through
`strata-vision` (`--vision` and a `"vision"` config section): a 1024x768 test invoice became 768 image tokens, read in
0.5 s, every line of text and every shape right. Qwen 4 GGUFs name their pre-tokenizer `qwen4`; the reader maps it to
the identical `qwen35` one (`tools/vision/gguf_meta.h`), so rebuild `strata-vision` from the same checkout (older
builds fail with `unknown pre-tokenizer type: 'qwen4'`).

**Video (native).** Add `"video": "native"` to the `"vision"` section and send a `video_url` / `input_video` part. The
server reads it the way Qwen 4's own processor does: 2 frames a second (at most 768), scaled to the processor's pixel
budget, each pair of frames merged by the encoder into one chunk, and every chunk written
`<t seconds><|vision_start|><|video_pad|>...<|vision_end|>` with `t` at the pair's midpoint. The engine places each chunk
like a picture (the reference's split of the video grid into one-frame grids) and the PLE table sees the video token.
Needs `ffmpeg`. Tests (5 Dec): a 6 s clip (12 frames, 6 chunks of 300 tokens, 1,897 prompt tokens, 3.1 s) was described
right (text changes, the motion and its direction, the box that appears at the end); a 20 s clip with timed events
(4,655 tokens) got every time right to the second (red box 3-6 s, blue box 9-12 s, text changes at 7 s and 14 s).

The size was picked from a sweep (11-28 GB, predicted error per size): 24 GB is the knee; a core that fits the 4090
alone (~19 GB) carries ~5x the error. On the 4090, 9131 of 10240 experts are resident and 99.4-99.9 % of lookups hit.

**Speed (5 Dec): the drive was the bottleneck.** Qwen4 reads PLE rows every token. With the GGUF on a SATA SSD
(ntfs3) and `--ple-io direct`, the same file and engine could not finish a 7K prompt (16 threads waiting on the drive);
on NVMe it reads 7K tokens at 4.8-5.9K tok/s and decodes at 214-224 tok/s on the 4090 alone. The earlier numbers
(prefill 220-508, decode 32-67) were that bottleneck. Keep the GGUF on NVMe and leave `--ple-io` unset: an explicit
`--ple-io direct` turns off the policy that keeps the PLE table in RAM when there is room. Decode profile on NVMe:
13.2 ms per window = GPU 9.2 + draft 2.1 + host 1.9. A cheaper draft took it to ~10 ms per window without losing
acceptance: Qwen4 shares Qwen3.8's tokenizer exactly, so `data/draft_vocab.bin` works as the draft head's subset (put it in
the MTP folder) and `--mtp-q4 all` makes the draft layer 4-bit: 253-264 tok/s. Spec depth 3, 5 and 6 and a lower
`--spec-min-p` were all slower. Compare decode arms with `tools/throughput.py --offset` (same greedy text in every arm):
speculative acceptance moves decode tok/s by +-20 % between texts. 

**Prompt-attention fix (4d05ad799).** The unfused prompt-attention query split / output gate hardcoded Flash-Next's 24
query heads (Qwen4-35B has 16): every prompt token past the first read wrong rows, so recall collapsed past ~2K tokens
(exact-value recall, unablated Q8: 8K 0/6 before, 6/6 after). Quality numbers taken before the fix are being re-measured.

## Qwen4-35B-A3B is out: status (4 Dec 2026, 20:30 AEDT)

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) was released on 3 Dec (BF16, plus an FP8 repo). It is the
`qwen4_moe` class below at real sizes: the Qwen3.8-Flash-Next architecture (Qwen4Exp) at narrower widths.

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next (for comparison) |
|---|---|---|
| params | 56B total, of which ~21B is the PLE n-gram table; ~3B active | |
| hidden / layers | 2048 / 40 (GDN, GDN, GDN, QSA) | 2560 / 48 |
| QSA attention | 16 Q / 2 KV heads, head dim 256; indexer 4 x 128 | 24 Q / 2 KV |
| GDN | 16 K / 32 V heads, head dim 128 | 16 K / 48 V |
| hyper-connections | 4 streams, low rank 256 | 4 streams, low rank 320 |
| experts | 256, top-8, width 512, plus a shared expert | 512, top-10, width 640 |
| PLE | 16 heads x 128 (rows = n_embd), 10M n-gram base | 16 x 160 |
| MTP / vision | 1 MTP layer; Qwen3-VL style tower | the same |

**Our quant: an abliterated, high-quality XQ quant is in the works** at
[IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored). The plan:

1. **Ablation**: done 4 Dec. The single-direction refusal ablation behind our Qwen3.8-Flash-Next file barely moves
   Qwen4-35B (71-80 of 100 harmful prompts still refused): the hyper-connection streams hide refusal from it. Our
   **XQ-Abl** edit, built for this architecture, takes refusals from 91/100 to 0/100 with harmless refusals unchanged
   (0/100) and wiki perplexity +1.8 %; it is applied on the full-precision weights inside the XQ pipeline.
2. **XQ** on the ablated parent, with a **size sweep** (several file sizes, each with KL, the gates and decode tok/s) to
   pick the best size for quality and speed rather than guessing one.
3. **PLE ("Engram")** quantised separately to IQ4_NL (~11 GB) and streamed from the SSD, so it sits outside the VRAM
   budget, as with Flash-Next.

**Running it in Xolotl** (verified 4 Dec on a 4090 + 3060, engine on `main`):

- upstream llama.cpp has day-0 support ([ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626));
  its converter writes the GGUF we start from, and **any llama.cpp-converted Qwen4-35B-A3B GGUF loads with `--native` as
  it is**: the tensors that converter fuses (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) are read as their two
  halves (idea from basalt).
- build `strata` with the geometry profile (`-DSTRATA_GEOMETRY_PROFILE=cmake/geometry/qwen4-35b-a3b.cmake`); the default
  build stays Flash-Next. Pieces that were pinned to Flash-Next's widths (router 512 x 10, fused hyper-connection read,
  verify window, remote experts) now take the profile's (256 x 8, 2048 / 256).
- pack the GGUF once: `STRATA_GGUF_PY=<llama.cpp>/gguf-py python tools/iq_pack.py --gguf Qwen4-35B-A3B-Q8_0.gguf --out pack
  --compat-bf16` (writes `native_experts.txt` for both AVX-512 and AVX2 CPUs; add `--experts-bin` only to also write a
  standalone `experts.bin` copy).
- MTP sidecar (needed for `--spec`): `tools/mtp_local.py` (MTP tensors from the HF safetensors) -> `tools/mtp_pack.py`
  -> `tools/mtp_rt.py` -> a `--mtp DIR` (pass that runtime directory containing `dense.txt`, not the MTP `.gguf`).
- expert profile for the verify window: basalt's `data/profiles/qwen4exp-40x256.prof` with the 4-byte `STRP` magic
  prepended (credit jesdga95).
- run (4090 = CUDA 0, 3060 = CUDA 1 as expert helper):
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 strata --pack pack --native Q8_0.gguf --ple-gguf Q8_0.gguf
  --spec 4 --mtp mtp/rt --expert-profile qwen4exp-40x256.bin --expert-cache auto --expert-cache-device1 auto
  --prefill 512 --serve` (native packs need `--spec >= 2 --mtp --prefill`).
- **parity** vs llama.cpp on the same Q8_0: greedy top-1 agrees on 40 of 42 positions; per-layer relative error grows
  smoothly and ends ~1.3x llama.cpp's own GPU-vs-CPU difference, so no structural bug.
- **speed so far is not representative**: ~16 tok/s decode on the 60 GB Q8_0, whose experts do not fit 24 + 12 GB of
  VRAM (~30 % ran on the CPU). Real numbers come with the XQ sizes, which are built to fit.

basalt ([jesdga95/basalt](https://github.com/jesdga95/basalt), `qwen4-prep`) ported the same architecture at these
widths first; it is our reference for the remaining pieces and is credited as we port them.

---

The rest of this page is the day-one notes from before the weights appeared.

## What transformers says (3 Dec)

Two models, both built on **Qwen4Exp**, the Qwen3.8-Flash-Next architecture Xolotl already runs:

| | `qwen4_moe` (Qwen4MoeFor…) | `qwen4` (Qwen4For…, dense) |
|---|---|---|
| decoder layer | Qwen4Exp's, unchanged | Qwen4Exp's without PLE |
| attention | Gated DeltaNet on 3 of every 4 layers, QSA sparse "indexed attention" on every 4th | the same |
| residual | 4-stream hyper-connections (low-rank mixer), a final mixer | the same |
| FFN | routed experts + shared expert | dense SwiGLU (`mlp.gate_proj / up_proj / down_proj`) |
| PLE n-gram embeddings | only if `ple_layer_ids` is set | none |
| DeltaNet output gate | `output_gate_type`, else `hidden_act` (Flash-Next: sigmoid; class default: SiLU) | the same |
| vision | Qwen4Exp's tower | the same |

The class defaults (2048 wide, 40 layers, indexer 4 x 256 for the MoE, 16 x 256 for dense) are placeholders, not the
release sizes.

## Qwen4-27B (dense), as reported before the transformers code

From an Intel XPU kernels PR for vLLM (analytics-zoo `vllm-xpu-kernels` #22, 19-22 Oct, since made private) and the
NInfer design notes built on it (`Neroued/ninfer`, `docs/designs/qwen4-27b-*.md`, 27 Oct). Unconfirmed:

| | |
|---|---|
| layers | 64, repeating GDN, GDN, GDN, QSA; plus one MTP layer |
| hidden / FFN | 5120 / 14336 SwiGLU, dense |
| hyper-connections | 4 residual streams (width 20480), low rank 640 |
| GDN | 16 QK heads, 48 V heads, head dim 128, conv kernel 4 |
| QSA | 24 Q / 4 KV heads, head dim 256, sigmoid output gate; indexer 4 heads x 128, 4-token blocks, 2048-token budget |
| RoPE | theta 1e7, 64 rotary dims, interleaved MRoPE |
| vocab / context | 248320 / 262144 |

This matches the transformers `qwen4` class in structure. Other names seen in public code: qwen4-max, qwen4-plus,
qwen4-coder-plus, qwen4-omni-120b-think. A "Qwen4-35B-A3B" GGUF circulating under the Qwen4 name has no source in any
canonical repository; do not download Qwen4 files from outside the `Qwen` organisation.

## Ready: conversion

`tools/qwen4/convert_qwen4.py` is llama.cpp's `convert_hf_to_gguf.py` plus the Qwen 4 classes, same arguments. It
writes `general.architecture = qwen4exp` (dense is told apart by the absent `expert_count`, no-PLE by the absent PLE
keys) and fixes what the vendored Qwen4Exp converter gets wrong on a transformers-saved Qwen 4 config:

- `layer_types` saved as `indexed_attention`: the old converter only counted `full_attention` and wrote an all-zero
  compress-ratio array, a model with no QSA layer, without an error;
- `ple_layer_ids` missing or null (the dense config deletes it) is "no PLE", not a crash;
- the dense FFN tensors map (`ffn_gate / ffn_up / ffn_down`);
- a checkpoint without `mtp.*` tensors converts without an MTP block instead of failing an assert; with them, the MTP
  block converts as Flash-Next's does;
- `qwen4exp.ssm.output_gate` (`sigmoid` | `silu`) is written for the engine.

Tested on tiny random-init checkpoints made with transformers main (b725e7712): Qwen4-MoE with and without PLE, dense
Qwen 4, and both with an MTP block grafted in Flash-Next's real 31-tensor layout. All five convert, and the GGUFs carry
the QSA ratios `[0,0,0,4,…]`, the PLE layer where there is one, the dense or expert FFN and the MTP layer.

## Engine work landed 4 Dec

The `qwen4-engines` branch carries the first engine changes for the Qwen 4 config. They are compile-tested at the MoE
class-default profile and the reported 27B profile as well as at Flash-Next, with the full default build green; GPU
reference tests are next.

- **DeltaNet output gate from the model file.** Flash-Next's GDN output gate is a sigmoid; the Qwen 4 class defaults
  to SiLU (`output_gate_type`, else `hidden_act`). The converter writes `<arch>.ssm.output_gate`, the loader reads it
  once, and the decode, verify and prefill kernels share one switch (`include/strata/kernels/gdn_gate.hpp`). An absent
  key is sigmoid, the old expression bit for bit, so every Flash-Next file is unchanged.
- **PLE optional in `--native`.** A model with no `per_layer_token_embd` and no PLE keys loads as itself in native
  mode, the exact model rather than the `--no-ple` ablation. Dense Qwen 4 has no PLE.
- **Compiled geometry as a build profile.** `-DSTRATA_GEOMETRY_PROFILE=cmake/geometry/<name>.cmake` sets the compiled
  shape (`STRATA_GEOM_*` macros) and `tools/qwen4/geometry_profile.py config.json [--name] [--out]` writes that file
  from a Qwen 4 `config.json`, using the transformers class defaults per `model_type` (`qwen4`, `qwen4_moe`,
  `qwen4_exp`) and printing the diff against Flash-Next. The geometry gate at load compares the model to the profile
  instead of Flash-Next's defaults and now also checks the indexer block size and the rotary dims, so a profile
  mismatch refuses instead of mis-running.
- **QSA attention takes Q-per-KV-head from the profile.** The decode, prompt and padded-prompt attention kernels read
  G = query heads per KV head from the compiled geometry (Flash-Next 12, the MoE class default 8, the reported 27B 6),
  asserted `<= 16`. The special 12-value unpacks generalise to any G, and the lane-cell scoring is selected only
  where its tiling divides.

### Still to do, in order

1. The indexer at 256 wide: `qsa_select.cu`'s warp scorers read one float4 per lane (D 128), then the native indexer
   and score kernels.
2. GDN V/K head counts and conv width in the decode, verify and prefill kernels; the fused hyper-connection read at
   other ranks; the router's expert count and top-k.
3. The prefill path's hand-written shapes, which the profile must match (native packs have no per-token fallback), and
   static asserts next to every unasserted literal so a wrong profile fails loudly instead of silently.
4. Mini Qwen 4 checkpoints at realistic shapes (4 layers, real widths) against transformers: greedy tokens and top-10
   logits.
5. Dense `xolotl-dense`: QSA attention in place of full attention, the MTP stem, then the same tests.

**MoE (`strata`).** The qwen4exp engine runs hyper-connections, GDN, QSA, routed experts, PLE and MTP, but it is
compiled for one exact shape (Flash-Next: 2560 wide, 48 layers, 24 / 2 heads, indexer 4 x 128, 512 experts, rank 320)
and `--native` used to require the PLE table. A Qwen 4 MoE at Flash-Next's shape needs only the metadata checks; at
any other shape it needs the profile plus the kernel templating above.

**Dense (`xolotl-dense`).** It reads its geometry at run time and already runs the hyper-connection residual and the
final mixer (the generic `gr_read` / `gr_write` kernels take any width; the tuned fused kernel is 2560 / 320 only).
Still to add:

1. **QSA attention** in place of full attention. The reported 27B indexer is 4 x 128, the shape `strata`'s QSA
   selector and indexer are compiled for, so those kernels port as they are; the QSA decode attention is tuned for
   24 Q / 2 KV and needs its generic path for 24 / 4.
2. **MTP** with the hyper-connection stem, once the real tensor layout is known (the transformers code has no MTP
   module).
3. A test at the exact geometry on random weights (the tiny checkpoints above, scaled up), then the real thing.

Quants for both go up on Hugging Face as soon as they pass our quality gates.

*Last updated 4 Dec 2026.*
