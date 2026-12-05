# Looped (recurrent-depth) adapters on Xolotl: Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash (Dec 2026)

A loop adapter leaves the base model frozen and wraps a middle stretch of layers in a small trained loop: the reused
layers run `T` times, each pass carrying its own attention/DeltaNet state and its own small LoRA delta, with a tiny
gated entry and mixer between passes. `T=1` is the stock model. The point is a better token budget, not more weights:
the adapters below are 35-70 M parameters on 125 B and 552 B bases, and the release notes report fewer thinking tokens
at equal or better accuracy on hard coding problems.

Xolotl loads both released Dec-2026 adapters at run time, no requant, on the engines that already serve our GGUFs:

| adapter | base (ours) | engine | flag |
|---|---|---|---|
| [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (MIT) | Qwen3.8-Flash-Next (our Swift-1.5 XQ 45 GB) | `strata` | `--loop-adapter ckpt_final.safetensors --loop-passes 2` |
| [sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) (jasontitus `dsv41-loop-eval`) | DeepSeek-V4.1-Flash-1017 (our XQ V4) | `ds41_generate` | `--loop-adapter dsv41-loop-r5a300.gguf --loop-passes 2` |
| `Qwen4-35B-A3B-Loop.safetensors` from Niko1221's [Strata](https://github.com/Niko1221/Strata) Qwen4-35B-A3B pack (Apache-2.0) | Qwen4-35B-A3B (our clean XQ 24 GB) | `strata` / `xolotl` | `--loop-adapter Qwen4-35B-A3B-Loop.safetensors --loop-passes 2` |

Both engines take the same three flags:

- `--loop-adapter FILE` - the adapter (QFN: the release's `.safetensors` plus its sibling `ckpt_final.json`; DS4.1: a
  GGUF from `tools/v41/loop/dsv41_loop_to_gguf.py`).
- `--loop-passes N` - `T` passes through the core (QFN default 2, supports 2..8; DS4.1 default 2).
- `--loop-cd-omega W` - LoopCD-Hidden after the last pass ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)):
  `m + W(m - ref)`, rescaled to `m`'s rms. `0` (default) is off.

Nothing changes without the flag. The zeroed adapter is the engines' bit-exactness gate for each port (below).

## Qwen3.8-Flash-Next (`strata --loop-adapter`)

The adapter: core layers 16-31, gated-workspace entry (rank 128) and mixer, per-pass conditioning, LoRA rank 16
(alpha 32, scale 2) on the attention routing + output and the MoE router, coda LoRA on 8 layers. Trained for up to 4
passes (`num_passes: 4` in `ckpt_final.json`, `max_passes: 8`), LoopCD default `0.0`.

Our scoreboard references (the author's own paired eval on stock FP8, 64K): LCB v6 175 problems stock 77.71 % ->
loop T2 85.71 % (+8.0 pt) at -33.5 % tokens; GPQA-Diamond flat; AIME25 29/30 -> 28/30; HumanEval+ think +0.6 pt.
The adapter was trained on stock FP8, so its quality has to be measured on our Swift-1.5 XQ 45 GB file, not assumed.

**Port.** The fork's `loop_adapter.{hpp,cu}` (alesha-pro `feat/looped-qwen4exp`, MIT) and the single-GPU wiring from
`a264c20` were applied on the layer-schedule machinery `xolotl-dense --looped` already uses for the 27B, then the
rejects were hand-ported: verify.cpp (DeltaNet `gi = stp.gdn_slot` and QSA `qi = stp.qsa_slot`, the per-pass GDN side
projections, the GDN output LoRA; `capture_commit` uses per-step slots), prefill.cpp (the loop schedule, the MMQ sort's
`seq_start[sidx]`), generate.cpp (the load block before `--split-skip-if-fits`, i.e. after the geometry), and
conversation_state.cpp (the checkpoint carve widened by `loop_extra_*`, or prompt-cache checkpoints fail). Prefill uses
the per-layer path when looping (the layer-major walk is not looped). Multi-GPU and the fork's cyclic layer split are
not ported; QFN runs on one card.

**Gate 0 (zeroed adapter).** A copy with every entry/mixer gate and every LoRA B zeroed, run at T=2, must match stock:
logit drift <= 0.59 against stock's own spec4-vs-spec2 drift of 0.75, and every token flip on a near tie
(margin 0.003-0.12). Bitwise equality is impossible by design: a LoRA layer runs its projections in line instead of
the fused GDN paths, and the core boundary turns the fused residual+norm off. Tools: `~/.quetza-data/loop-adapters/`
(`zero-adapter.py`, `strip-lora.py`, `cmp-ids.py`, `cmp-topk.py`).

**Results on our QFN45 (Swift-1.5 XQ, abliterated), AIME 2025, 30 problems, greedy, 32 K cap:**

| arm | correct | mean tokens | wall |
|---|---|---|---|
| stock | 27/30 | 12,342 | 37.5 min |
| WSP b07 (our think-less edit) | 27/30 | 10,090 | 29.7 min |
| loop T2 | **23/30** | 10,534 | 43.7 min |
| loop T2 + WSP (first 12) | 10/12 | 2,209 | 3.6 min |

Loop T2 decode 76 tok/s against stock's 94-107. On the author's paired eval the loop *gains* on coding and loses one
AIME problem; on our fine-tune it loses four AIME problems while still cutting tokens. That is consistent with an
adapter trained on the stock model's reasoning traces: our abliterated fine-tune has drifted.

LiveCodeBench v6, the author's 33 medium+hard list, same grader (code run in a `python:3.12-slim` container with no
network), greedy, 32 K cap:

and on ours (XQ 45 GB, 2.6 bits/weight on the experts) at 32 K greedy:

| arm | all 33 | hard 13 | mean tokens | LeetCode | AtCoder | cap hits | wall |
|---|---|---|---|---|---|---|---|
| stock | **23/33 (69.7 %)** | 7/13 | 19,833 | 9/9 | 14/24 | 0 | 64 min |
| loop T2 | 22/33 (66.7 %) | **8/13** | **16,599 (-16 %)** | 7/9 | **15/24** | 0 | 82 min (+29 %) |

LeetCode was 9/9 for every arm, so the AtCoder problems separate them; ours sits between their 1.75-bit (19/33) and
full-precision (25/33) stock, as a 2.6-bit pack should. The pattern is the AIME one repeated: the loop trades easy
problems for hard ones and tokens. Head to head on the same 33: the loop gains arc193_b, arc194_b, arc194_e and
abc397_g (three of them on the hard 13) and loses 3674, 3751, arc193_a, arc192_e, abc396_g. All five losses are
well-formed wrong answers, not degenerate output. On r13 the loop swaps arc192_e and arc193_a out for abc397_g,
arc194_b and arc194_e: 8/13 against 7/13.

## DeepSeek-V4.1-Flash R5-A (`ds41_generate --loop-adapter`)

The adapter: core layers 24-35 (12 of 40), a 4-stream HyperConnection entry (rank 128), per-pass LoRA rank 16 on eight
sites (attention q/kv/out projections, the grouped output projection, shared-expert w1/w3/w2), a coda LoRA on layers
36-39, and optional LoopCD. 35 M parameters, ~135 MB FP32.

Author's LCB v6 (33 medium+hard, 32 K): stock full precision 25/33 (8/13 on the 13 hardest) -> loop T2 28/33 (11/13),
mean tokens 16,979 -> 12,436. Their low-bit rescue is a different pairing: the 250-step checkpoint with LoopCD 0.3,
which takes a 1.75-bit Mac pack from 19/33 to 25/33 (parity with stock full precision). LoopCD on the 300-step
checkpoint measured *worse* than plain T2 on FP (27/33, 9/13).

**Design (from the vLLM plugin and `math_ops.py`).** Layers 0-23 run once and produce the 4-stream anchor (after layer
23) plus layer 24's attention pre-mix. Pass 0 is stock core 24-35. Every later pass re-enters the core through the
entry (`x = a + tanh(gs)(rms_match(rms_norm(s), a) - a) + gm([rms_norm(s); rms_norm(a)] @ A @ B)` per hc stream, fp32),
with layer 24 always reading the anchor's pre-mix; core LoRA applies on passes >= 1 only, and state is isolated per
pass: each pass gets its own 128-token sliding-window ring for layers 24-35, and the index-source layers recompute
their top-k. After the last pass: optional LoopCD, then coda 36-39 (LoRA iff T > 1) and the frozen head.

**Port.** `tools/v41/engine/ds41_generate.cpp` + the tier code: the loop flag is off by default; with it on, prompts
go to the chunk path (`--prompt-batch 0`, `--prefill-chunk 512`), DFly2 stays off (it reads core-layer rings the loop
keeps per pass), and batch slots / layer split are refused. DSpark works with the loop since 4 Dec (below). Selection of the weights, the entry, the rings and the indexer
state were already in the engine's per-layer schedule; the port wires the order in `ds41_layer_walk` and teaches the
expert tier where the core loops back (`Ds41MoeTier::set_next_layer`). That last one was the Gate 0 bug: the tier's
next-layer prestage assumed `l+1`, so a pass boundary prestaged the wrong layer's experts.

**Gate 0 (zeroed adapter).** With a zeroed adapter at T=2 the prompt logits are stock's bit for bit (md5
`571377ee…`, all 40 layers' `fn` and routed dumps identical under `STRATA_LAYER_DUMP`) and 89/96 decode tokens are
identical with `--no-vram-lru` (the rest is CPU-vs-PCIe expert placement; stock only repeats because its history is
fixed). Tools: `~/.quetza-data/loop-adapters/zero-ds41-gguf.py`.

**Speed on the served config (4090 + 3060 expert tier, q6 dense, 256-token prompt, 96 generated):**

| arm | decode | prompt |
|---|---|---|
| stock | 24.6 tok/s | 39.8 tok/s |
| loop T2 | 18.2 tok/s | 34 tok/s |
| loop T2 + CD 0.3 | 18.3 tok/s | 34 tok/s |

The extra pass costs 30 % more layer-passes per token; the adapters' claim is that it pays back in fewer thinking
tokens, which is what the LCB run measures.

**LiveCodeBench v6, the 13 hardest of the authors' 33 (their `r13` list), greedy, 32K cap, served config (4090 +
3060 expert tier, q6 dense; stock keeps DSpark, the loop turns it off).** Partial (4 Dec 05:00): the loop arm has run
the first 9 of the 13; the last 4 and the fast-mode arms are queued.

| arm | first 9 | all 13 | mean tokens, first 9 | 32K cap hits | decode at long thinking |
|---|---|---|---|---|---|
| stock | 4/9 | 5/13 | 25,709 | 4 of 13 (1 in the first 9) | ~40 tok/s (DSpark) |
| loop T2 @300 | **6/9** | (running) | 21,430 | 0 of 9 | ~19.5 tok/s |

Head to head on the first 9: the loop gains 3770 and arc192_e (a stock cap hit) and loses none. On the problems both
solve it thinks far less: 3701 25.4K -> 12.2K tokens, abc397_f 26.1K -> 10.2K, arc194_b 24.9K -> 18.2K. Read against
the authors' table (stock 1.75-bit 4/13 -> loop 7/13; FP 8/13 -> 11/13), our 2.6-bit pack sits between their two
stocks and gains the same way. Wall time per problem roughly doubled in this run, because the loop had DSpark off.
Problem 10 (arc194_e) went the other way: the loop hit the 32K cap where stock solved it, so the first 10 are 6/10 vs
5/10. The rest of the set reruns with DSpark on (next section).

**DSpark with the loop (4 Dec).** DSpark's verify pass and the serve short-turn pass (2-16 new tokens) walked the
layers with a plain loop, so with an adapter their tokens skipped the extra core pass. Both now go through
`ds41_layer_walk`. Rejected drafts need no extra rewind: the core layers (24-35) write only window rings, slotted by
position with 16 spare rows (RAW = SWA + 16), and the loop's per-pass rings have the same shape.

- Exactness (256-token prompt, greedy, exact routing, 512 tokens): loop + DSpark matches loop without it to token 59;
  stock DSpark against stock greedy flips at token 6. Both are batched-verify near-ties, so the loop is no worse.
- Acceptance: 3.56 tokens per verify pass looped vs 3.60 stock (depth 4, greedy). The drafter, trained on stock
  hiddens, drafts the looped model just as well.
- Short turns: the shipped loop serve fed 2-16-token turns without the second pass. The same 251-token prompt through
  the batch path vs the short-turn passes: KL 0.048 (max logit gap 8.2) before the fix, 0.0013 after (batch vs pass
  rounding). Long one-shot prompts (the LCB runs above) were never affected.

## Qwen4-35B-A3B (`xolotl --loop-adapter`, 6 Dec)

The Qwen4 add-on is a different layout from the Flash-Next release (`strata_dual_coda_loop_v1`): a dual-stream mixer
(rank 56), one LoRA per block on the token-mixer and MoE outputs (56 of them), core layers `[12, 28)` run `T` times, and
a coda from layer 12 with LoopCD-Hidden (`cd_omega` 0.648) switched on after `</think>`. The engine reads it from the
same `--loop-adapter` flag (merged 6 Dec). Gate 0: the zeroed file runs the core twice with no deltas; `T=2` with the
real file is identical to its reference for 260 tokens.

Our Gauntlet on the clean 24 GB XQ + the `--abl-proj` uncensoring sidecar, 9 tasks (v3 + v3-small), 10 turns, one run
each, RTX 4090:

| | solved | score (9 tasks) | v3, 7 tasks | v3-small, 6 tasks | tokens | decode |
|---|---|---|---|---|---|---|
| no adapter (both cards) | 4 / 9 | 6.03 | 5.12 | 4.04 | 276K | 262 tok/s |
| `--loop-adapter`, `T=2` (4090 alone) | **7 / 9** | **7.50** | **6.50** | 4.50 | **179K** | 156 tok/s |

One run per row, so treat the gap as a lead, not a settled number; the token count drops by a third and tasks 01, 09
and 14 go from unsolved to solved. Decode is slower (the core runs twice). The upstream pack's own 36-prompt test found
quality about the same and answers about a third slower on a Mac.

## Verdict

Both adapters work, are native to their engines and are honest ports: Gate 0 reproduces the stock model on both, and
the zeroed-adapter runs are the strongest evidence the loop machinery (per-pass state, ring snapshots, the tier's
prestage) is wired correctly.

As a quality win, neither is a default on our files.

- **QFN on our Swift-1.5 XQ:** AIME 27/30 -> 23/30; LiveCodeBench 23/33 -> 22/33 (r13 7/13 -> 8/13) with 16 % fewer
  tokens and 29 % more wall. The loop's gains and losses are concentrated on the hardest problems, which is the
  authors' story, but here they do not net out positive. The adapter was trained on stock Qwen3.8-Flash-Next's
  reasoning traces; our file is a Swift-1.5 fine-tune (a different thinking distribution), and the token cut fits
  the accuracy loss.
- **DS4.1 on our XQ pack:** the plain T2 adapter (300-step) is a real gain on hard coding so far (6/9 vs 4/9 on the first 9 of the hard set, far
  fewer tokens, no losses), at about twice the wall time per problem. Still opt-in until the full set and the fast-mode
  arms are in. Their own table shows
  LoopCD helping only the low-bit Mac pairing (250-step) and hurting at full precision (300-step), so CD is not a
  default either.

Keep both flags opt-in. What they are good for today: exploring depth as a quality lever per problem family, and the
zero-shot depth switch on the base models they were trained on (the authors' numbers are reproducible on stock
weights). A loop trained against *our* Swift parent (loopedqwen's `train_loop.py`, needs the BF16 master and a
rented GPU) is the only path to the claimed gain on our file.

## Credits

Niko1221 for the Qwen4-35B-A3B Loop add-on in the Strata Qwen4 pack; Alexey Fateev ([@superalesha](https://huggingface.co/alesha-pro)) for the Looped-Qwen3.8-Flash-Next adapter, the Xolotl
fork and the scoreboard; Jason Titus ([jasontitus](https://github.com/jasontitus), sliderforthewin) for
`loopedqwen`, `dsv41-loop-eval` and the Looped-DeepSeek-V4.1-Flash adapter; Niko1221 for Strata; Apple for
LoopCD-Hidden ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)); Qwen (Alibaba) for Qwen3.8-Flash-Next and
DeepSeek for DeepSeek-V4.1-Flash.
