# DeepSeek-V4.1-Flash

Runs with the same command as any model: `xolotl serve PACK`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/deepseek41.md).

## Pack

The 1214 pack on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Xolotl) is `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`
(about 260 GB), with the DSpark drafter and vision. [Unsloth's 1214 GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) convert from the first shard with
the others beside it. For UD-IQ1_M, keep all five shards, including the metadata-only first shard and the Engram table
in the last. The GGUF has the DSpark settings but no drafter weights. To include drafting and vision:

```sh
python3 tools/convert/convert.py --gguf UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf \
    --dspark DeepSeek-V4.1-Flash-1214 --mmproj mmproj-BF16.gguf --out DeepSeek-V4.1-Flash-1214-UD-IQ1_M.xolotl
```

Use Unsloth's projector and the [matching DeepSeek release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
for the drafter. The directory needs only `config.json`, `model.safetensors.index.json`, `tokenizer.json`,
`tokenizer_config.json` and the shards containing `mtp.*` (44 to 46 of 48). Omit `--dspark` for plain decode or
`--mmproj` for text only. A standalone drafter GGUF also works with [`--dspark`](../model-file/deepseek.md#deepseek-pack).

1017 packs on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Xolotl), built from Unsloth's GGUFs:
`DeepSeek-V4.1-Flash-1017-UD-IQ1_M` (about 260 GB) and `-UD-IQ2_XXS` (about 285 GB, closer to BF16, slower when experts spill to disk). Its layout and the DSpark section: [model file](../model-file/deepseek.md#deepseek-pack).

Unsloth's `-UD-Q2_K_XL` (about 343 GB, MXFP4 and IQ3_S down experts, a Q5_K Engram table) has no published pack; it converts
from the GGUF and is the closest to BF16 ([precision](../precision/deepseek41.md#against-the-bf16-reference)):

```sh
python3 tools/convert/convert.py --gguf DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf --dspark DRAFTER.gguf \
    --out DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.xolotl
```

An NVFP4 pack, `DeepSeek-V4.1-Flash-1017-NVFP4` (about 428 GB, made from NVIDIA's NVFP4 checkpoint), loads too: NVFP4
routed experts, the FP8 projections as Q8_0, the MXFP4 Engram table (a UD set's Engram may be IQ4_NL, Q5_K, Q6_K, MXFP4 or
MXFP8). It is meant for
machines whose RAM holds most of its experts (about 320 GB or more); with less, most experts are read from the SSD and decode
is slow (2.8 tok/s with 172.8 GiB of experts on the SSD, 121 GiB of RAM, 400 W + 180 W).

A native pack is built from DeepSeek's release itself (`deepseek-ai/DeepSeek-V4.1-Flash-1214` or `-1017`, about 476 GiB):
MXFP4 routed experts bit for bit, the FP8 projections as MXFP8 with their own codes and scales, the FP8 Engram table, the
BF16 embedding and head, and the release's drafter and vision tower ([how](../model-file/deepseek.md#deepseek-native-pack)):

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards --out DeepSeek-V4.1-Flash-1214.xolotl
```

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs quantize each routed expert individually between 1.50 and 4.00 bpw while keeping a Q8_0 trunk, Q6_K output head, Q5_K Engram table (read from disk), Q8_0 DSpark drafter and vision projector. Published on [Hugging Face](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Xolotl) ([precision](../precision/deepseek41.md#where-each-stage-rounds)):

| Pack | Routed experts avg bpw | Disk | Loaded (RAM + VRAM) | System RAM |
|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.xolotl` | 1.75 | 254.1 GiB | 121.0 GiB | 128 to 192 GB |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.xolotl` | 2.14 | 278.7 GiB | 145.6 GiB | 192 GB |

Run on one GPU, two GPUs in `split` mode (matched pairs), or two or more GPUs in `peer` mode (asymmetric pairs or 3+ cards):

```sh
bin/xolotl serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.xolotl
bin/xolotl serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.xolotl --gpu 0,1 --gpu-mode split
bin/xolotl serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.xolotl --gpu 0,1 --gpu-mode peer
```

## Memory

- **Start:** experts are dealt out in routing order and loaded once per start, the same way on one card and two. A peer card
  ([cards](#cards)) holds experts nowhere else has. When RAM cannot take the rest, the main
  card holds the most routed ones too (homes, sized to stay through a prompt at the full context); then RAM, most routed first; the
  rest are read from the pack by the CPU. When RAM takes them all, the main card's slots copy the RAM tier's head instead. Either way
  the main card fills the rest of its memory with copies, down to what a short prompt needs. The start line
  `expert homes of 384 per layer: ...` gives the split.
- **RAM:** the checkpoint blocks (`--prompt-cache` + 1 per slot, about 3 MB each) are allocated page-locked at start, with a
  spare VRAM buffer of the same size, before the RAM tier is sized. The prompt path's host buffers are allocated at
  start, before the RAM tier: the pinned ring of file
  reads (only when experts may stay in the file, at most 240 experts), the staging of a short read, a peer card's prompt
  rows, and a chunk's Engram reads. A picture's decoded pixels and patch rows are ordinary memory that grows while a request's pictures are read and
  is freed after them (the largest picture takes a few hundred MiB); with `--vision dynamic` nothing is held for pictures at rest, so the RAM tier,
  the homes and the copies are planned exactly as with `--vision off`. The tier then leaves `--ram-reserve-mib` free beside the driver's tracking of its
  pinned pages (`RAM floor X GiB of N GiB free`). In a split each card's tier reads the free RAM less what the tiers
  before it planned, so the two share one machine's RAM: the second sizes itself against what is left, and what still
  falls short goes to the file. N places short puts N experts of every layer in the file, with a warning naming
  the RAM to free.
- **Engram table:** read by row from the pack by default (`--ple-io direct`), so it takes no RAM of its own; `--ple-io ram`
  reserves its RAM before the expert tier is sized, then stages the table sequentially into 2 MiB-aligned anonymous memory
  (hugetlb / transparent huge pages via `MADV_HUGEPAGE`, reading unbuffered where supported) and locks it in RAM once the
  experts load, falling back to a read-only file mapping if anonymous allocation fails.
- **Slots follow routing:** every look-up adds to an expert's score, and scores fade to a half every 8 decode windows. An expert the main card lacks takes the slot of
  the lowest score when its own is 1.25 times that, or 1.5 times when it still has to cross the link for it. `XOLOTL_KEEP_WINDOWS=N` changes the 8, 0 goes back to counts
  halved every 256 tokens; `XOLOTL_KEEP_MARGIN` changes the 1.25. With experts in the file, the second card keeps the ones it started with.
- **Copies a layer ahead:** while a layer's experts run, the next layer's router runs on this layer's input. Of the experts it picks that no card holds, the best two go
  over the link early (107 MiB of the main card, taken from what is free above the reserve; without that room it is off). About 85 % of them are used. With Xolotl Direct
  the best one that only the file holds is read a layer ahead too. A wrong guess costs link time and changes nothing. `XOLOTL_AHEAD=0` turns it off, 1 to 3 is the number of copies.
- **Experts in the file:** with experts left in the file, the RAM tier is also a cache of it. A decode step that routes to a file
  expert reads it whole into the place of the layer's pinned expert used longest ago, around the OS file cache, while the CPU
  computes the experts already in RAM; the CPU then computes the ones read. A pinned expert the CPU keeps computing takes a VRAM
  slot. `TIER final: N experts read into the RAM tier` counts the reads at exit. On Windows with `--resident-budget-gib` the file is
  read through the OS file cache instead, which takes RAM beside the budget.
- **Context:** `--max-context` from 1,024 up to the pack's 1,048,576, default 8,192. Caches grow with position (a short chat maps
  a few MiB, a 1M context about 0.97 GiB) into the memory the tier leaves free. A value past the maximum, or whose caches need more
  than half the free memory, is refused; a quarter or more gives a warning.
- **VRAM:** the tier is sized once, at the start, and its size does not change while serving: a prompt borrows slots inside that
  total and gives the same number back. `--expert-cache` is a count per all layers (divided by the layer count): honoured exactly,
  or the start is refused with one line (what fits, the free VRAM, the reserve); `auto` takes what fits. `--vram-reserve-mib` or
  `POST /v1/vram` sets what stays free and plans the size again once, from the free memory then. The caches, prompts and images
  take the tier's copies first (homes stay) and halve their chunks to fit above the reserve.
  `--vision dynamic` has no card memory at rest: a request's pictures borrow the encoder's weights and work buffers from the tier's copies
  beside the homes (all the copies when those do not hold them), and the tier takes them back and refills them when the pictures are read.
  Windows and WSL2 do not refuse memory the card does not have but move it to the host, so the engine makes the room there before it
  loads the encoder, from as few copies as it takes.
  The homes keep 1.5 GiB free beside them when the pack carries a projector, with vision on or off, so the plan is the same either way.
  Packs with a `Q6_K` output head allocate an optional 2-bit verify-head proxy (`q6k_vhead`, about 197 MiB at `5120 x 129280`) only **after** the expert tier attaches and only on a card where every layer's experts are already GPU-resident with spare headroom above the reserve floor, remaining KV growth reserve, and kernel-module reserve (shared in place by DSpark on the head card, or packed on card 0 in `split` mode when card 0 also meets the headroom gate). Tight or partially GPU-resident cards pay 0 bytes and lose 0 expert slots, staying on full exact `native_mmvq`.
- **Cache precision:** `--kv fp8` (default) stores the caches as the model's reference rounds them, 920 bytes per position;
  `--kv fp16` keeps the unrounded values, 3,200 bytes per position (a 1M context about 3.2 GiB). [precision](../precision/deepseek41.md#where-each-stage-rounds)
- **Refused flags:** `--rope-*`, `--yarn-*` (YaRN is part of the model).

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)); `"gpu": "0,1", "gpu-mode": "peer"`, or `"gpu":
"all"`. The model runs `peer` on up to five cards (the main card and four peers) and `split` on two; `tensor` is refused with the
modes it runs.

- **Peer:** each card after the main one holds the second-card experts of one contiguous block of layers, the blocks sized to each
  card's free memory (or by `gpu-share`) so that every layer keeps the same number of peer slots. A peer that would hold nothing is
  refused. The peer computes its experts in every decode window and its share of each prompt chunk. An sm_89 peer is taken in a
  `-DPEER_ADA=ON` build, and an sm_86 or sm_80 peer in a `-DPEER_AMPERE=ON` build ([older peer card](../configuration/gpus.md#an-older-peer-card)). Best for strongly asymmetric pairs (such as a large main card with a smaller/slower peer) or
  three to five cards.
- **Split:** a two-card layer split: the first card runs embeddings, vision, and layers `0..cut-1`, the second runs layers `cut..39`
  with the output head and sampling; each card runs its own expert tier over one shared CPU expert pool, and the DSpark drafter is
  placed dynamically on whichever card balances memory better (streaming target features asynchronously across the cut). The cut is
  chosen automatically from live free VRAM on cache-owning layer boundaries. Best for two symmetric smaller cards (such as two 16 GB
  cards), where splitting dense weights and KV caches raises per-layer VRAM residency on both cards; on strongly asymmetric pairs,
  `peer` stays faster because the slower card paces its layers.
- **Quality:** against one card a peer differs at CPU-against-GPU expert rounding (KLD 0.01 on the reference's own picks, BF16 KLD gate
  0.2805 against 0.2794); the same text with the tier frozen.
- **STQ (`v8`) packs:** supported on single GPU, two-GPU `split`, and multi-GPU `peer` (including `-DPEER_ADA=ON` for sm_89 and `-DPEER_AMPERE=ON` for sm_86 / sm_80 peer cards). When host RAM holds the remaining experts with zero file spill, peer slots pack to each expert's exact 256-byte-aligned blob size; prompts >= 64 tokens split peer-homed and rate-balanced RAM experts across the cards in parallel (`StqPeerPrefill`), falling back to single-card staging if peer VRAM is tight.

## Long prompts

- Chunks are 16,384 tokens, halved down to 256 to fit memory. An EXL3 pack on one card, alone or with a peer in a slow slot, reads a longer prompt in chunks of up to 24,576 tokens.
- Two things read long prompts faster and move the answers slightly more than running the same thing twice does. Both are on by default, and each can be turned off:
  - The wider chunks: every chunk brings nearly all the experts over the link again, so fewer chunks are faster. The large experts add their rows straight to the output instead of keeping them,
    so a chunk needs 0.5 GiB more than 16,384 tokens do, not 3. Off: `XOLOTL_PROMPT_CHUNK=16384`.
  - The Engram layer's keys and values come from one cuBLAS BF16 product, its input rounded to BF16. Off: `XOLOTL_ENGRAM_CUBLAS=0`.

  A 34K prompt that ends in text that is hard to predict, its last 900 tokens, `--route-prior` as good as off. KL and same top token are the means over the pairs with the three runs that had both off:

  | | KL | Same top token | Loss on the text |
  | --- | ---: | ---: | ---: |
  | both off, run against run | 0.0105 | 94.5 % | 2.601 |
  | wider chunks (two runs) | 0.0129 | 94.5 % | 2.602 |
  | BF16 product (two runs) | 0.0134 | 93.6 % | 2.595 |
  | both on, the default (one run) | 0.0130 | 93.4 % | 2.602 |
- A read of more than 2,048 tokens gives back the copies the main card holds beside the short-prompt workspaces; from 4,096 tokens,
  a main card without homes gives back all its slots. Afterwards the same number of slots reopens, empty, and refills from routing
  order; if the card can no longer hold them, that is an error, not a smaller tier.
- With a peer card, each layer of a chunk splits its experts: the card holding that layer computes its own and a share of the
  RAM ones, read over its own PCIe link, while the main card computes the rest; the share is priced from each card's link and SM
  clock. Each peer card's prompt buffers come out of its own memory before its slots are sized.
- When the peer card's link is under half as fast as the main card's, that split is not used: the peer's experts of the next layer are copied to
  640 MiB of pinned RAM while the layer before runs, and the main card computes them.
- Pictures are read in the same chunks as the text around them.
- Under `--gpu A,B --gpu-mode split`, prompts of at least 128 tokens automatically open temporary split-mode `PeerShare` helpers
  borrowing the idle partner GPU (`2048`-row / 3-buf, falling back to `1024`-row / 2-buf or off when free VRAM is tight) and close
  them at prompt end so decode retains full VRAM. No extra flag is required. Prefill gains scale with host DRAM and PCIe
  bandwidth: largest on multi-channel workstations (quad- or octa-channel DDR5 with dual x16 PCIe links and ample VRAM headroom),
  and smaller on dual-channel desktop systems or x8+x8 split topologies where host RAM or shared PCIe root bandwidth caps
  concurrent expert streaming.
- Short prompts and chunk tails under 48 tokens run through batched decode windows beside the hot VRAM expert tier without
  lending it (`lends=0`), avoiding tier eviction and refill overhead on short multi-turn or agentic follow-ups.
- `--no-prompt-skip` runs every row through every layer. Without it, rows further than 2,668 positions from the read's end stop
  at layer 20 (the math is the same; rounding differs; [precision](../precision/deepseek41.md#prompt-skip)).
- A next turn that starts with the held tokens (or the checkpoint) reads only the new tail. `pp=N/Mc` in the `done` line shows how many
  tokens were kept.

## Tool calls

With tools offered, the server discards a DSML call block whose first parameter has no enclosing invocation.
Text after the block remains visible. An unrecognized opening marker can still arrive as text. Never execute
tool syntax extracted from prose. Use the API's structured calls and validate the tool name and arguments.

Use `tool_choice: "required"` only on turns that must call a tool. With automatic choice, prose remains valid.
Setting `strict: true` enables the tools grammar when it is off. It adds no second grammar when already on.
`--force-call-on-reopen` applies to block-based thinking dialects and has no effect here.

## Drafting

On when the pack has the DSpark drafter. One block pass drafts up to 5 tokens and states each one's chance of acceptance. Under
unseeded stochastic sampling (`temperature > 0`, `top_k <= 64`), the drafter draws drafts stochastically from its own proposal
distribution and verifies them with lossless rejection sampling against the target logits, raising acceptance on sampled prose
and conversation without changing the output distribution; seeded and greedy runs use deterministic argmax drafting. Each
window takes the drafts that pay: of the windows of 1 to 6 rows, the one with the most expected tokens per millisecond, from those
chances (calibrated by how often drafts of that chance were accepted) and the round times this machine measured for each window
size (`include/xolotl/spec/draft_policy.hpp`). The block drafts at most one token more than the last window used, and at least 2.
`--spec N` caps the window (default 6: the last accepted token plus the whole block; at most 8). `--spec 0` turns it off. Each
drafter stage keeps its 32 most routed experts (`--draft-experts`, default 32; 64, 96, 128 or 0 for all), ranked by
`data/profiles/deepseek41-dspark-3x128.prof`, the same file for a pack with fewer routed experts of its own. The start line:

```
xolotl deepseek41: drafter on GPU 0: 2.41 GiB, 32 of 128 experts per stage, windows of at most 6 tokens (--spec 0: off)
```

### What it costs

Measured on the UD-IQ1_M pack, 400 W + 180 W, 121 GiB of RAM, `--pool-workers 8`:

- `XOLOTL_DRAFTER=<file.gguf>` replaces the pack's drafter. A file may hold fewer than 128 experts a stage, a number for each stage: that choice stands and
  `--draft-experts` has no effect. Its experts are MXFP4 (`blk.N.ffn_{gate,up,down}_exps.weight`) or EXL3 blobs (`blk.N.ffn_squeezed_exps`, I8
  [blob bytes, experts], with `dflash.squeezed_half_bits` = 2 K), which run on the main model's EXL3 kernels. Written by `tools/draft_train/export.py`.
- `XOLOTL_PROMPT_RECORD=<dir>` writes what a drafter is trained on for every prompt chunk read: tokens, the drafter's input features, the last state and each
  layer's experts (about 48 KB a token). It holds the text of the prompts, so keep the folder private.
- The drafter takes 2.41 GiB of the main card with 32 experts per stage, 7.47 GiB with all 128 (which leaves 28 to 29 experts per
  layer in the file). A block takes 1.4 ms. On `Q6_K`-head packs, the drafter reuses the main model's ~197 MiB `q6k_vhead` proxy in place when on the head card (0 extra VRAM), or packs its own ~197 MiB proxy copy after expert-tier attachment when placed off the head card in `split` mode and that card has full expert residency plus spare headroom (0 bytes and 0 displaced slots on tight cards).
- Greedy, 800 tokens, cold, tok/s (tokens per window):

| | Code | Conversation | Prose |
|---|---|---|---|
| Plain | 62.2 | 64.7 | 65.2 |
| `--spec 3`, 32 experts | 82.6 (2.64) | 78.1 (2.26) | 69.6 (1.96) |
| `--spec 3`, all 128 | 56.4 (2.69) | | 51.8 (1.89) |

- Long conversation (125 to 141K tokens, thinking and tools, temperature 1, turns after the first): plain 62.15 tok/s, `--spec 3` with
  32 experts 63.15.
- **Where it pays:** code and structured output. On long prose at temperature 1 it is about even.

## Parallel slots

Slots share one decode stream through the shared batch driver ([batching](../architecture/batching.md)), as on every model: a round
runs the busy slots' windows as one batch of 8 rows a slot up to 64 (sized for `--max-running` at start), each slot's window at most 8. The attention's projections (window latent,
query path, grouped output) run once over every row, each slot's ring, compressor, indexer and sparse attention on its own
conversation; the routed experts of the batch are one lookup, each distinct expert computed once over the rows that routed to it.
The lossy routing flags route a batch's rows as they route a solo window. Each slot drafts as a single stream does, from the
drafter's window rows of its own conversation, and a calibrated window cost model (`measured_rounds` + `routed_experts`) prices
each draft row by its acceptance chance against the round's measured cost, pruning low-value drafts down to one row per slot while
keeping high-confidence drafts in one unsplit batch window. The slots share one drafter.

One request runs at a time unless `--max-running N` asks for up to 64 slots, on one card or two alike. A slot costs nothing idle: its
rings, compressor state, logits and drafter rows are one region of the card's KV pool, mapped with its first position, and its
compressed caches come from the same pool as the conversation grows; the expert tier is sized beside one conversation of the whole
context, as with one slot. A slot's prompt reads in 4,096-token chunks of the canonical grid with the other slots' windows between
them ([continuous batching](../architecture/continuous.md#experts-in-ram)). With experts in RAM a batch's rows reach other experts
than one slot's window, so a request's tokens are not the same alone and batched.

## Xolotl Focus: shorter thinking

Our 1214 pack thinks longer than DeepSeek's API does: 1.32 to 1.43 times the tokens on the same 40 maths problems, over four runs. Routing shortcuts, the ablation sidecar and the effort level were each
switched off and are not the cause, which leaves the quantisation. Focus is a small file that shortens the thinking again while the model runs. Nothing is trained and no weight changes.

```sh
XOLOTL_STEER=focus/ds41-1214-focus-v2.str xolotl-ada serve MODEL.xolotl ...
```

`XOLOTL_STEER=FILE[:SCALE]` (off by default) adds one vector per steered layer to the layer's attention output. **It changes the answers.** `SCALE` multiplies it (1 when left out). All files are in
[the model's repo](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored/tree/main/focus). They are made for 1214 and refused by a model of another shape.

- **Focus v2 (`focus/ds41-1214-focus-v2.str`, 160 KB, 27 Dec 2026, recommended):** eight layers (18 to 32, every second one). Adds the end-of-thinking direction (`+0.4`) while pushing down a second direction (`-0.4`, orthogonalised against the end-of-thinking direction) captured from 1214's own post-answer sanity loops across 18 long maths traces.
- **Focus v1 (`focus/ds41-1214-focus-{medium,strong}.str`, 120 KB, 25 Dec 2026):** six layers (20 to 30, every second one), end-of-thinking direction only (the model's mean state over the last 48 thinking tokens minus the rest of the thinking). Kept in the repo for compatibility.

RTX 4090 + RTX 3060, `--route-prior 0.7`, ablation on. Gauntlet v3-small is six agent tasks at temperature 1, the mean of three runs; AIME 2025 is greedy at effort high.

| | Off | v1 Medium (0.28) | v1 Strong (0.45) | **v2** | DeepSeek's API |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 maths problems, tokens against the API | 1.37 | 1.11 | 0.98 | not run | 1 |
| 40 maths problems, right | 39.5 (mean of 4 runs) | 40 | 39 | not run | 40 |
| Gauntlet v3-small, score | 4.83 | 4.73 | 4.83 | **5.42** | 4.50 (one run) |
| Gauntlet v3-small, tokens | 84.9K | 50.1K | 37.0K | **28.0K** | 62.5K |
| Gauntlet v3-small, time (25 Dec / 27 Dec split) | 1,251 s / — | 729 s / — | 554 s / 767 s | — / **593 s** | |
| AIME 2025, problems 1 to 15, right | 15 | 14 | 13 | not run | 15 |
| the same, tokens a problem | 3,032 | 2,606 | 5,114 | not run | 2,952 |
| AIME 2025, problems 16 to 30, right | 13 | 15 | 15 | not run | 15 |
| the same, tokens a problem | 11,435 | 7,578 | 6,086 | not run | 7,144 |

On Gauntlet v3-small, Focus v2 scored `5.39`, `4.88` and `6.00` (a 6/6 run, 0 truncations), averaging 28.0K tokens (a third of Off and 24 % below v1 Strong). On the exact same engine build and RAM split (27 Dec), v1 Strong ran once at score `4.50`, `36.6K` tokens and `767 s` against v2's `593 s` mean (23 % faster wall time). On 60 unseen maths problems (greedy, effort high), v2 used `0.838x` the tokens of a plain end-of-thinking push on the same 8 layers (`58/60` vs `57/60` right), `0.870x` a self-explained multi-habit edit (`58` vs `58`) and `0.815x` a random-moments control (`58` vs `56`). AIME 2025 has not been run on v2 yet.

For v1: over all 30 AIME problems Off got 28 right, Medium 29, Strong 28 and the API 30, one run each, which is too close to tell from chance. Tokens a problem over all 30: 7,233, 5,092, 5,600 and 5,048. Single problems that ran to about 50,000 tokens move these averages: two with Off, one with Strong. Problems 16 to 30 with Off ran with 24 GiB of RAM kept free, the other AIME runs without that. Pictures and tool calls work with it (one check each).

**Per request:** `"focus"` in the request body sets the strength for that answer: `false` or `0` is off, `1` is the file as it is (with v1 Strong, `0.62` is medium). A request without
it gets the `SCALE` the server was started with, so `XOLOTL_STEER=focus/ds41-1214-focus-v2.str:0` loads the file and leaves it off until a request asks for it. A chat keeps its cache when the
strength changes: the older turns stay as they were read.

```json
{"messages": [...], "focus": 1}
```

To make a file for another checkpoint: `tools/focus/capture.py` reads finished answers through an engine started with `XOLOTL_STATE_MEANS=FILE:OPEN,CLOSE` (the token ids of `<think>` and `</think>`: 128821 and
128822), and `tools/focus/fit.py` writes the file. 200 answers from DeepSeek's API (455,287 thinking tokens) took a few minutes. The direction, the last thinking tokens minus the rest, is Concept's method
([weight-space programming](../../../../docs/WSP.md)), used here on the running model's states where Concept writes it into the weights.

## Lossy flags

Off by default. `--route-prior` and `--route-tail-skip` change output, and each is named in one start warning. What they do on
every MoE model: [quality](../precision/quality.md#lossy-routing-flags); what they cost and gain here:
[precision](../precision/deepseek41.md#lossy-routing-flags). Without them, output still depends on which experts are resident, so a
different RAM tier size can change the text ([precision](../precision/deepseek41.md#experts-and-placement)).

`XOLOTL_PROMPT_PRIOR=LAMBDA` (off by default, named in a warning at the first prompt) is the same idea for reading, for packs whose last experts stay on the drive: a prompt's rows
choose as if every expert on a card or in RAM had LAMBDA more, so fewer are read from the drive. `XOLOTL_PROMPT_PRIOR_CARDS=N` (1 to 8, default 1) gives the experts on a card N times
the lean of those in RAM, so fewer cross the link as well. **It changes the answers**, and gains little: RTX 4090 + RTX 3060, 94 of 384 experts a layer only on the drive, one chat:

| `XOLOTL_PROMPT_PRIOR` | From the drive, 7 messages | First message, 9.7K tokens | Six next messages, 0.5K to 3.2K tokens |
| ---: | ---: | ---: | ---: |
| off | 99 GiB | 7.8 s | 23.6 s |
| 0.2 | 38 GiB | 7.2 s | 21.2 s |
| 0.5 | 20 GiB | 7.0 s | 20.3 s |
| 0.3, cards 2 | 21 GiB | 6.7 s | 18.8 s |
| 0.3, cards 3 | 14 GiB | 6.1 s | 17.1 s |

What it does to the output, against the same run without it: six texts (code, prose, two agent sessions, a mix, a long file; 1.5K to 8.1K tokens), the last 900 tokens or so of each, with 24 GB less
RAM for experts than above, so that more of them were on the drive:

| `XOLOTL_PROMPT_PRIOR` | Same top token, mean | Worst text | Mean loss on the texts (off: 1.840) |
| ---: | ---: | ---: | ---: |
| 0.5 | 92.4 % | 87.6 % | 1.857 |
| 0.3, cards 2 | 89.8 % | 79.7 % | 1.864 |

## Limits

- **Two-card idle sleep** (peer mode) happens only when the GPU state fits in free RAM with 8 GiB to spare. On 121 GiB of RAM, two cards held
  38 GiB of GPU state against 21 GiB free, so the model stayed awake. One card slept in 1.9 s.
- **Not measured:** restore drift from the disk tier, and second-card sleep on a larger machine.
