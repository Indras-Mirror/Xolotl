# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`xolotl serve PACK`. What it supports next to the others: [models](index.md).

## Pack

The pack is [jesdga/Mistral-5-Nano-Xolotl](https://huggingface.co/jesdga/Mistral-5-Nano-Xolotl) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Xolotl Mistral-5-Nano-Preview-MXFP4.xolotl --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.xolotl \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

### NemoChonk GGUF on Ada

Convert the text weights from [Unsloth's NemoChonk Nano Preview GGUFs](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
The converter accepts UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL.
For a split quant, put both shards in the same directory and pass the first shard.

```sh
python3 tools/convert/convert.py \
  --gguf ./NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  --hf-dir ./Mistral-5-Nano-Preview \
  --out models/NemoChonk-UD-IQ2_XXS.xolotl
```

Use the matching Mistral release directory for `params.json`, `tekken.json` and the MTP and vision weights.
The converter reads those weights from the consolidated release or from extracted `mtp.safetensors` and
`vision.safetensors`. With `--no-vision` the extracted MTP file alone suffices alongside both JSON files.
Separate GGUF projectors and GGUF MTP files are outside this conversion path.

The pack preserves each layer's original routed up and down blocks. The converter rounds dense matrices to
the engine's MXFP8 or BF16 formats and stores norms and residual coefficients as F32. The MTP experts stay
MXFP4. Existing mixed Nano packs with this layout can be used directly. On a system with limited RAM,
check the startup log for how many experts spill to disk before comparing prompt speeds.

On a single GPU, if none of the text layers has both expert projections in MXFP4, the engine groups
each prompt chunk by the experts the router actually selected. It reads those experts in groups of up to
32, overlapping disk reads with GPU work. The MTP layer does not affect this choice. The
`prompt experts` log reports how many experts the prompt used, copied and read from the file.
Setups with peer experts, and packs whose routed experts are all MXFP4, use the layer staging described below.

A pack that mixes MXFP4 and EXL3 experts on one card (the XQ-EXL3 Nano) also reads by route: each layer's
experts off the card are split by how many of the chunk's rows chose them. Those with many rows are copied in 32 at a time,
those with few are computed by the CPU pool from RAM meanwhile, and the split is set so both end together (it reads the
link's measured speed). The copies need about 0.2 GiB of staging in place of two layers' experts, which leaves room for
wider chunks, and the experts a prompt used most stay on the card for the answer. Reads from 64 rows on take this path.
`XOLOTL_PROMPT_EXPERTS=staged` goes back to staging every expert, `=bus` leaves the CPU out.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 320 rows with off-card experts or 32 rows with all experts on the card runs in chunks
  of up to 16,384 rows. With layer staging, up to three chunks share a pass (fewer when the card has no room for the extra chunks' residual
  streams, about 0.56 GiB each, or when a full chunk cannot fit and smaller chunks share it). Each layer stages its experts
  once for the pass while each chunk keeps its own residual streams and positions.
  A final tail of up to 320 rows with off-card experts or 32 rows with all experts on the card stays on the decode windows.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows.
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth leaves that room free above `--vram-reserve-mib`, less what an open prompt's buffers already hold;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's too) keeps
  one FP8 row of 528 bytes and one indexer row of 132 bytes a position. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. What the cells take comes out
  of the copies: at 16,384 positions the card holds 270 of 512 experts a layer, at 1,048,576 positions 209.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

## One 12 GB card

The XQ-EXL3 3.0 bpw pack runs on a single RTX 3060 12GB: 4.3 GiB of dense weights, the context and the most used experts on the card, the other
experts in RAM (34 GiB) where the CPU computes them. Have about 40 GiB of RAM free. An RTX 30 card needs [its own build](../../README.md#build).

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 src/ada/bin-sm86/xolotl-ada serve NemoChonk-Nano-95B-A7B-XQ-EXL3-3bpw.xolotl \
  --max-context 327680 --kv int8 --spec 4 --vram-reserve-mib 256 --vision dynamic
```

- Speeds: [the engine's table](../../README.md#speed-nano). Measured on an RTX 3060 in a PCIe 3.0 x4 slot; one RTX 40 card with a mixed pack takes the same
  prompt path, there it was compiled but not measured.
- **Context:** the experts' copies start beside the first 32,768 positions and give way as the conversation grows, so a long `--max-context` costs little until
  it is used.
- **Drafter:** its experts that are not on the card come from the CPU too, which brings more accepted drafts than it costs.
- **Less RAM:** `--ram-reserve-mib N` keeps N MiB free for other programs. Experts that no longer fit stay in the file, and the free RAM caches them
  and gives way to other programs. With all of them in the file: 21 to 28 tok/s, and a 3.7K prompt is read in 10 s.
- **`--route-prior X`** (off by default) makes the router prefer experts the card holds. **It changes the output.** Tok/s, one run
  each: 40.7 without it, 44.3 at 0.02, 44.6 at 0.05, 47.9 at 0.1. Against the same engine without it, over 2,012 tokens of four of its own answers
  (thinking included): 0.02 keeps the same top token in 96.9 % of the places (KL 0.010, loss 0.489 against 0.484), 0.05 in 96.0 % (KL 0.019, loss 0.500).
- **New, off by default, not measured yet:** `--route-tail-skip R` drops an expert the card does not hold when it ranks R or lower in every row of a
  decode window (**it changes the output**). `XOLOTL_FILE_COPIES=1` lets the card also keep copies of experts that only the file has, for a PC whose
  RAM does not hold them; without it the card keeps none of those.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` leaves the tools out of the prompt.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

## Vision

`--vision dynamic` is the one image mode: the encoder runs in the engine, on the main card, with its weights (3.1 GiB) staged in
page-locked RAM; a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives them back
when the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused; without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

`--gpu-mode peer` puts the experts' blocks of layers on up to five peer cards beside the main one; the speed tables below
use one peer. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

## Trunk overlays

`XOLOTL_TRUNK=FILE[,FILE...]` loads matrices from small files in place of the pack's: a fine-tune or a LoRA without a second pack. The
experts, the MTP block and the pack file stay as they are, and nothing runs beside the model, so the speed is the pack's. A later file
wins over an earlier one. An overlay made from another release, or with a matrix the pack does not have in that type and shape, is
refused. The overlays are part of a saved conversation's identity.

`tools/convert/mistral5_trunk.py` makes them from a fine-tune in Mistral's file layout (`--tune`, a folder or a Hugging Face repo, of
which only the trunk is read) or from a PEFT LoRA on the shared experts (`--lora FILE[:SCALE]`):

```bash
python3 tools/convert/mistral5_trunk.py --pack NANO.xolotl --tune detectivevoke/Mistral-5-Nano-Concise --out concise.trunk
python3 tools/convert/mistral5_trunk.py --pack NANO.xolotl --lora halfwit/adapter_model.safetensors --out halfwit.trunk
XOLOTL_TRUNK=halfwit.trunk xolotl-ada serve NANO.xolotl ...
```

It first rounds some of the release's own matrices and stops unless they come out as the pack's bytes. The matrices are rounded once from
BF16 to the pack's formats. It reads the trunk's matrices only: a tune that also changed experts, norms or the router is not carried over whole.

Shorter thinking with two of them stacked, [Concise v2](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise) and
[HalfWit](https://huggingface.co/commonsensei/NemoChonk-Nano-95B-A7B-HalfWit) (made by others; keep the LoRA's `adapter_config.json` beside it):

```bash
python3 tools/convert/mistral5_trunk.py --pack NANO.xolotl --tune detectivevoke/Mistral-5-Nano-Concise \
  --lora halfwit/adapter_model.safetensors --only-lora --out halfwit-on-concise.trunk
XOLOTL_TRUNK=concise.trunk,halfwit-on-concise.trunk xolotl-ada serve NANO.xolotl ...
```

Our agentic coding test (Gauntlet v3-small, 6 tasks, effort high, the release's sampling) on the 3.0 bpw XQ-EXL3 pack with its ablation,
RTX 4090 + 3060, 1 January 2027:

| Trunk | Runs | Score of 6 | Tokens a run | Seconds a run |
|---|---|---|---|---|
| Concise v2 + HalfWit | 3 | 5.83 (6.0, 5.5, 6.0) | 22.8K | 122 |
| Concise v2 | 3 | 5.50 (5.0, 6.0, 5.5) | 33.5K | 175 |
| HalfWit | 3 | 5.17 (5.5, 4.5, 5.5) | 46.8K | 245 |
| the pack's own | 1 | 4.50 | 113.4K | 601 |

One run moves by up to a point, so the scores show no loss, not a gain. Hard maths, long chats and pictures were not tested with them.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded.
- `--kv fp8|int8`: the attention cache's rows (default fp8).

## Speed

`xolotl-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 204 | 203 | 203 |
| 5090 | MTP (`--spec 4`, the default) | 283 | 447 | 268 |
| 5090 + 5060 Ti | off (`--spec 0`) | 215 | 207 | 215 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 302 | 435 | 302 |

Prompt read, tok/s (the same tool and flags, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 11,620 | 11,956 |
| 5090 + 5060 Ti | 11,588 | 11,991 |

The second card raises decode; the prompt read is the same within the run-to-run spread, and the drafted conversation rows move
about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 65 / 67 / 65 tok/s without the drafter and 80 / 143 / 79 with it, and reads a
16K prompt at 3,899 tok/s.
