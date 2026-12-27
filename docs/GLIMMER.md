# Muse Glimmer in Xolotl

`xolotl-glimmer` serves Meta's **Muse Glimmer 1.5 30B** (Meta Superintelligence Labs, Apache 2.0): a dense 30B model built
for local agent and tool-use work, with a picture and video encoder. It is Xolotl's own engine (`src/program/glimmer_main.cpp`)
behind the usual server (`serve.server`: OpenAI and Anthropic routes, tool calls, prefix reuse), at the full **512K
context** on one 24 GB card.

Weights: [Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored](https://huggingface.co/IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored)
(4.45 bits a weight, 15.9 GB; the `.exl3` folder stays beside the GGUF), with its drafter, vision file, tokenizer and uncensor switch.
Any Muse Glimmer GGUF (llama.cpp arch `muse-glimmer`) with its own `mmproj` works too.

## Measured (RTX 4090, Ryzen 7 5700X, Linux; 1.5 XQ-EXL3 4.45 bpw, 512K context, q8 K/V, drafter and switch on)

| what | result |
| --- | --- |
| VRAM | 14.07 GiB weights + 3.50 GiB K/V at 512K + 1.1 GiB drafter; the engine takes 20.0 GiB at the start and 20.9 GiB with 403K tokens read (the attention mask grows; `--ubatch 512` saves about half of that growth). The 0.70 GiB token table stays in RAM. Vision on a second card: 4.7 to 5.6 GB |
| start | 16 s with the files cached |
| served chat, thinking on / off, tool call, tool round trips, picture, video, Anthropic route, streaming | all correct |
| decode, six prompts, greedy, 16K context: plain / `--ngram 8` / drafter | 41 / 56 / 123 tok/s (harmonic mean) |
| prefill, 19K-token prompt, `--ubatch` 512 / 1024 / 2048 | 2,617 / 3,133 / 3,259 tok/s |
| a 104K / 403K-token prompt with its reply | 47 s / 3 min 56 s |
| Gauntlet v3-small, with the uncensor switch / without it | 4.50 / 4.50 of 6, the same tasks; writing 142 tok/s, reading 2,480 tok/s (prompts of 1K to 15K tokens) |
| next turn on a 403K-token conversation | 9.6 s, everything before it reused |

**How a prompt is read**: every EXL3 matrix is decoded once per batch, then multiplied. The wide FFN matrices go through int8 products: an EXL3 (mul1) weight is
a sum of four bytes, so a quarter of that sum is an int8 value 0.8 % off the original, and each rotated input row gets its own int8 scale. Attention uses
fp16 with fp16 accumulation. On 16 texts of 8,192 tokens against BF16: KL 0.1237 / top-1 93.2 %, the exact path 0.1248 / 93.3 % (0.1273 / 93.4 % with
another batch size), int8 for everything 0.1322 / 93.0 %. Replies are written with the exact kernels. `XOLOTL_EXL3_PROMPT=exact` reads the old way (1,612 tok/s).

**Parity of the graph**, measured on the 1.0 model (`tools/glimmer/parity.py` against `glimmer_ref_dump`, llama.cpp with Muse Glimmer support, same GGUF,
every 8th of 4,096 positions). Batch size alone changes llama.cpp's own output by about as much as the two engines differ,
so the gap is GPU rounding, not a bug (same story as [LFM3](LFM3.md)):

| comparison | mean KL | same top token |
| --- | --- | --- |
| llama.cpp ubatch 512 vs llama.cpp ubatch 256 (its own noise) | 1.50e-3 | 97.9 % |
| Xolotl vs llama.cpp, both ubatch 256 | 1.00e-3 | 99.0 % |
| Xolotl vs llama.cpp, ubatch 512 | 1.44e-3 | 98.1 % |
| Xolotl with the sliding ring never wrapping vs llama.cpp ubatch 512 | 1.36e-3 | 98.6 % |

Both engines drift a little more once the sliding window fills and wraps (llama.cpp against itself: 0.76e-3 inside the
first window, 2.7e-3 after it wraps), so the ring is not the cause either.

## How it works

- **The model**: 52 dense layers (n_embd 6656, 32 query heads sharing 2 K/V heads of 128, SwiGLU 19968). Three layers in
  four are sliding-window layers (window 2048, RoPE base 500000); every fourth is a **global layer with no position
  encoding**. The embeddings get an unweighted RMS norm, attention has QK-norm and a sigmoid gate on its output, the
  post norms use eps 1e-8, and the logits are scaled by 0.196 and soft-capped at 20. The graph is llama.cpp's
  (`src/models/muse-glimmer.cpp`) on ggml-backend CUDA.
- **512K context**: the 13 global layers hold the whole context's K/V (q8: about 6.9 KB a token, 3.5 GiB at 512K); the 39
  sliding layers hold a ring of window + ubatch cells (3,072 at `--ubatch 1024`). Long context needs no RoPE scaling: the global layers have
  no positions, and llama.cpp gives the sliding layers their trained scale whatever `--rope-scaling` says, so a YaRN
  setting changes nothing for this model.
- **Prefix reuse**: a request that extends the last one reads only the new tokens. When earlier text changed, it resumes from the last
  checkpoint before the first changed token. Up to six are kept in RAM (a copy of the sliding rings, ~100 MB each), taken one token before the
  end of a prompt, just before its last two pictures, and where a prompt left the old text, such as the end of a shared system prompt. 25 December 2026, RTX 4090, 11
  requests on a 12K-token chat where each turn replaces the last screenshot with a line of text, then three chats that share the system
  prompt: 126,063 tokens read in 37.8 s before, 31,142 in 11.1 s now, all 11 answers right both times. A turn with a new screenshot went from about
  6.3 to 3.0 s. A chat's first prompt and the writing speed are the same.
  Pictures and video are reused too: the engine keeps a fingerprint of every picture row, so an unchanged picture is not read again and a changed one is.
- **Turn format**: Glimmer answers in messages to channels - `to=self` (its reasoning), `to=user` (the answer),
  `to=<tool>` (a tool call in ATEM markup, `<atem:invoke name="...">`). `serve/atem.py` reads them as the reasoning,
  answer and tool calls the rest of the server knows, as it streams. `reasoning_effort` becomes the template's
  "Reasoning strength"; thinking off starts the reply at the answer.
- **Drafting** (`--ngram K`, on in the example config at 8): the engine looks up the last 4, 3 or 2 tokens earlier in
  the context and proposes up to K tokens that followed them, then checks them in one pass. Each row is sampled with the
  same counter plain decode would use, and a draft is kept only when it equals that sample, so the reply is the tokens
  plain decode would pick (up to batch-size rounding: replayed through a fresh pass, no emitted token sits more than 0.4
  logit below the top pick, same as with drafting off). It pays off where the reply repeats the context: code edits,
  quoting, tool calls with long arguments. A request can lower it with `ngram=K`.
- **DFlash** (`--dflash <dflash.gguf>`): Meta's block drafter, five sliding-window layers of the model's width. Every forward pass of
  the model taps the residual stream entering layers 2, 14, 26, 38 and 50, fuses the five rows and writes the drafter's
  K/V for those positions into its own ring, inside the same GPU graph. A draft is one non-causal pass of the
  drafter over the last token plus 15 mask tokens, read through the model's own token table and output matrix; the
  model then checks the block as above (kept only where it equals the sample). A request can set `dflash=K` (0 = off, then n-gram
  drafting is used).
- **DFlash 2** (Glimmer 1.5's drafter): the same `--dflash` flag. Its selector gives the chance that a draft is kept, and `--dflash-min-p 0.1`
  stops a block where the chance of keeping all of it falls below 0.1. RTX 4090, 1.5 XQ-EXL3 4.45 bpw, greedy, 16K context, one run a prompt: code 102, prose
  81, maths 231, a code edit 469, JSON 139, chat 78 tok/s (plain: 41 to 42). The selector's two token tables (197 MiB) stay in RAM.
- **Ablation switch** (`--abl-proj FILE` with a GATE record behind its layers): taking a refusal subspace out of every token costs accuracy (1.5 XQ-EXL3: top-1
  against BF16 93.4 % without, 89.7 % with). With the switch the engine reads a prompt on the plain weights, and a linear probe on the residual at the last
  prompt token (layers 20 to 32) decides. Score above 0: the prompt is read again with the projection on, and the conversation keeps it on. Everything else
  runs on the plain weights, bit for bit. It stays off for sexual content involving minors. Record: `GATE`, int32 n, then n times int32 layer, float bias,
  float w[n_embd]; the score is the mean of w . x + bias. The engine logs each decision. A file without the record is always on, as before.
- **Sampling**: temperature 0.6, top_p 0.9, top_k 20 by default (`arch: muse-glimmer`). Above 0.6 the model stops writing
  the tool-call markup.
- **Pictures and video**: the picture reader (`tools/vision/strata_vision.cpp` on llama.cpp's libmtmd) turns a picture into rows that go
  between `<|image_start|>` and `<|image_end|>`. At 512K it runs on the CPU or on a second card (`"gpu": true, "cuda_device": N`).
  1.5 numbers its picture positions differently from 1.0, so it needs its own `mmproj` (projector `muse-glimmer-1.5`) and a reader built with
  llama.cpp from 18 December 2026 or later (#35153); converted the 1.0 way it gets wrong positions without an error. Build it with
  `cmake -S tools/vision -B build-vision15 -DLLAMA_DIR=<that checkout> -DSTRATA_VISION_CUDA=ON`. Video needs `"video_pad": "<|video|>"` and
  `"video_mode": "native"`: 2 frames a second, at most 600 (`"video_max_frames": 600`), each pair one chunk written `Time: 1.0s` + its tokens.
- **Tool results**: 1.5's chat template writes the function's name on every result. The server takes it from the call with the same ID, else from the
  call in the same place, else `tool`.
- **Park**: `--park-idle S`, or `PARK` / `VRAM <mib>` from the server's `POST /v1/vram`, frees every GPU buffer (weights
  kept in pinned RAM); the next request brings it back.

## Run it

```bash
hf download IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored --local-dir glimmer15
cp tools/glimmer/xol-glimmer.example.json my-glimmer.json      # set the paths; "vision" can be left out
python -m serve.server --engine strata --config my-glimmer.json --port 8133
```

or `xolotl setup` and pick `glimmer-1.5`. The tokenizer folder in the release has the chat template with the picture and video markers. For
another GGUF, `tools/strata_tokenizer.py --gguf <file> --out <dir>` writes one; there a picture must be `<|image_start|><|patch|><|image_end|>`.

## On Xolotl-Ada

Xolotl-Ada (`src/ada`, RTX 40 and 50) runs the same EXL3 file. It reads a `.xolotl` pack, made once from the release's files:

```bash
python3 src/ada/tools/convert/convert.py --gguf glimmer15/Muse-Glimmer-1.5-30B-XQ-EXL3-4.45.gguf \
    --drafter glimmer15/Muse-Glimmer-1.5-DFlash2-drafter-Q3.gguf --mmproj glimmer15/mmproj-Muse-Glimmer-1.5-30B-f16.gguf \
    --out glimmer15.xolotl
xolotl-ada serve glimmer15.xolotl --max-context 524288 --kv int8 --vision dynamic --port 8133 \
    --ablate glimmer15/Muse-Glimmer-1.5-uncensor-switch.abl2
```

The converter takes the `.exl3` folder beside the GGUF by itself. `--verify glimmer15.xolotl` with the same files compares every tensor. The
drafter is on by default for an EXL3 pack (`--spec 0` turns it off). Pictures are read on the main card, there is no second card in use.

Same five chats on both engines, RTX 4090, temperature 0, drafter on, 900 tokens each, one run, 27 Dec 2026, tok/s:

| | code | JSON | chat | story | after a 10.8K prompt |
| --- | ---: | ---: | ---: | ---: | ---: |
| `xolotl-glimmer` | 226 | 211 | 81 | 79 | 183 |
| Xolotl-Ada | 232 | 215 | 103 | 94 | 197 |

Prompts read at about 3,000 to 3,200 tok/s on both. On 768 positions of long text Xolotl-Ada picks the BF16 model's top word 97.4 % of the
time and `xolotl-glimmer` 97.0 %; the two agree on 99.4 %.

`--ablate` takes the same switch file as `--abl-proj` above and works the same way (28 Dec 2026): the prompt is read on the plain weights, the
probes decide, a prompt above 0 is read once more with the projection on, and the conversation keeps it on. It stays off for sexual content
involving minors, also in the middle of a conversation that had it on. On 20 held-out harmful and 20 harmless prompts it was on for 20 and for 0,
as in `xolotl-glimmer`, with 0 of 20 refusals. Six ordinary answers were byte for byte those of a start without `--ablate`. One run each: code 230
tok/s with the switch off and 220 with it on, chat 98 and 92. It needs `--max-running 1`, and a file without the `GATE` record is refused.
Without `--ablate` the pack runs as the plain model.

What Xolotl-Ada does not have for Glimmer: `--lora` and pictures on a second card. Not tried: RTX 50 cards, a split over two cards (EXL3 packs run on one), several chats at once.

## Credits

Muse Glimmer by Meta Superintelligence Labs. The engine follows llama.cpp's Muse Glimmer support (graph, chat parser,
mtmd projector; ggml-org/llama.cpp #26841). The parity runs used darkc0de's abliterated 1.0, quantised by bartowski.
