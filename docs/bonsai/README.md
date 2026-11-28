# Ternary Bonsai 2.5 27B on Xolotl

[PrismML's Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) is a Qwen3.6-style
27B (`qwen35` architecture: 48 Gated-DeltaNet + 16 attention layers, one MTP block) whose weights are ternary
(`{-s, 0, +s}`, one fp16 scale per 128 weights) inside a rotated basis. It runs on Xolotl's own dense engine,
`xolotl-dense`, since 28 Nov 2026, and fits a 12 GB card whole.

| document | what it covers |
| --- | --- |
| [FORMAT.md](FORMAT.md) | what the file really is: the `prism.hadamard` fold, the ternary codebook measured on the real file, the four packings (PTQ1_0 / PQ2_0 / Q2_0 / TQ1_0) bit by bit, why it is ternary-native and not a post-training 2-bit quant |
| [ENGINE.md](ENGINE.md) | how `xolotl-dense` runs it: the Hadamard path, LoRA at run time, KV spill (`--kv-resident`) with Bonsai, the PTQ1_0 port (kernels, lossless proof, parity, speed), parity against PrismML's fork |
| [../../tools/bonsai/re/](../../tools/bonsai/re/) | the analysis scripts behind FORMAT.md (`BONSAI_GGUF=<file> python3 analyze1.py`, ...) |

## In one paragraph

Every folded weight is stored as `S = W * D * H` (D = one +/-1 sign vector per input width, H = the normalized
1024-point Sylvester Hadamard per block), so every projection reads `H * (D * x)` instead of `x`; the embedding table
stores rotated rows. The rotation evens out the group scales (per-128 amax CV 6.7 % rotated vs 13.2 % unrotated), which
is why one fp16 scale per 128 weights is enough. The weights are exactly ternary with exactly 86 of 128 non-zero in
96.8 % of groups - fitted to the grid, not rounded onto it. The three files PrismML ships hold the same trits:
PTQ1_0 (1.75 bpw, 5.93 GB), PQ2_0 (2.125 bpw) and Q2_0 (2.25 bpw, 7.9 GB, stock llama.cpp). We proved PTQ1_0 and
Q2_0 decode to identical weights tensor by tensor (output head and embedding included).

## Running it

```bash
xolotl-dense --serve --native Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf --context 90112 --kv k8v4 \
    --mtp --draft-max 3 --vision [--lora Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf --lora-scale 1.25] \
    [--kv-resident N|auto]
```

behind `serve/server.py` as for the other dense models. The vocabulary is identical to Qwen3.8-27B's, so the
`data/packs/qwen3.8-27b` tokenizer pack and its MTP shortlist (`draft-vocab-131072.i32`) apply. Pictures go through
`strata-vision` with Bonsai's `mmproj-Q8_0` (the `"vision"` section of the config; on a full 12 GB card, on the CPU).

| card | what fits |
| --- | --- |
| RTX 3060 12 GB | 6.9 GiB of weights (Q2_0), 88K of k8v4 context and MTP with 3 drafts, all in VRAM. Longer contexts: `--kv-resident auto` keeps as many K/V cells in VRAM as fit and the rest in pinned RAM (bit-identical output; each spilled GB costs ~0.35 s per token over the 3060's Gen3 x4 link once the context passes the resident count). `--ngram-chain` costs ~1 GB of GDN snapshots and turns MTP off at 88K. |
| RTX 4090 24 GB | 262K of k8v4 context + MTP, all in VRAM. |

Which file: **Q2_0 is the default for now.** PTQ1_0 runs (same weights, 1.54 GiB less VRAM) but our PTQ1_0 kernels
are not yet as fast as the tuned Q2_0 ones (ENGINE.md, "PTQ1_0").

## Speed and the Gauntlet

Being measured (29 Nov 2026): xolotl-dense vs PrismML's llama-server on the same file at 64K (3060 and 4090), 262K on
the 4090, a long-context matrix on the 3060 (200K / 262K x k8v4 / q4_0 x MTP on/off with `--kv-resident auto`, needle at
120K and 190K), and Gauntlet v3-small on the 4090 (served config: 262K, MTP 3, LoRA 1.25). Numbers land here.

## Credits

**PrismML** for Ternary Bonsai, the `prism.hadamard` format and the PTQ1_0 / PQ2_0 packings (llama.cpp PRs #27779,
#29096, #29100, #29600; the PTQ1_0 digit-extraction trick in our decode kernel is theirs / llama-tq's);
**LL4nc33 / llama-tq** for the PTQ1_0 type and its CUDA dot (MIT); **AtomicChat** for the uncensoring LoRA;
**ggml / llama.cpp** for the reference implementation.
