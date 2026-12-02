# Ternary Bonsai 2.5 27B on Xolotl

[PrismML's Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) is a Qwen3.8-27B-style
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

Same Q2_0 file, 29 Nov 2026, one request, thinking off, `speed.py`: a 6.1K-token prefill, then a 512-token Python
answer (decode). Ours: k8v4 KV, MTP 3 drafts with the 131K shortlist; PrismML's llama-server (prism-b12128): q8_0 KV,
`--spec-type draft-mtp --spec-draft-n-max 3`.

| card, 64K context | prefill tok/s | decode tok/s | MTP drafts accepted |
| --- | ---: | ---: | ---: |
| RTX 4090, xolotl-dense, MTP | 2,054 | 152.4 | 346 / 494 |
| RTX 4090, xolotl-dense, no MTP | 2,185 | 75.5 | - |
| RTX 4090, xolotl-dense, MTP, **262K** | 2,052 | 150.7 | 346 / 494 |
| RTX 4090, PrismML llama-server, MTP | 2,158 | **199.5** | 357 / 460 |
| RTX 4090, PrismML llama-server, no MTP | **3,045** | 89.7 | - |
| RTX 3060, xolotl-dense, MTP | 447 | 37.4 | 346 / 494 |
| RTX 3060, xolotl-dense, no MTP | 462 | 33.5 | - |
| RTX 3060, PrismML llama-server, MTP | 514 | **54.6** | 356 / 463 |
| RTX 3060, PrismML llama-server, no MTP | **559** | 36.6 | - |

PrismML's fork is faster today. Without MTP the decode gap is 9 % (3060) to 19 % (4090); with MTP it is 31-46 %,
although both accept about as many drafts: on the 3060 MTP buys us +12 % and them +49 %. Our MTP verification pass (the
same weights multiplied by 3-4 columns) is the slow part - the multi-column Q2_0 kernel that has its own fast path only
on Turing. Prompt reading trails by 5-40 %. Both are kernel work items (ENGINE.md).

Long context on the RTX 3060 with `--kv-resident auto` (cells per KV head kept in VRAM, the rest in pinned RAM):

| 3060 configuration | resident cells |
| --- | ---: |
| 200K, q4_0 KV, no MTP | 195,584 of 200,000 |
| 200K, k8v4 KV, no MTP | 135,168 |
| 200K, q4_0 KV, MTP | 133,120 |
| 262K, q4_0 KV, MTP | 126,976 |
| 200K, k8v4 KV, MTP | 88,064 (PTQ1_0 file: 149,504) |

Needle tests at ~120K / ~190K and decode at depth: being measured.

### Gauntlet v3-small (29 Nov 2026)

RTX 4090, the served config (Q2_0, 262K k8v4, MTP 3, AtomicChat LoRA x1.25, thinking on with a 32K budget), 6 hard
agentic coding tasks graded by hidden tests, 10 turns ([tools/gauntlet](../../tools/gauntlet/README.md)):

| run | solved | score (of 6) | per task (progress, solved at turn) | decode during the tasks |
| --- | ---: | ---: | --- | ---: |
| Bonsai 2.5 27B, LoRA 1.25 | 4/6 | 4.50 | 01 1.00@8, 03 0.50, 04 0.00, 06 1.00@4, 09 1.00@9, 10 1.00@4 | 107.3 tok/s |

For scale, on the same tasks: DeepSeek-V4.1 V4 scores 4.99 (normal and fast mode); Inkling-2-Mini XQT solved 2 of 6
(mean progress 0.72 per task). One run
per configuration.

## Credits

**PrismML** for Ternary Bonsai, the `prism.hadamard` format and the PTQ1_0 / PQ2_0 packings (llama.cpp PRs #27779,
#29096, #29100, #29600; the PTQ1_0 digit-extraction trick in our decode kernel is theirs / llama-tq's);
**LL4nc33 / llama-tq** for the PTQ1_0 type and its CUDA dot (MIT); **AtomicChat** for the uncensoring LoRA;
**ggml / llama.cpp** for the reference implementation.
