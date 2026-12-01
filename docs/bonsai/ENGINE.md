# Bonsai on xolotl-dense: the engine side

How `xolotl-dense` (src/core/dense_model.cpp, src/program/dense_main.cpp, src/kernels/cuda/native_mmvq.cu) runs
Ternary Bonsai 2.5 27B. The file format itself is in [FORMAT.md](FORMAT.md).

## 1. The Hadamard fold (`prism.hadamard`, version 1)

Every folded weight is stored as `W_f = W * D * H`, so:

- every folded projection reads `H * (D * x)` instead of `x` (`dense_hadamard_rows`, one CUDA block per row and
  1024-value block). The GDN output projection (`ssm_out`) first regroups its value heads from tiled to grouped order
  (`prism.hadamard.gdn_v_grouped`), as llama.cpp's `build_hadamard_input` does;
- the transform is out of place (a scratch buffer), so the F32 `ssm_alpha` / `ssm_beta` projections, which are not
  folded, still read the primal input;
- an embedding row is restored as `D * (H * row)` on the host when it is dequantized;
- the trunk head, the MTP head and the MTP shortlist head (`--draft-vocab`) all read the transformed hidden state;
- `--dflash2` is refused on a folded file (the drafter multiplies hidden states with the head directly);
- version 2 files (tied output) are refused with a message.

The rotation acts on the INPUTS of the weight matrices. The K/V cache holds the outputs of the K and V projections,
which are ordinary values, so nothing about the KV cache (its formats, its rotation for q4_0, `--kv-resident`)
depends on the fold - checked in section 3.

## 2. Parity against PrismML's llama.cpp fork (Q2_0 file)

Same GGUF, same token ids, RTX 3060, top-64 KL of our distribution against PrismML's fork (tag prism-b12128-d7b2896):

| test | top-1 agreement | KL mean (max) |
| --- | ---: | ---: |
| chat prompt + thinking, 91 positions, decode path | 91/91 | 0.00010 (0.0023) |
| Python source, 512 positions, decode path | 512/512 | 0.00018 (0.0053) |
| the prompt (MMQ) path, 11 positions | 11/11 | 0.0001-0.0003 |

PrismML's model card gives KL 0.00036 between stock llama.cpp and their fork. With our k8v4 KV cache (the served
setting) the same 512 positions give KL 0.00099 mean, 508/512 top-1 - the KV format's own cost.

## 3. Long context: `--kv-resident N|auto`

The dense engine keeps the first N cells per KV head of every attention layer in VRAM and the rest in pinned host
RAM, one virtual address range, read over PCIe once the context passes N (`auto` = every cell that fits beside the
weights; the MTP block's own cache stays whole in VRAM). On Bonsai (29 Nov 2026, RTX 3060, `--logits` mode, which
gained `--kv-resident` for this check), 512 Python-source positions with only 128 cells resident vs all in VRAM:

| file | decode path | prompt path |
| --- | --- | --- |
| Q2_0 | bit-identical (512/512, KL 0) | bit-identical |
| PTQ1_0 | bit-identical | bit-identical |

Cost: full attention reads every cell, so past N each token reads the spilled bytes over PCIe - on the 3060 (Gen3 x4,
2.85 GB/s measured) about 0.35 s per spilled GB per decode pass (MTP verifies 3-4 tokens per pass). KV bytes per token:
k8v4 26.6 KB (16 attention layers x 4 KV heads x 416 B), q4_0 18.4 KB. 262K at k8v4 = 6.98 GB, at q4_0 = 4.8 GB.

## 4. LoRA adapters (`--lora`, `--lora-scale`)

`xolotl-dense` applies llama.cpp LoRA adapter GGUFs at run time (lora_a / lora_b in F32, F16 or BF16, rank up to 16):
`y += scale * alpha / rank * B (A x)` on any projection it loads, where `x` is the projection's primal input (the
adapter lives in the unfolded basis). Decode and the prompt path both apply it. Test modes take the environment
variables `STRATA_DENSE_LORA` and `STRATA_DENSE_LORA_SCALE`.

**Several adapters at once (2 Dec 2026):** repeat `--lora`; each `--lora-scale` applies to the `--lora` before it
(`--lora-scaled F S` sets both), and adapters on the same projection are summed. For example Bonsai with AtomicChat's
uncensoring adapter and Concept's think-less edit:

```bash
xolotl-dense --serve --native Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf ... \
    --lora Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf --lora-scale 1.25 --lora qwen38-27b-concept-r1-lora.gguf
```

Test modes: `STRATA_DENSE_LORA_MORE="b.gguf@1.25,c.gguf"`. For an engine that takes one adapter,
`tools/lora/merge_loras.py out.gguf a.gguf@1.25 b.gguf` writes the same stack as one file (ranks concatenated, each
adapter's scale and alpha baked into its `lora_b`); xolotl-dense's stacked adapters are checked against that file.

Checked with AtomicChat's rank-1 uncensoring adapter for Bonsai (128 sites, `ffn_down` / `ssm_out` /
`attn_output`) at scale 1.25 against PrismML's fork with the same adapter: 27/27 top-1, KL 0.0006. On a refusal
prompt the original refuses and the adapter answers on both engines. On that prompt the model sits on the edge
between refusing and answering, and the arithmetic order matters: llama.cpp's own ubatch-1 and ubatch-27 runs differ
by KL 0.07 at the decision tokens, and our prompt path differs from our decode path by up to 0.2 there (it matches
llama.cpp's ubatch-1 run at a mean KL of 0.0045). Bonsai is unusually sensitive to summation order in general.

## 5. PTQ1_0 (type 143) - added 29 Nov 2026

PTQ1_0 is PrismML's / llama-tq's group-128 ternary packing: 28 bytes per 128 weights (`qs[24]` five trits per byte,
`qh[2]` four, fp16 `d`), 1.75 bpw. Element map: `qs[m]` (m < 16) trit t = element 16t + m; `qs[16+m]` (m < 8) trit t =
80 + 8t + m; `qh[h]` trit t = 120 + 2t + h; trit t of byte b = `((uint8)(b * 3^t) * 3) >> 8` in {0, 1, 2}.

**The same weights as the Q2_0 file.** Decoding both files on the CPU (`tools/v41/v41_formats.py`'s decoders): 402
quantized tensors in each; every sampled tensor, `output.weight` and `token_embd.weight` included, gives identical
trits and identical scales (each 128-group's d on both of Q2_0's 64-groups; Q2_0's code 3 never occurs).

**Decode** (`ptq1_0_mmvq_kernel<NCOLS>`, 1..8 columns, native_mmvq.cu): one warp per output row; lane i takes QUARTER
i of a 128-block, so a 5120-wide row is 160 quarters = exactly 5 per lane (a whole block per lane left 24 of 32 lanes
idle on the second round). Per quarter: `qs[4q..4q+3]` gives 20 weights four at a time - the packed bytes sit in the
low bytes of 16-bit lanes, one 32-bit multiply by 3 steps every lane, the digit is each lane's high byte (PrismML /
llama-tq's trick) - then `qs[16+2q..17+2q]` and `qh` give 10 + 2 weights two at a time the same way. The -1 folds
into the activation sums: `sum (t - 1) a = sum t a - sum a`, both exact int32 per q8_1 sub-block (dp4a).

**Prompt path**: no PTQ1_0 MMQ yet. Each PTQ1_0 layer matrix is expanded losslessly to Q2_0 into a scratch buffer
(`native_ptq1_0_to_q2_0`, the largest layer matrix: 25 MB, reserved in the VRAM budget) and multiplied by the Q2_0 MMQ,
so the prompt path computes exactly what the Q2_0 file computes.

**Parity** (512 Python-source positions, k8v4, RTX 3060):

| | vs PrismML's fork reference: top-1 / KL mean (max) |
| --- | --- |
| Q2_0 file, decode | 508/512, 0.00099 (0.021) |
| PTQ1_0 file, decode | 508/512, 0.00086 (0.020) |
| Q2_0 file, prompt path | 8/8, 0.00092 |
| PTQ1_0 file, prompt path | 8/8, 0.00093 |

PTQ1_0 vs Q2_0 directly: prompt path KL 1e-7; decode KL 8e-4 mean - summation order (each format accumulates its
blocks in its own order), as close to the reference as the Q2_0 file.

**Speed, RTX 3060, 64K, MTP 3** (`speed.py`: 6.1K-token prefill, 512-token decode):

| | Q2_0 | PTQ1_0 |
| --- | ---: | ---: |
| prefill | 453.8 tok/s | 362.6 tok/s |
| decode | 38.0 tok/s | 29.3 tok/s |
| weights in VRAM | 7.13 GiB | 5.59 GiB |

So Q2_0 stays the default. Why PTQ1_0 is behind, and what would fix it:

- prompt path: the per-call expansion is a naive one-byte-per-thread kernel and runs for every matrix of every chunk;
  a native PTQ1_0 MMQ tile loader (PrismML's `ggml_cuda_mmq_load_tiles_ptq1_0`, expanding trits to int8 in shared
  memory) removes it;
- decode: MTP verification multiplies 3-4 columns, and this kernel re-reads each column's activations with scattered
  32-bit loads; PrismML's NVIDIA path uses a warp-transposed activation layout (`ggml_cuda_ptq1_q8_word`, integer
  sums carried in the q8 block) and a planar layout for 2-8 columns (`mmvq-ptq1_0.cuh`). PrismML measures PTQ1_0 as
  the faster decode on every NVIDIA GPU they tried, so the format is not the limit.

## 6. Serving wrapper

`xol-bonsai-quetza` (= `xol-bonsai-3060`, local tooling): `--gpu=3060` (default; port 8135, 88K) or `--gpu=4090`
(port 8137, 262K; own run directory, so both cards can serve at once), `--ctx=N`, `--kv=fp16|int8|q4_0|k8v4`,
`--kv-resident=N|auto`, `--no-mtp`, `--no-lora`, `--lora-scale=S`, `--no-vision`, `--serve-only`, `--stop`,
`--status`. `XOL_BONSAI_MODEL=<gguf>` picks another packing (e.g. the PTQ1_0 file).
