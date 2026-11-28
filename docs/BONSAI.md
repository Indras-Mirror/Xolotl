# Ternary Bonsai 2.5 27B on xolotl-dense

[PrismML's Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) is a Qwen3.6-style
27B (`qwen35` architecture: 48 Gated-DeltaNet + 16 attention layers, one MTP block) whose weights are ternary. Its GGUF
(Q2_0, 7.9 GB with the MTP block) runs on Xolotl's own dense engine, `xolotl-dense`, since 28 Nov 2026. It fits a 12 GB
card whole.

## What the engine does for it

Bonsai **folds a signed block Walsh-Hadamard rotation into its weights** (`prism.hadamard.*` metadata, version 1):
every folded weight is stored as `W_f = W * D * H` (D = +/-1 signs per input width, H = the normalized 1024-point
Sylvester Hadamard per block), and `token_embd` stores rotated (latent) rows. So:

- every folded projection reads `H * (D * x)` instead of `x` (`dense_hadamard_rows`, one CUDA block per row and
  1024-value block). The GDN output projection (`ssm_out`) first regroups its value heads from tiled to grouped order
  (`prism.hadamard.gdn_v_grouped`), as llama.cpp's `build_hadamard_input` does;
- the transform is out of place (a scratch buffer), so the F32 `ssm_alpha` / `ssm_beta` projections, which are not
  folded, still read the primal input;
- an embedding row is restored as `D * (H * row)` on the host when it is dequantized;
- the trunk head, the MTP head and the MTP shortlist head (`--draft-vocab`) all read the transformed hidden state;
- `--dflash2` is refused on a folded file (the drafter multiplies hidden states with the head directly).

Q2_0 decode (MMVQ) and prompt (MMQ) kernels already existed. Version 2 files (tied output) are refused with a message.

### Parity against PrismML's llama.cpp fork

Same GGUF, same token ids, RTX 3060, top-64 KL of our distribution against PrismML's fork (tag prism-b12128-d7b2896):

| test | top-1 agreement | KL mean (max) |
| --- | ---: | ---: |
| chat prompt + thinking, 91 positions, decode path | 91/91 | 0.00010 (0.0023) |
| Python source, 512 positions, decode path | 512/512 | 0.00018 (0.0053) |
| the prompt (MMQ) path, 11 positions | 11/11 | 0.0001-0.0003 |

PrismML's model card gives KL 0.00036 between stock llama.cpp and their fork.

## LoRA adapters (`--lora`, `--lora-scale`)

`xolotl-dense` applies llama.cpp LoRA adapter GGUFs at run time (lora_a / lora_b in F32, F16 or BF16, rank up to 16):
`y += scale * alpha / rank * B (A x)` on any projection it loads, where `x` is the projection's primal input (the
adapter lives in the unfolded basis). Decode and the prompt path both apply it. Test modes take the environment
variables `STRATA_DENSE_LORA` and `STRATA_DENSE_LORA_SCALE`.

Checked with AtomicChat's rank-1 uncensoring adapter for Bonsai (128 sites, `ffn_down` / `ssm_out` /
`attn_output`) at scale 1.25 against PrismML's fork with the same adapter: 27/27 top-1, KL 0.0006. On a refusal
prompt the original refuses and the adapter answers on both engines. On that prompt the model sits on the edge
between refusing and answering, and the arithmetic order matters: llama.cpp's own ubatch-1 and ubatch-27 runs differ
by KL 0.07 at the decision tokens, and our prompt path differs from our decode path by up to 0.2 there (it matches
llama.cpp's ubatch-1 run at a mean KL of 0.0045).

## Running it

```bash
xolotl-dense --serve --native Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf --context 90112 --kv k8v4 \
    --mtp --draft-max 3 --vision [--lora Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf --lora-scale 1.25]
```

behind `serve/server.py` as for the other dense models. The vocabulary is identical to Qwen3.8-27B's, so the
`data/packs/qwen3.8-27b` tokenizer pack and its MTP shortlist (`draft-vocab-131072.i32`) apply. Pictures go through
`strata-vision` with Bonsai's `mmproj-Q8_0` (the `"vision"` section of the config; on a full 12 GB card, on the CPU).

On a 12 GB RTX 3060: 6.9 GiB of weights, 88K of k8v4 context and MTP with 3 drafts fit; at 128K the engine switches
MTP off for lack of room. `--ngram-chain` raises the GDN rollback snapshots from 3 to 7 (about 1 GB) and also turns
MTP off at 88K, so leave it off on that card.

Speed and the Gauntlet: being measured.

## Credits

**PrismML** for Ternary Bonsai and the `prism.hadamard` format (llama.cpp PRs #27779, #29096, #29100, #29600);
**AtomicChat** for the uncensoring LoRA; **ggml / llama.cpp** for the reference implementation.
