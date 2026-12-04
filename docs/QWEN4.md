# Qwen 4: getting ready for day one

No Qwen 4 weights yet (4 Dec 2026). What changed on 3 Dec: transformers merged the Qwen 4 model code
([huggingface/transformers#51678](https://github.com/huggingface/transformers/pull/51678)), so the architecture is no
longer a leak. This page is what that code says, what earlier public code reported about the sizes, and where Xolotl
stands. Sizes stay unconfirmed until the real `config.json` appears.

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
