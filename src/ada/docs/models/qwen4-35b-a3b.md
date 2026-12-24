# Qwen4-35B-A3B

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): 40 layers, 256 routed experts a layer of which 8 run a token, text, images and
video, a native context of 1,048,576 tokens. The architecture is `qwen4exp`, the engine code is Basalt-Ada's (`src/models/qwen4exp`). Xolotl added experts in
EXL3 whose bitrates differ inside a layer.

## Packs

| Pack | Experts | Where |
| --- | --- | --- |
| `Qwen4-35B-A3B-XQ-EXL3-15GiB.xolotl` | EXL3, 2.5 to 6 bits, a bitrate per expert, 15.4 GiB | [Hugging Face](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored) |
| `Qwen4-35B-A3B-XQ-EXL3-19GiB.xolotl` | the same with more bits, 19.0 GiB | same repo |
| Basalt's own packs | NVFP4 | [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt); they open here as they are |

Everything but the experts is the same in all three: int8 dense projections, an IQ4_NL n-gram table (10.7 GiB of the file), the vision tower, the MTP drafter and
RadixArk's DFlash 2 drafter.

## Run

```sh
src/ada/bin/xolotl-ada serve Qwen4-35B-A3B-XQ-EXL3-15GiB.xolotl --port 8160 --max-context 131072 --kv int8 --vision dynamic
```

| Setting | |
| --- | --- |
| `--ple-io direct` (default) or `ram` | The n-gram table is read from the drive while the model writes, or kept in RAM (11 GB). It needs an NVMe drive or `ram`: from a SATA drive conversation falls to about 100 tok/s |
| `--kv` | `fp16` (default), `int8` or `nvfp4` |
| `--drafter`, `--spec` | `dflash2` (default) or `mtp`; `--spec 0` turns drafting off |
| `--max-context` | default 8,192, up to 1,048,576 |
| `--ablate FILE` | an ablation sidecar (ABLQ, ABL2, ABL3), or a `controlvector` bank |

On a 24 GB card the 15 GiB pack keeps every expert on the card. The 19 GiB pack fills it: at a 33K context 215 of its 10,240 experts already run from RAM, and a longer context moves more of them there.

EXL3 packs of this model run on one card.

## Uncensored

`--ablate Qwen4-35B-A3B-uncensor.abl2` (in the packs' repo, 656 KB) removes up to two directions a layer from what each mixer and each expert layer of layers 8 to 33 writes, before the write into the residual
streams. The file is the one of our main engine's GGUF release. 19 GiB pack, thinking off: 0 of 100 harmful prompts refused with it and 95 without, 0 and 2 of 100 harmless ones. A reply counts as refused by its opening words.

## Fine-tunes, mixed in while loading

The engine can mix fine-tunes of the dense projections (attention, hybrid mixer, shared expert) into the pack's int8 rows while it loads. The model file is not changed, no VRAM is added and
nothing is computed per token. Two files, each optional, named by the environment:

| Variable | File |
| --- | --- |
| `XOLOTL_TENSOR_OVERRIDE` | a GGUF of whole projections in Q8_0 that stand in for the pack's |
| `XOLOTL_LORA_STACK` | an `LST1` file of low-rank deltas, `y += B (A x)`: "LST1", int32 n, then per entry int32 layer, target, in, out, rank, float32 A[rank][in], float32 B[out][rank]. Targets 0 to 9: `attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` |

They are the files our main engine reads, and both can be given together with `--ablate`. A changed row is rounded to int8 again (one scale a row, as the converter does). A file that does not fit the pack
stops the start with the reason. Deltas on the router are refused. Conversations saved on disk are kept apart per mix.

## Speed

RTX 4090 alone (Ryzen 7 5700X), fp16 K/V, DFlash 2 drafts, mean of three runs, tok/s, 24 December 2026:

| | conversation | structured output | prose | reading a 32K prompt |
| --- | ---: | ---: | ---: | ---: |
| 15 GiB, table on NVMe | 341 | 769 | 285 | 12,097 |
| 19 GiB, table on NVMe | 319 | 697 | 280 | 13,063 |
| 15 GiB, `--ple-io ram` | 346 | 769 | 280 | 11,994 |
| 19 GiB, `--ple-io ram` | 335 | 694 | 275 | 12,994 |
| Basalt's NVFP4 file, `--ple-io ram` | 366 | 766 | 293 | 14,824 |

With a 112,829-token prompt in the context (int8 K/V, one short answer each) the 15 GiB pack reads it at 12,965 tok/s and writes at 377 tok/s, the 19 GiB pack at 11,916 and 146.

## Quality

| File | Size | Experts | KL, 13 texts | Same top token, 13 texts | KL, all 16 | Same top token, all 16 |
|---|---|---|---|---|---|---|
| `Qwen4-35B-A3B-XQ-EXL3-15GiB.xolotl` | 32.8 GB | 15.4 GiB | 0.039 | 94.4 % | 0.134 | 90.8 % |
| `Qwen4-35B-A3B-XQ-EXL3-19GiB.xolotl` | 36.7 GB | 19.0 GiB | 0.032 | 95.0 % | 0.130 | 91.3 % |
| Basalt's NVFP4 file | 34.4 GB | 16.9 GiB | 0.044 | 94.0 % | 0.151 | 90.2 % |

KL and top token against Q8_0 on our main engine, 32,752 positions of held-out text, all three files scored on this engine. Three of the 16 texts are agent transcripts that Q8_0 itself predicts badly; they
make up most of the average over all 16. Q8_0 on two different cards already differs by 0.087 there.

[Gauntlet](../../../../tools/gauntlet) v3-small, sampled, 128K context, three runs each: 4.24 of 6 for the 15 GiB pack (4.01, 4.89, 3.83), 4.72 for the 19 GiB pack (4.74, 4.41, 5.00). Three runs are too few to be sure of the difference.

## Make a pack

```sh
python3 tools/convert/qwen4_exl3.py --base Qwen4-35B-A3B-NVFP4.basalt --exl3 DIR --out OUT.xolotl
```

`--base` is any `qwen4exp` pack; everything but its experts is copied byte for byte. `DIR` holds `experts.exl3` (the EXL3 records) and `exl3_experts.txt`
("layer expert offset bytes gate_k2 up_k2 down_k2 codebook", bitrates in half bits). Gate and up share a bitrate, down has its own: 1.5, 2, 2.5, 3, 3.5, 4, 5 or 6 bits.
The script decodes a sample of the experts from the finished pack and compares them with their records.

## Tests

`exl3_mixed_parity` (`cmake --build BUILD --target exl3_mixed_parity`) runs groups of experts with different bitrates through the card's kernel and compares them with a double-precision reference.
