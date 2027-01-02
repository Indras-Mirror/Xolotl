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

Both files are in our [GGUF repo](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored):

```sh
XOLOTL_TENSOR_OVERRIDE=Qwen4-35B-A3B-Swift-attn.override.gguf XOLOTL_LORA_STACK=Qwen4-35B-A3B-Sparkle-Unbound-r64.lst \
  src/ada/bin/xolotl-ada serve Qwen4-35B-A3B-XQ-EXL3-19GiB.xolotl --port 8160 --max-context 524288 --kv int8 --vision dynamic --ablate Qwen4-35B-A3B-uncensor.abl2
```

The first is the attention of [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) by ukisai, the second the sum of [Kvark-Sparkle-2.1](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B)
by Egzakta AI Lab and [Unbound v1.2](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-LoRA) by nokeep. Together they change 250 projections and add 2.7 s to the start on a Ryzen 7 5700X.

## Speed

RTX 4090 alone (Ryzen 7 5700X), fp16 K/V, DFlash 2 drafts, mean of three runs, tok/s, 24 December 2026:

| | conversation | structured output | prose | reading a 32K prompt |
| --- | ---: | ---: | ---: | ---: |
| 15 GiB, table on NVMe | 341 | 769 | 285 | 12,097 |
| 19 GiB, table on NVMe | 319 | 697 | 280 | 13,063 |
| 15 GiB, `--ple-io ram` | 346 | 769 | 280 | 11,994 |
| 19 GiB, `--ple-io ram` | 335 | 694 | 275 | 12,994 |
| Basalt's NVFP4 file, `--ple-io ram` | 366 | 766 | 293 | 14,824 |

Long chats, int8 K/V, `--max-context 524288`, with the ablation file and the three fine-tunes above, 25 December 2026, one run, answers of up to 700 tokens:

| | short chats: code / explaining / story | reading 104,757 tokens | first answer after it | next answer |
| --- | ---: | ---: | ---: | ---: |
| 19 GiB | 436 / 296 / 219 | 9,574 | 232 | 376 |
| 15 GiB | 588 / 344 / 225 | 11,851 | 287 | 433 |

### On a 12 GB card (simulated)

The 15 GiB pack with the same add-ons on the RTX 4090 with 11,500 MiB of its memory left free and the engine limited to 28 GiB of RAM, `--max-context 524288`. The experts that do not fit on the card run on the
CPU (Ryzen 7 5700X, DDR4). A real 12 GB card is slower than a 4090, so read these as an upper bound. No 12 GB card was tested.

| Context filled | K/V | reading it | first answer | next answer | peak RAM |
| --- | --- | ---: | ---: | ---: | ---: |
| short chats | int8 | | 116 / 216 / 193 | | |
| 99K tokens | int8 | 9 s | 106 | 132 | |
| 479K tokens | int8 | 87 s | 59 | 83 | 24.5 GiB |
| 479K tokens | nvfp4 | 47 s | 75 | 91 | 22.8 GiB |


## Reading the next weights early

On an RTX 40 a kernel's weights start to load only when the kernel starts. So while one half of a layer runs, a small kernel beside it reads the next half's matrices (the mixer's, or the router's and the shared expert's) into L2. It writes
nothing, so the answers stay the same. The idea and the kernel are Basalt's (robatum, 27 December 2026), where it runs only with every expert in VRAM. Here it also runs when some experts are in RAM.

RTX 4090, DFlash 2 drafts, int8 K/V, greedy, tok/s, the median of three runs of one start each, 2 January 2027:

| Agent-Venus 19 GiB pack, LoRA stack, `--ablate`, vision, `--max-context 524288`, `--reproducible` | off | on |
|---|---:|---:|
| Short code | 581 | 610 |
| Long code, 2,500 tokens | 456 | 476 |
| JSON | 484 | 506 |
| Story | 241 | 261 |

All four answers were the same with it on and off. Without `--reproducible` the placement of the experts follows measured times, and an expert that runs on the CPU rounds differently, so two runs can differ with or without it.
With every expert in VRAM (Agent-Venus 15 GiB, no add-ons, 128K context, two starts each): 627 to 654, 594 to 623, 541 to 572 and 251 to 277, the same answers.

`--exp read_ahead=0` turns it off, `=1` keeps it to windows with every expert in VRAM. RTX 50 cards start these loads by themselves and do not use it.

## Quality

| File | Size | Experts | KL, 13 texts | Same top token, 13 texts | KL, all 16 | Same top token, all 16 |
|---|---|---|---|---|---|---|
| `Qwen4-35B-A3B-XQ-EXL3-15GiB.xolotl` | 32.8 GB | 15.4 GiB | 0.039 | 94.4 % | 0.134 | 90.8 % |
| `Qwen4-35B-A3B-XQ-EXL3-19GiB.xolotl` | 36.7 GB | 19.0 GiB | 0.032 | 95.0 % | 0.130 | 91.3 % |
| Basalt's NVFP4 file | 34.4 GB | 16.9 GiB | 0.044 | 94.0 % | 0.151 | 90.2 % |

KL and top token against Q8_0 on our main engine, 32,752 positions of held-out text, all three files scored on this engine. Three of the 16 texts are agent transcripts that Q8_0 itself predicts badly; they
make up most of the average over all 16. Q8_0 on two different cards already differs by 0.087 there.

The uncensor file (`--ablate`) changes the model on purpose, so it moves away from Q8_0:

| Same test, 13 texts | KL, plain | KL, with the uncensor file | Same top token, plain | with it |
|---|---:|---:|---:|---:|
| 15 GiB | 0.039 | 0.051 | 94.4 % | 93.5 % |
| 19 GiB | 0.036 | 0.044 | 94.7 % | 93.8 % |

Over all 16 texts: 0.134 and 0.162 for 15 GiB, 0.134 and 0.154 for 19 GiB. All four runs kept 1,700 MiB of the card free; the 0.032 for the plain 19 GiB file in the table above was measured without that. 25 December 2026.

[Gauntlet](../../../../tools/gauntlet) v3-small, sampled at temperature 1.0, each run a score of 6, 25 December 2026. "Everything loaded" is the ablation file and the three fine-tunes above, `--max-context 524288`:

| | runs | mean | tasks solved | decode in the runs (tok/s) |
|---|---|---:|---:|---:|
| 19 GiB, everything loaded | 4.86, 4.81, 4.47, 4.97, 5.47, 4.50, 3.69, 4.73 | 4.69 | 25 of 48 | 396 |
| 15 GiB, everything loaded | 4.39, 4.79, 4.58, 4.85, 4.69, 4.36, 3.68, 4.89 | 4.53 | 22 of 48 | 441 |
| 19 GiB, plain model, 128K | 4.74, 4.41, 5.00 | 4.72 | 11 of 18 | 321-356 |
| 15 GiB, plain model, 128K | 4.01, 4.89, 3.83 | 4.24 | 8 of 18 | 353-378 |

The runs of one pack differ by more than the two packs do, so these scores do not separate them.

## A film and a picture in one prompt

Qwen4 points well at a picture alone. With a film in the same prompt, such as the last seconds of a screen beside its current screenshot, it often gives the right x and a wrong y. The test: a drawn
3440x1440 screen sent at 1536x643, 12 film frames beside it, "click the Save button in the Orders window" and the like, the answer on a 0 to 1000 scale, temperature 0.1, 96 targets a run, Swift, Sparkle and
Unbound loaded. 25 December 2026:

| | Right button | Clicks |
|---|---:|---:|
| Picture alone, 19 GiB pack | 92 % | 288 |
| Film beside it, 19 GiB pack, before | 57 % | 384 |
| Film beside it, 19 GiB pack, now | 78 % | 384 |
| Film beside it, Q8_0 on our main engine | 81 % | 192 |
| Film beside it, our 29 GB GGUF on our main engine | 85 % | 192 |

So most of the loss is the model's own. What was ours: the prompt path rounded the rows between the layers and the attention's K, V and q rows to BF16. A conversation that holds a picture or a film now reads its prompts with these
rows in FP32; one without keeps BF16. On text the two are equal: KL to Q8_0 over the 512 tokens after a 1,536-token prompt is 0.155 with BF16 and 0.167 with FP32 rows (two builds with BF16 rows: 0.160 and 0.155), and 105K tokens are read in 10.0 to 10.9 s either way.
`--exp prompt_fine=0` turns it off, `=1` uses it for text too.

One run of 96 clicks swings by about 10 points when it is repeated, so compare several. To click reliably, ask about the film in one request and point at the picture in another.

## Make a pack

```sh
python3 tools/convert/qwen4_exl3.py --base Qwen4-35B-A3B-NVFP4.basalt --exl3 DIR --out OUT.xolotl
```

`--base` is any `qwen4exp` pack; everything but its experts is copied byte for byte. `DIR` holds `experts.exl3` (the EXL3 records) and `exl3_experts.txt`
("layer expert offset bytes gate_k2 up_k2 down_k2 codebook", bitrates in half bits). Gate and up share a bitrate, down has its own: 1.5, 2, 2.5, 3, 3.5, 4, 5 or 6 bits.
The script decodes a sample of the experts from the finished pack and compares them with their records.

## Tests

`exl3_mixed_parity` (`cmake --build BUILD --target exl3_mixed_parity`) runs groups of experts with different bitrates through the card's kernel and compares them with a double-precision reference.
