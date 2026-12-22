# Xolotl-Ada: one engine for Mistral 5 Nano and DeepSeek V4.1 on RTX 40 cards

`xolotl-ada serve PACK.xolotl` reads the model from the pack. The main card is an RTX 40 series (`sm_89`); an RTX 30 card (`sm_86` / `sm_80`)
can help by holding experts.

| Model | State |
| --- | --- |
| **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B) | our XQ-EXL3 mixes and the original MXFP4 experts, MTP drafting, vision, run-time ablation, up to 1M context |
| **DeepSeek V4.1 Flash** | in progress: upstream's packs only. Our XQ-EXL3 1214 mix still runs on Xolotl's own DeepSeek engine (`tools/v41`) |

RTX 30 as the main card, the Flash-422B model and Mistral's own safetensors: [`src/mistral5_hf`](../mistral5_hf/README.md).

## Speed (Nano)

Nano XQ-EXL3 3.0 bpw, 512K context, int8 KV, MTP drafts, ablation and vision on. Ryzen 7 5700X, RTX 4090 (PCIe 4.0 x16), RTX 3060 (PCIe 3.0
x4), 22 Dec 2026, one run each, 300 tokens generated:

| Prompt | 4090 + 3060: prompt / decode | 4090 alone: prompt / decode |
| ---: | ---: | ---: |
| 7.0K | 4,794 / 133 tok/s | 4,623 / 76 tok/s |
| 18.8K | 5,353 / 152 tok/s | 5,355 / 99 tok/s |
| 73.9K | 6,165 / 150 tok/s | 6,163 / 106 tok/s |

## Build

This folder is a CMake project of its own (CMake 3.30+, Ninja, GCC 13+, CUDA 13). From the top of Xolotl:

```sh
cmake -S src/ada -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_AMPERE=ON
cmake --build build-ada              # src/ada/bin/xolotl-ada, and src/ada/.venv for the server
```

or `cmake --build build --target xolotl-ada` in a Xolotl build folder, which runs the same two steps. Leave `-DPEER_AMPERE=ON` out without
an RTX 30 card.

## Run

```sh
src/ada/bin/xolotl-ada serve PACK.xolotl --port 8160 --max-context 524288 --kv int8 --vision dynamic
```

- `--gpu 0,1 --gpu-mode peer`: a second card holds experts. Where RAM has room, prompts read those experts from a RAM copy instead of
  over the second card's link.
- `--ablate FILE[:SCALE]`: an ablation sidecar (ABLQ, ABL2 or ABL3), applied while the engine runs.
- `--spec N`: rows a decode window may hold with the MTP drafter (default 4, 1 for no drafts).
- APIs: OpenAI chat completions and responses, Anthropic messages. More: [Nano](docs/models/mistral5.md), [DeepSeek](docs/models/deepseek41.md),
  [all options](docs/configuration/index.md).

## Packs

```sh
.venv/bin/python tools/convert/convert.py --help             # Mistral's checkpoint -> an MXFP4 pack
.venv/bin/python tools/convert/mistral5_exl3.py --help       # that pack + EXL3 experts -> a mixed pack
.venv/bin/python tools/convert/deepseek41_exl3.py --help     # DeepSeek V4.1: our XQ-EXL3 GGUF + sidecar -> a pack (the engine side is in progress)
```

A mixed pack lists each expert's own format (`experts.layout` v8); `exl3_gateless_parity` (`-DBUILD_TESTING=ON`) checks the card's, the
CPU's and the prompt path's arithmetic against a double-precision reference.

## Origin and licence

Built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) at `349ca9f799`, the RTX 40 fork of
[Basalt](https://github.com/jesdga95/basalt) (MIT; [LICENSE](LICENSE), [third-party licences](THIRD_PARTY_LICENSES)). Only what these
two models need is here. Names are Xolotl's; packs written by Basalt's own converter still open. Xolotl added: per-expert mixes of EXL3 and MXFP4 on the card, a second card and the CPU, the trellis-to-MXFP8 prompt path, run-time
ablation, and the RAM copy of a second card's experts.
