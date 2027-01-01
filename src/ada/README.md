# Xolotl-Ada: one engine for Mistral 5 Nano, DeepSeek V4.1, Qwen4-35B-A3B and MiniCPM-o on RTX 30 and 40 cards

`xolotl-ada serve PACK.xolotl` reads the model from the pack. The main card is an RTX 40 (`sm_89`) or an RTX 30 (`sm_86`, a build of its own). It runs alone, or with a second
card that helps by holding experts: any RTX 30 or RTX 40 card (`sm_80`, `sm_86`, `sm_89`; a 3060, a 3090 ...). Measured on a 4090 with a 3060 as the helper.

| Model | State |
| --- | --- |
| **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B) | our XQ-EXL3 mixes and the original MXFP4 experts, MTP drafting, vision, run-time ablation, up to 1M context |
| **DeepSeek V4.1 Flash** | our [XQ-EXL3 1214 mix](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored) (experts in EXL3, Q2_0, Q3_K and MXFP4 side by side), DSpark drafting, vision, run-time ablation, 512K context; upstream's packs |
| **Qwen4-35B-A3B** | our [XQ-EXL3 packs](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored) (a bitrate per expert), Basalt's packs, DFlash 2 drafting, vision, one card. [Notes and speeds](docs/models/qwen4-35b-a3b.md) |
| **Muse Glimmer 1.5 30B** | our [XQ-EXL3 file](https://huggingface.co/IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored) made into a pack, or a Q4_K_M GGUF, DFlash 2 drafter, pictures ([how](../../docs/GLIMMER.md#on-xolotl-ada)) |
| **MiniCPM-o 5.5** (early) | our [XQ-EXL3 files](https://huggingface.co/IndrasMirror/MiniCPM-o-5.5-XQ-EXL3-Uncensored), 18 and 16 GB. It hears, sees and speaks at the same time while it also answers text requests, 262K context. [How](docs/models/minicpm-o-5.5.md) |

RTX 30 as the main card, the Flash-422B model and Mistral's own safetensors: [`src/mistral5_hf`](../mistral5_hf/README.md).

## Speed (Nano)

Nano XQ-EXL3 3.0 bpw, 512K context, int8 KV, MTP drafts, ablation and vision on. Ryzen 7 5700X, RTX 4090 (PCIe 4.0 x16), RTX 3060 (PCIe 3.0
x4), 22 Dec 2026, one run each, 300 tokens generated:

| Prompt | 4090 + 3060: prompt / decode | 4090 alone: prompt / decode |
| ---: | ---: | ---: |
| 7.0K | 4,794 / 133 tok/s | 4,623 / 76 tok/s |
| 18.8K | 5,353 / 152 tok/s | 5,355 / 99 tok/s |
| 73.9K | 6,165 / 150 tok/s | 6,163 / 106 tok/s |

**One RTX 3060 12GB, nothing else** (1 Jan 2027): the same pack at 320K context with about 36 GB of RAM. The card holds the dense layers, the context and
the most used experts, the Ryzen 7 5700X computes the others. One run each (writing: two), a ComfyUI running beside it on the 4090:

| Prompt | Before | Now |
| ---: | ---: | ---: |
| 420 tokens | 11.7 s | 2.0 s |
| 960 tokens | 12.1 s | 3.0 s |
| 3.7K | 13.3 s | 6.8 s (551 tok/s) |
| 11.9K | about 35 s (from its 340 tok/s) | 16.8 s (708 tok/s) |
| Writing, six replies of 260 tokens | 33 tok/s | 39-40 tok/s |

How to start it, and what it does with less RAM: [one 12 GB card](docs/models/mistral5.md#one-12-gb-card).

## Speed (DeepSeek V4.1 Flash 1214)

552B parameters, our XQ-EXL3 mix (127 GiB of experts), 512K context, FP8 caches, DSpark drafts, ablation and vision on, `--route-prior 0.7` and
[Xolotl Direct](../../docs/XOLOTL_DIRECT.md) on (`XOLOTL_NVME_DIRECT=512 XOLOTL_NVME_DECODE=96`, card to card). One PC, 110 GB of usable RAM, pack on a PCIe
4.0 NVMe drive, RTX 4090 + RTX 3060 (PCIe 3.0 x4), **24 Dec 2026**:

| Prompt | Prompt / decode | Next turn (~190 to 220 new tokens) | 22 Dec 2026 | Our engine before it (`ds41_generate`) |
| ---: | ---: | ---: | ---: | ---: |
| 7.3K, first request | 1,066 / 56 tok/s | about 2 s | 806 / 29.9 tok/s, 2.6 s | 248 / 15.2 tok/s, 4.5 s |
| 19.7K | 1,959 / 65 tok/s | about 2 s | 1,226 / 37.4 tok/s, 2.4 s | 728 / 27.2 tok/s, 4.4 s |
| 37.2K | 2,267 / 62 tok/s | about 2 s | | |

Reading: mean of two runs. Writing: 300 tokens a run, mean of three runs for the first two rows and two for the last; it differs from run to run (54 to 59, 59 to 72 and 61 to 63 tok/s). The replies
are code; a short story, measured earlier on 24 Dec, came at 44 tok/s.

**Long prompts are read a faster way that changes the answers a little.** They are read up to 24,576 tokens at a time, and the Engram layer's product is rounded to BF16. On a text that is hard to
predict the KL to the older way is 0.013, two runs of the older way differ by 0.0105 from each other, and the loss on the text is the same. `XOLOTL_PROMPT_CHUNK=16384 XOLOTL_ENGRAM_CUBLAS=0` in front of
the command turns both off: the same prompts then read at 1,072, 1,573 and 1,948 tok/s. [Numbers](https://github.com/Indras-Mirror/Xolotl/blob/main/src/ada/docs/models/deepseek41.md#long-prompts).

### What changed on 24 Dec

Each step was measured against the build before it, so the numbers in this section are older than the table above.

**Fixed: a freeze with drafting off.** With `--spec 0` a one-shot run could hang after a long prompt, before the first token, with the main card at 100 %. CUDA loads a kernel at its first launch
and may wait for the card to finish first; the card was waiting for the program. The first launch now goes out with nothing to wait for. The same 40K prompt froze 3 times out of 3 before and ran 4 times out of 4 after.

**Long prompts in wider chunks:** nearly all experts cross the link once per chunk, so fewer chunks are faster. When the pack is all EXL3 and one card computes it, a prompt is read up to 24,576
tokens at a time instead of 16,384, and the Engram layer's keys and values come from one BF16 product. What this does to the answers, and how to turn it off:
[numbers](docs/models/deepseek41.md#long-prompts).

**24 Dec, about 1.3x faster decode:** the bus now takes a share of the RAM experts the CPU used to compute alone. The `--route-prior`
speeds below are from before that. The same chats before / after, 300 to 350 tokens each, sampled, one run:

| Chat | Before | After |
| --- | ---: | ---: |
| A question about a 4K file, and the next turn | 41.2, 41.6 tok/s | 48.9, 51.9 tok/s |
| Three turns at 9K | 35.0, 41.4, 38.5 tok/s | 51.0, 54.5, 48.7 tok/s |
| A short story | 27.4 tok/s | 38.2 tok/s |

**24 Dec, a new message is read sooner:** the CPU computes the RAM experts that only a few tokens of the prompt need, so they no longer cross the
4090's link, which is what a prompt waits for. Seconds to the first token, two texts, one run each:

| New tokens in the message | Before | After |
| ---: | ---: | ---: |
| 176 | 2.64 | 2.04 |
| 474 | 3.45 | 2.81 |
| 680 | 3.98 | 3.46 |
| 2,050 | 5.23, 5.34 | 5.05, 5.07 |
| 4,150 | 7.26 | 6.89 |
| 6,087 and 8,174, first request | 8.39, 9.87 | 7.99, 10.06 |

**24 Dec, writing about 7 % faster:** the 4090 keeps the experts the text used in the last few dozen tokens (before: counts over hundreds of tokens), and the
best guesses for the next layer cross the link while the layer before still computes. The same two chats of seven answers through the server, greedy, 1,813 tokens each:

| | Before | After |
| --- | ---: | ---: |
| Chat 1 | 54.3 tok/s | 59.2 tok/s |
| Chat 2 | 57.7 tok/s | 60.3 tok/s |
| 900 given tokens in windows of 4 | 58.2 ms a window | 48.9 ms a window |

The answers do not drift further from the model for it: on those 900 tokens, KL against the same quant without `--route-prior` is 0.071 (0.075 before), the
same top token in 91.9 % of the places (91.7 % before).

**24 Dec, long prompts 1.4x faster:** with a helper card in a slow slot (here a 3060 on PCIe 3.0 x4) the 4090 was idle for almost half of a long prompt, waiting
for the rows the 3060 computes. Now the helper's experts of the next layer are copied to RAM while the layer before runs, and the 4090 computes them itself.
Pictures no longer cut a prompt into pieces either.

| | Before | After |
| --- | ---: | ---: |
| 40,000 tokens, one prompt, same tokens out | 27.6 s (1,450 tok/s) | 18.9 s (2,115 tok/s) |
| First message of a chat, 9.7K / 11.4K tokens | 9.8 / 10.0 s | 7.8 / 8.6 s |
| 4K tokens with three pictures, first request | 18.6 s | 9.2 s |
| Six chat turns with 0.4K to 3.2K new tokens, two chats | 24.5, 23.9 s | 23.3, 23.2 s |

Short messages gain little: they wait for the 4090's own link.

**24 Dec, a better drafter in the same room:** [`drafter/DSpark-1214-192x2bit.gguf`](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored/tree/main/drafter)
keeps 96, 64 and 32 experts in the drafter's three stages instead of 32 each, stored at 2 bits (EXL3) instead of 4. Tokens a pass when all five guesses are
checked, on recorded text that was not used to make it:

| Drafter | Experts in VRAM | Agent work | Code | Story |
| --- | ---: | ---: | ---: | ---: |
| in the pack, 32 a stage | 1.7 GB | 2.98 | 3.58 | 1.83 |
| **192 experts at 2 bits** | **1.6 GB** | **3.60** | **3.79** | **1.88** |
| all 384 at 4 bits | 6.8 GB | 3.61 | 3.80 | 1.91 |

The gain in tok/s is smaller, because the server picks how far to guess and mostly guesses two to four tokens. Old against new, 350 tokens each, two runs:

| | Old drafter | New drafter |
| --- | ---: | ---: |
| Five chats (code, next turn, story, two agent turns), all together | 53.0 tok/s | 54.4 tok/s |
| A real session at 79K to 86K of context (3 answers) / at 86K to 95K (7 answers) | 51 tok/s | 56 tok/s |

Runs of one drafter differ by up to 15 %, and the two sessions were different work. The speeds are from this drafter after a further 2,000 training steps on our
own chats, which stay private; that version guesses about 1 % better on the held-out text. In that session, before the faster long prompts above, a first prompt of 86K tokens took 65 s to
read, and messages of 1,000 to 2,300 tokens 3.3 to 5.2 s.

Start the server with `XOLOTL_DRAFTER=<path>/DSpark-1214-192x2bit.gguf` in front (`xolotl setup` does that by itself). How it is made: [tools/draft_train](../../tools/draft_train/README.md).

With 16 GB less RAM for experts, measured before the change, the same messages took 22 to 45 % longer.

A real session on the same PC, 11 answers while the context grew from 11K to 41K, same settings:

| | |
| --- | ---: |
| Decode, all answers together | 57 tok/s (47 to 75) |
| Drafts accepted | 66 to 87 % |
| First prompt, 11.1K tokens | 15.1 s (737 tok/s) |
| Next turns with 3.7K to 6.1K new tokens | 5.6 to 7.5 s (660 to 880 tok/s) |
| Next turns with 0.5K to 0.6K new tokens | 3.0 to 3.4 s |

A turn has a fixed cost of about 2.5 to 3 s, because its experts have to reach the cards whatever its length, so short turns read at a lower tok/s.

Without NVMe direct (it needs kernel modules and is off by default) the same engine reads the 19.7K prompt at about 1,110 tok/s and writes about as fast.

`--route-prior` makes the router prefer experts a card already holds. It is faster and moves the output away from the original model as it goes up. Against
DeepSeek's own API on 15 prompts (teacher-forced continuations, mean of the prompts). Speeds: four 300-token replies to one-sentence questions, and 60-token replies in a
ten-turn chat, one run each. Our previous engine ran with the 1.0 setting:

| `--route-prior` | Same top token | KL (API top 20) | Long replies | Short replies in a chat |
| ---: | ---: | ---: | ---: | ---: |
| off | 92.6 % | 0.126 | 15 tok/s | |
| 0.3 | 92.3 % | 0.150 | | |
| 0.5 | 91.1 % | 0.191 | 26 tok/s | 55 tok/s |
| **0.7** | 90.1 % | 0.272 | 30 tok/s | 63 tok/s |
| 1.0 | 85.4 % | 0.425 | 37 tok/s | 90 tok/s |

0.7 is what our own launcher uses. `--route-prior` is off unless you give it.

The experts that fit neither in VRAM nor in RAM are read from the drive while it runs, so keep the pack on NVMe.

## Build

This folder is a CMake project of its own (CMake 3.30+, Ninja, GCC 13+, CUDA 13). From the top of Xolotl:

```sh
cmake -S src/ada -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_AMPERE=ON
cmake --build build-ada              # src/ada/bin/xolotl-ada, and src/ada/.venv for the server
```

For an RTX 30 card as the main card (Ampere, `sm_86` — e.g. RTX 3060 / 3090; E4M3 FP8 paths run on FP16 tensor cores and cold experts spill to RAM):

```sh
cmake -S src/ada -B build-ada-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DXOLOTL_BIN_DIR=$PWD/src/ada/bin-sm86
cmake --build build-ada-sm86 --target xolotl
```

Optional, Linux only: `-DXOLOTL_DIRECT=ON -DXOLOTL_DIRECT_NVSRC=<open-gpu-kernel-modules of your driver version>` lets the NVMe drive write experts straight into
VRAM and two cards reach each other's memory. Needs the kernel modules in `kernel/xolotl-direct`; steps, numbers and safety:
[docs/XOLOTL_DIRECT.md](../../docs/XOLOTL_DIRECT.md).

or `cmake --build build --target xolotl-ada` in a Xolotl build folder, which runs the same two steps. Leave `-DPEER_AMPERE=ON` out without
an RTX 30 card.

In a public checkout, leave `BUILD_TESTING` off (the default). The full suite needs files missing from this tree,
including `tests/platform/memory_test.cpp`. If you enabled it, rerun the configure command with `-DBUILD_TESTING=OFF`.
You can still run the [Windows file and memory checks](#windows-file-and-memory-checks) and the [EXL3 parity checks](#exl3-parity-checks).

## Run

```sh
src/ada/bin/xolotl-ada serve PACK.xolotl --port 8160 --max-context 524288 --kv int8 --vision dynamic
```

- `--gpu 0,1 --gpu-mode peer`: a second card holds experts. Where RAM has room, prompts read those experts from a RAM copy instead of
  over the second card's link.
- `--route-prior X` (DeepSeek, Nano): see the table above; for Nano [its page](docs/models/mistral5.md#one-12-gb-card). `XOLOTL_NVME_DIRECT=512 XOLOTL_NVME_DECODE=96` (DeepSeek) and `XOLOTL_CARD_LINK`: [Xolotl Direct](../../docs/XOLOTL_DIRECT.md).
- Experts read from the drive (a pack bigger than RAM): the bus copies its share of the RAM experts to the card while the CPU computes the rest.
  `XOLOTL_BUS_BESIDE_FILE=0` leaves them all to the CPU, as before 24 Dec.
- Prompts of an EXL3 pack on one main card: the CPU takes a share of the RAM experts beside the link. `XOLOTL_PROMPT_CPU=0` turns it off; the value
  is the CPU's time against the link's (default 1.0, more did not help).
- The `time=` part of a reply's closing line in the server log says what the reply waited for: the main card, the CPU, the second card, the drive.
- `XOLOTL_DRAFTER=FILE` (DeepSeek): another DSpark drafter than the pack's, also one that holds only some of its experts or has them at 2 bits.
- `--ablate FILE`: an ablation sidecar (ABLQ, ABL2 or ABL3), applied while the engine runs. Nano and DeepSeek also take `FILE:SCALE`.
- `XOLOTL_STEER=FILE[:SCALE]` (DeepSeek): [Xolotl Focus](docs/models/deepseek41.md#xolotl-focus-shorter-thinking), shorter thinking.
- `XOLOTL_TRUNK=FILE[,FILE]` (Mistral 5 Nano): [trunk overlays](docs/models/mistral5.md#trunk-overlays), a fine-tune or a LoRA over the pack.
- `--spec N`: rows a decode window may hold with the MTP drafter (default 4, 1 for no drafts).
- APIs: OpenAI chat completions and responses, Anthropic messages. More: [Nano](docs/models/mistral5.md), [DeepSeek](docs/models/deepseek41.md), [Qwen4](docs/models/qwen4-35b-a3b.md),
  [all options](docs/configuration/index.md).

## Packs

```sh
.venv/bin/python tools/convert/convert.py --help             # Mistral's checkpoint -> an MXFP4 pack
.venv/bin/python tools/convert/mistral5_exl3.py --help       # that pack + EXL3 experts -> a mixed pack
.venv/bin/python tools/convert/deepseek41_exl3.py --help     # DeepSeek V4.1: our XQ-EXL3 GGUF + sidecar -> a pack
.venv/bin/python tools/convert/qwen4_exl3.py --help          # Qwen4: a qwen4exp pack + EXL3 experts -> a mixed pack
```

A mixed pack lists each expert's own format (`experts.layout` v8).

## Windows file and memory checks

These four CPU tests check file reads, read-ahead, memory planning and the RAM guard. They need no model or running server.
After a [Release build with Ninja](#build), open an x64 Developer PowerShell for Visual Studio 2022 at the repository root.
Set `$build` to the Ada build folder containing `core.lib` and `platform.lib` from the same revision.

```powershell
$build = '.\build-ada'
New-Item -ItemType Directory -Force .\build-platform-tests | Out-Null
foreach ($test in 'file_reads_land_test', 'file_ahead_test', 'plan_memory_test', 'ram_guard_test') {
    $out = ".\build-platform-tests\$test"
    cl.exe /nologo /std:c++20 /utf-8 /EHsc /O2 /MT /DNDEBUG /Isrc\ada\include /Isrc\ada\src `
        "src\ada\tests\platform\$test.cpp" "/Fo$out.obj" "/Fe$out.exe" `
        "$build\core.lib" "$build\platform.lib" advapi32.lib psapi.lib dxgi.lib
    if ($LASTEXITCODE) { throw "Could not build $test" }
    & "$out.exe"
    if ($LASTEXITCODE) { throw "$test failed" }
}
```

Each test prints `ok` or `OK` on success.

## EXL3 parity checks

These programs generate their own inputs and compare the CPU and GPU results against a double-precision reference.
The gateless check also covers the prompt path. Both need a CUDA GPU. Neither needs a model pack.

After [configuring with Ninja](#build) and the default models, run these commands from the repository root.

```sh
cmake --build build-ada --target exl3_gateless_parity exl3_mixed_parity
./build-ada/exl3_gateless_parity
./build-ada/exl3_mixed_parity
```

Each prints `all passed` on success. If you set `XOLOTL_MODELS`, `mistral5` provides `exl3_gateless_parity`
and `qwen4exp` provides `exl3_mixed_parity`.

## Origin and licence

Built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) at `349ca9f799`, the RTX 40 fork of
[Basalt](https://github.com/jesdga95/basalt) (MIT; [LICENSE](LICENSE), [third-party licences](THIRD_PARTY_LICENSES)). The Qwen4 code is Basalt-Ada's of 24 December 2026
(`6ba3be40ce`). Only what these four models need is here. Names are Xolotl's; packs written by Basalt's own converter still open. Xolotl added: per-expert mixes of EXL3 and MXFP4 on the card, a second card and the CPU, the trellis-to-MXFP8 prompt path, run-time
ablation, and the RAM copy of a second card's experts.
