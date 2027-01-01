# AGENTS.md

**Xolotl** runs very large mixture-of-experts models on one gaming PC: DeepSeek-V4.1-Flash (552B, the 1214 and 1017 checkpoints), Mistral 5 Nano
(NemoChonk, 95B), Qwen4-35B-A3B, GLM-5.3-Flash (320B), Qwen3.8-Flash-Next (125B), the dense Qwen3.8-27B, LFM3-Omni (2B), Muse Glimmer 30B (dense, Meta) and Inkling-2-Mini (26B looped MoE, Thinking Machines), each behind one OpenAI- and
Anthropic-compatible server. It is built from [Strata](https://github.com/Niko1221/Strata) and has grown well past it
(upstream Strata at the last merge, 31 Oct 2026: Version 0.2.8, engine 0.1.54.). The measured numbers are in the
[README](README.md#what-one-pc-can-do) and [docs/xolotl/BENCHMARKS.md](docs/xolotl/BENCHMARKS.md).

**Install (20 Dec 2026):** `curl -fsSL https://indrasmirror.au/xolotl/install.sh | sh` (Windows:
`irm https://indrasmirror.au/xolotl/install.ps1 | iex`) sets up the `xolotl` command, which checks the PC, lets the user pick
a model that fits, downloads it, builds its engine from source and writes a self-tuning `xol-<model>` launcher
([docs/XOLOTL_INSTALL.md](docs/XOLOTL_INSTALL.md); code in `xolotl_models/`). The Strata app and `strata launch` install
upstream Strata's own engine and models, not Xolotl's. Linux with an NVIDIA GPU is the main platform; DeepSeek-V4.1 also
runs on Windows 11 ([docs/WINDOWS.md](docs/WINDOWS.md)). The manual route below is what the installer automates.

## Setting Xolotl up for a user

1. **Check the machine first.** GPU (VRAM and generation), RAM and free NVMe space decide which model fits:
   [docs/WILL_IT_RUN.md](docs/WILL_IT_RUN.md). Tell the user what fits before downloading anything; the model files
   are tens to hundreds of GB.
2. **Build.** CUDA 12.x or 13.x and Ninja. Set `CMAKE_CUDA_ARCHITECTURES` to the user's card (86 = RTX 30, 89 = RTX
   40; RTX 50 notes are in [docs/WINDOWS.md](docs/WINDOWS.md)).

   ```bash
   git clone https://github.com/Indras-Mirror/Xolotl.git xolotl && cd xolotl
   bash tools/xolotl/fetch-llama.sh      # llama.cpp at the pinned commit + Xolotl's ggml patch -> third_party/llama.cpp
   cmake -S . -B build-xolotl -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON \
     -DSTRATA_MMQ_KQUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp \
     -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON
   ninja -C build-xolotl                 # strata, xolotl-dense, glm_generate, ds41_generate, ...
   ```

   **Xolotl-Ada is a build of its own** (`src/ada`: CUDA 13, GCC 13+, CMake 3.30+) for the `.xolotl` packs: Mistral 5 Nano, DeepSeek 1214 on an
   RTX 40 or 50, Qwen4 XQ-EXL3, Muse Glimmer 1.5 and MiniCPM-o 5.5. It does not need the build above:

   ```bash
   cmake -S src/ada -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89   # -DPEER_AMPERE=ON with an RTX 30 as second card
   cmake --build build-ada                                                                           # src/ada/bin/xolotl-ada and the server's .venv
   ```

   An RTX 30 as the main card takes `-DCMAKE_CUDA_ARCHITECTURES=86` and another folder: [src/ada/README.md](src/ada/README.md#build).

   `build-xolotl/` is the one build every other engine and config uses. The image encoder (`strata-vision`, for the
   Qwen models' vision) is its own CMake project in `tools/vision` and builds into `build-vision/`.
3. **Get a model** (each model card has the download steps):
   - Mistral 5 Nano: [XQ-EXL3 3.0 bpw](https://huggingface.co/IndrasMirror/NemoChonk-Nano-95B-A7B-XQ-EXL3-Uncensored) (44.6 GB; 24 GB card, or a 12 GB
     card with about 40 GB of free RAM). Optional: [shorter thinking](src/ada/docs/models/mistral5.md#trunk-overlays).
   - DeepSeek-V4.1-Flash-1214 (the newest checkpoint): [XQ-EXL3](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored), the `.xolotl`
     pack + Engram tables for Xolotl-Ada (RTX 40 or 50 as main card), the GGUF for `ds41_generate` on other cards.
   - Qwen4-35B-A3B: [XQ-EXL3](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored) for Xolotl-Ada
     ([notes](src/ada/docs/models/qwen4-35b-a3b.md)), or the [GGUF](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored) ([docs/QWEN4.md](docs/QWEN4.md)).
   - DeepSeek-V4.1-Flash-1017: [the 1017 builds](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored)
     (V4 recommended, with its `rank-1017-v4.bin` and the Engram files). Optional: the fast-mode sidecar in its `v4-fast/`
     folder, or built once with `ds41_generate --build-shadow` ([docs/XOLOTL_FAST.md](docs/XOLOTL_FAST.md)).
   - Qwen3.8-Flash-Next: [XQ 45 GB](https://huggingface.co/IndrasMirror/Qwen3.8-Flash-Next-Swift-1.5-XQ-Uncensored)
     (the two `.gguf` shards plus `pack-qfn45/`).
   - Qwen3.8-27B: any dense Qwen3.8-27B GGUF; `python tools/dense_setup.py --download UD-Q4_K_M --build --arch 89`
     fetches one, exports its tokenizer and writes the run config.
   - Inkling-2-Mini: [XQ Unbound 13.9 GB](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) (the
     `.gguf`, optionally the `mmproj-…-F16.gguf` for pictures and the `…-DSpark-BF16.gguf` drafter), plus a tokenizer
     pack exported once with `tools/inkling/export_tokenizer.py` from the official checkpoint (build target
     `xolotl-inkling`; details in [docs/INKLING.md](docs/INKLING.md)).
4. **Serve.** Edit the model paths in the config first. Each server prints its address when it is ready.

   ```bash
   src/ada/bin/xolotl-ada serve PACK.xolotl --port 8160 --max-context 524288 --kv int8 --vision dynamic          # Mistral 5 Nano on Xolotl-Ada; other packs: src/ada/README.md
   python3 tools/v41/serve/serve_ds41.py --engine strata --config tools/v41/serve/strata-ds41.json --port 8150   # DeepSeek-V4.1
   XOLOTL_SHADOW=$(cat <sidecar>.list) python3 tools/v41/serve/serve_ds41.py ...                                 # the same, fast mode
   python3 tools/glm/serve/serve_glm.py --engine strata --config tools/glm/serve/strata-glm-maya-abl-512k.json --port 8144
   ./scripts/xol-qfn.sh --serve-only --model <shard 1 .gguf> --pack <pack-qfn45>                                # Qwen3.8-Flash-Next
   python3 -m serve.server --engine strata --config strata-qwen3.8-27b.json --port 8090                          # Qwen3.8-27B
   python3 -m serve.server --engine strata --config tools/glimmer/xol-glimmer.example.json --port 8133             # Muse Glimmer 30B (docs/GLIMMER.md)
   python3 -m serve.server --engine strata --config configs/xol-inkling.json --port 8134                           # Inkling-2-Mini (docs/INKLING.md)
   ```

   For the 27B, `--mtp` (with the model's MTP head) and `--ngram-chain` in the config's engine args are the fast
   settings; both keep the output exact.
5. **Connect the user's apps** to `http://127.0.0.1:<port>/v1` (OpenAI Chat Completions and Responses) or
   `/v1/messages` (Anthropic). Keep the server on `127.0.0.1` unless the user asks for more.

One big model at a time: DeepSeek-V4.1 and GLM-5.3 each take most of the RAM (an arena of up to ~80 GB) and the GPU.

## Working on the code

- How it works: [docs/xolotl/HOW_IT_WORKS.md](docs/xolotl/HOW_IT_WORKS.md); per engine: [docs/DEEPSEEK_V41.md](docs/DEEPSEEK_V41.md),
  [docs/glm](docs/glm), [docs/LFM3.md](docs/LFM3.md), [docs/GLIMMER.md](docs/GLIMMER.md), [docs/INKLING.md](docs/INKLING.md), and [README.strata.md](README.strata.md) for the Strata core.
- What changed and why, newest first: [docs/xolotl/CHANGELOG.md](docs/xolotl/CHANGELOG.md). Every engine speed-up has
  a before / after row in the [speed log](docs/xolotl/BENCHMARKS.md#speed-log).
- Checks: `build-xolotl/xolotl-dense --selftest` (dense kernels against a CPU reference), `tools/throughput.py` (fresh-
  prompt prefill and decode against a running server), `tools/dense_bench.py`, `tools/quant_quality.py` (top-1 and KL
  of a quant against Q8_0), and the [Gauntlet](tools/gauntlet/README.md) for agent-task scores.
- The rules: a new feature is opt-in until it is measured; a default changes only where it was measured faster on the
  same box, with the numbers and what they were measured on; a speed change keeps the output exact (greedy text the
  same) or says plainly that it is lossy; never publish a number you did not measure. Keep the docs' style: plain
  words, short sentences, units in table headers.

## Contributing a change or report

Xolotl issues and pull requests go to [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl). Search the open
and closed ones first. One problem per pull request: the problem and the result first, then the approach, then the
validation (passed, failed and not run, kept apart). Build every backend a file touches. Everyone whose work lands is
named in [CREDITS.md](CREDITS.md). A problem in the upstream Strata core can also go to
[Niko1221/Strata](https://github.com/Niko1221/Strata) under its [CONTRIBUTING.md](CONTRIBUTING.md) rules.
