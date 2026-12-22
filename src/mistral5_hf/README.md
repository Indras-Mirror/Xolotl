# xolotl-mistral-hf: Mistral 5 from the original checkpoint

For running Nano, use [`src/mistral5`](../mistral5/README.md): it is about ten times faster at reading prompts and two to three times at decode.
This engine stays for what that one does not do: Mistral's own safetensors without a conversion, Flash-422B, RTX 30 cards as the main card,
EXL3 sidecars (`--exl3`, `--trunk-x3`), and the calibration and logits dumps our quants are made with.

Native engine for Mistral 5 NemoChonk: Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview, 95.2B total / 6.7B active) and
Flash (NemoChonk-Flash-422B-A24B-Preview). The architecture is hybrid GDP linear attention + DSA sparse MQA + a 512-expert
latent-shortcut MoE + MTP, with a Pixtral vision tower.

## Binaries

| Target | What it is |
|---|---|
| `xolotl-mistral-hf` | The base engine. Reads the HF safetensors directory (or a GGUF) directly, MTP from the same files. CLI, `--bench`, `--serve` (Xolotl's engine line protocol for `serve/server.py`), `--port` (OpenAI HTTP+SSE). |
| `xolotl-mistral-fast` | The `.strata` v3.1 pack runtime: VRAM expert pool with copy/compute overlap, DMTP speculative decoding with GDP rollback, vision, CPU routed experts. |
| `xolotl-mistral-hf-test`, `xolotl-mistral-fast-cpu-expert-test`, `xolotl-mistral-fast-vision-test` | Unit tests (mostly GPU). |

Measured on one RTX 4090 (20 Dec 2026, Nano preview, HF safetensors, `xolotl-mistral-hf`): loads in 100-134 s with about 29 %
of the experts in VRAM and the rest in RAM (CPU AVX2). Prompt reading runs at 102 tok/s at 4K and 277 tok/s at 32K. Decode is
9.5-10 tok/s, or 14.6-15.8 tok/s with MTP (69-80 % of drafts accepted). Decode is bound by the experts that run on the CPU.

## Build

Off by default: configure with `-DXOLOTL_BUILD_MISTRAL_HF=ON`. Needs NVIDIA CUDA,
sm_80 or newer.

```
cmake --build build --target xolotl-mistral-hf xolotl-mistral-fast
build/src/mistral5_hf/xolotl-mistral-hf --info --model /path/to/NemoChonk-Nano-95B-A7B-Preview
build/src/mistral5_hf/xolotl-mistral-hf --model /path/to/NemoChonk-Nano-95B-A7B-Preview --chat "hello" --gen 128
build/src/mistral5_hf/xolotl-mistral-hf --model /path/to/NemoChonk-Nano-95B-A7B-Preview --bench --pp 4096,32768 --tg 128 --mtp 2
```

## Layout

- `nc_*`: the base engine. `nc_engine.cu` has the GDP/DSA/MoE/MTP forward, the safetensors and GGUF loaders and the CUDA graph
  buckets. `nc_kernels.cu` and `nc_kquant_kernels.cu` hold the kernels, `nc_cpu_mxfp4*` the CPU MXFP4/K-quant experts,
  `nc_main.cpp` the CLI and serve protocol, `nc_tekken.hpp` the tokenizer, `nc_mmproj.hpp` Pixtral vision from an mmproj GGUF.
- `ncx/`: the fast pack runtime (`ncx_pack.*` reader, expert pool, DMTP, `ncx_vision*`, `ncx_cpu_expert*`, `ncx_serve.inc`).
- `support/`: the engine-tree files these sources use: the S_K codec tiers (`quant/`), the suffix drafter (`spec/`),
  `image/vae/safetensors_lite.hpp`, and three headers under `support/include/strata/` that are on a PRIVATE include path, so they
  never shadow Xolotl's own `include/strata`.
- External: the zstd decoder in `third_party/zstd-dec` (BSD) and `stb_image.h` from `third_party/stb` (public domain).

## Origin and licence

Derived from the NemoChonk engine of Strata (Niko1221/Strata, `engine/src/nemochonk`, v0.2.35, commit `1503ce9f3`), MIT.
`LICENSE` and `NOTICE.md` stay with these files as the MIT licence requires. The CUDA kernels are unchanged from that release;
the build, layout and names are Xolotl's. Only the NVIDIA CUDA lane is included (no HIP/SYCL/Metal).
