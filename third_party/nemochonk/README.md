# nemochonk (vendored Strata NemoChonk engine)

Native engine for Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview, 95.2B total / 6.7B active:
hybrid GDP linear attention + DSA sparse MQA + 512-expert latent MoE + MTP + Pixtral vision).

Vendored from **Niko1221/Strata** (MIT), `engine/src/nemochonk`, upstream version 0.2.35, commit `1503ce9f3`
(2026-12-19). `NOTICE.md` (upstream `engine/src/nemochonk/NOTICE.md`) and `LICENSE` (upstream root, MIT) stay
with the copy. The `.cu`/`.cuh`/`.inc` files under `engine/` are verbatim copies; nothing in them was edited.

## Layout

`engine/` mirrors the upstream `engine/` subtree just enough for the files to keep their relative
includes (`../image/vae/safetensors_lite.hpp`, `../nc_pdl.cuh`, `third_party/stb/stb_image.h`,
`strata/...` headers):

- `engine/src/nemochonk/nc_*` - base engine (`strata-nemochonk`): `nc_engine.cu` (GDP/DSA/MoE/MTP forward,
  safetensors + GGUF loaders, CUDA graph buckets), `nc_kernels.cu` / `nc_kquant_kernels.cu`, CPU MXFP4/K-quant
  expert engine (`nc_cpu_mxfp4*`), `nc_main.cpp` (CLI, `--bench`, `--serve`, OpenAI HTTP), `nc_http_server.hpp`,
  `nc_tekken.hpp` tokenizer, `nc_mmproj.hpp` (Pixtral vision from an `mmproj` GGUF), `nc_safetensors.hpp`,
  `nc_gguf.hpp`, `nc_config.hpp`, `nc_unit_test.cpp`.
- `engine/src/nemochonk/ncx/` - fast engine (`ncx`): `.strata` v3.1 pack reader (`ncx_pack.*`), pool-mode
  expert cache with copy/compute overlap, DMTP-5 speculative decoding with GDP rollback, vision
  (`ncx_vision*`), CPU routed experts (`ncx_cpu_expert*`), serve (`ncx_serve.inc`).
- `engine/include/strata/{quant/sk_codecs.hpp,kernels/dp4a.hpp,spec/suffix_drafter.hpp}` +
  `engine/src/{quant,spec,image/vae}/...` - the four engine-tree dependencies the nemochonk sources include
  (S_K codec tiers, dp4a guard, the newer `SuffixDrafter` API used by `nc_engine.cu`, `safetensors_lite`).
- `engine/third_party/zstd-dec` - the zstd decoder used by `ncx_pack.cpp` / `ncx_sm86_stats.cpp`.
- `engine/third_party/stb/stb_image.h` - image file loading for `nc_mmproj.hpp` / `ncx_vision_img.cpp`.

Not vendored: upstream `engine/src/nemochonk/{hip,sycl,pack}` (AMD/intel backends and the optional pack
libraries), upstream's own `CMakeLists.txt` (replaced by the one here, CUDA lane only), and the rest of the
Strata engine tree.

## Build

`-DXOLOTL_BUILD_NEMOCHONK=ON` (default OFF, so the main build and its configure are unchanged). Needs native
NVIDIA CUDA (`-DSTRATA_ENABLE_CUDA=ON`, no HIP) and sm_80+.

Targets: `xolotl-nemochonk` (upstream `strata-nemochonk`), `xolotl-ncx` (upstream `ncx`),
`xolotl-nc-unit-test`, `xolotl-ncx-cpu-expert-test`, `xolotl-ncx-vision-test`.

```
cmake -S . -B build-xolotl -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp -DCMAKE_CUDA_ARCHITECTURES=89 -DXOLOTL_BUILD_NEMOCHONK=ON
ninja -C build-xolotl xolotl-nemochonk
```

`xolotl-nemochonk --model <dir>` reads HF safetensors (`params.json` + `*.safetensors` + `tekken.json`) or a
GGUF directly; `--mtp 1` drafts with the MTP head that ships inside the same checkpoint. Vision needs a
separate CLIP/Pixtral `mmproj` GGUF (`--mmproj`), not the checkpoint's `vision_encoder.*` tensors.
`xolotl-ncx` reads `.strata` v3.1 packs (built by Strata's release tooling, not by this tree).
