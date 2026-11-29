# src/hy4f - Xolotl-hy4: the Hy4-flash engine, built from Project Maya's hy4f (MIT)


**Xolotl-hy4** (binary `xolotl-hy4`, CMake option `XOLOTL_BUILD_HY4F`) is Xolotl's name for this engine; the code
comes from Project Maya and keeps their credit (CREDITS.md, LICENSE here).
Imported from **Project Maya** (`alesha-pro/project-maya`, branch `hy4-flash`, MIT), worktree
`/media/Crucial1TB/ext-src/project-maya-hy4` at commit `4c7cc48` ("hy4f: fall back to writable pinned
RAM when read-only Engram pinning is unsupported"), engine version v1.1.66 (2026-11-29).  Engine files
are unmodified except the type-table split described below; nothing under this directory is original to
Xolotl.

## Licence

Maya carries its MIT text once, at the repository root, with **no per-file notice headers** (the engine
files open with a `// src/hy4f/<file>` line only).  The faithful equivalent here is the same MIT text at
`src/hy4f/LICENSE` (Copyright 2026 Peasant Smith and the Project Maya contributors; Copyright 2026
Niko1221 and the Strata contributors) covering every file in this directory.  Xolotl itself is
Strata-derived, so the trees share lineage.  `CREDITS.md` names the upstreams; the model weights'
licence (Tencent Hy 1.0) is separate and governs any published quant.

## Layout decision (src/hy4f/ rather than tools/hy4f/)

The DeepSeek-V4.1 engine, the other unmodified Maya import, lives in `src/dsv41/` with its own
`STRATA_BUILD_DSV41` target; a whole engine belongs under `src/`, not `tools/` (which holds the
`tools/v41/engine` glue programs and benchmarks built around the libraries).  `src/hy4f/` follows that:
the engine sources sit beside `src/dsv41/`, and `XOLOTL_BUILD_HY4F` (in the top-level `CMakeLists.txt`)
is the switch, sibling to `STRATA_BUILD_DSV41`.  No symbol is shared with `strata_kernels` today because
the engine target is not yet linked (below).

## Hy4-port A1: the type table

`row_bytes()`/`block_elems()`/the `T_*` ids were moved out of `hy4f.cu` into the CUDA-free
`hy4f_row_bytes.hpp` so they can be unit-tested, and the four expert types an XQ file carries were added:

| id | type | block bytes | block elems |
|---:|---|---:|---:|
| 19 | IQ1_S | 50 | 256 |
| 20 | IQ4_NL | 18 | 32 |
| 23 | IQ4_XS | 136 | 256 |
| 29 | IQ1_M | 56 | 256 |

Before this, the loader threw `hy4f: unsupported tensor type` on the first expert tensor of those types.
The group is checked against ggml by `tests/hy4f/hy4f_row_bytes_test.cpp` (CPU only).

## Status: the engine binary is gated on the kernel-compat slice

`XOLOTL_BUILD_HY4F` defaults ON for CUDA builds, but the `maya-hy4f` target is defined only when
`XOLOTL_HY4F_COMPAT=ON`.  hy4f compiles against Maya's `strata_kernels` API, and Xolotl's copy has
diverged.  Linking against **our** ggml (the fetched llama.cpp at the pin in
`third_party/ggml/VERSION.txt`, with `tools/xolotl/ggml/xolotl-ggml.patch`) is fine - hy4f only uses
ggml's type ids, block layouts, `ggml_row_size` and the CPU traits, all unchanged; Maya's own
`T_F8 = 43` is a private Engram marker outside ggml's range (`GGML_TYPE_COUNT == 43`) and is read raw.
The blocker is the kernel/engine API, not ggml:

| hy4f calls (= Maya's `strata::kernels` / `strata::prefill::mmq`) | Xolotl's strata_kernels |
|---|---|
| `native_expert_grouped(L, grp, start, n_groups, dst, tok, cap_g, cap_e, xq, scratch, out, stream, clamp)` returns `bool` | different signature: `(…, stream, grid_groups, lora)` returns `void`; clamp is a layout field |
| `hy4_iq_supported`, `hy4_iq_grouped` (tuned IQ2 1536-wide grouped kernels) | absent |
| `native_q3_k_mmvq_grouped`, `native_q4_k_mmvq_grouped{,_mp,_repeated}`, `native_{q3_k,q4_k}_mmvq_ids_loop` | absent (Q3_K/Q4_K grouped + per-id MMVQ) |
| `router_sigmoid` | absent (Xolotl has `native_router`, different contract) |
| `strata::prefill::mmq::Context::run_glu`, `mmq::IDS_PAD` | absent (`Product`, `q8_bytes`, `iota`, `run` are compatible) |
| `strata::kernels::cpu::native_{gu,down}_rows_split` | absent (Xolotl has `native_{gu,down}_rows`, not `_split`) |

So the next slice is an adapter: port those five kernel families from Maya (MIT) into `strata_kernels`
under a `hy4f`-scoped namespace, or add a thin `src/hy4f/hy4f_xolotl_glue.{hpp,cu}` that maps hy4f's
calls onto Xolotl's.  `reports/hy4-port-a1.md` records this with file:line evidence and the A0/A2 GPU
gate the conductor runs once the engine links.
