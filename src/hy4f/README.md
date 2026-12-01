# src/hy4f - Xolotl-hy4: the Hy4-flash engine, built from Project Maya's hy4f (MIT)


**Xolotl-hy4** (binary `xolotl-hy4`, CMake option `XOLOTL_BUILD_HY4F`) is Xolotl's name for this engine; the code
comes from Project Maya and keeps their credit (CREDITS.md, LICENSE here).
Imported from **Project Maya** (`alesha-pro/project-maya`, branch `hy4-flash`, MIT), worktree
`/media/Crucial1TB/ext-src/project-maya-hy4` at commit `4c7cc48` ("hy4f: fall back to writable pinned
RAM when read-only Engram pinning is unsupported"), engine version v1.1.66 (2026-11-29).  Engine files
are unmodified except the type-table split described below and the two opt-in placement policies ported from Strata
PR #7120 ("Placement policies from Strata PR #7120" below); nothing else under this directory is original to Xolotl.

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

## Placement policies from Strata PR #7120 (sjl623), MIT - both opt-in, both default OFF

Two expert-placement policies were ported from **Strata PR #7120** (`sjl623/Strata`, head `f2420bc`, MIT,
"Copyright (c) 2026 Niko1221 and the Strata contributors"): `engine/src/hy4flash_gguf/cpu_split_fit.hpp` +
`engine/include/strata/hy4flash_gguf/pcie_model.hpp` + `window_supply.inc` `Balance`, and
`engine/include/strata/hy4flash_gguf/expert_heat.hpp` + `forward.cu:957-1195`.  Their logic was rewritten to this
engine's conventions; nothing is copied verbatim except the algorithm.  Placement only decides **where** an expert
runs, never what it computes, so with either env set the model output must stay bit-identical (the gate's dump check).

**`HY4F_SPLIT_FIT=1`** replaces the fixed `HY4F_PCIE_FRAC` / `HY4F_SINGLE_PCIE_GROUPS` share of an offload layer's
host experts that the device reads in place over PCIe (the rest go to the CPU lane).  Per layer and online, a
least-squares fit of the lane's own served span (`a + c*slots`, ridge and non-negativity as in their `PcieModel`)
meets a PCIe cost measured once at load as record bytes / a pinned host-to-device bandwidth probe, and the split is
the `k` host groups whose `max(lane, device)` time is smallest (their `pick`), heavy groups first.  The device side is
`g0 + k*pcie`, where `g0` is the measured ack-to-next-request gap (the device time the lane did not overlap) and
`pcie` the record bytes over the measured bandwidth; the model is honest about what it cannot see (see residuals).
`k` is `k_split_lane`'s mapped-groups argument, i.e. baked into each captured decode graph, so the fit is applied by
one re-capture of the shape set (`recapture_split()`); after that it keeps measuring and reports.  Needs
`HY4F_EXPERT_VRAM_MB`, `HY4F_CPU_LANE`, one GPU, non-hybrid experts and `HY4F_SHORT_GRAPH`; otherwise it prints why
and stays off.  `HY4F_SPLIT_FIT_OUT=<file>` writes the per-layer fit at exit and, pointed at an existing file (or
`HY4F_SPLIT_FIT_IN=<file>`), seeds the next run's `a`, `c` and `k` like `HY4F_EXPERT_PROFILE` does for placement;
`HY4F_SPLIT_EVERY=<n>` is the refit cadence in steps (default 8).

**`HY4F_HEAT=1`** replaces the `HY4F_EXPERT_ADAPT` swap weight: an exact online pick count per (layer, expert) that
halves every 100 processed tokens (their `ExpertHeat`) instead of `off_score`'s decayed picks with an age margin, and
admission needs the incoming host expert to beat the victim's heat strictly (hot-tier swaps keep their lead of 5).
The counts come from the same route-stat readback, so every routed pick counts - resident or host - exactly like a
miss-inclusive count in their `plan_slots`.  It implies `HY4F_EXPERT_ADAPT` (the swap window is the adapt one); turn
heat off to get the old hysteresis back.

Residuals.  (1) The device's per-layer expert time is not measurable from the host inside a captured graph without
a kernel change: the faithful `g` fit would need `k_split_lane`/`k_wait_lane` to write `clock64()`/`globaltimer`
into the lane mail so the host could read the device's actual span.  Today the split fit prices PCIe from a measured
memcpy bandwidth (an upper bound for kernel zero-copy reads) and a poll-quantised ack gap, so the chosen `k` is a
model, not a measured optimum; the kernel change is the next step and belongs to the conductor (kernel lane).
(2) The fit is applied by one re-capture, not continuously (also a kernel/parameter change: a device-resident
split table would remove it).  (3) `HY4F_SPLIT_FIT` is single-GPU only, like the fraction it replaces.

### Measured cost/acceptance telemetry and the cost-gated width (Strata draft_policy, Xolotl) - both opt-in

`src/hy4f/hy4f_spec_policy.hpp` ports **Strata draft_policy (Xolotl)** (MIT, Copyright (c) 2026 Niko1221 and the
Strata contributors): `src/spec/draft_policy.cpp`'s per-width cost EMA (`cost_ms`/`clamp_sample`/`observe`, a
running mean for the first samples), its probe rule (`kProbes`/`kStaleRounds`, `draft_policy.cpp:141-150`, #1252)
so a width is never priced out by an initial guess or one slow stretch, and `src/spec/controller.cpp`'s
`(1 + expected accepted) / cost(T)` with the per-position acceptance EMA (including its pull-down of positions past
a fully accepted window).  hy4f's own greedy draft margin (`hy4f.cu draft_margin`) enters position 0's estimate as
a prior through the same margin bins as `hy4f_draft_width.hpp`.  Both switches only choose how many rows are
verified; the tokens still come from the target's exact verify, so greedy output is unchanged with either on.

**`HY4F_SPEC_STATS=1`** prints, for every verify width T seen (1..8), one parsable line per request and a session
total at exit: `hy4f-spec T=<n> rounds=<r> ms=<mean verify ms> acc=<kept drafts per round> pos=<kept>/<reached>,..`
(position 1 is the first draft; `ms` is host `steady_clock` around the verify launch+sync).  A second line
`hy4f-spec-src tag=request|exit ...` carries the chooser's state (DraftWidth's margin bins, or the policy's
measured costs and acceptance).  `--serve` and `hy4f_main --dfly-k` both report.

## Shards without P2P: the exchange over mapped host memory (Xolotl)

The tensor-parallel exchange (all-reduce, attention combine, the sparse/full KV mirror copies) originally required
`cudaDeviceCanAccessPeer` both ways and threw `hy4f: no P2P between GPUs` otherwise, so a 4090 + 3060 pair (both under
the same PCIe host bridge, no P2P) could not run at all.  With `HY4F_EXCHANGE=host` (the default when the probe says
some pair lacks peer access) the receive areas and flags are `cudaHostAlloc(Mapped|Portable)` memory instead of VRAM,
and the kernels receive the `cudaHostGetDevicePointer` address: every GPU reads and writes them through PCIe, so the
push/flag protocol is unchanged.  `setup_peers` then skips `cudaDeviceEnablePeerAccess`, and the three
`cudaMemcpyPeerAsync` mirror restores stage through the driver with `cudaMemcpyDefault`.  Unified addressing on every
device is required and checked.  `HY4F_EXCHANGE=p2p` restores the old hard requirement (refuse without P2P).

`peers_signal_wait` gained a per-thread `__threadfence_system()` before its barrier: over mapped host memory the
payload stores are PCIe posted writes, so a CTA barrier alone does not publish another thread's stores system-wide
(the batch and decode push kernels already fenced per thread; this makes the plain path match them).

Measured 2 Dec 2026 on 4090 (24 GB, PCIe 4.0 x16) + 3060 (12 GB, PCIe 3.0 x4), Hy4-flash-XQ-60 + the IQ4_NL Engram
read with direct I/O, `--chunk 8192` (the default 57600-token prefill arena does not fit the 3060): it loads in 26 s
as 2 tensor-parallel shards and decodes at **9.6 tok/s (9.3 with 16 CPU threads) against 25.3 tok/s on the 4090
alone**. The per-layer all-reduce through host memory (42 a token) costs far more than the 3060's extra 12 GB of
residency returns: the path adds VRAM capacity, not speed. Known issue: the automatic probe can still pick P2P on
this pair and refuse with `no P2P between GPUs 0 and 1`; set `HY4F_EXCHANGE=host` explicitly.
The `hy4f_dec.inc` (MTP verify) allocations were converted the same way but are not runtime-exercised here: this GGUF
has no MTP layer, so `--spec` refuses with `--spec needs the MTP layer`.

**`HY4F_SPEC_POLICY=1`** replaces the fixed `DraftWidth::verify_cost` table `{0.29, 0.39, 0.45}` with the measured
per-T EMA normalised to T=1, and chooses the width maximising `(1 + expected accepted) / cost(T)`.  In `--serve` it
takes over the per-request k adaptation (`KCtl`) and `DraftWidth` on the MTP draft lambda; the width ramps up by
probing unmeasured widths while their expected rate at the guessed cost stays within 10 % of the best measured one
(at most 3 tries each), and a measured width unused for 300 rounds is re-measured.  Serve verifies at most four rows
(four `vt` slots), so it chooses within T <= 4 and always drafts d0 (a policy pick of one row still offers that
draft).  On `hy4f_main --dfly-k` it picks
k per round within the build's verify width: 5 drafts (6 rows) with `-DHY4F_DT6` defined for the host TU too,
otherwise 3 (4 rows); DFly2 itself requires the DT6 build.  The DFly2 path has no confidence head in our GGUF
loader (`hy4f_dfly.inc:58-75`), so the policy there uses costs and acceptance only, not a margin.

The unit test is CPU-only: `g++ -std=c++17 -O2 -I src/hy4f tests/hy4f/hy4f_spec_policy_test.cpp -o /tmp/t && /tmp/t`
(synthetic per-T costs/acceptances checking chosen widths, the probe ramp, the kProbes cap and the stale re-probe).
`~/.quetza-data/hy4-xq/s1-bench/spec-policy-arms.sh` is the (unrun) arms script against `hy4_speed.py`.
