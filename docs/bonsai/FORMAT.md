# Ternary Bonsai 2.5 27B — reverse-engineered weight format

**Artifact:** PrismML's `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`
(size 7,912,178,944 B, sha256 `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306`)

Reverse-engineered on 28-29 Nov 2026 by Claude Code for Xolotl. The engine side (how `xolotl-dense` runs these files)
is in [ENGINE.md](ENGINE.md); the overview is [README.md](README.md).

**Sources of truth used**
- PrismML's llama.cpp fork (`github.com/PrismML-Eng/llama.cpp`, tag prism-b12128, HEAD `d7b2896`)
- The GGUF's own metadata (parsed from the file, not assumed)
- The fork's own C codecs, compiled and run (`libggml-base.so`)
- Whitepaper: `bonsai-2-27b-whitepaper.pdf` in PrismML-Eng/Bonsai-demo (rotated-basis section)

Everything below marked **verified** was reproduced numerically (scripts in `tools/bonsai/re/`).

---

## 1. TL;DR

Bonsai 2.5 is **not** a dense model quantized to Q2/Q1. It is a **ternary-native** checkpoint:

- every low-bit weight is *exactly* in `{−s, 0, +s}`, one fp16 scale `s` per **group of 128** weights;
- per group, **exactly 86 of 128** weights are non-zero (67.2 %), with random support and random signs — 96.8 % of 22,736 sampled groups hold exactly 86;
- the weights live in a **rotated basis**: `S = W · D · H`, where `H` is the normalized 1024-point Sylvester–Walsh–Hadamard matrix and `D` is a *single* ±1 sign vector per input width (5120 / 6144 / 17408), shared by every layer;
- at inference every folded projection reads `H·(D·x)` instead of `x`; the embedding table stores latent rows and is un-rotated after lookup;
- `Q2_0`, `PQ2_0`, `PTQ1_0`, `TQ1_0` are **packings of the same trits**. The shipped 2-bit file is *lossless*: only 3 of 4 two-bit codes are used (code `11` never appears in 5.8 M sampled values), and the two 64-wide scales inside every 128-group are bit-identical (0 mismatches in 45,472 groups).

So the "intelligence retention" is not a clever post-training quantization of a dense model. It is a model that was **fit to be ternary inside this rotated basis**, then packed. Details and evidence below.

---

## 2. GGUF metadata contract (read from the file)

| key | value |
|---|---|
| `prism.hadamard.version` | `1` (version 2 = tied output, not this file) |
| `prism.hadamard.block_size` | `1024` |
| `prism.hadamard.transform` | `normalized-sylvester-walsh-hadamard` |
| `prism.hadamard.axis` | `input-last-dimension` (`ne[0]`, the contiguous dim) |
| `prism.hadamard.sign_mode` | `explicit` |
| `prism.hadamard.sign_widths` | `[5120, 6144, 17408]` |
| `prism.hadamard.sign_values` | 28,672 × int32, `±1` (14,168 `+1` / 14,504 `−1`) |
| `prism.hadamard.weight_names` | 401 tensors |
| `prism.hadamard.inverse_weight_names` | `["token_embd.weight"]` |
| `prism.hadamard.gdn_v_grouped` | `true` |

`weight_names` breakdown: 48 `attn_qkv`, 48 `attn_gate`, 48 `ssm_out`, 16 each `attn_q/k/v/output`, 192 FFN (`ffn_gate/up/down`), 1 `output.weight`. That is every projection of all 64 trunk layers plus the LM head. The **MTP block (blk.64) is not folded** and is stored dense 4-bit (see §7).

Tensor inventory: 866 tensors — 402 × `Q2_0` (type 42), 456 × `F32` (norms + GDN state path), 8 × `Q4_0` (the MTP block).

---

## 3. The rotation, exactly

### 3.1 Definition

For each 1024-wide contiguous slice of the **input** dimension:

```
H[r,c] = (−1)^popcount(r & c) / √1024      (symmetric, H·Hᵀ = I)
D      = diag(signed  ±1 vector for this input width)
```

Verified: `H` symmetric, `H Hᵀ = I` to 1e-12; the runtime butterfly equals the explicit
parity matrix to 2.2e-15 (`hmath.py`).

### 3.2 Fold convention (the only one that matches the code)

Stored weight `S = W · D · H`, where `W` is the logical (unfolded) weight.
Runtime computes

```
y = S · (H · (D · x)) = W D H H D x = W x
```

Verified to 6.4e-14 on random `W`, `x` (`hmath.py`). Code contract:
`src/llama-model.cpp:2183-2184` ("W_f = W*D*H … H*H = I and D*D = I, so W*x = W_f*(H*(D*x))").

### 3.3 Application order per projection

`build_hadamard_input()` (`src/llama-graph.cpp:1684-1713`):

1. (only `ssm_out`, if `gdn_v_grouped`) regroup the input value heads:
   tiled `[128, nk=16, rep=3]` → grouped `[128, 3, 16]` (`set_gdn_v_perm`, `src/llama-model.h:692-700`).
   The stored `ssm_out` weight is folded **in the permuted order**: `S = W·P·D·H`.
2. multiply by the sign vector `D` (a plain elementwise `ggml_mul`);
3. Hadamard: reshape `[1024, n/1024, …]` and `ggml_mul_mat` with the 1024² rotation matrix,
   tagged `GGML_HINT_SRC0_IS_HADAMARD` so backends substitute an O(n log n) FWHT
   (`src/llama-impl.h:57-76`);
4. the transformed input is cached and reused by every weight that consumes the same tensor.

Only **one** 1024² matrix and **one** sign tensor per width are materialized, regardless of
layer count (`src/llama-model.cpp:2319-2406`). The matrix itself is built from the parity
formula, not stored (`:2342-2352`).

### 3.4 Embedding inverse

`token_embd.weight` stores latent rows (rows are `w·D·H`). After `get_rows` the graph applies
**H first, then D** — i.e. `(D·H)⁻¹ = H·D` (`src/models/qwen35.cpp:1045-1054`). Order matters;
`H` and `D` do not commute.

### 3.5 Runtime enforcement

`llama_verify_hadamard_graph()` (`src/llama-context.cpp:35-116`) walks the built graph: any
`MUL_MAT`/`MUL_MAT_ID` whose `src[0]` is a folded weight must consume the output of the
sign+Hadamard op, and every latent lookup must be consumed by the inverse — otherwise it
throws. This is a static guarantee that "every layer" really is transformed, not a convention.
LoRA deltas deliberately read the **untransformed** input (adapters live in the primal basis,
`llama-graph.cpp:1719-1721`).

### 3.6 FWHT

CPU reference `ggml/src/ggml-cpu/ops.cpp:12808-12902`: in-place radix-2 butterfly over
`n = 1024`, scale `1/√n` applied at load. CUDA `ggml/src/ggml-cuda/fwht.cu` (warp/smem/block
kernels). Test `tests/test-ptq1_0-element-map.cpp` cross-checks the CUDA element accessor
against the CPU codec.

### 3.7 The signs

`D` is one random-looking ±1 vector per input width, reused by **all** layers:

- balance 48.5–49.7 % `+1`, run length mean ≈ 2.0, autocorrelation ≈ 0 at lags 1…1024,
  no exact-balance structure per 1024 block;
- not a bit pattern of the index (match 49–51 %), not a Hadamard row;
- no match for NumPy `default_rng`/`RandomState` (integers/choice), splitmix64 bit 0/63, or
  xorshift over seeds 0…2999. The file simply carries the values; the generator cannot be
  recovered from the artifact (and does not need to be).

---

## 4. Ternary codebook, measured on the real file

Decode of `blk.*` rows (all 402 `Q2_0` tensors, 804 rows, 5,820,416 values):

| property | measurement |
|---|---|
| code `11` (=+2·d) occurrences | **0 / 5,820,416** |
| two 64-scales inside a 128-group | **identical in 45,472 / 45,472** groups |
| non-zero trits per 128-group | **86 in 96.8 %** (22,018 / 22,736 groups); tail 87…100 |
| zeros per group | 42 in 3,439 / 3,544 sampled groups |
| zero-position distribution | uniform mod 2/3/4/8/16 (not a structured mask) |
| sign balance inside a group | sd 9.15 (binomial expectation for 86 at p=½ is 9.27) |
| kurtosis of stored values | 1.51 (uniform `{−1,0,+1}` = 1.5) |
| `s / rms` per group | 1.2196, CV 0.22 % (identity for 86/128: `√(128/86) = 1.2194`) |
| per-64 scale spread within a row | CV 6–11 %; values are arbitrary fp16, not powers of two |

Interpretation: each group is literally `s · T`, `T ∈ {−1,0,+1}^128` with 86 non-zeros.
The magnitude of every survivor is the same group scale; only support + signs carry
information. The near-exact 86 count is a hard structural property, not a statistical
outcome of rounding.

For comparison, rounding a Gaussian after a Hadamard rotation at the group `amax` gives
≈ 86 % zeros and a near-binary histogram — nothing like this. This is the first strong
signal that the model is ternary-native rather than post-hoc quantized (§7).

---

## 5. Packings (bit layouts)

All packings store the same trits. `d` is fp16; values decode to `(t)·d`.

### 5.1 PTQ1_0 — type 143, 28 B / 128 weights = **1.750 bpw** (`ggml-common.h:209-220`)

```
struct block_ptq1_0 { uint8_t qs[24]; uint8_t qh[2]; ggml_half d; };
```

`qs` is 24 bytes of base-3, 5 trits per byte, **MSB-first** (digit 0 = 3⁴ place).
Element → byte map (verified by encoding 128 unit trits; every one round-trips to the
same position):

| bytes | elements packed | stride |
|---|---|---|
| `qs[0..15]` | `m + 16n`, `m=0..15`, `n=0..4` → 0…79 | 16 |
| `qs[16..23]` | `80 + m + 8n`, `m=0..7`, `n=0..4` → 80…119 | 8 |
| `qh[0..1]` | `120 + h + 2n`, `n=0..3` → 120…127 | 2 |

(`qh` uses 4 trits per byte plus a leading zero digit, hence 2 bits/trit there.)
Encoder (`ggml-quants.c:2206-2254`): `d = amax(group)`, `t = lround(x/d)+1 ∈ {0,1,2}`,
base-3 value `v`, byte `= ceil(v·256/243)`; decoder extracts digit `n` with the fixed-point
trick `((byte·3ⁿ mod 256)·3) >> 8` (`:2256-2286`).

My Python codec is **byte-identical** to the fork's C encoder and dequantizer on 4 blocks
+ dequant on all 512 values (`codec.py`, `harness.c`), and reproduces the real file rows.

### 5.2 TQ1_0 — type 34, 54 B / 256 = 1.6875 bpw (`ggml-common.h:303-316`)

Same 5-trit/byte codec at 256-wide blocks (stages 32 then 16, `ggml-quants.c:2488-2552`).
**Cannot represent a g128 checkpoint**: one fp16 scale per 256 must throw away one of the
two 128-group scales. Measured on an exactly-ternary g128 row: PTQ1_0 residual
1.76e-6 RMSE (pure fp16 scale rounding, max 4.3e-6 on a scale of 0.0114) vs TQ1_0
2.26e-3 RMSE (1,285× worse, max error = half a scale step). This is exactly why PrismML
introduced PTQ1_0 rather than shipping TQ1_0.

### 5.3 Q2_0 / PQ2_0 — types 42 / 142 (`ggml-common.h:192-207`)

```
Q2_0 : 18 B / 64  = 2.250 bpw   { ggml_half d; uint8_t qs[16]; }   (d FIRST)
PQ2_0: 34 B / 128 = 2.125 bpw   same codec, group 128
```
2-bit little-endian codes inside each byte: `00→−1, 01→0, 10→+1, 11→+2` times `d`
(`ggml-quants.c:474-492`; quantizer `:74-111` clamps to `[−1,2]`).
In this file code `11` is **never used**, and `d[2i] == d[2i+1]` always ⇒ the shipped
`Q2_0` file is a **lossless re-pack** of the g128 ternary checkpoint at 2.25 bpw.
My Python Q2_0 codec is byte-identical to the C encoder on 8 blocks.

---

## 6. Storage accounting (exact)

| quantity | value |
|---|---|
| `Q2_0` payload (402 tensors, 26.8698 B params) | 7.5571 GB → **2.2500 bpw** |
| same trits at `PTQ1_0` | 5.8778 GB → **1.7500 bpw** |
| ideal ternary payload (log₂3 = 1.58496 bpw) | 5.4128 GB |
| full file (incl. F32 norms + 4-bit MTP) | 7.9011 GB, 2.3136 bpw |
| PTQ1_0 full-file estimate | ≈ 5.98 GB without MTP, ≈ 6.22 GB with MTP |

Card reconciliation: the card's "1.76 bpw / 5.93 GB" matches the packed `PTQ1_0` rate
1.75 + file overhead; the whitepaper's "1.71 bpw" is the *entropy* accounting
(`log₂3 + 16/128 = 1.7099`) and "1.72" adds the 26.2 M full-precision parameters.
Overhead vs ideal ternary: 0.165 bpw = byte-aligned base-3 packing + one fp16 scale/128.

---

## 7. Does it "do something special", or is it just Q2/Q1? (evidence-based)

**Not a generic post-training quant.** The file contradicts that in four independent ways:

1. **Only 3 of 4 codes are used** (0 occurrences of `+2` in 5.8 M values). A Q2_0 quantizer
   of a dense model uses all four codes.
2. **The two 64-scales of every 128-group are bit-identical** — the checkpoint was already
   g128 ternary; the 2-bit build is a container.
3. **Density 86/128 with a hard spike** and uniform ± signs. Generic magnitude rounding
   at group `amax` on a rotated Gaussian would leave ~14 % non-zeros; a top-⅔ keep rule
   would fix the count but not produce random support at exactly 42 zeros per group with
   only an upward tail.
4. **Kurtosis 1.51 and `s/rms = √(128/86)`** — by construction of an exactly-ternary group.

**What is actually special**

- **Rotated basis folded into the weights** (`S = W·D·H`, 1024-wide Hadamard + one ±1
  vector per input width). Cost: 0 bits in the file, one activation transform per matmul
  input at runtime, cached and shared. Verified: the transform homogenizes group scales on
  a real row — per-128 `amax` CV **6.7 % rotated vs 13.2 % recovered-original**, kurtosis
  **1.51 vs 3.0**, max/min **1.39 vs 2.07**. That is why a single fp16 scale per 128 is
  nearly optimal, and why the ternary grid is usable at all.
- **Ternary-native weights**: the model is fit inside that basis (the whitepaper's
  "transformed … before the ternary assignment" + "no upstream full-precision release"),
  so the grid is where the model lives, not a lossy shadow of a dense model. The file alone
  cannot distinguish "top-86 selection over a rotated dense teacher" from "trained ternary
  with a fixed density" — both produce this artifact. What the file *does* prove is that the
  stored object is exactly ternary and losslessly repacked.
- **Small high-precision exceptions** (whitepaper §2.2): GDN recurrent state path
  `ssm_alpha` (11.80 M) + `ssm_beta` (11.80 M) + `ssm_conv1d` (1.97 M) ≈ 25.6 M params
  (+ norms) = the stated 26.2 M = 0.098 % of the LM, stored F32 and **not rotated**.
  Measured exactly this set in the file.
- **MTP draft head**: blk.64 is dense `Q4_0` (424.7 M params, 0.239 GB) and is **not** in
  `weight_names`; only the shared LM head is folded. The draft head is not ternary.
- **Training, not packing, explains 2.5**: the format, size and group scale are unchanged
  from Bonsai 2 (same 5.93 GB budget) while AppWorld goes 51.2 → 90.5 and DeepSWE 0 → 27.0.
  Packing cannot move those numbers; the ternary optimization did.
- For reference, PrismML's own table shows conventional 2-bit builds of the same base model
  (GSQ-RCO IQ2_XS, Unsloth UD-IQ2_XS) collapsing on agentic coding (DeepSWE 17.7, AppWorld
  46.5) — the gap between "Q2-quantize a dense model" and this artifact.

---

## 8. Verification log (all run locally)

| check | result |
|---|---|
| GGUF metadata vs loader's accepted values | all match (`block_size 1024`, transform, axis, explicit signs) |
| explicit H vs runtime butterfly | max diff 2.2e-15; `H Hᵀ = I` |
| fold identity `W x = W_f (H (D x))` | 6.4e-14 |
| PTQ1_0 encoder vs fork C | byte-identical (4 blocks); dequant identical |
| Q2_0 encoder vs fork C | byte-identical (8 blocks); dequant identical |
| real-file Q2_0 decode vs CPU `dequantize_row_q2_0` | zero counts agree |
| code-3 scan, all 402 ternary tensors, 804 rows | 0 / 5,820,416 |
| 128-group scale duplication | 0 mismatches / 45,472 |
| non-zero count, 1 row per tensor | 22,018 at 86, tail to 100 |
| second sample (60 tensors × row, 3,544 groups) | 3,439 at 42 zeros |
| PTQ1_0 vs TQ1_0 on a g128 ternary row | 1.76e-6 vs 2.26e-3 RMSE |
| per-group scale stats | CV 6–11 %, not powers of two |
| sign vector | i.i.d.-looking ±1; PRNG seed not recoverable (3000 seeds × 6 constructions) |

Scripts ([tools/bonsai/re/](../../tools/bonsai/re/), `BONSAI_GGUF=<file>`): `gguf.py` (metadata/tensor reader), `analyze1/2/3.py`, `codec.py` (bit-exact
PTQ1_0/Q2_0), `harness.c`, `hmath.py` (H, fold identity, real-row stats), `synth_rot.py`,
`prng_hunt.py`.

---

## 9. Residuals / open items

- The **sign-vector generator/seed** is not in the artifact and was not matched. The runtime
  never needs it; a reproducer would have to take the 28,672 values from metadata.
- The **teacher / training recipe** (distillation vs QAT, how the 86/128 support is chosen)
  is not in the file; the "top-86 or trained density" question is undecidable from the
  GGUF alone. The 3 % of groups with 87–100 non-zeros is the only hint that the density is
  not a hard top-k rule on every group.
- `prism.hadamard.version 2` (tied output, inverse-only `token_embd`) is implemented in the
  loader but not used by this file; not exercised here.
- Whitepaper covers Bonsai 2 (July, Qwen3.6-27B base); 2.5 changed training, not format.
  Any 2.5-specific training detail is not in the public PDF I read.

---

## 10. Citations

- `ggml/src/ggml-common.h:192-220` — Q2_0, PQ2_0, PTQ1_0 block layouts
- `ggml/src/ggml-common.h:303-316` — TQ1_0 / TQ2_0
- `ggml/src/ggml-quants.c:2206-2298` — PTQ1_0 codec; `:74-492` — Q2_0 codec; `:2488-2552` — TQ1_0
- `src/llama-model.cpp:2089-2254` — `prism.hadamard.*` contract; `:2256-2421` — H matrix, signs, GDN perm
- `src/llama-graph.cpp:1684-1713` — per-projection transform; `:1715-1721`, `:1793-1801` — matmul paths
- `src/llama-impl.h:57-76` — Hadamard matmul + backend hint
- `src/llama-context.cpp:35-116` — graph coverage enforcement
- `src/models/qwen35.cpp:1045-1054` — embedding inverse (H then D)
- `ggml/src/ggml-cpu/ops.cpp:12808-12902` — FWHT reference
- `tests/test-ptq1_0-element-map.cpp` — CPU/CUDA element mapping
- Whitepaper (Bonsai 2 27B): §2.1 ternary g128, §2.2 full-precision tensors, §2.4 rotated basis, App. A.2
