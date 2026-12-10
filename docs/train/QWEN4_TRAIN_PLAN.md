# Qwen4-35B-A3B LoRA training in Xolotl's engine (plan + status)

Branch `qwen4-train`, worktree `~/AI/Xolotl/worktrees/qwen4-train` (from github main 0b1c30b26, 10 Dec 2026).
Living plan: update the status table after every gate.

## Goal

Train LoRA adapters on the served Qwen4-35B-A3B files (Zac ~10 GB core: TQP3/TQP4/Q2_0 experts; v3c/v4c: standard ggml
experts) on one RTX 4090, with the frozen weights **exactly as served**, for:
1. **Heal adapters** (distil the quantised model back toward its Q8_0 parent: KL to the teacher's top-64), the Qwen4
   quantisation research (`xq/docs/QWEN4_QUANT_RESEARCH_PLAN.md`, T1.3).  The PyTorch trainer
   (`~/.quetza-data/qwen4/heal/heal_train.py`) proved the idea (h1c: held-out KL 0.566 -> 0.40 at T 256) but runs at
   ~18 tokens/s (f32, experts re-decoded twice per layer per step, T 256 max: fla's GDN backward OOMs at 512).
2. Later: task adapters (Sparkle-style think-less, harness/agent CE) - same machinery, CE loss.

Target: >= 10x the torch trainer (T 2048 windows, millions of teacher tokens), adapters served in situ by
`XOLOTL_LORA_STACK` (LST1, the format the engine already loads).

## Architecture facts (Qwen4-35B-A3B, config.json + transformers modeling_qwen4_exp.py)

- 40 layers, D 2048, hc 4 hyper-connection streams (hc_lowrank 256); layer types `gggA` x 10 (attention at 3, 7, ..., 39).
- **GDN** (linear attention): 16 k heads x 128, 32 v heads x 128, conv 4 - the same block as QFN (`qwen4exp`):
  `tools/train/qfn_layer_train.hpp` `qfn_gdn_block` (check the projection split names against the Qwen4 GGUF).
- **Attention**: q_proj = 16 heads x 256 x 2 (query | output gate), k/v 2 heads x 256, q_norm/k_norm (RMS per head),
  partial rotary 0.25 (64 of 256 dims, mrope sections [11, 11, 10] interleaved - text-only positions = plain rope on
  the 64 dims), theta 1e7, causal softmax, `out * sigmoid(gate)`, o_proj.  **QSA indexer**: token budget 2048 ->
  at T <= 2048 every visible token is selected = plain causal attention (no indexer in the train graph).
- **HC** (Qwen4ExpTextGatedResidual): xn = grouped RMSNorm(h) (per stream) * gamma; mix = mean_s(sigmoid(up(silu(down(xn)
  / hc))) * xn); inject = 2 sigmoid(inject_w(xn) / hc); combine h + block_out * inject.  == `qfn_hc_mix` /
  `qfn_hc_combine` (same math, already FD- and capture-gated on QFN).
- **MoE**: router softmax -> top-8 -> renormalised (norm_topk_prob true); experts SwiGLU (512); shared expert SwiGLU
  (512) * sigmoid(shared_expert_gate(x)).  `tools/train/moe_train.hpp` `moe_ffn` (norm_w = true).
- **PLE**: only layer 1 (ple_layer_ids [2] = layer_idx + 1).  Hashed n-gram ids (n = 2, 3; 8 heads each -> 16 heads x
  128 = 2048 dims; splitmix multipliers, EOS-segment shifts) are a pure function of the token ids -> computed on the host
  per window, rows gathered from the IQ4_NL / Q8_0 table on the host = a constant input [2048, T].  In-graph (frozen
  weights, grad flows into h): key = norm_key(key_proj(e)) [hc*D], value = value_proj(e) [D], q = norm_query(h);
  g = <key_s, q_s> / sqrt(D) per stream; g = sign(g) sqrt(max(|g|, 1e-6)); gv = sigmoid(g) * value (per stream);
  out = gv + silu(depthwise_conv1d(norm_conv(gv), kernel 4, dilation 3, causal zero pad)); h += out.
- Head: final HC collapse + norm (`qx_model.load_head` mixer) + lm_head [248320, 2048] (not tied).

## GGUF facts (Zac / v3c / v4c files, checked 10 Dec)

- arch keys `qwen4exp.*` = QFN's: `qfn_geom` reads them unchanged.  block_count 41 = 40 trunk + 1 MTP (nextn 1): train 40.
- **Merged tensors (llama.cpp #33626)**, rows [a | b]: `attn_qkv_gate` [2048, 12288] = attn_qkv 8192 | attn_gate 4096;
  `ssm_beta_alpha` [2048, 64] = beta 32 | alpha 32; `hc_{attn,ffn}_down_inject` [8192, 260] = down 256 | inject 4
  (qx_weights._split_shared_input_merges).  The trainer makes row VIEWS with the split names (`qfn_layer_names` +
  `qfn_top_layer` then work as on QFN; Q8_0 row views are exact).
- Attention layer: attn_q [2048, 8192] (16 x [q 256 | gate 256]), attn_k/v [2048, 512], q/k norms [256]; the QSA indexer
  tensors (indexer.q_proj/k_proj/norms) are unused at T <= 2048 (top_k 2048).
- PLE (layer 1 only, `qwen4exp.ple.layers [1]`): ple_key [2048, 8192], ple_value [2048, 2048], ple_norm_{key,query,conv}
  [8192], ple_conv1d [4, 8192] F16; table `per_layer_token_embd.weight` [128, 160003584] (IQ4_NL in Zac/v3c, Q8_0 in Q8_0c
  /v4c) = 16 heads x 128 per token.  Hash constants in metadata: `qwen4exp.ple.layer_multipliers` (3),
  `ple.head_offsets` / `ple.head_vocab_sizes` (16), `ple.ngram_size` 3, `ple.heads_per_ngram` 8, `ple.conv_kernel` 4
  (dilation = ngram_size 3).
- Experts: `ffn_{gate,up}_exps` [2048, 512, 256], `ffn_down_exps` [512, 2048, 256] in TQP3 151 / TQP4 150 / Q2_0 42 /
  TQP5-7 (Zac) - dequantised per layer to F16 by iq_dequant_f16.  Router `ffn_gate_inp` F32 [2048, 256]; shared expert
  Q8_0 + `ffn_gate_inp_shexp` F32 [2048, 1].  Head: output_hc_{norm,down,up} + output.weight Q8_0 [2048, 248320].

## Design

- **Weights**: dense tensors (Q8_0 in every file we ship) dequantised once to F32 (or kept F16) in VRAM; ~0.8 GB BF16
  equivalent + head 1 GB F16.  **Experts stay PACKED in VRAM** (Zac 7.0 GB) and are dequantised per layer, per visit,
  into one F16 scratch [256, 2*512 | 512, 2048] (1.6 GB) with Xolotl's own `iq_dequant_f16`
  (`include/strata/kernels/iq_kernels.hpp`: every expert type incl. TQP3 151, TQP4 150, Q2_0 42) - no new kernel.
  ~2 ms per layer; replaces the torch trainer's CPU decode.
- **Per-layer VJP** (the Inkling trainer's pattern, `src/program/inkling_train.cpp`): forward all 40 layers once,
  saving each layer's input h [D, hc, T] (64 MB f32 at T 2048 -> 2.6 GB); KL head in 256-position chunks against the
  teacher top-64 (+ the remainder mass, as heal_train `kl_chunk`) -> g_h; reverse loop, one graph per layer
  (surrogate sum(out * g_out)), adapter grads; AdamW + clip + cosine on the host (tools/train shared code).
- **Routing** is constant inside a step (host top-k from the forward, as moe_train does); the router LoRA still gets a
  gradient through the selected experts' softmax weights (same as heal_train LoraRouter).
- **LoRA targets** = heal_train TARGETS (tids 0-10): GDN in_proj_qkv, in_proj_z, out_proj; attention q, k, v, o; shared
  expert gate/up/down; router.  Rank 16, alpha 32.
- **Data**: teacher targets from `heal_train.py teacher` (targets.npz: ids, tid [N,T,64] int32, tlp f16, rows) converted to
  a flat binary the C++ reads; later a C++ teacher pass from the Q8_0 file with the same graph (no grads).
- **Export**: adapters -> LST1 via heal_train's export (unbound/maps.npz row maps: tid 0/1 rows permuted, tid 2 cols).

## Gates (in order; nothing trains for real before G1-G4 pass)

| # | gate | how | status |
|---|---|---|---|
| G0 | TQP dequant | CPU: the patch's `dequantize_row_tqp_impl` at K 3/4 (numpy copy, tools/train/qwen4_g0_tqp_decode.py) vs heal/tqp_torch.py on real Zac bytes; GPU: `iq_dequant_f32` the same | **CPU PASS 10 Dec** (L00 gate TQP3, L38 gate TQP4, L11 up TQP3: bit-identical); GPU pending |
| G0b | patch safety | GGML_TYPE_COUNT 150 -> 152: audit the `t < GGML_TYPE_COUNT` loops (src/kernels/cpu/iq_avx2_parity.cpp, kq_cpu_bench.cpp, native_expert_parity.cpp) + full engine build + parity unchanged BEFORE this patch reaches main | |
| G1 | layer forward | per layer type (GDN L0, PLE L1, attention L3, Q2_0 L11, TQP5+ L36) at T 64: ggml layer vs torch `Net.layer_fwd` dump (CPU), rel err < 1e-4 f32 | **PASS 10 Dec 16:00** (`tools/train/qwen4_g1_gate.cpp`): L0/1/3/11/36/39 attention-block rel <= 1e-6, PLE n-gram ids 0/1024 differ, PLE rows exact, PLE delta 3.7e-7, router top-8 512/512, layer out rel <= 6.5e-7 with `QWEN4_EXPERTS_BF16=1` (the oracle runs experts in bf16; exact-F32 experts differ 1.3e-4..3.5e-4 = bf16 rounding, not a bug) |
| G2 | whole forward + loss | 40 layers + head at T 256 on one teacher window: KL == torch val KL for that window (+-1e-3) | |
| G3 | gradients | directional FD over all adapters (eps 0.1) + per-component FD on small shapes; every adapter non-zero grad | |
| G4 | overfit | 20 steps on one window: loss falls monotonically | |
| G5 | export parity | trained LST in the engine (eval16 seg0) vs the trainer's own logits: KL ~ engine floor (0.005) | |
| G6 | speed + memory | tokens/s and VRAM at T 1024 / 2048 vs the torch trainer (18 tok/s, T 256) | |
| M1 | heal h2 | the h1c recipe at T 2048 on >= 1M teacher tokens; engine eval16 qcard vs OZ / EQ8G | |

## Status log

- 10 Dec 16:00: **G1 PASS.** `tools/train/qwen4_train.hpp` = Q4File (exact F32 dequant through ggml type traits, incl.
  TQP3/TQP4/Q2_0/TQP5-7 from the patched ggml), `qwen4_load_layer` (one layer as F32, merged tensors split back into the
  QFN names so `qfn_top_layer` / `qfn_ffn` / `qfn_hc_*` run unchanged), `Qwen4Ple` (hashed n-gram ids, host, wrapping
  int64 like torch long), `qwen4_ple_gather`, `qwen4_ple_block` (in-graph PLE: grouped norms, signed-sqrt gate, sigmoid,
  dilated depthwise conv by shifted views).  Build (CPU): `L=/media/Crucial1TB/xolotl-train; g++ -std=c++20 -O2
  -march=native -I tools/train -I $L/llama-q4t/ggml/include tools/train/qwen4_g1_gate.cpp -o $L/q4bin/qwen4_g1_gate
  -L$L/build-q4t/bin -lggml-cpu -lggml-base -lggml -Wl,-rpath,$L/build-q4t/bin`.  Run: `QWEN4_EXPERTS_BF16=1
  qwen4_g1_gate <zac7 gguf> ~/.quetza-data/qwen4/train-ref/zac-T64 0,1,3,11,36,39 12` (ref dir = the npz exported as raw).
  ~7 s per layer on CPU (most of it the F32 expert dequant).  Next: G2 (40 layers + head chained, KL vs the oracle's
  top-64) then the backward (PLE's sgn/abs/clamp backward rules are the open question; the LoRA targets do not include
  PLE but grads must flow through it to layer 0).

- 10 Dec 05:15: ggml patch: TQP4 (150) / TQP3 (151) registered like TQP5-7 (enum, COUNT 152, block structs, CPU
  to_float via the generic dequantize_row_tqp_impl, validate, type traits) - layout + CPU decode only, no ggml matmul
  kernels (the trainer dequantises experts with iq_dequant_f16 outside the graphs).  Edit tree
  /media/Crucial1TB/xolotl-train/llama-q4t (6050b467 + patch; regenerate: `git add -A -N && git diff >
  tools/xolotl/ggml/xolotl-ggml.patch` - verified to reproduce the old patch byte-for-byte before the edit).
  Torch oracle dump: ~/.quetza-data/qwen4/heal/dump_layer_ref.py -> ~/.quetza-data/qwen4/train-ref/ref-zac-T64.npz.
- 10 Dec 05:00: plan written; architecture pinned from config + modeling code; reuse map done (qfn_gdn_block,
  qfn_hc_mix/combine, moe_ffn, inkling per-slot VJP, iq_dequant_f16).  Next: G0 + the reference dump script.
