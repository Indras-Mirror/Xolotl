# Credits

<img src="docs/brand/assets/logo-circle-400.png" alt="Xolotl" width="110" align="right">

## Built on

- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221: its engine, server and kernels, merged at 0.1.44.1.
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**.
  Qwen4 day-0 support ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626)): the converter whose GGUFs strata reads for Qwen4-35B-A3B.
- **[Project Maya](https://github.com/alesha-pro/project-maya)** (MIT) by Peasant Smith (mw00), alesha-pro, Anbeeld and
  Niko1221/the Strata contributors: the **Hy4 flash engine** vendored at `src/hy4f` (dense CUDA-graph decode, NVMe
  Engram, DFly2 drafter, vision tower, the StrataEngine serve protocol), as the DeepSeek-V4.1 engine came from the
  same authors (`third_party/project-maya`). Xolotl and Maya share the Strata lineage.
- **[exllamav3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT, `third_party/exllamav3/`): the EXL3 trellis
  format; Xolotl's EXL3 decode kernels and the host reference are ported from it.
- The **Qwen3.8-27B dense port** is [perronemirko](https://github.com/perronemirko/Strata)'s.
- The **DeepSeek-V4.1 and GLM-5.3-Flash engines**, the **GSQ quant**, **Xolotl Direct**, **fast mode** and the
  unification are Indras Mirror's.

## Models

- Weights: DeepSeek, Zhipu AI and Qwen, with quants and fine-tunes by peasantsmith, ukisai, d0xin and gcsa-abliterix.
- Shorter thinking for Mistral 5 Nano: [Concise v2](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise) is detectivevoke's (Mistral 5 Ecosystem Open-Weight License) and
  [HalfWit](https://huggingface.co/commonsensei/NemoChonk-Nano-95B-A7B-HalfWit) is commonsensei's (Apache-2.0); Xolotl-Ada loads both as overlays on our pack.
- [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) is ukisai's (Apache-2.0); Xolotl loads its attention tensors as a run-time override on our Qwen4 file.
- Ember-4-35B-A3B, the EXL3 encode of Qwen4-35B-A3B Xolotl serves with `--exl3`, is Kryzern's.
- SenseNova-Loop-9B by SenseTime; the dense engine's loop and mHC follow their reference `modeling_sensenova_loop.py`.
- LFM3-Omni by [Liquid AI](https://huggingface.co/LiquidAI); its engine follows llama.cpp's LFM3 and libmtmd work.
- Inkling-2-Mini by [Thinking Machines Lab](https://thinkingmachines.ai) (Apache 2.0); its engine's graph and image
  tower follow llama.cpp PR #32694 by [Pedro Cuenca](https://github.com/pcuenca) (MIT). Our release's refusal edit
  is [nokeep](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)'s convolution-aware "Unbound" edit; its DSpark
  drafter GGUF was converted by [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- The think-less edit is [Concept Country](https://concept.country/research/weight-space-programming)'s weight-space
  programming (Justin Bennington et al., Apache 2.0): their Qwen3.8-27B edit ships as a LoRA, and our Inkling /
  Flash-Next ports follow their recipe. Looped-Qwen3.8-27B is [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)'s
  (MIT, code [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)).
- ERNIE-5.5-Flash by [Baidu](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) (Apache 2.0); the engine reads the GGUF
  layout of llama.cpp PR [#31925](https://github.com/ggml-org/llama.cpp/pull/31925) by
  [FakerVSdonk](https://github.com/FakerVSdonk), and was checked tensor by tensor against that PR's build and the
  vLLM-ERNIE model code.
- Muse Glimmer by Meta Superintelligence Labs; its engine follows llama.cpp's Muse Glimmer support (ggml-org/llama.cpp
  #26841: graph, chat parser, mtmd projector). The abliterated build it was measured with is darkc0de's, quantised by bartowski. Its DFlash drafter is Meta's; the drafter graph follows llama.cpp's `src/models/dflash.cpp`.
- Hy4-flash by [Tencent](https://huggingface.co/tencent/Hy4-flash) (Tencent Hy licence); the engine is Project Maya's
  (above). The uncensored Q3_K GGUF used as the XQ pipeline's stand-in, its tokenizer and its Engram/per-layer table
  shard (served alongside the XQ) are [alesha-pro](https://huggingface.co/alesha-pro/Hy4-flash-Uncensored-GGUF)'s.

## Ideas

- **[Strata PR #7120](https://github.com/Niko1221/Strata/pull/7120)** by [sjl623](https://github.com/sjl623) (MIT): the
  measured CPU/PCIe miss-split fit (`HY4F_SPLIT_FIT`) and online expert heat (`HY4F_HEAT`) ported into `src/hy4f`.
  Strata's own `spec/draft_policy.cpp` (Niko1221, MIT) is the model for `HY4F_SPEC_POLICY`'s cost-gated draft width.

- **Ryan Flavell** ([PROMETHEVS](https://github.com/Magnvs7/Promethevs), MAGNVS Ltd): compress-then-correct, the idea
  behind fast mode's 2-bit expert shadow and the decode margin log.

- **[NInfer](https://github.com/JGamboa/ninfer-4090-windows)** (JGamboa's RTX 4090 fork): the one-pass verify attention
  and the n-gram draft chain in `xolotl-dense`, after its `--ngram chain`; the MTP draft shortlist head
  (`--draft-vocab`, after its `--lm-head-draft`), whose token list `data/packs/qwen3.8-27b/draft-vocab-131072.i32` is
  the top 131,072 of NInfer's frequency ranking (`tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64`,
  Apache-2.0) plus the 33 control tokens; z-lab's
  [Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab) drafter for `--dflash2`.

## Contributors, with thanks

- **Alexey Fateev ([alesha-pro](https://huggingface.co/alesha-pro))**: the Looped-Qwen3.8-Flash-Next adapter (MIT) and
  its Strata fork, which our port started from; **Jason Titus ([jasontitus](https://github.com/jasontitus) /
  sliderforthewin)**: `loopedqwen`, `dsv41-loop-eval` and the Looped-DeepSeek-V4.1-Flash adapter (and
  Looped-Qwen3.8-27B); **Apple** for LoopCD-Hidden ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185))
- **[Pybsama](https://github.com/Pybsama)**: serving edge cases, each with regression tests: fenced JSON with embedded
  triple backticks in structured output (#167), Hy4-flash tool calls (#168), and the MCP client's SSE end-of-stream,
  `"error": null` replies, tool-name collisions, image-attached markers and config validation (#169); the Responses
  API's JSON-mode ordering after tool calls, unstreamed tool arguments, reasoning replay and input validation (#196);
  Xolotl-Ada's explicit reasoning effort (#227) and its DeepSeek converter's check count (#228); the macOS / Metal build,
  linking again with the shared host (#229), the disk space the Mac setup needs for the repack (#230), portrait phone videos read upright (#232), and
  OpenCode prompts that keep their commas (#233)
- **[ServeurpersoCom](https://github.com/ServeurpersoCom)**: llama.cpp's modern Hy4 flash memory type
  ([#32960](https://github.com/ggml-org/llama.cpp/pull/32960), MERGED) and the short-row `soft_max` / `sum_rows`
  kernels ([#33187](https://github.com/ggml-org/llama.cpp/pull/33187)): one thread per row below 8 columns, which the
  Hy4 k-pool indexer's millions of 4-wide rows need. Ported into our ggml patch behind `HY4F_INDEXER_SHORTROW`
  (`Hy4-port L1`).
- **[NektoDron](https://github.com/NektoDron)**
  - MMQ id slack, forced tool calls, the arena pipe and indexer WMMA opt-ins (#48-#52); checked #55
  - the Q3_K + GPTQ Q2_0 lite calibration and allocation tooling (#58)
  - the ggml 6050b467 pool-hook link fix (#72); the control-queue wakeup fix (#79)
  - Qwen3.6 vision, prefix cache and batched MTP (#76); deep sleep (#75); resident prefix reuse (#80)
  - complete Unsloth GGUF and DSpark support (#84)
  - cancelled-request slot wakeups (#88); shared host checkpoint payloads (#89); learned suffix-edit checkpoints
    (#90); the bounded tokenizer span cache (#91); Qwen3.6 snapshot ownership (#92); the Metal fallback signature
    sync (#93); request-owned Flash batch cancellation (#95)
  - MiniMax M3.1 serving, Qwen picture numbering and image minimum fixes (#96, #101, #102, #104)
  - HIP shared int4 alignment (#105); completed-response and EOS-drain cancellation fixes (#107, #108)
  - the persistent prefix cache (#99); native GBNF for Qwen Flash and DeepSeek V4.1 (#112, #113)
  - nonblocking prefix lookups and the minimum restore gain (#115); the MiniMax sampling replay keyword (#116)
  - the uniform expert cache reopen after an explicit-slot release (#130); explicit CPU worker and host placement for native
    DeepSeek (#131); DeepSeek-V4.1 predictor IDs read at their row stride (#132); the upstream CUDA radix top-k cutoff-tie fix
    backport (#133)
- **[ElXreno](https://github.com/ElXreno)**: DeepSeek-V4.1 serving fixes and opt-ins measured on an RTX 5090 Laptop -
  cancelled-prefill staging released before the cache regrow (#156), per-call MMVQ scratch sizing (#157), the file-tier
  wait overlapped with PCIe and CPU expert runs (`STRATA_D3_FILE_OVERLAP`, #158), pass_v dense fusion, pinned readbacks
  and 16-row pass graphs (#159), pooled prefix identity and stale-STOP turn-end saves (#160), prefix cache files
  outside the page cache (#161), `STRATA_PREFIX_CACHE_SAVE_GAP` and the shutdown flush (#162), `STRATA_POOL_UMWAIT` on
  GCC/Clang x86-64 (#164) and `XOLOTL_UMWAIT_SYNC` for CUDA stream syncs (#165)
- **[Keisawaakira](https://github.com/Keisawaakira)** (from their fork, ported 2026-11-19 on `field-ports-20261119`):
  the DeepSeek-V4.1 decode switches rb10-rb18 and rb28/rb30 (ROUTE_FUSE, X_DEV, META_PULL, PF_HOSTWAIT, HIT_FAST,
  RB_HOOK, ATTN_TAIL, GRAPH_CONC, QKV_FUSE, DEMOTE_ASYNC, HIT_PF, ROUTER_BF16, INPUT_PACK, EMBD_RAM, LRU_LATE, each
  measured bit-identical in `tools/v41/engine/DECODE_OPTINS.md`), the build54 opt-ins (AA_EVENT, ENG_ASYNC, DEC_SPLIT,
  CPU_OVERLAP, DENSE_ASYNC, PIN_RB, ATTN_AHEAD and more), disk sessions (SAVE / RESTORE), `--ablate` at run time,
  STRATA_WIDE_PROMPT, STRATA_KV_GATHER, the Engram hot set for GGUF tables, the image encoder's LEND, Q6_K / Q5_K dense
  matrices, MXFP8 Engram tables and the Windows RTX 5090 guide (`docs/WINDOWS_RTX5090.md`)
- **[bnkaiteam / Juud_engine](https://github.com/bnkaiteam/Juud_engine)**: the adaptive pool spin and the skipped
  activation quantization for card-only tokens (`STRATA_POOL_ADAPTIVE_SPIN`, `STRATA_SKIP_UNUSED_ACTQ`), measured on an
  RTX 4090
- **[TokenWing / Run My AI](https://github.com/runmyai/tokenwing)** (Harin007, Grawnch; MIT): the design behind
  `STRATA_LA2` - the router guess for two layers ahead computed inside the launch the layer already makes, so
  speculative NVMe reads cost no extra prediction graph (ported 2026-11-19, `field-ports-20261119`).
- **[Xiaomi2008](https://github.com/Xiaomi2008)**: IQ1_S routed experts for Unsloth's DeepSeek-V4.1 UD-IQ1_M (#86); ds41
  fused router ops and batched state copies (#87); DSML tool-call fixes and the opt-in keep_cut_tool_calls (#106,
  #109, #110)
- **[AlexeyMatskevich](https://github.com/AlexeyMatskevich)**: the upstream deepseek41 GGUF layout (#82); OpenZFS ARC
  accounting (#83); IQ3_S expert downs for Unsloth's UD-Q2_K_XL (#85)
- **[paul123637-lab](https://github.com/paul123637-lab)**: the DSpark seed fixes (#54, #56); RTX 5080 and 5060 Ti helper
  numbers
- **[kelheor](https://github.com/kelheor)**: the vision `pread` fix (#51); the Windows ds41 build fixes (#94, #118: portable mkdir / 64-bit stat / free space for the dense cache and --build-shadow; #142: the indexer-dump wait in ds41_dense)
- **[exye137](https://github.com/exye137)**: the thread-local CUDA stream leak (#57)
- **[trojy13](https://github.com/trojy13)**: the Windows CRLF patch failure, its root cause and the workaround (#134); Xolotl-Ada on Windows reading experts around the file
  cache, so that the RAM reserve stays free (#250, #260); `xolotl run` and `xolotl stop` on
  Windows (#263); two days of measured agent work on Windows (#264); the Windows build of Xolotl-Ada through the
  installer and its guide (#265, #266), the busy-port check and the installer tests on Windows (#267, #268);
  measurements of the prompt prior and of drafting in Greek (#269, #270); the port in `xolotl status`, relative build paths and `xolotl.cmd` in
  non-ASCII profiles (#271 to #273); unfinished and parallel tool calls on Xolotl-Ada (#274, #275), its `--route-prior` docs and Windows tests (#276, #277);
  DeepSeek's large pictures on Windows (#278), the PATH line without `setx` and `xolotl.cmd` in custom folders (#279, #280)
- **[Aimstrange](https://github.com/Aimstrange)** and **astaradanov**: Tesla V100 decode peers for DeepSeek V4.1 on Xolotl-Ada (`PEER_VOLTA`, #257, #259) and the V100 kernel for one to four rows (#261); the original V100 port is astaradanov's
- **[Yoongger](https://github.com/Yoongger)**: the NVIDIA L20 (92-SM Ada) interleaved-row mmvq tables and their A/B on the L20 (#135); the tool-call parser fix for a spaced `<tool_call >` opener and bare MCP `mcp__server__tool` members (#137)
- **[penink-WH](https://github.com/penink-WH)**: the AC922 rig
- **[cpacsm75](https://github.com/cpacsm75)**: 192 GB arena tuning on Windows (#77); the RTX 5090 arena and `--kv-q8`
  numbers at 256K/512K (#114)
- **robatum** (Basalt): reading the next half layer's weights into L2 on RTX 40 cards (`l2_read.cu`, `read_ahead.hpp` and its test), taken from [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) by KurrynDev, the RTX 40 fork our Ada engine is built on.
- **[jesdga95](https://github.com/jesdga95/basalt)** (Basalt, Jesus Gulfo): the Inkling-2-Mini prompt attention kernel (`attn_prompt.cu`, ported as `inkling_attn_prompt`) and the fused-decode and DSpark designs our Inkling kernels follow; the priced stream-all prefill chunk, quoted tool calls in
  string values, union/nullable tool parameters, IQ code bytes by shift, IQ1_M on MMQ, and the ideas behind the
  DeepSeek-V4.1 Engram read-ahead and late shared expert
  Qwen4-35B-A3B (4 Dec 2026): splitting llama.cpp's merged Qwen4 tensors at read time (11ea13b01) and the `qwen4exp-40x256` expert profile the 35B verify window uses.
- **[Steelman Labs](https://github.com/Steelman-Labs/dexter)** (Apache-2.0): Dexter-1 0.8B, the point-and-press model, its input layout, readout and session
  code, which `tools/pointer` follows and imports (docs/POINTER.md)
- **[mehzhure](https://github.com/mehzhure)**: the Windows 11 / CUDA 12.8 port report with patches (#148): the tokenizer
  pack's special-id names (Glimmer's finish_reason), the MSVC + CUDA 12.x shared runtime, the 12.8 `cudaMemcpyBatchAsync`
  form; then the rest of it as six pull requests (#149-#154): the MSVC POSIX shims, positional shard reads in `ds4_moe`,
  the LFM3 speech helper and helper build script, and the GLM census write-back on Windows.  And the Inkling-2-Mini serve
  and reuse fixes (17 Dec): the re-opened-thinking routing and budget bounds, the drafter's request-end flush that kept
  ADAPT turns from re-reading the whole prompt (400 s to 1.75 s at 385K, live), and the DONE-line draft counters - all
  reported and measured on the live 378-408K sessions

---

*Xolotl* is Quetzalcoatl's dark twin, who carries the dead up from the underworld - as the engine carries experts up
from RAM and NVMe.