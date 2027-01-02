# Xolotl changelog

This is a condensed version; the full, unabridged changelog is in docs/history/CHANGELOG-2026-full.md.

## 2 Jan 2027

- **Xolotl-Ada, Qwen4 and Agent-Venus on RTX 40 cards write 4-10 % faster, with the same answers.** While one half of a layer runs, the next half's weights are read into the card's L2 cache. From Basalt (robatum); there it runs only with every
  expert in VRAM, here also when a few are in RAM, which is how the 19 GiB packs run. Same build, on against off, RTX 4090: [numbers](../../src/ada/docs/models/qwen4-35b-a3b.md#reading-the-next-weights-early). `--exp read_ahead=0` turns it off.

## 1 Jan 2027

- **xol-lease knows the cards.** With more than one card the hook now looks before it swaps: a job goes beside the model when a card the model does not hold has room, work for a service on such a card is left alone, and when somebody else holds the bigger card the job is refused with the ways out, because unloading the model would not make room. New `xol-cardmap` shows the cards and the verdict, and `--wait GIB -- COMMAND` starts a job once there is room. Programs that ran out of card memory are remembered. A frame no longer waits for or unloads a ComfyUI on a card the model does not hold. With one card everything works as before. Tested on fake cards, and the map on a 4090 + 3060. [Tool and skill](../../tools/xol-lease/README.md)
- **Trunk overlays for Mistral 5 Nano** (`XOLOTL_TRUNK=FILE[,FILE]`, Xolotl-Ada): a fine-tune or a LoRA loads as small files over a pack, without a second pack, and nothing runs beside the model. `tools/convert/mistral5_trunk.py` makes them from a Hugging Face repo, a folder or a PEFT LoRA on the shared experts. An overlay made for another release is refused, and the overlays are part of a saved conversation's identity. With Concise v2 (detectivevoke) and HalfWit (commonsensei) stacked on our 3.0 bpw pack, Gauntlet v3-small gave 5.83 of 6 at 22.8K tokens and 2 minutes a run (6.0, 5.5, 6.0); as released 4.50 at 113.4K tokens and 10 minutes, one run. One run moves by up to a point, so this shows no loss, not a gain. Hard maths, long chats and pictures were not tested with them. [How and all numbers](../../src/ada/docs/models/mistral5.md#trunk-overlays)
- **Mistral 5 Nano (95B) on one RTX 3060 12GB** with about 36 GB of RAM: 39-40 tok/s, and messages start 2 to 6 times sooner. A 420-token message is read in 2.0 s instead of 11.7 s, 11.9K tokens in 16.8 s instead of about 35 s. The prompt now copies in only the experts its router chose, 32 at a time, while the CPU computes those that few tokens use. Before, every expert that was not on the card crossed the bus for each piece of the prompt. This is for packs that mix MXFP4 and EXL3 experts on one card. Measured on the 3060; a single RTX 40 takes the same path, there it was only compiled. `XOLOTL_PROMPT_EXPERTS=staged` goes back. [How to run it](../../src/ada/docs/models/mistral5.md#one-12-gb-card)
- Also for Nano on one card: writing is about 20 % faster (33 -> 39-40 tok/s on the 3060). More experts sit on the card while the conversation is short, a prompt's most used experts stay for the answer, and the drafter gets its missing experts from the CPU.
- `--route-prior` works for Nano. Off by default, it changes the output. `--route-tail-skip` and, for PCs short on RAM, `XOLOTL_FILE_COPIES=1` are there to try too: both off by default, neither measured on Nano yet.
- Installer: `nemochonk` is offered for 12 GB cards. With cards of different kinds in one PC, a card of 20 GB and up is the main card before a smaller one.
- `xol-lease-hook`: fewer needless swaps. Version checks, `pip`, `xol-lease --status`, torch on the CPU and GPU words inside strings no longer unload the model, because Python is now read by its syntax tree. `XOL_RELEASE=0` in front of a command runs it without a frame. [Tool and skill](../../tools/xol-lease/README.md)

## 31 Dec 2026

- **Xolotl-Ada on Ampere (`sm_86`, RTX 30 as main card):** `-DCMAKE_CUDA_ARCHITECTURES=86` now builds all 5 Xolotl-Ada models (`mistral5`, `deepseek41`, `qwen4exp`, `museglimmer`, `qwen35moe`). Added `src/ada/include/xolotl/kernels/e4m3_sm86.cuh` — a 5-instruction branchless bit-exact E4M3 -> FP16 unpack (`PRMT + shift/mask + HMUL2*256`, 0 bit mismatches across all 254 finite codes) and FP16 tensor-core `m16n8k16` fallback for `mma.e4m3` (cutting `hc_fp8_mix::combine_stream_down` from 27,552 to 5,008 SASS instructions and eliminating `STACK:48` spills in `down_small`). On one RTX 3060 12GB + 17.5 GiB RAM (NVMe, DFlash 2, zero 4090 usage), Venus 15 GiB runs at **71.5 tok/s** code decode and **809 tok/s** prompt prefill (`87.47 %` top-1, KL `0.1302`, PPL `7.655` vs RTX 4090's `87.17 % / 0.1314 / 7.699`). Updated `xolotl_models/cards.py` so `xolotl setup` / `xolotl build` support RTX 30 cards for `ada`.
- **Agent-Venus-35B-A3B XQ-EXL3** ([Hugging Face](https://huggingface.co/IndrasMirror/Agent-Venus-35B-A3B-XQ-EXL3)): 19 GiB (`89.29 %` top-1, KL `0.0974`, PPL `7.717` vs Q8_0c `7.753`) and 15 GiB (`87.17 %`, KL `0.1314`, PPL `7.699`) packs with DFlash 2, vision, MTP, and an optional 656 KB rank-2 uncensor sidecar (`Agent-Venus-35B-A3B-uncensor.abl2`, layers 8-33 `s=1.25`: JBB thinking refusals `30/30 -> 0/30`, XSTest over-refusal `3/20 -> 0/20`). Gauntlet v3-small on RTX 4090: **5.70 / 6** clean (MTP), **5.92 / 6** (5/6, 60K tokens, 280 tok/s) with DFlash 2 + Sparkle/Unbound LoRA.
- **Installer & Hub:** `xolotl_models.hub draft` now auto-includes `config.json` in `xolotl.json` variant file lists so Hugging Face tracks downloads on `.xolotl` repos.
- **Windows & Ada fixes:** replaced POSIX `stat::st_mtim` with `xolotl::platform::file_mtime_ns` in `deepseek41/{lora,model}.cpp` ([#287](https://github.com/Indras-Mirror/Xolotl/issues/287), kelheor); merged PRs [#281](https://github.com/Indras-Mirror/Xolotl/pull/281)–[#286](https://github.com/Indras-Mirror/Xolotl/pull/286) (reordered tool-call args, token-limit markup guard, CI Linux+Windows Ada/installer tests, `answer-loop-tokens`, Metal skip for Ada-only PRs, Windows live-conversation tests; trojy13).

## 30 Dec 2026

- New on Xolotl-Ada: **MiniCPM-o 5.5**, a 35B MoE that hears, sees and speaks at the same time. One engine runs the live conversation (`--live`, the page at `/live` or the WebSocket `/v1/live`) and answers text requests with tools beside it. The small models for hearing, eyes and voice go on a second card, an RTX 3060 is enough. With our 16 GB file all 262K of context stay on an RTX 4090, 102 tok/s at 248K. Files on [Hugging Face](https://huggingface.co/IndrasMirror/MiniCPM-o-5.5-XQ-EXL3-Uncensored), [how to run it](../../src/ada/docs/models/minicpm-o-5.5.md). Linux only so far.
- Installer: `xolotl status` shows the port a running server really has when the usual one was busy ([#271](https://github.com/Indras-Mirror/Xolotl/pull/271), trojy13). Relative paths given to `xolotl build` count from the folder you are in, for the build and for its log ([#272](https://github.com/Indras-Mirror/Xolotl/pull/272), trojy13).
- Windows: `xolotl.cmd` starts from a profile folder with letters outside ASCII, Greek or Japanese for example. Before, it ended with `No module named xolotl_models` ([#273](https://github.com/Indras-Mirror/Xolotl/pull/273), trojy13). Run `install.ps1` again to get the new one.
- Xolotl-Ada, `/v1/responses`: a tool call the model started and did not finish is now reported as incomplete, and so is the response. Before, it said completed ([#274](https://github.com/Indras-Mirror/Xolotl/pull/274), trojy13).
- Xolotl-Ada, `--no-grammar`: `parallel_tool_calls: false` is kept, the reply stops after the first complete call ([#275](https://github.com/Indras-Mirror/Xolotl/pull/275), trojy13).
- Xolotl-Ada docs: how to keep `--route-prior` off, 0 is not a valid value ([#276](https://github.com/Indras-Mirror/Xolotl/pull/276), trojy13), and four file and memory tests that run on Windows without a model ([#277](https://github.com/Indras-Mirror/Xolotl/pull/277), trojy13).

- Xolotl-Ada on Windows, DeepSeek: a large picture is read in 1.5 s, before it could take more than a minute. Windows moves the image encoder into normal RAM when the card is full, so the engine makes room for it first ([#278](https://github.com/Indras-Mirror/Xolotl/pull/278), trojy13). Linux is unchanged.
- Windows: the line that `xolotl setup` prints to add the launchers to PATH no longer uses `setx`, which cuts a long PATH at 1,024 characters ([#279](https://github.com/Indras-Mirror/Xolotl/pull/279), trojy13). `xolotl.cmd` also starts from folders of your own choice with letters outside ASCII ([#280](https://github.com/Indras-Mirror/Xolotl/pull/280), trojy13).

## 28 Dec 2026: the ablation switch for Glimmer 1.5 on Xolotl-Ada

- `--ablate` with a file that has a `GATE` record (`Muse-Glimmer-1.5-uncensor-switch.abl2`) switches the projection on per prompt, as `xolotl-glimmer --abl-proj` does. It stays off for sexual content
  involving minors. Everything else runs on the plain weights with the same answers: [docs/GLIMMER.md](../GLIMMER.md#on-xolotl-ada). The other models refuse such a file, because always on it would lose that check.
- Xolotl-Ada, `--vram-reserve-mib` as room for a program that stays open beside the model: what other programs take of it after the start is no longer kept free a second time. With 6 GiB of reserve and
  Unreal Engine holding 6.5 GiB, prompts stopped with "not enough free device memory"; now short and 17K-token prompts and follow-ups run beside it, and the reserve comes back when the program closes. Linux only.
- Xolotl-Ada, Mistral 5 Nano: a prompt with several pictures and a short text between them could answer only `<unk>`. The short text moved experts on the card while the pictures were still read from their old
  places; the places now hold until the prompt is read. Same speed.
- `xolotl update` rebuilds Xolotl-Ada when the EXL3 kernel file it shares with the main engine changes, and leaves the other engines alone when only Ada changed ([#258](https://github.com/Indras-Mirror/Xolotl/pull/258), Pybsama).

- Xolotl-Ada on Windows, DeepSeek with automatic RAM sizing: experts left on the SSD are read around the file cache, so free RAM stays above `--ram-reserve-mib`. On the author's PC (4090, 128 GB, reserve 20 GiB) the lowest
  free RAM went from 17 to 25 GiB, and an 8K-token prompt from 8.7 to 7.0 s. Linux reads as before ([#260](https://github.com/Indras-Mirror/Xolotl/pull/260), trojy13).
- Windows: `xolotl run` starts the server with its arguments whole and returns its exit code, and `xolotl stop` ends the server that `run` started. Before, names with spaces arrived in pieces and `stop` found no server. `stop` ends it at
  once there; Ctrl+C in its window is the clean stop. Linux is unchanged ([#263](https://github.com/Indras-Mirror/Xolotl/pull/263), trojy13).
- Community benchmark: DeepSeek-V4.1-Flash-1214 on Xolotl-Ada on Windows 11, one RTX 4090 and 128 GB of RAM, 209 agent replies, 39.4 tok/s median ([#264](https://github.com/Indras-Mirror/Xolotl/pull/264), trojy13).
- Windows: `xolotl build deepseek-ada` compiles with Visual Studio 2022 Build Tools. Before, it stopped at the path of the compiler set-up, and a checkout with Windows line endings failed the check of `flags.toml`
  ([#265](https://github.com/Indras-Mirror/Xolotl/pull/265), trojy13). The installer guide has a section for an RTX 4090 on Windows 11 ([#266](https://github.com/Indras-Mirror/Xolotl/pull/266), trojy13).
- Windows: the installer no longer picks a port that another server listens on ([#267](https://github.com/Indras-Mirror/Xolotl/pull/267), trojy13), and its tests pass on Windows as on Linux ([#268](https://github.com/Indras-Mirror/Xolotl/pull/268), trojy13).
- Community benchmarks on Windows 11, one RTX 4090, DeepSeek-V4.1-Flash-1214 on Xolotl-Ada, 229 of 384 experts a layer on the SSD: `XOLOTL_PROMPT_PRIOR=0.5` took the first text of a follow-up from 4.87 to 2.17 s (median of 15, two of 18
  short answers changed; [#269](https://github.com/Indras-Mirror/Xolotl/pull/269), trojy13). The drafter had 67.9 % of its tokens accepted in English and 15.9 % in Greek, 39.5 and 37.8 tok/s ([#270](https://github.com/Indras-Mirror/Xolotl/pull/270), trojy13).
- Xolotl-Ada: a Tesla V100 as a decode peer for DeepSeek V4.1 EXL3 beside an Ada main card, with `-DPEER_VOLTA=ON` and CUDA 12.9. Off by default; the normal build still needs CUDA 13. Experimental. On the author's PC
  (4090 + V100, two rounds of six short requests in total) it takes 13.8 GiB of weights out of RAM and writes 71 tok/s, 68 with the 4090 alone; 34 before the kernel for one to four rows
  ([#259](https://github.com/Indras-Mirror/Xolotl/pull/259), [#261](https://github.com/Indras-Mirror/Xolotl/pull/261), Aimstrange, after astaradanov's port).

## 27 Dec 2026: Glimmer 1.5 on Xolotl-Ada

- Xolotl-Ada runs Muse Glimmer 1.5, our XQ-EXL3 file included, with its DFlash 2 drafter and pictures: 232 tok/s on code and 103 on chat on a 4090, where `xolotl-glimmer` does 226 and 81 on the same
  chats. How to make the pack, the numbers and what is missing: [docs/GLIMMER.md](../GLIMMER.md#on-xolotl-ada). The EXL3 kernels are the same source file as the main engine's.
- `STRATA_DSPARK_COST=1` (off by default) learns the costs of all three context lengths, not only the shortest. Found by @NektoDron ([#120](https://github.com/Indras-Mirror/Xolotl/issues/120)).
- `/v1/messages`: `chat_template_kwargs` with `enable_thinking: false` switches thinking off for one request.
- `xolotl-pointer` reads screens larger than one prompt batch, and `tools/pointer/point_server.py` answers "where is it" over HTTP: [docs/POINTER.md](../POINTER.md).

## 27 Dec 2026: Xolotl Focus v2, thinking loops, waits for free RAM, Focus per request

- **[Xolotl Focus v2](../../src/ada/docs/models/deepseek41.md#xolotl-focus-shorter-thinking)** (`focus/ds41-1214-focus-v2.str`, 160 KB, 8 layers 18–32): combines the end-of-thinking direction with a second orthogonalised direction that pushes down post-answer sanity loops (captured from 18 of 1214's own long traces). Six agent tasks (Gauntlet v3-small, mean of three runs): **5.42 score** (including a 6/6 run) and **28.0K tokens** against 4.83 / 37.0K for v1 Strong and 4.83 / 84.9K with Focus off; 593 s vs 767 s on the same engine split (23 % faster). On 60 unseen maths problems: `0.838x` the tokens of a plain end-of-thinking push (58/60 vs 57/60 right). Selected by `xolotl setup`'s optional `focus` extra; off by default.
- Fixed a rare prompt-reading error in DeepSeek-V4.1 (`"an STQ expert blob does not fit the read ring"`): a wrong ahead-guess whose SSD read was still running kept its slot in the ring until the read finished, and the next requested expert failed instead of waiting (`FileAhead::wait_dropped()`).
- Xolotl-Ada no longer plans its RAM experts into the disk metadata Linux holds in RAM. After programs had walked over 2.4 million files that was 8 GiB, counted as available. The model filled it, Linux swapped 20 GiB of the
  model out, and the load hung. The engine now leaves out all but 1 GiB of it. On that PC (110 GiB) DeepSeek 1214 loads in 44 s with 35 MiB of it in swap, with 238 instead of 257 of 384 experts a layer in RAM. With less than 1 GiB of metadata the plan is as before.
- Xolotl-Ada on Linux pins the RAM experts while they are read, not after, and gives their RAM back on four threads. DeepSeek 1214 with 87 to 90 GiB in RAM: loaded in 34 to 35 s, 43 s before; `/unload` takes 6 s. `XOLOTL_PIN_AHEAD=0` pins after the reads.
- `xol-lease` sees services a job starts with `systemd-run` or `systemctl`: it waits until they are up or done and stops them before the model comes back. It writes down which programs held a card, and how much of it.

From trojy13's two days of agent work on Windows 11 with one RTX 4090 ([#250](https://github.com/Indras-Mirror/Xolotl/issues/250)).

- A thinking that repeats the same passage word for word is closed and answered, not only one that repeats a single token. The passage has to repeat over at least 256 tokens (`thinking-loop-tokens`) and two
  whole further copies. On 2,829 saved thinking texts it stopped 125, and two of those would have got out by themselves.
- The serving RAM guard acts a little below `--ram-reserve-mib` instead of at it: 16 GiB for a reserve of 20, 12.5 for 16, unchanged up to 2. What the experts leave free at the start is the same as before.
- Below that line a prompt of up to 4,096 new tokens starts at once while half of it is still free, and one short rise of the free RAM no longer brings the 30 second wait back for the next request.
- DeepSeek with [Xolotl Focus](../../src/ada/docs/models/deepseek41.md#xolotl-focus-shorter-thinking): `"focus"` in a request sets the strength for that answer, `0` to `2`, `false` for off. `XOLOTL_STEER=FILE:0` loads the file and leaves it off until a request asks.
- DeepSeek: a second `</think>` in the visible answer, after a thinking that closed too early, is no longer sent as text.

## 25 Dec 2026: Xolotl Focus, shorter thinking for DeepSeek 1214

- [Xolotl Focus](../../src/ada/docs/models/deepseek41.md#xolotl-focus-shorter-thinking) is a 120 KB file that Xolotl-Ada applies while the model runs (`XOLOTL_STEER=FILE[:SCALE]`, off by default, changes the answers). Six agent
  tasks, mean of three runs: 37.0K tokens and 554 s with the strong file, 84.9K and 1,251 s without, at the same score. On hard maths (AIME 2025, 30 problems) it missed two where the API missed none.
- `src/ada/tools/focus/` makes such a file from finished answers, with the engine started with `XOLOTL_STATE_MEANS=FILE:OPEN,CLOSE`. The direction is [Concept's](../WSP.md).
- Xolotl-Ada, Qwen4-35B-A3B: `--ablate` also reads our ABLQ, ABL2 and ABL3 sidecars, applied to what each mixer and each expert layer writes. With our public `Qwen4-35B-A3B-uncensor.abl2` it refused 0 of 100 harmful prompts, without it 95.
- `xol-lease --expect` counts only regular files, and a dangling link beside a finished file no longer breaks the report ([#239](https://github.com/Indras-Mirror/Xolotl/pull/239), Pybsama).

## 25 Dec 2026: Qwen4-35B-A3B on Xolotl-Ada, with a bitrate per expert

- Xolotl-Ada runs `qwen4exp` packs on one RTX 40 card: Basalt-Ada's Qwen4 code of 24 December, part of the default build. Basalt's own packs open as they are.
- EXL3 experts of one layer may have different bitrates (1.5 to 6 bits, gate and up one, down its own). `tools/convert/qwen4_exl3.py` makes such a pack from a `qwen4exp` pack and an EXL3 sidecar.
- [Two packs](https://huggingface.co/IndrasMirror/Qwen4-35B-A3B-XQ-EXL3-Uncensored), RTX 4090: 341 / 769 / 285 tok/s (conversation / structured output / prose) with 15.4 GiB of experts, 319 / 697 / 280 with 19.0 GiB. KL to Q8_0 0.134 and 0.130 where Basalt's NVFP4 file has
  0.151: [numbers](../../src/ada/docs/models/qwen4-35b-a3b.md).
- `exl3_gateless_parity` and `exl3_mixed_parity` build without `-DBUILD_TESTING=ON`, which does not configure in this tree because most of upstream's tests are not in it.

## 24 Dec 2026: DeepSeek: a freeze is fixed, long prompts read faster

- Fixed: with drafting off (`--spec 0`) a one-shot run could hang after a long prompt, before the first token. CUDA loads a kernel at its first launch and may wait for the card, and the
  card was waiting for the program. It froze 3 times out of 3 before and ran 4 times out of 4 after.
- Xolotl-Ada, RTX 4090 + RTX 3060: a 19.7K prompt reads at 1,959 tok/s and 37.2K at 2,267, replies come at 56 to 65 tok/s: [numbers](../../src/ada/README.md#speed-deepseek-v41-flash-1214).
- **Changes the answers a little, on by default:** prompts of an all-EXL3 pack are read up to 24,576 tokens at a time (16,384 before), and the Engram layer's keys and values come from one BF16 product.
  KL to the older way 0.013, where two runs of the older way differ by 0.0105; the loss is the same: [table](../../src/ada/docs/models/deepseek41.md#long-prompts).
  Off: `XOLOTL_PROMPT_CHUNK=16384 XOLOTL_ENGRAM_CUBLAS=0`, then 19.7K reads at 1,573 tok/s and 37.2K at 1,948.
- `XOLOTL_PROMPT_PRIOR` (off by default) changes the output more than the one text we had measured said: on six texts the same top token in 92.4 % of the places at 0.5, 87.6 % on the worst.
  `XOLOTL_PROMPT_PRIOR_CARDS=N` is new and costs more still: [table](../../src/ada/docs/models/deepseek41.md#lossy-flags).

## 24 Dec 2026: xol-lease checks a job before the model steps off

- A command that does not parse, a script or JSON file that is missing or broken, a full disk or a failed `--check CMD` is refused within a second, with the model still loaded.
- The same job is refused after it failed twice in two hours and nothing in it or the scripts it starts was changed. `--force` overrides both.
- The report names what an exit code of 0 hides: error lines in the output, the ComfyUI node that failed and why, the new files, how long the cards worked.
- The frame tests use a fake `nvidia-smi` and run in three parts at once, so they no longer need an idle PC. [Tool and skill](../../tools/xol-lease/README.md)

## 24 Dec 2026: DeepSeek writes about 7 % faster

- Xolotl-Ada, RTX 4090 + RTX 3060, two chats through the server: 54.3 -> 59.2 and 57.7 -> 60.3 tok/s, no more drift from the model than before: [numbers](../../src/ada/README.md#speed-deepseek-v41-flash-1214).
- The main card's expert slots follow the last few dozen tokens: look-ups fade to a half every 8 decode windows instead of being halved every 256 tokens (`XOLOTL_KEEP_WINDOWS`, `XOLOTL_KEEP_MARGIN`).
- The next layer's experts are guessed while a layer computes, and the best two that no card holds are copied, or read from the drive, before they are asked for
  (`XOLOTL_AHEAD`, `XOLOTL_DRIVE_AHEAD`): [how](../../src/ada/docs/models/deepseek41.md#memory).
- `XOLOTL_PROMPT_PRIOR=0.5` (off by default, changes the output): prompts lean away from experts that only the drive holds, messages of 0.5K to 3.2K tokens
  are read in 14 % less time: [numbers](../../src/ada/docs/models/deepseek41.md#lossy-flags).
- `XOLOTL_WINDOW_TAIL=N` times the last N tokens of a one-shot prompt as decode windows, `XOLOTL_WINDOW_LOGITS=FILE` writes their logits: two builds compared on the same text.

## 24 Dec 2026: DeepSeek reads long prompts 1.4x faster on a card with a helper in a slow slot

- Xolotl-Ada, RTX 4090 + RTX 3060 on PCIe 3.0 x4: 40,000 tokens in 18.9 s, 27.6 s before, same tokens out: [numbers](../../src/ada/README.md#speed-deepseek-v41-flash-1214).
- A second card whose link is under half as fast as the main card's no longer computes its experts in a long prompt: they are copied to RAM one layer ahead (640 MiB pinned)
  and the main card computes them. Cards on equal links split the work as before.
- Pictures and text go through in the same chunks. A 4K prompt with three pictures takes 9.2 s instead of 18.6. The first token was the same in all 8 picture prompts tested.
- The Engram layer's keys and values are one BF16 product instead of 8 rows at a time, embeddings are read by 8 threads, and there are 12 stage buffers.

## 24 Dec 2026: DeepSeek 1214's drafter with 192 experts at 2 bits

- [`drafter/DSpark-1214-192x2bit.gguf`](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored/tree/main/drafter): 96, 64 and 32 experts a
  stage at 2 bits (EXL3, each fitted to the inputs it sees) in less room than the 32 a stage at 4 bits of before (1.6 against 1.7 GB). Tokens a pass with five guesses on held-out text:
  agent work 2.98 -> 3.60, code 3.58 -> 3.79, story 1.83 -> 1.88; all 384 experts at 4 bits give 3.61, 3.80 and 1.91.
- In the server the same chats went from 53.0 to 54.4 tok/s, a real session at 86K to 95K of context ran at 56 tok/s: [numbers](../../src/ada/README.md#speed-deepseek-v41-flash-1214).
- Xolotl-Ada reads another drafter with `XOLOTL_DRAFTER=<file>`: any number of experts a stage, at 4 bits or as EXL3. A layer of the drafter's experts takes 232 us at 2 bits, 288 us at 4.
- [`tools/draft_train`](../../tools/draft_train/README.md): records a model's own prompts (`XOLOTL_PROMPT_RECORD`), picks the drafter's experts from them, squeezes them, trains the rest and writes the file.
- A chat whose message ends with a picture gets its earlier thinking back: the server looked for the text only at the very end of the prompt.

## 24 Dec 2026: the installer knows the new models and any card

- `xolotl setup` offers DeepSeek 1214 and Mistral 5 Nano (NemoChonk) on Xolotl-Ada: it checks for CUDA 13 and GCC 13 first, builds `src/ada` and starts its own server.
- Cards are placed by memory and CUDA capability instead of "24 GB" and "12 GB" classes: a 4090 + 3090 now uses the second card (it did not before), 8, 16, 32 and 48 GB
  cards get their own answer, any RTX 30 or 40 card can help an RTX 40 in Xolotl-Ada, and an old card for the screens no longer stops the build. Cards nobody has
  run an engine on are marked "not tested".
- New releases on our Hugging Face account show up by themselves once the repo holds a `xolotl.json`: [docs/XOLOTL_INSTALL.md](../XOLOTL_INSTALL.md#new-models-without-an-update).
- `xolotl list` judges disk space by the fastest drive with room, as setup does, not by the folder it is started in.
- Xolotl-Ada on Windows loads packs whose Engram tables are two files, which DeepSeek 1214 has: #235, reported and fixed by kelheor.
- The Qwen4 "Rayn" test file is gone from the list and the README.

## 23 Dec 2026: faster EXL3 kernels, DFlash 2 and a per-prompt ablation switch for Glimmer

- The EXL3 matrix kernels decode with fixed shifts and read two tile columns against one set of inputs, one launch takes up to 16 rows (8 before).
  Same output bit for bit; `XOLOTL_EXL3_PAIR=0` runs the old ones. Kernel time a call, 4096 x 2048 at 2.5 to 5 bits, 1 row: RTX 4090 13 -> 10 us,
  RTX 3060 about 50 -> 29 us. 6656 x 19968 on the 4090, 3 bits, 16 rows: 121 -> 72 us. Routed experts: 4090 20 to 37 % less time below 4 bits and none at 4,
  prompts 17 to 38 % less. Xolotl-Ada has its own EXL3 kernels: the same change made no measurable difference there (DeepSeek 1214, Mistral 5 Nano), so it is not in.
- `xolotl-glimmer --dflash` reads DFlash 2 drafters; `--dflash-min-p P` drafts only while the chance that all drafts are kept is at least P.
  Glimmer 1.5 XQ-EXL3 4.45 bpw on the 4090, greedy, harmonic mean of six prompts: 41 tok/s plain, 56 with `--ngram 8`, 123 with the drafter.
- `--abl-proj` files can hold a switch (a GATE record): the projection comes on only for a prompt the model would refuse, every other request runs on
  the plain weights: [docs/GLIMMER.md](../GLIMMER.md).
- The same kernels in the Qwen4 engine (Ember 35B, EXL3): writing 227 -> 231 tok/s, reading 2,464 -> 2,545 (means of two runs each).
- Muse Glimmer 1.5: tool results carry the function's name. The 1.5 chat template refused them without it, so every turn after a tool call failed with a 400.
- [docs/GLIMMER.md](../GLIMMER.md) and the example config are for 1.5 now, and `xolotl get glimmer-1.5` downloads
  [the release](https://huggingface.co/IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored). The example config reads in batches of 1024.
- Glimmer reads prompts about twice as fast: EXL3 matrices go through int8 products (the wide FFN ones) or fp16 accumulation (attention) instead of
  fp16 with fp32 accumulation, and the attention mask is made on the card instead of being copied to it every batch. RTX 4090, 19K-token prompt:
  1,612 -> 3,133 tok/s. Against BF16 the KL is 0.1237, 0.1248 before. `XOLOTL_EXL3_PROMPT=exact` is the old way.
- Glimmer keeps pictures and video between turns: before, a chat was read again from its first picture on at every turn. A changed picture is noticed.
- New for Glimmer, tried on short runs only: `--lora FILE.gguf[:SCALE]`, and `--kv-host` (the global layers' K/V in RAM; same top token as without it on 99.5 % of 213 positions).
- `xolotl opencode` keeps commas inside quoted text when it merges an existing OpenCode config: #233, Pybsama

## 22 Dec 2026: Muse Glimmer 1.5 pictures and native video

- The server writes Glimmer's own video layout (`"video_pad": "<|video|>"`, `"video_mode": "native"`): 2 frames a second, two frames a chunk with
  its time. Tried on the 1.5 model with a picture and a 40 s clip. 1.5 needs its own vision file and a picture reader built with a llama.cpp from
  18 December or later: [docs/GLIMMER.md](../GLIMMER.md).

## 22 Dec 2026: Mac setup counts the repack

- The disk warning of the Mac setup includes the separate GGUF it writes for Metal when a model comes in more than two shards (103.9 GB for UD-Q5_K_XL): #230, Pybsama

## 22 Dec 2026: xol-lease, the model steps off the cards and comes back

- **[tools/xol-lease](../../tools/xol-lease/README.md)**: runs a job with the resident model unloaded and brings it back afterwards, also when the job is killed. The caller
  sets what the job should look like (expected files, tests, forbidden output, stall and time limits); as soon as that no longer holds the model returns
  with the reason. A `PreToolUse` hook and a `SKILL.md` for agents, tests against a fake engine.
- Xolotl-Ada with `--conversation-cache-disk-mib`: DeepSeek-V4.1-Flash-1214 with a 73K-token chat, unloaded completely and loaded again: next turn 2.6 s instead of 47 s.
- Xolotl Direct: the card-to-card link looks further for a free address range. Every engine start leaves one behind until the reboot, so after many
  starts the link was given up (`xolcard map ... File exists`).

## 22 Dec 2026: Xolotl Direct in Xolotl-Ada, drive and both cards

Opt-in, Linux only, measured on one box. Setup, numbers and safety: [docs/XOLOTL_DIRECT.md](../XOLOTL_DIRECT.md).

- **Card to card** (`xolcard`, a new kernel module): the second card reads and writes a piece of the main card's VRAM over PCIe on the stock driver. DeepSeek and Nano
  use it by themselves when the modules are loaded; `XOLOTL_CARD_LINK=0` turns it off.
- **NVMe direct for prompts** (`XOLOTL_NVME_DIRECT=512`): the drive writes a prompt's disk experts straight into VRAM. The window holds experts between prompts.
- **NVMe direct while writing** (`XOLOTL_NVME_DECODE=96`): about +6 % on long replies, close to the noise.
- **Without any module**: experts stay in VRAM through a prompt, borrowed slots come back filled, and the second card gets a longer queue.
- 1214, ten chat turns: 99.6 s that morning, 57.1 s with everything but NVMe direct, 53.9 s with it (`--route-prior 0.5`). At 0.7, a 19.7K prompt reads at 1,226 tok/s and
  300 tokens are written at 37.4 tok/s.
- `kernel/xolotl-direct/install-boot.sh` loads the modules at every boot; a module that does not fit the running kernel or driver is skipped.

## 22 Dec 2026: DeepSeek-V4.1-Flash-1214 XQ-EXL3 on Xolotl-Ada

- **Mixed layers**: one layer's experts may be EXL3, Q2_0 (our ternary), Q3_K and MXFP4 at the same time, on the main card, the second card, the CPU pool
  and the prompt path. Every expert is carried over with the same values as the GGUF release.
- **Expert tier**: a pack larger than RAM + VRAM used to give every place the largest expert's size. RAM places and second-card slots now take their
  experts' own sizes: 111 of 384 experts a layer stay on disk on a 4090 + 3060 with 110 GB of RAM (4090 alone with places of one size: 276).
- **Prompts** read a layer's disk experts side by side (`FileAhead`) while the card runs the others: 19.7K tokens 548 -> 976 tok/s, a short turn 6.0 -> 3.8 s
  (`--route-prior 1.0`).
- **Shorter waits between turns**: ten follow-up turns of 140 to 2,700 new tokens took 59 s to their first tokens instead of 88 (4090 + 3060 in a PCIe 3.0 x4
  slot, `--route-prior 0.5`). A turn of 1,025 to 2,048 tokens is one pass instead of two; a second card on a narrow link computes only the experts it holds
  and is not handed more; the drive reads the next layer's likely experts while the cards work on this one.
- 1214's FP8 rounding of the attention output, `--ablate` for DeepSeek, Engram tables in files beside the pack, Q2_0 experts on the fast CPU kernels.
- Speed and what `--route-prior` costs: [src/ada/README.md](../../src/ada/README.md#speed-deepseek-v41-flash-1214). The previous engine (`tools/v41`) stays for the
  GGUF release and for main cards older than RTX 40.

## 22 Dec 2026: Mistral 5 Nano engine, worktrees merged

- **`src/ada` is a new engine, Xolotl-Ada** (`xolotl-ada`), built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) `349ca9f799` and
  [Basalt](https://github.com/jesdga95/basalt) (MIT). Ours on top: packs that mix EXL3 (1.5 to 6 bits) and MXFP4 per expert, one device-planned
  call for eight trellis bitrates, trellis weights decoded straight to MXFP8 for prompts, gateless EXL3 on the CPU pool, `--ablate`, and a RAM
  copy of the second card's experts so prompts do not read them back over its link (a 350-token turn 3.45 -> 1.0 s on a PCIe 3.0 x4 card).
- Speed and settings: [src/ada/README.md](../../src/ada/README.md). Quality of the 3.0 bpw pack against the MXFP4 original, 841 positions
  of model-written text: KL 0.018, top-1 98.0 %.
- It holds the DeepSeek V4.1 model as well (next entry up).
- Names and the pack format are Xolotl's: model files are `.xolotl`; packs written by Basalt's converter still open.
- **The previous engine moved to `src/mistral5_hf`** (`xolotl-mistral-hf`, off by default, `-DXOLOTL_BUILD_MISTRAL_HF=ON`): Mistral's own safetensors,
  RTX 30 as the main card, calibration and logits dumps. It gained EXL3 expert and trunk sidecars, `--abl-proj`, `--logits-dump` and a
  repeatable CPU lane.
- `xolotl-glimmer --abl-proj`: run-time ablation sidecar for Muse Glimmer.
- DS4.1: split stages after the first no longer skip or cut compressed attention on one-token passes
  ([#210](https://github.com/Indras-Mirror/Xolotl/issues/210)).

## December 2026

- **18 Dec** - `STRATA_ROUTE_FUSE=1` routes as the stock chain again (#210) : the fused DS4.1 router took softplus as
  `logf(1 + expf(x))` while llama.cpp's `op_softplus` became `log1pf(expf(x))` (74bca3950, inside our pin), so the fused
  op drifted from the stock router on every GPU (57 % of router logits in [-12, 12] gave a different score under
  `-use_fast_math`, up to 1 % relative, worst for negative logits) - enough to flip near-tie expert picks.  One line in the
  ggml patch.  Default (fuse off) unchanged.  Credit @Adamyno (traced the logit drift to ROUTE_FUSE on sm_75).

- **18 Dec** - RTX 20 (sm_75) builds the whole tree (#209) : m16n8k16 MMAs become two m16n8k8 on Turing
  (`exl3_gemv.cu`, `dense_kernels.cu`, `inkling_fused.cu`; bit-identical on a test tile), cp.async becomes a plain copy,
  and the dense flash attention turns itself off where a block cannot opt in to 99 KB of shared memory
  (`STRATA_DENSE_TC_ATTN=1` forces it).  Q2_K Engram tables in both DS4.1 readers (#211).  macOS: `MADV_HUGEPAGE`
  guarded in layer.cpp.  Credit @Adamyno (the sm_75 report and the Q2_K reader).

- **17 Dec** - Inkling serve: a thinking block after the answer is reasoning, and the budget bounds it : Inkling is
  looped and writes more than one thinking block; after answer text began, a later block reached the client as answer
  text (a 401K live session saw a 5,270-token deliberation dumped into the answer and cancelled).  Every thinking
  block - before or after the answer - is now emitted as reasoning items, and `InklingOutputParser.state` reads
  "reasoning" while any thinking block is open, so the thinking budget, the wrap-up, the reasoning loop check and a
  forced call treat a re-opened block as they do the first.  Validation: tests/test_inkling_serve.py 35 passing
  (was 33; one assertion flipped, two added); live, a looping turn ended on its own (`reasoning_recoveries` 1, repeat
  coverage 0.389, finish stop) and a `reasoning_budget_tokens` 8 request wrapped up and answered.  Not run: a live
  post-answer re-open (unit-tested; the live proof is indirect - the loop detector saw the loop in the reasoning
  channel).  Credit @mehzhure (the live 401K report).

- **17 Dec** - Inkling engine: an ADAPT turn that ends mid-plain no longer re-reads the whole prompt : a request that
  ends while adaptive drafting runs plain steps leaves the drafter's queued context unflushed (up to 16 positions
  behind); the next request appends, `dspark_rewind` refuses to move ahead of the drafter, and the reset path re-reads
  the entire prompt.  Live at 385K: every append-eligible turn cost 400.1-428.5 s with 0 reused; after flushing the
  queue at request end (`spec_flush`, one call), the same session appended with 384,691 of 385,454 reused (99.8 %) and
  a 1.75 s prompt.  Found and verified with the new `XOLOTL_INKLING_RESUME_DEBUG` lines.  Output text unchanged: the
  flush only feeds the drafter the context it was owed.  Credit @mehzhure (the live 385K session and reports).

- **17 Dec** - Inkling engine: `XOLOTL_INKLING_RESUME_DEBUG` logs every resume decision (opt-in) : ids / fed / common
  sizes, each checkpoint's verdict (`pos>common`, `toks!=ids`, eligible), the append / checkpoint / reset outcome, the
  drafter rewind result, and checkpoint take / drop.  Off by default; the default path is unchanged.

- **17 Dec** - Inkling: the DSpark window stays at 32,768 (measured) : 65,536 decoded 23.9 against 30.2 tok/s with no
  acceptance gain (1.01 against 1.00 accepted a step; 65.4 against 83.8 ms a step) on one 381K-token prompt,
  always-draft, RTX 3090 Ti; 131,072 decoded 8.4 against ~32 tok/s on a live session.  Raising
  `XOLOTL_DSPARK_WINDOW` only costs speed at long context.  Credit @mehzhure (the live 131,072 number).

- **17 Dec** - Inkling: the DONE line reports the drafter's counts, and /metrics names `--dspark` : the engine's DONE
  line had literal `0 0` where drafts accepted / offered belong, and strata_control's `engine_info` only knew `--mtp`,
  so the Monitor said drafting was off while it ran.  Live check: a smoke request reports 15 offered / 11 accepted in
  /metrics and `drafting: mtp`.  Credit @mehzhure (the live report that exposed both).

- **15 Dec** - DeepSeek-V4.1-Flash-1214 support: same config / tensors / format as 1017; the engine now does 1214's FP8
  rounding of the attention output before `wo_a` (main attention + DSpark block) when the GGUF carries
  `deepseek41.attention.output_fp8` (written by `v41_gguf_meta` from the checkpoint's reference code) or with `--o-fp8` /
  `STRATA_O_FP8=1`.  1214's indexer-key change already matched the engine; prompt text is byte-identical to 1017.
  Notes in docs/DEEPSEEK_V41.md.

- **12-13 Dec** - DeepSeek-V4.1 with EXL3 experts (opt-in `STRATA_EXL3=<sidecar dir>`, experimental, for the coming XQL3 file):
  trellis experts on the decode, verify and prompt paths (prompt: `exl3::expert_grouped` with weights decoded once per 64
  rows, bit-identical to per-row), on the CPU pool (half-integer rates, AVX2) and on the `--remote-device` card; arena misses
  go over PCIe.  Release format: expert type 254 = "held by the EXL3 sidecar" (no GGUF bytes; the sidecar is then required).
  Also `STRATA_SHADOW_LAYERS` / `STRATA_SHADOW_USE_LAYERS` (per-layer shadow builds), the EXL3 RAM tier
  (`XOLOTL_EXL3_EXPERT_GIB`) and the DeepSeek-V4 SwiGLU clamp in the EXL3 expert kernels.  Kernels from exllamav3 (MIT) and
  Project Maya's exl3_cpu (MIT)
- **12 Dec** - Swift-Qwen4 (ukisai's attention-only fine-tune of Qwen4-35B-A3B, Apache-2.0) as a run-time tensor override:
  `XOLOTL_TENSOR_OVERRIDE=<side.gguf>` replaces every natively served dense tensor the side file also has (same name, type
  and shape) and refuses unless all of them matched.  Side file `Qwen4-35B-A3B-Swift-attn.override.gguf` (1.28 GB, 100 attention
  tensors Q8_0); exact vs a patched full copy (KL 0); with Sparkle + Unbound, paired n=100: MATH 89 -> 92 % at -18 % tokens,
  MMLU 85 -> 83 % at -6 % (within noise), three.js 6/8 vs 6/8 at -24 % tokens
- **12 Dec** - Hyper-connection read v4b (opt-in `STRATA_GR_V4=1`, 7-8 token windows only): the down read tiled in 512-column
  chunks with per-call scratch (no global state); T = 8 23.2 -> 15.2 us per call (nsys, Ember DF2 decode), slower than v3 at
  T <= 6 so it stays off there; gr_parity 0 failures, eval16 PPL 7.108 vs v3 7.137 (Q8_0 7.127).  Note: on Qwen4 a KL jump
  0.077 -> 0.105 from a summation-order change is route chaos (equal PPL), not a defect
- **11-12 Dec** - EXL3 models run natively (`--exl3 <dir>`, kernels ported from exllamav3, MIT, `third_party/exllamav3/`) :
  Ember-4-35B-A3B (Kryzern's EXL3 encode of Qwen4-35B-A3B, ~16.6 GB) at 285 / 264 tok/s decode @16K/32K, ~4,750 tok/s
  prefill, 127K prompt 8/8 recall at 228 tok/s; KL to Q8_0 0.181 (exllamav3 0.184); Gauntlet v3-small 6 sampled seeds 4.91
  vs the 29 GB XQ file 5.48.  Dense GEMV = one m16n8k16 MMA per tile + split-K; experts weight-once per expert group (decode and
  prompt); DFlash2 and `--mtp` under EXL3; `XOLOTL_LORA_STACK` shared-expert deltas on the EXL3 path; `xol-ember` wrapper.
  Checks: `exl3_ref_check` (host decode bit-exact vs exllamav3), `exl3_gemv_check` (GPU vs host oracle, `--bench`)
- **11 Dec** - Sparkle + Unbound (one rank-64 in-situ LoRA, Egzakta Kvark-Sparkle-2.1 + nokeep's Qwen4-35B-A3B-Unbound v1.2):
  Gauntlet v3-small on the 29 GB file 5.51 / 101K tokens (3 seeds) vs Sparkle alone 5.09 / 143K; LoRA rank cap 64 -> 256
- **11 Dec** - Heal LoRA trained inside the engine : the Qwen4 trainer on Xolotl's own kernels (~17x the PyTorch trainer per
  token, per-layer parity ~1e-6, finite-difference-checked gradients); Rayn (~1.6-bit experts) + an 83 MB rank-16 heal: held-out
  KL to Q8_0 0.476 -> 0.246, harmful flips 8.45 % -> 5.31 %, experimental release.  A heal on the 29 GB file gains nothing (it
  already sits at the Q8_0-vs-Q8_0 floor)
- **10 Dec** - Qwen4-35B-A3B XQ 29 GB : the 24 GB file with layers 0-11 experts and the PLE table at Q8_0, held-out KL 0.129 ->
  0.0996 (Q8_0 vs Q8_0 across two cards 0.087); the default `xol-qwen4` file
- **8-9 Dec** - Trellis TQP4 (ggml 150, 2.125 bpw) and TQP3 (151, 1.625 bpw) : the pair trellis at K = 4 / 3 next to
  TQP5/6/7, CUDA decode + mmvq, parity tests pass; `gguf_reader` / `iq_pack` know both. First file: a mixed XQ + XQT
  Qwen4-35B at 7 GB of experts (~10 GB core): clean24 PPL 6.464 vs Q8_0 6.376
- **8 Dec** - Qwen4 routing research hooks (opt-in, off by default) : `XOLOTL_ROUTE_DUMP` / `XOLOTL_ROUTE_REPLAY` (+ `_LAYERS`,
  `_DUMP_X`) record or force the top-k routes through the verify-window graphs. Finding: Qwen4's top-8 sits on a knife
  edge (rank-8/9 logit gap 0.01-0.02); forcing Q8_0's routes on the 24 GB XQ file cuts its KL 0.075 -> 0.015, and Q8_0 on
  a 3060 vs a 4090 already differs by KL 0.10 at equal perplexity, so for Qwen4 judge quants on perplexity and tasks
- **8 Dec** - Qwen4 load time 38 -> 18 s (vision starts beside the engine, KV host copy on THP); in-situ adapters
  (head LoRA, stacked `--abl-proj`), `XOLOTL_SOFT_ROUTE_EPS` experiment (off)
- **6 Dec, night** - Qwen4-35B-A3B: one quant, lighter sidecar : one file replaces v2.1 and v2.2; stock KL 0.081 (top-1 91.8 %);
  sidecar 1.25, 0/100 refused, KL 0.102; Gauntlet 8/9 (8.00) vs 4/9 (6.89)
- **5-6 Dec** - Qwen4-35B-A3B v2: clean XQ, `--abl-proj` sidecar : 0/100 refused, KL 0.204 vs Q8_0 (0.194 without the sidecar), 8/8
  needle at 1.02M tokens; video becomes 1 fps frames, 32-frame cap
- **4 Dec** - Qwen 4 day-0 engine work : `output_gate` sigmoid|silu (default SiLU); QSA G 12/8/6, asserted <= 16; compile-tested at
  two profiles, GPU reference tests pending
- **4 Dec** - Looped adapters run natively (`--loop-adapter`) : Gate 0 drift <= 0.59; QFN AIME25 27/30 -> 23/30, LiveCodeBench
  23/33 -> 22/33; DS4.1 4/9 -> 6/9; credits Alexey Fateev (@superalesha / alesha-pro), Jason Titus (jasontitus/loopedqwen,
  dsv41-loop-eval), Niko1221 (Strata), Apple (LoopCD, arXiv:2610.02185)
- **4 Dec** - Inkling serve: tool calls from the parsed JSON (#170) : string arguments keep `</parameter>`, `"true"` / `"42"` keep
  their type, zero-argument calls kept; 15 new regression subtests; 249 passed; thanks @Pybsama
- **4 Dec** - Qwen 4: the converter is ready : transformers merged Qwen 4 (#51678, 3 Dec); `convert_qwen4.py` fixes the all-zero
  compress-ratio array, missing `ple_layer_ids`, dense FFN map, no-MTP and the DeltaNet gate
- **3 Dec** - Qwen3.8-27B long context on the tensor cores : decode at 115K 29.6 -> 61.0 tok/s, prompt 115K 192 -> 76 s; KL 0.00137
  (top-1 98.0 %); Hy4 second card 19.99 -> 23.81 tok/s (+19 %); #168 and #169, Pybsama
- **2 Dec** - Think-less edits: Concept, loop adapter, Inkling and QFN : Concept rank-1 `down_proj` LoRA: AIME25 11/12, 4809 tokens
  -> 12/12, 3132; Inkling 24/30 -> 26/30, 9616 -> 6940 tokens; credits Concept Country, sliderforthewin / Jason Titus

## November 2026

- **30 Nov** - DeepSeek-V4.1 serving fixes and opt-ins from ElXreno (#156-#165) : a cancel stranded ~432 of 890 slots, decode ~45
  -> ~30 tok/s (#156); MMVQ scratch OOM at ~475K (#157); opt-ins #158, #162, #164, #165 (#159, #160, #161)
- **29 Nov** - ERNIE-5.5-Flash: Gauntlet v3-small 5.50 of 6; decode 11 -> 15 tok/s : 5.50 of 6 at 21.6 tok/s;
  [IndrasMirror/ERNIE-5.5-Flash-XQT-Uncensored](https://huggingface.co/IndrasMirror/ERNIE-5.5-Flash-XQT-Uncensored), 92.9 GB
- **28 Nov** - Inkling-2-Mini: 512K with 32K of K/V on the card (`--kv-vram`, `--kv-sparse`) : `--context 524288 --kv-vram 32768`
  on an RTX 3060 12 GB at 11.0-11.6 GB; needle at 498,925 tokens; `--kv-sparse 2048` 30.5 vs 21.3 tok/s
- **27 Nov** - Second-card expert tier, faster; Engram in IQ4_NL : DS4.1, 4.1K prompt: prefill 231 -> 247 tok/s
  (`STRATA_REMOTE_HEAD=1`), 252.9 with `STRATA_REMOTE_PIPE=1`; Engram 202 -> 110 GB, decode 29.11 vs 27.25; reader NektoDron's
- **27 Nov** - Windows: the rest of #148 lands : six PRs from [mehzhure](https://github.com/mehzhure) (#149-#154) cover
  win_compat.hpp, the Inkling mmproj fd API, ds4_moe shard reads, `CreateProcess` and the GLM census write-back; Linux unchanged (#150, #151, #152, #153)
- **27 Nov** - Trellis-coded tensor types (TQP5/6/7) : ids 147-149, 2.625 / 3.125 / 3.625 bits; experimental, agent-KL 0.19618 vs
  0.19939, prompts 14-26 % slower; follows [QTIP](https://arxiv.org/abs/2406.11235) (Tseng, Sun, Hou, De Sa), turboderp's
  [EXL3](https://github.com/turboderp-org/exllamav3), Laurent Zuijdwijk's TQ loader and nari-labs' recipe ideas
- **24 Nov** - Monitor: the queued count includes requests beyond the batch slots (#147) : a request enters the live set at once,
  so the count showed 0 waiting while the engine queued; thanks **lodos2005** (Hakan Yavuz), first contribution
- **24 Nov** - Windows fixes for the DeepSeek V4.1 engine and its picture reader; a loop guard : `XOLOTL_*` names (#144); dense
  requant cache ~25 s a load (#145); pictures 3.5-4x slower without the lend (#146); **kelheor**; guard from **musicurgy**
- **24 Nov** - Inkling LoRA training behind the harness prompt: prompt carry, bit for bit : gate matches up to 23,061 tokens (top-1
  64/64); harness r2 held-out loss 1.382 -> 1.166 (-15.6 %) in 300 steps; LiveCodeBench-20 13/20 vs base 15/20
- **23 Nov** - LoRA training for Inkling-2-Mini on one RTX 4090, and `--lora` at serve time : rank-16, 144 adapters, 9.78M
  parameters; held-out loss 1.492 -> 1.243 in 100 steps (-16.7 %), 1.212 at 400; 15.8-17.4 GB VRAM
- **23 Nov** - Inkling-2-Mini: `--vram-budget-mib` fixed, 96 fewer decode launches : two prompt-chunk bugs fixed, greedy tokens
  match all-in-VRAM; ~130 -> ~132 tok/s; cold experts PCIe-bound (13.5 tok/s at 10 GB); `reasoning_effort` 0-0.99
- **22 Nov, late** - Inkling-2-Mini decode 118 -> 127 tok/s: fused controllers, folded scales, BF16 router : 2,111 -> 1,482 kernels
  a token, GPU 7.48 -> 6.80 ms; decode 118 -> 127 at 7.3K, 55 -> 56 at 477K
- **22 Nov, night** - Inkling-2-Mini long-context decode: 477K tokens 30 -> 55 tok/s : decode attention 571 -> 232 us a visit at
  117K (~840 GB/s); host mask arrays removed (3.8 MB a token at 477K)
- **22 Nov, evening** - Inkling-2-Mini: 512K on one RTX 4090, k8v4 on fast kernels, 4-bit V rotated : 107,800-token prompt in 29 s
  (~3.7K tok/s), decode 90 tok/s at 32K; 477,603-token prompt ~218 s, 23.4 GB VRAM
- **22 Nov** - Inkling-2-Mini XQ re-released as "Unbound" : same 13.93 GB file; nokeep's edit at strength 4: MATH-24 83.3 -> 88.9
  %, HumanEval 19 -> 21, KL 0.0282 (top-1 92.8 %), 24 / 0 refused of 100
- **22 Nov** - Inkling-2-Mini prefill 1.2K -> 4.2K tok/s at 32K, decode 93 -> 113 : prompt chunks 2048 rows; 32K 1,210 tok/s (27 s)
  -> 4,190 tok/s (7.8 s); DSpark 136 tok/s; Basalt's kernel port by Jesus Gulfo (MIT)
- **21 Nov, evening** - Inkling-2-Mini decode 67 -> 93 tok/s: fused conv, SiTU, stream-stack : bit-identical logits; 256-token
  greedy 67 -> 93 tok/s; MMLU-100 76 % (original 73 %, abliterated 74 %), HumanEval-21 19-21/21
- **21 Nov** - Inkling-2-Mini XQ, abliterated, released : 13.93 GB, KL 0.013 (top-1 96.3 %), 4/100 harmful and 1/100 harmless
  refused; 1,162 tok/s prefill at 8K, 59.7 tok/s decode on one RTX 4090
- **21 Nov** - Inkling-2-Mini on its own engine, `xolotl-inkling` : 57 tok/s decode, 1.1K tok/s prefill from the exact NVFP4
  checkpoint; graph from llama.cpp PR #32694 by Pedro Cuenca (MIT); 5.4B active per token
- **21 Nov, later** - LoRA proven on QFN: adapter from the served engine's activations : rank-16 on the top four layers; held-out
  loss 1.4116 -> 1.3197 (-6.5 %) in 36 steps; trainer 1.7798 CPU / 1.7780 GPU vs the engine's 1.7795
- **21 Nov** - LoRA training (experimental), Hy4-flash engine, FP8 n-gram tables, Windows fix : backward kernels gated per piece,
  fine-tuning not proven; F8_E4M3 tables load; `expert_keep.cu` with MSVC (#143, **kelheor**); Q2_0 row (homeofe) 1.28-1.58x
- **19 Nov** - DeepSeek-V4.1 decode switches on by default, agent tasks 42.7 tok/s : Keisawaakira's set; 8K + 512 tokens 98.8 ->
  89.1 ms (34.3 -> 37.4 tok/s, -10 %); Gauntlet decode 39.6 / 40.8 -> 42.7; short34 NLL 0.4651
- **18 Nov** - Looped transformers in the dense engine: SenseNova-Loop-9B : layers 4-27 run twice, 32 layers make 56 executions;
  Q8_0 top-1 95.96 %, KL 0.0289; MMQ prefill 318 -> 3,027 tok/s on 2K; reference SenseTime's
- **18 Nov** - `--conversation-cache-exchange`: two big conversations stop evicting each other : the incoming one was counted while
  the outgoing was parked; Qwen3.8-Flash-Next ~76 s per turn on 300K; opt-in, not yet measured
- **17 Nov** - Keenable as a web search choice, with or without a key : fifth choice in Settings > Tools > Web search; no key
  needed, an optional key lifts rate limits; proposed by KGKallasmaa (#139), who works with Keenable
- **14 Nov** - Qwen3.8-27B with DFlash2: the 8-token verify gets cheaper, 171 -> 204 tok/s : 8-column Q5_K 571-598 -> 728-798 GB/s,
  IQ4_XS 246-625 -> 811; B6 layout 171.3 -> 184.8
- **13 Nov** - Muse Glimmer 30B natively at 512K : Meta's model; 14.4 GiB weights + 3.5 GiB K/V on a 24 GB card; prefill
  3,110-3,130 tok/s, decode 46-48 tok/s at 512K (llama.cpp ~763 / 39-42); KL 1.0e-3, 99.0 % top-1
- **13 Nov** - Keirolabs as a keyed web search service : fourth keyed choice beside Exa, Perplexity and DeepSeek; the key reaches
  the agent only as `STRATA_SEARCH_KEY`; contributed by Manasbh (#136)
- **12 Nov** - The ggml patch applies again on a Windows checkout : `core.autocrlf=true` made 11 empty context lines corrupt after
  #133 ("corrupt patch at line 1857"); `.gitattributes` keeps `*.patch` byte for byte; trojy13 (#134)
- **11 Nov** - An NVIDIA L20 gets row tables it was measured on : `il_cc()` answers `891` for Ada with 80-99 SMs (L20: 92 SMs, 864
  GB/s); 30 multi-column cells differ from `kIlRows_89`; 42.27 vs 42.29 tok/s decode
- **11 Nov** - Qwen3.8-27B reads prompts 19-29 % faster with its draft head on : 2K read-in 1,646 / 1,716 -> 1,972 / 2,032 tok/s
  (+19 %), 30K 1,067 / 1,106 -> 1,394 / 1,402 (+29 %); greedy text identical
- **11 Nov** - The fused router ops and batched copies (#87) stay opt-in: flat on a 4090 : Xiaomi2008's #87 was +2.8 % on an RTX
  5090 but 27.11 vs 27.27 tok/s on a 4090; same-text pair 18.33 s vs 18.48 s
- **11 Nov** - Fixes ported 10-11 Nov : Pillow JPEG 2000 (#125); MMQ over-read, PCIe staging (#126); NaN router, thinking copy,
  route prior (#124); tool opener, streaming (#128, #129); build, jsonschema (#121, #123); `STRATA_DSPARK_COST=1` (#122) (#119, #120)
- **11 Nov, opt-in** - Thinking that repeats passages can be closed instead of cut off : `"reasoning_loop_recovery": "wrap"` closes
  the thinking and the model answers; detector fires at ~7,200 tokens; off by default, not measured on a model
- **10 Nov** - `xolotl-dense` runs the gated residual (hyper-connections) : residual as a stack of streams (Flash-Next: 4 of 2560
  wide, rank 320); `dense_arch_test` 18 checks pass; synthetic model max logit difference 0
- **9 Nov** - Long thinking: a loop no longer loses the answer, a retry no longer re-reads : GLM-5.3-Flash thought 18,361 tokens
  then wrote 'Dot' 256 times; retry re-read 7,412 tokens (~17 s) -> 7,402 reused, 1.2 s; #606
- **9 Nov** - CPU IQ1_M gate/up rows: one decode for every token : 4 tokens 1.22 -> 1.04 ms an expert, 8 tokens 2.42 -> 1.56; one
  token 0.38 -> 0.36; nothing measurable on a 24 GB RTX 4090
- **8 Nov** - CPU i-quant down rows: one decode for every token : 4 tokens 4.47 -> 3.02 ms an expert, 8 tokens 8.23 -> 5.61; GLM
  split 0.4: +246 tokens 5.47 -> 4.63 s
- **8 Nov** - GLM-5.3-Flash: the same CPU split for short prompts : a 250-token batch touches nearly all 288 experts in 42 layers;
  +246 tokens 5.47 -> 4.79 s, +1,877 8.02 -> 7.54 s; chat ppl 5.516 -> 5.362
- **8 Nov** - DeepSeek-V4.1: the CPU takes the quiet experts of a short prompt : `STRATA_CHUNK_CPU=1`; +161 tokens 4.40 -> 3.83 s,
  +1,866 10.32 -> 9.80; short34 151 -> 129 s
- **8 Nov** - DeepSeek-V4.1: an interrupted reply no longer re-reads the conversation : a 64K session re-read 10,593 tokens (25 s)
  when 64,366 of 64,369 were reusable; the resume now takes the further boundary
- **8 Nov** - Qwen3.8-27B: a shortlist head for the MTP drafts : `--draft-vocab`, after NInfer, drafts 4.0 ms a cycle instead of
  6.0, 591 MiB VRAM; rewrite 174.7 -> 182.8 tok/s, new code 141.8 -> 144.7, prose 91.9 -> 97.4
- **8 Nov** - Qwen3.8-27B: one-pass verify and an n-gram draft chain : 2K 134.0 -> 144.0 tok/s, 30K 89.4 -> 98.2; `--ngram-chain`
  rewrite 137.3 -> 173.0; Gauntlet 5.50, decode 104.6; [NInfer](https://github.com/JGamboa/ninfer-4090-windows)
- **8 Nov** - Qwen3.8-27B: MTP stays on with thinking off, decode 52 -> 111 tok/s : a penalty only changes sampling, so speculation
  stays on; 2K / 6K / 16K 52.3 / 52.0 / 47.8 -> 105.3 / 110.7 / 102.7 tok/s
- **8 Nov** - Gauntlet v3 is the main table, with each model's API beside it : 6 tasks, 10 turns; API DeepSeek-V4.1-Flash-1017 4.49
  vs 4.99, Qwen3.8-Flash 3.90 vs 4.49, 27B 4.47 vs 4.47, GLM 5.87
- **8 Nov** - The dense engine is `xolotl-dense` now : builds as `build-xolotl/xolotl-dense`; `strata-dense` stays a symlink; the
  port it grew from is Mirko Perrone's ([perronemirko/Strata](https://github.com/perronemirko/Strata))
- **7 Nov** - DeepSeek-V4.1 fast mode now uses Q2_K: under a point of quality for +27 % decode : weight error 0.35 -> 0.27; short34
  top-1 86.16 % (Q2_0 84.46 %); 33.0 vs 26.1 tok/s (+27 %); Gauntlet 41.1 vs 32.6 (+26 %)
- **7 Nov, opt-in, lossy** - DeepSeek-V4.1 fast mode: a 2-bit shadow of the biggest experts : 3,543 experts, 54.7 -> 35.1 GB;
  34.1-36.7 vs 25.7-26.5 tok/s (+29 to +43 %); top-1 84.46 % vs 87.01 %
- **7 Nov, experimental** - Xolotl Direct: NVMe straight into VRAM : an 18 MiB expert 3.1 ms against ~11 ms, 64 MiB at 6.31 GB/s;
  decode with lookahead 116.5 -> 113.0 ms a pass (+3.1 %); Linux only, Resizable BAR
- **7 Nov** - DeepSeek-V4.1 loads in 44 s, and XOLOTL_ names for every switch : second load 96 -> 44 s; dense half cached once in
  `xolotl-cache/` (~5.5 GB at Q6_K); every `STRATA_<X>` can be set as `XOLOTL_<X>`
- **6 Nov** - RTX 40 (sm_89) speed switches on by default : QFN 45 GB, 16,383-token prompt + 1,024 tokens, decode 138.96 -> 150.21
  tok/s (+8.1 %); public build 149.5 vs 138.9; verify window -6.4 %
- **6 Nov** - DeepSeek-V4.1: Engram read-ahead and the late shared expert : prefill 26,622 tokens 469 / 448 / 449 -> 507 / 507 /
  504 tok/s (+11.1 %), decode 25.51 -> 26.61 (+2.7 %); NLL 0.5152 unchanged; Basalt (jesdga95)
- **6 Nov** - IQ1_M prompts on MMQ : the 27 IQ1_M layers of QFN 45 GB took FP16; prefill 3,239 -> 3,796 tok/s (+17.2 %), public
  3,430 -> 3,890; KL 0.224 -> 0.184, top-1 90 %
- **4 Nov** - Prefix-cache latency, MiniMax replay, the Basalt ports : short request 0.32 / 0.26 / 0.24 s instead of 9.0 / 2.1 /
  2.0 (#115, NektoDron); #116 (NektoDron); jesdga95; 512K 1,056 -> 1,498 tok/s (#114, cpacsm75)
- **2 Nov** - LFM3-Omni-2B, natively : Liquid AI's model; ~300 tok/s decode, 26-33K tok/s prefill, speech endpoints; park/unpark
  ~50 ms; logits match llama.cpp (KL 1.3e-7)
- **3 Nov** - LFM3 as the ears and voice of a bigger model : QFN hands ~4.5 GB back, both resident at 22.8 GB; LFM3 transcribes and
  speaks while QFN answers in 0.75 s for 96 tokens as 3.5 s of speech streamed

## Model releases

- **22 Nov** - Inkling-2-Mini XQ Unbound 13.9 GB (first release 21 Nov) : Thinking Machines' 26B looped MoE (3B active) with
  nokeep's edit; 113 tok/s decode (136-140 with the drafter), 4,190 tok/s prefill at 32K, 512K context; KL 0.028
- **31 Oct** - Qwen3.8-Flash-Next XQ 45 GB : UkisAI's Swift 1.5 with the refusal direction removed; 44.9 GB plus a 28.8 GB n-gram
  table; 199 tok/s decode, 3,204 tok/s prefill at 16K; Gauntlet v2 5/7, 6.68
- **30 Oct** - Qwen 4, day one (prep) : not out yet; if Qwen 4 Flash keeps Qwen3.8-Flash-Next's architecture the engine already
  runs it; the 27B goes into `strata-dense` with hyper-connections and QSA
- **25 Oct** - DeepSeek-V4.1 V4 : 152 GiB; top-1 86.9 % against V3's 82.9 % (KL 0.306 vs 0.405; 85.7 % vs 81.5 % Python); HumanEval
  162/164, Gauntlet v2 6/7 (6.50); perplexity within 0.4 %

## October 2026

- **Oct 2026** - Grammar, a disk prefix cache and serving fixes (#99, #105-#113) : native GBNF with MTP/DSpark drafts kept (#112,
  #113, NektoDron); opt-in Linux disk cache (#99); DSML tool calls (#106, #109, #110, Xiaomi2008) (#107, #108)
- **Oct 2026** - More community fixes (#96, #98, #100-#104) : MiniMax M3.1 serves again (#96, NektoDron); Qwen picture numbering
  (#101, #104) and 64-token image minimum (#102); layer split (#98, ghino18, tragicwinds); 503 fix (#100)
- **Oct 2026** - Nine community pull requests (#86-#95) : IQ1_S experts and fused router ops (#86, #87, Xiaomi2008); batch
  cancellation (#95), checkpoints (#90), span cache (#91), Qwen3.6 snapshots (#92, NektoDron); Windows (#94, kelheor) (#88, #89, #93)
- **Oct 2026** - ISTA-DASLab's GGUFs work too : IQ2_XS perplexity 3.93 on a 256-token test (our V3 3.60, same flags) and sane chat
  answers; [GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF); thanks heaps to ISTA
- **Oct 2026** - Upstream llama.cpp and Unsloth DeepSeek-V4.1 GGUFs (#82, #84, #85) : `ds41_generate` reads the `deepseek41`
  layout, the combined Engram table from its GGUF shard, the DSpark sidecar and IQ3_S downs; AlexeyMatskevich, NektoDron
- **Oct 2026** - OpenZFS ARC counted as available RAM (#83) : AlexeyMatskevich's opt-in `STRATA_ZFS_ARC=1`; the reclaimable ARC no
  longer shrinks or refuses the ds41 arena, and `zfs_arc_max` need not be capped
- **Oct 2026** - Deep sleep for MiniMax-M3.1 and DeepSeek-V4.1 (#75) : NektoDron's `"deep_sleep": "auto" | "native" | "checkpoint"`
  plus `POST /sleep` and `/wake`; M3.1 wakes in ~1.4-1.9 s, DeepSeek restores in ~19-21 s; #74 open
- **Oct 2026** - Qwen3.6 serving (#76, #79, #80) : vision, shared prefix cache, batched sampled MTP (#76); resident prefix reuse
  copies 14.7 MiB instead of 872.7 MiB, first content 195 -> 162 ms (#80); wakeups (#79); NektoDron
- **Oct 2026** - GLM-5.3-Flash long conversations no longer crash (#46) : vthomasino; rebuilding the graph pool drops every cached
  graph and the CUDA captured graphs, so nothing replays against freed memory; `tools/xolotl-glm-manylengths.py`
- **Oct 2026** - Earlier in October : batch slots (#22), conversation pool (#19, #20; 47.5 -> 3.96 s a turn), 768K and 1M prompts
  (#21), exact resumes and GPU image encoder (#17, #18), multi-GPU layer split (AtticusG3 / buster, Niko1221, bsvinay), remote
  expert card (masahiro hibi), serve fixes (clawdia-saka), Windows, vision, routing, tier call and VRAM cache (#8, #9, #11, #14,
  #15)
