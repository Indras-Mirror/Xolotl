# DSpark on matched English and Greek prompts

Measured by [trojy13](https://github.com/trojy13) on 29 December 2026 on one RTX 4090 with DeepSeek-V4.1-Flash-1214.
**The model accepted 67.9% of draft tokens in English and 15.9% in Greek.** Greek acceptance was lower in all 18 pairs
(six writing tasks, three rounds). The difference in writing speed was much smaller. English was faster in 11 pairs.

| Metric | English | Greek |
| --- | ---: | ---: |
| Accepted / proposed | 1,161 / 1,711 | 244 / 1,537 |
| Acceptance by round (%) | 69.8, 70.3, 64.4 | 16.2, 13.5, 17.8 |
| Generated tokens / decode windows | 3,456 / 2,285 | 3,456 / 3,195 |
| Tokens per window | 1.51 | 1.08 |
| Decode tok/s, median (range) | 39.5 (34.1–50.5) | 37.8 (34.3–42.5) |
| New prompt tokens, range | 39–46 | 97–116 |
| Full request in seconds, median (range) | 7.18 (5.83–8.04) | 9.45 (7.68–10.29) |

| Task | English accepted (%) | Greek accepted (%) | English tok/s | Greek tok/s |
| --- | ---: | ---: | ---: | ---: |
| Tide | 68.3 | 12.8 | 47.3 | 38.0 |
| Train | 72.0 | 13.6 | 36.2 | 36.9 |
| Garden | 62.3 | 17.0 | 38.7 | 37.6 |
| Walk | 72.5 | 22.2 | 43.0 | 41.5 |
| Photos | 67.8 | 17.1 | 35.0 | 37.3 |
| Library | 67.2 | 15.3 | 41.9 | 36.4 |

The median gap across the six tasks was **51.3 percentage points**. All 36 replies hit the 192-token cap, with no cached prompt tokens,
no reasoning tokens and all letters in the expected script. The same token cap covered 671–821 letters in English and 324–387 in Greek.
The Greek prompts also took more tokens to read. Total time includes that difference.

This is a small community test. It leaves open how much of the difference comes from the drafter, tokenization or the text the model chose.
It covers one pack and greedy decoding only. We did not test a different drafter, drafting off, stochastic sampling, answer quality or other languages.

## Machine and build

- Windows 11 Pro build 26300, one GeForce RTX 4090 24 GB, driver 621.40. PCIe 4.0 x16 maximum, default 500 W power limit.
- Ryzen 7 5800X3D, 128 GiB DDR4-3200 and Samsung 990 PRO 2 TB NVMe.
- MSVC 19.44 (toolset 14.44), CUDA 13.0 (nvcc 13.0.88), CMake 4.5.1 and Ninja. Release build for SM 89 with `PEER_AMPERE=ON`.
- Xolotl-Ada at `7c4b1cee3` with local build fixes through `4c4ce519dc` (Windows compiler setup and LF checkout of `flags.toml`). No changes to the engine or server code.
- The [same DeepSeek-V4.1-Flash-1214 XQ-EXL3 pack](../2026-12-25-community-rtx-4090-windows-ada-1214/README.md#machine-and-build) with the Kintsugi update, ablation file and embedded DSpark-1214-192x2bit drafter.
  The engine reported 96, 64 and 32 experts in the three draft stages and a maximum window of six tokens. 9,160 main model experts stayed on the SSD.
- No other clients used this test server. Other background load and peak memory were not measured.

## Repeat the test

The test ran on a single local slot with Python 3.13.5. A wrapper started `serve.server` in `src/ada` with a private cache folder and the arguments below.
Substitute the paths to the pack, ablation file and API key file. The prompt prior was off. The separate `--route-prior 0.5` setting can change the answers.

```text
python -m serve.server --engine-bin bin/xolotl-ada.exe --model PACK.xolotl --alias update-test --host 127.0.0.1 --port 8083 --api-key-file KEY_FILE --max-context 524288 --ram-reserve-mib 12288 --kv fp8 --route-prior 0.5 --vision dynamic --ablate ds41-1214.abl2 --reasoning-effort max --stall-seconds 240 --resident-budget-gib 60
```

In this report's folder, with `OPENAI_API_KEY` set to the local key, run the first command for a new file. The second just reads the published data.

```text
python -I -B -X utf8 measure.py --base-url http://127.0.0.1:8083/v1 --model update-test --out repeat.csv
python -I -B -X utf8 measure.py --summary measurements.csv
```

## What this measures

[DSpark](../../../src/ada/docs/models/deepseek41.md#drafting) proposes tokens that the main model checks. A high acceptance rate can let the model write more tokens per pass.
The engine chooses how many tokens to propose at each step. An acceptance rate alone cannot tell us how fast the model writes.

[measure.py](measure.py) pairs six English prompts with Greek translations. They ask for an explanation, a story, a letter, a description, advice and a comparison.
Each asks for at least 300 words so there is enough text to time. We measure the first 192 tokens at most. Languages can take different numbers of tokens to say the same thing.

- Three rounds of six pairs, one request at a time. Each round starts two tasks further down the list. English comes first in three pairs and Greek in the other three. Each task switches order between rounds.
- Fresh one-turn chats. A short tag identifies the round and task, identical for both languages of a pair. The server kept its caches across requests.
  The model was already warm from one probe and 18 requests in a separate prompt-reading test. Loading and those requests are outside these results.
- Greedy decoding, seed 5, thinking and Focus off. No tools, images or streaming.
- The script checks the completion has zero reasoning tokens and at least 90% of its letters in the expected script. That checks the writing system only. It cannot assess quality.

## Read the data

[measurements.csv](measurements.csv) lists every request in order. `en` means English and `el` means Greek.
[timings.txt](timings.txt) has the engine startup details and matching server timing lines in that order.

- `prompt_n` and `cache_n` count new and reused tokens. `prompt_ms` is the engine's prompt time.
- `predicted_n`, `predicted_ms` and `predicted_per_second` are the API's decode timings. `wall_ms` covers the full HTTP request through reading and parsing the reply. Only the server timed the first token.
- Acceptance is the sum of `draft_n_accepted` divided by the sum of `draft_n` (proposals). Tokens per window use the sums of `decode_window_tokens` and `decode_windows`.
- `letters` counts all letters. `target_letters` counts letters in the requested script. `thinking` counts reasoning tokens. `finish` is the API's stop reason.

For each task we pool draft counts over the three rounds, then subtract Greek acceptance from English acceptance. The median of those six differences gives each task equal weight.
The pooled rate over all requests gives more weight to tasks where the model offered more drafts. Speeds are medians of individual requests.

<sub>Prompts, measurements and analysis prepared with AI assistance.</sub>
