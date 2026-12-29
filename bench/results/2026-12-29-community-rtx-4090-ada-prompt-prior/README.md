# Prompt routing on one RTX 4090 with 60% of the experts on SSD

On my Windows 11 PC, setting `XOLOTL_PROMPT_PRIOR=0.5` cut the median wait for the first text of a follow-up from **4.87 to 2.17 seconds**. The engine read 73% less expert data from the model file during those prompts. **Two answers changed** even at temperature zero.

Measured by [trojy13](https://github.com/trojy13) on 29 December 2026 with DeepSeek-V4.1-Flash-1214 on Xolotl-Ada. This is a custom test of three synthetic chats.

## Results

Each chat opens with 3,364 tokens. Its five follow-ups add 478, 751, 1,053–1,056, 1,469 and 1,965 tokens. The engine reused 3,366 to 7,123 tokens per follow-up. Every setting saw the same fresh and reused token counts.

| Prompt prior | First text on 15 follow-ups, median (range), s | Waiting for the file, median, s | Expert reads for all 15, GiB | Follow-ups correct | Openings correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 4.87 (4.22–5.37) | 2.79 | 432.14 | 11/15 | 3/3 |
| 0.2 | 2.81 (2.49–3.17) | 0.75 | 216.48 | 13/15 | 3/3 |
| 0.5 | 2.17 (1.87–2.51) | 0.11 | 118.72 | 13/15 | 3/3 |

Both 0.2 and 0.5 shortened the wait in all 15 paired follow-ups. The last three columns below sum the waits for all five follow-ups in each chat.

| Prompt prior | Opening 1, s | Opening 2, s | Opening 3, s | Follow-ups 1, s | Follow-ups 2, s | Follow-ups 3, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 8.92 | 5.82 | 5.67 | 24.75 | 23.77 | 23.61 |
| 0.2 | 4.72 | 3.48 | 3.41 | 14.45 | 14.06 | 13.78 |
| 0.5 | 3.20 | 2.90 | 2.87 | 11.29 | 10.86 | 10.73 |

All 54 requests completed. Both nonzero settings corrected two comparisons of outstanding quantities. All three settings missed two delivery comparisons. In one of these, 0.2 chose a transfer outside the two options.

A few very short answers (two or three tokens) tell little about accuracy. The three settings ran in a fixed order, off, 0.2, 0.5, with one server start each. Windows file cache state was uncontrolled. The absolute times and score differences may change on another run. I did not test a different amount of RAM, long conversations or agent tasks.

## Setup

This follows [the suggestion in #250](https://github.com/Indras-Mirror/Xolotl/issues/250#issuecomment-8103023412). The [earlier two-card measurement](../../../src/ada/docs/models/deepseek41.md#lossy-flags) used a machine where 94 of 384 experts per layer were on the drive. With one card here, [the engine reported](setup.txt) 229 of 384 per layer on the drive (9,160 experts, 67.8 GiB), 155 in RAM (59.8 GiB) and about 24 copies per layer on the card.

- Windows 11 Pro 26300, GeForce RTX 4090 24 GB, PCIe 4.0 x16, Ryzen 7 5800X3D, 128 GB DDR4-3200, Samsung 990 PRO NVMe, driver 621.40.
- MSVC 19.44, CUDA 13.0.88, Python 3.13.5. Xolotl-Ada `7c4b1cee3` plus two local changes to the Windows installer and Git line endings (`4c4ce519dc`). The engine and server sources match `7c4b1cee3`.
- [Same pack as the December 25 report](../2026-12-25-community-rtx-4090-windows-ada-1214/README.md#machine-and-build). DeepSeek-V4.1-Flash-1214 XQ-EXL3 with the December 20 Kintsugi update, embedded DSpark-1214-192x2bit and `ds41-1214.abl2`.
- One slot. Focus off. `--route-prior 0.5` for generation throughout. Only the prompt prior changes between server configurations. `XOLOTL_PROMPT_PRIOR_CARDS` stays unset.

I used a local wrapper around `serve.server`. Run this equivalent command in `src/ada`, with your own paths for the pack, adapter and key file and your own port.

```powershell
python -m serve.server --engine-bin bin/xolotl-ada.exe --model PACK.xolotl --alias update-test `
  --host 127.0.0.1 --port PORT --api-key-file KEYFILE --max-context 524288 --ram-reserve-mib 12288 --kv fp8 `
  --route-prior 0.5 --vision dynamic --ablate ds41-1214.abl2 --reasoning-effort max `
  --stall-seconds 240 --resident-budget-gib 60
```

## Repeat the test

Start a fresh server for each setting. Leave `XOLOTL_PROMPT_PRIOR` unset for `off`, then set it to `0.2` and `0.5` before starting the other servers. Wait for the model to load. Each server got one warm-up asking for 17 times 23, greedy with thinking off. No other client used the server during the test.

Run [followups.py](followups.py) with Python 3.10 or later. Set `OPENAI_API_KEY` to the same key as in KEYFILE. Replace PORT and the engine log path. Change both `off` arguments for the other two runs. The script labels the setting and checks for a conflicting warning. It cannot change a server's prompt prior.

```text
python followups.py --base-url http://127.0.0.1:PORT/v1 --model update-test --arm off --log PATH/engine.log --out trial-off.csv
```

Each server answers the same three six-turn chats. The opening and each follow-up add a batch of dispatch slips for a fictional warehouse. Seeds 5801 to 5803 give different records to each chat. Follow-ups ask for a balance, a delivery comparison, a sum, a fact from the first batch and a comparison of balances. Each history includes the reference answers, even after an error, so the next prompt stays the same across settings.

The client requests greedy generation with thinking off, seed 5 and a 24-token limit. A pass requires the exact answer after stripping outer whitespace and a normal stop. The script counts a wrong reply even if the request itself succeeds.

## Raw data

| Setting | Every request | Engine log excerpts |
| --- | --- | --- |
| Off | [off.csv](off.csv) | [off.txt](off.txt) |
| 0.2 | [0.2.csv](0.2.csv) | [0.2.txt](0.2.txt) |
| 0.5 | [0.5.csv](0.5.csv) | [0.5.txt](0.5.txt) |

- `run` identifies the chat. Turn 0 is its opening. `cached`, `fresh` and `generated` count tokens.
- `first_ms` runs from the client request to the first nonempty text chunk. `total_ms` includes the rest of the stream. `prompt_ms` is the engine's time for the prompt.
- `file_gib` uses the last [running total for the prompt](../../../src/ada/src/models/deepseek41/prefill_ffn_stq.cpp#L698-L702). It counts expert-file reads including read-ahead. Windows may serve reads from its file cache. Physical SSD traffic and reads during answer generation were not measured.
- `busy_ms` counts time with one or more reads in flight. `wait_ms` sums time spent waiting for the file over prompt chunks. Reading and computing can overlap.

<sub>Workload, measurements and analysis prepared with AI assistance.</sub>
