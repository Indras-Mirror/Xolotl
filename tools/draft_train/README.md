# Training and squeezing the DSpark drafter of DeepSeek 1214

What made `DSpark-1214-192x2bit.gguf`. The drafter guesses the next five tokens, the model checks them in one pass. The scripts are for DeepSeek-V4.1's DSpark
(three stages of 128 experts, three used a token) on one 24 GB card; paths to the model are arguments with our own folders as defaults.

| Step | Script | |
| --- | --- | --- |
| 1. Text | `build_text.py`, `build_more.py` | token sequences from Quetza / Claude Code transcripts, or from .jsonl files with a `text` field |
| 2. Record | `record.py` | sends them to a server started with `XOLOTL_PROMPT_RECORD=<dir>`; about 48 KB a token |
| 3. Choose experts | `rank.py` | by the routing weight they get on the recorded text; writes a ranking file |
| 4. Squeeze | `squeeze.py` | the chosen experts to EXL3, each fitted to its own inputs (needs [exllamav3](https://github.com/turboderp-org/exllamav3)) |
| 5. Train | `train.py --experts FILE.x3` | everything but the experts, with the weights held in the form the file stores; `--steps 0` only measures |
| 6. Write | `export.py` | a GGUF with the kept experts only, for `XOLOTL_DRAFTER=<file>` |

`cold.py`, `picks.py` and `homes.py` only measure. Tests, on the CPU: `test_dspark.py`, `test_train.py`, `test_x3.py`.

What we measured on 1214 (tokens a pass with five guesses, held-out agent work / code / story):

| Experts a stage | Bits | Room | |
| --- | ---: | ---: | --- |
| 32, 32, 32, general ranking | 4 | 1.7 GB | 2.98 / 3.58 / 1.83 |
| 48, 32, 16, own ranking | 4 | 1.7 GB | 3.37 / 3.69 / 1.83 |
| **96, 64, 32, own ranking** | **2** | **1.6 GB** | **3.60 / 3.79 / 1.88** |
| the same, 2,000 training steps | 2 | 1.6 GB | 3.64 / 3.84 / 1.84 |
| 128, 128, 128 | 4 | 6.8 GB | 3.61 / 3.80 / 1.91 |

- The squeezed experts' outputs are 15 to 19 % off, and the guesses hardly change.
- Training gave about 1 %. A learning rate of 6e-5 made the drafter worse, 2e-5 with four prompts a step was better.
- The recordings hold the text they were made from. Keep them, and drafters trained on private text, private.
