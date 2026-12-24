# DeepSeek-V4.1-Flash-1214 on Xolotl-Ada, one RTX 5090 (sm_120), Ryzen 9 9950X, 123 GiB RAM

Measured by [pronard](https://github.com/pronard) and reported in [issue #244](https://github.com/Indras-Mirror/Xolotl/issues/244) on 25 December 2026. The report below is theirs, unchanged.
It is the first report of Xolotl-Ada on an RTX 50 card. One machine; Mistral 5 Nano (`nemochonk`) and Qwen4 were not run on it.

### Summary

Xolotl-Ada builds cleanly and runs **DeepSeek-V4.1-Flash-1214 XQ-EXL3** (`.xolotl` pack + 24 Dec `DSpark-1214-192x2bit.gguf` drafter + `ds41-1214.abl2` + `--vision dynamic`) on a **single RTX 5090 (`sm_120`, 32 GB VRAM)** with no issues. Sharing hardware probes, official `xolotl-ada-bench`, `tools/throughput.py`, and `tools/taskeval` results in case this helps mark `12.0` as tested for `ada` (`xolotl_models/cards.py`).

---

### Machine & Build

| Item | Value |
| --- | --- |
| Commit | `9daf1adb194aa911a36cd02151872fe5f748583d` (2026-12-24) |
| OS / Kernel | Ubuntu 24.04.5 LTS, Linux `7.0.0-56-generic` (`x86_64`) |
| CPU | AMD Ryzen 9 9950X (16 physical cores / 32 threads, AVX-512) |
| RAM | 123 GiB total (118 GiB available before load), **70.5 GB/s** read (`xolotl-ada-bench --hardware`) |
| GPU (pinned alone via `CUDA_VISIBLE_DEVICES=0`) | NVIDIA GeForce RTX 5090, 32,607 MiB VRAM, compute capability **12.0**, power limit 575 W, **PCIe 5.0 x16**, **57.9 GB/s** pinned H2D (`xolotl-ada-bench --hardware`) |
| Storage | WD_BLACK SN8100 2 TB NVMe |
| Driver / CUDA / cuBLAS | NVIDIA `595.112.07`, CUDA `13.2` (`nvcc 13.2.86`), cuBLAS `13.4.1`, GCC `13.3.0` |
| Model files | `DeepSeek-V4.1-Flash-1214-XQ-EXL3.xolotl` (Kintsugi-healed pack), `V41-1214-Engram-IQ4NL/` (L1 + L14), `drafter/DSpark-1214-192x2bit.gguf`, `uncensor/ds41-1214.abl2` |
| Build command | `cmake -S src/ada -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build-ada --target xolotl xolotl-bench python_env` |
| Xolotl Direct | Off (not installed) |

`xolotl-ada doctor --json`: **`ok: true`** (all 7 checks `ok`: driver, GPU 0 RTX 5090 `12.0`, cuBLAS 13.4.1, RAM, Python 3.12.3, port, disk).

At serve start (`--max-context 524288 --kv fp8 --vision dynamic`):
- Loaded ~122–125 GiB in **12.5–14 s** (`cuda0=19.1 GiB`, `ram=102.8 GiB`, `pool=15` workers).
- Total VRAM while serving: **31,714 / 32,607 MiB** (a second GPU in the machine was kept hidden via `CUDA_VISIBLE_DEVICES=0` and remained completely untouched).
- ~1,840–1,960 experts (~12.7–13.5 GiB) stayed on NVMe.

---

### 1. Official `xolotl-ada-bench` (`src/ada/data/bench/deepseek41`, `--seed 42`, `--kv fp8 --max-context 524288`)

#### Exact routing (no `--route-prior`, no `--ablate`)

| Test | 24 Dec Drafter (`192x2bit`) tok/s | Accept % | Draft len | Built-in Drafter (`32x3 @ 4-bit`) tok/s | Accept % | Draft len |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp16384` (15,435 tok) | **4,565** (wall 4,509) | - | - | - | - | - |
| `pp65536` (61,665 tok) | **6,386** (wall 6,362) | - | - | - | - | - |
| `tg conv` | **63.3** | 83.2 | 1.21 | 57.9 | 79.8 | 0.90 |
| `tg struct` | **102.5** | 99.8 | 5.00 | 100.8 | 99.4 | 4.95 |
| `tg prose` | **60.1** | 79.1 | 0.57 | 61.1 | 80.2 | 0.62 |

#### With `--route-prior 0.7 --ablate ds41-1214.abl2 --vision` (lossy routing)

| Test | 24 Dec Drafter (`192x2bit`) tok/s | Accept % | Draft len | Built-in Drafter (`32x3 @ 4-bit`) tok/s | Accept % | Draft len |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp16384` (15,435 tok) | **4,573** (wall 4,549) | - | - | - | - | - |
| `pp65536` (61,665 tok) | **6,312** (wall 6,297) | - | - | - | - | - |
| `tg conv` | **117.8** | 71.1 | 1.62 | 115.3 | 65.5 | 1.72 |
| `tg struct` | **281.8** | 97.6 | 5.53 | 284.0 | 98.6 | 5.50 |
| `tg prose` | **106.6** | 56.5 | 1.22 | 106.8 | 55.0 | 1.32 |

*(Note: on separate streaming tests with temperature 1.0 and real code/agent prompts, the 24 Dec `192x2bit` drafter also outperformed the built-in drafter across all three tasks: 8K code 99.0 → 107.9 tok/s, agent turn 94.6 → 109.9 tok/s, story 84.3 → 88.8 tok/s.)*

---

### 2. Official `tools/throughput.py` (through server, `192x2bit` drafter, `--kv fp8 --max-context 524288 --vision dynamic --ablate ds41-1214.abl2`, fixed offsets `42000` / `120000`, fresh runs with disk cache off)

| Setting | Prompt (tokens) | Fresh prefill (tok/s) | Decode 512 tok (tok/s) | Next turn (+new / reused tok) | Turn prefill (s) |
| --- | ---: | ---: | ---: | --- | ---: |
| **Exact** (no `--route-prior`) | 7,445 | **2,481.7** | **56.3** | +174 / 7,993 reused | **0.85** |
| **Exact** (no `--route-prior`) | 17,428 | **4,080.3** | **60.8** | +256 / 17,976 reused | **0.96** |
| **`--route-prior 0.7`** | 7,445 | **2,420.2** | **126.8** | +174 / 7,993 reused | **0.84** |
| **`--route-prior 0.7`** | 17,428 | **3,978.1** | **138.3** | +256 / 17,976 reused | **0.93** |

---

### 3. Quality Benchmark: Official `tools/taskeval/taskeval.py` (greedy, `192x2bit` drafter, `--ablate ds41-1214.abl2`, `--vision dynamic`)

| Run | Mode | HumanEval | Tool calls | Agentic loops | Total generated tokens | Wall time (s) | End-to-end (tok/s) | Server decode (tok/s) | Draft accept % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `--route-prior 0.7` | `TASKEVAL_THINK_BUDGET=32768` (thinking ON, matches `BENCHMARKS.md`) | **21/21** | **10/10** | **3/3** | 20,819 | 176 | **118.4** | **154.1** | 74.6% (14,196/19,025) |
| Exact (no `--route-prior`) | Thinking OFF (`reasoning_effort=none`) | **20/21** (`HE/32` failed without thinking) | **10/10** | **3/3** | 5,873 | 123 | **47.8** | **76.3** | 95.4% (4,703/4,932) |

---

### 4. Validation Summary

- **Passed:**
  - `cmake` / `ninja` Release build for `CMAKE_CUDA_ARCHITECTURES=120` (CUDA 13.2, GCC 13.3).
  - `xolotl-ada doctor --json` (`ok: true`, all 7 checks passed).
  - `xolotl-ada-bench --hardware`, exact (`16K`/`64K` prefill + `conv`/`struct`/`prose`), and `--route-prior 0.7` with both built-in and `192x2bit` drafters.
  - `tools/throughput.py` at 8K and 20K for both exact and `--route-prior 0.7`.
  - `tools/taskeval/taskeval.py`: **21/21 HumanEval, 10/10 tool calls, 3/3 agentic** with thinking ON (`32K` budget, `--route-prior 0.7`); **20/21, 10/10, 3/3** with exact routing and thinking OFF.
  - OpenAI `/v1/models`, `/v1/chat/completions`, Anthropic `/v1/messages` (with thinking block), `/api-monitor` (HTTP 200), and `--vision dynamic` (correctly identified a test PNG containing a red circle on the left and a blue square on the right).
  - NVMe conversation disk cache (`--conversation-cache-disk-mib 8192`) successfully reused cached prompts across server restarts.
- **Failed:**
  - None.
- **Not run:**
  - C++ unit/kernel parity tests under `-DBUILD_TESTING=ON` (test source files under `src/ada/tests/` are not present in this checkout).
  - Multi-GPU `peer` / `split` modes (tested single RTX 5090 only).
  - `tools/gauntlet` and Xolotl Direct (`xolp2p` / `xolcard` kernel modules).

### Small Note

On this 123 GiB RAM host, the default `--checkpoint-pool-mib 4096` triggers `warning: checkpoint pool off` because ~2.8–3.0 GiB of host RAM remains after loading the expert tier with `--ram-reserve-mib 2048`. Everything still ran cleanly.

