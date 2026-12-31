# Installing Xolotl

Xolotl's installer sets up the `xolotl` command, lets you pick one of the IndrasMirror models, downloads it from
Hugging Face, builds the engine it needs and writes a launcher (`xol-<model id>`) that self-tunes to your hardware on
every start.

## One-liners

Linux (x86_64, NVIDIA):

```sh
curl -fsSL https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.sh | sh
```

Windows 10/11 (PowerShell 5.1+, x86_64, NVIDIA):

```powershell
irm https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.ps1 | iex
```

For native Windows builds, see [DeepSeek on an RTX 4090 with Xolotl-Ada](#deepseek-on-an-rtx-4090-with-xolotl-ada)
or [DeepSeek with ds41_generate](WINDOWS.md). The other engines are untested on Windows. Hy4 is unsupported on both platforms.

## DeepSeek on an RTX 4090 with Xolotl-Ada

Tested on Windows 11 with one RTX 4090 (24 GB), 128 GB RAM and an NVMe drive. The catalogue lists about 266 GB of
model files. Allow 280 GB of free space for them, plus room for the build. Close any other model using the card.

1. Install Git, Python 3.13, CMake 3.24 or newer, Ninja, Visual Studio 2022 Build Tools with **Desktop development
   with C++** (MSVC 19.44 or newer), and **CUDA Toolkit 13.0 or newer**. In PowerShell check `nvcc --version`. The CUDA
   version shown by `nvidia-smi` describes the driver. Check that `cmake --version` and `ninja --version` both work too.
2. Run the [Windows installer](#one-liners) and choose `deepseek-ada`. It builds the engine and writes a launcher.
   If Xolotl is already installed, run `xolotl setup --model deepseek-ada` instead.
3. In a new PowerShell window, check the plan, then start the server. Keep that window open.

   ```powershell
   xolotl run deepseek-ada --port 8083 --dry-run
   xolotl run deepseek-ada --port 8083
   ```

4. In a second window, check that the model has loaded. Use the port printed by the server.

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8083/health
   ```

   Once `loaded` is true, use `http://127.0.0.1:8083/v1` in your client. Press Ctrl+C in the server window to
   stop cleanly. `xolotl stop deepseek-ada` in the second window stops it immediately.

**Already have the files?** If the pack is in `D:\Models\deepseek-ada`, give setup the **parent** folder.
Keep the `V41-1214-Engram-IQ4NL` folder with its two tables beside `DeepSeek-V4.1-Flash-1214-XQ-EXL3.xolotl`.
Keep the selected extras in their catalogue folders too. The launcher can fetch missing extras at startup.

```powershell
xolotl setup --model deepseek-ada --models-dir D:\Models --no-download
```

**If CMake says the flag table was not written from `data/flags.toml`**, an older checkout may still have Windows
line endings. Open `src/ada/data/flags.toml` in your editor. If it shows CRLF, save the same text with LF and run
`xolotl build deepseek-ada` again. A fresh checkout keeps this file at LF.

The Windows check used an existing 1214 XQ-EXL3 pack with the 192×2-bit drafter and both Engram tables.
It covered the build, setup, a real reply and stop. The model download and other cards were outside this check.
See the [earlier manual build and measurements](../bench/results/2026-12-25-community-rtx-4090-windows-ada-1214/README.md).

## What the installer does

`install.sh`:

1. Checks Linux x86_64, a working NVIDIA driver (`nvidia-smi`), git, and python3 >= 3.10 with venv + pip (with distro
   install hints when something is missing).
2. Clones or updates `https://github.com/Indras-Mirror/Xolotl` into `${XDG_DATA_HOME:-~/.local/share}/xolotl/src`
   (`XOLOTL_SRC`, `XOLOTL_REF` and `XOLOTL_REPO_URL` override each part).
3. Creates a virtualenv there and `pip install`s `requirements.txt` (needed only to serve).
4. Writes `~/.local/bin/xolotl`, prints the `PATH` line if that folder is not on `PATH`, and then runs
   `xolotl setup` with the terminal as input (even when the script arrived over a pipe).

Safe to re-run: an existing checkout is updated in place. `XOLOTL_NO_SETUP=1` skips the walkthrough.

`install.ps1` does the same on Windows: clone to `%LOCALAPPDATA%\Xolotl\src`, venv + requirements, an `xolotl.cmd`
shim in `%LOCALAPPDATA%\Xolotl\bin` added to the user `PATH`, then `xolotl setup`.

## The `xolotl` command

| Command | What it does |
| --- | --- |
| `xolotl setup` | The terminal walkthrough: hardware summary, model menu (fit verdict, size, one line), variant menu, extras checklist, models folder, plan summary (download size, disk peak, engine + toolchain check), confirm, download, build, write launcher. |
| `xolotl setup --model <id> [--variant v] [--no-<extra>...] [--models-dir D] --yes` | Non-interactive setup (accepts defaults). `--skip-build` and `--no-download` are available too. |
| `xolotl list` | The catalog with fit verdicts for this PC and installed marks. `--online` looks for new models on Hugging Face first, `--markdown` prints the table below. |
| `xolotl get <id>` | Download the model's files only. |
| `xolotl build <id>` | Build the model's engine only. |
| `xolotl run <id> [--ctx N --kv T --card N --port P --no-<extra>] [--dry-run]` | Tune a run config for the current hardware, write it to the state folder and start `serve.server`. `--dry-run` prints the tuned config and the one-line explanation. Overrides are saved per model. On Windows it stays open until the server ends. |
| `xolotl status` | Installed models, ports, whether they are running. |
| `xolotl stop <id>` | Stop a server started by `xolotl run` (verified to be that server's process first). On Windows this ends it at once; for a clean stop press Ctrl+C in its window. |
| `xolotl update` | `git pull --ff-only` the source checkout and rebuild the installed engines whose sources changed. |
| `xolotl wrap <id> [--systemd]` | Write the `xol-<id>` launcher again, or also a `xolotl-<id>.service` systemd user unit. |

State (installed models, chosen variant, extras, overrides) lives in `~/.config/xolotl/state.json`
(`%APPDATA%\Xolotl\state.json` on Windows). Downloaded files default to `~/.local/share/xolotl/models/<id>`
(`%LOCALAPPDATA%\Xolotl\models\<id>`).

## Hardware

The installer reads the cards (`nvidia-smi`), RAM and the drives, and shows a verdict per model: `fits`, `tight` or `no`, with the reason.
No card is known by name. What counts is its memory and its CUDA capability, so a card we never had is treated by the same rules; when nobody has
run a model's engine on that kind of card yet, the list says "not tested on ... yet". Reports are welcome.

| Your main card | What runs |
| --- | --- |
| 4 GB and up | LFM3 |
| 8 GB | also Qwen4, Inkling and Qwen3.8 Flash-Next with most experts in RAM (not tested under 12 GB) |
| 10 to 12 GB | also Bonsai, Mistral 5 Nano on 12 GB (about 40 tok/s on an RTX 3060, 40 GB of free RAM), and DeepSeek-V4.1 (GGUF), ERNIE and Hy4 with the experts in RAM and on NVMe (slow) |
| 16 GB | also Qwen3.8-27B |
| 20 GB and up | also Glimmer, and DeepSeek 1214 on [Xolotl-Ada](../src/ada/README.md) with an RTX 40 or RTX 50 |

The RAM each model needs is in the table further down.

**Which generation.** Every engine but one builds for RTX 20, 30, 40 and 50 (compute capability 7.5 and newer), also for a mix of them in one PC. An
older card beside a newer one is left out of the build. Xolotl-Ada (`deepseek-ada`, `nemochonk`) is built for one kind of main card: an RTX 40 or an RTX 30, which is
what we run (`nemochonk` on an RTX 3060), or an RTX 50 ([DeepSeek 1214 on an RTX 5090](../bench/results/2026-12-25-community-rtx-5090-ada-1214/README.md), measured by a user; `nemochonk` has not been reported on one). Older cards on their own: [OLDER_GPUS.md](OLDER_GPUS.md).

**A second card** holds experts for a main card of 20 GB or more in DeepSeek-V4.1, ERNIE and Hy4: any card of 8 GB or more with 6 GB free. In Xolotl-Ada
any RTX 30 or 40 card with 6 GB free helps, whatever its size (with an RTX 50 as the main card also another RTX 50). The installer takes the one with the
most free memory. We measure with a 4090 + 3060.

**AMD, Intel Arc, Apple Silicon.** The models in this list run on NVIDIA cards only. On other cards the installer names the setup that does work there:
Qwen3.8-Flash-Next through [HIP](AMD_HIP.md), [SYCL](INTEL.md) or [Metal](MAC.md).

Linux is first-class; Windows is supported where the engines build. Models that want NVMe (DeepSeek, ERNIE, Qwen4, Qwen3.8 Flash-Next, Hy4) stream a
table from the SSD, and setup warns if the models folder is not on an NVMe drive.

**Models folder = the fastest drive.** Unless you pass `--models-dir` (or set `XOLOTL_MODELS_DIR`), setup and
`xolotl get` put the models on the fastest local drive with room for them: NVMe first, then SATA SSD, then a hard disk
(Linux: `/sys/block/*/queue/rotational` + the device name; Windows: the Storage cmdlets' BusType / MediaType). The
system drive uses the per-user folder, any other drive `<drive>/Xolotl/models`.

**Qwen4 XQ on a 12 GB card (hybrid).** The engine keeps every routed expert in a RAM arena and caches the hot ones on
the GPU, so the 24 GB XQ file runs on a 12 GB card when the arena fits in RAM: the dense layers + K/V + an expert cache
go on the card, the experts (~19.5 GiB for the 24 GB file, 23.7 GiB for the 29 GB file) live in RAM. The launcher cuts
the context (and picks a cheaper KV type) before it would ever starve the arena: a starved arena reads experts from
disk every token and runs ~10x slower. Rough guide for the 24 GB file: 32 GB of RAM with ~25 GB free gives ~256K,
~27 GB free gives 512K; close browsers/downloads before starting for the most context. Measured on an RTX 3060
(PCIe 3.0 x4) with a 31 GB RAM cap: 33-53 tok/s decode, ~490 tok/s prefill; a 4070 on PCIe 4.0 x16 is faster.

## Models

Generated from `xolotl_models/catalog.json` by `python3 -m xolotl_models list --markdown`:

| Model | ID | Engine | Download | Hardware | Status | About |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash 1214 XQ-EXL3 (Xolotl-Ada) | `deepseek-ada` | ada | 266 GB | 20 GB+ card, 90 GB RAM, main card RTX 40 or RTX 50 | ready | 552B MoE DeepSeek-V4.1-Flash 1214 as one 155 GB .xolotl file for an RTX 40 main card, alone or with any RTX 30 or 40 card as helper (a 3060, a 3090 ...): 512K context, vision, ~37 tok/s on a 4090 + 3060 with 110 GB RAM. No RTX 40 card: take `deepseek` (GGUF, same quant). |
| DeepSeek-V4.1-Flash 1214 XQ-EXL3 | `deepseek` | ds41 | 258.1 GB | 10 GB+ card, 48 GB RAM | ready | 552B MoE DeepSeek-V4.1-Flash 1214 as a GGUF (XQ with an EXL3 expert sidecar, uncensored) for any 24 GB card: 512K context, + 12 GB expert tier, ~90 GB RAM. With an RTX 40 card take `deepseek-ada`: same quant, faster. |
| DeepSeek-V4.1-Flash 1017 XQ-EXL3 | `deepseek-1017-exl3` | ds41 | 146.5 GB | 10 GB+ card, 48 GB RAM | ready | 552B MoE DeepSeek-V4.1-Flash 1017 (XQ + EXL3 expert sidecar, uncensored): the 152 GB release; ~30 tok/s decode on a 4090 + 3060 + 90 GB RAM. |
| DeepSeek-V4.1-Flash 1017 XQ (v4) | `deepseek-1017` | ds41 | 163 GB | 10 GB+ card, 48 GB RAM | ready | 552B MoE DeepSeek-V4.1-Flash 1017 XQ (uncensored), the recommended v4 build; older v2/v3 builds in the repo are not offered. |
| DeepSeek-V4.1-Flash GSQ | `deepseek-gsq` | ds41 | 163 GB | 10 GB+ card, 48 GB RAM | ready | 552B MoE DeepSeek-V4.1-Flash GSQ (152 GiB mixed ternary/2-/3-bit experts, uncensored): ~250 tok/s prefill, 17-30 tok/s DSpark decode on 4090 + 90 GB RAM + NVMe. |
| ERNIE-5.5-Flash XQ | `ernie` | ernie | 99.9 GB | 10 GB+ card, 64 GB RAM | ready | 280B latent MoE (ERNIE-5.5-Flash), XQ 100 GB, uncensored; 1M-token context; ~80 GiB RAM arena holds every expert. |
| ERNIE-5.5-Flash XQT | `ernie-xqt` | ernie | 92.9 GB | 10 GB+ card, 64 GB RAM | ready | 280B latent MoE ERNIE-5.5-Flash in the XQT trellis build (TQP5-7, GGUF types 147-149; Xolotl only): 7 GB smaller than XQ. |
| Hy4-flash XQ 60 | `hy4` | hy4 | 59.9 GB | 10 GB+ card, 64 GB RAM | manual | Tencent Hy4-flash (~220B latent MoE: 512 experts top-16, MLA, 4 Engram tables), XQ 60 GB, abliteration baked. Needs a 63 GB companion shard hosted outside this repo. |
| Inkling-2-Mini XQ | `inkling` | inkling | 13.9 GB | 8 GB+ card, 20 GB RAM | ready | 26B-A3B looped MoE with in-engine vision and DSpark drafter (13.9 GB XQ): 512K context on one 24 GB card (--kv-vram spills past 32K cells to pinned RAM on any card when VRAM is short); ~127 tok/s decode (140 with DSpark). |
| Inkling-2-Mini XQT | `inkling-xqt` | inkling | 10.9 GB | 8 GB+ card, 16 GB RAM | ready | 26B-A3B looped MoE, trellis-coded 12 GB edition (10.94 GB): whole model + 32K context fit an RTX 3060; --kv-vram keeps 512K available by streaming past 32K cells from pinned RAM on any card. |
| LFM3-Omni-2B XQ | `lfm3` | lfm3 | 0.9-1.8 GB | 4 GB+ card, 8 GB RAM | ready | 2B omni model (text + vision + audio + speech) with Q8_0 projector: tiny voice/ears helper and fast small chat; runs on any CUDA card (~3 GB VRAM at 128K, k8v4). |
| Qwen3.8-27B Swift-1.5 XQ | `qwen3.8-27b` | dense | 14.2 GB | 16 GB+ card, 24 GB RAM | ready | Dense 27B (qwen35 hybrid attention, 3.82 bpw, MTP included, uncensored, 14.18 GB): 256K context + MTP + vision on one 24 GB card (--kv-resident spills K/V to pinned RAM before any ctx cut). |
| Qwen3.8 Flash-Next Swift-1.5 XQ 45 GB | `qwen3.8-flash-next` | strata | 75.2 GB | 8 GB+ card, 56 GB RAM | ready | 125B MoE (6B active) as two GGUF shards + the pack-qfn45 engine pack: 256K native / 512K YaRN on one 24 GB card with ~50 GiB RAM; the 28.8 GB PLE table streams from NVMe. |
| Qwen4-35B-A3B XQ | `qwen4` | strata | 36.3-51.2 GB | 8 GB+ card, 32 GB RAM | ready | 35B-A3B (qwen4exp) MoE: one 24 GB card at 512K-1M context, or a 12 GB card with the experts in RAM (hybrid: hot experts cached on the GPU; 32 GB RAM fits ~400-500K context), DFlash2 drafting, PLE table read from NVMe, --abl-proj uncensor sidecar. |
| Ternary Bonsai 2.5 27B | `bonsai-2.5-27b` | dense | 7.9 GB | 10 GB+ card, 16 GB RAM | ready | Ternary (Q2_0) 27B dense (qwen35 hybrid attention, MTP inside, 7.9 GB): 90K context k8v4 + MTP ~37 tok/s on an RTX 3060 12 GB, 256K k8v4 + MTP ~150 tok/s on a 4090 (Gauntlet v3-small 4.50); vision projector + uncensor LoRA extras. |
| Muse Glimmer 1.5 30B XQ-EXL3 | `glimmer-1.5` | glimmer | 15.9 GB | 20 GB+ card, 16 GB RAM | ready | Muse Glimmer 1.5 30B dense, 4.45 bits a weight (XQ + EXL3 sidecar folder): agent and tool-use model, 512K context on one 24 GB card, pictures and video, 78-469 tok/s with its DFlash 2 drafter. xolotl-glimmer has no offload path, so there is no 12 GB path. |
| NemoChonk Nano 95B-A7B XQ-EXL3 (Mistral 5 Nano) | `nemochonk` | ada | 44.6 GB | 12 GB+ card, 56 GB RAM, main card RTX 30, 40 or 50 | ready | Mistral 5 Nano, 95B MoE (7B active) at 3.0 bits a weight in one 44.6 GB file: 512K context, vision, MTP drafts, 130-152 tok/s on a 4090 + 3060, 76-106 tok/s on a 4090 alone, about 40 tok/s on an RTX 3060 12GB alone. RTX 30, 40 or 50 main card, any RTX 30 or 40 as helper, 64 GB RAM. |

### New models without an update

`xolotl setup` and `xolotl list --online` also look at [our Hugging Face account](https://huggingface.co/IndrasMirror). A model repo there can hold a
file `xolotl.json`, its entry for this list; models found that way are marked "new on Hugging Face" and stay in the list afterwards. The file can only
name engines, options and settings this Xolotl already knows and files in our own repos. It cannot bring commands or programs. A model that needs a newer
engine says so and asks for `xolotl update`. `XOLOTL_HUB=0` turns the look-up off.

For a new release (maintainer):

```sh
python3 -m xolotl_models.hub draft IndrasMirror/NEW-REPO > xolotl.json   # a first entry from the repo's files and the closest known model
python3 -m xolotl_models.hub test xolotl.json IndrasMirror/NEW-REPO      # the same checks the installer runs
hf upload IndrasMirror/NEW-REPO xolotl.json
python3 -m xolotl_models.hub check                                       # every repo of the account: listed, offered, refused or missing
```

## Launchers and self-tuning

`xolotl setup` (or `xolotl wrap <id>`) writes `~/.local/bin/xol-<id>` (POSIX sh) or
`%LOCALAPPDATA%\Xolotl\bin\xol-<id>.cmd` on Windows. It contains a marker comment and runs:

```sh
exec xolotl run <id> "$@"
```

An existing file without the marker is never overwritten unless you pass `--force` (the CLI asks when interactive).

`xolotl run` reads the CURRENT hardware at every start (free VRAM per card, free RAM), tunes the serve config for the
maximum context, picks cheaper KV types and KV residency before cutting context (never below 64K unless overridden),
enables the model's extras, writes the config to the state folder and starts `serve.server`. Nothing is baked at
install time, so a launcher keeps working after a card is swapped or another program is holding VRAM.

Override per model (saved in `state.json` and used on later starts):
`xol-<id> --ctx 131072 --kv k8v4 --card 1 --port 8140 --no-<extra>`.
`xol-<id> --dry-run` prints the tuned config and the one-line explanation without starting anything.

Endpoints once running: OpenAI `http://127.0.0.1:<port>/v1`, Anthropic `http://127.0.0.1:<port>` (`POST /v1/messages`).

**OpenCode:** `xolotl opencode <id>` adds the model to OpenCode's global config (`~/.config/opencode/opencode.json`,
or `$OPENCODE_CONFIG`) as provider `xolotl` (`@ai-sdk/openai-compatible`, base URL above) with the context the
launcher tunes on this PC as `limit.context`; other providers and settings are kept and the old file is saved as
`opencode.json.bak-xolotl`. `--default` also makes it OpenCode's default model; `--ctx N` declares another context.
Setup offers this step when OpenCode is installed. Start the server (`xol-<id>`), then pick `xolotl/<model>` in
OpenCode's `/models`.

**One-time prepare steps.** Some models need a file built from the download once: Qwen4's engine pack + tokenizer
(`tools/iq_pack.py`) and the DFlash2 drafter pack (`tools/dflash2_pack.py`). Setup runs them after the engine build;
every launch re-checks and builds whatever is missing (an install that predates a new extra catches up by itself,
fetching the extra's files first).

Optional systemd user unit (written, never enabled by xolotl):

```sh
xolotl wrap <id> --systemd
systemctl --user daemon-reload
systemctl --user enable --now xolotl-<id>.service
```

## Extras

Everything is ON by default: uncensor adapters/LoRA sidecars, drafters (DSpark/MTP), vision projectors and think-less
edits where the model has them. The setup walkthrough shows each extra as a ticked box ("All extras are on by
default - untick any you don't want"); untick by typing its number, Enter accepts. Turn one off from a launcher with
`--no-<extra id>` (ids are listed in `xolotl_models/catalog.json` and the setup checklist, e.g. `--no-vision-mmproj`,
`--no-mtp`, `--no-uncensor-lora`).

Qwen4 (both files) gets RadixArk's DFlash2 drafter (Apache-2.0) as an extra: downloaded once, packed into the small
~212 MB form, up to 8 drafted tokens with exact verification (RTX 3060: 48.9 -> 81.3 tok/s decode).

Opt-in extras that start unticked: DeepSeek loop adapter and 2-bit shadow, Qwen3.8 WSP LoRA and looped edit, Qwen4
Swift attention override.

## Uninstall

```sh
# Linux
rm -f ~/.local/bin/xolotl ~/.local/bin/xol-*
rm -rf ~/.config/xolotl/state.json ~/.config/xolotl/run ~/.config/systemd/user/xolotl-*.service
rm -rf ~/.local/share/xolotl            # source checkout, engines and models (delete only what you want to keep)
```

```powershell
# Windows
Remove-Item "$env:LOCALAPPDATA\Xolotl" -Recurse -Force
Remove-Item "$env:APPDATA\Xolotl" -Recurse -Force
```

Remove the `PATH` line/entry the installer added if you no longer want the folder on `PATH`.

## Troubleshooting

- **`nvidia-smi` missing or failing** - install/repair the NVIDIA driver and reboot; the installer stops before
  changing anything.
- **`python3 -m venv` fails (Linux)** - `sudo apt install python3-venv python3-pip` (Debian/Ubuntu), `sudo dnf install
  python3-pip` (Fedora), `sudo pacman -S python-pip` (Arch).
- **Toolchain missing during setup** - setup prints each missing tool with its install hint and stops before
  downloading. Engines need CMake >= 3.24, Ninja, the CUDA Toolkit (nvcc >= 12.0; 13.0+ for RTX 50 and for Xolotl-Ada, which also wants GCC 13+) and a C++20
  compiler (g++/clang++ or Visual Studio 2022 Build Tools on Windows).
- **Not enough disk** - the download total includes every requested file. The disk check skips files that still match
  the installer's verification record, including completed joins. It budgets all parts of an unfinished join, space
  to append its largest part and 2 GiB of headroom. `setup` and `get` count the model and extras together on each
  drive, even when they come from different repos. Use `--models-dir` to choose a drive with more space.
- **`xol-<id>` not found** - the launcher folder is `~/.local/bin`; add it to `PATH` with
  `export PATH="$HOME/.local/bin:$PATH"` (the installer prints the line if it is missing). On Windows open a new
  terminal so the user `PATH` change is picked up.
- **Ambiguous / blocked start** - run `xol-<id> --dry-run` to see the tuned config and why a card/RAM budget was
  chosen; free VRAM or RAM (browsers and other model servers) or pass `--card N` / lower `--ctx`.
- **Update** - re-run the installer or `xolotl update` (pulls the checkout and rebuilds changed engines
  incrementally).
