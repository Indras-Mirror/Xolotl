# Xolotl Direct: the NVMe drive and both graphics cards talk to each other without a stop in RAM

> **Experimental, opt-in, Linux only.** Measured on one box so far (RTX 4090 + RTX 3060, Linux 7.0, driver 595.91, Samsung
> PM9A1 NVMe). Off by default and off in every build that does not ask for it; without the modules Xolotl says so once and
> uses its normal paths. Reports from other cards and drives are very welcome (open an issue with the self-test output).

A model bigger than your VRAM is spread over the drive, RAM and one or two cards, and its experts move all the time.
Normally every one of those bytes passes through system RAM, because the driver gives GeForce cards neither GPUDirect Storage
nor peer access. Xolotl Direct is a set of shortcuts, each on its own switch:

| part | what goes direct | kernel modules | switch |
|---|---|---|---|
| **NVMe direct**, prompts | the drive writes a file's experts straight into the main card's VRAM while a prompt is read | `p2pgate` + `xolp2p` | `XOLOTL_NVME_DIRECT=<MiB>` (off when unset; 512 is our setting) |
| **NVMe direct**, writing | the same while tokens are written | the same | `XOLOTL_NVME_DECODE=<MiB>` on top of it (off when unset; 96 is our setting) |
| **Card to card** | the second card reads and writes a piece of the main card's VRAM over PCIe | `p2pgate` + `xolcard` | on when built in and the modules are loaded; `XOLOTL_CARD_LINK=0` = off, `=<MiB>` = size |

No driver patch, no replaced `libcuda`, no datacenter card. If you would rather patch the whole NVIDIA driver, community forks of the open
kernel modules turn on peer access for every program (for example [aikitoria's](https://github.com/aikitoria/open-gpu-kernel-modules));
Xolotl then uses the driver's own peer copies and does not need `xolcard`.

## Which engines use it

| engine | NVMe direct | card to card |
|---|---|---|
| [Xolotl-Ada](../src/ada/README.md), DeepSeek-V4.1 EXL3 packs | yes (prompts, and writing with `XOLOTL_NVME_DECODE`) | yes (prompts) |
| [Xolotl-Ada](../src/ada/README.md), Mistral 5 Nano | not needed, the model fits RAM + VRAM | yes (writing): two runs each on / off, 300 tokens: 144 / 144 tok/s after a 7K prompt, 169 / 156 after 19K, 152 / 145 after 74K; prompts the same |
| `ds41_generate` (the GGUF engine) | yes (decode), `XOLOTL_P2P=1`, see [below](#the-gguf-engine-ds41_generate) | no |

Both live in shared code: `core::share_vram()` (src/ada/include/xolotl/core/shared_vram.hpp) and the `xolp2p` library
(kernel/xolotl-direct/lib). Any other model that runs over two cards or from the drive can use them with a few lines.

## What it gives

Measured 22 Dec 2026 on a Ryzen 7 5700X, 110 GB of usable RAM, an RTX 4090 (PCIe 4.0 x16), an RTX 3060 (PCIe **3.0 x4**) and a PCIe 4.0
NVMe drive, with DeepSeek-V4.1-Flash-1214 (155 GB pack, 552B parameters) in Xolotl-Ada, 512K context, vision, ablation and drafting on.

One conversation: a 12.9K prompt, then ten turns of 140 to 2,700 new tokens with 60 tokens written after each (`--route-prior 0.5`, one run each):

| build | ten waits for the first token | written | the ten turns |
|---|---:|---:|---:|
| that morning, before any of this | 88.1 s | 52 tok/s | 99.6 s |
| + one pass a turn, no experts handed over the x4 link | 58.7 s | 51 tok/s | 70.6 s |
| + card to card, the second card's queue | 50.5 s | 52 tok/s | 61.9 s |
| + experts stay in VRAM through a prompt (no modules needed) | 45.9 s | 54 tok/s | 57.1 s |
| **+ NVMe direct, 512 MiB** | **43.0 s** | **55 tok/s** | **53.9 s** |

- NVMe direct is worth about 3 of those seconds, and card to card with the queue fix about 3 (55.1 -> 51.8 s switched on and off in one build; the rows above are
  different builds, one run each, so differences of 2 to 3 s are near the noise). Most of the gain came from ordinary fixes that need no module.
- `XOLOTL_NVME_DIRECT` alone works while a prompt is read; 300-token replies are written at the same speed with and without it.
- `XOLOTL_NVME_DECODE=96` does the same for writing. Eight 300-token replies per run, `--route-prior 0.7`, on / off: 31.5 / 28.3 and 33.9 / 30.8 tok/s, then in a repeat
  31.1 / 31.3 and 33.5 / 32.2. That is about +6 % on average with one of four pairs a tie, so treat it as small and close to the noise.
- The window's VRAM is not lost: between prompts the main card's experts lie in it.
- Card to card by itself, on this narrow slot (`xolotl-card-selftest 4`): 4090 to 3060 2.44 -> 2.89 GB/s, 3060 to 4090 2.72 -> 3.26 GB/s, a 4 KB write 19 -> 8 microseconds,
  0 bytes different. A slot of x8 or more should gain more; we have not measured one.
- Correctness: API answers scored through the prompt path are as good with the window as without (NLL 0.184 and 0.194, the same top-1). Written
  through the writing-time path, 908 positions of the API's answers: NLL 0.377 and 0.369, same top token as the API 91.9 % and 92.2 %, KL 0.139 and 0.133 (with and
  without it, the model's own routing), the same within noise.

## What you need

- **Linux** with `CONFIG_PCI_P2PDMA=y` (most distro kernels; check `grep P2PDMA /boot/config-$(uname -r)`).
  Tested on 7.0. Windows: no.
- **An NVIDIA RTX card** (tested: RTX 4090; card to card: a 4090 with a 3060) on the normal driver (tested: 595.91, the proprietary module).
- **Resizable BAR on.** In the BIOS: Above 4G Decoding ON, Re-Size BAR ON, CSM OFF. Check after booting:
  `nvidia-smi -q | grep -A3 BAR1` should show the card's whole memory (24576 MiB or more), not 256 MiB.
- **For NVMe direct, the model on an NVMe drive** served by the normal `nvme` driver (nothing is unbound), on a filesystem that
  supports `FIEMAP` and `O_DIRECT` (tested: ntfs3, ext4).
- **Kernel headers** for your running kernel (`linux-headers-$(uname -r)`) to build three small modules.
- **Secure Boot off**, or sign the modules with your own MOK key (see below).

## Set it up

1. **Build the three kernel modules** (GPL, a few hundred lines each, in `kernel/xolotl-direct/`):
   - `p2pgate`: asks the NVIDIA driver to pin a window of VRAM and keep it pinned (`nvidia_p2p_get_pages_persistent`).
   - `xolp2p`: registers that window with the kernel's PCI peer-to-peer support, so the NVMe drive may write into it.
   - `xolcard`: gives a pinned window ordinary device pages, so a second card can register it with the stock `cudaHostRegister`.

   ```bash
   make -C kernel/xolotl-direct        # needs linux-headers-$(uname -r); finds the NVIDIA Module.symvers itself
                                       # (DKMS installs) - else: make ... NV_SYMVERS=/path/to/Module.symvers
   ```

2. **Secure Boot only:** sign the three `.ko` files with your own MOK key
   (`/usr/src/linux-headers-$(uname -r)/scripts/sign-file sha256 MOK.priv MOK.der <module>.ko`) after enrolling the
   key with `mokutil --import MOK.der`.

3. **Let your user open the devices.** `/dev/p2pgate`, `/dev/xolp2p` and `/dev/xolcard` go to group `disk`, which can
   already read raw disks, so this grants its members nothing new:

   ```bash
   sudo usermod -aG disk $USER        # then log in again
   ```

   NVMe direct reads the model's own partition raw, at the file's extents, so the user that runs Xolotl must be in group `disk`.
   That group can read every disk on the machine: if that is too much for your setup, run the server as a user of its own.

4. **Load the modules for this session** and try it. The script checks Resizable BAR and P2PDMA first and installs nothing:

   ```bash
   sudo kernel/xolotl-direct/load.sh            # sudo kernel/xolotl-direct/load.sh unload   removes them (stop Xolotl first)
   ```

5. **Build Xolotl with it.** The user-space side talks to the NVIDIA driver through its SDK headers, so it needs
   NVIDIA's open-gpu-kernel-modules source **of the driver version you have installed**
   (`cat /proc/driver/nvidia/version`); the headers only, you do not install that driver:

   ```bash
   git clone --depth 1 --branch 595.91.07 https://github.com/NVIDIA/open-gpu-kernel-modules ~/src/nvidia-ogkm
   cmake -S src/ada -B build-ada <your usual options> -DXOLOTL_DIRECT=ON -DXOLOTL_DIRECT_NVSRC=$HOME/src/nvidia-ogkm
   cmake --build build-ada --target xolotl-ada xolotl-direct-selftest xolotl-card-selftest
   ```

   After a driver update, check out the matching tag and rebuild (the library refuses a driver it was not built for).

6. **Self-tests.** The first reads 64 MiB of your model both ways and compares every byte. The second goes one step at a time
   (1 map only, 2 a small write, 3 a small read, 4 everything, both ways, with speeds):

   ```bash
   xolotl-direct-selftest /path/to/model          # NVMe -> VRAM
   for s in 1 2 3 4; do xolotl-card-selftest $s || break; done
   ```

7. **Load them at every boot**, once you are happy with it:

   ```bash
   sudo kernel/xolotl-direct/install-boot.sh            # undo: sudo kernel/xolotl-direct/install-boot.sh remove
   ```

   It copies the built modules and the loader to root-owned places and enables a systemd unit. Run `make` and this again after a kernel or
   NVIDIA driver update: until then a module that does not fit is skipped, logged, and the engines use their normal paths. Off without
   uninstalling: `sudo touch /etc/xolotl-direct.disabled`, or `xolotl_direct=0` on the kernel command line.

## Use it

```bash
XOLOTL_NVME_DIRECT=512 XOLOTL_NVME_DECODE=96 xolotl-ada serve <pack> --gpu 0,1 --gpu-mode peer ...      # card to card is on by itself
```

The log says what is in use:

```
card to card: on, the second card reads and writes 96 MiB of the main card directly
NVMe direct: on, /dev/nvme0n1p3 writes the file's experts into 512 MiB of the main card
```

or `off` with the reason. The NVMe window is taken from the VRAM that holds experts, so more is not always better (768 MiB
was slower than 512 here). With `XOLOTL_NVME_DECODE` an expert the drive has to deliver goes to the card the first time it is needed; one that is needed again
within 64 tokens still gets a place in RAM. At its start the engine reads three pieces of the file both ways and turns NVMe direct off if a byte differs.

### The GGUF engine (`ds41_generate`)

```bash
cmake -B build -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DXOLOTL_DIRECT=ON -DXOLOTL_DIRECT_NVSRC=$HOME/src/nvidia-ogkm
cmake --build build --target ds41_generate xolotl-direct-selftest
XOLOTL_P2P=1 XOLOTL_LOOKAHEAD=2 XOLOTL_LA_SPEC=2  <your usual Xolotl serve command>
```

| switch | default | what |
|---|---|---|
| `XOLOTL_P2P=1` | off | file-tier experts NVMe -> VRAM |
| `XOLOTL_LOOKAHEAD=2` + `XOLOTL_LA_SPEC=2` | off | guess the next layer's file reads and fetch them a layer early into the VRAM stash (the +3 %) |
| `XOLOTL_P2P_SLOTS` / `XOLOTL_P2P_SPEC_SLOTS` | 8 / 8 | VRAM window size, in experts (~18 MiB each for V4) |
| `XOLOTL_P2P_VERIFY=1` | off | check every direct read against a normal read (slow; for testing) |

At startup the log says `STRATA_P2P on - NVMe -> VRAM ring, ...` (the engine's internal names still say STRATA; every
switch takes the XOLOTL_ name). If it says `STRATA_P2P unavailable (...)`, the reason follows and Xolotl carries on
with the normal path.

Measured on it (V4, 4090, 7 Nov 2026):

| | normal path | Xolotl Direct |
|---|---|---|
| One 18 MiB expert, NVMe -> VRAM | ~11 ms | **3.1 ms** |
| 64 MiB read, best of 3 | 4.61 GB/s | **6.31 GB/s** (the drive's own limit) |
| System RAM traffic per read | 4 passes over the bus | **none** |
| Bytes | - | every blob checked against the normal read: **0 differences** in thousands |
| Output | - | **same tokens** as the normal path |

In the DeepSeek-V4.1 engine (V4, 4090, 8K prompt, 512 tokens, two rounds with identical VRAM):

| | ms per decode pass | tok/s |
|---|---|---|
| normal reads | 116.5 | 25.36 |
| Xolotl Direct | 116.0 | 25.48 |
| Xolotl Direct + file lookahead | **113.0** | **26.14 (+3.1 %)** |

Honest note: on its own, the direct path saves ~1.7 ms of file waiting per pass but barely moves the pass, because
those reads are already overlapped with other work. Its gain comes from what it enables: a VRAM stash that the
lookahead fills a layer early with no RAM-bus cost.

## Safety

- **Two cards must never read each other at the same time**: PCIe can deadlock and take the PC with it. That is why the driver
  refuses this mapping for ordinary programs. Xolotl keeps to one rule: of a pair of cards only one ever reads the other's memory. Writes are
  safe both ways. Keep that rule if you use `share_vram()` in code of your own.
- Small copies (under ~32 KiB) *out of* a shared window are done by the CPU over PCIe and are slow: read small pieces with a kernel.
- The modules do nothing until Xolotl opens them. They never touch the NVMe driver, the filesystem or the NVIDIA driver's code.
- Each checks a magic number before freeing anything (it refuses and warns instead of freeing a foreign pointer).
- `xolcard` keeps a window alive until the last pin on it is gone, also when the program is killed: it is freed about ten seconds
  after the engine stops, and `load.sh unload` refuses until then.
- One kernel-side registration of `xolp2p` (the NVMe window's page structs) lasts until the next reboot. It is harmless and is reused.
- During development an early version of `xolp2p` crashed the kernel (a NULL pointer on release). That bug is fixed
  and the magic checks were added because of it. Load the modules on a machine where a reboot is acceptable the first time.

## Still to do

- [ ] Numbers from a second box: a wider second slot, other cards, other drives.
- [ ] Faster model loading through NVMe direct.
- [ ] The file lookahead of the GGUF engine on its normal path too, so users without the modules get its gain.
