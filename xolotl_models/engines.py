"""Build, locate and check the Xolotl engines a model needs - pure Python 3.10+ stdlib, Linux and Windows.

    python -m xolotl_models.engines check
    python -m xolotl_models.engines plan <engine-id> [--archs 86;89] [--src DIR] [--build-dir DIR]
    python -m xolotl_models.engines build <engine-id> [--archs ...] [--jobs 6] [--build-dir DIR]
    python -m xolotl_models.engines locate <engine-id> [DIR...]

Library:

    plan_build(engine_id, archs, src_dir, build_dir) -> list of command argv lists
    build(engine_id, archs, src_dir, build_dir)      -> Path of the engine binary
    locate(engine_id, dirs)                          -> Path or None
    check_toolchain()                                -> probe dict (tools, versions, missing + install hints)
    requirements(os)                                 -> list of what must be installed, with hints per OS
    engine_ids(), engine_info(engine_id)

Engine ids and what each builds:

    ds41    ds41_generate                              DeepSeek-V4.1-Flash (README Quick start; docs/WINDOWS.md)
    strata  strata (alias xolotl)                      the main Qwen3.8 / Flash-Next engine (README)
    dense   xolotl-dense                               Qwen3.8-27B / Ternary Bonsai dense engine (STRATA_DENSE)
    inkling xolotl-inkling + xolotl-inkling-dspark     Inkling-2-Mini (docs/INKLING.md)
    glimmer xolotl-glimmer                             Muse Glimmer 30B (docs/GLIMMER.md)
    lfm3    xolotl-lfm3 + helpers                      LFM3-Omni (docs/LFM3.md)
    hy4     xolotl-hy4                                 Hy4-flash (src/hy4f/README.md)
    ernie   ernie_generate                             ERNIE-5.5-Flash preview (docs/ERNIE.md)
    ada     xolotl-ada                                 Mistral 5 Nano and DeepSeek V4.1 packs, RTX 40 (or 50, untested) main card (src/ada/README.md)

Honest support matrix (engine: Linux / Windows):

    ds41     built+tested / builds untested
    strata   built+tested / builds untested
    dense    built+tested / builds untested
    inkling  built+tested / builds untested
    glimmer  built+tested / builds untested (picture helper: POSIX only)
    lfm3     built+tested / builds untested (helpers have build-helpers-win.bat)
    hy4      unsupported  / unsupported
    ernie    built+tested / builds untested
    ada      built+tested / built+tested (deepseek-ada, one RTX 4090, docs/XOLOTL_INSTALL.md)

  built+tested     the README / AGENTS.md build (build-xolotl/) and the engine's docs show it built and run; the
                   installer gate rebuilt inkling from a scratch directory and ran its `--help`.
  builds untested  the CMake target exists and is not excluded on that OS, but no build or run on it is documented
                   here: ds41 has a native Windows guide (docs/WINDOWS.md, build-win.bat,
                   community-tested on a 3090); strata and dense have WIN32 branches in CMakeLists.txt and setup.py's
                   Windows source path compiles strata; inkling/glimmer/lfm3/ernie use the same CUDA + ggml-cuda
                   gating and have no Windows runs documented.  glimmer's xolotl-glimmer-vision helper has only a
                   POSIX script (tools/glimmer/build-helpers.sh).
  unsupported      hy4: the xolotl-hy4 target is EXCLUDE_FROM_ALL and gated on XOLOTL_HY4F_COMPAT (src/hy4f/README.md:
                   the adapter to Xolotl's strata_kernels API is not landed), on both OSes.

What every engine build needs (requirements() has the per-distro and winget hints): CMake >= 3.24 + Ninja, the NVIDIA
CUDA Toolkit (nvcc >= 12.0; 13.0+ for RTX 50 / sm_120), a C++20 compiler (g++ / clang++, or MSVC from Visual Studio
2022 Build Tools on Windows) and git (llama.cpp at the pinned commit + tools/xolotl/ggml/xolotl-ggml.patch).  The
engines are CUDA-only builds (STRATA_ENABLE_CUDA=ON + STRATA_GGML_CUDA=ON).

Defaults: source = this repository; build dir = ${XDG_DATA_HOME:-~/.local/share}/xolotl/engines/<id>/build on Linux,
%LOCALAPPDATA%\\Xolotl\\engines\\<id>\\build on Windows.  Re-running build() is incremental (CMake + Ninja reuse the
configured build dir); the log is <build-dir>/build.log.

xolotl-ada is a CMake project of its own (src/ada): it needs CUDA 13.0+ and GCC 13+, no llama.cpp, and puts its binary in
src/ada/bin beside the server it runs (src/ada/serve, with a Python environment the build makes in src/ada/.venv).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import cards

CMAKE_MIN = (3, 24)
CUDA_MIN = (12, 0)
ARCH_MIN = 75              # RTX 20: the oldest CMakeLists.txt builds for without its experimental switch
CUDA_MIN_SM120 = (13, 0)   # RTX 50 (sm_120): mirrors setup.py's need_cuda rule


class EngineError(RuntimeError):
    """Base error for the engines module."""


class UnknownEngine(EngineError):
    """The engine id is not one of engine_ids()."""


class UnsupportedError(EngineError):
    """The engine (or one of its helpers) cannot be built on this OS."""


class BuildError(EngineError):
    """A build step failed, or finished without the expected binary."""


@dataclass(frozen=True)
class Engine:
    id: str
    targets: tuple[str, ...]          # CMake targets to build
    binaries: tuple[str, ...]         # primary binary first (no .exe suffix)
    helpers: tuple[str, ...]          # helper binaries (built separately or as extra targets)
    options: tuple[str, ...]          # engine-specific CMake -D flags
    extra_runtime: tuple[str, ...]    # files/dirs the engine needs at run time besides the binary
    linux_status: str
    windows_status: str
    helper_kind: str = ""             # "", "lfm3" or "glimmer" (helper build script)
    arch_override_option: str = ""    # a per-target CUDA arch cache variable, e.g. HY4F_CUDA_ARCHITECTURES
    source_subdir: str = ""           # a CMake project of its own in this folder of the checkout (xolotl-ada: src/ada)
    cuda_min: tuple[int, int] | None = None   # newer than CUDA_MIN
    gcc_min: int = 0                  # oldest g++ major version (0 = any with C++20)


_ENGINE_LIST = (
    Engine(
        id="ds41", targets=("ds41_generate",), binaries=("ds41_generate",), helpers=(),
        options=("-DSTRATA_DSV41_FQ_OP=ON", "-DSTRATA_DSV41_HC_MIX=ON"),
        extra_runtime=("the model GGUF (joined from parts) and its tokenizer/ folder (vocab.json, merges.txt, "
                       "token_type.json)", "Engram tables (tools/v41/extract_engram.py) and rank file for the MoE tier",
                       "<stem>.exl3/ sidecar beside an EXL3 GGUF"),
        linux_status="built+tested", windows_status="builds untested",
    ),
    Engine(
        id="strata", targets=("strata",), binaries=("strata", "xolotl"), helpers=(),
        options=(),
        extra_runtime=("xolotl-vision / strata-vision (tools/vision, a separate CMake project) for pictures",
                       "the model's engine pack dir (pack-*) or GGUF shards and its tokenizer pack"),
        linux_status="built+tested", windows_status="builds untested",
    ),
    Engine(
        id="dense", targets=("xolotl-dense",), binaries=("xolotl-dense", "strata-dense"), helpers=(),
        options=("-DSTRATA_DENSE=ON",),
        extra_runtime=("the model GGUF and its tokenizer pack", "mmproj vision GGUF for pictures"),
        linux_status="built+tested", windows_status="builds untested",
    ),
    Engine(
        id="inkling", targets=("xolotl-inkling", "xolotl-inkling-dspark"),
        binaries=("xolotl-inkling",), helpers=("xolotl-inkling-dspark",),
        options=("-DSTRATA_DENSE=ON",),
        extra_runtime=("tokenizer pack (tools/inkling/export_tokenizer.py)", "mmproj GGUF for pictures",
                       "the DSpark drafter GGUF (--dspark), run by xolotl-inkling-dspark"),
        linux_status="built+tested", windows_status="builds untested",
    ),
    Engine(
        id="glimmer", targets=("xolotl-glimmer",), binaries=("xolotl-glimmer",),
        helpers=("xolotl-glimmer-vision",),
        options=("-DSTRATA_DENSE=ON",),
        extra_runtime=("tokenizer folder (tools/strata_tokenizer.py)", "the model GGUF; optional DFlash drafter GGUF",
                       "xolotl-glimmer-vision, built by tools/glimmer/build-helpers.sh against a llama.cpp checkout "
                       "with Muse Glimmer support (POSIX only)"),
        linux_status="built+tested", windows_status="builds untested", helper_kind="glimmer",
    ),
    Engine(
        id="lfm3", targets=("xolotl-lfm3",), binaries=("xolotl-lfm3",),
        helpers=("xolotl-lfm3-vision", "xolotl-lfm3-speech", "lfm3_ref_dump"),
        options=("-DSTRATA_DENSE=ON",),
        extra_runtime=("tokenizer.json, tokenizer_config.json and chat_template.jinja",
                       "mmproj-LFM3-Omni-2B GGUF",
                       "xolotl-lfm3-vision and xolotl-lfm3-speech, built by tools/lfm3/build-helpers.sh (Linux) or "
                       "tools/lfm3/build-helpers-win.bat (Windows) against a llama.cpp checkout f3586e6+"),
        linux_status="built+tested", windows_status="builds untested", helper_kind="lfm3",
    ),
    Engine(
        id="hy4", targets=("xolotl-hy4",), binaries=("xolotl-hy4",), helpers=(),
        options=("-DXOLOTL_BUILD_HY4F=ON", "-DXOLOTL_HY4F_COMPAT=ON"),
        extra_runtime=("both GGUF shards (Hy4-flash-XQ-60.gguf plus the companion Q3_K shard)",
                       "tokenizer pack and the 4 Engram tables", "HY4F_TIER_DEVICE / HY4F_* environment settings"),
        linux_status="unsupported", windows_status="unsupported", arch_override_option="HY4F_CUDA_ARCHITECTURES",
    ),
    Engine(
        id="ernie", targets=("ernie_generate",), binaries=("ernie_generate",), helpers=(),
        options=(),
        extra_runtime=("the model GGUF (joined from parts)", "tokenizer pack (tools/strata_tokenizer.py)"),
        linux_status="built+tested", windows_status="builds untested",
    ),
    Engine(
        id="ada", targets=("all",), binaries=("xolotl-ada",), helpers=(),
        options=("-DPEER_AMPERE=ON",),      # RTX 30 cards can help; the main card's architecture is chosen in plan_build
        extra_runtime=("the .xolotl pack (tokenizer, drafter and vision are inside it)",
                       "src/ada/serve and src/ada/.venv of the checkout it was built from",
                       "DeepSeek V4.1: the Engram tables folder beside the pack"),
        linux_status="built+tested", windows_status="built+tested", source_subdir="src/ada",
        cuda_min=(13, 0), gcc_min=13,
    ),
)

ENGINES = {e.id: e for e in _ENGINE_LIST}
ENGINE_ORDER = tuple(e.id for e in _ENGINE_LIST)


def engine_ids() -> list[str]:
    """The engine ids this module knows, in catalog order."""
    return list(ENGINE_ORDER)


def _get(engine_id: str) -> Engine:
    try:
        return ENGINES[engine_id]
    except KeyError:
        raise UnknownEngine(f"unknown engine id {engine_id!r}; known ids: {', '.join(ENGINE_ORDER)}") from None


def engine_info(engine_id: str, os_name: str | None = None) -> dict:
    """Static description of an engine: targets, binaries (with the OS suffix), helpers, CMake options, runtime
    files and the support status on each OS."""
    e = _get(engine_id)
    os_name = _norm_os(os_name)
    suffix = ".exe" if os_name == "windows" else ""
    status = e.linux_status if os_name == "linux" else e.windows_status
    return {
        "id": e.id,
        "os": os_name,
        "targets": list(e.targets),
        "binaries": [b + suffix for b in e.binaries],
        "primary_binary": e.binaries[0] + suffix,
        "helpers": [h + suffix for h in e.helpers],
        "cmake_options": list(e.options),
        "extra_runtime": list(e.extra_runtime),
        "status": status,
        "linux_status": e.linux_status,
        "windows_status": e.windows_status,
        "buildable": status != "unsupported",
    }


# --- OS + paths -------------------------------------------------------------

def _os_name() -> str:
    """Host OS as "linux" / "windows" / "macos" (tests patch this to simulate another OS)."""
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _norm_os(os_name: str | None) -> str:
    name = (os_name or _os_name()).strip().lower()
    if name in ("win", "win32", "windows", "nt"):
        return "windows"
    if name in ("linux", "posix"):
        return "linux"
    raise UnsupportedError(f"unsupported OS {os_name!r}: engines build on Linux and Windows only")


def default_src_dir() -> Path:
    """This repository's checkout (the parent of the xolotl_models package)."""
    return Path(__file__).resolve().parent.parent


def default_build_dir(engine_id: str, os_name: str | None = None, env: dict | None = None) -> Path:
    """Default build dir for an engine: ${XDG_DATA_HOME:-~/.local/share}/xolotl/engines/<id>/build on Linux,
    %LOCALAPPDATA%\\Xolotl\\engines\\<id>\\build on Windows."""
    os_name = _norm_os(os_name)
    env = os.environ if env is None else env
    if os_name == "windows":
        base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Xolotl" / "engines" / engine_id / "build"
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "xolotl" / "engines" / engine_id / "build"


# --- tool probing -----------------------------------------------------------

def _which(name: str) -> str | None:
    return shutil.which(name)


def _run_capture(argv: list[str], timeout: float = 30) -> tuple[int, str]:
    """Run a short probe command; returns (returncode, stdout+stderr).  Never raises for a missing program."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _search_dirs(base: Path, pattern: str, leaf: tuple[str, ...]) -> list[str]:
    try:
        entries = sorted(base.glob(pattern), reverse=True)
    except OSError:
        return []
    return [str(p.joinpath(*leaf)) for p in entries]


def _find_nvcc(os_name: str, env: dict) -> tuple[str | None, tuple[int, int] | None]:
    """The nvcc that should build the engines (newest toolkit found), like setup.py's find_nvcc."""
    leaf = ("bin", "nvcc.exe" if os_name == "windows" else "nvcc")
    cands: list[str] = []
    pick = env.get("STRATA_NVCC")
    if pick:
        cands.append(pick)
    w = _which("nvcc")
    if w:
        cands.append(w)
    for var in ("CUDA_PATH", "CUDA_HOME"):
        if env.get(var):
            cands.append(str(Path(env[var]).joinpath(*leaf)))
    if os_name == "windows":
        base = Path(env.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.is_dir():
            cands += _search_dirs(base, "*", leaf)
    else:
        for root in ("/usr/local", "/opt"):
            cands += _search_dirs(Path(root), "cuda*", leaf)
    best: tuple[str | None, tuple[int, int] | None] = (None, None)
    for c in dict.fromkeys(cands):
        if not c or not Path(c).is_file():
            continue
        rc, out = _run_capture([c, "--version"])
        m = re.search(r"release\s+(\d+)\.(\d+)", out) if rc == 0 else None
        if not m:
            continue
        ver = (int(m.group(1)), int(m.group(2)))
        if best[1] is None or ver > best[1]:
            best = (c, ver)
    return best


def _find_vswhere(env: dict) -> Path | None:
    base = env.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
    p = Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    return p if p.is_file() else None


def _find_vcvars(env: dict) -> tuple[Path | None, Path | None]:
    """(vswhere.exe, vcvars64.bat) of the newest Visual Studio with the C++ x64 tools, found through vswhere.
    STRATA_VCVARS=<path to vcvars64.bat> picks one by hand."""
    override = env.get("STRATA_VCVARS")
    if override:
        v = Path(override)
        return _find_vswhere(env), (v if v.is_file() else None)
    vswhere = _find_vswhere(env)
    if vswhere is None:
        return None, None
    rc, out = _run_capture([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                            "-property", "installationPath"])
    if rc != 0:
        return vswhere, None
    for line in out.splitlines():
        p = line.strip()
        if not p:
            continue
        v = Path(p) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if v.is_file():
            return vswhere, v
    return vswhere, None


def _ver_tuple(v: str | None) -> tuple[int, ...]:
    if not v:
        return ()
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _detect_gpus() -> list[dict]:
    """NVIDIA cards via nvidia-smi: [{"name", "arch": 89, "compute_cap": "8.9"}] (empty when none/unavailable)."""
    exe = _which("nvidia-smi")
    if not exe:
        return []
    rc, out = _run_capture([exe, "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    if rc != 0:
        return []
    gpus: list[dict] = []
    for line in out.splitlines():
        if "," not in line:
            continue
        name, cap = (x.strip() for x in line.split(",", 1))
        m = re.match(r"(\d+)\.(\d+)", cap)
        if not m:
            continue
        gpus.append({"name": name, "arch": int(m.group(1)) * 10 + int(m.group(2)), "compute_cap": cap})
    return gpus


def detect_archs() -> list[int]:
    """CUDA architecture numbers (86, 89, 120 ...) of the NVIDIA cards on this PC; empty when none are found.  An old card
    beside a newer one (a GTX 1050 for the screens) is left out: the build would stop at it."""
    archs = sorted({g["arch"] for g in _detect_gpus()})
    return [a for a in archs if a >= ARCH_MIN] or archs


# --- requirements + install hints -------------------------------------------

_INSTALL_HINTS: dict[str, dict] = {
    "cmake": {
        "min": "3.24",
        "why": "configures each engine build (CMakeLists.txt requires CMake 3.24)",
        "linux": {
            "apt": "sudo apt-get install -y cmake ninja-build",
            "dnf": "sudo dnf install -y cmake ninja-build",
            "pacman": "sudo pacman -S --needed cmake ninja",
            "zypper": "sudo zypper install -y cmake ninja",
            "pip": "python3 -m pip install cmake ninja",
            "url": "https://cmake.org/download/",
        },
        "windows": {
            "winget": ["winget install -e --id Kitware.CMake", "winget install -e --id Ninja-build.Ninja"],
            "pip": "python -m pip install cmake ninja",
            "url": "https://cmake.org/download/",
        },
    },
    "ninja": {
        "min": "any",
        "why": "the build tool the engines are configured with (-G Ninja)",
        "linux": {
            "apt": "sudo apt-get install -y ninja-build",
            "dnf": "sudo dnf install -y ninja-build",
            "pacman": "sudo pacman -S --needed ninja",
            "zypper": "sudo zypper install -y ninja",
            "pip": "python3 -m pip install ninja",
        },
        "windows": {
            "winget": ["winget install -e --id Ninja-build.Ninja"],
            "pip": "python -m pip install ninja",
            "url": "https://ninja-build.org/",
        },
    },
    "nvcc": {
        "min": "12.0 (13.0+ for RTX 50 / sm_120)",
        "why": "compiles the engines' CUDA kernels (every engine is a CUDA build: STRATA_ENABLE_CUDA + STRATA_GGML_CUDA)",
        "linux": {
            "apt": "add NVIDIA's CUDA apt repository, then: sudo apt-get install -y cuda-toolkit-13-0",
            "dnf": "sudo dnf install -y cuda-toolkit",
            "pacman": "sudo pacman -S --needed cuda",
            "zypper": "sudo zypper install -y cuda-toolkit",
            "url": "https://developer.nvidia.com/cuda-downloads",
        },
        "windows": {
            "winget": ["winget install -e --id Nvidia.CUDA"],
            "note": "CUDA 12.8+ (13.0+ for RTX 50 / sm_120); the installer sets CUDA_PATH - a new shell may be needed",
            "url": "https://developer.nvidia.com/cuda-downloads",
        },
    },
    "compiler": {
        "min": "C++20: g++ 11+ or clang++ 14+ (Linux); Visual Studio 2022 Build Tools with Desktop development with C++ (Windows)",
        "why": "compiles the engine sources (C++20; Visual Studio 2019 is too old)",
        "linux": {
            "apt": "sudo apt-get install -y build-essential",
            "dnf": "sudo dnf groupinstall -y 'Development Tools'",
            "pacman": "sudo pacman -S --needed base-devel",
            "zypper": "sudo zypper install -y gcc-c++",
        },
        "windows": {
            "winget": ["winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "
                       "\"--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools "
                       "--includeRecommended\""],
            "note": "vswhere finds it and build() runs vcvars64.bat for you; STRATA_VCVARS=<vcvars64.bat> picks one by "
                    "hand.  CUDA 13.0-13.2 accept Visual Studio 2022 only.",
            "url": "https://visualstudio.microsoft.com/downloads/",
        },
    },
    "git": {
        "min": "any",
        "why": "llama.cpp at the pinned commit + tools/xolotl/ggml/xolotl-ggml.patch (tools/xolotl/fetch-llama.sh, or "
               "CMake's FetchContent clone when STRATA_GGML_DIR is unset)",
        "linux": {
            "apt": "sudo apt-get install -y git",
            "dnf": "sudo dnf install -y git",
            "pacman": "sudo pacman -S --needed git",
            "zypper": "sudo zypper install -y git",
        },
        "windows": {
            "winget": ["winget install -e --id Git.Git"],
            "note": "Git for Windows also gives Git Bash for tools/xolotl/fetch-llama.sh; without it CMake clones the "
                    "pinned llama.cpp itself",
            "url": "https://git-scm.com/download/win",
        },
    },
    "disk": {
        "min": "8 GB free (20+ GB for a full multi-target build)",
        "why": "one engine's build tree (object files and CUDA binaries); the default build dir lives under "
               "${XDG_DATA_HOME:-~/.local/share}/xolotl/engines on Linux, %LOCALAPPDATA%\\Xolotl\\engines on Windows",
        "linux": {"check": "df -h ~"},
        "windows": {"check": "dir /-c %LOCALAPPDATA%"},
    },
}

REQUIREMENT_NAMES = ("cmake", "ninja", "nvcc", "compiler", "git", "disk")


def _format_hints(hints: dict, os_name: str) -> str:
    """One line of install instructions from a hints dict."""
    parts: list[str] = []
    if os_name == "windows":
        for w in hints.get("winget", []):
            parts.append(w)
        if hints.get("pip"):
            parts.append("or " + hints["pip"] if parts else hints["pip"])
        if hints.get("note"):
            parts.append(hints["note"])
        if hints.get("url"):
            parts.append(hints["url"])
    else:
        labels = (("apt", "Debian/Ubuntu"), ("dnf", "Fedora"), ("pacman", "Arch"), ("zypper", "openSUSE"),
                  ("pip", "pip"), ("check", "check"))
        for key, label in labels:
            if hints.get(key):
                parts.append(f"{label}: {hints[key]}")
        if hints.get("url"):
            parts.append(hints["url"])
    return "; ".join(parts) if parts else "install it with your OS package manager"


def requirements(os_name: str | None = None) -> list[dict]:
    """What has to be installed to build engines on this OS, with install hints (per distro / winget ids)."""
    os_name = _norm_os(os_name)
    out = []
    for name in REQUIREMENT_NAMES:
        r = _INSTALL_HINTS[name]
        hints = copy.deepcopy(r[os_name])
        out.append({
            "name": name,
            "min": r["min"],
            "why": r["why"],
            "os": os_name,
            "hints": hints,
            "hint": _format_hints(hints, os_name),
        })
    return out


def _missing(name: str, why: str, os_name: str) -> dict:
    r = _INSTALL_HINTS[name]
    hints = copy.deepcopy(r.get(os_name, {}))
    return {"name": name, "why": why, "hint": _format_hints(hints, os_name), "hints": hints}


def check_toolchain(os_name: str | None = None, env: dict | None = None, engine_id: str | None = None) -> dict:
    """Probe the build tools: cmake, ninja, nvcc (version), compiler (gcc/clang++ or MSVC via vswhere/vcvars), git,
    the NVIDIA cards' CUDA archs.  Returns {cmake, ninja, nvcc, compiler, git, gpus, archs, ok, missing, warnings};
    every `missing` entry carries install hints for the OS (per distro on Linux, winget ids on Windows)."""
    os_name = _norm_os(os_name)
    env = os.environ if env is None else env
    e = _get(engine_id) if engine_id else None      # an engine with its own minimum versions (xolotl-ada)
    missing: list[dict] = []
    warnings: list[str] = []

    gpus = _detect_gpus()
    archs = sorted({g["arch"] for g in gpus})

    # cmake
    cmake_path = _which("cmake")
    cmake_ver: str | None = None
    if cmake_path:
        rc, out = _run_capture([cmake_path, "--version"])
        if rc == 0:
            m = re.search(r"version\s+(\d+\.\d+(?:\.\d+)?)", out)
            cmake_ver = m.group(1) if m else None
    cmake_ok = bool(cmake_path and cmake_ver and _ver_tuple(cmake_ver)[:2] >= CMAKE_MIN)
    if not cmake_ok:
        why = (f"cmake {cmake_ver} is older than {CMAKE_MIN[0]}.{CMAKE_MIN[1]}"
               if cmake_path and cmake_ver else "cmake is not on PATH")
        missing.append(_missing("cmake", why, os_name))

    # ninja
    ninja_path = _which("ninja")
    ninja_ver: str | None = None
    if ninja_path:
        rc, out = _run_capture([ninja_path, "--version"])
        if rc == 0:
            m = re.search(r"(\d+\.\d+(?:\.\d+)?)", out)
            ninja_ver = m.group(1) if m else None
    ninja_ok = bool(ninja_path)
    if not ninja_ok:
        missing.append(_missing("ninja", "ninja is not on PATH", os_name))

    # nvcc
    nvcc_path, nvcc_v = _find_nvcc(os_name, env)
    nvcc_ver = f"{nvcc_v[0]}.{nvcc_v[1]}" if nvcc_v else None
    need = CUDA_MIN_SM120 if any(a >= 120 for a in archs) else CUDA_MIN
    engine_need = e is not None and e.cuda_min is not None and e.cuda_min > need
    if engine_need:
        need = e.cuda_min
    nvcc_ok = bool(nvcc_path and nvcc_v and nvcc_v >= need)
    if not nvcc_ok:
        if nvcc_path and nvcc_v and engine_need:
            why = f"CUDA {nvcc_ver} is older than {need[0]}.{need[1]}, which {e.binaries[0]} needs"
        elif nvcc_path and nvcc_v:
            why = (f"CUDA {nvcc_ver} cannot build for RTX 50 (sm_120), which needs CUDA "
                   f"{need[0]}.{need[1]}+" if need == CUDA_MIN_SM120
                   else f"CUDA {nvcc_ver} is older than {need[0]}.{need[1]}")
        else:
            why = "nvcc (the NVIDIA CUDA Toolkit) was not found"
        missing.append(_missing("nvcc", why, os_name))
    elif nvcc_v == (13, 2) and env.get("STRATA_NVCC") is None:
        rc, out = _run_capture([nvcc_path or "nvcc", "--version"])
        m = re.search(r"V(\d+)\.(\d+)\.(\d+)", out)
        build = int(m.group(3)) if m else 0
        if build and build < 86 and any(a >= 120 for a in archs):
            warnings.append("CUDA 13.2.0 / 13.2.1's nvcc made wrong answers for RTX 50 (sm_120): use CUDA 13.0, "
                            "13.1 or 13.2.2 (STRATA_NVCC=<nvcc> picks one); see setup.py's sm120_nvcc")

    # compiler
    if os_name == "windows":
        vswhere, vcvars = _find_vcvars(env)
        comp_ok = vcvars is not None
        compiler = {"ok": comp_ok, "name": "MSVC (Visual Studio)", "vswhere": str(vswhere) if vswhere else None,
                    "vcvars": str(vcvars) if vcvars else None, "version": None}
        if not comp_ok:
            why = ("Visual Studio 2022 Build Tools (MSVC + vcvars64.bat) not found"
                   + ("" if vswhere else " - vswhere.exe is missing"))
            missing.append(_missing("compiler", why, os_name))
    else:
        comp_path = None
        comp_name = None
        for cand in ("g++", "clang++", "c++"):
            w = _which(cand)
            if w:
                comp_path, comp_name = w, cand
                break
        comp_ver: str | None = None
        if comp_path:
            rc, out = _run_capture([comp_path, "--version"])
            if rc == 0:
                m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out)
                comp_ver = m.group(0) if m else None
                if "clang" in out.lower():
                    comp_name = "clang++"
                elif "g++" in out.lower() or "gcc" in out.lower():
                    comp_name = "g++"
        comp_ok = comp_path is not None
        compiler = {"ok": comp_ok, "name": comp_name, "path": comp_path, "version": comp_ver}
        if not comp_ok:
            missing.append(_missing("compiler", "no C++ compiler (g++ / clang++) on PATH", os_name))
        elif e is not None and e.gcc_min and comp_name == "g++" and comp_ver and _ver_tuple(comp_ver)[0] < e.gcc_min:
            comp_ok = compiler["ok"] = False
            missing.append(_missing("compiler", f"g++ {comp_ver} is older than {e.gcc_min}, which {e.binaries[0]} needs", os_name))

    # git
    git_path = _which("git")
    git_ver: str | None = None
    if git_path:
        rc, out = _run_capture([git_path, "--version"])
        if rc == 0:
            m = re.search(r"(\d+\.\d+(?:\.\d+)?)", out)
            git_ver = m.group(1) if m else None
    git_ok = git_path is not None
    if not git_ok:
        missing.append(_missing("git", "git is not on PATH", os_name))

    if not archs:
        warnings.append("no NVIDIA GPU detected by nvidia-smi; pass archs explicitly or CMAKE_CUDA_ARCHITECTURES "
                        "defaults to native")
    if os_name == "linux" and not _which("bash"):
        warnings.append("bash was not found: tools/xolotl/fetch-llama.sh cannot run (CMake can still fetch llama.cpp "
                        "when STRATA_GGML_DIR is unset, or pass llama_dir)")

    return {
        "os": os_name,
        "cmake": {"ok": cmake_ok, "path": cmake_path, "version": cmake_ver, "min": f"{CMAKE_MIN[0]}.{CMAKE_MIN[1]}"},
        "ninja": {"ok": ninja_ok, "path": ninja_path, "version": ninja_ver},
        "nvcc": {"ok": nvcc_ok, "path": nvcc_path, "version": nvcc_ver, "min": f"{CUDA_MIN[0]}.{CUDA_MIN[1]}"},
        "compiler": compiler,
        "git": {"ok": git_ok, "path": git_path, "version": git_ver},
        "gpus": gpus,
        "archs": archs,
        "ok": not missing,
        "missing": missing,
        "warnings": warnings,
    }


# --- build planning ---------------------------------------------------------

def _arch_list(archs) -> list[str]:
    """Normalise archs (None -> detected cards, "86;89" / [86, 89] / 86 / "native") to a list of strings."""
    if archs is None:
        return [str(a) for a in detect_archs()]
    if isinstance(archs, int):
        archs = [archs]
    if isinstance(archs, str):
        parts = [p for p in re.split(r"[;,\s]+", archs.strip()) if p]
    else:
        parts = [str(p) for p in archs]
    out: list[str] = []
    for p in parts:
        p = p.strip()
        m = re.search(r"\d+", p)
        if m:
            if m.group() not in out:
                out.append(m.group())
        elif p in ("native", "all", "all-major"):
            if p not in out:
                out.append(p)
        elif p:
            raise ValueError(f"not a CUDA architecture: {p!r}")
    return out


def _cuda_arch_string(archs) -> str:
    vals = _arch_list(archs)
    return ";".join(vals) if vals else "native"


def _helper_steps(engine: Engine, os_name: str, helper_llama: str) -> list[list[str]]:
    if not engine.helper_kind:
        raise EngineError(f"engine {engine.id!r} has no helper programs")
    if engine.helper_kind == "lfm3":
        if os_name == "windows":
            return [["cmd", "/c", r"tools\lfm3\build-helpers-win.bat", helper_llama]]
        return [["bash", "tools/lfm3/build-helpers.sh", helper_llama]]
    if engine.helper_kind == "glimmer":
        if os_name == "windows":
            raise UnsupportedError(
                "glimmer's picture helper (xolotl-glimmer-vision) has no Windows build script: "
                "tools/glimmer/build-helpers.sh is POSIX only; the engine itself builds without it")
        return [["bash", "tools/glimmer/build-helpers.sh", helper_llama]]
    raise EngineError(f"unknown helper kind {engine.helper_kind!r}")


def _build_dirs(engine_id: str, os_name: str, src_dir, build_dir) -> tuple[Path, Path]:
    # Build steps run in the checkout, but the log and the binary check run in the caller's directory.
    src = Path(src_dir) if src_dir else default_src_dir()
    bdir = Path(build_dir) if build_dir else default_build_dir(engine_id, os_name)
    return src.absolute(), bdir.absolute()


def plan_build(engine_id: str, archs=None, src_dir=None, build_dir=None, *, os_name: str | None = None,
               llama_dir=None, helper_llama=None, jobs: int = 6) -> list[list[str]]:
    """The command steps that configure and build an engine: [fetch llama.cpp], cmake configure, cmake --build,
    [helper build when helper_llama is given].  Pure: runs nothing.  Re-running the steps is incremental."""
    e = _get(engine_id)
    os_name = _norm_os(os_name)
    src, bdir = _build_dirs(engine_id, os_name, src_dir, build_dir)
    arch_str = _cuda_arch_string(archs)
    steps: list[list[str]] = []

    if e.source_subdir:      # a project of its own: no llama.cpp, built for one kind of main card
        arch = cards.main_arch(engine_id, _arch_list(archs))
        steps.append(["cmake", "-G", "Ninja", "-S", str(src / e.source_subdir), "-B", str(bdir),
                      "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={arch}", *e.options,
                      *(["-DPEER_ADA=ON"] if arch != "89" else [])])
        steps.append(["cmake", "--build", str(bdir), "-j", str(int(jobs))])
        return steps

    ggml_arg: str | None
    if llama_dir is not None:
        ggml_arg = str(Path(llama_dir).absolute())
    else:
        default_llama = src / "third_party" / "llama.cpp"
        if os_name == "linux":
            steps.append(["bash", "tools/xolotl/fetch-llama.sh"])
            ggml_arg = str(default_llama)
        elif (default_llama / "ggml").is_dir():
            ggml_arg = str(default_llama)
        else:
            ggml_arg = None   # CMake FetchContent clones the pinned llama.cpp and applies xolotl-ggml.patch

    configure = [
        "cmake", "-G", "Ninja", "-S", str(src), "-B", str(bdir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_GGML_CUDA=ON",
        "-DSTRATA_MMQ_KQUANTS=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_str}",
    ]
    if ggml_arg:
        configure.append(f"-DSTRATA_GGML_DIR={ggml_arg}")
    configure.extend(e.options)
    if e.arch_override_option:
        configure.append(f"-D{e.arch_override_option}={arch_str}")
    steps.append(configure)
    steps.append(["cmake", "--build", str(bdir), "--target", *e.targets, "-j", str(int(jobs))])

    if helper_llama is not None:
        helper = str(helper_llama)
        # build-helpers-win.bat accepts "clone" in place of a checkout directory.
        if not (os_name == "windows" and e.helper_kind == "lfm3" and helper.lower() == "clone"):
            helper = str(Path(helper).absolute())
        steps.extend(_helper_steps(e, os_name, helper))
    return steps


# --- running a build --------------------------------------------------------

def _fmt(cmd: list[str], os_name: str = "linux") -> str:
    if os_name == "windows":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _print_line(line: str) -> None:
    print(line, flush=True)


def _exec_step(cmd: list[str], cwd: Path, log, progress, os_name: str = "linux",
               vcvars: Path | None = None) -> int:
    """Run one build step, streaming its combined output to `progress` and `log`.  Returns the exit code."""
    env = None
    if os_name == "windows":
        env = os.environ.copy()
        if env.get("CUDA_PATH"):
            env["PATH"] = os.path.join(env["CUDA_PATH"], "bin") + os.pathsep + env.get("PATH", "")
        if vcvars is not None:
            # Some Visual Studio setups run vswhere.exe by name inside vcvars64.bat.
            vswhere = _find_vswhere(env)
            if vswhere is not None:
                env["PATH"] = str(vswhere.parent) + os.pathsep + env.get("PATH", "")
            # cmd.exe does not understand list2cmdline's backslash-escaped quotes.
            # Get the compiler environment, then pass the build arguments directly.
            setup = subprocess.run(f'cmd.exe /d /u /s /c "call "{vcvars}" >nul && set"',
                                   cwd=str(cwd), env=env, stdout=subprocess.PIPE)
            if setup.returncode:
                message = f"failed to load the Visual Studio environment from {vcvars}"
                log.write(message + "\n")
                progress(message)
                return setup.returncode
            env = dict(line.split("=", 1) for line in setup.stdout.decode("utf-16-le").splitlines()
                       if "=" in line and not line.startswith("="))
    with subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            progress(line.rstrip("\r\n"))
        return proc.wait()


def _binary_path(e: Engine, build_dir: Path, os_name: str, src_dir: Path | None = None) -> Path:
    suffix = ".exe" if os_name == "windows" else ""
    if e.source_subdir:      # ships into <project>/bin, beside the server it starts
        return Path(src_dir or default_src_dir()) / e.source_subdir / "bin" / (e.binaries[0] + suffix)
    return Path(build_dir) / (e.binaries[0] + suffix)


def build(engine_id: str, archs=None, src_dir=None, build_dir=None, *, os_name: str | None = None,
          llama_dir=None, helper_llama=None, jobs: int = 6, log_path=None, progress=None) -> Path:
    """Run plan_build's steps with live output and a log file (<build-dir>/build.log by default), then return the
    path of the engine binary.  Re-running resumes incrementally (the configured CMake build dir is reused)."""
    e = _get(engine_id)
    os_name = _norm_os(os_name)
    src, bdir = _build_dirs(engine_id, os_name, src_dir, build_dir)
    steps = plan_build(engine_id, archs, src, bdir, os_name=os_name, llama_dir=llama_dir,
                       helper_llama=helper_llama, jobs=jobs)
    progress = progress or _print_line
    log_file = Path(log_path) if log_path else bdir / "build.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    bdir.parent.mkdir(parents=True, exist_ok=True)

    vcvars: Path | None = None
    if os_name == "windows":
        _, vcvars = _find_vcvars(os.environ)
        if vcvars is None:
            raise EngineError("Windows build needs Visual Studio 2022 C++ tools (vcvars64.bat). " +
                              _missing("compiler", "", "windows")["hint"])

    if e.linux_status == "unsupported" and os_name == "linux":
        progress(f"note: {engine_id} is gated in this tree ({e.linux_status}): the build may not compile yet")
    if e.windows_status == "unsupported" and os_name == "windows":
        progress(f"note: {engine_id} is unsupported on Windows ({e.windows_status})")

    with log_file.open("a", encoding="utf-8", errors="replace") as log:
        for i, cmd in enumerate(steps, 1):
            header = f"==> [{i}/{len(steps)}] {_fmt(cmd, os_name)}"
            log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {header}\n")
            log.flush()
            progress(header)
            rc = _exec_step(cmd, src, log, progress, os_name=os_name, vcvars=vcvars)
            if rc != 0:
                raise BuildError(f"step {i}/{len(steps)} failed (exit {rc}): {_fmt(cmd, os_name)} - see {log_file}")

    binary = _binary_path(e, bdir, os_name, src)
    if not binary.is_file():
        raise BuildError(f"the build finished but {binary} is missing - see {log_file}")
    return binary


# --- locating existing builds ----------------------------------------------

def _executable_file(p: Path, os_name: str) -> bool:
    if not p.is_file():
        return False
    return os_name == "windows" or os.access(p, os.X_OK)


def locate(engine_id: str, dirs=None, *, os_name: str | None = None) -> Path | None:
    """Find an already-built engine binary.  Searches `dirs` (each dir itself, then its build-xolotl/ and build-win/
    subdirs) when given; otherwise the default build dir, this repo's build-xolotl/ and build-win/, build/ and
    engine/, and ./build-xolotl.  Returns the primary binary's Path or None."""
    e = _get(engine_id)
    os_name = _norm_os(os_name)
    suffix = ".exe" if os_name == "windows" else ""
    names = [b + suffix for b in e.binaries]
    candidates: list[Path] = []
    if dirs is None:
        src = default_src_dir()
        candidates += [default_build_dir(engine_id, os_name), src / "build-xolotl", src / "build-win",
                       src / "build", src / "engine", Path.cwd() / "build-xolotl"]
        if e.source_subdir:
            candidates.insert(0, src / e.source_subdir / "bin")
    else:
        if isinstance(dirs, (str, os.PathLike)):
            dirs = [dirs]
        for d in dirs:
            if not d:
                continue
            p = Path(d).absolute()
            candidates += [p, p / "build-xolotl", p / "build-win"]
            if e.source_subdir:
                candidates.append(p / e.source_subdir / "bin")
    for d in candidates:
        for n in names:
            p = d / n
            if _executable_file(p, os_name):
                return p
    return None


# --- CLI --------------------------------------------------------------------

def _print_check(res: dict) -> None:
    def line(key: str, ok: bool, ver: str | None, where: str | None) -> None:
        print(f"{key:<9} {'ok     ' if ok else 'MISSING'} {ver or '-':<12} {where or ''}".rstrip())

    c = res["cmake"]
    line("cmake", c["ok"], c["version"], c["path"])
    n = res["ninja"]
    line("ninja", n["ok"], n["version"], n["path"])
    v = res["nvcc"]
    line("nvcc", v["ok"], v["version"], (v["path"] or "") + (f" (min {v['min']})" if v["ok"] else ""))
    comp = res["compiler"]
    if res["os"] == "windows":
        line("compiler", comp["ok"], (comp.get("name") or "") if comp["ok"] else None, comp.get("vcvars"))
    else:
        line("compiler", comp["ok"], f"{comp.get('name') or ''} {comp.get('version') or ''}".strip() or None,
             comp.get("path"))
    g = res["git"]
    line("git", g["ok"], g["version"], g["path"])
    if res["gpus"]:
        cards = ", ".join(f"{x['name']} sm_{x['arch']}" for x in res["gpus"])
        print(f"gpus      {len(res['gpus'])} card(s): {cards} (archs {';'.join(str(a) for a in res['archs'])})")
    else:
        print("gpus      none detected (nvidia-smi)")
    for w in res.get("warnings", []):
        print(f"warning:  {w}")
    for m in res["missing"]:
        print(f"missing {m['name']}: {m['why']}")
        print(f"  install: {m['hint']}")
    if res["ok"]:
        print("toolchain: ok")
    else:
        names = ", ".join(m["name"] for m in res["missing"])
        print(f"toolchain: {len(res['missing'])} missing ({names})")


def _print_plan(steps: list[list[str]], os_name: str) -> None:
    for i, cmd in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {_fmt(cmd, os_name)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m xolotl_models.engines",
                                 description="Build, locate and check Xolotl engines (Linux + Windows).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check", help="probe the build toolchain")
    pc.add_argument("--os", dest="os_name", choices=("linux", "windows"), default=None)
    pc.add_argument("--json", action="store_true", dest="json_out")
    pc.add_argument("--engine", choices=ENGINE_ORDER, default=None, help="check this engine's own minimum versions")

    def common_build_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("engine", help=f"engine id: {', '.join(ENGINE_ORDER)}")
        p.add_argument("--archs", default=None, help="CUDA archs, e.g. 86;89 or 120 (default: detected cards)")
        p.add_argument("--src", dest="src_dir", default=None, help="Xolotl source checkout")
        p.add_argument("--build-dir", dest="build_dir", default=None, help="build directory")
        p.add_argument("--llama-dir", dest="llama_dir", default=None,
                       help="llama.cpp checkout with xolotl-ggml.patch (default: <src>/third_party/llama.cpp)")
        p.add_argument("--helper-llama", dest="helper_llama", default=None,
                       help="llama.cpp checkout for an engine's helper programs (lfm3, glimmer)")
        p.add_argument("--jobs", type=int, default=6, help="parallel build jobs (default 6)")
        p.add_argument("--os", dest="os_name", choices=("linux", "windows"), default=None)

    pp = sub.add_parser("plan", help="print the build steps for an engine")
    common_build_args(pp)
    pp.add_argument("--json", action="store_true", dest="json_out")

    pb = sub.add_parser("build", help="configure and build an engine")
    common_build_args(pb)
    pb.add_argument("--log", dest="log_path", default=None, help="build log file (default <build-dir>/build.log)")
    pb.add_argument("--dry-run", action="store_true", help="print the plan and exit")

    pl = sub.add_parser("locate", help="find an already-built engine binary")
    pl.add_argument("engine", help=f"engine id: {', '.join(ENGINE_ORDER)}")
    pl.add_argument("dirs", nargs="*", help="directories to search (default: default build dir, build-xolotl/, ...)")
    pl.add_argument("--os", dest="os_name", choices=("linux", "windows"), default=None)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            res = check_toolchain(args.os_name, engine_id=args.engine)
            if args.json_out:
                print(json.dumps(res, indent=2))
            else:
                _print_check(res)
            return 0 if res["ok"] else 1

        if args.cmd == "plan":
            steps = plan_build(args.engine, args.archs, args.src_dir, args.build_dir, os_name=args.os_name,
                               llama_dir=args.llama_dir, helper_llama=args.helper_llama, jobs=args.jobs)
            if args.json_out:
                print(json.dumps(steps, indent=2))
            else:
                _print_plan(steps, _norm_os(args.os_name))
            return 0

        if args.cmd == "build":
            if args.dry_run:
                steps = plan_build(args.engine, args.archs, args.src_dir, args.build_dir, os_name=args.os_name,
                                   llama_dir=args.llama_dir, helper_llama=args.helper_llama, jobs=args.jobs)
                _print_plan(steps, _norm_os(args.os_name))
                return 0
            out = build(args.engine, args.archs, args.src_dir, args.build_dir, os_name=args.os_name,
                        llama_dir=args.llama_dir, helper_llama=args.helper_llama, jobs=args.jobs,
                        log_path=args.log_path)
            print(f"built: {out}")
            return 0

        if args.cmd == "locate":
            found = locate(args.engine, args.dirs or None, os_name=args.os_name)
            if found is None:
                print(f"{args.engine}: not found", file=sys.stderr)
                return 1
            print(found)
            return 0
    except (EngineError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
