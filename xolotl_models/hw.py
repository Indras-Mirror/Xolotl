"""Hardware probe for the Xolotl model hub: OS, CPU, RAM, NVIDIA cards and a disk path.

Standard library only; runs on Linux and Windows.  `probe(path=None)` never raises: a machine without `nvidia-smi`
gets `gpus: []`, missing /proc or ctypes paths give `None` fields.  Run it directly to see this machine's JSON:

    python3 -c "from xolotl_models import hw; import json; print(json.dumps(hw.probe(), indent=1))"

Card numbers are nvidia-smi's (PCI bus order unless the driver orders otherwise), listed sorted by `index`.
All sizes are GiB (1 unit = 2**30 bytes) rounded to 2 decimals; RAM GiB from MemTotal / `MemAvailable` on Linux,
`GlobalMemoryStatusEx` on Windows.

Tuning classes: "24" = a card of 20 GB and up (24, 32, 48 ...), "12" = a smaller one, "24+12" = a big card with any second card.
They choose settings; which card runs what is decided by memory and capability in cards.py.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

GIB = 1 << 30
CARD_24_GB = 20.0   # >= this total VRAM => "24" class
CARD_MIN_GB = 4.0   # smaller cards are left alone; up to 20 GB => "12" class


# --- small helpers -----------------------------------------------------------------------------------------------------

def _round2(x: float) -> float:
    return round(float(x), 2)


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    """Run a command and return stdout, or None when it is missing, times out or fails."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout or ""


# --- NVIDIA ------------------------------------------------------------------------------------------------------------

def _nvidia_smi_gpus() -> list[dict]:
    """Query nvidia-smi for every card.  Returns [] when nvidia-smi is absent or unsupported."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    # compute_cap exists on newer drivers; pci.bus_id everywhere; retry without the newer fields on failure.
    queries = [
        ("index,name,memory.total,memory.free,compute_cap,pci.bus_id,driver_version", True),
        ("index,name,memory.total,memory.free,pci.bus_id,driver_version", False),
        ("index,name,memory.total,memory.free", False),
    ]
    for fields, has_cc in queries:
        out = _run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
        if out is None:
            continue
        gpus: list[dict] = []
        driver = None
        try:
            for line in out.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    raise ValueError(line)
                idx = int(parts[0])
                name = parts[1]
                total_mib = float(parts[2])
                free_mib = float(parts[3])
                i = 4
                cc = None
                pci = None
                if has_cc:
                    cc = parts[i] if i < len(parts) and parts[i] else None
                    i += 1
                if i < len(parts) and ":" in parts[i]:
                    pci = parts[i]
                    i += 1
                if i < len(parts) and parts[i]:
                    driver = parts[i]
                gpus.append({
                    "index": idx,
                    "name": name,
                    "vram_total_gb": _round2(total_mib / 1024.0),
                    "vram_free_gb": _round2(free_mib / 1024.0),
                    "compute_cap": cc,
                    "pci_bus": pci,
                })
        except (ValueError, IndexError):
            continue
        if gpus:
            gpus.sort(key=lambda g: g["index"])
            if driver:
                gpus[0]["driver_version"] = driver
            return gpus
    return []


def _cuda_driver(gpus: list[dict]) -> str | None:
    if gpus and gpus[0].get("driver_version"):
        return str(gpus[0]["driver_version"])
    out = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=6)
    if out:
        first = out.strip().splitlines()[0].strip() if out.strip() else ""
        if first:
            return first
    return None


# --- cards of other makes ----------------------------------------------------------------------------------------------

_VENDORS = {"0x1002": "AMD", "0x8086": "Intel"}
# the models here run on CUDA engines; other makes have a setup of their own in the same checkout
OTHER_SETUP = {
    "AMD": "AMD cards run Qwen3.8-Flash-Next with Xolotl's HIP engine: ./setup.sh --backend hip (docs/AMD_HIP.md)",
    "Intel": "Intel Arc cards run Qwen3.8-Flash-Next with Xolotl's SYCL engine: ./setup.sh --backend sycl (docs/INTEL.md)",
    "Apple": "Apple Silicon runs Qwen3.8-Flash-Next with Xolotl's Metal engine: ./setup.sh (docs/MAC.md)",
}


def _other_gpus() -> list[dict]:
    """AMD, Intel and Apple graphics, as {"vendor", "name"}: only to say what they can run instead."""
    system = platform.system().lower()
    out: list[dict] = []
    if system == "darwin":
        if platform.machine() == "arm64":
            out.append({"vendor": "Apple", "name": "Apple Silicon"})
    elif system == "windows":
        txt = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"], timeout=20) or ""
        for line in (x.strip() for x in txt.splitlines()):
            vendor = "AMD" if re.search(r"Radeon|AMD", line) else "Intel" if re.search(r"\bArc\b", line) else None
            if vendor:
                out.append({"vendor": vendor, "name": line})
    else:
        for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            try:
                vendor = _VENDORS.get((dev / "vendor").read_text().strip())
                vram = int((dev / "mem_info_vram_total").read_text()) / GIB if (dev / "mem_info_vram_total").exists() else None
            except (OSError, ValueError):
                continue
            if vendor and dev.parent.name.count("-") == 0:
                out.append({"vendor": vendor, "name": f"{vendor} graphics" + (f" {vram:.0f} GB" if vram and vram >= 1 else "")})
    return out


# --- RAM ---------------------------------------------------------------------------------------------------------------

def _ram_linux() -> tuple[float | None, float | None]:
    try:
        info: dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                k, _, rest = line.partition(":")
                toks = rest.split()
                if toks:
                    try:
                        info[k.strip()] = float(toks[0]) / (1024.0 * 1024.0)  # kB -> GiB
                    except ValueError:
                        pass
        total = info.get("MemTotal")
        avail = info.get("MemAvailable", info.get("MemFree"))
        return (_round2(total) if total is not None else None,
                _round2(avail) if avail is not None else None)
    except OSError:
        return None, None


def _ram_windows() -> tuple[float | None, float | None]:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return None, None
        return _round2(st.ullTotalPhys / GIB), _round2(st.ullAvailPhys / GIB)
    except Exception:
        return None, None


def _ram_macos() -> tuple[float | None, float | None]:
    out = _run(["sysctl", "-n", "hw.memsize"])
    total = None
    if out and out.strip().isdigit():
        total = _round2(int(out.strip()) / GIB)
    return total, None


# --- CPU ---------------------------------------------------------------------------------------------------------------

def _cpu_linux() -> dict:
    name = None
    flags: set[str] = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                k, _, v = line.partition(":")
                k = k.strip().lower()
                if k == "model name" and name is None:
                    name = v.strip()
                elif k == "flags":
                    flags.update(v.split())
    except OSError:
        pass
    return {
        "name": name or platform.processor() or None,
        "cores": os.cpu_count() or 0,
        "avx2": ("avx2" in flags) if flags else None,
        "avx512": ("avx512f" in flags) if flags else None,
    }


def _cpu_windows() -> dict:
    avx2 = None
    avx512 = None
    try:
        import ctypes
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # PROCESSOR_FEATURE_ID: PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
        avx2 = bool(k32.IsProcessorFeaturePresent(40))
        avx512 = bool(k32.IsProcessorFeaturePresent(41))
    except Exception:
        pass
    return {
        "name": platform.processor() or platform.machine() or None,
        "cores": os.cpu_count() or 0,
        "avx2": avx2,
        "avx512": avx512,
    }


def _cpu_macos() -> dict:
    out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return {
        "name": (out.strip() if out and out.strip() else platform.processor() or None),
        "cores": os.cpu_count() or 0,
        "avx2": None,
        "avx512": None,
    }


# --- disk --------------------------------------------------------------------------------------------------------------

def _mounts() -> list[tuple[str, str]]:
    """(mount_point, source_device) pairs from /proc/mounts, longest mount first."""
    if not sys.platform.startswith("linux"):
        return []
    out: list[tuple[str, str]] = []
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    src = parts[0].replace("\\040", " ")
                    mnt = parts[1].replace("\\040", " ")
                    out.append((mnt, src))
    except OSError:
        pass
    out.sort(key=lambda m: len(m[0]), reverse=True)
    return out


def _is_nvme(path: str) -> bool | None:
    """Best-effort: is the filesystem holding `path` an NVMe device?  None when it cannot be told."""
    mounts = _mounts()
    if not mounts:
        return None
    real = os.path.realpath(path)
    for mnt, src in mounts:
        if mnt == "/" or real == mnt or real.startswith(mnt.rstrip("/") + "/"):
            if not src.startswith("/dev/"):
                return None  # overlay, tmpfs, fuse, network...
            dev = os.path.basename(src)
            if dev.startswith("nvme"):
                return True
            if dev.startswith(("sd", "hd", "vd", "xvd", "mmcblk")):
                return False
            return None
    return None


def disk_for(path: str | os.PathLike | None = None) -> dict | None:
    """Free/total space on the filesystem holding `path` (the nearest existing parent), NVMe best-effort."""
    if path is None:
        path = os.getcwd()
    probe = Path(path)
    try:
        probe = probe.resolve()
    except OSError:
        pass
    target = probe
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        usage = shutil.disk_usage(str(target))
    except OSError:
        return None
    return {
        "path": str(probe),
        "free_gb": _round2(usage.free / GIB),
        "total_gb": _round2(usage.total / GIB),
        "is_nvme": _is_nvme(str(target)),
    }


# --- picking the models folder ----------------------------------------------------------------------------------------

_SKIP_MNT = ("/boot", "/snap", "/proc", "/sys", "/dev", "/run", "/var/lib/docker", "/var/snap")


def _sys_block(dev: str) -> str | None:
    """The /sys/block name of a partition device: nvme0n1p2 -> nvme0n1, sda3 -> sda."""
    base = os.path.basename(os.path.realpath(dev))
    for cand in (base, base.rstrip("0123456789").rstrip("p") if base.startswith(("nvme", "mmcblk")) else base.rstrip("0123456789")):
        if os.path.isdir(f"/sys/block/{cand}"):
            return cand
    return None


def _rotational(dev: str) -> bool | None:
    blk = _sys_block(dev)
    if not blk:
        return None
    try:
        return Path(f"/sys/block/{blk}/queue/rotational").read_text().strip() == "1"
    except OSError:
        return None


def _windows_drives() -> list[dict]:
    """Fixed drives with bus/media type (PowerShell Storage cmdlets).  [] when PowerShell is unavailable."""
    ps = ("$ErrorActionPreference='SilentlyContinue';"
          "Get-Volume | Where-Object { $_.DriveLetter -and $_.DriveType -eq 'Fixed' } | ForEach-Object {"
          " $p = Get-Partition -DriveLetter $_.DriveLetter; $d = Get-Disk -Number $p.DiskNumber;"
          " $pd = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$d.Number };"
          " [pscustomobject]@{L=[string]$_.DriveLetter; Free=[int64]$_.SizeRemaining; Size=[int64]$_.Size;"
          " Bus=[string]$d.BusType; Media=[string]$pd.MediaType} } | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30).stdout
        import json as _json
        data = _json.loads(out) if out.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    if isinstance(data, dict):
        data = [data]
    res = []
    for d in data:
        bus, media = (d.get("Bus") or "").lower(), (d.get("Media") or "").lower()
        kind = "nvme" if bus == "nvme" else ("ssd" if media == "ssd" else ("hdd" if media == "hdd" else
                                                                            ("usb" if bus == "usb" else "unknown")))
        res.append({"root": f"{d.get('L')}:\\", "free_gb": _round2((d.get("Free") or 0) / GIB),
                    "total_gb": _round2((d.get("Size") or 0) / GIB), "kind": kind})
    return res


def _linux_drives() -> list[dict]:
    res, seen = [], set()
    for mnt, src in _mounts():
        if not src.startswith("/dev/") or src.startswith("/dev/loop") or mnt.startswith(_SKIP_MNT):
            continue
        real = os.path.realpath(src)
        if real in seen:
            continue
        seen.add(real)
        try:
            u = shutil.disk_usage(mnt)
        except OSError:
            continue
        dev = os.path.basename(real)
        rot = _rotational(real)
        kind = "nvme" if dev.startswith("nvme") else ("hdd" if rot else ("ssd" if rot is False else "unknown"))
        res.append({"root": mnt, "free_gb": _round2(u.free / GIB), "total_gb": _round2(u.total / GIB), "kind": kind})
    return res


_KIND_RANK = {"nvme": 0, "ssd": 1, "unknown": 2, "hdd": 3, "usb": 4}


def drives() -> list[dict]:
    """Every local fixed drive: {root, free_gb, total_gb, kind: nvme|ssd|hdd|usb|unknown}, fastest kind first, then the
    most free space."""
    ds = _windows_drives() if platform.system().lower() == "windows" else _linux_drives()
    return sorted(ds, key=lambda d: (_KIND_RANK.get(d["kind"], 2), -(d["free_gb"] or 0)))


def models_dir_on(root: str, home: str | None = None, appdata: str | None = None) -> str:
    """Where the models folder goes on a drive: the per-user default on the system drive, <root>/Xolotl/models elsewhere."""
    home = home or str(Path.home())
    if platform.system().lower() == "windows":
        sysdrive = (os.environ.get("SystemDrive") or "C:").rstrip("\\") + "\\"
        if root.lower() == sysdrive.lower():
            return str(Path(appdata or os.environ.get("LOCALAPPDATA") or str(Path(home) / "AppData" / "Local")) / "Xolotl" / "models")
        return str(Path(root) / "Xolotl" / "models")
    if root == "/" or home.startswith(root.rstrip("/") + "/"):
        return str(Path(os.environ.get("XDG_DATA_HOME") or Path(home) / ".local" / "share") / "xolotl" / "models")
    return str(Path(root) / "Xolotl" / "models")


def _writable(path: str) -> bool:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return os.access(str(p), os.W_OK)


def pick_models_dir(need_gb: float = 60.0) -> dict | None:
    """The fastest local drive with room for `need_gb` (+10 % headroom) that this user can write to:
    {"dir", "root", "kind", "free_gb"}, or None (then the caller keeps its per-user default)."""
    for d in drives():
        if (d["free_gb"] or 0) < need_gb * 1.1:
            continue
        target = models_dir_on(d["root"])
        if _writable(target):
            return {"dir": target, "root": d["root"], "kind": d["kind"], "free_gb": d["free_gb"]}
    return None


# --- probe -------------------------------------------------------------------------------------------------------------

def probe(path: str | os.PathLike | None = None) -> dict:
    """Probe this machine.  Never raises: unknown fields are None, no NVIDIA cards gives gpus [].

    `path` is the directory whose disk is reported under `disk` (defaults to the current directory)."""
    system = platform.system().lower()
    if system == "windows":
        os_name = "windows"
        cpu = _cpu_windows()
        ram_total, ram_free = _ram_windows()
    elif system == "darwin":
        os_name = "macos"
        cpu = _cpu_macos()
        ram_total, ram_free = _ram_macos()
    else:
        os_name = "linux"
        cpu = _cpu_linux()
        ram_total, ram_free = _ram_linux()
    gpus = _nvidia_smi_gpus()
    return {
        "os": os_name,
        "cpu": cpu,
        "ram_total_gb": ram_total,
        "ram_free_gb": ram_free,
        "gpus": gpus,
        "other_gpus": [] if gpus else _other_gpus(),
        "cuda_driver": _cuda_driver(gpus),
        "disk": disk_for(path),
        "drives": drives() if path is None else [],      # no folder given: the installer may pick any of them
    }


# --- classification ----------------------------------------------------------------------------------------------------

def compute_cap(card: dict) -> str | None:
    """The card's CUDA capability ("8.9" = RTX 40 / Ada), from nvidia-smi or, on drivers that do not say, from its name."""
    cap = card.get("compute_cap")
    if cap:
        return str(cap)
    name = str(card.get("name") or "")
    for pat, c in ((r"RTX\s*50\d\d|RTX PRO \d{4} Blackwell", "12.0"), (r"RTX\s*40\d\d|Ada\b", "8.9"), (r"RTX\s*30\d\d|RTX\s*A\d{4}", "8.6"),
                   (r"RTX\s*20\d\d|GTX\s*16\d\d|TITAN RTX", "7.5"), (r"GTX\s*10\d\d|TITAN X", "6.1")):
        if re.search(pat, name):
            return c
    return None


def card_class(vram_total_gb: float | None) -> str | None:
    """'24' for >= 20 GiB, '12' for a smaller card, None below 4 GiB."""
    if vram_total_gb is None:
        return None
    if vram_total_gb >= CARD_24_GB:
        return "24"
    if vram_total_gb * 1.03 >= CARD_MIN_GB:
        return "12"
    return None


def card_classes(hw: dict) -> list[str]:
    """Class token of every usable card, in PCI (nvidia-smi) order: ['12', '24'] for a 3060 + 4090 box."""
    out: list[str] = []
    for g in sorted(hw.get("gpus") or [], key=lambda c: c.get("index", 0)):
        c = card_class(g.get("vram_total_gb"))
        if c:
            out.append(c)
    return out


def class_tokens(hw: dict) -> set[str]:
    """Every tuning class this machine can use: {'24'} / {'12'} / {'24', '12', '24+12'}; two big cards are '24+12' too."""
    classes = card_classes(hw)
    tokens: set[str] = set(classes)
    if "24" in classes and len(classes) >= 2:
        tokens.add("24+12")
    return tokens


def classify(hw: dict) -> str:
    """This machine's tuning class: '24', '12', '24+12', 'cpu-only' (no NVIDIA card) or 'small' (under 4 GB)."""
    tokens = class_tokens(hw)
    if not tokens:
        return "small" if hw.get("gpus") else "cpu-only"
    return next(c for c in ("24+12", "24", "12") if c in tokens)


def describe(hw: dict) -> str:
    """The cards in plain words: 'NVIDIA GeForce RTX 3060 12 GB + NVIDIA GeForce RTX 4090 24 GB'."""
    cards = [f"{g.get('name')} {g.get('vram_total_gb'):g} GB" for g in hw.get("gpus") or []]
    return " + ".join(cards) if cards else ", ".join(g["name"] for g in hw.get("other_gpus") or []) or "no graphics card found"


def main() -> int:
    import json
    print(json.dumps(probe(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
