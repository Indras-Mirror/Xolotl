"""serve/loader_diag.py - name the file a Windows engine could not load.

A Windows program that imports a DLL which is not there ends with exit code 0xC0000135 and prints nothing. The person only sees
"the engine stopped". This reads the engine's import table (the same reader as packaging/binary_deps.py, copied because the
packaging folder does not travel with Control) and lists the DLLs that are neither beside the engine, nor in the Windows
folders, nor part of the GPU driver, so the start error can say which file is missing.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path, PurePosixPath, PureWindowsPath

LOADER_FAILURE_CODES = (0xC0000135,)          # STATUS_DLL_NOT_FOUND


def pe_imports(path: Path) -> list[str]:
    """DLL names a PE file imports at load time (import table) plus delay-load imports."""
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe, = struct.unpack_from("<I", data, 0x3C)
    if pe + 24 > len(data) or data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("bad PE header")
    nsec, = struct.unpack_from("<H", data, pe + 6)
    opt_size, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    sec = opt + opt_size
    if opt_size < 2 or sec > len(data) or sec + nsec * 40 > len(data):
        raise ValueError("bad PE header")
    magic, = struct.unpack_from("<H", data, opt)
    if magic == 0x20B:
        dd_rel = 112
        image_base_off, image_base_fmt = 24, "<Q"
    elif magic == 0x10B:
        dd_rel = 96
        image_base_off, image_base_fmt = 28, "<I"
    else:
        raise ValueError(f"unsupported PE magic: {magic:#x}")
    if opt_size < dd_rel:
        raise ValueError("bad PE optional header")
    image_base, = struct.unpack_from(image_base_fmt, data, opt + image_base_off)
    num_dirs_field, = struct.unpack_from("<I", data, opt + dd_rel - 4)
    max_dirs = (opt_size - dd_rel) // 8
    num_dirs = min(num_dirs_field, max_dirs) if num_dirs_field else max_dirs
    dd = opt + dd_rel

    sections = []
    for i in range(nsec):
        vsize, va, rsize, raw = struct.unpack_from("<IIII", data, sec + i * 40 + 8)
        if rsize == 0 or raw >= len(data):
            continue
        mapped = min(rsize, len(data) - raw)
        if vsize:
            mapped = min(mapped, vsize)
        if mapped > 0:
            sections.append((va, mapped, raw))

    def off(rva: int) -> int:
        for va, size, raw in sections:
            if va <= rva < va + size:
                return raw + rva - va
        raise ValueError("RVA outside every section")

    def cstr(o: int) -> str:
        return data[o:data.index(b"\0", o)].decode("ascii", "replace")

    names: list[str] = []
    if num_dirs > 1:
        imp_rva, imp_size = struct.unpack_from("<II", data, dd + 8)
        if imp_rva and imp_size:
            o = off(imp_rva)
            while o + 20 <= len(data):
                _, _, _, name_rva, _ = struct.unpack_from("<IIIII", data, o)
                if not name_rva:
                    break
                names.append(cstr(off(name_rva)))
                o += 20
    if num_dirs > 13:
        delay_rva, delay_size = struct.unpack_from("<II", data, dd + 13 * 8)
        if delay_rva and delay_size:
            o = off(delay_rva)
            while o + 32 <= len(data):
                attrs, name_val = struct.unpack_from("<II", data, o)
                if not name_val:
                    break
                name_rva = name_val if (attrs & 1) else name_val - image_base
                if name_rva < 0:
                    raise ValueError("delay-load name VA before ImageBase")
                names.append(cstr(off(name_rva)))
                o += 32
    return names


def _package_lib_dirs(folder: Path) -> list[Path]:
    """The engine folder plus any existing in-package folders listed in BUILD.json ``lib_dirs``."""
    root = folder.resolve()
    dirs: list[Path] = [folder]
    seen: set[Path] = {root}
    try:
        raw = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return dirs
    entries = raw.get("lib_dirs") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return dirs
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            continue
        norm = entry.replace("\\", "/")
        p = PurePosixPath(norm)
        if p.is_absolute() or PureWindowsPath(entry).is_absolute() or PureWindowsPath(entry).drive or ".." in p.parts:
            continue
        cand = folder.joinpath(*p.parts)
        try:
            resolved = cand.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        if cand.is_dir() and resolved not in seen:
            seen.add(resolved)
            dirs.append(cand)
    return dirs


def missing_files(exe, system_dirs=None) -> list[str]:
    """DLL names the engine (and the DLLs in its folder and BUILD.json ``lib_dirs``) import that cannot be found: not in the
    engine's search folders, not a Windows virtual API-set, and not in a Windows folder on this PC. Sorted, without duplicates;
    [] when nothing is missing or the file cannot be read (this is advice for an error message, it never raises)."""
    try:
        exe = Path(exe)
        folder = exe.parent
        if not folder.is_dir():
            return []
        search_dirs = _package_lib_dirs(folder)
        here: set[str] = set()
        files: list[Path] = [exe]
        seen_files: set[Path] = {exe.resolve()}
        for d in search_dirs:
            try:
                entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                if d == folder:
                    return []
                continue
            for p in entries:
                try:
                    if not p.is_file():
                        continue
                    here.add(p.name.lower())
                    if p.suffix.lower() == ".dll":
                        rp = p.resolve()
                        if rp not in seen_files:
                            seen_files.add(rp)
                            files.append(p)
                except OSError:
                    continue
        if system_dirs is None:
            root = os.environ.get("SystemRoot") or r"C:\Windows"
            system_dirs = [Path(root) / "System32", Path(root)]
        system_names: set[str] = set()
        for d in system_dirs:
            try:
                with os.scandir(d) as it:
                    for entry in it:
                        try:
                            if entry.is_file():
                                system_names.add(entry.name.lower())
                        except OSError:
                            continue
            except OSError:
                continue
        missing: dict[str, str] = {}
        for f in files:
            try:
                names = pe_imports(f)
            except (ValueError, OSError, struct.error):
                continue
            for name in names:
                low = name.lower()
                if low in here or low in system_names or low.startswith(("api-ms-win-", "ext-ms-win-")):
                    continue                    # in the engine's folders, in Windows, or a virtual API-set name Windows resolves itself
                missing.setdefault(low, name)   # not found anywhere the loader looks (a missing driver DLL is named too)
        return sorted(missing.values(), key=str.lower)
    except (OSError, TypeError):
        return []


def missing_note(rc, exe) -> str:
    """The sentence for the start error, or "" when the exit status is not a missing-library one or nothing can be named."""
    if isinstance(rc, bool) or not isinstance(rc, int) or (rc & 0xFFFFFFFF) not in LOADER_FAILURE_CODES or not exe:
        return ""
    names = missing_files(exe)
    if not names:
        return ""
    return (f"\n  The engine is missing a file it needs ({', '.join(names)}). Reinstall the engine in Settings > Engine, "
            f"or send us the log.")
