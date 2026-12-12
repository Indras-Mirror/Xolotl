"""An engine package must carry every library its binaries import, except the OS's and the GPU driver's.

Tester report 2026-10-17: a clean Windows 11 PC failed with 0xC0000135 because strata.exe imports cublas64_13.dll and the package
did not hold it (the build PC had the CUDA Toolkit on PATH, which hid the problem). These tests build tiny real PE files, so they
run anywhere and need no GPU or toolkit."""

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import binary_deps  # noqa: E402
import package_engine  # noqa: E402


def make_pe(
    imports,
    delay=(),
    *,
    pe32: bool = False,
    num_data_dirs: int = 16,
    opt_dir_slots: int = 16,
    delay_va: bool = False,
    image_base: int | None = None,
    magic: int | None = None,
    vsize_override: int | None = None,
):
    """A minimal PE32/PE32+ file with a .idata section that imports the named DLLs (and delay-loads `delay`)."""
    va, raw = 0x1000, 0x400
    body = bytearray()
    descriptors = (len(imports) + 1) * 20
    delays = (len(delay) + 1) * 32
    names_at = descriptors + delays
    if image_base is None:
        image_base = 0x00400000 if pe32 else 0x140000000
    name_rvas = []
    blob = bytearray()
    for n in list(imports) + list(delay):
        name_rvas.append(va + names_at + len(blob))
        blob += n.encode("ascii") + b"\0"
    for i, _ in enumerate(imports):
        body += struct.pack("<IIIII", 0, 0, 0, name_rvas[i], 0)
    body += b"\0" * 20
    for j, _ in enumerate(delay):
        attrs = 0 if delay_va else 1
        name_ref = (image_base + name_rvas[len(imports) + j]) if delay_va else name_rvas[len(imports) + j]
        body += struct.pack("<II", attrs, name_ref) + b"\0" * 24
    body += b"\0" * 32
    body += blob
    size = len(body)
    dd_rel = 96 if pe32 else 112
    opt_size = dd_rel + opt_dir_slots * 8
    dos = bytearray(0x40)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    machine = 0x014C if pe32 else 0x8664
    coff = b"PE\0\0" + struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x22)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, (0x10B if pe32 else 0x20B) if magic is None else magic)
    if pe32:
        struct.pack_into("<I", opt, 28, image_base)
    else:
        struct.pack_into("<Q", opt, 24, image_base)
    struct.pack_into("<I", opt, dd_rel - 4, num_data_dirs)
    if opt_dir_slots > 1:
        struct.pack_into("<II", opt, dd_rel + 8, va if imports else 0, descriptors if imports else 0)
    if opt_dir_slots > 13:
        struct.pack_into("<II", opt, dd_rel + 13 * 8, va + descriptors if delay else 0, delays if delay else 0)
    vsize = size if vsize_override is None else vsize_override
    section = b".idata\0\0" + struct.pack("<IIIIIIHHI", vsize, va, size, raw, 0, 0, 0, 0, 0x40000040)
    head = bytes(dos) + coff + bytes(opt) + section
    return head + b"\0" * (raw - len(head)) + bytes(body)


class Imports(unittest.TestCase):
    def test_pe_reader_lists_load_time_and_delay_load_imports(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.exe"
            p.write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll"], delay=["cudart64_13.dll"]))
            self.assertEqual(binary_deps.pe_imports(p), ["cublas64_13.dll", "KERNEL32.dll", "cudart64_13.dll"])

    def test_pe_reader_respects_compact_data_directory_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            compact = Path(d) / "compact.exe"
            # 12 data-directory slots: offset dd + 13*8 lands directly inside the .idata section header.
            compact.write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll"], num_data_dirs=12, opt_dir_slots=12))
            self.assertEqual(binary_deps.pe_imports(compact), ["cublas64_13.dll", "KERNEL32.dll"])

            # NumberOfRvaAndSizes=2 must ignore bytes past index 1 even when opt_size reserves 16 slots.
            capped = Path(d) / "capped.exe"
            capped.write_bytes(make_pe(["cublas64_13.dll"], delay=["ignored.dll"], num_data_dirs=2, opt_dir_slots=16))
            self.assertEqual(binary_deps.pe_imports(capped), ["cublas64_13.dll"])

    def test_pe_reader_handles_va_delay_load_imports(self):
        with tempfile.TemporaryDirectory() as d:
            p32 = Path(d) / "old32.exe"
            p32.write_bytes(make_pe(["KERNEL32.dll"], delay=["cublas64_13.dll"], pe32=True, delay_va=True, image_base=0x00400000))
            self.assertEqual(binary_deps.pe_imports(p32), ["KERNEL32.dll", "cublas64_13.dll"])
            p64 = Path(d) / "old64.exe"
            p64.write_bytes(make_pe(["KERNEL32.dll"], delay=["cudart64_13.dll"], pe32=False, delay_va=True, image_base=0x00400000))
            self.assertEqual(binary_deps.pe_imports(p64), ["KERNEL32.dll", "cudart64_13.dll"])

    def test_pe_reader_rejects_bad_magic_and_unbacked_bss_rva(self):
        with tempfile.TemporaryDirectory() as d:
            bad_magic = Path(d) / "bad_magic.exe"
            bad_magic.write_bytes(make_pe(["KERNEL32.dll"], magic=0x9999))
            with self.assertRaises(ValueError):
                binary_deps.pe_imports(bad_magic)

            bss = bytearray(make_pe(["KERNEL32.dll"], vsize_override=0x2000))
            # Point the import directory RVA into the zero-filled tail past SizeOfRawData.
            struct.pack_into("<I", bss, 0x40 + 24 + 112 + 8, 0x1000 + 0x1000)
            p_bss = Path(d) / "bss.exe"
            p_bss.write_bytes(bytes(bss))
            with self.assertRaises(ValueError):
                binary_deps.pe_imports(p_bss)

    @unittest.skipUnless(sys.platform.startswith("linux"), "needs a real ELF")
    def test_elf_reader_on_a_system_binary(self):
        names = binary_deps.elf_needed(Path("/bin/ls") if Path("/bin/ls").exists() else Path(sys.executable))
        self.assertTrue(any(n.startswith("libc.so") for n in names), names)


class Rule(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.pkg = Path(self.dir.name) / "pkg"
        self.pkg.mkdir()

    def test_a_missing_cuda_dll_is_reported_and_the_driver_and_os_are_not(self):
        (self.pkg / "strata.exe").write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll", "ADVAPI32.dll", "nvcuda.dll", "api-ms-win-crt-heap-l1-1-0.dll"]))
        self.assertEqual(binary_deps.uncovered(self.pkg), [("strata.exe", "cublas64_13.dll")])

    def test_the_visual_cpp_runtime_is_not_an_os_library(self):
        (self.pkg / "strata.exe").write_bytes(make_pe(["VCRUNTIME140.dll", "MSVCP140.dll"]))
        self.assertEqual({n for _, n in binary_deps.uncovered(self.pkg)}, {"VCRUNTIME140.dll", "MSVCP140.dll"})

    def test_bundled_libraries_count_and_their_own_imports_are_checked(self):
        (self.pkg / "strata.exe").write_bytes(make_pe(["cublas64_13.dll"]))
        (self.pkg / "cublas64_13.dll").write_bytes(make_pe(["cublasLt64_13.dll", "KERNEL32.dll"]))
        self.assertEqual(binary_deps.uncovered(self.pkg), [("cublas64_13.dll", "cublasLt64_13.dll")])
        (self.pkg / "CUBLASLT64_13.DLL").write_bytes(make_pe(["KERNEL32.dll"]))
        self.assertEqual(binary_deps.uncovered(self.pkg), [])


@unittest.skipUnless(os.name == "nt", "the packager only copies DLLs for Windows targets")
class Packager(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.src = self.root / "src"
        self.src.mkdir()
        (self.src / "strata.exe").write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll"]))
        self.toolkit = self.root / "toolkit"
        self.toolkit.mkdir()
        (self.toolkit / "cublas64_13.dll").write_bytes(make_pe(["cublasLt64_13.dll", "KERNEL32.dll"]))
        (self.toolkit / "cublasLt64_13.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        self.out = self.root / "out"
        self.out.mkdir()

    def build(self, search):
        return package_engine.build(self.src, "cuda", "0.1.45.1", "windows-x86_64", self.out, archs=("sm_86",), build_id="t", search=search)

    def test_it_bundles_the_imported_dlls_and_what_they_import(self):
        folder = self.build([self.toolkit])
        self.assertTrue((folder / "cublas64_13.dll").is_file() and (folder / "cublasLt64_13.dll").is_file())
        self.assertEqual(binary_deps.uncovered(folder), [])
        self.assertEqual(package_engine.main(["--verify", str(folder)]), 0)

    def test_it_refuses_when_a_dll_cannot_be_found(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(SystemExit) as raised:
            self.build([empty])
        self.assertIn("cublas64_13.dll", str(raised.exception))
        self.assertFalse(any(self.out.iterdir()) and any(p.name.startswith("0.1.45.1") for p in self.out.iterdir()))




class SubfolderDlls(unittest.TestCase):
    """A DLL only in a sub-folder is found only when BUILD.json lists the folder (Control puts those on PATH)."""

    def make(self, d, lib_dirs):
        import json
        d = Path(d)
        (d / "strata.exe").write_bytes(make_pe(["rocblas.dll", "KERNEL32.dll"]))
        (d / "rocm" / "bin").mkdir(parents=True)
        (d / "rocm" / "bin" / "rocblas.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        (d / "BUILD.json").write_text(json.dumps({"lib_dirs": lib_dirs}))

    def test_subfolder_dll_not_on_the_path_is_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            self.make(d, [])
            self.assertEqual(binary_deps.uncovered(Path(d)), [("strata.exe", "rocblas.dll")])

    def test_subfolder_dll_listed_in_lib_dirs_passes(self):
        with tempfile.TemporaryDirectory() as d:
            self.make(d, ["rocm/bin"])
            self.assertEqual(binary_deps.uncovered(Path(d)), [])

    def test_invalid_or_escaping_lib_dirs_in_build_json_are_ignored(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            self.make(d, ["/rocm/bin", "../outside", "C:\\rocm\\bin"])
            self.assertEqual(binary_deps.uncovered(Path(d)), [("strata.exe", "rocblas.dll")])
            (Path(d) / "BUILD.json").write_text(json.dumps({"lib_dirs": None}), encoding="utf-8")
            self.assertEqual(binary_deps.uncovered(Path(d)), [("strata.exe", "rocblas.dll")])
            (Path(d) / "BUILD.json").write_text("[]", encoding="utf-8")
            self.assertEqual(binary_deps.uncovered(Path(d)), [("strata.exe", "rocblas.dll")])


if __name__ == "__main__":
    unittest.main()
