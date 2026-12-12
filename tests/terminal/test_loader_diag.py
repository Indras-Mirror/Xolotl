"""A Windows engine that cannot load a DLL ends with 0xC0000135 and no message. The start error must name the missing file
(tester report 2026-10-17: cublas64_13.dll was not in the engine component and the app blamed memory)."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packaging"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_deps  # noqa: E402
from serve import loader_diag  # noqa: E402
from serve.server import start_exit_note  # noqa: E402
from test_engine_deps import make_pe  # noqa: E402


class MissingFiles(unittest.TestCase):
    def folder(self, d, *, with_cublas):
        d = Path(d)
        (d / "strata.exe").write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"]))
        (d / "strata_kq.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        if with_cublas:
            (d / "cublas64_13.dll").write_bytes(make_pe(["cublasLt64_13.dll", "KERNEL32.dll"]))
            (d / "cublasLt64_13.dll").write_bytes(make_pe(["KERNEL32.dll"]))
        return d / "strata.exe"

    def test_reader_matches_the_packaging_reader(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.folder(d, with_cublas=True)
            self.assertEqual(loader_diag.pe_imports(exe), binary_deps.pe_imports(exe))

    def test_names_the_missing_dll(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=False)
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), ["cublas64_13.dll"])

    def test_transitive_import_is_named(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=True)
            (exe.parent / "cublasLt64_13.dll").unlink()
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), ["cublasLt64_13.dll"])

    def test_complete_folder_names_nothing(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            exe = self.folder(d, with_cublas=True)
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            self.assertEqual(loader_diag.missing_files(exe, [Path(sysdir)]), [])

    def test_unreadable_file_never_raises(self):
        self.assertEqual(loader_diag.missing_files(Path("no-such-folder") / "strata.exe"), [])

    def test_start_note_only_for_the_loader_status(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.folder(d, with_cublas=False)
            note = start_exit_note(0xC0000135, exe)
            self.assertIn("0xC0000135", note)
            self.assertIn("cublas64_13.dll", note)
            self.assertIn("Reinstall the engine in Settings > Engine", note)
            self.assertNotIn("cublas64_13.dll", start_exit_note(1, exe))
            self.assertNotIn("missing a file", start_exit_note(0xC0000135, None))
            self.assertEqual(loader_diag.missing_note(True, exe), "")
            self.assertEqual(loader_diag.missing_note("0xC0000135", exe), "")

    def test_build_json_lib_dirs_are_searched_and_scanned(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            root = Path(d)
            (Path(sysdir) / "KERNEL32.dll").write_bytes(b"MZ")
            (root / "strata.exe").write_bytes(make_pe(["rocblas.dll", "KERNEL32.dll"]))
            (root / "rocm" / "bin").mkdir(parents=True)
            (root / "rocm" / "bin" / "rocblas.dll").write_bytes(make_pe(["hipblaslt.dll", "KERNEL32.dll"]))

            # Without BUILD.json lib_dirs, rocm/bin is not on the engine search path.
            self.assertEqual(loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]), ["rocblas.dll"])

            # With BUILD.json lib_dirs, rocblas.dll is found AND its missing transitive dependency is reported.
            (root / "BUILD.json").write_text(json.dumps({"lib_dirs": ["rocm/bin", "../outside", "/abs"]}), encoding="utf-8")
            self.assertEqual(loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]), ["hipblaslt.dll"])

            # Once hipblaslt.dll is also in rocm/bin, nothing is missing.
            (root / "rocm" / "bin" / "hipblaslt.dll").write_bytes(make_pe(["KERNEL32.dll"]))
            self.assertEqual(loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]), [])

            # Malformed BUILD.json shapes never raise and ignore non-list/escaping entries.
            (root / "BUILD.json").write_text(json.dumps({"lib_dirs": None}), encoding="utf-8")
            self.assertEqual(loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]), ["rocblas.dll"])
            (root / "BUILD.json").write_text("[]", encoding="utf-8")
            self.assertEqual(loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]), ["rocblas.dll"])

    def test_case_insensitive_dll_scan_system_lookup_and_dedup(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysdir:
            root = Path(d)
            # Lowercase file on disk vs uppercase PE import should still count as present on POSIX.
            (Path(sysdir) / "kernel32.dll").write_bytes(b"MZ")
            (root / "strata.exe").write_bytes(make_pe(["CUBLAS64_13.DLL", "VCRUNTIME140.dll", "KERNEL32.DLL"]))
            # Uppercase .DLL extension beside the engine must still be scanned for transitive imports.
            (root / "CUBLAS64_13.DLL").write_bytes(make_pe(["cublasLt64_13.dll", "vcruntime140.dll", "KERNEL32.dll"]))
            self.assertEqual(
                loader_diag.missing_files(root / "strata.exe", [Path(sysdir)]),
                ["cublasLt64_13.dll", "VCRUNTIME140.dll"],
            )

    def test_pe_reader_edge_cases_match_packaging_reader(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            compact = root / "compact.exe"
            compact.write_bytes(make_pe(["cublas64_13.dll", "KERNEL32.dll"], num_data_dirs=12, opt_dir_slots=12))
            self.assertEqual(loader_diag.pe_imports(compact), ["cublas64_13.dll", "KERNEL32.dll"])
            self.assertEqual(loader_diag.pe_imports(compact), binary_deps.pe_imports(compact))

            capped = root / "capped.exe"
            capped.write_bytes(make_pe(["cublas64_13.dll"], delay=["ignored.dll"], num_data_dirs=2, opt_dir_slots=16))
            self.assertEqual(loader_diag.pe_imports(capped), ["cublas64_13.dll"])
            self.assertEqual(loader_diag.pe_imports(capped), binary_deps.pe_imports(capped))

            va_delay = root / "old32.exe"
            va_delay.write_bytes(make_pe(["KERNEL32.dll"], delay=["cublas64_13.dll"], pe32=True, delay_va=True, image_base=0x00400000))
            self.assertEqual(loader_diag.pe_imports(va_delay), ["KERNEL32.dll", "cublas64_13.dll"])
            self.assertEqual(loader_diag.pe_imports(va_delay), binary_deps.pe_imports(va_delay))

            bad_magic = root / "bad_magic.exe"
            bad_magic.write_bytes(make_pe(["KERNEL32.dll"], magic=0x9999))
            with self.assertRaises(ValueError):
                loader_diag.pe_imports(bad_magic)

            bss = bytearray(make_pe(["KERNEL32.dll"], vsize_override=0x2000))
            struct.pack_into("<I", bss, 0x40 + 24 + 112 + 8, 0x1000 + 0x1000)
            p_bss = root / "bss.exe"
            p_bss.write_bytes(bytes(bss))
            with self.assertRaises(ValueError):
                loader_diag.pe_imports(p_bss)


if __name__ == "__main__":
    unittest.main()
