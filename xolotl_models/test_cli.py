"""Tests for the `xolotl` CLI: setup walkthrough (scripted input, fake catalog/hw/fetch/build), list/get/build/run/
status/stop/update/wrap.  Nothing downloads model weights, builds anything or touches a GPU."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from xolotl_models import catalog, cli, engines, fetch


def _card(index: int, name: str, total: float, free: float | None = None, cap: str = "8.9") -> dict:
    return {"index": index, "name": name, "vram_total_gb": total,
            "vram_free_gb": total if free is None else free, "compute_cap": cap, "pci_bus": f"00000000:0{index}:00.0"}


def _disk(free: float = 900.0, nvme: bool = True) -> dict:
    return {"path": "/tmp/models", "free_gb": free, "total_gb": 1000.0, "is_nvme": nvme}


def make_hw(gpus, ram_total: float = 110.0, ram_free: float | None = None, disk: dict | None = None) -> dict:
    return {"os": "linux", "cpu": {"name": "AMD Ryzen 7 5700X", "cores": 16, "avx2": True, "avx512": False},
            "ram_total_gb": ram_total, "ram_free_gb": ram_total - 5.0 if ram_free is None else ram_free,
            "gpus": gpus, "cuda_driver": "595.91", "disk": disk if disk is not None else _disk()}


HW_4090 = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)])
HW_3060 = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0)], ram_total=64.0)
HW_BOTH = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0), _card(1, "NVIDIA GeForce RTX 4090", 24.0)])


def ok_toolchain() -> dict:
    return {
        "os": "linux", "ok": True, "missing": [], "warnings": [],
        "cmake": {"ok": True, "path": "/usr/bin/cmake", "version": "3.28.3", "min": "3.24"},
        "ninja": {"ok": True, "path": "/usr/bin/ninja", "version": "1.11.1"},
        "nvcc": {"ok": True, "path": "/usr/local/cuda/bin/nvcc", "version": "12.8", "min": "12.0"},
        "compiler": {"ok": True, "name": "g++", "path": "/usr/bin/g++", "version": "13.2.0"},
        "git": {"ok": True, "path": "/usr/bin/git", "version": "2.43.0"},
        "gpus": [], "archs": [86, 89],
    }


def missing_toolchain() -> dict:
    tc = ok_toolchain()
    tc["ok"] = False
    tc["nvcc"] = {"ok": False, "path": None, "version": None, "min": "12.0"}
    tc["missing"] = [{"name": "nvcc", "why": "nvcc (the NVIDIA CUDA Toolkit) was not found",
                      "hint": "Install the NVIDIA CUDA Toolkit 12.x (>= 12.0) and put nvcc on PATH"}]
    return tc


class FakeFetch:
    def __init__(self):
        self.plans: list[tuple] = []
        self.fetched: list[fetch.Plan] = []

    def plan(self, repo, wanted, dest, revision="main"):
        self.plans.append((repo, list(wanted), str(dest)))
        pl = fetch.Plan(repo=repo, revision=revision, commit="c0ffee", dest=Path(dest))
        for f in wanted:
            pl.downloads.append(fetch.Download(path=f, url="https://example.invalid/" + f, size=1024, sha256=None))
        return pl

    def fetch(self, pl, workers=4, conns_per_file=1, progress=None, keep_parts=False):
        self.fetched.append(pl)
        for d in pl.downloads:
            if progress:
                progress({"event": "bytes", "path": d.path, "done": 512, "total": 1024})
                progress({"event": "done", "path": d.path, "done": 1024, "total": 1024})


class CliBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin"
        self.lfm3_launcher = self.bin_dir / ("xol-lfm3.cmd" if os.name == "nt" else "xol-lfm3")
        self.lfm3_command = 'xolotl.cmd run lfm3 %*' if os.name == "nt" else 'exec xolotl run lfm3 "$@"'
        env = {
            "HOME": str(self.root / "home"),
            "XDG_CONFIG_HOME": str(self.root / "home" / ".config"),
            "XDG_DATA_HOME": str(self.root / "home" / ".local" / "share"),
            "XOLOTL_HUB": "0",                                         # never ask Hugging Face
            "XOLOTL_NO_SCAN": "1",                                     # never look at the real machine's drives
            "OPENCODE_CONFIG": str(self.root / "home" / ".config" / "opencode" / "opencode.json"),
            "XOLOTL_STATE_DIR": str(self.root / "state"),
            "XOLOTL_MODELS_DIR": str(self.root / "models"),
            "XOLOTL_BIN_DIR": str(self.bin_dir),
            "XOLOTL_SYSTEMD_DIR": str(self.root / "systemd"),
            "PATH": str(self.bin_dir) + os.pathsep + os.environ.get("PATH", ""),
        }
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.hw = HW_BOTH
        self.disk = _disk()
        self.toolchain = ok_toolchain()
        self.fake_fetch = FakeFetch()
        self.builds: list[str] = []
        self.build_archs: list[tuple[str, object]] = []
        self.located = None

    def fake_build(self, engine_id, archs=None, src_dir=None, build_dir=None, os_name=None, jobs=6,
                   progress=None, **kw):
        self.builds.append(engine_id)
        self.build_archs.append((engine_id, archs))
        bdir = Path(build_dir) if build_dir else engines.default_build_dir(engine_id, os_name or "linux")
        bdir.mkdir(parents=True, exist_ok=True)
        binary = bdir / (engines.ENGINES[engine_id].binaries[0] + (".exe" if os_name == "windows" else ""))
        binary.write_bytes(b"fake-binary")
        if progress:
            progress(f"built {binary}")
        return binary

    def run_cli(self, argv, inp=None, hw_data=None, disk=None, toolchain=None, fake_fetch=None, located=None):
        out = io.StringIO()
        hw_d = copy.deepcopy(hw_data if hw_data is not None else self.hw)
        dk = disk if disk is not None else self.disk
        ff = fake_fetch if fake_fetch is not None else self.fake_fetch
        tc = toolchain if toolchain is not None else self.toolchain
        loc = located if located is not None else self.located
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(cli.hw, "probe", return_value=hw_d))
            st.enter_context(mock.patch.object(cli.hw, "disk_for", return_value=dk))
            st.enter_context(mock.patch.object(cli.fetch, "plan", side_effect=ff.plan))
            st.enter_context(mock.patch.object(cli.fetch, "fetch", side_effect=ff.fetch))
            st.enter_context(mock.patch.object(cli.engines, "check_toolchain", return_value=tc))
            st.enter_context(mock.patch.object(cli.engines, "locate", return_value=loc))
            st.enter_context(mock.patch.object(cli.engines, "build", side_effect=self.fake_build))
            rc = cli.main(argv, inp=inp, out=out)
        return rc, out.getvalue()

    def state(self) -> dict:
        p = Path(os.environ["XOLOTL_STATE_DIR"]) / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


class TestHelp(CliBase):
    def test_help_exits_zero_without_probing(self):
        buf = io.StringIO()
        with mock.patch.object(cli.hw, "probe", side_effect=AssertionError("probe must not run for --help")):
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    cli.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("setup", buf.getvalue())

    def test_unknown_command_rejected(self):
        with self.assertRaises(SystemExit) as cm:
            cli.main(["bogus"], out=io.StringIO())
        self.assertNotEqual(cm.exception.code, 0)


class TestSetup(CliBase):
    def test_reuse_nested_model_from_the_catalog_root(self):
        cat = catalog.load()
        variant = catalog.default_variant(catalog.model_by_id("deepseek-1017", cat))
        variant["size_gb"] = 0.001  # use a 1 MB stand-in for the v4 GGUF
        root = self.root / "snapshot"
        for name in variant["files"]:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        main = root / variant["model_file"]
        main.write_bytes(b"x" * 1_000_000)
        # A matching basename outside v4/ cannot be opened with the catalog path.
        loose = self.root / "other" / "flat"
        loose.mkdir(parents=True)
        (loose / main.name).write_bytes(main.read_bytes())
        with mock.patch.dict(os.environ, XOLOTL_NO_SCAN=""), \
                mock.patch.object(cli, "_catalog", return_value=cat), \
                mock.patch.object(cli.scan, "_roots", return_value=[(loose, 1), (root, 2)]):
            rc, out = self.run_cli(["setup", "--model", "deepseek-1017", "--yes", "--skip-build",
                                    "--no-vision-dspark"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.state()["models"]["deepseek-1017"]["files_dir"], str(root))
        self.assertEqual(self.fake_fetch.plans, [])

    def test_nested_model_directory_aliases(self):
        cat = {"models": [{"id": "m", "variants": [{"id": "v", "model_file": "v4/model.gguf"}]}]}
        # The scan returns a resolved path, but a temporary folder can have a short Windows name (RUNNER~1).
        base = self.root.resolve()
        root, linked, shortcut = base / "snapshot", base / "linked", base / "shortcut"
        (root / "v4").mkdir(parents=True)
        (root / "v4/model.gguf").touch()
        linked.mkdir()
        try:
            (linked / "v4").symlink_to(root / "v4", target_is_directory=True)
            (linked / "model.gguf").symlink_to(root / "v4/model.gguf")
            shortcut.symlink_to(root / "v4", target_is_directory=True)
        except (NotImplementedError, OSError) as e:
            self.skipTest(f"symlinks unavailable: {e}")

        for expected, roots in [(linked, [(linked, 1)]), (root, [(shortcut, 0), (root, 1)])]:
            with self.subTest(expected=expected):
                hits = cli.scan.find_existing(cat, roots=roots)
                self.assertEqual([h["dir"] for h in hits], [str(expected)])

    def test_disk_check_combines_repos_before_downloading(self):
        # FakeFetch gives each file 1 KiB. Each repo fits alone, but both write to the same drive.
        groups = {("org/model", ""): ["model.bin"], ("org/draft", "draft"): ["draft.bin"]}
        with mock.patch.object(cli, "_wanted_groups", return_value=groups), \
                mock.patch.object(fetch, "_disk_free", return_value=fetch.DISK_HEADROOM + 1024):
            for argv in (["setup", "--model", "lfm3", "--yes", "--skip-build"],
                         ["get", "lfm3", "--dry-run"], ["get", "lfm3"]):
                with self.subTest(argv=argv):
                    rc, out = self.run_cli(argv)
                    self.assertEqual(rc, 1, out)
                    self.assertIn("not enough disk space", out)
                    self.assertEqual(self.fake_fetch.fetched, [])
                    self.assertEqual(self.state(), {})

    def test_non_interactive_defaults(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--models-dir", str(self.root / "models"),
                                "--skip-build", "--no-download"])
        self.assertEqual(rc, 0, out)
        self.assertIn("Done. Start it with: xol-lfm3", out)
        self.assertIn("OpenAI base URL:    http://127.0.0.1:8132/v1", out)
        self.assertIn("Anthropic base URL: http://127.0.0.1:8132", out)
        self.assertIn("Build skipped (--skip-build).", out)
        self.assertTrue(self.lfm3_launcher.is_file())
        self.assertIn(self.lfm3_command, self.lfm3_launcher.read_text())
        self.assertIn("xolotl-launcher", self.lfm3_launcher.read_text())
        st = self.state()
        e = st["models"]["lfm3"]
        self.assertEqual(e["variant"], "xq-6.0")
        self.assertEqual(e["extras_off"], [])
        self.assertEqual(e["extras_on"], [])
        self.assertTrue(e["installed"])
        self.assertFalse(e["downloaded"])
        self.assertFalse(e["built"])
        self.assertEqual(e["files_dir"], str(self.root / "models" / "lfm3"))
        self.assertEqual(self.fake_fetch.plans, [])
        self.assertEqual(self.fake_fetch.fetched, [])
        self.assertEqual(self.builds, [])

    def test_yes_keeps_explicit_variant_when_only_a_different_copy_exists(self):
        other = "LFM3-Omni-2B-XQ-6.0-Uncensored.gguf"
        (self.root / other).touch()
        hit = {"model": "lfm3", "variant": "xq-6.0", "size_gb": 1.4,
               "path": str(self.root / other), "dir": str(self.root)}
        with mock.patch.dict(os.environ, XOLOTL_NO_SCAN=""), \
                mock.patch.object(cli.scan, "find_existing", return_value=[hit]):
            rc, out = self.run_cli(["setup", "--model", "lfm3", "--variant", "xq-5.0", "--yes", "--skip-build"])
        self.assertEqual(rc, 0, out)
        entry = self.state()["models"]["lfm3"]
        self.assertEqual(entry["variant"], "xq-5.0")
        self.assertEqual(entry["files_dir"], str(self.root / "models" / "lfm3"))
        self.assertIn("LFM3-Omni-2B-XQ-5.0-Uncensored.gguf", [f for _, files, _ in self.fake_fetch.plans for f in files])

    def test_interactive_walkthrough_toggle_extra_download_and_build(self):
        rows = catalog.models_for(HW_3060)
        model_idx = next(i for i, r in enumerate(rows, 1) if r["id"] == "lfm3")
        # model number, variant 2 (xq-5.0), toggle extra 1 off, accept checklist, accept folder, confirm
        script = io.StringIO(f"{model_idx}\n2\n1\n\n\n\n")
        rc, out = self.run_cli(["setup"], inp=script, hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        self.assertIn("Welcome to Xolotl", out)
        self.assertIn("GPU 0: NVIDIA GeForce RTX 3060 - 12.0 GB", out)
        self.assertIn("[recommended]", out)
        self.assertIn("Variants of LFM3-Omni-2B XQ:", out)
        self.assertIn("All extras are on by default - untick any you don't want", out)
        self.assertIn("[x] vision + speech", out)
        self.assertIn("[ ] vision + speech", out)
        self.assertIn("Plan", out)
        self.assertIn("will build with CMake + CUDA", out)
        self.assertIn("Downloaded into", out)
        self.assertIn("Built:", out)
        st = self.state()["models"]["lfm3"]
        self.assertEqual(st["variant"], "xq-5.0")
        self.assertEqual(st["extras_off"], ["vision-mmproj"])
        self.assertTrue(st["downloaded"])
        self.assertTrue(st["built"])
        self.assertEqual(self.builds, ["lfm3"])
        self.assertEqual(len(self.fake_fetch.fetched), 1)
        # only the selected variant file was requested (the unticked extra's mmproj is not)
        planned = [f for _, files, _ in self.fake_fetch.plans for f in files]
        self.assertEqual(planned, ["LFM3-Omni-2B-XQ-5.0-Uncensored.gguf"])
        self.assertTrue(self.lfm3_launcher.is_file())

    def test_extras_ticked_by_default_downloaded(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--models-dir", str(self.root / "models"),
                                "--skip-build"])
        self.assertEqual(rc, 0, out)
        planned = [f for _, files, _ in self.fake_fetch.plans for f in files]
        self.assertIn("mmproj-LFM3-Omni-2B-Q8_0.gguf", planned)
        self.assertEqual(self.fake_fetch.fetched[0].dest, self.root / "models" / "lfm3")

    def test_no_extra_flag(self):
        rc, out = self.run_cli(["setup", "--model", "qwen3.8-27b", "--yes", "--skip-build", "--no-download",
                                "--no-vision-mmproj", "--no-mtp"])
        self.assertEqual(rc, 0, out)
        st = self.state()["models"]["qwen3.8-27b"]
        self.assertEqual(st["extras_off"], ["mtp", "vision-mmproj"])
        # dry check: tunables agree with the state (extras_off passed through)
        self.assertTrue(any("off:" in line for line in out.splitlines()))
        # list now marks it installed
        rc2, out2 = self.run_cli(["list"])
        self.assertEqual(rc2, 0)
        line = next(l for l in out2.splitlines() if l.startswith("qwen3.8-27b"))
        self.assertIn("yes", line)

    def test_toolchain_missing_stops_before_download(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--models-dir", str(self.root / "models")],
                               toolchain=missing_toolchain())
        self.assertEqual(rc, 1)
        self.assertIn("nvcc", out)
        self.assertIn("Install the NVIDIA CUDA Toolkit", out)
        self.assertIn("Stop:", out)
        self.assertEqual(self.fake_fetch.fetched, [])
        self.assertEqual(self.builds, [])
        self.assertFalse(self.lfm3_launcher.exists())
        self.assertEqual(self.state(), {})

    def test_unsupported_engine_stops(self):
        rc, out = self.run_cli(["setup", "--model", "hy4", "--yes", "--no-download"])
        self.assertEqual(rc, 1)
        self.assertIn("unsupported", out)
        self.assertEqual(self.builds, [])

    def test_non_nvme_warning(self):
        rc, out = self.run_cli(["setup", "--model", "qwen4", "--yes", "--skip-build", "--no-download"],
                               hw_data=HW_4090, disk=_disk(free=900.0, nvme=False))
        self.assertEqual(rc, 0, out)
        self.assertIn("not on an NVMe SSD", out)

    def test_foreign_launcher_refused_then_force(self):
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        foreign = self.lfm3_launcher
        foreign.write_text("#!/bin/sh\necho custom\n")
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download"])
        self.assertEqual(rc, 1)
        self.assertIn("not written by xolotl", out)
        self.assertEqual(foreign.read_text(), "#!/bin/sh\necho custom\n")
        self.assertEqual(self.state(), {})
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download", "--force"])
        self.assertEqual(rc, 0, out)
        self.assertIn("xolotl-launcher", foreign.read_text())

    def test_path_hint_when_bin_dir_not_on_path(self):
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}):
            rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download"])
        self.assertEqual(rc, 0, out)
        self.assertIn("is not on your PATH", out)
        self.assertIn("SetEnvironmentVariable('Path'" if os.name == "nt" else "export PATH=", out)

    def test_windows_path_line_extends_the_user_path_without_setx(self):
        with mock.patch.object(cli, "_osn", return_value="windows"), mock.patch.dict(os.environ, {"PATH": "/usr/bin"}):
            line = cli._window_path_line(Path("/tools/it's here/bin"))
        folder = str(Path("/tools/it's here/bin")).replace("'", "''")
        self.assertIn(f"GetEnvironmentVariable('Path', 'User') + ';{folder}', 'User')", line)
        self.assertNotIn("setx", line)         # cuts the value at 1,024 characters
        self.assertNotIn("%PATH%", line)       # the system's folders too

    def test_port_override_saved(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download", "--port", "9999"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.state()["models"]["lfm3"]["overrides"], {"port": 9999})
        self.assertIn("http://127.0.0.1:9999/v1", out)

    def test_unknown_model_and_variant(self):
        rc, out = self.run_cli(["setup", "--model", "nope", "--yes"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown model id", out)
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--variant", "nope", "--yes"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown variant", out)


class TestList(CliBase):
    def test_markdown_table(self):
        rc, out = self.run_cli(["list", "--markdown"])
        self.assertEqual(rc, 0)
        lines = out.splitlines()
        self.assertEqual(lines[0], "| Model | ID | Engine | Download | Hardware | Status | About |")
        self.assertTrue(any("| `lfm3` | lfm3 | 0.9-1.8 GB |" in l for l in lines))
        self.assertTrue(any(l.startswith("| ") and l.count("|") == 8 for l in lines[2:]))

    def test_list_fit_marks(self):
        rc, out = self.run_cli(["list"], hw_data=HW_3060)
        self.assertEqual(rc, 0)
        self.assertIn("Hardware: NVIDIA GeForce RTX 3060 12 GB, 64.0 GB RAM", out)
        lf = next(l for l in out.splitlines() if l.startswith("lfm3"))
        self.assertIn("fits", lf)

    def with_hidden(self):
        """The catalogue with one more model that is marked hidden."""
        cat = catalog.load()
        cat["models"].append({**catalog.model_by_id("lfm3", cat), "id": "secret", "name": "Secret", "hidden": True})
        p = mock.patch.object(cli.catalog, "load", return_value=cat)
        p.start()
        self.addCleanup(p.stop)

    def test_list_hides_hidden_unless_all(self):
        self.with_hidden()
        rc, out = self.run_cli(["list"], hw_data=HW_4090)
        self.assertEqual(rc, 0)
        self.assertNotIn("secret", out)
        rc, out_all = self.run_cli(["list", "--all"], hw_data=HW_4090)
        self.assertEqual(rc, 0)
        self.assertIn("secret", out_all)
        rc, md = self.run_cli(["list", "--markdown"], hw_data=HW_4090)
        self.assertNotIn("secret", md)
        rc, md_all = self.run_cli(["list", "--markdown", "--all"], hw_data=HW_4090)
        self.assertIn("secret", md_all)

    def test_setup_menu_hides_hidden_but_explicit_id_works(self):
        self.with_hidden()
        rc, out = self.run_cli(["setup"], inp=io.StringIO(""), hw_data=HW_4090)
        self.assertNotIn("Secret (secret)", out)
        rc, out_all = self.run_cli(["setup", "--all"], inp=io.StringIO(""), hw_data=HW_4090)
        self.assertIn("Secret (secret)", out_all)
        rc, out = self.run_cli(["setup", "--model", "secret", "--yes", "--no-download", "--skip-build",
                                "--models-dir", str(self.root / "models")], hw_data=HW_4090)
        self.assertEqual(rc, 0, out)
        self.assertIn("xol-secret", out)


class TestGet(CliBase):
    def test_get_relative_models_dir_survives_a_change_of_directory(self):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        dest = Path.cwd() / "weights" / "lfm3"
        rc, out = self.run_cli(["get", "lfm3", "--models-dir", "weights"])
        self.assertEqual(rc, 0, out)

        os.chdir(self.root.parent)
        rc, out = self.run_cli(["run", "lfm3", "--dry-run"])
        self.assertEqual(rc, 0, out)
        args = json.loads(out[out.index("{"):])["args"]
        self.assertEqual(Path(args[args.index("--native") + 1]).parent, dest)

    def test_get_downloads_and_records_state(self):
        rc, out = self.run_cli(["get", "lfm3", "--models-dir", str(self.root / "models")])
        self.assertEqual(rc, 0, out)
        self.assertIn("downloaded lfm3", out)
        self.assertEqual(len(self.fake_fetch.fetched), 1)
        e = self.state()["models"]["lfm3"]
        self.assertEqual(e["variant"], "xq-6.0")
        self.assertTrue(e["downloaded"])
        self.assertEqual(e["files_dir"], str(self.root / "models" / "lfm3"))

    def test_get_dry_run_downloads_nothing(self):
        rc, out = self.run_cli(["get", "lfm3", "--models-dir", str(self.root / "models"), "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.fake_fetch.fetched, [])
        self.assertIn("file(s)", out)
        self.assertEqual(self.state(), {})

    def test_get_hidden_model_by_id_still_works(self):
        TestList.with_hidden(self)
        rc, out = self.run_cli(["get", "secret", "--models-dir", str(self.root / "models"), "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("file(s)", out)


class TestBuild(CliBase):
    def test_build_calls_engines_build(self):
        rc, out = self.run_cli(["build", "lfm3"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.builds, ["lfm3"])
        self.assertIn("built:", out)
        e = self.state()["models"]["lfm3"]
        self.assertTrue(e["built"])
        self.assertEqual(e["engine"], "lfm3")

    def test_build_dry_run_prints_steps(self):
        rc, out = self.run_cli(["build", "lfm3", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.builds, [])
        self.assertIn("cmake", out)
        self.assertIn("xolotl-lfm3", out)

    def test_build_honours_saved_card_override_for_ada(self):
        hw_mix = make_hw([
            _card(0, "NVIDIA GeForce RTX 4090", 24.0, cap="8.9"),
            _card(1, "NVIDIA GeForce RTX 5090", 32.0, cap="12.0"),
        ])
        cli.save_state({"version": 1, "models": {
            "nemochonk": {"id": "nemochonk", "engine": "ada", "overrides": {"card": 1}},
        }})
        rc, out = self.run_cli(["build", "nemochonk", "--dry-run"], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120", out)
        self.assertIn("-DPEER_ADA=ON", out)

        rc, out = self.run_cli(["build", "nemochonk"], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs, [("ada", "120")])

        rc, out = self.run_cli(["build", "nemochonk", "--archs", "89"], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs[-1], ("ada", "89"))

        rc, out = self.run_cli(["setup", "--model", "nemochonk", "--yes", "--no-download"], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs[-1], ("ada", "120"))


class TestRun(CliBase):
    def test_first_run_anchors_relative_models_dir_to_the_caller(self):
        rc, out = self.run_cli(["run", "lfm3", "--models-dir", "weights", "--dry-run"])
        self.assertEqual(rc, 0, out)
        args = json.loads(out[out.index("{"):])["args"]
        self.assertEqual(Path(args[args.index("--native") + 1]).parent, Path.cwd() / "weights" / "lfm3")

    def test_run_dry_run_prints_config_and_explain(self):
        rc, out = self.run_cli(["run", "lfm3", "--dry-run", "--models-dir", str(self.root / "models")],
                               hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        self.assertIn("context ", out)
        self.assertIn("KV ", out)
        cfg = json.loads(out[out.index("{"):])
        self.assertEqual(cfg["port"], 8132)
        self.assertIn("--native", cfg["args"])
        self.assertEqual(self.state(), {})  # dry-run writes no state

    def test_run_dry_run_honours_overrides(self):
        rc, out = self.run_cli(["run", "lfm3", "--dry-run", "--ctx", "65536", "--port", "9001",
                                "--no-vision-mmproj", "--models-dir", str(self.root / "models")],
                               hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        cfg = json.loads(out[out.index("{"):])
        self.assertEqual(cfg["port"], 9001)
        i = cfg["args"].index("--context")
        self.assertEqual(cfg["args"][i + 1], "65536")
        self.assertNotIn("--speech-mmproj", cfg["args"])
        self.assertIn("vision + speech off", out.splitlines()[0])

    def test_run_anchors_engine_dir_before_tuning_and_saving(self):
        engine_dir = Path.cwd() / "sdk" / "bin"
        with mock.patch.object(cli, "_exec_serve") as serve:
            rc, out = self.run_cli(["run", "lfm3", "--engine-dir", "sdk/bin"], hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        argv, _ = serve.call_args.args
        cfg = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
        self.assertEqual(Path(cfg["cwd"]), engine_dir.parent)
        self.assertEqual(Path(cfg["exe"]), engine_dir / "xolotl-lfm3")
        self.assertEqual(Path(cfg["vision"]["exe"]), engine_dir / "xolotl-lfm3-vision")
        args = cfg["args"]
        self.assertEqual(Path(args[args.index("--speech-exe") + 1]), engine_dir / "xolotl-lfm3-speech")
        self.assertEqual(Path(self.state()["models"]["lfm3"]["engine_dir"]), engine_dir)

    def test_run_accepts_a_literal_tilde_in_an_engine_folder_name(self):
        folder = "~" + self.root.name
        if os.path.expanduser(folder) != folder:
            self.skipTest("The platform resolves this name as a home directory")
        rc, out = self.run_cli(["run", "lfm3", "--engine-dir", folder, "--dry-run"], hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        cfg = json.loads(out[out.index("{"):])
        self.assertEqual(Path(cfg["exe"]).parent, Path.cwd() / folder)

    def test_missing_extras_still_fetch_other_groups_after_a_failure(self):
        extras = [{"repo": name, "files": [name]} for name in ("first", "second", "third")]
        plans = [self.fake_fetch.plan(name, [name], self.root) for name in ("first", "second")]
        with mock.patch.object(fetch, "plan", side_effect=[*plans, fetch.FetchError("offline")]), \
                mock.patch.object(fetch, "_disk_free", side_effect=[0, fetch.DISK_HEADROOM + 1024]), \
                mock.patch.object(fetch, "fetch", side_effect=self.fake_fetch.fetch):
            err = cli._fetch_missing({"repo": "base"}, {}, extras, self.root, io.StringIO())
        self.assertEqual([pl.repo for pl in self.fake_fetch.fetched], ["second"])
        self.assertIn("not enough disk space", err)
        self.assertIn("offline", err)

    def test_run_skips_an_unavailable_drafter_only_for_this_launch(self):
        model = catalog.model_by_id("deepseek-ada")
        dest = self.root / "models" / model["id"]
        drafter = next(e for e in model["extras"] if e["id"] == "drafter")
        paths = cli._wanted_groups(model, catalog.default_variant(model), cli._extras_for_download(model, [], []))
        for path in paths[model["repo"], ""]:
            if path not in drafter["files"]:
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                (dest / path).touch()

        with mock.patch.object(fetch, "_disk_free", return_value=0), mock.patch.object(cli, "_exec_serve"):
            rc, out = self.run_cli(["run", model["id"], "--port", "9002"])
        self.assertEqual(rc, 0, out)
        self.assertIn("could not fetch extras", out)
        self.assertEqual(self.fake_fetch.plans[0][1], drafter["files"])
        cfg = json.loads(cli._run_config_path(model["id"]).read_text())
        self.assertNotIn("XOLOTL_DRAFTER", cfg.get("env", {}))
        self.assertIn("--vision", cfg["args"])
        self.assertNotIn("drafter", self.state()["models"][model["id"]]["extras_off"])

    def test_run_ada_starts_the_engine_itself(self):
        calls = []
        files = self.root / "models" / "nemochonk"
        with mock.patch.object(cli, "_exec_serve", side_effect=lambda argv, env: calls.append((argv, env))), \
                mock.patch.object(cli, "_missing_groups", return_value={}):
            rc, out = self.run_cli(["run", "nemochonk", "--port", "9002", "--models-dir", str(self.root / "models")], hw_data=HW_BOTH)
        self.assertEqual(rc, 0, out)
        argv, _ = calls[0]
        self.assertEqual(Path(argv[0]).name, "xolotl-ada")
        self.assertEqual(argv[1:3], ["serve", str(files / "NemoChonk-Nano-95B-A7B-XQ-EXL3-3bpw.xolotl")])
        self.assertEqual(argv[-2:], ["--port", "9002"])
        self.assertNotIn("serve.server", argv)

    def test_run_persists_overrides_and_execs_server(self):
        calls = []

        def fake_exec(argv, env):
            calls.append((argv, env))

        with mock.patch.object(cli, "_exec_serve", side_effect=fake_exec):
            rc, out = self.run_cli(["run", "lfm3", "--ctx", "65536", "--port", "9001", "--no-vision-mmproj",
                                    "--models-dir", str(self.root / "models")], hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 1)
        argv, env = calls[0]
        self.assertIn("-m", argv)
        self.assertIn("serve.server", argv)
        self.assertEqual(argv[argv.index("--engine") + 1], "xolotl")
        cfg_path = Path(argv[argv.index("--config") + 1])
        self.assertEqual(argv[argv.index("--port") + 1], "9001")
        self.assertTrue(cfg_path.is_file())
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual(cfg["port"], 9001)
        self.assertIn(str(engines.default_src_dir()), env["PYTHONPATH"])
        pid_path = cli._pid_file("lfm3")
        self.assertEqual(pid_path.read_text().strip(), str(os.getpid()))
        st = self.state()["models"]["lfm3"]
        self.assertEqual(st["overrides"], {"ctx": 65536, "port": 9001})
        self.assertIn("vision-mmproj", st["extras_off"])
        # a later dry-run honours the saved overrides
        rc, out2 = self.run_cli(["run", "lfm3", "--dry-run"], hw_data=HW_3060)
        self.assertEqual(rc, 0, out2)
        cfg2 = json.loads(out2[out2.index("{"):])
        self.assertEqual(cfg2["port"], 9001)
        self.assertEqual(cfg2["args"][cfg2["args"].index("--context") + 1], "65536")

    def test_run_no_fit_reports_reason(self):
        low = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0, free=11.6)], ram_total=32.0)
        rc, out = self.run_cli(["run", "deepseek", "--dry-run"], hw_data=low)
        self.assertEqual(rc, 1)
        self.assertIn("cannot tune a run config for deepseek", out)
        self.assertIn("48 GB RAM", out)

    def test_run_unknown_model(self):
        rc, out = self.run_cli(["run", "nope", "--dry-run"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown model id", out)


class TestStatusStop(CliBase):
    def test_status_uses_the_port_run_selected_when_the_default_was_busy(self):
        with mock.patch.object(cli.tune, "_free_port", return_value=8133), \
                mock.patch.object(cli, "_exec_serve") as start:
            rc, out = self.run_cli(["run", "lfm3"], hw_data=HW_3060)
        self.assertEqual(rc, 0, out)
        argv = start.call_args.args[0]
        self.assertEqual(argv[argv.index("--port") + 1], "8133")
        rc, out = self.run_cli(["status"])
        self.assertEqual(rc, 0, out)
        self.assertIn("port 8133", out)
        self.assertIn("http://127.0.0.1:8133", out)

        # A stopped model keeps its preferred port for the next launch.
        with mock.patch.object(cli, "_pid_alive", return_value=False), \
                mock.patch.object(cli, "_port_open", return_value=False):
            rc, out = self.run_cli(["status"])
        self.assertEqual(rc, 0, out)
        self.assertIn("port 8132", out)
        self.assertIn("stopped", out)

    def test_status_falls_back_to_override_if_run_config_is_unreadable(self):
        cli.save_state({"models": {"lfm3": {"overrides": {"port": 9042}}}})
        cli._run_dir().mkdir(parents=True)
        cli._pid_file("lfm3").write_text(str(os.getpid()))
        for raw in ("{", "[]", '{"port": "bad"}', '{"port": 65536}'):
            cli._run_config_path("lfm3").write_text(raw)
            rc, out = self.run_cli(["status"])
            self.assertEqual(rc, 0, out)
            self.assertIn("http://127.0.0.1:9042", out)

    def test_run_and_wait_keeps_the_words_and_the_exit_code(self):
        seen = self.root / "argv.json"
        child = "import json, sys; json.dump(sys.argv[2:], open(sys.argv[1], 'w')); sys.exit(7)"
        words = ["--alias", "DeepSeek 1214 (Ada)", "", 'a "quoted" word', "C:\\my models\\"]
        rc = cli._run_and_wait([sys.executable, "-c", child, str(seen), *words], dict(os.environ))
        self.assertEqual(rc, 7)
        self.assertEqual(json.loads(seen.read_text()), words)

    def test_stop_ends_the_server_that_run_started(self):
        # what `run` does last: record its own pid, then _exec_serve
        run = ("import os, sys; from xolotl_models import cli; f = cli._pid_file('lfm3'); f.parent.mkdir(parents=True); "
               "f.write_text(str(os.getpid())); cli._exec_serve([sys.executable, '-c', *sys.argv[1:]], dict(os.environ))")
        server = "import os, sys, time; print(os.getpid(), file=open(sys.argv[1], 'w'), flush=True); time.sleep(30)"
        up = self.root / "server.pid"
        proc = subprocess.Popen([sys.executable, "-c", run, server, str(up), "serve.server"],
                                cwd=Path(cli.__file__).resolve().parents[1])
        try:
            deadline = time.monotonic() + 20
            while not (up.exists() and up.read_text().strip()) and time.monotonic() < deadline:
                time.sleep(0.05)
            server_pid = int(up.read_text())
            rc, out = self.run_cli(["stop", "lfm3"])
            self.assertEqual(rc, 0, out)
            self.assertIn("stopped", out)
            proc.wait(timeout=5)
            deadline = time.monotonic() + 5
            while cli._pid_alive(server_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(cli._pid_alive(server_pid))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_status_and_stop_real_process(self):
        # install state + launcher via setup
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download"])
        self.assertEqual(rc, 0, out)
        rc, out = self.run_cli(["status"])
        self.assertEqual(rc, 0)
        self.assertIn("lfm3", out)
        self.assertIn("stopped", out)

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "serve.server"])
        try:
            pid_path = cli._pid_file("lfm3")
            pid_path.parent.mkdir(parents=True, exist_ok=True)
            pid_path.write_text(f"{proc.pid}\n")
            rc, out = self.run_cli(["status"])
            self.assertIn("running", out)
            self.assertIn(str(proc.pid), out)
            rc, out = self.run_cli(["stop", "lfm3", "--timeout", "5"])
            self.assertEqual(rc, 0, out)
            self.assertIn("stopped", out)
            self.assertFalse(pid_path.exists())
            self.assertIsNotNone(proc.wait(timeout=5))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_stop_stale_pid(self):
        pid_path = cli._pid_file("lfm3")
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text("999999999\n")
        rc, out = self.run_cli(["stop", "lfm3"])
        self.assertEqual(rc, 0)
        self.assertIn("not running", out)
        self.assertFalse(pid_path.exists())

    def test_stop_refuses_non_server_process(self):
        # A script under an Xolotl checkout is not necessarily the model server.
        worker = self.root / "Xolotl" / "worker.py"
        worker.parent.mkdir()
        worker.write_text("import time; time.sleep(30)", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(worker)])
        try:
            pid_path = cli._pid_file("lfm3")
            pid_path.parent.mkdir(parents=True, exist_ok=True)
            pid_path.write_text(f"{proc.pid}\n")
            rc, out = self.run_cli(["stop", "lfm3"])
            self.assertEqual(rc, 1)
            self.assertIn("refusing", out)
            self.assertIsNone(proc.poll())  # still alive
        finally:
            proc.kill()
            proc.wait(timeout=5)


class TestUpdate(CliBase):
    def _git_fake(self, before: str, after: str, changed: list[str], record: list):
        def fake_git(src, argv):
            record.append(list(argv))
            if argv[:2] == ["rev-parse", "HEAD"]:
                n = sum(1 for a in record if a[:2] == ["rev-parse", "HEAD"])
                return subprocess.CompletedProcess(argv, 0, before + "\n" if n == 1 else after + "\n", "")
            if argv == ["pull", "--ff-only"]:
                return subprocess.CompletedProcess(argv, 0, "Updating...\n", "")
            if argv[:1] == ["diff"]:
                return subprocess.CompletedProcess(argv, 0, "".join(f + "\n" for f in changed), "")
            return subprocess.CompletedProcess(argv, 1, "", "unexpected")
        return fake_git

    def test_update_rebuilds_changed_engine(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download"])
        self.assertEqual(rc, 0, out)
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa1111", "bbbb2222", ["src/kernel.cu"], record)):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertIn("Rebuilt engine(s): lfm3", out)
        self.assertEqual(self.builds, ["lfm3"])
        self.assertTrue(self.state()["models"]["lfm3"]["built"])

    def test_update_up_to_date(self):
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa", "aaaa", [], record)):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertIn("Already up to date.", out)
        self.assertEqual(self.builds, [])

    def test_update_unrelated_change_no_rebuild(self):
        rc, out = self.run_cli(["setup", "--model", "lfm3", "--yes", "--skip-build", "--no-download"])
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa", "bbbb", ["docs/XOLOTL_INSTALL.md"], record)):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertIn("No engine rebuild needed.", out)
        self.assertEqual(self.builds, [])

    def test_update_ada_sources_only_rebuild_ada(self):
        cli.save_state({"version": 1, "models": {
            "lfm3": {"id": "lfm3", "engine": "lfm3"},
            "nemochonk": {"id": "nemochonk", "engine": "ada"},
        }})
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        changed = ["src/ada/src/platform/memory_available.cpp", "docs/xolotl/CHANGELOG.md"]
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa", "bbbb", changed, [])):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.builds, ["ada"])

    def test_update_shared_exl3_kernel_rebuilds_ada_and_the_others(self):
        cli.save_state({"version": 1, "models": {
            "nemochonk": {"id": "nemochonk", "engine": "ada"},
            "qwen3": {"id": "qwen3", "engine": "strata"},
        }})
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa", "bbbb", ["src/kernels/cuda/exl3_gemv.cu"], [])):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.builds, ["ada", "strata"])

    def test_update_without_ada_still_checks_shared_sources(self):
        cli.save_state({"version": 1, "models": {
            "lfm3": {"id": "lfm3", "engine": "lfm3"},
            "qwen3": {"id": "qwen3", "engine": "strata"},
        }})
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        changed = ["src/ada/CMakeLists.txt"]
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa", "bbbb", changed, [])):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertIn("No engine rebuild needed.", out)
        self.assertEqual(self.builds, [])

        changed.append("src/core/arch_defaults.cpp")
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("bbbb", "cccc", changed, [])):
            rc, out = self.run_cli(["update", "--src", str(src)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.builds, ["lfm3", "strata"])

    def test_update_rebuilds_ada_for_picked_main_card(self):
        hw_mix = make_hw([
            _card(0, "NVIDIA GeForce RTX 4070", 12.0, cap="8.9"),
            _card(1, "NVIDIA GeForce RTX 5090", 32.0, cap="12.0"),
        ])
        rc, out = self.run_cli(["setup", "--model", "nemochonk", "--yes", "--skip-build", "--no-download"], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa1111", "bbbb2222", ["src/ada/src/main.cpp"], record)):
            rc, out = self.run_cli(["update", "--src", str(src)], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs, [("ada", "120")])
        cfg = engines.plan_build("ada", self.build_archs[0][1], src, self.root / "b", os_name="linux")[0]
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120", cfg)
        self.assertIn("-DPEER_ADA=ON", cfg)

    def test_update_rebuilds_ada_using_saved_card_override(self):
        hw_mix = make_hw([
            _card(0, "NVIDIA GeForce RTX 4090", 24.0, cap="8.9"),
            _card(1, "NVIDIA GeForce RTX 5090", 32.0, cap="12.0"),
        ])
        cli.save_state({"version": 1, "models": {
            "nemochonk": {"id": "nemochonk", "engine": "ada", "variant": "xq-exl3-3.0", "overrides": {"card": 1}},
        }})
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa1111", "bbbb2222", ["src/ada/src/main.cpp"], record)):
            rc, out = self.run_cli(["update", "--src", str(src)], hw_data=hw_mix)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs, [("ada", "120")])

    def test_update_ada_falls_back_when_no_card_fits(self):
        cli.save_state({"version": 1, "models": {
            "nemochonk": {"id": "nemochonk", "engine": "ada", "variant": "xq-exl3-3.0"},
        }})
        src = self.root / "src"
        (src / ".git").mkdir(parents=True)
        record = []
        hw_ampere = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0, cap="8.6")], ram_total=64.0)
        with mock.patch.object(cli, "_git", side_effect=self._git_fake("aaaa1111", "bbbb2222", ["src/ada/src/main.cpp"], record)):
            rc, out = self.run_cli(["update", "--src", str(src)], hw_data=hw_ampere)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.build_archs, [("ada", None)])


class TestWrapCommand(CliBase):
    def test_wrap_writes_launcher(self):
        rc, out = self.run_cli(["wrap", "lfm3"])
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.lfm3_launcher.is_file())
        self.assertIn(self.lfm3_command, self.lfm3_launcher.read_text())
        self.assertIn(f"Wrote launcher: {self.lfm3_launcher}", out)

    def test_wrap_systemd_writes_unit_prints_commands(self):
        rc, out = self.run_cli(["wrap", "lfm3", "--systemd", "--os", "linux"])
        self.assertEqual(rc, 0, out)
        unit = Path(os.environ["XOLOTL_SYSTEMD_DIR"]) / "xolotl-lfm3.service"
        self.assertTrue(unit.is_file())
        text = unit.read_text()
        self.assertIn("ExecStart=xol-lfm3", text)
        self.assertIn("Restart=on-failure", text)
        self.assertIn("systemctl --user enable --now xolotl-lfm3.service", out)
        self.assertIn("not enabled", out)

    def test_wrap_systemd_refused_on_windows(self):
        rc, out = self.run_cli(["wrap", "lfm3", "--systemd", "--os", "windows"])
        self.assertEqual(rc, 1, out)
        self.assertIn("--systemd is Linux-only", out)
        self.assertFalse((Path(os.environ["XOLOTL_SYSTEMD_DIR"]) / "xolotl-lfm3.service").exists())

    def test_wrap_unknown_model(self):
        rc, out = self.run_cli(["wrap", "nope"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown model id", out)

    def test_wrap_foreign_refused(self):
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        foreign = self.lfm3_launcher
        foreign.write_text("echo mine\n")
        rc, out = self.run_cli(["wrap", "lfm3"], inp=io.StringIO("\n"))
        self.assertEqual(rc, 1)
        self.assertIn("not written by xolotl", out)
        self.assertEqual(foreign.read_text(), "echo mine\n")


if __name__ == "__main__":
    unittest.main()
