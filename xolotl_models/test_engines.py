"""Tests for xolotl_models.engines: build plans on Linux and Windows (mocked OS), toolchain probing with mocked
tools, binary location and the build runner.  Nothing here compiles anything or touches a GPU."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xolotl_models import engines

EXE = ".exe" if os.name == "nt" else ""
ALL_IDS = ["ds41", "strata", "dense", "inkling", "glimmer", "lfm3", "hy4", "ernie", "ada"]
PRIMARY = {
    "ds41": "ds41_generate", "strata": "strata", "dense": "xolotl-dense", "inkling": "xolotl-inkling",
    "glimmer": "xolotl-glimmer", "lfm3": "xolotl-lfm3", "hy4": "xolotl-hy4", "ernie": "ernie_generate",
    "ada": "xolotl-ada",
}


def _touch_exec(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"fake-binary")
    if os.name != "nt":
        p.chmod(0o755)
    return p


def _configure_step(steps):
    return next(s for s in steps if s[0] == "cmake" and "-G" in s)


def _build_step(steps):
    return next(s for s in steps if s[0] == "cmake" and "--build" in s)


class TestEngineIds(unittest.TestCase):
    def test_engine_ids_exact(self):
        self.assertEqual(engines.engine_ids(), ALL_IDS)
        self.assertEqual(list(engines.ENGINE_ORDER), ALL_IDS)

    def test_ada_is_a_project_of_its_own(self):
        src, bdir = Path.cwd() / "repo", Path.cwd() / "build"
        steps = engines.plan_build("ada", [86, 89], src, bdir, os_name="linux", jobs=4)
        self.assertEqual(len(steps), 2)                                        # no llama.cpp
        self.assertEqual(steps[0][steps[0].index("-S") + 1], str(src / "src" / "ada"))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", steps[0])
        self.assertIn("-DPEER_AMPERE=ON", steps[0])
        self.assertEqual(steps[1], ["cmake", "--build", str(bdir), "-j", "4"])
        with tempfile.TemporaryDirectory() as d:
            b = Path(d) / "src" / "ada" / "bin" / "xolotl-ada"
            b.parent.mkdir(parents=True)
            b.write_text("x")
            b.chmod(0o755)
            self.assertEqual(engines.locate("ada", [d], os_name="linux"), b)

    def test_unknown_engine(self):
        with self.assertRaises(engines.UnknownEngine):
            engines.plan_build("nope", [89], Path("/tmp/src"), Path("/tmp/build"))
        with self.assertRaises(engines.UnknownEngine):
            engines.locate("nope", [Path("/tmp")])
        with self.assertRaises(engines.UnknownEngine):
            engines.engine_info("nope")

    def test_engine_info(self):
        for eid in ALL_IDS:
            info = engines.engine_info(eid, "linux")
            self.assertEqual(info["id"], eid)
            self.assertEqual(info["primary_binary"], PRIMARY[eid])
            win = engines.engine_info(eid, "windows")
            self.assertEqual(win["primary_binary"], PRIMARY[eid] + ".exe")
            self.assertTrue(win["extra_runtime"])
        self.assertEqual(engines.engine_info("hy4")["status"], "unsupported")
        self.assertFalse(engines.engine_info("hy4")["buildable"])
        self.assertTrue(engines.engine_info("inkling")["buildable"])
        self.assertIn("xolotl-inkling-dspark" + EXE, engines.engine_info("inkling")["helpers"])
        self.assertEqual(engines.engine_info("inkling")["targets"],
                         ["xolotl-inkling", "xolotl-inkling-dspark"])
        self.assertEqual(engines.engine_info("strata")["binaries"], ["strata" + EXE, "xolotl" + EXE])
        self.assertIn("-DSTRATA_DSV41_FQ_OP=ON", engines.engine_info("ds41")["cmake_options"])
        self.assertIn("-DSTRATA_DSV41_HC_MIX=ON", engines.engine_info("ds41")["cmake_options"])

    def test_docstring_matrix_lists_every_engine(self):
        doc = engines.__doc__ or ""
        for eid in ALL_IDS:
            self.assertRegex(doc, rf"(?m)^\s+{eid}\b")
        self.assertIn("builds untested", doc)
        self.assertIn("unsupported", doc)


class TestDefaultBuildDir(unittest.TestCase):
    def test_linux(self):
        p = engines.default_build_dir("glimmer", "linux", {"XDG_DATA_HOME": "/data/xdg"})
        self.assertEqual(p, Path("/data/xdg/xolotl/engines/glimmer/build"))

    def test_linux_home_fallback(self):
        p = engines.default_build_dir("ds41", "linux", {})
        self.assertEqual(p, Path.home() / ".local" / "share" / "xolotl" / "engines" / "ds41" / "build")

    def test_windows(self):
        p = engines.default_build_dir("ds41", "windows", {"LOCALAPPDATA": r"C:\Users\me\AppData\Local"})
        self.assertEqual(p, Path(r"C:\Users\me\AppData\Local") / "Xolotl" / "engines" / "ds41" / "build")

    def test_windows_home_fallback(self):
        p = engines.default_build_dir("ds41", "windows", {})
        self.assertEqual(p, Path.home() / "AppData" / "Local" / "Xolotl" / "engines" / "ds41" / "build")


class TestPlanBuild(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "src"
        self.src.mkdir()
        self.bdir = self.tmp / "build"

    def tearDown(self):
        self._tmp.cleanup()

    def test_plan_linux_every_id(self):
        for eid in [e for e in ALL_IDS if e != "ada"]:      # ada: a project of its own
            steps = engines.plan_build(eid, [86, 89], self.src, self.bdir, os_name="linux")
            self.assertTrue(steps, eid)
            # llama.cpp fetch first (POSIX), then configure, then build
            self.assertEqual(steps[0], ["bash", "tools/xolotl/fetch-llama.sh"], eid)
            cfg = _configure_step(steps)
            self.assertIn("-G", cfg)
            self.assertIn("Ninja", cfg)
            self.assertIn("-DCMAKE_BUILD_TYPE=Release", cfg)
            self.assertIn("-DSTRATA_ENABLE_CUDA=ON", cfg)
            self.assertIn("-DSTRATA_GGML_CUDA=ON", cfg)
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;89", cfg)
            self.assertIn(f"-DSTRATA_GGML_DIR={self.src / 'third_party' / 'llama.cpp'}", cfg)
            self.assertIn(str(self.src), cfg)
            self.assertIn(str(self.bdir), cfg)
            bld = _build_step(steps)
            self.assertIn(PRIMARY[eid], bld)
            self.assertIn("-j", bld)
            self.assertEqual(bld[-1], "6")

    def test_plan_windows_every_id_mocked_os(self):
        with mock.patch.object(engines, "_os_name", return_value="windows"):
            for eid in [e for e in ALL_IDS if e != "ada"]:      # ada: a project of its own
                steps = engines.plan_build(eid, [89], self.src, self.bdir)
                self.assertTrue(steps, eid)
                # no bash fetch step on Windows; CMake fetches the pinned llama.cpp itself when STRATA_GGML_DIR is unset
                self.assertFalse(any(s[0] == "bash" for s in steps), eid)
                cfg = _configure_step(steps)
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", cfg)
                self.assertFalse(any(s.startswith("-DSTRATA_GGML_DIR=") for s in cfg), eid)
                bld = _build_step(steps)
                self.assertIn(PRIMARY[eid], bld)

    def test_plan_windows_uses_existing_llama_tree(self):
        (self.src / "third_party" / "llama.cpp" / "ggml").mkdir(parents=True)
        steps = engines.plan_build("strata", [89], self.src, self.bdir, os_name="windows")
        cfg = _configure_step(steps)
        self.assertIn(f"-DSTRATA_GGML_DIR={self.src / 'third_party' / 'llama.cpp'}", cfg)
        self.assertFalse(any(s[0] == "bash" for s in steps))

    def test_plan_explicit_llama_dir(self):
        llama = self.tmp / "llama"
        steps = engines.plan_build("ds41", [89], self.src, self.bdir, os_name="linux", llama_dir=llama)
        self.assertFalse(any(s[0] == "bash" for s in steps))
        cfg = _configure_step(steps)
        self.assertIn(f"-DSTRATA_GGML_DIR={llama}", cfg)

    def test_plan_uses_callers_directories_for_build_and_helpers(self):
        steps = engines.plan_build("lfm3", [89], "repo", "build here", llama_dir="llama", helper_llama="helpers")
        cfg = _configure_step(steps)
        self.assertEqual(cfg[cfg.index("-S") + 1], str(Path.cwd() / "repo"))
        self.assertEqual(cfg[cfg.index("-B") + 1], str(Path.cwd() / "build here"))
        self.assertIn(f"-DSTRATA_GGML_DIR={Path.cwd() / 'llama'}", cfg)
        self.assertEqual(steps[-1][-1], str(Path.cwd() / "helpers"))

    def test_windows_lfm3_keeps_the_helper_clone_command(self):
        for word in ("clone", "CLONE"):
            steps = engines.plan_build("lfm3", [89], self.src, self.bdir, os_name="windows", helper_llama=word)
            self.assertEqual(steps[-1][-1], word)

    def test_ds41_options(self):
        steps = engines.plan_build("ds41", [89], self.src, self.bdir, os_name="linux")
        cfg = _configure_step(steps)
        self.assertIn("-DSTRATA_DSV41_FQ_OP=ON", cfg)
        self.assertIn("-DSTRATA_DSV41_HC_MIX=ON", cfg)

    def test_engine_specific_options(self):
        def cfg(eid, **kw):
            return _configure_step(engines.plan_build(eid, [89], self.src, self.bdir, os_name="linux", **kw))

        for eid in ("dense", "inkling", "glimmer", "lfm3"):
            self.assertIn("-DSTRATA_DENSE=ON", cfg(eid), eid)
        hy4 = cfg("hy4")
        self.assertIn("-DXOLOTL_BUILD_HY4F=ON", hy4)
        self.assertIn("-DXOLOTL_HY4F_COMPAT=ON", hy4)
        self.assertIn("-DHY4F_CUDA_ARCHITECTURES=89", hy4)
        inkling = engines.plan_build("inkling", [89], self.src, self.bdir, os_name="linux")
        bld = _build_step(inkling)
        self.assertIn("xolotl-inkling", bld)
        self.assertIn("xolotl-inkling-dspark", bld)

    def test_arch_formats(self):
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120",
                      _configure_step(engines.plan_build("ds41", [120], self.src, self.bdir, os_name="linux")))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=native",
                      _configure_step(engines.plan_build("ds41", "native", self.src, self.bdir, os_name="linux")))
        # a "86;89" string and "86,89" parse too
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;89",
                      _configure_step(engines.plan_build("ds41", "86,89", self.src, self.bdir, os_name="linux")))
        # None -> detected cards
        with mock.patch.object(engines, "detect_archs", return_value=[89]):
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89",
                          _configure_step(engines.plan_build("ds41", None, self.src, self.bdir, os_name="linux")))
        with mock.patch.object(engines, "detect_archs", return_value=[]):
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=native",
                          _configure_step(engines.plan_build("ds41", None, self.src, self.bdir, os_name="linux")))

    def test_jobs_parameter(self):
        steps = engines.plan_build("ds41", [86], self.src, self.bdir, os_name="linux", jobs=3)
        self.assertEqual(_build_step(steps)[-1], "3")

    def test_helper_steps(self):
        llama = self.tmp / "llama-upstream"
        lfm3 = engines.plan_build("lfm3", [89], self.src, self.bdir, os_name="linux", helper_llama=llama)
        self.assertEqual(lfm3[-1], ["bash", "tools/lfm3/build-helpers.sh", str(llama)])
        lfm3w = engines.plan_build("lfm3", [89], self.src, self.bdir, os_name="windows", helper_llama=llama)
        self.assertIn("build-helpers-win.bat", lfm3w[-1][2])
        gl = engines.plan_build("glimmer", [89], self.src, self.bdir, os_name="linux", helper_llama=llama)
        self.assertEqual(gl[-1], ["bash", "tools/glimmer/build-helpers.sh", str(llama)])
        with self.assertRaises(engines.UnsupportedError):
            engines.plan_build("glimmer", [89], self.src, self.bdir, os_name="windows", helper_llama=llama)
        with self.assertRaises(engines.EngineError):
            engines.plan_build("ds41", [89], self.src, self.bdir, os_name="linux", helper_llama=llama)

    def test_unknown_os_rejected(self):
        with self.assertRaises(engines.UnsupportedError):
            engines.plan_build("ds41", [89], self.src, self.bdir, os_name="plan9")


class _FakeTools:
    """Fake _which + _run_capture for check_toolchain tests."""

    def __init__(self, root: Path, present: tuple[str, ...] = ("cmake", "ninja", "nvcc", "g++", "git", "nvidia-smi"),
                 versions: dict | None = None):
        self.root = root
        self.present = set(present)
        self.versions = versions or {}
        self.paths: dict[str, str] = {}
        for name in present:
            p = _touch_exec(root / name)
            self.paths[name] = str(p)

    def which(self, name: str):
        return self.paths.get(name)

    def run(self, argv, timeout=30):
        exe = Path(argv[0]).name
        if exe.endswith(".exe"):
            exe = exe[:-4]
        if exe == "cmake":
            return 0, self.versions.get("cmake", "cmake version 3.31.4\n")
        if exe == "ninja":
            return 0, self.versions.get("ninja", "1.11.1\n")
        if exe == "nvcc":
            return 0, self.versions.get("nvcc", "Cuda compilation tools, release 13.4, V13.4.92\n")
        if exe in ("g++", "clang++"):
            return 0, self.versions.get("compiler", "g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\n")
        if exe == "git":
            return 0, self.versions.get("git", "git version 2.43.0\n")
        if exe == "nvidia-smi":
            return 0, self.versions.get("gpus", "NVIDIA GeForce RTX 3060, 8.6\nNVIDIA GeForce RTX 4090, 8.9\n")
        if exe == "vswhere":
            return 0, self.versions.get("vswhere", "\n")
        return 127, ""


class TestToolchain(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _patch(self, tools: _FakeTools, nvcc=None):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(engines, "_which", side_effect=tools.which))
        stack.enter_context(mock.patch.object(engines, "_run_capture", side_effect=tools.run))
        if nvcc is not None:
            stack.enter_context(mock.patch.object(engines, "_find_nvcc", return_value=nvcc))
        return stack

    def test_linux_ok(self):
        tools = _FakeTools(self.tmp / "bin")
        with self._patch(tools):
            res = engines.check_toolchain("linux", {})
        self.assertTrue(res["ok"], res["missing"])
        self.assertEqual(res["missing"], [])
        self.assertEqual(res["cmake"]["version"], "3.31.4")
        self.assertEqual(res["ninja"]["version"], "1.11.1")
        self.assertEqual(res["nvcc"]["version"], "13.4")
        self.assertEqual(res["compiler"]["name"], "g++")
        self.assertEqual(res["compiler"]["version"], "13.3.0")
        self.assertEqual(res["git"]["version"], "2.43.0")
        self.assertEqual(res["archs"], [86, 89])
        self.assertEqual([g["name"] for g in res["gpus"]],
                         ["NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 4090"])
        self.assertEqual(res["os"], "linux")

    def test_linux_missing_gives_hints(self):
        tools = _FakeTools(self.tmp / "bin", present=())
        with self._patch(tools, nvcc=(None, None)):
            res = engines.check_toolchain("linux", {})
        self.assertFalse(res["ok"])
        names = [m["name"] for m in res["missing"]]
        self.assertEqual(names, ["cmake", "ninja", "nvcc", "compiler", "git"])
        by = {m["name"]: m for m in res["missing"]}
        self.assertIn("apt", by["cmake"]["hints"])
        self.assertIn("pacman", by["cmake"]["hints"])
        self.assertIn("apt-get", by["cmake"]["hint"])
        self.assertIn("pacman", by["cmake"]["hint"])
        self.assertIn("cuda", by["nvcc"]["hint"].lower())
        self.assertIn("build-essential", by["compiler"]["hint"])
        self.assertIn("git", by["git"]["hint"])

    def test_linux_old_cmake_and_nvcc(self):
        tools = _FakeTools(self.tmp / "bin",
                           versions={"cmake": "cmake version 3.20.0\n", "nvcc": "release 11.8, V11.8.89\n"})
        with self._patch(tools):
            res = engines.check_toolchain("linux", {})
        by = {m["name"]: m for m in res["missing"]}
        self.assertIn("cmake", by)
        self.assertIn("3.24", by["cmake"]["why"])
        self.assertIn("nvcc", by)
        self.assertIn("12.0", by["nvcc"]["why"])

    def test_rtx50_needs_cuda_13(self):
        tools = _FakeTools(self.tmp / "bin", versions={"nvcc": "release 12.8, V12.8.93\n"})
        with self._patch(tools), mock.patch.object(
                engines, "_detect_gpus", return_value=[{"name": "RTX 5090", "arch": 120, "compute_cap": "12.0"}]):
            res = engines.check_toolchain("linux", {})
        by = {m["name"]: m for m in res["missing"]}
        self.assertIn("nvcc", by)
        self.assertIn("sm_120", by["nvcc"]["why"])
        self.assertIn("13.0", by["nvcc"]["why"])
        self.assertEqual(res["archs"], [120])

    def test_nvcc_find_parses_version(self):
        nvcc = _touch_exec(self.tmp / "cuda" / "bin" / "nvcc")
        with mock.patch.object(engines, "_which", return_value=None), \
                mock.patch.object(engines, "_run_capture",
                                  return_value=(0, "Cuda compilation tools, release 13.1, V13.1.80\n")):
            path, ver = engines._find_nvcc("linux", {"STRATA_NVCC": str(nvcc)})
        self.assertEqual(path, str(nvcc))
        self.assertEqual(ver, (13, 1))

    def _windows_fs(self, with_vs: bool) -> dict:
        pf86 = self.tmp / "PF86"
        vswhere = pf86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        vsdir = self.tmp / "VS2022"
        vcvars = vsdir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        cuda = self.tmp / "CUDA"
        if with_vs:
            _touch_exec(vswhere)
            _touch_exec(vcvars)
        (cuda / "bin").mkdir(parents=True, exist_ok=True)
        nvcc = _touch_exec(cuda / "bin" / "nvcc.exe")
        tools = self.tmp / "tools"
        for n in ("cmake.exe", "ninja.exe", "git.exe"):
            _touch_exec(tools / n)
        env = {"ProgramFiles(x86)": str(pf86), "ProgramFiles": str(self.tmp), "CUDA_PATH": str(cuda),
               "PATH": str(tools)}
        return {"env": env, "vswhere": vswhere, "vcvars": vcvars, "nvcc": nvcc, "tools": tools}

    def test_windows_ok(self):
        fs = self._windows_fs(with_vs=True)
        fake = _FakeTools(self.tmp / "unused")

        def which(name):
            if name in ("cmake", "ninja", "git"):
                return str(fs["tools"] / (name + ".exe"))
            return None

        def run(argv, timeout=30):
            exe = Path(argv[0]).name
            if exe == "vswhere.exe":
                return 0, str(self.tmp / "VS2022") + "\n"
            if exe == "nvcc.exe":
                return 0, "Cuda compilation tools, release 13.4, V13.4.92\n"
            return fake.run(argv, timeout)

        with mock.patch.object(engines, "_which", side_effect=which), \
                mock.patch.object(engines, "_run_capture", side_effect=run):
            res = engines.check_toolchain("windows", fs["env"])
        self.assertTrue(res["ok"], res["missing"])
        self.assertTrue(res["compiler"]["ok"])
        self.assertEqual(res["compiler"]["vcvars"], str(fs["vcvars"]))
        self.assertEqual(res["compiler"]["vswhere"], str(fs["vswhere"]))
        self.assertEqual(res["nvcc"]["path"], str(fs["nvcc"]))
        self.assertEqual(res["nvcc"]["version"], "13.4")
        self.assertEqual(res["os"], "windows")

    def test_windows_missing_gives_winget_hints(self):
        self._windows_fs(with_vs=False)
        env = {"ProgramFiles(x86)": str(self.tmp / "no-pf86"), "ProgramFiles": str(self.tmp / "no-pf")}
        with mock.patch.object(engines, "_which", return_value=None), \
                mock.patch.object(engines, "_run_capture", return_value=(127, "")):
            res = engines.check_toolchain("windows", env)
        self.assertFalse(res["ok"])
        by = {m["name"]: m for m in res["missing"]}
        self.assertEqual(set(by), {"cmake", "ninja", "nvcc", "compiler", "git"})
        self.assertIn("Kitware.CMake", by["cmake"]["hint"])
        self.assertIn("Ninja-build.Ninja", by["ninja"]["hint"])
        self.assertIn("Nvidia.CUDA", by["nvcc"]["hint"])
        self.assertIn("Microsoft.VisualStudio.2022.BuildTools", by["compiler"]["hint"])
        self.assertIn("Git.Git", by["git"]["hint"])
        for m in res["missing"]:
            self.assertTrue(m["hint"])
            self.assertIn("winget", m["hint"], m["name"])

    def test_requirements_linux_and_windows(self):
        lin = engines.requirements("linux")
        self.assertEqual([r["name"] for r in lin], ["cmake", "ninja", "nvcc", "compiler", "git", "disk"])
        by = {r["name"]: r for r in lin}
        for r in lin:
            self.assertTrue(r["hint"], r["name"])
        self.assertIn("apt-get", by["cmake"]["hint"])
        self.assertIn("pacman", by["cmake"]["hint"])
        self.assertIn("zypper", by["cmake"]["hint"])
        self.assertIn("3.24", by["cmake"]["min"])
        win = engines.requirements("windows")
        wby = {r["name"]: r for r in win}
        self.assertIn("Kitware.CMake", wby["cmake"]["hint"])
        self.assertIn("Microsoft.VisualStudio.2022.BuildTools", wby["compiler"]["hint"])
        self.assertIn("Nvidia.CUDA", wby["nvcc"]["hint"])
        self.assertIn("Git.Git", wby["git"]["hint"])
        for r in win:
            if r["name"] != "disk":
                self.assertIn("winget", r["hint"], r["name"])


class TestLocate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_locate_finds_fake_binary(self):
        p = _touch_exec(self.tmp / "build-xolotl" / ("xolotl-glimmer" + EXE))
        self.assertEqual(engines.locate("glimmer", [self.tmp]), p)
        # in the directory itself
        self.assertEqual(engines.locate("glimmer", [self.tmp / "build-xolotl"]), p)

    def test_locate_alias_and_helper_not_primary(self):
        x = _touch_exec(self.tmp / ("xolotl" + EXE))
        self.assertEqual(engines.locate("strata", [self.tmp]), x)
        _touch_exec(self.tmp / ("xolotl-inkling-dspark" + EXE))
        self.assertIsNone(engines.locate("inkling", [self.tmp]))

    def test_locate_relative_checkout_for_setup(self):
        binary = _touch_exec(self.tmp / "repo" / "src" / "ada" / "bin" / ("xolotl-ada" + EXE))
        caller = Path.cwd()
        try:
            os.chdir(self.tmp)
            found = engines.locate("ada", ["repo"])
        finally:
            os.chdir(caller)
        self.assertEqual(found, binary)

    def test_locate_none(self):
        self.assertIsNone(engines.locate("ds41", [self.tmp]))

    def test_locate_windows_suffix(self):
        self.assertIsNone(engines.locate("ds41", [self.tmp], os_name="windows"))
        p = _touch_exec(self.tmp / "build-win" / "ds41_generate.exe")
        self.assertEqual(engines.locate("ds41", [self.tmp], os_name="windows"), p)

    def test_locate_skips_non_executable(self):
        p = self.tmp / "ds41_generate"
        p.write_bytes(b"x")
        if os.name != "nt":
            p.chmod(0o644)
            self.assertIsNone(engines.locate("ds41", [self.tmp]))
            p.chmod(0o755)
            self.assertEqual(engines.locate("ds41", [self.tmp]), p)

    def test_locate_default_dirs(self):
        repo = self.tmp / "repo"
        p = _touch_exec(repo / "build-xolotl" / ("xolotl-dense" + EXE))
        with mock.patch.object(engines, "default_src_dir", return_value=repo), \
                mock.patch.object(engines, "default_build_dir", return_value=self.tmp / "nowhere" / "build"):
            self.assertEqual(engines.locate("dense"), p)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "src"
        self.src.mkdir()
        self.bdir = self.tmp / "out" / "build"
        self.llama = self.tmp / "llama"
        # The mocked steps below do not require a Visual Studio installation.
        vcvars = mock.patch.object(engines, "_find_vcvars", return_value=(None, self.tmp / "vcvars64.bat"))
        vcvars.start()
        self.addCleanup(vcvars.stop)

    def tearDown(self):
        self._tmp.cleanup()

    @unittest.skipUnless(os.name == "nt", "runs a Windows batch file")
    def test_windows_build_step_with_spaces(self):
        vcvars = self.tmp / "Build Tools (x64)" / "vcvars64.bat"
        vcvars.parent.mkdir()
        vcvars.write_text('@where vswhere.exe >nul || exit /b 23\n@set "TEST_COMPILER=ready"\n', encoding="ascii")
        vswhere = _touch_exec(self.tmp / "Installer" / "vswhere.exe")
        log = io.StringIO()
        cmd = [sys.executable, "-c", "import os, sys; print(os.environ['TEST_COMPILER'], sys.argv[1])",
               "build & output"]
        with mock.patch.object(engines, "_find_vswhere", return_value=vswhere):
            rc = engines._exec_step(cmd, self.src, log, lambda _: None, "windows", vcvars)
        self.assertEqual(rc, 0, log.getvalue())
        self.assertEqual(log.getvalue().strip(), "ready build & output")

    @unittest.skipUnless(os.name == "nt", "runs a Windows batch file")
    def test_windows_build_stops_on_compiler_setup_failure(self):
        vcvars = self.tmp / "vcvars64.bat"
        vcvars.write_text("@exit /b 17\n", encoding="ascii")
        log = io.StringIO()
        rc = engines._exec_step([sys.executable, "-V"], self.src, log, lambda _: None, "windows", vcvars)
        self.assertEqual(rc, 17)
        self.assertIn("vcvars64.bat", log.getvalue())

    def test_build_runs_plan_steps_and_returns_binary(self):
        binary = _touch_exec(self.bdir / ("ds41_generate" + EXE))
        calls = []

        def fake_exec(cmd, cwd, log, progress, os_name="linux", vcvars=None):
            calls.append((cmd, cwd, os_name))
            log.write("compiling something\n")
            progress("compiling something")
            return 0

        with mock.patch.object(engines, "_exec_step", side_effect=fake_exec):
            out = engines.build("ds41", [89], self.src, self.bdir, llama_dir=self.llama,
                                progress=lambda s: None)
        self.assertEqual(out, binary)
        expected = engines.plan_build("ds41", [89], self.src, self.bdir, llama_dir=self.llama)
        self.assertEqual([c[0] for c in calls], expected)
        self.assertTrue(all(c[1] == self.src for c in calls))
        log = (self.bdir / "build.log").read_text(encoding="utf-8")
        self.assertIn("==> [1/2]", log)
        self.assertIn("compiling something", log)

    def test_relative_build_paths_are_not_rebased_inside_checkout(self):
        binary = _touch_exec(self.src / "src" / "ada" / "bin" / ("xolotl-ada" + EXE))
        caller = Path.cwd()
        try:
            os.chdir(self.tmp)
            with mock.patch.object(engines, "_exec_step", return_value=0) as run:
                out = engines.build("ada", [89], "src", "out/build", progress=lambda _: None)
            cfg, cwd = run.call_args_list[0].args[:2]
            cwd = cwd.absolute()
            self.assertEqual(cwd / cfg[cfg.index("-S") + 1], self.src / "src" / "ada")
            self.assertEqual(cwd / cfg[cfg.index("-B") + 1], self.bdir)
            self.assertEqual(cwd / run.call_args_list[1].args[0][2], self.bdir)
        finally:
            os.chdir(caller)
        self.assertTrue((self.bdir / "build.log").is_file())
        self.assertEqual(out, binary)

    def test_build_is_resumable_same_plan_second_time(self):
        _touch_exec(self.bdir / ("strata" + EXE))
        seen = []

        def fake_exec(cmd, cwd, log, progress, os_name="linux", vcvars=None):
            seen.append(cmd)
            return 0

        with mock.patch.object(engines, "_exec_step", side_effect=fake_exec):
            a = engines.build("strata", [86, 89], self.src, self.bdir, llama_dir=self.llama,
                              progress=lambda s: None)
            n1 = len(seen)
            b = engines.build("strata", [86, 89], self.src, self.bdir, llama_dir=self.llama,
                              progress=lambda s: None)
        self.assertEqual(a, b)
        self.assertEqual(n1 * 2, len(seen))
        # the log is appended, not truncated
        self.assertGreaterEqual((self.bdir / "build.log").read_text(encoding="utf-8").count("==> [1/2]"), 2)

    def test_build_step_failure_raises(self):
        _touch_exec(self.bdir / ("ernie_generate" + EXE))
        n = {"i": 0}

        def fake_exec(cmd, cwd, log, progress, os_name="linux", vcvars=None):
            n["i"] += 1
            return 0 if n["i"] == 1 else 2

        with mock.patch.object(engines, "_exec_step", side_effect=fake_exec):
            with self.assertRaises(engines.BuildError) as ctx:
                engines.build("ernie", [89], self.src, self.bdir, llama_dir=self.llama, progress=lambda s: None)
        self.assertIn("step 2/2", str(ctx.exception))
        self.assertIn("build.log", str(ctx.exception))

    def test_build_missing_binary_raises(self):
        with mock.patch.object(engines, "_exec_step", return_value=0):
            with self.assertRaises(engines.BuildError) as ctx:
                engines.build("glimmer", [89], self.src, self.bdir, llama_dir=self.llama, progress=lambda s: None)
        self.assertIn("xolotl-glimmer", str(ctx.exception))

    def test_build_windows_without_vcvars_raises(self):
        with mock.patch.object(engines, "_find_vcvars", return_value=(None, None)):
            with self.assertRaises(engines.EngineError):
                engines.build("ds41", [89], self.src, self.bdir, os_name="windows", llama_dir=self.llama,
                              progress=lambda s: None)


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "src"
        self.src.mkdir()
        self.bdir = self.tmp / "build"

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = engines.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_plan_cli(self):
        rc, out, err = self.run_cli(["plan", "ds41", "--archs", "89", "--src", str(self.src),
                                     "--build-dir", str(self.bdir)])
        self.assertEqual(rc, 0, err)
        self.assertIn("cmake", out)
        self.assertIn("-DSTRATA_DSV41_FQ_OP=ON", out)
        self.assertIn("ds41_generate", out)

    def test_plan_cli_json(self):
        rc, out, _ = self.run_cli(["plan", "inkling", "--archs", "86;89", "--src", str(self.src),
                                   "--build-dir", str(self.bdir), "--json"])
        self.assertEqual(rc, 0)
        steps = json.loads(out)
        self.assertIsInstance(steps, list)
        self.assertTrue(all(isinstance(s, list) for s in steps))

    def test_plan_cli_unknown_engine(self):
        rc, out, err = self.run_cli(["plan", "bogus"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown engine", err)

    def test_build_cli_dry_run(self):
        rc, out, err = self.run_cli(["build", "dense", "--archs", "89", "--src", str(self.src),
                                     "--build-dir", str(self.bdir), "--dry-run"])
        self.assertEqual(rc, 0, err)
        self.assertIn("xolotl-dense", out)
        self.assertFalse(self.bdir.exists())

    def test_locate_cli(self):
        p = _touch_exec(self.tmp / "dir" / ("xolotl-glimmer" + EXE))
        rc, out, _ = self.run_cli(["locate", "glimmer", str(self.tmp / "dir")])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), str(p))
        # a fresh empty directory really is not found
        empty = self.tmp / "empty"
        empty.mkdir()
        rc, _, err = self.run_cli(["locate", "glimmer", str(empty)])
        self.assertEqual(rc, 1)
        self.assertIn("not found", err)

    def test_check_cli(self):
        fake = {
            "os": "linux",
            "cmake": {"ok": True, "path": "/usr/bin/cmake", "version": "3.31.4"},
            "ninja": {"ok": True, "path": "/usr/bin/ninja", "version": "1.11.1"},
            "nvcc": {"ok": True, "path": "/usr/local/cuda/bin/nvcc", "version": "13.4", "min": "12.0"},
            "compiler": {"ok": True, "name": "g++", "path": "/usr/bin/g++", "version": "13.3.0"},
            "git": {"ok": True, "path": "/usr/bin/git", "version": "2.43.0"},
            "gpus": [{"name": "RTX 4090", "arch": 89, "compute_cap": "8.9"}],
            "archs": [89], "ok": True, "missing": [], "warnings": [],
        }
        with mock.patch.object(engines, "check_toolchain", return_value=fake):
            rc, out, _ = self.run_cli(["check"])
            self.assertEqual(rc, 0)
            self.assertIn("toolchain: ok", out)
            self.assertIn("cmake", out)
            self.assertIn("RTX 4090", out)
            rc, out, _ = self.run_cli(["check", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["ok"], True)

        bad = dict(fake, ok=False, missing=[{"name": "nvcc", "why": "nvcc was not found",
                                             "hint": "install it", "hints": {}}])
        with mock.patch.object(engines, "check_toolchain", return_value=bad):
            rc, out, _ = self.run_cli(["check"])
            self.assertEqual(rc, 1)
            self.assertIn("missing nvcc", out)
            self.assertIn("install it", out)


if __name__ == "__main__":
    unittest.main()
