"""Tests for xolotl_models.wrap: launcher text, marker/no-overwrite rule, Windows .cmd names, systemd unit text."""
from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

from xolotl_models import wrap


class WrapBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


class TestLauncherText(WrapBase):
    def test_posix_text(self):
        text = wrap.launcher_text("lfm3", "linux")
        self.assertTrue(text.startswith("#!/bin/sh\n"))
        self.assertIn("# xolotl-launcher", text)
        self.assertIn('exec xolotl run lfm3 "$@"', text)

    def test_windows_text(self):
        text = wrap.launcher_text("qwen4", "windows")
        self.assertIn(f"rem {wrap.MARKER}", text)
        self.assertIn("xolotl.cmd run qwen4 %*", text)
        self.assertNotIn('"$@"', text)

    def test_names(self):
        self.assertEqual(wrap.launcher_name("lfm3", "linux"), "xol-lfm3")
        self.assertEqual(wrap.launcher_name("lfm3", "windows"), "xol-lfm3.cmd")


class TestWriteLauncher(WrapBase):
    def test_writes_executable_posix_launcher(self):
        p = wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="linux")
        self.assertEqual(p, self.tmp / "xol-lfm3")
        self.assertTrue(p.is_file())
        self.assertIn("xolotl-launcher", p.read_text())
        self.assertIn('exec xolotl run lfm3 "$@"', p.read_text())
        if os.name != "nt":
            self.assertTrue(p.stat().st_mode & stat.S_IXUSR)

    def test_windows_cmd(self):
        p = wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="windows")
        self.assertEqual(p.name, "xol-lfm3.cmd")
        data = p.read_bytes()
        self.assertIn(b"\r\n", data)
        self.assertIn(b"xolotl.cmd run lfm3 %*", data)

    def test_rewrites_own_file_without_force(self):
        p = wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="linux")
        p.write_text(p.read_text() + "# stale comment\n")
        wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="linux")
        self.assertNotIn("stale comment", p.read_text())

    def test_refuses_foreign_file(self):
        foreign = self.tmp / "xol-lfm3"
        foreign.write_text("#!/bin/sh\necho custom\n")
        with self.assertRaises(wrap.LauncherError) as cm:
            wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="linux")
        self.assertIn("not written by xolotl", str(cm.exception))
        self.assertEqual(foreign.read_text(), "#!/bin/sh\necho custom\n")

    def test_force_overwrites_foreign_file(self):
        foreign = self.tmp / "xol-lfm3"
        foreign.write_text("#!/bin/sh\necho custom\n")
        p = wrap.write_launcher("lfm3", bin_dir=self.tmp, force=True, os_name_="linux")
        self.assertIn(wrap.MARKER, p.read_text())
        self.assertNotIn("echo custom", p.read_text())

    def test_ask_callback_overwrites_only_when_true(self):
        foreign = self.tmp / "xol-lfm3"
        foreign.write_text("#!/bin/sh\necho custom\n")
        asked = []
        with self.assertRaises(wrap.LauncherError):
            wrap.write_launcher("lfm3", bin_dir=self.tmp, ask=lambda path: asked.append(path) or False,
                                os_name_="linux")
        self.assertEqual(asked, [foreign])
        self.assertEqual(foreign.read_text(), "#!/bin/sh\necho custom\n")
        wrap.write_launcher("lfm3", bin_dir=self.tmp, ask=lambda path: True, os_name_="linux")
        self.assertIn(wrap.MARKER, foreign.read_text())

    def test_explicit_path(self):
        target = self.tmp / "sub" / "my-launcher"
        p = wrap.write_launcher("lfm3", path=target, os_name_="linux")
        self.assertEqual(p, target)
        self.assertTrue(target.is_file())

    def test_remove_launcher_only_ours(self):
        p = wrap.write_launcher("lfm3", bin_dir=self.tmp, os_name_="linux")
        self.assertTrue(wrap.remove_launcher("lfm3", bin_dir=self.tmp, os_name_="linux"))
        self.assertFalse(p.exists())
        foreign = self.tmp / "xol-lfm3"
        foreign.write_text("echo keep\n")
        self.assertFalse(wrap.remove_launcher("lfm3", bin_dir=self.tmp, os_name_="linux"))
        self.assertTrue(foreign.exists())


class TestDefaultDirs(unittest.TestCase):
    def test_bin_dir_env_override(self):
        self.assertEqual(wrap.default_bin_dir({"XOLOTL_BIN_DIR": "/opt/x/bin"}, "linux"), Path("/opt/x/bin"))

    def test_bin_dir_linux_home(self):
        self.assertEqual(wrap.default_bin_dir({"HOME": "/home/u"}, "linux"), Path("/home/u/.local/bin"))

    def test_bin_dir_windows(self):
        got = wrap.default_bin_dir({"LOCALAPPDATA": r"C:\\Users\\u\\AppData\\Local"}, "windows")
        self.assertEqual(got, Path(r"C:\\Users\\u\\AppData\\Local") / "Xolotl" / "bin")

    def test_systemd_dir_env_override(self):
        self.assertEqual(wrap.default_systemd_dir({"XOLOTL_SYSTEMD_DIR": "/tmp/units"}), Path("/tmp/units"))


class TestSystemd(WrapBase):
    def test_unit_name_and_text(self):
        self.assertEqual(wrap.systemd_unit_name("lfm3"), "xolotl-lfm3.service")
        text = wrap.systemd_unit_text("lfm3")
        self.assertIn("xolotl-launcher", text)
        self.assertIn("[Unit]", text)
        self.assertIn("[Service]", text)
        self.assertIn("ExecStart=xol-lfm3", text)
        self.assertIn("Restart=on-failure", text)
        self.assertIn("WantedBy=default.target", text)
        self.assertIn("Type=simple", text)

    def test_write_systemd_unit(self):
        p = wrap.write_systemd_unit("lfm3", unit_dir=self.tmp)
        self.assertEqual(p, self.tmp / "xolotl-lfm3.service")
        text = p.read_text()
        self.assertIn("Restart=on-failure", text)
        self.assertIn("ExecStart=xol-lfm3", text)
        # writing a unit never enables or starts anything (no systemctl run by the library)

    def test_systemd_unit_refuses_foreign(self):
        foreign = self.tmp / "xolotl-lfm3.service"
        foreign.write_text("[Service]\nExecStart=/bin/true\n")
        with self.assertRaises(wrap.LauncherError):
            wrap.write_systemd_unit("lfm3", unit_dir=self.tmp)
        self.assertEqual(foreign.read_text(), "[Service]\nExecStart=/bin/true\n")
        wrap.write_systemd_unit("lfm3", unit_dir=self.tmp, force=True)
        self.assertIn("ExecStart=xol-lfm3", foreign.read_text())

    def test_systemd_commands_printed_not_run(self):
        cmds = wrap.systemd_commands("lfm3")
        self.assertIn("systemctl --user daemon-reload", cmds)
        self.assertIn("systemctl --user enable --now xolotl-lfm3.service", cmds)


if __name__ == "__main__":
    unittest.main()
