"""Regression tests for serve/telemetry.py: PCIe hop completeness, Metal bounds, single-GPU indices,
monotonic/non-negative disk rates, /proc fallbacks without FD leaks, and Windows adapter filtering."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import telemetry


IOREG_SINGLE = '''
  +-o AGXAcceleratorG13X  <class AGXAcceleratorG13X, id 0x100000428>
    {
      "model" = "Apple M1 Max"
      "PerformanceStatistics" = {"Device Utilization %"=42,"In use system memory"=30000000000}
    }
'''


class AmdTelemetryEdgeCases(unittest.TestCase):
    def test_partial_hop_does_not_claim_full_pcie_gen_bottleneck(self):
        with tempfile.TemporaryDirectory() as d:
            bridge = Path(d) / "hop0"
            card = Path(d) / "hop1"
            bridge.mkdir()
            card.mkdir()
            # Bridge exposes width only (max_link_speed missing/unreadable).
            (bridge / "max_link_width").write_text("8\n", encoding="utf-8")
            (card / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (card / "max_link_width").write_text("16\n", encoding="utf-8")
            (card / "current_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
            (card / "current_link_width").write_text("16\n", encoding="utf-8")

            reader = telemetry._Amd(0, sysfs=d)
            reader.dev = str(card)
            with mock.patch.object(telemetry._Amd, "_hops", lambda self: [str(bridge), str(card)]):
                got = reader.link()
            # Unreadable bridge speed must not silently report card-only Gen4 as the path bottleneck.
            self.assertEqual(got["pcie_gen"], 3)
            self.assertEqual(got["pcie_own_gen"], 3)
            self.assertEqual(got["pcie_width"], 8)
            self.assertEqual(got["pcie_path"], "1/2")

            # A zero width reading is invalid and must fall back to the card's current width.
            (bridge / "max_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
            (bridge / "max_link_width").write_text("0\n", encoding="utf-8")
            with mock.patch.object(telemetry._Amd, "_hops", lambda self: [str(bridge), str(card)]):
                got2 = reader.link()
            self.assertEqual(got2["pcie_gen"], 3)
            self.assertEqual(got2["pcie_width"], 16)
            self.assertEqual(got2["pcie_path"], "1/2")

    def test_hwmon_numeric_order_and_uppercase_bdf(self):
        with tempfile.TemporaryDirectory() as d:
            nodes = Path(d) / "class/kfd/kfd/topology/nodes/1"
            nodes.mkdir(parents=True)
            (nodes / "properties").write_text("simd_count 64\ngfx_target_version 120001\ndrm_render_minor 128\n", encoding="utf-8")
            dev = Path(d) / "class/drm/renderD128/device"
            for name, temp in (("hwmon10", "99000"), ("hwmon2", "51000")):
                hw = dev / "hwmon" / name
                hw.mkdir(parents=True)
                (hw / "temp1_input").write_text(temp + "\n", encoding="utf-8")

            reader = telemetry._Amd(0, sysfs=d)
            self.assertTrue(reader.ok())
            self.assertTrue(reader.hwmon.endswith("hwmon2"), reader.hwmon)
            self.assertEqual(reader.read()["temp"], 51.0)
            self.assertTrue(telemetry._Amd._bdf("0000:0A:00.0"))


class MetalAndVramEdgeCases(unittest.TestCase):
    def test_metal_negative_and_bool_indices_are_rejected(self):
        neg = telemetry._Metal(-1, run=lambda: IOREG_SINGLE)
        self.assertFalse(neg.ok())
        self.assertEqual(neg.read(), {})
        self.assertIsNone(neg.name())

        flag = telemetry._Metal(True, run=lambda: IOREG_SINGLE)
        self.assertFalse(flag.ok())
        self.assertEqual(flag.read(), {})
        self.assertIsNone(flag.name())

    def test_free_vram_mib_clamps_overcommitted_memory_to_zero(self):
        reader = telemetry._Metal(0, run=lambda: IOREG_SINGLE)
        with mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False: reader), \
             mock.patch.object(telemetry, "metal_working_set", lambda: 20_000_000_000):
            self.assertEqual(telemetry.free_vram_mib(0), 0)


class SamplerAndDiskEdgeCases(unittest.TestCase):
    def test_single_gpu_indices_list_gpu_count_and_single_topology_call(self):
        seen_indices: list[int] = []

        class FakeGpu:
            def __init__(self, idx, ok=True):
                self.idx = idx
                self._ok = ok

            def ok(self):
                return self._ok

            def name(self):
                return f"GPU-{self.idx}"

            def read(self):
                return {"util": 10 + self.idx, "mem_used": 1 << 30, "mem_total": 8 << 30}

        def fake_reader(index=0, amd=False):
            seen_indices.append(index)
            return FakeGpu(index, ok=True)

        topo_calls = 0

        def fake_topo():
            nonlocal topo_calls
            topo_calls += 1
            return 2, 4

        with mock.patch.object(telemetry, "gpu_reader", fake_reader), \
             mock.patch.object(telemetry, "_cpu_topology", fake_topo):
            t = telemetry.Telemetry(gpu_index=0, gpu_indices=[2])
            try:
                self.assertEqual(seen_indices, [2])
                self.assertEqual(t.static["gpu_name"], "GPU-2")
                self.assertEqual(t.static["gpu_count"], 1)
                self.assertEqual((t.static["sockets"], t.static["numa_nodes"]), (2, 4))
                self.assertEqual(topo_calls, 1)
            finally:
                t.close()
                t._thread.join(timeout=1.0)

        # CPU-only host: no readable GPU must report gpu_count == 0.
        with mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False: FakeGpu(index, ok=False)), \
             mock.patch.object(telemetry, "_cpu_topology", lambda: (1, 1)):
            t_cpu = telemetry.Telemetry()
            try:
                self.assertIsNone(t_cpu.static["gpu_name"])
                self.assertEqual(t_cpu.static["gpu_count"], 0)
            finally:
                t_cpu.close()
                t_cpu._thread.join(timeout=1.0)

        # Windows multi-AMD registry fallback reports the matched Windows card count.
        win_cards = [
            {"name": "RX 9700", "provider": "AMD", "driver": "1.0", "vram_bytes": 32 << 30},
            {"name": "RX 9700", "provider": "AMD", "driver": "1.0", "vram_bytes": 32 << 30},
        ]
        with mock.patch.object(telemetry.os, "name", "nt"), \
             mock.patch.object(telemetry, "gpu_reader", lambda index=0, amd=False: FakeGpu(index, ok=False)), \
             mock.patch.object(telemetry, "windows_amd_cards", lambda: win_cards), \
             mock.patch.object(telemetry, "_cpu_topology", lambda: (1, 1)), \
             mock.patch.object(telemetry, "_cpu_name", lambda: "Fake CPU"), \
             mock.patch.object(telemetry._CpuRamFallback, "_times", lambda self: None), \
             mock.patch.object(telemetry._CpuRamFallback, "ram", staticmethod(lambda: (None, None))):
            t_win = telemetry.Telemetry(gpu_index=0, gpu_indices=[0, 1], amd=True)
            try:
                self.assertEqual(t_win.static["gpu_name"], "RX 9700 + RX 9700")
                self.assertEqual(t_win.static["gpu_count"], 2)
                self.assertEqual(t_win.static["gpu_vram_total_mib"], 64 << 10)
            finally:
                t_win.close()
                t_win._thread.join(timeout=1.0)

    def test_disk_uses_monotonic_clock_and_ignores_counter_resets(self):
        samples = iter([
            SimpleNamespace(read_bytes=10 * 2**20, write_bytes=20 * 2**20),
            SimpleNamespace(read_bytes=14 * 2**20, write_bytes=28 * 2**20),
            SimpleNamespace(read_bytes=2 * 2**20, write_bytes=30 * 2**20),
        ])
        mono_times = iter([100.0, 102.0, 104.0])
        wall_times = iter([1000.0, 995.0, 990.0])  # NTP step backward must not break disk rates

        t = telemetry.Telemetry.__new__(telemetry.Telemetry)
        t.ps = SimpleNamespace(disk_io_counters=lambda: next(samples))
        t._disk_prev = None
        with mock.patch.object(telemetry.time, "monotonic", lambda: next(mono_times)), \
             mock.patch.object(telemetry.time, "time", lambda: next(wall_times)):
            self.assertEqual(t._disk(), (None, None))
            self.assertEqual(t._disk(), (2.0, 4.0))
            # read_bytes wrapped/reset (14 MiB -> 2 MiB) while write_bytes advanced by 2 MiB over 2 s.
            self.assertEqual(t._disk(), (None, 1.0))


class FallbackAndWindowsAdapters(unittest.TestCase):
    def test_cpu_ram_fallback_handles_short_stat_reset_and_malformed_meminfo(self):
        fb = telemetry._CpuRamFallback.__new__(telemetry._CpuRamFallback)
        fb.prev = None

        with mock.patch.object(telemetry.os, "name", "posix"):
            # Short /proc/stat line must return None, not raise IndexError.
            with mock.patch("builtins.open", lambda *a, **k: io.StringIO("cpu 10 20\n")):
                self.assertIsNone(fb._times())

            # Counter reset (total decreased) must return None instead of negative/bogus CPU%.
            fb.prev = (500, 1000)
            with mock.patch.object(fb, "_times", return_value=(100, 200)):
                self.assertIsNone(fb.cpu())

            # Blank or colon-less lines in /proc/meminfo must not break RAM reading.
            meminfo = "\nMemTotal:        16384 kB\nmalformed_line\nMemAvailable:     4096 kB\n"
            with mock.patch("builtins.open", lambda *a, **k: io.StringIO(meminfo)):
                self.assertEqual(fb.ram(), (12288 * 1024, 16384 * 1024))

    def test_cpu_topology_emits_no_resource_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "cpu" / "cpu0" / "topology"
            d.mkdir(parents=True)
            (d / "physical_package_id").write_text("0\n", encoding="utf-8")
            (Path(tmp) / "node" / "node0").mkdir(parents=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with mock.patch.object(telemetry.os, "name", "posix"), \
                     mock.patch.object(telemetry.sys, "platform", "linux"):
                    self.assertEqual(telemetry._cpu_topology(tmp), (1, 1))
            self.assertEqual([w for w in caught if issubclass(w.category, ResourceWarning)], [])

    def test_windows_display_adapters_closes_keys_and_handles_vendor_case(self):
        closed: list[str] = []

        class FakeKey:
            def __init__(self, label, values=None, subkeys=()):
                self.label = label
                self.values = values or {}
                self.subkeys = list(subkeys)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                closed.append(self.label)
                return False

        sub_amd = FakeKey("0000", {
            "DriverDesc": "AMD Radeon RX 9700",
            "ProviderName": "Advanced Micro Devices, Inc.",
            "DriverVersion": "32.0.1",
            "HardwareInformation.qwMemorySize": 32 << 30,
        })
        root_key = FakeKey("root", subkeys=["0000", "Properties"])

        def fake_open_key(parent, path):
            if parent == "HKLM":
                return root_key
            if parent is root_key and path == "0000":
                return sub_amd
            raise OSError("missing")

        def fake_enum_key(key, idx):
            if idx >= len(key.subkeys):
                raise OSError("no more")
            return key.subkeys[idx]

        def fake_query(key, name):
            if name not in key.values:
                raise OSError("missing value")
            return (key.values[name], 1)

        fake_winreg = SimpleNamespace(
            HKEY_LOCAL_MACHINE="HKLM",
            OpenKey=fake_open_key,
            EnumKey=fake_enum_key,
            QueryValueEx=fake_query,
        )
        with mock.patch.object(telemetry.os, "name", "nt"), \
             mock.patch.dict(sys.modules, {"winreg": fake_winreg}):
            self.assertEqual(len(telemetry.windows_display_adapters("AMD")), 1)
            self.assertEqual(telemetry.windows_display_adapters("unknown"), [])
        self.assertIn("root", closed)
        self.assertIn("0000", closed)


if __name__ == "__main__":
    unittest.main()
