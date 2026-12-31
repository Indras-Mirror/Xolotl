"""Tests for xolotl_models.tune: run configs per engine on fixture hardware, memory never exceeded, extras on/off."""
from __future__ import annotations

import os
import unittest

from xolotl_models import catalog, hw, tune

GIB = 1 << 30
ENGINE_DIR = "/opt/xolotl/bin"
ENGINE_BIN = {"ds41": "ds41_generate", "strata": "strata", "dense": "xolotl-dense",
              "inkling": "xolotl-inkling", "glimmer": "xolotl-glimmer", "lfm3": "xolotl-lfm3",
              "hy4": "xolotl-hy4", "ernie": "ernie_generate", "ada": "xolotl-ada"}


def _card(index: int, name: str, total: float, free: float | None = None) -> dict:
    return {"index": index, "name": name, "vram_total_gb": total,
            "vram_free_gb": total if free is None else free, "compute_cap": "8.9", "pci_bus": f"00000000:0{index}:00.0"}


def _disk(free: float = 900.0, nvme: bool = True) -> dict:
    return {"path": "/mnt/nvme", "free_gb": free, "total_gb": 1000.0, "is_nvme": nvme}


def make_hw(gpus, ram_total=110.0, ram_free=None, disk=None) -> dict:
    return {"os": "linux", "cpu": {"name": "AMD Ryzen 7 5700X", "cores": 16, "avx2": True, "avx512": False},
            "ram_total_gb": ram_total, "ram_free_gb": ram_total - 5.0 if ram_free is None else ram_free,
            "gpus": gpus, "cuda_driver": "595.91", "disk": disk if disk is not None else _disk()}


HW_4090 = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)])
HW_3060 = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0)], ram_total=64.0)
HW_BOTH = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0), _card(1, "NVIDIA GeForce RTX 4090", 24.0)])
HW_16GB = make_hw([_card(0, "NVIDIA GeForce RTX 4060 Ti 16GB", 16.0)], ram_total=32.0)
HW_LOW_RAM = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)], ram_total=32.0)


def _arg(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


class TuneBase(unittest.TestCase):
    def assertPathEqual(self, actual, expected):
        # Catalog paths use '/', while locally joined components use the host separator.
        self.assertIsInstance(actual, str)
        self.assertEqual(actual.replace(os.sep, "/"), expected)

    def setUp(self):
        self.cat = catalog.load()

    def model(self, mid):
        return catalog.model_by_id(mid, self.cat)

    def run_cfg(self, mid, hardware, opts=None, variant=None, files_dir=None):
        m = self.model(mid)
        v = catalog.variant_by_id(m, variant)
        o = {"engine_dir": ENGINE_DIR}
        if opts:
            o.update(opts)
        return tune.run_config(m, v, files_dir or f"/models/{mid}", hardware, o)

    # --- independent memory check ---------------------------------------------------------------------------------
    def applied_extras(self, model, variant, hardware, cfg, opts):
        card = self._main_card(cfg, hardware)
        cls = hw.card_class(card["vram_total_gb"])
        off = opts.get("extras_off")
        off_all = off is True or off == "*" or off == ["*"]
        disabled = set() if off_all or off is None else set(off if isinstance(off, (list, tuple, set)) else [off])
        out = []
        for e in model.get("extras") or []:
            if off_all or e["id"] in disabled:
                continue
            if not e.get("default") and e["id"] not in (opts.get("extras_on") or []):
                continue
            if e.get("manual"):
                continue
            if e.get("classes") and cls not in e["classes"]:
                continue
            out.append(e)
        return out

    def _main_card(self, cfg, hardware):
        g = cfg["gpu"]
        idx = g[0] if isinstance(g, list) else g
        return next(c for c in hardware["gpus"] if c["index"] == idx)

    def assert_within_memory(self, mid, variant, hardware, cfg, opts=None):
        """Re-derive the VRAM/RAM budget from the catalog and assert the config never exceeds the fixture's free memory."""
        opts = opts or {}
        model = self.model(mid)
        t = model["tuning"]
        engine = model["engine"]
        card = self._main_card(cfg, hardware)
        free_vram = card["vram_free_gb"]
        free_ram = hardware["ram_free_gb"]
        args = cfg["args"]
        extras = self.applied_extras(model, variant, hardware, cfg, opts)
        extras_vram = sum(float((e.get("needs") or {}).get("vram_gb", 0) or 0) for e in extras)
        extras_ram = sum(float((e.get("needs") or {}).get("ram_gb", 0) or 0) for e in extras)
        vision_extra_vram = sum(float((e.get("needs") or {}).get("vram_gb", 0) or 0)
                                for e in extras if (e.get("adds") or {}).get("vision") == "sidecar")
        weights = float(variant["weights_gb"])
        msg = f"{mid}/{variant['id']} on {card['name']} free_vram={free_vram}"

        if engine == "ds41":
            ctx = int(_arg(args, "--ctx"))
            need = t["vram_base_gb"] + ctx * t["kv_bytes_per_token"]["fp4"] / GIB + t["vram_margin_gb"] + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            arena = int(_arg(args, "--arena-gib"))
            self.assertLessEqual(arena + t["ram_overhead_gb"] + extras_ram, free_ram + 1e-6, msg)
        elif engine == "ernie":
            ctx = int(_arg(args, "--ctx"))
            kv = _arg(args, "--kv-mla", "f16")
            need = t["vram_base_gb"] + ctx * t["kv_bytes_per_token"][kv] / GIB + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            arena = int(_arg(args, "--arena-gib"))
            self.assertLessEqual(arena + t["ram_overhead_gb"] + extras_ram, free_ram + 1e-6, msg)
        elif engine == "hy4":
            ctx = int(_arg(args, "--max-context"))
            kv = t["kv_default"]
            need = t["vram_base_gb"] + ctx * t["kv_bytes_per_token"][kv] / GIB + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            self.assertLessEqual(t["ram_overhead_gb"] + extras_ram, free_ram + 1e-6, msg)
        elif engine == "inkling":
            ctx = int(_arg(args, "--context"))
            kv = _arg(args, "--kv-type")
            kb = t["kv_bytes_per_token"][kv]
            kvis = _arg(args, "--kv-vram")
            kvis = int(kvis) if kvis is not None else None
            resident = min(ctx, kvis) if kvis else ctx
            low = hw.card_class(card["vram_total_gb"]) == "12"
            vision_vram = 0.6 if (cfg.get("vision", {}).get("in_engine") and not low) else 0.0
            budget = _arg(args, "--vram-budget-mib")
            host = (ctx - resident) * kb / GIB
            if budget is not None:
                # budget mode: the budget is TOTAL VRAM (non-expert weights + K/V + reserve + hot experts)
                budget_gib = int(budget) / 1024.0
                self.assertAlmostEqual(budget_gib, free_vram - extras_vram - 0.4, delta=0.01, msg=msg)
                self.assertLessEqual(budget_gib + extras_vram, free_vram + 1e-6, msg)
                kv_gib = resident * kb / GIB
                nonexp = float(t["nonexpert_gb"])
                reserve = 0.75
                self.assertGreaterEqual(budget_gib - nonexp - kv_gib - reserve, 0.09, msg)   # room for hot experts
                cold = max(0.0, weights - budget_gib + kv_gib + reserve)
                self.assertLessEqual(t["ram_base_gb"] + extras_ram + host + cold, free_ram + 1e-6, msg)
            else:
                need = weights + resident * kb / GIB + t["vram_overhead_gb"] + extras_vram + vision_vram
                self.assertLessEqual(need, free_vram + 1e-6, msg)
                self.assertLessEqual(t["ram_base_gb"] + extras_ram + host, free_ram + 1e-6, msg)
        elif engine == "dense":
            ctx = int(_arg(args, "--context"))
            kv = _arg(args, "--kv")
            kb = t["kv_bytes_per_token"][kv]
            res_arg = _arg(args, "--kv-resident")
            resident = int(res_arg) if res_arg is not None else ctx
            attn = int(t.get("full_attn_layers", 16))
            mtp = int(t.get("mtp_layers", 1))
            total = attn + mtp
            trunk_frac, mtp_frac = attn / total, mtp / total
            if res_arg is None:
                kv_vram = ctx * kb / GIB
                host = 0.0
            else:
                self.assertLess(resident, ctx, msg)
                frac = resident / ctx
                kv_vram = ctx * kb * (mtp_frac + trunk_frac * frac) / GIB
                host = ctx * kb * trunk_frac * (1.0 - frac) / GIB
            vgpu = bool(cfg.get("vision", {}).get("gpu"))
            add = extras_vram if vgpu else extras_vram - vision_extra_vram
            need = weights + kv_vram + t["vram_overhead_gb"] + add
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            self.assertLessEqual(t["ram_base_gb"] + extras_ram + host, free_ram + 1e-6, msg)
        elif engine == "glimmer":
            kb = t["kv_bytes_per_token"][_arg(args, "--kv-type")]
            need = weights + int(_arg(args, "--context")) * kb / GIB + t["vram_overhead_gb"] + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
        elif engine == "lfm3":
            ctx = int(_arg(args, "--context"))
            kv = t["kv_default"]
            kb = t["kv_bytes_per_token"][kv]
            need = weights + ctx * kb / GIB + t["vram_overhead_gb"] + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            self.assertLessEqual(t["ram_base_gb"] + extras_ram, free_ram + 1e-6, msg)
        elif engine == "strata":
            ctx = int(_arg(args, "--max-context"))
            kv = _arg(args, "--kv")
            kb = t["kv_bytes_per_token"][kv]
            resident = min(ctx, int(_arg(args, "--kv-resident", "32768") or 32768))
            if variant.get("dense_vram_gb") and weights + t["vram_overhead_gb"] + extras_vram > free_vram:
                weights = float(variant["dense_vram_gb"]) + float(t.get("min_expert_cache_gb", 2.0))   # hybrid
            need = weights + resident * kb / GIB + t["vram_overhead_gb"] + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            host = (ctx - resident) * kb / GIB
            arena = float(variant.get("arena_gib") or 0.0)
            self.assertLessEqual(t["ram_base_gb"] + arena + extras_ram + host, free_ram + 1e-6, msg)
        elif engine == "ada":
            ctx, kv = int(_arg(args, "--max-context")), _arg(args, "--kv")
            per = (t.get("per_class") or {}).get(hw.card_class(card["vram_total_gb"]), {})
            need = per.get("vram_base_gb", t["vram_base_gb"]) + ctx * t["kv_bytes_per_token"][kv] / GIB + extras_vram
            self.assertLessEqual(need, free_vram + 1e-6, msg)
            self.assertLessEqual(t["min_free_ram_gb"], free_ram + 1e-6, msg)
        else:
            self.fail(f"unhandled engine {engine}")


class DeepSeekTuneTests(TuneBase):
    def test_dual_card_config(self):
        m = self.model("deepseek")
        v = catalog.default_variant(m)
        cfg, lines = self.run_cfg("deepseek", HW_BOTH)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertEqual(cfg["gpu_order"], "as_given")
        args = cfg["args"]
        self.assertPathEqual(cfg["exe"], "/opt/xolotl/bin/ds41_generate")
        self.assertPathEqual(_arg(args, "-m"), "/models/deepseek/DeepSeek-V4.1-Flash-1214-XQ-EXL3-GGUF/V41-XQ-EXL3-1214.gguf")
        self.assertIn("--kv-fp4", args)
        self.assertEqual(_arg(args, "--ctx"), "524288")
        self.assertEqual(_arg(args, "--arena-gib"), "80")
        self.assertEqual(_arg(args, "--prompt-batch"), "32768")
        self.assertEqual(_arg(args, "--remote-device"), "1")
        self.assertIn("--vision", args)
        self.assertIn("--lora", args)          # uncensor LoRA extra (on by default)
        self.assertIn("--engram", args)
        self.assertIn("--engram-hot", args)
        self.assertEqual(cfg["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(cfg["env"]["STRATA_SERVE_DSPARK"], "/models/deepseek/DeepSeek-V4.1-Flash-1214-XQ-EXL3-GGUF/V41-MTP-Vision-1214.Q2_K.gguf")
        self.assertEqual(cfg["env"]["STRATA_REMOTE_HEAD"], "1")
        self.assertFalse(cfg["vision"]["gpu"])
        self.assertIn("context 512K", lines[0])
        self.assertIn("KV fp4", lines[0])
        self.assertIn("DSpark + vision on", lines[0])
        self.assertIn("uncensor LoRA on", lines[0])
        self.assert_within_memory("deepseek", v, HW_BOTH, cfg)

    def test_single_card_config(self):
        v = catalog.default_variant(self.model("deepseek"))
        cfg, _ = self.run_cfg("deepseek", HW_4090)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["gpu"], [0])
        self.assertNotIn("--remote-device", cfg["args"])
        self.assertEqual(_arg(cfg["args"], "--prompt-batch"), "12288")
        self.assertNotIn("STRATA_REMOTE_HEAD", cfg["env"])
        self.assert_within_memory("deepseek", v, HW_4090, cfg)

    def test_32gb_ram_refused(self):
        cfg, lines = self.run_cfg("deepseek", HW_LOW_RAM)
        self.assertIsNone(cfg)
        self.assertIn("RAM", lines[0])

    def test_3060_12gb_class(self):
        v = catalog.default_variant(self.model("deepseek"))
        cfg, lines = self.run_cfg("deepseek", HW_3060)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(_arg(args, "--ctx"), "524288")
        self.assertEqual(_arg(args, "--prompt-batch"), "4096")
        self.assertLess(int(_arg(args, "--arena-gib")), 80)
        self.assertNotIn("--remote-device", args)
        self.assertTrue(any("untested on 12 GB" in ln for ln in lines), lines)
        self.assertTrue(any("NVMe" in ln for ln in lines), lines)
        self.assert_within_memory("deepseek", v, HW_3060, cfg)

    def test_3060_32gb_ram_refused(self):
        low = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0, free=11.6)], ram_total=32.0, ram_free=27.0)
        cfg, lines = self.run_cfg("deepseek", low)
        self.assertIsNone(cfg)
        self.assertIn("48 GB RAM", lines[0])

    def test_extras_off(self):
        cfg, _ = self.run_cfg("deepseek", HW_BOTH, {"extras_off": ["uncensor-lora", "vision-dspark"]})
        self.assertNotIn("--lora", cfg["args"])
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("STRATA_SERVE_DSPARK", cfg["env"])
        self.assertNotIn("vision", cfg)
        cfg2, _ = self.run_cfg("deepseek", HW_BOTH, {"extras_off": True})
        self.assertNotIn("--vision", cfg2["args"])

    def test_external_engram_opts(self):
        cfg, lines = self.run_cfg("deepseek-1017", HW_BOTH,
                                  {"engram": ("/data/L1.gguf", "/data/L14.gguf")})
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--engram"), "/data/L1.gguf:/data/L14.gguf")
        self.assertFalse(any("engram: external" in line for line in lines))
        cfg2, lines2 = self.run_cfg("deepseek-1017", HW_BOTH)
        self.assertNotIn("--engram", cfg2["args"])
        self.assertTrue(any("engram: external" in line for line in lines2))

    def test_busy_4090_falls_back_to_3060_12gb(self):
        # a busy 4090 beside a free 3060: DeepSeek runs on the 12 GB class card (RAM-sized arena, prompt-batch 4096)
        v = catalog.default_variant(self.model("deepseek"))
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0), _card(1, "NVIDIA GeForce RTX 4090", 24.0, free=4.0)])
        cfg, lines = self.run_cfg("deepseek", busy)
        self.assertIsNotNone(cfg, lines)
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(_arg(cfg["args"], "--prompt-batch"), "4096")
        self.assert_within_memory("deepseek", v, busy, cfg)

    def test_busy_4090_alone_refused(self):
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=4.0)])
        cfg, lines = self.run_cfg("deepseek", busy)
        self.assertIsNone(cfg)
        self.assertIn("VRAM free", lines[0])

    def test_gsq_and_1017_exl3(self):
        for mid, rank in (("deepseek-gsq", "rank.bin"),
                          ("deepseek-1017-exl3", "rank-1017-v4.bin"),
                          ("deepseek-1017", os.path.join("v4", "rank-1017-v4.bin"))):
            cfg, _ = self.run_cfg(mid, HW_BOTH)
            self.assertIsNotNone(cfg, mid)
            self.assertTrue(_arg(cfg["args"], "--rank", "").endswith(rank), mid)


class AdaTuneTests(TuneBase):
    """Xolotl-Ada: RTX 40 main card, any RTX 30 / 40 as helper, the engine is its own server."""
    R4090 = {**_card(1, "NVIDIA GeForce RTX 4090", 24.0, free=23.3), "compute_cap": "8.9"}

    def helper(self, name, gb, cap, free=None):
        return {**_card(0, name, gb, free=free), "compute_cap": cap}

    def test_any_rtx_30_or_40_helps(self):
        for name, gb, cap in (("RTX 3060", 12.0, "8.6"), ("RTX 3090", 24.0, "8.6"), ("RTX 3070", 8.0, "8.6"),
                              ("RTX 4060 Ti", 16.0, "8.9"), ("RTX A6000", 48.0, "8.6")):
            for mid in ("nemochonk", "deepseek-ada"):
                cfg, lines = self.run_cfg(mid, make_hw([self.helper(name, gb, cap), self.R4090]))
                self.assertIsNotNone(cfg, lines)
                self.assertEqual(_arg(cfg["args"], "--gpu"), "1,0", name)          # the 4090 stays the main card
                self.assertEqual(_arg(cfg["args"], "--gpu-mode"), "peer")
                self.assertTrue(any("helper card: " + name in l for l in lines), lines)

    def test_no_helper_when_busy_or_another_kind(self):
        for h in (self.helper("RTX 3060", 12.0, "8.6", free=3.0), self.helper("RTX 5070", 12.0, "12.0"),
                  self.helper("RTX 2080 Ti", 11.0, "7.5")):
            cfg, lines = self.run_cfg("nemochonk", make_hw([h, self.R4090]))
            self.assertEqual(_arg(cfg["args"], "--gpu"), "1", h["name"])
            self.assertNotIn("--gpu-mode", cfg["args"])
            self.assertTrue(any("one card used" in l for l in lines), lines)

    def test_main_card_must_be_rtx_30_40_or_50(self):
        cfg, lines = self.run_cfg("deepseek-ada", make_hw([self.helper("RTX 2080 Ti", 24.0, "7.5")]))
        self.assertIsNone(cfg)
        self.assertIn("RTX 30", lines[0])
        cfg, lines = self.run_cfg("nemochonk", make_hw([self.helper("RTX 2080 Ti", 24.0, "7.5"), self.R4090]), {"card": 0})
        self.assertIsNone(cfg)
        self.assertIn("cannot be the main card", lines[0])
        cfg, _ = self.run_cfg("deepseek-ada", make_hw([self.helper("RTX 3090", 24.0, "8.6")]))
        self.assertIsNotNone(cfg)

    def test_args_extras_and_memory(self):
        cfg, _ = self.run_cfg("deepseek-ada", HW_4090)
        a = cfg["args"]
        self.assertTrue(cfg["direct"])
        self.assertEqual(a[0], "serve")
        self.assertPathEqual(a[1], "/models/deepseek-ada/DeepSeek-V4.1-Flash-1214-XQ-EXL3.xolotl")
        self.assertEqual((_arg(a, "--max-context"), _arg(a, "--kv"), _arg(a, "--route-prior"), _arg(a, "--vision")),
                         ("524288", "fp8", "0.7", "dynamic"))
        self.assertEqual(_arg(a, "--ablate"), "/models/deepseek-ada/uncensor/ds41-1214.abl2")
        cfg, _ = self.run_cfg("deepseek-ada", HW_4090, {"extras_off": ["route-prior", "uncensor-switch", "vision"]})
        for flag in ("--route-prior", "--ablate", "--vision"):
            self.assertNotIn(flag, cfg["args"])
        cfg, lines = self.run_cfg("nemochonk", make_hw([self.R4090], ram_free=20.0))
        self.assertIsNone(cfg)
        self.assertIn("RAM free", lines[0])


class InklingTuneTests(TuneBase):
    def test_4090_xqt(self):
        v = catalog.default_variant(self.model("inkling-xqt"))
        cfg, lines = self.run_cfg("inkling-xqt", HW_4090)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["gpu"], 0)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertEqual(_arg(args, "--kv-type"), "k8v4")
        self.assertNotIn("--kv-vram", args)
        self.assertIn("--dspark", args)
        self.assertIn("--mmproj", args)
        self.assertNotIn("--vision-device", args)
        self.assertEqual(cfg["arch"], "inkling2_loop")
        self.assertEqual(cfg["vision"], {"in_engine": True, "max_tokens": 4096})
        self.assertEqual(cfg["env"]["XOLOTL_DSPARK_ADAPT"], "1")
        self.assertEqual(cfg["env"]["XOLOTL_INKLING_OVERRIDE"],
                         "/models/inkling-xqt/think-less/wsp-inkling-loop.gguf")
        self.assertIn("DSpark on", lines[0])
        self.assert_within_memory("inkling-xqt", v, HW_4090, cfg)

    def test_3060_xqt_spills_kv(self):
        v = catalog.default_variant(self.model("inkling-xqt"))
        cfg, lines = self.run_cfg("inkling-xqt", HW_3060)
        self.assertIsNotNone(cfg)
        g = cfg["gpu"]
        self.assertEqual(g if not isinstance(g, list) else g[0], 0)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--kv-vram"), "32768")
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertNotIn("--dspark", args)            # 12 GB: DSpark off
        self.assertEqual(_arg(args, "--vision-device"), "cpu")
        self.assertIn("--mmproj", args)
        self.assertEqual(cfg["env"]["XOLOTL_TQP_MMQ"], "1")
        self.assertNotIn("XOLOTL_DSPARK_ADAPT", cfg["env"])
        self.assertIn("DSpark off", lines[0])
        self.assert_within_memory("inkling-xqt", v, HW_3060, cfg)

    def test_3060_xqt_short_ctx_no_spill(self):
        cfg, _ = self.run_cfg("inkling-xqt", HW_3060, {"ctx": 65536})
        self.assertNotIn("--kv-vram", cfg["args"])
        self.assertEqual(_arg(cfg["args"], "--context"), "65536")

    def test_16gb_card_xqt(self):
        v = catalog.default_variant(self.model("inkling-xqt"))
        cfg, _ = self.run_cfg("inkling-xqt", HW_16GB)
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--kv-vram"), "32768")
        self.assert_within_memory("inkling-xqt", v, HW_16GB, cfg)

    def test_xq_12gb_budget_mode(self):
        v = catalog.default_variant(self.model("inkling"))
        cfg, lines = self.run_cfg("inkling", HW_3060)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertIn("--vram-budget-mib", args)
        self.assertEqual(int(_arg(args, "--vram-budget-mib")), int((12.0 - 0.4) * 1024))
        self.assertEqual(_arg(args, "--kv-vram"), "32768")
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertEqual(_arg(args, "--vision-device"), "cpu")
        self.assertNotIn("--dspark", args)
        self.assertTrue(any("experts split: hot in VRAM" in ln for ln in lines), lines)
        self.assertTrue(any("untested on 12 GB" in ln for ln in lines), lines)
        self.assert_within_memory("inkling", v, HW_3060, cfg)

    def test_xqt_4070_11_2gb_budget_mode(self):
        v = catalog.default_variant(self.model("inkling-xqt"))
        rig = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=32.0, ram_free=29.0)
        cfg, lines = self.run_cfg("inkling-xqt", rig)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertIn("--vram-budget-mib", args)
        self.assertEqual(int(_arg(args, "--vram-budget-mib")), int((11.2 - 0.4) * 1024))
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertTrue(any("experts split: hot in VRAM" in ln for ln in lines), lines)
        self.assert_within_memory("inkling-xqt", v, rig, cfg)

    def test_4090_both_cards_uses_4090(self):
        cfg, _ = self.run_cfg("inkling-xqt", HW_BOTH)
        g = cfg["gpu"]
        self.assertEqual(g if not isinstance(g, list) else g[0], 1)

    def test_xqt_on_4090_busy_falls_back_to_3060(self):
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0), _card(1, "NVIDIA GeForce RTX 4090", 24.0, free=3.0)])
        cfg, lines = self.run_cfg("inkling-xqt", busy)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["gpu"], 0)
        self.assertEqual(_arg(cfg["args"], "--kv-vram"), "32768")
        self.assertIn("3060", lines[0])

    def test_busy_card_keeps_512k_via_kv_vram(self):
        """A busy 24 GB card (16 GB free) keeps 512K on Inkling via --kv-vram instead of cutting ctx."""
        v = catalog.default_variant(self.model("inkling"))
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=16.0)])
        cfg, lines = self.run_cfg("inkling", busy)
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertEqual(_arg(args, "--kv-vram"), "32768")
        self.assertFalse(any("context reduced" in line for line in lines))
        self.assertIn("32K on the card, rest in RAM", lines[0])
        self.assert_within_memory("inkling", v, busy, cfg)

    def test_busy_card_8gb_free_cannot_hold_weights(self):
        """24 GB card with only 8 GB free is below Inkling's 12.98 GiB weights: no-fit with a reason, never a cut."""
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=8.0)])
        cfg, lines = self.run_cfg("inkling", busy)
        self.assertIsNone(cfg)
        self.assertIn("VRAM free", lines[0])
        self.assertIn("64K", lines[0])
        self.assertIn("free ~", lines[0])

    def test_busy_4090_xqt_spills_on_24gb_card(self):
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=14.0)])
        v = catalog.default_variant(self.model("inkling-xqt"))
        cfg, lines = self.run_cfg("inkling-xqt", busy)
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--context"), "524288")
        self.assertEqual(_arg(cfg["args"], "--kv-vram"), "32768")
        self.assert_within_memory("inkling-xqt", v, busy, cfg)

    def test_extras_off(self):
        cfg, _ = self.run_cfg("inkling-xqt", HW_4090,
                              {"extras_off": ["dspark-drafter", "vision-mmproj", "think-less"]})
        self.assertNotIn("--dspark", cfg["args"])
        self.assertNotIn("--mmproj", cfg["args"])
        self.assertNotIn("vision", cfg)
        self.assertNotIn("XOLOTL_INKLING_OVERRIDE", cfg["env"])


class DenseTuneTests(TuneBase):
    def test_4090_27b(self):
        v = catalog.default_variant(self.model("qwen3.8-27b"))
        cfg, lines = self.run_cfg("qwen3.8-27b", HW_4090)
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "262144")
        self.assertEqual(_arg(args, "--kv"), "k8v4")
        self.assertNotIn("--kv-resident", args)
        self.assertIn("--mtp", args)
        self.assertEqual(_arg(args, "--draft-max"), "3")
        self.assertIn("--ngram-chain", args)
        self.assertIn("--vision", args)
        self.assertEqual(_arg(args, "--lora"), "/models/qwen3.8-27b/think-less/qwen38-27b-concept-r1-lora.gguf")
        self.assertTrue(cfg["vision"]["gpu"])
        self.assertTrue(cfg["vision"]["mmproj"].endswith("mmproj-Qwen3.8-27B-BF16.gguf"))
        self.assertPathEqual(cfg["vision"]["exe"], "/opt/xolotl/bin/strata-vision")
        self.assertIn("KV k8v4", lines[0])
        self.assert_within_memory("qwen3.8-27b", v, HW_4090, cfg)

    def test_vision_falls_back_to_cpu(self):
        v = catalog.default_variant(self.model("qwen3.8-27b"))
        tight = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=20.0)])
        cfg, lines = self.run_cfg("qwen3.8-27b", tight)
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--context"), "262144")
        self.assertEqual(_arg(cfg["args"], "--kv"), "q4_0")
        self.assertFalse(cfg["vision"]["gpu"])
        self.assertTrue(any("CPU" in line for line in lines))
        self.assert_within_memory("qwen3.8-27b", v, tight, cfg)

    def test_kv_falls_back_to_q4_0(self):
        v = catalog.default_variant(self.model("qwen3.8-27b"))
        tight = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=14.45)])
        cfg, lines = self.run_cfg("qwen3.8-27b", tight)
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--kv"), "q4_0")
        self.assertEqual(_arg(cfg["args"], "--context"), "131072")
        self.assertEqual(_arg(cfg["args"], "--kv-resident"), "8192")
        self.assertTrue(any("context reduced" in line for line in lines))
        self.assertIn("8K on the card, rest in RAM", lines[0])
        self.assert_within_memory("qwen3.8-27b", v, tight, cfg)

    def test_residency_keeps_256k_before_cut(self):
        """15 GB free: k8v4 with --kv-resident keeps the full 256K context instead of shrinking it."""
        v = catalog.default_variant(self.model("qwen3.8-27b"))
        tight = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=15.0)])
        cfg, lines = self.run_cfg("qwen3.8-27b", tight)
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--context"), "262144")
        self.assertEqual(_arg(cfg["args"], "--kv"), "k8v4")
        self.assertEqual(_arg(cfg["args"], "--kv-resident"), "16384")
        self.assertFalse(any("context reduced" in line for line in lines))
        self.assert_within_memory("qwen3.8-27b", v, tight, cfg)

    def test_user_kv_and_ctx_overrides_honoured(self):
        cfg, _ = self.run_cfg("qwen3.8-27b", HW_4090, {"kv": "int8", "ctx": 131072})
        self.assertEqual(_arg(cfg["args"], "--kv"), "int8")
        self.assertEqual(_arg(cfg["args"], "--context"), "131072")
        cfg2, _ = self.run_cfg("qwen3.8-27b", HW_4090, {"ctx": 131072})
        self.assertEqual(_arg(cfg2["args"], "--kv"), "k8v4")

    def test_opt_in_extras(self):
        cfg, _ = self.run_cfg("qwen3.8-27b", HW_4090, {"extras_on": ["looped", "wsp-lora"]})
        self.assertEqual(_arg(cfg["args"], "--looped"), "/models/qwen3.8-27b/think-less/looped-v31-T3.gguf")
        self.assertIn("/models/qwen3.8-27b/think-less/wsp-swift27b-ours-r1-lora.gguf", cfg["args"])

    def test_12gb_card_refused(self):
        cfg, lines = self.run_cfg("qwen3.8-27b", HW_3060)
        self.assertIsNone(cfg)
        self.assertIn("no layer offload", lines[0])
        self.assertIn("Bonsai 2.5 27B", lines[0])

    def test_16gb_card_runs_with_kv_resident(self):
        v = catalog.default_variant(self.model("qwen3.8-27b"))
        cfg, lines = self.run_cfg("qwen3.8-27b", HW_16GB)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "262144")
        self.assertEqual(_arg(args, "--kv"), "k8v4")
        self.assertEqual(_arg(args, "--kv-resident"), "32768")
        self.assertFalse(cfg["vision"]["gpu"])       # vision on the CPU on a 16 GB card
        self.assert_within_memory("qwen3.8-27b", v, HW_16GB, cfg)


class StrataTuneTests(TuneBase):
    def test_qwen4_24gb(self):
        v = catalog.default_variant(self.model("qwen4"))
        cfg, lines = self.run_cfg("qwen4", HW_BOTH)
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertPathEqual(cfg["exe"], "/opt/xolotl/bin/strata")
        self.assertEqual(cfg["gpu"], 1)
        self.assertPathEqual(_arg(args, "--pack"), "/models/qwen4/pack")
        self.assertPathEqual(_arg(args, "--native"), "/models/qwen4/Qwen4-35B-A3B-XQ-24GB.gguf")
        self.assertPathEqual(_arg(args, "--ple-gguf"), "/models/qwen4/Qwen4-35B-A3B-XQ-24GB.gguf")
        self.assertPathEqual(_arg(args, "--expert-profile"), "/models/qwen4/qwen4exp-40x256.bin")
        self.assertEqual(_arg(args, "--max-context"), "1048576")
        self.assertEqual(_arg(args, "--kv"), "int8")
        self.assertEqual(_arg(args, "--kv-resident"), "32768")
        self.assertEqual(_arg(args, "--mtp"), "/models/qwen4/mtp-rt")
        self.assertEqual(_arg(args, "--abl-proj"), "/models/qwen4/Qwen4-35B-A3B-uncensor.abl2")
        self.assertEqual(cfg["env"]["XOLOTL_LORA_STACK"], "/models/qwen4/Qwen4-35B-A3B-Sparkle-Unbound-r64.lst")
        self.assertEqual(cfg["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertPathEqual(cfg["tokenizer"], "/models/qwen4/pack/tokenizer")
        self.assertTrue(cfg["fit_max_tokens"])
        self.assertIn("KV int8", lines[0])
        self.assertIn("32K on the card, rest in RAM", lines[0])
        self.assert_within_memory("qwen4", v, HW_BOTH, cfg)

    def test_qwen4_29gb_variant(self):
        v = catalog.variant_by_id(self.model("qwen4"), "xq-29gb")
        self.assertFalse(v["default"])
        cfg, _ = self.run_cfg("qwen4", HW_4090, variant="xq-29gb")
        self.assertPathEqual(_arg(cfg["args"], "--native"), "/models/qwen4/Qwen4-35B-A3B-XQ-29GB.gguf")
        self.assert_within_memory("qwen4", v, HW_4090, cfg)

    def test_qwen4_12gb_hybrid(self):
        # 20 Dec: a 12 GB card runs the XQ file with the experts in RAM (measured: RTX 3060 + 31 GB cap, 33-53 tok/s)
        cfg, lines = self.run_cfg("qwen4", HW_3060)
        self.assertIsNotNone(cfg, lines)
        self.assertTrue(any(line.startswith("hybrid:") for line in lines), lines)
        self.assertEqual(_arg(cfg["args"], "--max-context"), "1048576")   # 64 GB RAM: the K/V spill fits
        self.assertIn("--draft", cfg["args"])

    def test_qwen4_12gb_32gb_ram_cuts_context_not_the_arena(self):
        zac = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=31.8, ram_free=25.0)
        cfg, lines = self.run_cfg("qwen4", zac)
        self.assertIsNotNone(cfg, lines)
        self.assertLess(int(_arg(cfg["args"], "--max-context")), 524288)
        self.assertGreaterEqual(int(_arg(cfg["args"], "--max-context")), 131072)
        low = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=31.8, ram_free=20.0)
        cfg2, lines2 = self.run_cfg("qwen4", low)
        self.assertIsNone(cfg2)
        self.assertIn("expert arena", lines2[0])

    def test_qwen4_vram_tight_goes_hybrid(self):
        tight = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=21.0)])
        cfg, lines = self.run_cfg("qwen4", tight)
        self.assertIsNotNone(cfg, lines)
        self.assertTrue(any(line.startswith("hybrid:") for line in lines), lines)

    def test_qwen4_extras_off_and_overrides(self):
        cfg, _ = self.run_cfg("qwen4", HW_4090, {"extras_off": ["mtp", "uncensor-abl", "lora-stack"],
                                                 "ctx": 131072, "kv": "q4_0"})
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--abl-proj", cfg["args"])
        self.assertNotIn("XOLOTL_LORA_STACK", cfg["env"])
        self.assertEqual(_arg(cfg["args"], "--max-context"), "131072")
        self.assertEqual(_arg(cfg["args"], "--kv"), "q4_0")

    def test_qfn_pack_config(self):
        v = catalog.default_variant(self.model("qwen3.8-flash-next"))
        cfg, lines = self.run_cfg("qwen3.8-flash-next", HW_4090, {"data_dir": "/opt/xolotl/data"})
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertPathEqual(_arg(args, "--pack"), "/models/qwen3.8-flash-next/pack-qfn45")
        self.assertTrue(_arg(args, "--native").endswith("-00001-of-00002.gguf"))
        self.assertEqual(_arg(args, "--ple-io"), "direct")
        self.assertPathEqual(_arg(args, "--expert-profile"), "/opt/xolotl/data/expert-profile.bin")
        self.assertPathEqual(_arg(args, "--mtp"), "/opt/xolotl/data/mtp/rt")
        self.assertEqual(_arg(args, "--max-context"), "524288")
        self.assertEqual(_arg(args, "--kv"), "int8")
        self.assertEqual(_arg(args, "--kv-resident"), "32768")
        self.assertEqual(_arg(args, "--rope-scaling"), "yarn")
        self.assertEqual(_arg(args, "--rope-scale"), "2")
        self.assertEqual(_arg(args, "--yarn-orig-ctx"), "262144")
        self.assertIn("--control-vector-scaled", args)
        self.assertEqual(cfg["env"]["STRATA_ROUTE_RESIDENT"], "0.8")
        self.assertTrue(cfg["vram_elastic"])
        self.assertPathEqual(cfg["tokenizer"], "/models/qwen3.8-flash-next/pack-qfn45/tokenizer")
        self.assert_within_memory("qwen3.8-flash-next", v, HW_4090, cfg)

    def test_qfn_256k_no_yarn(self):
        cfg, _ = self.run_cfg("qwen3.8-flash-next", HW_4090, {"ctx": 262144})
        self.assertNotIn("--rope-scaling", cfg["args"])
        self.assertEqual(_arg(cfg["args"], "--max-context"), "262144")

    def test_qfn_ram_shortfall_reduces_ctx(self):
        v = catalog.default_variant(self.model("qwen3.8-flash-next"))
        h = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)], ram_free=44.5)
        cfg, lines = self.run_cfg("qwen3.8-flash-next", h, {"data_dir": "/opt/xolotl/data"})
        self.assertIsNotNone(cfg)
        self.assertEqual(_arg(cfg["args"], "--max-context"), "131072")
        self.assertEqual(_arg(cfg["args"], "--kv"), "k8v4")   # cheaper KV (b) before the ctx cut (d)
        self.assertTrue(any("context reduced" in line for line in lines))
        self.assert_within_memory("qwen3.8-flash-next", v, h, cfg)

    def test_qfn_32gb_ram_refused(self):
        cfg, lines = self.run_cfg("qwen3.8-flash-next", HW_LOW_RAM)
        self.assertIsNone(cfg)
        self.assertIn("RAM", lines[0])

    def test_qfn_12gb_class_64gb_ok(self):
        v = catalog.default_variant(self.model("qwen3.8-flash-next"))
        cfg, lines = self.run_cfg("qwen3.8-flash-next", HW_3060, {"data_dir": "/opt/xolotl/data"})
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--max-context"), "262144")
        self.assertEqual(_arg(args, "--kv"), "int8")
        self.assertEqual(_arg(args, "--kv-resident"), "32768")
        self.assertNotIn("--rope-scaling", args)     # native 256K, no yarn on 12 GB
        self.assertTrue(any(ln.startswith("hybrid:") for ln in lines), lines)
        self.assertTrue(any("all experts in RAM" in ln for ln in lines), lines)
        self.assert_within_memory("qwen3.8-flash-next", v, HW_3060, cfg)

    def test_qfn_12gb_class_32gb_ram_refused(self):
        rig = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=32.0, ram_free=29.0)
        cfg, lines = self.run_cfg("qwen3.8-flash-next", rig, {"data_dir": "/opt/xolotl/data"})
        self.assertIsNone(cfg)
        self.assertIn("56 GB RAM", lines[0])


class OtherEngineTuneTests(TuneBase):
    def test_lfm3(self):
        v = catalog.default_variant(self.model("lfm3"))
        cfg, _ = self.run_cfg("lfm3", HW_3060)
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertPathEqual(cfg["exe"], "/opt/xolotl/bin/xolotl-lfm3")
        self.assertEqual(_arg(args, "--context"), "131072")
        self.assertGreaterEqual(int(_arg(args, "--context")), 131072)
        self.assertEqual(_arg(args, "--kv-type"), "k8v4")
        self.assertEqual(_arg(args, "--ubatch"), "512")
        self.assertIn("--speech-mmproj", args)
        self.assertPathEqual(_arg(args, "--speech-exe"), "/opt/xolotl/bin/xolotl-lfm3-speech")
        self.assertTrue(cfg["vision"]["av"])
        self.assertPathEqual(cfg["vision"]["exe"], "/opt/xolotl/bin/xolotl-lfm3-vision")
        self.assertEqual(cfg["sampling"], {"temperature": 0.0, "top_p": 1.0, "top_k": 1})
        self.assert_within_memory("lfm3", v, HW_3060, cfg)
        cfg2, _ = self.run_cfg("lfm3", HW_3060, variant="xq-3.5")
        self.assertTrue(_arg(cfg2["args"], "--native").endswith("XQ-3.5-Uncensored.gguf"))
        cfg3, _ = self.run_cfg("lfm3", HW_3060, {"kv": "f16"})
        self.assertEqual(_arg(cfg3["args"], "--kv-type"), "f16")
        self.assertEqual(_arg(cfg3["args"], "--context"), "131072")

    def test_ernie_dual_and_single(self):
        v = catalog.default_variant(self.model("ernie"))
        cfg, _ = self.run_cfg("ernie", HW_BOTH, {"routes": "/models/ernie/routes.bin"})
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertPathEqual(cfg["exe"], "/opt/xolotl/bin/ernie_generate")
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertEqual(cfg["gpu_order"], "as_given")
        self.assertEqual(cfg["arch"], "ernie5_5")
        self.assertEqual(_arg(args, "--ctx"), "131072")
        self.assertEqual(_arg(args, "--kv-mla"), "q8_0")
        self.assertEqual(_arg(args, "--arena-gib"), "80")
        self.assertEqual(_arg(args, "--remote-device"), "1")
        self.assertIn("--vram-lru", args)
        self.assertEqual(_arg(args, "--rank-counts"), "/models/ernie/routes.bin")
        self.assert_within_memory("ernie", v, HW_BOTH, cfg)
        cfg2, _ = self.run_cfg("ernie", HW_4090)
        self.assertEqual(_arg(cfg2["args"], "--ctx"), "131072")
        self.assertNotIn("--remote-device", cfg2["args"])
        self.assertEqual(cfg2["gpu"], [0])
        self.assertNotIn("--rank-counts", cfg2["args"])

    def test_ernie_low_ram_refused(self):
        cfg, lines = self.run_cfg("ernie", HW_LOW_RAM)
        self.assertIsNone(cfg)
        self.assertIn("RAM", lines[0])

    def test_ernie_12gb_class_slots_auto(self):
        v = catalog.default_variant(self.model("ernie"))
        cfg, lines = self.run_cfg("ernie", HW_3060)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--slots"), "0")          # 0 = auto (the 2300 slots are sized for a 24 GB card)
        self.assertEqual(_arg(args, "--ctx"), "131072")
        self.assertEqual(cfg["gpu"], [0])
        self.assertNotIn("--remote-device", args)
        self.assertTrue(any("untested on 12 GB" in ln for ln in lines), lines)
        self.assert_within_memory("ernie", v, HW_3060, cfg)
        rig = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=32.0, ram_free=29.0)
        cfg2, lines2 = self.run_cfg("ernie", rig)
        self.assertIsNone(cfg2)
        self.assertIn("64 GB RAM", lines2[0])

    def test_hy4(self):
        v = catalog.default_variant(self.model("hy4"))
        cfg, lines = self.run_cfg("hy4", HW_BOTH, {"companion": "/models/hy4/Hy4-flash-Q3_K-00002-of-00002.gguf"})
        self.assertIsNotNone(cfg)
        args = cfg["args"]
        self.assertPathEqual(cfg["exe"], "/opt/xolotl/bin/xolotl-hy4")
        self.assertEqual(args.count("--gguf"), 2)
        self.assertEqual(_arg(args, "--max-context"), "65536")
        self.assertEqual(_arg(args, "--chunk"), "57600")
        self.assertEqual(_arg(args, "--spec-k"), "0")
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertIn("HY4F_TIER_DEVICE", cfg["env"])
        self.assertTrue(any("manual" in line for line in lines))
        self.assert_within_memory("hy4", v, HW_BOTH, cfg)

    def test_hy4_12gb_class(self):
        v = catalog.default_variant(self.model("hy4"))
        cfg, lines = self.run_cfg("hy4", HW_3060, {"companion": "/models/hy4/Hy4-flash-Q3-K-00002-of-00002.gguf"})
        self.assertIsNotNone(cfg, lines)
        self.assertEqual(_arg(cfg["args"], "--max-context"), "65536")
        self.assertTrue(any("untested on 12 GB" in ln for ln in lines), lines)
        self.assert_within_memory("hy4", v, HW_3060, cfg)
        rig = make_hw([_card(0, "NVIDIA GeForce RTX 4070", 12.0, free=11.2)], ram_total=32.0, ram_free=29.0)
        cfg2, lines2 = self.run_cfg("hy4", rig)
        self.assertIsNone(cfg2)
        self.assertIn("64 GB RAM", lines2[0])

    def test_glimmer_full_context_with_drafter_switch_and_video(self):
        cfg, lines = self.run_cfg("glimmer-1.5", HW_4090)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "524288")
        self.assertEqual(_arg(args, "--dflash-min-p"), "0.1")
        self.assertTrue(_arg(args, "--abl-proj").endswith("uncensor-switch.abl2"))
        self.assertEqual(cfg["video_pad"], "<|video|>")
        self.assertEqual(cfg["vision"]["video_mode"], "native")
        cfg, _ = self.run_cfg("glimmer-1.5", HW_3060)      # no offload path
        self.assertIsNone(cfg)


class BonsaiTuneTests(TuneBase):
    def test_12gb_ok_with_mtp(self):
        v = catalog.default_variant(self.model("bonsai-2.5-27b"))
        cfg, lines = self.run_cfg("bonsai-2.5-27b", HW_3060)
        self.assertIsNotNone(cfg, lines)
        args = cfg["args"]
        self.assertEqual(_arg(args, "--context"), "90112")
        self.assertEqual(_arg(args, "--kv"), "k8v4")
        self.assertIn("--mtp", args)
        self.assertEqual(_arg(args, "--draft-max"), "3")
        self.assertNotIn("--ngram-chain", args)
        self.assertIn("--vision", args)
        self.assertFalse(cfg["vision"]["gpu"])           # vision projector on the CPU on 12 GB
        self.assertEqual(_arg(args, "--lora"), "/models/bonsai-2.5-27b/uncensor-lora/Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf")
        self.assertEqual(_arg(args, "--lora-scale"), "1.25")
        self.assertIn("MTP on", lines[0])
        self.assert_within_memory("bonsai-2.5-27b", v, HW_3060, cfg)

    def test_4090_256k(self):
        v = catalog.default_variant(self.model("bonsai-2.5-27b"))
        cfg, lines = self.run_cfg("bonsai-2.5-27b", HW_4090)
        self.assertIsNotNone(cfg, lines)
        self.assertEqual(_arg(cfg["args"], "--context"), "262144")
        self.assertTrue(cfg["vision"]["gpu"])
        self.assert_within_memory("bonsai-2.5-27b", v, HW_4090, cfg)

    def test_16gb_card_ok(self):
        cfg, lines = self.run_cfg("bonsai-2.5-27b", HW_16GB)
        self.assertIsNotNone(cfg, lines)
        self.assertEqual(_arg(cfg["args"], "--context"), "90112")

    def test_16gb_32gb_ram_refused_on_12gb_class(self):
        rig = make_hw([_card(0, "NVIDIA GeForce RTX 4060 Ti 16GB", 16.0)], ram_total=8.0, ram_free=6.0)
        cfg, lines = self.run_cfg("bonsai-2.5-27b", rig)
        self.assertIsNone(cfg)
        self.assertIn("RAM", lines[0])


class TuneInvariantTests(TuneBase):
    def ctx_of(self, engine, args):
        flag = {"ds41": "--ctx", "ernie": "--ctx", "strata": "--max-context", "dense": "--context",
                "inkling": "--context", "glimmer": "--context", "lfm3": "--context",
                "hy4": "--max-context", "ada": "--max-context"}[engine]
        return int(_arg(args, flag))

    def test_all_models_all_fixtures_never_exceed_free_memory(self):
        """Every config we emit must fit the fixture's free VRAM and free RAM (or we must emit None with a reason)."""
        checked = 0
        for h in (HW_4090, HW_3060, HW_BOTH, HW_16GB, HW_LOW_RAM):
            for m in self.cat["models"]:
                for v in m.get("variants") or []:
                    opts = {"engine_dir": ENGINE_DIR, "port": 9000, "_files_dir": f"/models/{m['id']}"}
                    cfg, lines = tune.run_config(m, v, f"/models/{m['id']}", h, opts)
                    if cfg is None:
                        self.assertTrue(lines and lines[0].startswith("no:"), f"{m['id']}: {lines}")
                        continue
                    checked += 1
                    self.assert_within_memory(m["id"], v, h, cfg, opts)
                    # config shape required by serve.server
                    for key in ("exe", "args", "cwd", "tokenizer", "model_name", "port", "gpu", "sampling"):
                        self.assertIn(key, cfg, f"{m['id']} {key}")
                    self.assertTrue(all(isinstance(a, str) for a in cfg["args"]))
                    self.assertTrue(cfg["exe"].endswith(ENGINE_BIN[m["engine"]]))
                    self.assertIsInstance(cfg["port"], int)
                    idxs = [x.get("index") for x in h["gpus"]]
                    g = cfg["gpu"]
                    for gi in (g if isinstance(g, list) else [g]):
                        self.assertIn(gi, idxs)
                    self.assertFalse(any(p in str(cfg) for p in ("/home/mal", "/media/")))
                    # Mal's rule: default ctx is the model's max_ctx (or its per-class native ctx), never below
                    # the 64K floor; only when the fit itself cut it (RAM/VRAM) and it says so
                    ctx = self.ctx_of(m["engine"], cfg["args"])
                    card = self._main_card(cfg, h)
                    per = (m["tuning"].get("per_class") or {}).get(hw.card_class(card["vram_total_gb"]), {})
                    want_ctx = per.get("ctx") or m["tuning"]["max_ctx"]
                    if ctx != want_ctx:
                        self.assertTrue(any("context reduced" in line for line in lines),
                                        f"{m['id']} {v['id']} on {hw.classify(h)}: {ctx} without a reason: {lines}")
                    self.assertGreaterEqual(ctx, tune.MIN_CTX, f"{m['id']} {v['id']} ctx {ctx}")
        self.assertGreater(checked, 30)

    def test_no_config_below_floor_unless_min_ctx_lowers_it(self):
        tight = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=6.6)])
        m = self.model("deepseek")
        v = catalog.default_variant(m)
        cfg, lines = self.run_cfg("deepseek", tight)
        self.assertIsNone(cfg)
        self.assertIn("64K", lines[0])
        self.assertIn("free ~", lines[0])
        cfg2, _ = self.run_cfg("deepseek", tight, {"min_ctx": 16384})
        self.assertIsNotNone(cfg2)
        self.assertEqual(_arg(cfg2["args"], "--ctx"), "32768")
        self.assert_within_memory("deepseek", v, tight, cfg2, {"min_ctx": 16384})
        self.assertTrue(any("context reduced" in line for line in tune.run_config(
            m, v, "/models/deepseek", tight, {"engine_dir": ENGINE_DIR, "min_ctx": 16384})[1]))

    def test_ports_avoid_a_busy_port(self):
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy = s.getsockname()[1]
        try:
            p = tune._free_port(busy)
            self.assertNotEqual(p, busy)
            self.assertGreater(p, busy)
        finally:
            s.close()

    def test_explain_and_summary(self):
        plan = {"ctx": 524288, "kv": "fp4", "card": _card(1, "NVIDIA GeForce RTX 4090", 24.0, free=18.1),
                "extras": [{"id": "a", "label": "DSpark", "on": True},
                           {"id": "b", "label": "uncensor LoRA", "on": True}]}
        self.assertEqual(tune.explain(plan),
                         "context 512K (NVIDIA GeForce RTX 4090 24 GB card, 18.1 GB free) - KV fp4 - DSpark on - uncensor LoRA on")
        cfg, lines = self.run_cfg("deepseek", HW_BOTH)
        self.assertEqual(lines[0], tune.explain({
            "ctx": 524288, "kv": "fp4", "card": HW_BOTH["gpus"][1], "arena_gib": 80,
            "extras": [{"id": "vision-dspark", "label": "DSpark + vision", "on": True},
                       {"id": "uncensor-lora", "label": "uncensor LoRA", "on": True}]}))
        res_plan = {"ctx": 524288, "kv": "k8v4", "kv_vram": 32768,
                    "card": _card(1, "NVIDIA GeForce RTX 4090", 24.0, free=16.0),
                    "extras": [{"id": "a", "label": "DSpark", "on": True}]}
        self.assertEqual(tune.explain(res_plan),
                         "context 512K (NVIDIA GeForce RTX 4090 24 GB card, 16.0 GB free) - KV k8v4, "
                         "32K on the card, rest in RAM - DSpark on")
        cfg2, lines2 = self.run_cfg("inkling-xqt", HW_3060)
        self.assertIn("KV k8v4, 32K on the card, rest in RAM", lines2[0])

    def test_bad_kv_and_missing_engine_dir(self):
        with self.assertRaises(tune.TuneError):
            self.run_cfg("inkling-xqt", HW_4090, {"kv": "int4"})
        with self.assertRaises(tune.TuneError):
            tune.run_config(self.model("inkling-xqt"), None, "/models/inkling-xqt", HW_4090, {})

    def test_card_override(self):
        cfg, _ = self.run_cfg("inkling-xqt", HW_BOTH, {"card": 0})
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg["gpu"], 0)
        self.assertEqual(_arg(cfg["args"], "--kv-vram"), "32768")
        cfg2, _ = self.run_cfg("qwen4", HW_BOTH, {"card": 0})
        self.assertIsNotNone(cfg2)  # 3060 = 12 class: qwen4 runs hybrid (experts in RAM) since 20 Dec
        self.assertEqual(cfg2["gpu"], 0)

    def test_port_override(self):
        cfg, _ = self.run_cfg("qwen4", HW_4090, {"port": 9123})
        self.assertEqual(cfg["port"], 9123)


class HardwareProbeTests(unittest.TestCase):
    def test_probe_shape_never_crashes(self):
        p = hw.probe()
        for key in ("os", "cpu", "ram_total_gb", "ram_free_gb", "gpus", "cuda_driver", "disk"):
            self.assertIn(key, p)
        self.assertIn(p["os"], ("linux", "windows", "macos"))
        for g in p["gpus"]:
            for key in ("index", "name", "vram_total_gb", "vram_free_gb", "compute_cap", "pci_bus"):
                self.assertIn(key, g)
        self.assertIsInstance(hw.classify(p), str)

    def test_card_class_thresholds(self):
        self.assertEqual(hw.card_class(24.0), "24")
        self.assertEqual(hw.card_class(20.0), "24")
        self.assertEqual(hw.card_class(16.0), "12")
        self.assertEqual(hw.card_class(12.0), "12")
        self.assertEqual(hw.card_class(10.0), "12")
        self.assertEqual(hw.card_class(8.0), "12")
        self.assertEqual(hw.card_class(48.0), "24")
        self.assertIsNone(hw.card_class(2.0))
        self.assertIsNone(hw.card_class(None))

    def test_disk_for_temp_dir(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            info = hw.disk_for(d)
            self.assertIsNotNone(info)
            self.assertGreater(info["free_gb"], 0)
            self.assertIn(info["is_nvme"], (True, False, None))


if __name__ == "__main__":
    unittest.main()
