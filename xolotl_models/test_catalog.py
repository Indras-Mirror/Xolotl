"""Tests for xolotl_models.catalog: schema validation, engine ids, fit verdicts on fixture hardware."""
from __future__ import annotations

import copy
import unittest

from xolotl_models import catalog, hw


def _card(index: int, name: str, total: float, free: float | None = None) -> dict:
    return {"index": index, "name": name, "vram_total_gb": total,
            "vram_free_gb": total if free is None else free, "compute_cap": "8.9", "pci_bus": f"00000000:0{index}:00.0"}


def _disk(free: float = 900.0, nvme: bool = True) -> dict:
    return {"path": "/mnt/nvme", "free_gb": free, "total_gb": 1000.0, "is_nvme": nvme}


def make_hw(gpus: list[dict], ram_total: float = 110.0, ram_free: float | None = None, disk: dict | None = None) -> dict:
    return {"os": "linux", "cpu": {"name": "AMD Ryzen 7 5700X", "cores": 16, "avx2": True, "avx512": False},
            "ram_total_gb": ram_total, "ram_free_gb": ram_total - 5.0 if ram_free is None else ram_free,
            "gpus": gpus, "cuda_driver": "595.91", "disk": disk if disk is not None else _disk()}


HW_4090 = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)])
HW_3060 = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0)], ram_total=64.0)
HW_BOTH = make_hw([_card(0, "NVIDIA GeForce RTX 3060", 12.0), _card(1, "NVIDIA GeForce RTX 4090", 24.0)])
HW_16GB = make_hw([_card(0, "NVIDIA GeForce RTX 4060 Ti 16GB", 16.0)], ram_total=32.0)
HW_CPU = make_hw([], ram_total=64.0)
HW_LOW_RAM = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)], ram_total=32.0)

ALL_REPOS = {
    "IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored",
    "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-EXL3-Uncensored",
    "IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored",
    "IndrasMirror/DeepSeek-V4.1-Flash-GSQ-Uncensored",
    "IndrasMirror/ERNIE-5.5-Flash-XQ-Uncensored",
    "IndrasMirror/ERNIE-5.5-Flash-XQT-Uncensored",
    "IndrasMirror/Hy4-flash-XQ-Uncensored",
    "IndrasMirror/Inkling-2-Mini-XQ-Uncensored",
    "IndrasMirror/Inkling-2-Mini-XQT-Uncensored",
    "IndrasMirror/LFM3-Omni-2B-XQ-Uncensored",
    "IndrasMirror/Qwen3.8-27B-Swift-1.5-XQ-Uncensored",
    "IndrasMirror/Qwen3.8-Flash-Next-Swift-1.5-XQ-Uncensored",
    "IndrasMirror/Qwen4-35B-A3B-XQ-Uncensored",
    "IndrasMirror/NemoChonk-Nano-95B-A7B-XQ-EXL3-Uncensored",
    "IndrasMirror/QuetzaCOaTl-3B-Instruct-Q8",
    "IndrasMirror/Swift-Qwen3.8-27B-Uncensored-W4A16",
    "IndrasMirror/Muse-Glimmer-1.5-30B-XQ-EXL3-Uncensored",
    "IndrasMirror/Qwen4-27B-XQ-Uncensored",
    "IndrasMirror/Qwen4-Flash-Next-XQ-Uncensored",
    "IndrasMirror/AmalgamationXL-V0.4",
    "IndrasMirror/AmalgamationXL-V2-X",
    "IndrasMirror/AmalgamationXL-V2-X-Tau-Lightning2",
}


class CatalogSchemaTests(unittest.TestCase):
    def setUp(self):
        self.cat = catalog.load()

    def test_validates_offline(self):
        self.assertEqual(catalog.validate(self.cat), [])

    def test_every_engine_id_known(self):
        used = {m["engine"] for m in self.cat["models"]}
        self.assertTrue(used <= set(catalog.ENGINES), used - set(catalog.ENGINES))
        self.assertEqual(used, set(catalog.ENGINES))  # every engine rule has at least one model

    def test_all_indrasmirror_repos_accounted_for(self):
        runnable = {m["repo"] for m in self.cat["models"]}
        excluded = {nr["repo"] for nr in self.cat["not_runnable"]}
        self.assertEqual(runnable & excluded, set())
        # every IndrasMirror repo is runnable or listed as not_runnable (third-party model repos may also be listed)
        self.assertTrue(ALL_REPOS <= (runnable | excluded), ALL_REPOS - (runnable | excluded))
        for nr in self.cat["not_runnable"]:
            self.assertTrue(nr["reason"].strip())

    def test_expected_models_present(self):
        ids = {m["id"] for m in self.cat["models"]}
        for want in ("deepseek", "deepseek-1017-exl3", "deepseek-1017", "deepseek-gsq",
                     "inkling", "inkling-xqt", "qwen4", "qwen3.8-27b", "qwen3.8-flash-next",
                     "lfm3", "ernie", "ernie-xqt", "hy4", "glimmer-1.5", "deepseek-ada", "nemochonk"):
            self.assertIn(want, ids)
        g = catalog.model_by_id("glimmer-1.5", self.cat)
        self.assertEqual(g["status"], "ready")
        self.assertIn("Muse-Glimmer-1.5-30B-XQ-EXL3-4.45.exl3/dense.exl3", catalog.default_variant(g)["files"])
        # Hy4 is manual (external companion shard)
        self.assertEqual(catalog.model_by_id("hy4", self.cat)["status"], "manual")

    def test_deepseek_1214_shape(self):
        m = catalog.model_by_id("deepseek", self.cat)
        self.assertEqual(m["engine"], "ds41")
        v = catalog.default_variant(m)
        d = "DeepSeek-V4.1-Flash-1214-XQ-EXL3-GGUF/"
        self.assertIn(d + "V41-XQ-EXL3-1214.gguf", v["files"])
        self.assertIn(d + "V41-XQ-EXL3-1214.exl3/experts.exl3", v["files"])
        self.assertGreaterEqual(v["needs"]["ram_gb"], 90)
        self.assertGreaterEqual(v["needs"]["vram_gb"], 20)
        self.assertIn("24+12", v["classes"])
        self.assertIn("fp4", m["tuning"]["kv_options"])
        ids = [e["id"] for e in m["extras"]]
        self.assertIn("uncensor-lora", ids)
        self.assertTrue(all(e["default"] for e in m["extras"]))

    def test_inkling_xqt_fits_12gb(self):
        m = catalog.model_by_id("inkling-xqt", self.cat)
        v = catalog.default_variant(m)
        self.assertIn("12", v["classes"])
        self.assertLessEqual(v["needs"]["vram_gb"], 12)
        self.assertEqual(m["tuning"]["per_class"]["12"]["kv_vram"], 32768)
        self.assertEqual(m["tuning"]["kv_vram"], 32768)

    def test_default_tuning_maximises_context(self):
        # Mal's rule: default ctx = max_ctx for every class, cheaper KV defaults; no low-context per-class picks
        expect = {
            "lfm3": ("k8v4", 131072),
            "ernie": ("q8_0", 131072),
            "ernie-xqt": ("q8_0", 131072),
            "qwen3.8-27b": ("k8v4", 262144),
            "qwen4": ("int8", 1048576),
            "inkling": ("k8v4", 524288),
            "inkling-xqt": ("k8v4", 524288),
        }
        for mid, (kv, ctx) in expect.items():
            t = catalog.model_by_id(mid, self.cat)["tuning"]
            self.assertEqual(t["kv_default"], kv, mid)
            self.assertEqual(t["max_ctx"], ctx, mid)
            for cls, pc in t["per_class"].items():
                if "ctx" in pc:
                    self.assertEqual(pc["ctx"], t["max_ctx"], f"{mid}/{cls}")
            self.assertIn("q8_0", catalog.model_by_id("ernie", self.cat)["tuning"]["kv_options"])
            if mid == "lfm3":
                self.assertIn("f16", t["kv_options"])   # f16 stays available as an option
        dense = catalog.model_by_id("qwen3.8-27b", self.cat)["tuning"]
        self.assertEqual(dense["full_attn_layers"], 16)
        self.assertEqual(dense["mtp_layers"], 1)

    def test_sizes_are_sane(self):
        deep = catalog.default_variant(catalog.model_by_id("deepseek", self.cat))
        self.assertGreater(deep["size_gb"], 200)
        self.assertLess(deep["size_gb"], 300)
        xqt = catalog.default_variant(catalog.model_by_id("inkling-xqt", self.cat))
        self.assertGreater(xqt["size_gb"], 9)
        self.assertLess(xqt["size_gb"], 13)
        q4 = catalog.default_variant(catalog.model_by_id("qwen4", self.cat))
        self.assertGreater(q4["size_gb"], 30)

    def test_no_private_paths_in_public_catalog(self):
        text = catalog.DEFAULT_PATH.read_text(encoding="utf-8")
        for needle in ("/home/mal", "/media/", "C:\\\\", ".quetza-data", "Team CX2"):
            self.assertNotIn(needle, text, needle)

    def test_bad_catalogs_are_rejected(self):
        def errs(mutate):
            c = copy.deepcopy(self.cat)
            mutate(c)
            return catalog.validate(c)

        def dup_id(c):
            c["models"][1]["id"] = c["models"][0]["id"]
        self.assertTrue(any("duplicate model id" in e for e in errs(dup_id)))

        def bad_engine(c):
            c["models"][0]["engine"] = "llama-server"
        self.assertTrue(any("unknown engine" in e for e in errs(bad_engine)))

        def bad_kv(c):
            c["models"][0]["tuning"]["kv_options"] = ["int8"]
        self.assertTrue(any("kv option" in e for e in errs(bad_kv)))

        def dup_variant(c):
            c["models"][0]["variants"].append(copy.deepcopy(c["models"][0]["variants"][0]))
        self.assertTrue(any("duplicate variant id" in e for e in errs(dup_variant)))

        def two_defaults(c):
            m = catalog.model_by_id("qwen4", c)
            for v in m["variants"]:
                v["default"] = True
        self.assertTrue(any("exactly one variant must be default" in e for e in errs(two_defaults)))

        def bad_extra(c):
            c["models"][0]["extras"][0]["default"] = "yes"
        self.assertTrue(any("default must be true/false" in e for e in errs(bad_extra)))

        def bad_per_class(c):
            c["models"][0]["tuning"]["per_class"]["99"] = {"ctx": 1024}
        self.assertTrue(any("not a class" in e for e in errs(bad_per_class)))

        def not_runnable_clash(c):
            c["not_runnable"].append({"repo": c["models"][0]["repo"], "reason": "x"})
        self.assertTrue(any("both runnable and not_runnable" in e for e in errs(not_runnable_clash)))


class CatalogFitTests(unittest.TestCase):
    def setUp(self):
        self.cat = catalog.load()

    def rows(self, hardware):
        return {r["id"]: r for r in catalog.models_for(hardware, self.cat)}

    def test_4090_alone(self):
        rows = self.rows(HW_4090)
        self.assertEqual(rows["deepseek"]["verdict"], "fits")
        self.assertEqual(rows["qwen4"]["verdict"], "fits")
        self.assertEqual(rows["inkling"]["verdict"], "fits")
        pick = catalog.default_pick(HW_4090, self.cat)
        self.assertEqual(pick["id"], "deepseek-ada")
        self.assertEqual(pick["verdict"], "fits")

    def test_3060_alone(self):
        rows = self.rows(HW_3060)
        self.assertEqual(rows["inkling-xqt"]["verdict"], "fits")
        self.assertEqual(rows["lfm3"]["verdict"], "fits")
        # 20 Dec: every model is selectable on the 12 GB class; RAM/NVMe-offload models are tight with a note
        self.assertEqual(rows["deepseek"]["verdict"], "tight")
        self.assertIn("card under 20 GB", rows["deepseek"]["reason"])
        self.assertIn("NVMe", rows["deepseek"]["reason"])
        self.assertEqual(rows["inkling"]["verdict"], "tight")
        self.assertIn("budget mode", rows["inkling"]["reason"])
        self.assertEqual(rows["qwen3.8-flash-next"]["verdict"], "tight")
        self.assertEqual(rows["bonsai-2.5-27b"]["verdict"], "fits")
        self.assertEqual(rows["qwen3.8-27b"]["verdict"], "no")      # dense engine has no layer offload
        self.assertIn("no layer offload", rows["qwen3.8-27b"]["reason"])
        self.assertIn("Bonsai 2.5 27B", rows["qwen3.8-27b"]["reason"])
        self.assertEqual(rows["qwen4"]["verdict"], "fits")   # hybrid since 20 Dec: experts in RAM, hot ones cached on the card
        self.assertEqual(catalog.default_pick(HW_3060, self.cat)["id"], "inkling-xqt")

    def test_4090_plus_3060_110gb(self):
        rows = self.rows(HW_BOTH)
        self.assertEqual(rows["deepseek"]["verdict"], "fits")
        self.assertIn("90 GB RAM", rows["deepseek"]["reason"])
        self.assertEqual(rows["ernie"]["verdict"], "fits")
        self.assertEqual(rows["qwen3.8-flash-next"]["verdict"], "fits")
        for mid in ("deepseek", "inkling", "inkling-xqt", "qwen4", "qwen3.8-27b", "ernie", "lfm3"):
            self.assertEqual(rows[mid]["verdict"], "fits", f"{mid}: {rows[mid]['reason']}")
        self.assertEqual(catalog.default_pick(HW_BOTH, self.cat)["id"], "deepseek-ada")

    def test_ada_packs_need_an_rtx_30_40_or_50_main_card(self):
        def card(i, name, gb, cap):
            return {**_card(i, name, gb), "compute_cap": cap}
        r2080, r3090, r5090 = (card(0, "NVIDIA GeForce RTX 2080 Ti", 24.0, "7.5"),
                               card(0, "NVIDIA GeForce RTX 3090", 24.0, "8.6"),
                               card(0, "NVIDIA GeForce RTX 5090", 32.0, "12.0"))
        for c in (r2080, {**r2080, "compute_cap": None}):        # None: an old driver, told by the card's name
            rows = self.rows(make_hw([c]))
            for mid in ("deepseek-ada", "nemochonk"):
                self.assertEqual(rows[mid]["verdict"], "no", f"{mid} on {c['name']}")
                self.assertIn("RTX 30", rows[mid]["reason"])
            self.assertEqual(rows["deepseek"]["verdict"], "fits")
            self.assertEqual(catalog.default_pick(make_hw([c]), self.cat)["id"], "deepseek")
        for c in (r3090, {**r3090, "compute_cap": None}):
            rows = self.rows(make_hw([c]))
            for mid in ("deepseek-ada", "nemochonk"):
                self.assertEqual(rows[mid]["verdict"], "fits", f"{mid} on {c['name']}")
        rows = self.rows(make_hw([r5090]))
        self.assertEqual(rows["nemochonk"]["verdict"], "fits")
        self.assertNotIn("not tested", rows["nemochonk"]["reason"])                               # an RTX 5090 ran the engine (#244)
        self.assertEqual(catalog.default_pick(make_hw([r5090]), self.cat)["id"], "deepseek-ada")
        both = self.rows(make_hw([r3090, card(1, "NVIDIA GeForce RTX 4090", 24.0, "8.9")]))
        self.assertEqual(both["nemochonk"]["verdict"], "fits")
        self.assertEqual(hw.compute_cap({"name": "NVIDIA RTX 6000 Ada Generation"}), "8.9")
        self.assertEqual(hw.compute_cap({"name": "NVIDIA GeForce GTX 1080 Ti"}), "6.1")
        self.assertIsNone(hw.compute_cap({"name": "Some card"}))

    def test_one_repo_for_two_engines_but_not_twice_for_one(self):
        cat = copy.deepcopy(self.cat)
        next(m for m in cat["models"] if m["id"] == "deepseek-ada")["engine"] = "ds41"
        self.assertTrue(any("duplicate repo" in e for e in catalog.validate(cat)))

    def test_16gb_card(self):
        rows = self.rows(HW_16GB)
        self.assertEqual(rows["inkling-xqt"]["verdict"], "fits")
        self.assertEqual(rows["inkling"]["verdict"], "tight")      # 16 GB: weights fit, K/V past 32K spills to RAM
        self.assertEqual(rows["deepseek"]["verdict"], "no")        # 32 GB RAM < 48 GB needed
        self.assertIn("RAM", rows["deepseek"]["reason"])
        self.assertEqual(rows["qwen3.8-27b"]["verdict"], "tight")  # 16 GB card: runs with --kv-resident
        self.assertEqual(catalog.default_pick(HW_16GB, self.cat)["id"], "inkling-xqt")

    def test_cpu_only(self):
        rows = self.rows(HW_CPU)
        self.assertTrue(all(r["verdict"] == "no" for r in rows.values()))
        self.assertIsNone(catalog.default_pick(HW_CPU, self.cat))
        self.assertEqual(hw.classify(HW_CPU), "cpu-only")

    def test_low_ram_32gb(self):
        rows = self.rows(HW_LOW_RAM)
        for mid in ("deepseek", "deepseek-1017", "deepseek-1017-exl3", "deepseek-gsq"):
            self.assertEqual(rows[mid]["verdict"], "no", mid)
            self.assertIn("RAM", rows[mid]["reason"])
        self.assertEqual(rows["ernie"]["verdict"], "no")
        pick = catalog.default_pick(HW_LOW_RAM, self.cat)
        self.assertIsNotNone(pick)
        self.assertEqual(pick["verdict"], "fits")
        self.assertLessEqual(catalog.model_by_id(pick["id"], self.cat)["variants"][0]["needs"]["ram_gb"], 32)

    def test_ranking_fits_before_tight_before_no(self):
        # 32 GB RAM + tiny disk: the RAM-light models become tight (disk), the RAM-heavy ones stay no
        tight_hw = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)], ram_total=32.0, disk=_disk(free=1.0))
        rows = catalog.models_for(tight_hw, self.cat)
        verdicts = [r["verdict"] for r in rows]
        order = {catalog.FITS: 0, catalog.TIGHT: 1, catalog.NO: 2}
        self.assertEqual(verdicts, sorted(verdicts, key=lambda v: order[v]))
        self.assertIn("tight", verdicts)
        self.assertIn("no", verdicts)
        self.assertIsNone(catalog.default_pick(tight_hw, self.cat))

    def test_disk_and_nvme_tight(self):
        no_nvme = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0)], disk=_disk(free=50.0, nvme=False))
        rows = self.rows(no_nvme)
        self.assertEqual(rows["deepseek"]["verdict"], "tight")
        self.assertIn("disk", rows["deepseek"]["reason"])
        self.assertEqual(rows["qwen3.8-27b"]["verdict"], "fits")  # does not need NVMe; 14 GB fits 50 GB

    def test_busy_card_is_tight(self):
        busy = make_hw([_card(0, "NVIDIA GeForce RTX 4090", 24.0, free=3.0)])
        rows = self.rows(busy)
        self.assertEqual(rows["deepseek"]["verdict"], "tight")
        self.assertIn("VRAM free", rows["deepseek"]["reason"])

    def test_hidden_models_skipped_unless_requested(self):
        cat = copy.deepcopy(self.cat)
        cat["models"].insert(0, {**catalog.model_by_id("lfm3", cat), "id": "secret", "hidden": True})
        self.assertNotIn("secret", {r["id"] for r in catalog.models_for(HW_4090, cat)})
        self.assertIn("secret", {r["id"] for r in catalog.models_for(HW_4090, cat, include_hidden=True)})
        self.assertNotEqual(catalog.default_pick(HW_4090, cat)["id"], "secret")
        self.assertIsNotNone(catalog.model_by_id("secret", cat))   # still reachable by id

    def test_hw_classify_and_tokens(self):
        self.assertEqual(hw.classify(HW_4090), "24")
        self.assertEqual(hw.classify(HW_3060), "12")
        self.assertEqual(hw.classify(HW_BOTH), "24+12")
        self.assertEqual(hw.classify(HW_16GB), "12")
        self.assertEqual(hw.class_tokens(HW_BOTH), {"12", "24", "24+12"})
        self.assertEqual(hw.classify({"gpus": []}), "cpu-only")


if __name__ == "__main__":
    unittest.main()
