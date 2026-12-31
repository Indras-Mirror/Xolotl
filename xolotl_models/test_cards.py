"""Tests for xolotl_models.cards: any card is placed by its memory and capability, none by its name."""
from __future__ import annotations

import unittest
from unittest import mock

from xolotl_models import cards, catalog, engines, hw, tune


def card(i, name, gb, cap, free=None):
    return {"index": i, "name": name, "vram_total_gb": float(gb), "vram_free_gb": float(gb) - 0.6 if free is None else free, "compute_cap": cap}


def pc(*gpus, ram=128.0, **more):
    return {"os": "linux", "cpu": {}, "ram_total_gb": ram, "ram_free_gb": ram - 6, "gpus": list(gpus), "cuda_driver": "595",
            "disk": {"path": "/m", "free_gb": 2000.0, "total_gb": 4000.0, "is_nvme": True}, **more}


R3060, R3070, R3090 = card(0, "RTX 3060", 12, "8.6"), card(0, "RTX 3070", 8, "8.6"), card(0, "RTX 3090", 24, "8.6")
R4070, R4080, R4090 = card(1, "RTX 4070", 12, "8.9"), card(1, "RTX 4080", 16, "8.9"), card(1, "RTX 4090", 24, "8.9")
R5070, R5090, A6000 = card(2, "RTX 5070 Ti", 16, "12.0"), card(2, "RTX 5090", 32, "12.0"), card(3, "RTX 6000 Ada", 48, "8.9")
R2080, G1080 = card(0, "RTX 2080 Ti", 11, "7.5"), card(4, "GTX 1080", 8, "6.1")


class PickTests(unittest.TestCase):
    def setUp(self):
        self.cat = catalog.load()

    def pick(self, mid, machine, **kw):
        m = catalog.model_by_id(mid, self.cat)
        return cards.pick(m, catalog.default_variant(m), machine, **kw)

    def names(self, mid, *gpus):
        got = self.pick(mid, pc(*gpus))
        return got["main"]["name"], (got["helper"] or {}).get("name")

    def test_any_second_card_helps_a_big_one(self):
        for helper in (R3060, R3070, R3090, R2080):
            self.assertEqual(self.names("deepseek", helper, R4090), ("RTX 4090", helper["name"]))
        self.assertEqual(self.names("deepseek", R3090, A6000), ("RTX 6000 Ada", "RTX 3090"))
        self.assertEqual(self.names("deepseek", G1080, R4090), ("RTX 4090", None))              # too old for the build
        self.assertEqual(self.names("deepseek", {**R3060, "vram_free_gb": 2.0}, R4090), ("RTX 4090", None))   # busy
        self.assertEqual(self.names("deepseek", R3060, card(1, "RTX 3060", 12, "8.6")), ("RTX 3060", None))   # no big main card

    def test_ada_main_and_helper_kinds(self):
        self.assertEqual(self.names("nemochonk", R3090, R4090), ("RTX 4090", "RTX 3090"))
        self.assertEqual(self.names("nemochonk", R3060, R5090), ("RTX 5090", "RTX 3060"))
        self.assertEqual(self.names("nemochonk", R4070, R5090), ("RTX 5090", "RTX 4070"))
        self.assertEqual(self.names("nemochonk", R4090, R5070), ("RTX 4090", None))             # an RTX 40 build has no kernels for an RTX 50 helper
        self.assertEqual(self.names("nemochonk", R4080, R5090)[0], "RTX 5090")                  # 20 GB and up before the kind
        self.assertEqual(self.names("nemochonk", R4080), ("RTX 4080", None))                    # 16 GB: memory decides, not a class
        self.assertEqual(self.names("nemochonk", R3090), ("RTX 3090", None))                    # Ampere (sm_86) runs as main card
        self.assertEqual(self.names("nemochonk", R3060), ("RTX 3060", None))                    # 12 GB: the experts in RAM
        for lone in (R2080, G1080):
            with self.assertRaisesRegex(cards.NoCards, "RTX 30, RTX 40 or RTX 50"):
                self.pick("nemochonk", pc(lone))
        with self.assertRaisesRegex(cards.NoCards, "20 GB"):
            self.pick("deepseek-ada", pc(R4080))

    def test_ada_main_card_does_not_change_with_what_is_busy(self):
        busy = {**R4090, "vram_free_gb": 3.0}
        self.assertEqual(self.names("nemochonk", busy, R5090)[0], "RTX 4090")
        self.assertEqual(cards.main_arch("ada", ["8.9", "12.0"]), "89")                          # built for the card that is picked

    def test_every_size_gets_something_and_never_too_much(self):
        for gb in (4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48, 96):
            for cap in ("7.5", "8.0", "8.6", "8.9", "12.0", "12.1", None):
                machine = pc(card(0, f"card {gb}", gb, cap))
                rows = catalog.models_for(machine, self.cat)
                self.assertTrue(any(r["verdict"] != "no" for r in rows), (gb, cap))
                for r in rows:
                    if r["verdict"] == "no":
                        continue
                    m = catalog.model_by_id(r["id"], self.cat)
                    cfg, lines = tune.run_config(m, None, "/m", machine, {"engine_dir": "/e"})
                    self.assertIsNotNone(cfg, (gb, cap, r["id"], r["reason"], lines))         # what is offered also starts

    def test_old_and_unknown_cards(self):
        with self.assertRaisesRegex(cards.NoCards, "RTX 20 or newer"):
            self.pick("lfm3", pc(G1080))
        self.assertEqual(self.names("lfm3", card(0, "Some new card", 24, None))[0], "Some new card")
        self.assertEqual(hw.compute_cap({"name": "NVIDIA GeForce RTX 2080 Ti"}), "7.5")

    def test_untested_is_said(self):
        m = catalog.model_by_id("glimmer-1.5", self.cat)
        self.assertIn("not tested on RTX 5090 yet", catalog.evaluate(m, pc(R5090))[1])
        self.assertNotIn("not tested", catalog.evaluate(m, pc(R4090))[1])
        _, lines = tune.run_config(m, None, "/m", pc(R5090), {"engine_dir": "/e"})
        self.assertTrue(any("has not been tested on RTX 5090" in l for l in lines))

    def test_other_makes_are_named(self):
        with self.assertRaisesRegex(cards.NoCards, "found AMD graphics 16 GB"):
            self.pick("lfm3", pc(other_gpus=[{"vendor": "AMD", "name": "AMD graphics 16 GB"}]))
        for v in ("AMD", "Intel", "Apple"):
            self.assertIn("setup.sh", hw.OTHER_SETUP[v])

    def test_the_drive_with_room_counts(self):
        m = catalog.model_by_id("deepseek", self.cat)
        full = {"path": "/home", "free_gb": 5.0, "total_gb": 100.0, "is_nvme": False}
        self.assertEqual(catalog.evaluate(m, {**pc(R4090), "disk": full})[0], "tight")
        drives = [{"root": "/a", "free_gb": 20.0, "kind": "nvme"}, {"root": "/b", "free_gb": 900.0, "kind": "nvme"}]
        self.assertEqual(catalog.evaluate(m, {**pc(R4090), "disk": full, "drives": drives})[0], "fits")


class BuildTests(unittest.TestCase):
    def test_ada_is_built_for_the_main_card(self):
        for caps, arch in ((["8.6", "8.9"], "89"), (["8.9", "12.0"], "89"), (["8.6", "12.0"], "120"), (["8.6"], "86"), ([86, 120], "120"), ([], "89")):
            self.assertEqual(cards.main_arch("ada", caps), arch, caps)
        cfg = engines.plan_build("ada", "120", "/src", "/b", os_name="linux")[0]
        self.assertTrue({"-DCMAKE_CUDA_ARCHITECTURES=120", "-DPEER_ADA=ON", "-DPEER_AMPERE=ON"} <= set(cfg), cfg)
        self.assertIsNone(cards.main_arch("ds41", ["8.6"]))

    def test_an_old_card_for_the_screens_does_not_stop_the_build(self):
        def gpus(*archs):
            return mock.patch.object(engines, "_detect_gpus", return_value=[{"name": "x", "arch": a, "compute_cap": ""} for a in archs])
        with gpus(61, 89, 86):
            self.assertEqual(engines.detect_archs(), [86, 89])
        with gpus(61):
            self.assertEqual(engines.detect_archs(), [61])


if __name__ == "__main__":
    unittest.main()
