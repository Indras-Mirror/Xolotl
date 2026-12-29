"""Tests for xolotl_models.prepare (one-time build steps) and the OpenCode provider writer in xolotl_models.cli."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from xolotl_models import catalog, cli, prepare


MODEL = {"id": "m", "prepare": [{"id": "pack", "why": "w", "creates": "{dir}/pack/ok",
                                 "cmd": ["{python}", "-c", "x", "{dir}/{model_file}"]}],
         "extras": [{"id": "df2", "prepare": [{"id": "df2-pack", "creates": "{dir}/d/p.pack", "cmd": ["{src}/tool"]}]},
                    {"id": "off", "prepare": [{"id": "never", "creates": "{dir}/never", "cmd": ["false"]}]}]}
VARIANT = {"id": "v", "model_file": "m.gguf"}


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pending_renders_and_skips_done_steps(self):
        todo = prepare.pending(MODEL, VARIANT, self.dir, ["df2"], src_dir="/src")
        self.assertEqual([s["id"] for s in todo], ["pack", "df2-pack"])
        self.assertEqual(Path(todo[0]["cmd"][-1]), self.dir / "m.gguf")
        self.assertEqual(todo[1]["cmd"], ["/src/tool"])
        (self.dir / "pack").mkdir()
        (self.dir / "pack" / "ok").write_text("x")
        self.assertEqual([s["id"] for s in prepare.pending(MODEL, VARIANT, self.dir, ["df2"], src_dir="/src")],
                         ["df2-pack"])

    def test_ensure_runs_in_order_and_checks_the_artefact(self):
        ran = []

        def runner(cmd, env):
            ran.append(cmd)
            if cmd[0].endswith("tool"):
                (self.dir / "d").mkdir(exist_ok=True)
                (self.dir / "d" / "p.pack").write_text("x")
            else:
                (self.dir / "pack").mkdir(exist_ok=True)
                (self.dir / "pack" / "ok").write_text("x")
            return 0

        n = prepare.ensure(MODEL, VARIANT, self.dir, ["df2"], say=lambda s: None, src_dir="/src", runner=runner)
        self.assertEqual(n, 2)
        self.assertEqual(prepare.ensure(MODEL, VARIANT, self.dir, ["df2"], say=lambda s: None, src_dir="/src",
                                        runner=runner), 0)
        self.assertEqual(len(ran), 2)

    def test_failed_step_raises_and_removes_partial_output(self):
        def runner(cmd, env):
            (self.dir / "pack").mkdir(exist_ok=True)
            (self.dir / "pack" / "ok").write_text("half")
            return 3

        with self.assertRaises(prepare.PrepareError):
            prepare.ensure(MODEL, VARIANT, self.dir, [], say=lambda s: None, src_dir="/src", runner=runner)
        self.assertFalse((self.dir / "pack" / "ok").exists())

    def test_catalog_qwen4_steps_point_at_real_tools(self):
        src = Path(__file__).resolve().parent.parent
        for mid in ("qwen4",):
            m = catalog.model_by_id(mid, catalog.load())
            for st in prepare.pending(m, catalog.default_variant(m), "/models/x", ["dflash2-drafter"], src_dir=src):
                tool = next(c for c in st["cmd"] if c.endswith(".py"))
                self.assertTrue(Path(tool).is_file(), tool)


class ScanTests(unittest.TestCase):
    def test_match_the_main_file_separately_from_the_bundle(self):
        from xolotl_models import scan
        variant = {"id": "v", "model_file": "pack/model.gguf", "model_file_bytes": 4, "size_gb": 258.1}
        cat = {"models": [{"id": "m", "variants": [variant]}]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "pack").mkdir()
            main = root / variant["model_file"]
            main.write_bytes(b"abc")
            self.assertEqual(scan.find_existing(cat, roots=[(root, 1)]), [])
            main.write_bytes(b"abcd")
            hits = scan.find_existing(cat, roots=[(root, 1)])
            self.assertEqual([hit["dir"] for hit in hits], [str(root)])

    def test_finds_by_name_and_size_and_skips_wrong_size(self):
        from xolotl_models import scan
        cat = {"models": [{"id": "m", "variants": [{"id": "v", "model_file": "Big.gguf", "size_gb": 2.0}]}]}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a" / "b").mkdir(parents=True)
            with open(Path(d) / "a" / "b" / "Big.gguf", "wb") as f:     # sparse: 2 GB of size, no disk
                f.truncate(2_000_000_000)
            (Path(d) / "c").mkdir()
            (Path(d) / "c" / "big.gguf").write_bytes(b"x" * 10)        # same name, wrong size (partial / old)
            hits = scan.find_existing(cat, budget_s=5, roots=[(Path(d), 4)])
            self.assertEqual([h["dir"] for h in hits], [str(Path(d) / "a" / "b")])
            self.assertEqual(scan.find_for(cat["models"][0], cat["models"][0]["variants"][0], hits)["variant"], "v")


class OpenCodeTests(unittest.TestCase):
    def test_merge_keeps_other_providers_and_strips_jsonc(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "opencode.json"
            p.write_text('{\n  // my config\n  "theme": "x",\n  "provider": {"other": {"npm": "y"},},\n}\n')
            bak = cli.write_opencode(p, "Qwen4-35B-A3B-Xolotl", 8164, 393216, make_default=True)
            data = json.loads(p.read_text())
            self.assertEqual(data["theme"], "x")
            self.assertIn("other", data["provider"])
            x = data["provider"]["xolotl"]
            self.assertEqual(x["options"]["baseURL"], "http://127.0.0.1:8164/v1")
            self.assertEqual(x["models"]["Qwen4-35B-A3B-Xolotl"]["limit"]["context"], 393216)
            self.assertEqual(data["model"], "xolotl/Qwen4-35B-A3B-Xolotl")
            self.assertTrue(bak and bak.exists())
            cli.write_opencode(p, "Other-Model", 8200, 131072)
            data = json.loads(p.read_text())
            self.assertEqual(set(data["provider"]["xolotl"]["models"]), {"Qwen4-35B-A3B-Xolotl", "Other-Model"})

    def test_add_model_keeps_provider_settings(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "opencode.json"
            provider = {"blacklist": ["unused"], "options": {"timeout": False},
                        "models": {"First": {"name": "First model"}}}
            p.write_text(json.dumps({"provider": {"xolotl": provider}}))
            cli.write_opencode(p, "Second", 8164, 8192)
            saved = json.loads(p.read_text())["provider"]["xolotl"]
            self.assertIs(saved["options"]["timeout"], False)
            self.assertEqual(saved["blacklist"], ["unused"])
            self.assertEqual(saved["models"]["First"], provider["models"]["First"])
            self.assertIn("Second", saved["models"])

    def test_retune_keeps_model_settings_and_updates_generated_limits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "opencode.json"
            provider = cli.opencode_entry("Demo", 8164, 8192)
            model = provider["models"]["Demo"]
            model["limit"]["input"] = 6000
            model["options"] = {"topP": 0.9}
            p.write_text(json.dumps({"provider": {"xolotl": provider}}))
            cli.write_opencode(p, "Demo", 8200, 16384)
            saved = json.loads(p.read_text())["provider"]["xolotl"]
            self.assertEqual(saved["options"]["baseURL"], "http://127.0.0.1:8200/v1")
            updated = saved["models"]["Demo"]
            self.assertEqual(updated["limit"], {"context": 16384, "output": 8192, "input": 6000})
            self.assertEqual(updated["options"], model["options"])

    def test_merge_preserves_commas_in_prompt_strings(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "opencode.json"
            prompt = 'Match "[0-9]{2,}" and keep the comma in [1, 2, ]'
            p.write_text('{"agent": {"build": {"prompt": ' + json.dumps(prompt) + ', /* end */ }},\n}\n')
            cli.write_opencode(p, "Demo", 8164, 8192)
            data = json.loads(p.read_text())
            self.assertEqual(data["agent"]["build"]["prompt"], prompt)
            self.assertIn("Demo", data["provider"]["xolotl"]["models"])

    def test_config_path_env(self):
        self.assertEqual(cli.opencode_config_path({"OPENCODE_CONFIG": "/x/y.json"}), Path("/x/y.json"))
        if os.name != "nt":
            self.assertEqual(cli.opencode_config_path({"XDG_CONFIG_HOME": "/c"}), Path("/c/opencode/opencode.json"))


if __name__ == "__main__":
    unittest.main()
