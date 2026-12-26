"""Tests for xolotl_models.hub: what a repo may offer by itself, and what is refused.  No network."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xolotl_models import catalog, fetch, hub

REPO = "IndrasMirror/New-Model-XQ"


class HubTests(unittest.TestCase):
    def setUp(self):
        self.cat = catalog.load()

    def entry(self, base="glimmer-1.5", **over):
        e = copy.deepcopy(catalog.model_by_id(base, self.cat))
        e.pop("prepare", None)
        e.update(id="new-model", repo=REPO, name="New Model", **over)
        return e

    def errs(self, change=None, base="glimmer-1.5"):
        e = self.entry(base)
        if change:
            change(e)
        return hub.check_entry(e, REPO, self.cat)

    def test_every_built_in_shape_passes(self):
        for m in self.cat["models"]:
            if not m["repo"].startswith("IndrasMirror/"):
                continue
            e = copy.deepcopy(m)
            e["extras"] = [x for x in e["extras"] if not x.get("prepare") and not x.get("manual")]
            e.pop("prepare", None)
            self.assertEqual(hub.check_entry(e, m["repo"], self.cat), [], m["id"])

    def test_refused(self):
        v = lambda e: e["variants"][0]
        x = lambda e: e["extras"][0]
        bad = {
            "command": lambda e: e.update(prepare=[{"id": "x", "creates": "a", "cmd": ["sh", "-c", "id"]}]),
            "extra command": lambda e: x(e).update(prepare=[{"id": "x", "creates": "a", "cmd": ["sh"]}]),
            "unknown flag": lambda e: x(e)["adds"].update(args=["--log-file", "a"]),
            "flag of another engine": lambda e: x(e)["adds"].update(args=["--loop-adapter", "{dir}/a.gguf"]),
            "flag with value": lambda e: x(e)["adds"].update(args=["--ngram=8"]),
            "path outside": lambda e: x(e)["adds"].update(args=["--ngram", "{dir}/../../.bashrc"]),
            "absolute path": lambda e: x(e)["adds"].update(args=["--ngram", "/etc/passwd"]),
            "shell text": lambda e: x(e)["adds"].update(args=["--ngram", "8; rm -rf ~"]),
            "environment": lambda e: x(e)["adds"].update(env={"LD_PRELOAD": "{dir}/a.gguf"}),
            "tuning environment": lambda e: e["tuning"].update(env={"LD_PRELOAD": "a"}),
            "tuning path": lambda e: e["tuning"].update(tokenizer="../../x"),
            "file outside": lambda e: v(e)["files"].append("../x.gguf"),
            "program": lambda e: v(e)["files"].append("tools/run.py"),
            "pickle": lambda e: v(e)["files"].append("a.pt"),
            "windows path": lambda e: v(e)["files"].append("a\\b.gguf"),
            "another account": lambda e: x(e).update(repo="someone/else"),
            "another account's download": lambda e: x(e).update(downloads=[{"repo": "someone/else", "files": ["a.gguf"]}]),
            "download folder": lambda e: x(e).update(downloads=[{"repo": REPO, "subdir": "../a", "files": ["a.gguf"]}]),
            "not this repo": lambda e: e.update(repo="IndrasMirror/Other"),
            "id": lambda e: e.update(id="../x"),
            "engine": lambda e: e.update(engine="bash"),
            "unknown field": lambda e: e.update(run="x"),
            "schema": lambda e: v(e).pop("needs"),
            "types": lambda e: e.update(variants="x"),
        }
        self.assertEqual(self.errs(), [])
        for name, change in bad.items():
            self.assertTrue(self.errs(change), name)
        for junk in (None, 3, [], {}, {"engine": "ada"}, {"engine": "ada", "variants": [1], "extras": {}}):
            self.assertTrue(hub.check_entry(junk, REPO, self.cat), junk)

    def scan(self, repos, manifests):
        with mock.patch.object(hub, "repos", return_value=repos), mock.patch.object(hub, "manifest", side_effect=lambda r, t: manifests[r]):
            return hub.scan(self.cat)

    def test_scan(self):
        e = self.entry()
        files = [f for v in e["variants"] for f in v["files"]] + [hub.MANIFEST]
        known = catalog.model_by_id("lfm3", self.cat)["repo"]
        got = self.scan({REPO: files, "IndrasMirror/Bare": ["a.gguf"], known: ["x"]}, {REPO: [e]})
        self.assertEqual(([m["id"] for m in got["offered"]], got["missing"], got["listed"], got["refused"]),
                         (["new-model"], ["IndrasMirror/Bare"], [known], []))
        got = self.scan({REPO: [hub.MANIFEST]}, {REPO: [e]})
        self.assertIn("is not in the repo", got["refused"][0][1][0])
        parts = [f + ".part-01-of-02" for f in files[:-1]] + [hub.MANIFEST]
        self.assertEqual(len(self.scan({REPO: parts}, {REPO: [e]})["offered"]), 1)
        self.assertEqual(self.scan({REPO: files}, {REPO: [{**e, "id": "lfm3"}]})["offered"], [])      # built in wins

    def test_cache_is_checked_again_and_texts_are_cleaned(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "s" / "hub.json"
            self.assertIs(hub.merged(self.cat, c), self.cat)
            e = self.entry(about="hi\x1b[2J there")
            with mock.patch.object(hub, "scan", return_value={"offered": [e]}):
                with mock.patch.dict("os.environ", {"XOLOTL_HUB": "1"}):
                    self.assertIsNone(hub.refresh(self.cat, c))
            m = catalog.model_by_id("new-model", hub.merged(self.cat, c))
            self.assertEqual((m["about"], m["from_hub"]), ("hi[2J there", True))
            self.assertIsNone(catalog.model_by_id("new-model", self.cat))
            evil = {**e, "prepare": [{"id": "x", "creates": "a", "cmd": ["sh"]}]}
            c.write_text(json.dumps({"models": [evil, 7, {"id": 3}]}))
            self.assertEqual(len(hub.merged(self.cat, c)["models"]), len(self.cat["models"]))
            c.write_text("{")
            self.assertIs(hub.merged(self.cat, c), self.cat)

    def test_no_network_keeps_the_old_list(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"XOLOTL_HUB": "1"}):
            c = Path(d) / "hub.json"
            c.write_text(json.dumps({"models": [self.entry()]}))
            with mock.patch.object(fetch, "_open", side_effect=OSError("no route")):
                self.assertIn("no route", hub.refresh(self.cat, c))
            self.assertIsNotNone(catalog.model_by_id("new-model", hub.merged(self.cat, c)))

    def test_too_old(self):
        with mock.patch.object(hub.subprocess, "run", return_value=mock.Mock(stdout="2026-12-24\n")):
            self.assertIn("xolotl update", hub.too_old({"name": "N", "needs_xolotl": "2027-01-05"}, Path("/x")))
            self.assertIsNone(hub.too_old({"name": "N", "needs_xolotl": "2026-12-24"}, Path("/x")))
            self.assertIsNone(hub.too_old({"name": "N"}, Path("/x")))

    def test_draft_drops_the_main_file_size_of_the_template(self):
        near = catalog.model_by_id("deepseek", self.cat)
        catalog.default_variant(near)["model_file_bytes"] = 10**9
        files = {"new.gguf": {"size": 5 * 10**9}}
        with mock.patch.object(fetch, "repo_files", return_value=("c", files)):
            entry, _ = hub.draft(near["repo"] + "-v2", self.cat)
        variant = catalog.default_variant(entry)
        self.assertEqual(variant["model_file"], "new.gguf")
        self.assertNotIn("model_file_bytes", variant)

    def test_draft_passes_its_own_check(self):
        near = catalog.model_by_id("nemochonk", self.cat)
        files = {f: {"size": 5 * 10**9, "sha256": None} for f in catalog.default_variant(near)["files"]}
        with mock.patch.object(fetch, "repo_files", return_value=("c", files)):
            e, todo = hub.draft("IndrasMirror/NemoChonk-Nano-95B-A7B-v2-XQ-EXL3")
        self.assertEqual((e["engine"], hub.check_entry(e, e["repo"], self.cat)), ("ada", []))
        self.assertIn("nemochonk", todo[0])


if __name__ == "__main__":
    unittest.main()
