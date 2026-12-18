"""serve/test_web_app.py - regression suite for serve/web/app.js markdown, SSE, tool replay, export, and health guards.

Runs serve/test_web_app.js with Node, without a GPU or server. Skipped without node.

    python -m unittest serve.test_web_app -v
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebAppInNode(unittest.TestCase):
    def test_markdown_sse_replay_export_and_health_guards(self):
        r = subprocess.run(
            [shutil.which("node"), str(Path(__file__).with_name("test_web_app.js"))],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
