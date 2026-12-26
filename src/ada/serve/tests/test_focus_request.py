"""`focus` in a request: the strength of the loaded steering file for that answer. It reaches the engine as `steer=`."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve.config import checked_sampling
from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_lines import request_err
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class Focus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "ok")
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, **body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            c.request("POST", path, json.dumps({"model": self.svc.model, "messages": [{"role": "user", "content": "hi"}],
                                                "max_tokens": 8, **body}), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def test_it_reaches_the_engine(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            for asked, key in ((False, " steer=0"), (True, " steer=1"), (0.62, " steer=0.62"), (0, " steer=0.0"), (None, None)):
                status, body = self.post(path, **({} if asked is None else {"focus": asked}))
                self.assertEqual(status, 200, body)
                keys = ProcessEngine.sampling_keys(self.engine.requests[-1][1])
                self.assertEqual([k for k in keys.split() if k.startswith("steer=")], [key.strip()] if key else [], (path, asked))

    def test_a_bad_value_is_refused(self):
        for bad in (-1, 2.5, "strong", [1]):
            with self.assertRaisesRegex(ValueError, "focus"):
                checked_sampling({"focus": bad})
        status, body = self.post("/v1/chat/completions", focus="strong")
        self.assertEqual(status, 400)
        self.assertIn("focus: expected", body)

    def test_no_loaded_file_is_the_requests_fault(self):
        err = request_err("focus: the engine was started without a steering file (XOLOTL_STEER)")
        self.assertNotIsInstance(err, EngineError)      # a 400, not a 500


if __name__ == "__main__":
    unittest.main()
