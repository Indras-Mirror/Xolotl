"""serve/test_prometheus.py - GET /metrics in the Prometheus text format (vLLM's names), against the mock engine.

    python -m unittest serve.test_prometheus -v
"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.prometheus import BUCKETS, Histogram, Latencies, render, wants_prometheus  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse(text):
    """{(name, labels): value} for every sample line; checks each family has HELP and TYPE first."""
    out, typed = {}, set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            assert line.split()[2] not in typed, f"two # TYPE lines for {line.split()[2]}"
            typed.add(line.split()[2])
            continue
        if line.startswith("#") or not line:
            continue
        m = re.fullmatch(r'([a-z0-9_:]+)\{([^}]*)\} (\S+)', line)
        assert m, f"not a sample line: {line!r}"
        name, labels, value = m.groups()
        family = re.sub(r"_(bucket|sum|count)$", "", name)
        assert name in typed or family in typed, f"{name} has no # TYPE"
        out[(name, labels)] = float(value)
    return out


class Units(unittest.TestCase):
    def test_who_gets_the_text(self):
        self.assertTrue(wants_prometheus("text/plain;version=0.0.4", ""))
        self.assertTrue(wants_prometheus("application/openmetrics-text;version=1.0.0", ""))
        self.assertTrue(wants_prometheus("", "format=prometheus"))
        self.assertFalse(wants_prometheus("application/json", ""))
        self.assertFalse(wants_prometheus("*/*", "requests=all"))

    def test_histograms_are_cumulative(self):
        lat = Latencies()
        lat.observe(0.3, 11, 1.0, 1.5)       # 10 gaps of 0.1 s
        lat.observe(None, 1, 0.0, 0.2)       # no first token, one token: no gap
        s = lat.snapshot()
        counts, total, n = s["itl"]
        self.assertEqual(n, 10)
        self.assertAlmostEqual(total, 1.0)
        self.assertEqual(counts[BUCKETS.index(0.1)], 10)
        self.assertEqual(counts[BUCKETS.index(0.08)], 0)
        self.assertEqual(s["ttft"][2], 1)
        self.assertEqual(s["e2e"][2], 2)
        self.assertEqual(counts, sorted(counts))

    def test_render_reads_the_server_record(self):
        m = {"engine": {"model": 'a "b"', "max_context": 1000},
             "live": {"state": "generating", "queued": 2, "prompt_tokens": 400, "generated": 100},
             "totals": {"requests": 3, "prompt_tokens": 900, "reused": 600, "output_tokens": 50,
                        "drafts_offered": 40, "drafts_accepted": 30}}
        got = parse(render(m, Latencies().snapshot()))
        lab = 'model_name="a \\"b\\""'
        self.assertEqual(got[("vllm:num_requests_running", lab)], 1)
        self.assertEqual(got[("vllm:num_requests_waiting", lab)], 2)
        self.assertEqual(got[("vllm:kv_cache_usage_perc", lab)], 0.5)
        self.assertEqual(got[("vllm:prefix_cache_hits_total", lab)], 600)
        self.assertEqual(got[("vllm:spec_decode_num_accepted_tokens_total", lab)], 30)
        self.assertEqual(got[("vllm:time_to_first_token_seconds_count", lab)], 0)

    def test_decoding_slots_count_as_generating(self):
        slots = [{"state": state} for state in ("idle", "reading", "decoding", "decoding")]
        got = parse(render({"live": {"slots": slots}}, {}))
        self.assertEqual({labels: n for (name, labels), n in got.items() if name == "strata:live_slots"}, {
            'model_name="strata",state="idle"': 1,
            'model_name="strata",state="reading"': 1,
            'model_name="strata",state="generating"': 2,
        })

    def test_strata_names_follow_the_json(self):
        m = {"engine": {"model": "m", "max_context": 1000},
             "live": {"state": "reading", "queued": 0, "prompt_read": 300, "prefill_tok_s_mean": 2500.0},
             "totals": {"requests": 1, "prompt_ms": 1500.0, "decode_ms": 2000.0},
             "requests": [{"hit_rate": 0.97, "decode_tok_s": 101.5}],
             "hardware": {"gpu_util": 40.0, "gpus": [{"index": 0, "util": 30.0, "mem_used": 1 << 30, "temp": 60},
                                                     {"index": 1, "util": 50.0, "mem_used": 2 << 30, "temp": 65}],
                          "cpu": 12.5, "ram_used": 8 << 30, "ram_total": 64 << 30}}
        got = parse(render(m, Latencies().snapshot()))
        lab = 'model_name="m"'
        self.assertEqual(got[("strata:live_state", lab + ',state="reading"')], 1)
        self.assertEqual(got[("strata:live_state", lab + ',state="generating"')], 0)
        self.assertEqual(got[("strata:live_prompt_read", lab)], 300)
        self.assertEqual(got[("strata:totals_decode_seconds_total", lab)], 2.0)
        self.assertEqual(got[("strata:last_hit_rate", lab)], 0.97)
        self.assertEqual(got[("strata:gpu_util", lab + ',gpu="1"')], 50)
        self.assertEqual(got[("strata:gpu_mem_used_bytes", lab + ',gpu="0"')], 1 << 30)
        self.assertNotIn(("strata:gpu_power_watts", lab + ',gpu="0"'), got)   # not measured: no sample
        self.assertEqual(got[("strata:ram_total_bytes", lab)], 64 << 30)

    def test_content_negotiation_handles_case_q_zero_and_exact_params(self):
        # Case-insensitive media types and query value
        self.assertTrue(wants_prometheus("TEXT/PLAIN; VERSION=0.0.4", ""))
        self.assertTrue(wants_prometheus("Application/OpenMetrics-Text; version=1.0.0", ""))
        self.assertTrue(wants_prometheus("application/json, text/plain; q=0.5", ""))
        self.assertTrue(wants_prometheus("", "requests=all&format=Prometheus"))
        self.assertTrue(wants_prometheus("", "?format=prometheus"))
        # Explicit q=0 rejections and substring false positives must stay JSON
        for accept, query in (
            ("text/plain;q=0", ""),
            ("text/plain; version=0.0.4; q=0.000, application/json", ""),
            ("application/openmetrics-text; q=0", ""),
            ("text/plain; q=notanumber", ""),
            ("application/x-text/plain", ""),
            ("application/vnd.openmetrics-foo", ""),
            ("text/plain-ish", ""),
            ("", "myformat=prometheus"),
            ("", "format=prometheus2"),
            ("", "note=format=prometheus"),
            ("text/plain", "format=json"),
        ):
            with self.subTest(accept=accept, query=query):
                self.assertFalse(wants_prometheus(accept, query))

    def test_histograms_reject_non_finite_negative_bool_and_overflow_samples(self):
        h = Histogram()
        h.observe(0.05)
        for bad_v, bad_times in (
            (float("nan"), 1),
            (float("inf"), 1),
            (float("-inf"), 1),
            (-0.25, 1),
            (True, 1),
            (False, 1),
            ("0.05", 1),
            (1e308, 2),
            (0.05, 0),
            (0.05, -3),
            (0.05, True),
            (0.05, 1.5),
        ):
            with self.subTest(v=bad_v, times=bad_times):
                h.observe(bad_v, bad_times)
        self.assertEqual(h.n, 1)
        self.assertAlmostEqual(h.sum, 0.05)
        self.assertEqual(h.counts[BUCKETS.index(0.06)], 1)
        self.assertEqual(h.counts[BUCKETS.index(0.04)], 0)

        lat = Latencies()
        lat.observe(0.2, 5, 0.4, 0.6)               # baseline valid request: 4 gaps of 0.1 s
        # Clock jump / corrupted timings must not poison sum or counts
        lat.observe(-0.5, 5, -0.2, float("nan"))
        lat.observe(float("inf"), True, 0.5, float("-inf"))
        lat.observe(None, 2.5, 0.5, 0.8)            # non-int output_tokens skips itl, keeps valid e2e
        lat.observe(None, 5, float("nan"), -1.0)
        s = lat.snapshot()
        self.assertEqual(s["ttft"][2], 1)
        self.assertAlmostEqual(s["ttft"][1], 0.2)
        self.assertEqual(s["itl"][2], 4)
        self.assertAlmostEqual(s["itl"][1], 0.4)
        self.assertEqual(s["e2e"][2], 2)
        self.assertAlmostEqual(s["e2e"][1], 1.4)

    def test_label_escaping_and_non_finite_metric_sanitization(self):
        m = {
            "engine": {"model": 'org\\m\nfake_metric 1\r\n"q"\rend', "max_context": -100},
            "live": {
                "state": "generating",
                "running": True,
                "queued": float("nan"),
                "waiting": float("inf"),
                "prompt_tokens": -50,
                "generated": float("nan"),
                "tok_s": float("nan"),
                "prefill_tok_s_mean": float("inf"),
                "prompt_read": True,
            },
            "totals": {
                "requests": float("nan"),
                "prompt_tokens": "bad",
                "output_tokens": True,
                "prompt_ms": float("inf"),
                "decode_ms": True,
            },
            "requests": [None],
            "hardware": {
                "gpus": [
                    "bad",
                    {"index": '0"\n1', "util": 42.0, "mem_used": float("nan"), "power": float("inf")},
                    {"util": 10.0},
                ],
                "cpu": float("nan"),
                "ram_used": 1024,
            },
        }
        text = render(m, {})
        got = parse(text)
        for sample_key, val in got.items():
            self.assertTrue(math.isfinite(val), f"non-finite sample {sample_key}: {val}")
        lab = 'model_name="org\\\\m\\nfake_metric 1\\n\\"q\\"\\nend"'
        self.assertEqual(got[("vllm:num_requests_running", lab)], 1)
        self.assertEqual(got[("vllm:num_requests_waiting", lab)], 0)
        self.assertEqual(got[("vllm:kv_cache_usage_perc", lab)], 0)
        self.assertEqual(got[("strata:live_tok_s", lab)], 0)
        self.assertEqual(got[("strata:live_prefill_tok_s_mean", lab)], 0)
        self.assertEqual(got[("strata:live_prompt_read", lab)], 0)
        self.assertEqual(got[("strata:totals_prompt_seconds_total", lab)], 0)
        self.assertEqual(got[("strata:totals_decode_seconds_total", lab)], 0)
        self.assertEqual(got[("strata:gpu_util", lab + ',gpu="0\\"\\n1"')], 42.0)
        self.assertEqual(got[("strata:gpu_util", lab + ',gpu="1"')], 10.0)
        self.assertNotIn(("strata:gpu_mem_used_bytes", lab + ',gpu="0\\"\\n1"'), got)
        self.assertNotIn(("strata:gpu_power_watts", lab + ',gpu="0\\"\\n1"'), got)
        self.assertNotIn(("strata:cpu", lab), got)
        self.assertEqual(got[("strata:ram_used_bytes", lab)], 1024)

    def test_kv_usage_clamps_negative_and_single_gpu_fallback_without_util(self):
        m = {
            "engine": {"model": "m", "max_context": 1000},
            "live": {"state": "generating", "prompt_tokens": -200, "generated": 0},
            "totals": {},
            "hardware": {
                "gpu_util": None,
                "gpu_mem_used": 4 << 30,
                "gpu_mem_total": 16 << 30,
                "gpu_temp": 55,
                "gpu_power": 120.5,
            },
        }
        got = parse(render(m, Latencies().snapshot()))
        lab = 'model_name="m"'
        self.assertEqual(got[("vllm:kv_cache_usage_perc", lab)], 0.0)
        self.assertNotIn(("strata:gpu_util", lab + ',gpu="0"'), got)
        self.assertEqual(got[("strata:gpu_mem_used_bytes", lab + ',gpu="0"')], 4 << 30)
        self.assertEqual(got[("strata:gpu_mem_total_bytes", lab + ',gpu="0"')], 16 << 30)
        self.assertEqual(got[("strata:gpu_temp_celsius", lab + ',gpu="0"')], 55)
        self.assertEqual(got[("strata:gpu_power_watts", lab + ',gpu="0"')], 120.5)


class Endpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path, accept):
        req = urllib.request.Request(self.base + path, headers={"Accept": accept})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.headers.get("Content-Type"), r.read().decode()

    def test_a_request_shows_in_both_formats(self):
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            usage = json.loads(r.read())["usage"]
        ctype, text = self.get("/metrics", "text/plain")
        self.assertTrue(ctype.startswith("text/plain"))
        got = {k[0]: v for k, v in parse(text).items()}
        self.assertGreaterEqual(got["vllm:request_success_total"], 1)
        self.assertGreaterEqual(got["vllm:generation_tokens_total"], usage["completion_tokens"])
        self.assertGreaterEqual(got["vllm:e2e_request_latency_seconds_count"], 1)
        ctype, text = self.get("/metrics", "application/json")
        self.assertTrue(ctype.startswith("application/json"))
        self.assertGreaterEqual(json.loads(text)["totals"]["requests"], 1)
        ctype, _ = self.get("/metrics?format=prometheus", "*/*")
        self.assertTrue(ctype.startswith("text/plain"))
        ctype, text = self.get("/metrics", "TEXT/PLAIN; version=0.0.4")
        self.assertTrue(ctype.startswith("text/plain"))
        parse(text)
        ctype, text = self.get("/metrics", "text/plain; q=0, application/json")
        self.assertTrue(ctype.startswith("application/json"))
        self.assertIn("totals", json.loads(text))
        ctype, text = self.get("/metrics?myformat=prometheus", "*/*")
        self.assertTrue(ctype.startswith("application/json"))
        self.assertIn("totals", json.loads(text))


class BatchEngine(MockEngine):
    """--batch as the server sees it: several requests generate at once, none waits for the control lines."""
    batch, waiting = 4, 0


class Batched(unittest.TestCase):
    def test_every_concurrent_request_is_counted(self):
        tok = ByteTokenizer()
        svc = Service(BatchEngine(tok, "</think>\n\n" + "y" * 40, max_context=4096, delay_s=0.02), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                               "max_tokens": 64}).encode()

            def ask():
                req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    r.read()

            threads = [threading.Thread(target=ask) for _ in range(3)]
            [t.start() for t in threads]
            time.sleep(0.4)                              # the three are generating
            req = urllib.request.Request(base + "/metrics", headers={"Accept": "text/plain"})
            with urllib.request.urlopen(req, timeout=30) as r:
                during = {k[0]: v for k, v in parse(r.read().decode()).items()}
            [t.join() for t in threads]
            with urllib.request.urlopen(req, timeout=30) as r:
                after = {k[0]: v for k, v in parse(r.read().decode()).items()}
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(during["vllm:num_requests_running"], 3)
        self.assertEqual(after["vllm:num_requests_running"], 0)
        self.assertEqual(after["vllm:request_success_total"], 3)      # each one, not only the last to finish
        self.assertEqual(after["vllm:e2e_request_latency_seconds_count"], 3)
        self.assertEqual(after["vllm:time_to_first_token_seconds_count"], 3)
        self.assertEqual(svc.metrics()["totals"]["requests"], 3)          # the JSON agrees


if __name__ == "__main__":
    unittest.main()
