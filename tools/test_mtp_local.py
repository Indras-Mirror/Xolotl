"""tools/mtp_local.py (a local safetensors checkpoint -> the mtp.* manifest) and tools/mtp_rt.py's widths-from-the-GGUF.

Every file is synthetic: a safetensors shard written by hand (header then data, BF16), and a tiny MTP GGUF with
Q2_0 experts whose widths differ from the module constants, so a width taken from the constants instead of the GGUF
fails the test.  No model, no GPU.

    python -m unittest discover -s tools -p test_mtp_local.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py          # noqa: E402
import mtp_local                        # noqa: E402

try:
    add_gguf_py()                       # llama.cpp's gguf-py: setup.py clones it; gguf_py() exits when absent
    from gguf import GGUFWriter, GGMLQuantizationType as Q, GGUFReader, quants
    import mtp_rt
except SystemExit:
    GGUF_PY = None
else:
    GGUF_PY = "found"


def require_gguf_py(test):
    """setUpClass for the classes that build GGUF fixtures: skip (not fail) on a checkout without llama.cpp."""
    @classmethod
    def setUpClass(cls):
        if GGUF_PY is None:
            raise unittest.SkipTest("llama.cpp's gguf-py not found: run setup.py (it clones llama.cpp into "
                                    "third_party/) or set STRATA_GGUF_PY")
    return setUpClass


def bf16(values) -> bytes:
    """float32 values as BF16 raw bytes, round-to-nearest-even (all values here are exactly representable)."""
    bits = np.asarray(values, np.float32).view(np.uint32)
    even = (bits >> 16) + ((bits & 0xFFFF) > 0x8000).astype(np.uint32)
    return even.astype(np.uint16).tobytes()


def shard(tensors, metadata=None) -> bytes:
    """A safetensors file: [u64 header length][JSON header][data].  tensors: (name, dtype, shape, raw bytes)."""
    header = {} if metadata is None else {"__metadata__": metadata}
    data = b""
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)             # safetensors pads the header; mtp_local ignores the pad either way
    return struct.pack("<Q", len(h)) + h + data


def run_main(module, argv):
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out, \
            contextlib.redirect_stderr(io.StringIO()) as err:
        rc = module.main()
    return rc, out.getvalue(), err.getvalue()


class MtpLocalTests(unittest.TestCase):
    def checkpoint(self, root: Path, files: dict, weight_map: dict) -> Path:
        model = root / "checkpoint"
        model.mkdir()
        for name, blob in files.items():
            (model / name).write_bytes(blob)
        (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        return model

    def test_manifest_and_raw_bytes_from_two_shards(self):
        a = bf16([[1.0, -2.0, 0.5], [0.25, 3.0, -4.0]])            # shape [2, 3]
        b = bf16([0.5, -0.5])                                       # one tensor name with "/" -> "_" in the file
        files = {
            "model-00001-of-00002.safetensors": shard([
                ("model.embed_tokens.weight", "F32", [2], b"\0" * 8),
                ("mtp.layers.0.self_attn.q_proj.weight", "BF16", [2, 3], a),
            ], metadata={"format": "pt"}),
            "model-00002-of-00002.safetensors": shard([
                ("mtp.layers.0/extra.weight", "BF16", [2], b),
            ]),
        }
        weight_map = {"model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                      "mtp.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                      "mtp.layers.0/extra.weight": "model-00002-of-00002.safetensors"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.checkpoint(root, files, weight_map)
            out = root / "mtp"
            rc, stdout, _ = run_main(mtp_local, ["mtp_local.py", "--model", str(model), "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("2 tensors ->", stdout)
            manifest = json.loads((out / "mtp-manifest.json").read_text())
            self.assertEqual([m["name"] for m in manifest],
                             ["mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0/extra.weight"])
            for m, raw, shape, shard_name in [
                    (manifest[0], a, [2, 3], "model-00001-of-00002.safetensors"),
                    (manifest[1], b, [2], "model-00002-of-00002.safetensors")]:
                self.assertEqual(m["dtype"], "BF16")
                self.assertEqual(m["shape"], shape)
                self.assertEqual(m["shard"], shard_name)
                self.assertEqual(m["file"], m["name"].replace("/", "_") + ".bf16")
                self.assertEqual(m["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual((out / m["file"]).read_bytes(), raw)
            self.assertFalse((out / "model.embed_tokens.weight.bf16").exists())

    def test_non_bf16_tensor_is_refused(self):
        files = {"model.safetensors": shard([("mtp.a", "F32", [2], b"\0" * 8)])}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.checkpoint(root, files, {"mtp.a": "model.safetensors"})
            out = root / "mtp"
            rc, _, stderr = run_main(mtp_local, ["mtp_local.py", "--model", str(model), "--out", str(out)])
            self.assertEqual(rc, 3)
            self.assertIn("BF16 only", stderr)
            self.assertFalse((out / "mtp-manifest.json").exists())

    def test_checkpoint_without_mtp_tensors(self):
        files = {"model.safetensors": shard([("model.x", "F32", [2], b"\0" * 8)])}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.checkpoint(root, files, {"model.x": "model.safetensors"})
            rc, _, stderr = run_main(mtp_local, ["mtp_local.py", "--model", str(model), "--out", str(root / "mtp")])
            self.assertEqual(rc, 2)
            self.assertIn("no mtp.", stderr)


H, FF, NE = 128, 64, 2      # the GGUF's widths; the module constants are 2560 / 640 / 512


class MtpRtTests(unittest.TestCase):
    setUpClass = require_gguf_py(unittest.TestCase)

    def test_widths_come_from_the_gguf_and_the_files_are_laid_out(self):
        gu = (np.arange(NE * 2 * FF * (H // 64 * 18), dtype=np.uint32) * 37 % 251).astype(np.uint8)
        gu = gu.reshape(NE, 2 * FF, H // 64 * 18)
        dn = (np.arange(NE * H * (FF // 64 * 18), dtype=np.uint32) * 53 % 241).astype(np.uint8)
        dn = dn.reshape(NE, H, FF // 64 * 18)
        row = np.array([31.75, -15.875, 7.9375, -31.75, 0.0, 15.875, -7.9375, 3.96875], np.float32)
        q_f32 = np.tile(row, 32).reshape(4, 64)         # amax 31.75 -> Q8_0 d = 0.25, exact under any precision
        q_bits = (q_f32.view(np.uint32) >> 16).astype(np.uint16)
        gate_bits = (np.tile(np.array([1.5, -0.25, 2.0, -3.0], np.float32), 32).view(np.uint32) >> 16)
        gate_bits = gate_bits.astype(np.uint16).reshape(2, 64)
        norm = np.linspace(0.5, 1.5, 64, dtype=np.float32).reshape(1, 64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "mtp.gguf"
            writer = GGUFWriter(str(path), "qwen4exp")
            writer.add_tensor("mtp.layers.0.mlp.experts.gate_up_proj", gu, raw_dtype=Q.Q2_0)
            writer.add_tensor("mtp.layers.0.mlp.experts.down_proj", dn, raw_dtype=Q.Q2_0)
            writer.add_tensor("mtp.layers.0.mlp.gate.weight", gate_bits, raw_dtype=Q.BF16)
            writer.add_tensor("mtp.layers.0.self_attn.q_proj.weight", q_bits, raw_dtype=Q.BF16)
            writer.add_tensor("mtp.norm.weight", norm, raw_dtype=Q.F32)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            # what the tool reads back: the raw byte views of the expert tensors
            got = {t.name: np.asarray(t.data) for t in GGUFReader(str(path)).tensors}
            out = root / "rt"
            rc, stdout, _ = run_main(mtp_rt, ["mtp_rt.py", "--gguf", str(path), "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("experts: 2 x (H 128, FF 64)", stdout)
            blob_bytes = 3 * (H * FF * 18 // 64)
            self.assertEqual((out / "experts.bin").stat().st_size, NE * blob_bytes)
            blob = (out / "experts.bin").read_bytes()
            for e in range(NE):
                gub = got["mtp.layers.0.mlp.experts.gate_up_proj"][e].reshape(2 * FF, H // 64, 18)
                inter = np.empty_like(gub)
                inter[0::2] = gub[:FF]
                inter[1::2] = gub[FF:]
                dnb = got["mtp.layers.0.mlp.experts.down_proj"][e].reshape(H, FF // 64, 18)
                expected = (inter[:, :, 2:].tobytes() + dnb[:, :, 2:].tobytes()
                            + inter[:, :, :2].tobytes() + dnb[:, :, :2].tobytes())
                self.assertEqual(blob[e * blob_bytes:(e + 1) * blob_bytes], expected)
            dense = (out / "dense.bin").read_bytes()
            rows = {}
            for line in (out / "dense.txt").read_text().splitlines():
                name, kind, r, c, off, n = line.split()
                rows[name] = (kind, int(r), int(c), int(off), int(n))
                self.assertEqual(int(off) % 256, 0)
            self.assertEqual(sorted(rows), ["mlp.gate.weight", "norm.weight", "self_attn.q_proj.weight"])
            kind, r, c, off, n = rows["mlp.gate.weight"]
            self.assertEqual((kind, r, c, n), ("bf16", 2, 64, 2 * 64 * 2))
            self.assertEqual(dense[off:off + n], gate_bits.tobytes())
            kind, r, c, off, n = rows["self_attn.q_proj.weight"]
            self.assertEqual((kind, r, c, n), ("q8_0", 4, 64, 4 * 64 // 32 * 34))
            f32 = q_bits.astype(np.uint32) << 16
            self.assertEqual(dense[off:off + n], quants.quantize(f32.view(np.float32), Q.Q8_0).tobytes())
            kind, r, c, off, n = rows["norm.weight"]
            self.assertEqual((kind, r, c, n), ("f32", 1, 64, 64 * 4))
            self.assertEqual(dense[off:off + n], (norm + 1.0).astype(np.float32).tobytes())


if __name__ == "__main__":
    unittest.main()
