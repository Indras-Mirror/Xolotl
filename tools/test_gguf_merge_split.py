"""tools/gguf_reader.py's fused-tensor split over tiny synthetic qwen4exp GGUFs: no model files, no GPU.

llama.cpp's qwen4exp converter writes attn_qkv_gate, ssm_beta_alpha and hc_{attn,ffn}_down_inject as one 2-D weight
rows of a then rows of b; GGUFFile lists each as two row-views under Flash-Next's split names, exactly as
include/strata/artifact/gguf_reader.hpp GgufFile::split_shared_input_merges does.  These tests pin the names, shapes,
offsets and bytes of the halves, and the cases that must stay merged.

    STRATA_GGUF_PY=<llama.cpp>/gguf-py python -m unittest discover -s tools -p test_gguf_merge_split.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py          # noqa: E402
from gguf_reader import GGUFFile        # noqa: E402

try:
    add_gguf_py()                       # llama.cpp's gguf-py: setup.py clones it; gguf_py() exits when absent
    from gguf import GGUFWriter, GGMLQuantizationType as Q, GGUFReader, quants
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


def write_gguf(path, tensors, arch="qwen4exp", meta=None):
    writer = GGUFWriter(str(path), arch)
    for key, value in (meta or {}).items():
        writer.add_uint32(key, value)
    for name, values, kind in tensors:
        writer.add_tensor(name, quants.quantize(values, kind), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# qwen4exp.ssm.state_size 16, group_count 2, time_step_rank 4; hyper_connection low_rank 3, count 5
META = {"qwen4exp.ssm.state_size": 16, "qwen4exp.ssm.group_count": 2,
        "qwen4exp.ssm.time_step_rank": 4, "qwen4exp.hyper_connection.low_rank": 3,
        "qwen4exp.hyper_connection.count": 5}
QKV_A = 2 * 2 * 16 + 4 * 16   # 128 rows: 2 * kh * S + vh * S
QKV_B = 4 * 16                # 64 rows: vh * S


def data_of(path, g, t):
    raw = Path(path).read_bytes()
    off = g.data_start + t.offset
    return raw[off:off + t.expected_bytes()]


class MergedSplitTests(unittest.TestCase):
    setUpClass = require_gguf_py(unittest.TestCase)

    def test_q8_0_merged_tensor_is_two_row_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 64
            values = np.arange((QKV_A + QKV_B) * cols, dtype=np.float32).reshape(QKV_A + QKV_B, cols) / 13.0
            write_gguf(path, [("blk.0.attn_qkv_gate.weight", values, Q.Q8_0)], meta=META)
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"])
            a, b = g.tensors
            self.assertEqual(a.shape, [cols, QKV_A])
            self.assertEqual(b.shape, [cols, QKV_B])
            self.assertEqual((a.type_name, b.type_name), ("Q8_0", "Q8_0"))
            row_bytes = cols // 32 * 34                      # Q8_0: 34 bytes per 32 values
            self.assertEqual(a.offset, 0)
            self.assertEqual(b.offset, QKV_A * row_bytes)
            self.assertEqual(a.expected_bytes(), QKV_A * row_bytes)
            self.assertEqual(b.expected_bytes(), QKV_B * row_bytes)
            self.assertEqual(data_of(path, g, a), quants.quantize(values[:QKV_A], Q.Q8_0).tobytes())
            self.assertEqual(data_of(path, g, b), quants.quantize(values[QKV_A:], Q.Q8_0).tobytes())

    def test_f32_halves_keep_the_merged_bytes_and_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 8
            shapes = [(".hc_attn_down_inject.weight", 3, 5), (".hc_ffn_down_inject.weight", 3, 5),
                      (".ssm_beta_alpha.weight", 4, 4)]
            tensors = []
            for i, (suffix, rows_a, rows_b) in enumerate(shapes):
                v = np.arange((rows_a + rows_b) * cols, dtype=np.float32).reshape(-1, cols) + 100.0 * i
                tensors.append(("blk.%d%s" % (i, suffix), v, Q.F32))
            write_gguf(path, tensors, meta=META)
            merged = {t.name: t.data_offset for t in GGUFReader(str(path)).tensors}
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], ["blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight",
                                                           "blk.1.hc_ffn_down.weight", "blk.1.hc_ffn_inject.weight",
                                                           "blk.2.ssm_beta.weight", "blk.2.ssm_alpha.weight"])
            row_bytes = cols * 4
            for out_i, (suffix, rows_a, rows_b) in enumerate(shapes):
                merged_name = "blk.%d%s" % (out_i, suffix)
                a, b = g.tensors[2 * out_i], g.tensors[2 * out_i + 1]
                self.assertEqual(a.shape, [cols, rows_a])
                self.assertEqual(b.shape, [cols, rows_b])
                self.assertEqual(g.data_start + a.offset, merged[merged_name])
                self.assertEqual(g.data_start + b.offset, merged[merged_name] + rows_a * row_bytes)
                v = tensors[out_i][1]
                self.assertEqual(data_of(path, g, a), v[:rows_a].tobytes())
                self.assertEqual(data_of(path, g, b), v[rows_a:].tobytes())

    def test_rows_that_do_not_add_up_stay_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            values = np.arange(100 * 64, dtype=np.float32).reshape(100, 64)   # 100 != 128 + 64
            write_gguf(path, [("blk.0.attn_qkv_gate.weight", values, Q.Q8_0)], meta=META)
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], ["blk.0.attn_qkv_gate.weight"])
            self.assertEqual(g.tensors[0].shape, [64, 100])
            self.assertEqual(g.tensors[0].offset, 0)

    def test_missing_metadata_leaves_every_merge_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 32
            names = [("blk.0.attn_qkv_gate.weight", QKV_A + QKV_B), ("blk.0.ssm_beta_alpha.weight", 8),
                     ("blk.0.hc_attn_down_inject.weight", 8), ("blk.0.hc_ffn_down_inject.weight", 8)]
            tensors = [(n, np.arange(rows * cols, dtype=np.float32).reshape(rows, cols), Q.F32)
                       for n, rows in names]
            write_gguf(path, tensors, meta=None)             # qwen4exp architecture, no ssm/hc counts
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], [n for n, _ in names])

    def test_file_with_the_split_names_is_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 64
            merged = np.arange((QKV_A + QKV_B) * cols, dtype=np.float32).reshape(QKV_A + QKV_B, cols)
            a = np.full((QKV_A, cols), 0.5, np.float32)
            b = np.full((QKV_B, cols), -0.5, np.float32)
            write_gguf(path, [("blk.0.attn_qkv_gate.weight", merged, Q.Q8_0),
                              ("blk.0.attn_qkv.weight", a, Q.Q8_0),
                              ("blk.0.attn_gate.weight", b, Q.Q8_0)], meta=META)
            g = GGUFFile(path)                              # the converter already split this file
            self.assertEqual([t.name for t in g.tensors],
                             ["blk.0.attn_qkv_gate.weight", "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"])
            self.assertEqual(g.tensors[0].shape, [cols, QKV_A + QKV_B])
            self.assertEqual(data_of(path, g, g.tensors[0]),
                             quants.quantize(merged, Q.Q8_0).tobytes())

    def test_one_existing_half_also_keeps_the_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 32
            merged = np.arange(8 * cols, dtype=np.float32).reshape(8, cols)
            beta = np.zeros((4, cols), np.float32)
            write_gguf(path, [("blk.0.ssm_beta_alpha.weight", merged, Q.F32),
                              ("blk.0.ssm_beta.weight", beta, Q.F32)], meta=META)
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors],
                             ["blk.0.ssm_beta_alpha.weight", "blk.0.ssm_beta.weight"])
            self.assertEqual(g.tensors[0].shape, [cols, 8])

    def test_non_qwen4exp_file_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 32
            tensors = [("blk.0.attn_qkv_gate.weight", np.arange((QKV_A + QKV_B) * cols, dtype=np.float32)
                        .reshape(QKV_A + QKV_B, cols), Q.F32),
                       ("blk.0.hc_attn_down_inject.weight", np.arange(8 * cols, dtype=np.float32).reshape(8, cols),
                        Q.F32)]
            write_gguf(path, tensors, arch="llama")         # the same names under another architecture
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], [n for n, _, _ in tensors])
            self.assertEqual([t.shape for t in g.tensors], [[cols, QKV_A + QKV_B], [cols, 8]])

    def test_names_outside_blk_are_not_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            cols = 32
            values = np.arange((QKV_A + QKV_B) * cols, dtype=np.float32).reshape(QKV_A + QKV_B, cols)
            write_gguf(path, [("output.attn_qkv_gate.weight", values, Q.F32)], meta=META)
            g = GGUFFile(path)
            self.assertEqual([t.name for t in g.tensors], ["output.attn_qkv_gate.weight"])


if __name__ == "__main__":
    unittest.main()
