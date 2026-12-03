#!/usr/bin/env python3
"""convert_qwen4.py: llama.cpp's convert_hf_to_gguf.py, plus the Qwen4 family from transformers PR #51678.

Usage: exactly convert_hf_to_gguf.py's (python tools/qwen4/convert_qwen4.py <hf dir> --outfile x.gguf --outtype bf16).

transformers (main, 3 Dec 2026) builds Qwen4 on Qwen4Exp, the Qwen3.8-Flash-Next architecture Xolotl already runs:
  - qwen4_moe (Qwen4MoeForCausalLM / ...ForConditionalGeneration) is Qwen4Exp unchanged; PLE only if ple_layer_ids;
  - qwen4 (Qwen4ForCausalLM / ...ForConditionalGeneration) is the same decoder layer without PLE and with a dense
    SwiGLU MLP (mlp.gate_proj / up_proj / down_proj) in place of the MoE.
Both are written as general.architecture = "qwen4exp" (the engine tells dense from MoE by the absent expert_count and
no-PLE from the absent PLE keys), so no gguf-py arch enum or llama.cpp registration has to change. What this adds on top
of the vendored converter, which only knows the Qwen4Exp names:
  1. registers the four Qwen4 class names (text) and the two vision ones (mmproj);
  2. layer_types: transformers saves the QSA layers as "indexed_attention"; the vendored converter only counts
     "full_attention" and would write an all-zero compress-ratio array (no QSA layer at all) without an error;
  3. ple_layer_ids missing / null (the dense config deletes the field) means no PLE, not a KeyError;
  4. the dense MLP tensors map (FFN_GATE / FFN_UP / FFN_DOWN were not in QWEN4EXP's tensor list);
  5. qwen4exp.ssm.output_gate ("sigmoid" | "silu"): the DeltaNet output-gate activation, output_gate_type or else
     hidden_act as transformers resolves it. Qwen3.8-Flash-Next is sigmoid; the Qwen4 classes default to silu.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

LLAMA = Path(__file__).resolve().parents[2] / "third_party" / "llama.cpp"
sys.path[:0] = [str(LLAMA), str(LLAMA / "gguf-py")]

import gguf  # noqa: E402
import conversion  # noqa: E402
from conversion.base import ModelBase  # noqa: E402
from conversion.qwen4exp import Qwen4ExpTextModel  # noqa: E402

TEXT_NAMES = ("Qwen4ForCausalLM", "Qwen4ForConditionalGeneration",
              "Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration")
VISION_NAMES = ("Qwen4ForConditionalGeneration", "Qwen4MoeForConditionalGeneration")

_T = gguf.MODEL_TENSOR
_qt = gguf.MODEL_TENSORS[gguf.MODEL_ARCH.QWEN4EXP]
for _t in (_T.FFN_GATE, _T.FFN_UP, _T.FFN_DOWN):
    if _t not in _qt:
        _qt.append(_t)


def normalise_hparams(hp: dict) -> dict:
    """The transformers-saved Qwen4 config, in the spelling the qwen4exp converter reads."""
    lt = hp.get("layer_types")
    if lt:
        hp["layer_types"] = ["full_attention" if t in ("indexed_attention", "full_attention") else t for t in lt]
        bad = sorted(set(hp["layer_types"]) - {"full_attention", "linear_attention"})
        if bad:
            raise ValueError(f"qwen4: unknown layer types {bad}")
    if not hp.get("ple_layer_ids"):
        hp["ple_layer_ids"] = []
    gate = hp.get("output_gate_type") or hp.get("hidden_act") or "silu"
    if gate not in ("sigmoid", "silu"):
        raise ValueError(f"qwen4: unsupported output gate activation {gate!r}")
    hp["_xolotl_output_gate"] = gate
    return hp


def has_mtp(d: Path) -> bool:
    """Any mtp.* tensor in the checkpoint's safetensors (read from the index or the file headers, no weights)."""
    import json
    import struct
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        names = json.loads(idx.read_text())["weight_map"].keys()
    else:
        names = []
        for f in d.glob("*.safetensors"):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                names += json.loads(fh.read(n)).keys()
    return any(k.startswith("mtp.") or ".mtp." in k for k in names)


@ModelBase.register(*TEXT_NAMES)
class Qwen4TextModel(Qwen4ExpTextModel):
    """Qwen4 / Qwen4-MoE written as qwen4exp."""

    model_arch = gguf.MODEL_ARCH.QWEN4EXP

    def __init__(self, dir_model, *args, **kwargs):
        # the upstream Qwen converter asserts when a checkpoint has no MTP block (it expects one, as Flash-Next has);
        # a Qwen4 checkpoint without mtp.* tensors converts as if --no-mtp had been given
        if not type(self).no_mtp and not has_mtp(Path(dir_model)):
            print("convert_qwen4: no mtp.* tensors in the checkpoint - converting without an MTP block", file=sys.stderr)
            type(self).no_mtp = True
        super().__init__(dir_model, *args, **kwargs)
        normalise_hparams(self.hparams)
        if self.hparams.get("num_experts") in (None, 0):
            self.gguf_writer.add_string("general.xolotl.qwen4_ffn", "dense")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_string(f"{self.gguf_writer.arch}.ssm.output_gate", self.hparams["_xolotl_output_gate"])


for _n in TEXT_NAMES:
    conversion.TEXT_MODEL_MAP[_n] = "qwen4exp"
try:
    from conversion.qwen4exp import Qwen4ExpVisionModel as _V  # the vendored converter's mmproj class, if it has one
except ImportError:
    _V = None
if _V is not None:
    ModelBase.register(*VISION_NAMES)(type("Qwen4VisionModel", (_V,), {}))
    for _n in VISION_NAMES:
        conversion.MMPROJ_MODEL_MAP[_n] = "qwen4exp"

if __name__ == "__main__":
    sys.argv[0] = str(LLAMA / "convert_hf_to_gguf.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
