"""A MiniCPM-o 5.5 pack (Qwen3.5 MoE text core with vision, hearing and a voice around it) from the BF16 checkpoint, for
tools/convert/convert.py. The text core is a qwen35moe pack (checkpoint_qwen35moe.py): this module only gives the checkpoint
the names and the config fields that converter reads.

    llm.model.X, llm.lm_head       -> model.language_model.X, lm_head
    vpm, resampler                 vision tower and its merger
    apm, audio_projection_layer    the Whisper encoder and its projection
    tts                            the speech model

The parts around the core are listed in Checkpoint.parts and are not converted here: `--mmproj` puts a clip GGUF of the vision
tower into the pack.  The config has the text fields at the top level, no `full_attention_interval` and no picture token ids;
the ids are looked up in the tokenizer.
"""
from __future__ import annotations

import json
import re

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

RENAME = (("llm.model.", "model.language_model."), ("llm.lm_head.", "lm_head."))
PARTS = ("vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.")
# config key -> the token whose id it is
TOKENS = {"image_token_id": "<image>", "video_token_id": "<unit>", "vision_start_token_id": "<image>"}


def rename(name: str) -> str | None:
    """The text converter's name for a checkpoint tensor; None for the parts around the core."""
    for a, b in RENAME:
        if name.startswith(a):
            return b + name[len(a):]
    if name.startswith(PARTS):
        return None
    raise S.ConvertError(f"{name}: a tensor this converter does not know")


def full_attention_interval(kinds: list[str]) -> int:
    """n when every n-th layer is full attention and the others linear."""
    full = [i for i, k in enumerate(kinds) if k == "full_attention"]
    n = full[0] + 1 if full else 0
    if not n or kinds != ["full_attention" if (i + 1) % n == 0 else "linear_attention" for i in range(len(kinds))]:
        raise S.ConvertError("config.json: layer_types is not one full attention layer in every n")
    return n


class Checkpoint(C.Checkpoint):
    def __init__(self, d):
        super().__init__(d)
        names = {k: rename(k) for k in self.t}
        self.parts = {k: v for k, v in self.t.items() if names[k] is None}
        self.order = [names[k] for k in self.order if names[k] is not None]
        self.t = {names[k]: v for k, v in self.t.items() if names[k] is not None}
        cfg = dict(self.config)
        if cfg.get("text_model_type") != "qwen3_5_moe_text":
            raise S.ConvertError(f"config.json: text_model_type {cfg.get('text_model_type')}, expected qwen3_5_moe_text")
        self.text = dict(cfg, model_type=cfg["text_model_type"])
        self.text["full_attention_interval"] = full_attention_interval(cfg["layer_types"])
        self.text["mtp_num_hidden_layers"] = 0                # the config names a next-token block, the weights have none
        ids = {a["content"]: int(a["id"]) for a in
               json.loads((self.dir / "tokenizer.json").read_text(encoding="utf-8")).get("added_tokens", [])}
        for key, token in TOKENS.items():
            if key not in cfg:
                if token not in ids:
                    raise S.ConvertError(f"tokenizer.json has no {token}")
                cfg[key] = ids[token]
        self.config = cfg


class Plan(M.MoePlan):
    GLOBALS = {k: v for k, v in M.MoePlan.GLOBALS.items() if not k.startswith("mtp.")}    # the release has no next-token block
    # tokenizer.json has the split without combining marks; the release's own GGUF is marked qwen35 all the same
    SPLIT = C.QWEN35_HF_SPLIT.replace(r"[\p{L}\p{M}]+", r"\p{L}+").replace(r"\p{L}\p{M}\p{N}", r"\p{L}\p{N}")

    def make_kv(self, name):
        kv = super().make_kv(name)
        kv["general.basename"] = "MiniCPM-o"
        kv[self.ARCH + ".rope.mrope_mode"] = str(self.ck.config.get("mrope_mode", ""))
        return kv


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, Plan, open_checkpoint=Checkpoint, vision=a.mmproj or False)
