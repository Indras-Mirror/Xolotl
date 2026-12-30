"""Build the single .xolotl model file from the source GGUF shards.

    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.xolotl \\
        [--mtp-source DIR] [--mtp-dense FILE] [--draft-vocab FILE] [--name NAME] [--compat-bf16] [--no-vision] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --sections-from BASE.xolotl --out MODEL.xolotl [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --hf-dir HF_DIR --out MODEL.xolotl [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf Hy4-flash-BF16.gguf --nvfp4 --hf-dir HF_DIR --mmproj MMPROJ.gguf [--dfly FILE] --out MODEL.xolotl \\
        [--dense-q6k] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --verify PACK.xolotl --gguf MODEL-00001-of-0000N.gguf
    python3 tools/convert/convert.py --dspark FILE --into PACK.xolotl --undo-dir DIR
    python3 tools/convert/convert.py --drafter DFLASH2_DIR --into QWEN4EXP_PACK.xolotl --undo-dir DIR
    python3 tools/convert/convert.py --dmtp DMTP_DIR --into QWEN4EXP_PACK.xolotl --undo-dir DIR
    python3 tools/convert/convert.py --sections-from BASE.xolotl --checkpoint DIR --out MODEL.xolotl [--dense-q8-0] [--mtp-dense FILE] \\
        [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint DEEPSEEK_V41_DIR --out MODEL.xolotl [--stream-shards] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.xolotl [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN35_DIR --out MODEL.xolotl [--drafter DFLASH2_DIR] [--head nvfp4] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint INKLING2_DIR --out MODEL.xolotl [--dflash2 DFLASH2_DIR] [--trunk bf16] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint ERNIE55_DIR --out MODEL.xolotl [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --gguf NEMOCHONK.gguf --hf-dir MISTRAL5_DIR --out MODEL.xolotl [--no-vision] [--workers N]
    python3 tools/convert/convert.py --checkpoint MISTRAL5_DIR --out MODEL.xolotl [--no-vision] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --sections-from BASE.xolotl --exl3 DIR --out MODEL.xolotl [--dense-q8-0] [--ngram-from-base] \\
        [--name NAME] [--workers N] [--force]

Inputs
  --gguf FILE        the model's GGUF: shard 1 of a split model (the others are found beside it) or --gguf per shard
  --sections-from BASE.xolotl  with --gguf: the drafter, DSpark and vision sections are copied from BASE byte for byte
                     (BASE's vocabulary must be the GGUF's; an unused id may be [PADn] in one and <|reserved_token_n|> in
                     the other); replaces --mmproj, --mtp-*, --draft-vocab and --dspark. A tensor with a section of its own
                     (the Engram table) whose shard stops after its header is copied from BASE's section of the same
                     tensor. An MTP layer whose hyper-connection matrices only BASE's hc_fp8 holds is left out
  --mmproj FILE      the vision projector GGUF (required unless --no-vision)
  --hf-dir DIR       hy_v4_flash only: the tencent/Hy4-flash directory (LICENSE and config.json are embedded, the
                     weights are not read); the pack is the GGUF's tensors as they are, with the next-n block as mtp/*
  --nvfp4            hy4flash: the release pack from the BF16 GGUF (tools/convert/hy4flash_bf16.py): routed experts rounded
                     to NVFP4, projections to Q8_0 (--dense-q6k: Q6_K where rows are whole blocks), the Engram table to
                     E4M3; needs --hf-dir (its tokenizer files must equal the GGUF's); --dfly FILE adds the drafter
  --verify PACK      read PACK back against its source --gguf (a mistral5 or museglimmer pack: its release, --checkpoint DIR): every section's SHA-256, and every source tensor's
                     bytes (type, shape and SHA-256) at the place the pack's index and layout name; writes nothing.
                     A pack made with --nvfp4 is checked by repeating its roundings
  --dspark FILE|DIR  deepseek41 only: the drafter GGUF or the matching release directory with its mtp.* shards
  --mtp-source DIR   the draft layer's BF16 tensors from `mtp_fetch.py fetch --out DIR`; without it there is no drafter
  --mtp-dense FILE   a tuned `mtp/dense` section (raw bytes, same layout as the source; needs --mtp-source); the packs
                     with a self-distilled MTP layer carry one. Its size is checked and its SHA-256 goes to meta.mtp.
                     With --sections-from and --checkpoint it replaces the mtp/dense copied from BASE (same size required)
  --draft-vocab FILE the token subset the draft head may propose (int32 ids; needs --mtp-source)

From an NVFP4 checkpoint (--sections-from with --checkpoint)
  --checkpoint DIR   NVIDIA Model Optimizer's NVFP4 safetensors (config.json, the model-NNNNN-of-NNNNN shards, the FP8
                     n-gram table shards, tokenizer files, generation_config.json, README.md). The routed experts keep
                     their E2M1 codes and UE4M3 scales, moved into Xolotl's blocks with the FP32 tail {s_gate, s_up,
                     s_down, 0} from weight_scale_2. A dense projection the checkpoint stores in a quantized form is
                     decoded to its values and quantized once: MXFP8 (E4M3 codes, one E8M0 scale per 32) and FP8 (one
                     FP32 scale) to Q6_K, NVFP4 (as NVIDIA's quantization-aware distillation exports its shared
                     experts) likewise to Q6_K or Q8_0, and BF16 where the checkpoint has BF16. Each form goes to Q6_K
                     where rows are whole 256-value blocks, Q8_0 elsewhere and for the output head and token embedding;
                     the other tensors keep BF16 or become F32/F16 as the engine reads them; the n-gram table (FP8
                     code x scale, or BF16) as Q8_0, or as IQ4_NL or BF16 with --ple-q. The GGUF metadata and the tokenizer come from the
                     checkpoint's files.
                     Model Optimizer's FP4-Local layout is read too: the shards in tensors/, expert scales as CSF stream
                     pairs (decoded bit for bit), MXFP8 projections, F32 norm weights, and an NVFP4 n-gram table (E2M1
                     code x UE4M3 block scale x weight_scale_2 as Q8_0)
  --dense-q8-0       Q8_0 projections instead of Q6_K (the 8-bit dense variant)
  The drafter and vision sections come from BASE byte for byte; BASE's vocabulary must be the checkpoint's.

From DeepSeek's DeepSeek-V4.1 release (tools/convert/checkpoint_deepseek41.py)
  --checkpoint DIR   config.json, model.safetensors.index.json, the shards, tokenizer.json, tokenizer_config.json and
                     chat_template.jinja. The whole pack comes from DIR and holds the released values exactly: the
                     routed experts' MXFP4 bit for bit, the FP8 projections as MXFP8 (their codes, each 32 x 32 block's
                     scale on its rows), the Engram tables as MXFP8 rows, BF16 and F32 tensors as stored or widened to
                     F32; the DSpark drafter (mtp.*) as dspark/gguf, the vision tower as vision/mmproj; the metadata,
                     tokenizer and Engram hash constants from the config and tokenizer files
  --stream-shards    the shards may arrive while the conversion runs, in file order (another process downloads them), and
                     each is deleted once its tensors are written: the disk holds the pack and a shard or two

From a Qwen4-MoE checkpoint (no --sections-from; the Qwen4-Exp architecture at the widths of its config.json)
  --checkpoint DIR   the same NVFP4 safetensors layout as above (transformers' tensor names, per-expert NVFP4 matrices, BF16
                     dense tensors, the n-gram table as NVFP4, FP8, BF16 or F32 shards). The pack has no drafter or vision
                     sections; the architecture is qwen4exp, its widths come from the metadata. The n-gram table is Q8_0
                     by default, IQ4_NL or BF16 (kept as stored, never requantized) with --ple-q; an NVFP4-source table
                     stays Q8_0 regardless of --ple-q.

From a dense qwen35 NVFP4 checkpoint (no --sections-from; tools/convert/checkpoint_qwen35.py)
  --checkpoint DIR   an NVFP4 checkpoint of a Qwen3.5-family dense model, NVIDIA Model Optimizer's
                     (nvidia/Qwen3.8-27B-NVFP4) or compressed-tensors' (QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4): NVFP4
                     projections keep their codes and scales, FP8 ones their E4M3 codes, NVFP4 GDN a / b become BF16 of
                     their values, a BF16 head becomes FP8 E4M3 rows, the drafter's BF16 projections Q8_0, the vision
                     tower an mmproj GGUF; tokenizer and metadata from the checkpoint's files. Everything comes from DIR.
  --drafter DIR      z-lab's DFlash 2 block drafter for the model (z-lab/Qwen3.8-27B-DFlash2), added as dflash.* tensors;
                     with a gemma4 checkpoint, Google's assistant drafter (google/gemma-4-*-it-assistant) as assistant.*
  --head fp8|nvfp4   a BF16 head as FP8 E4M3 rows with an FP32 scale per row (amax / 448, the default) or rounded once
                     to NVFP4 (UE4M3 scale of least squared error per 16 values); a head already NVFP4 is kept
  --mlp-nvfp4        with a gemma4 checkpoint (tools/convert/checkpoint_gemma4.py): the MLP's projections rounded once to
                     NVFP4 planes, the attention's FP8 (a dense model too large for its card in FP8)

From an Inkling 2 checkpoint (no --sections-from; tools/convert/checkpoint_inkling2.py)
  --checkpoint DIR   Thinking Machines' Inkling 2 checkpoint (NVFP4 / MXFP8 experts, BF16 dense projections and vision
                     tower, mtp.safetensors beside the shards)
  --dflash2 DIR      a DFlash 2 block drafter for Inkling 2 (incoai/Inkling-2-Mini-DFlash2), embedded as dflash2.*
                     tensors in place of dspark.*
  --trunk bf16       store the fused attention projections (q, k, v, output, gate, rel, sink) BF16 instead of Q8_0:
                     the trunk is then lossless in the pack (decode reads twice the trunk bytes)

From an ERNIE-5.5-Flash checkpoint (no --sections-from; tools/convert/checkpoint_ernie55.py)
  --checkpoint DIR   Baidu's ERNIE-5.5-Flash-Preview checkpoint (baidu/ERNIE-5.5-Flash-Preview): MXFP4 routed experts
                     kept bit for bit, 128x128 FP8 dense projections rounded once to Q8_0, embeddings and head BF16,
                     norms / mHC / sinks / routers F32. Attach the bundled DSpark drafter (`model.mtp.*`) afterwards
                     with tools/convert/dspark_ernie55_attach.py --checkpoint DIR --into MODEL.xolotl.

From Meta's Muse Glimmer 1.5 NVFP4 release (no --sections-from; tools/convert/checkpoint_museglimmer.py)
  --checkpoint DIR   meta-models/Muse-Glimmer-1.5-30B-NVFP4: every NVFP4 matrix (projections, embedding, head) keeps its
                     codes and scales as NVFP4_PLANES, an attention layer's q, gate, k and v as one matrix; norms F32;
                     tokenizer and metadata from the release's files. The text model only (no vision)
  --drafter DIR      Meta's DFlash 2 drafter for it (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) as dflash.*
                     tensors: its NVFP4 projections as NVFP4_PLANES, the rest BF16, every byte as released. --verify
                     takes the same --drafter DIR and compares every drafter tensor byte for byte

From an EXL3 checkpoint (--sections-from with --exl3)
  --exl3 DIR         an ExLlamaV3 EXL3 checkpoint of the model (config.json and the model-NNNNN-of-NNNNN shards). The
                     routed experts keep their trellis words and fp16 scale vectors (tools/convert/exl3_checkpoint.py).
  --chat-template FILE  with --exl3: FILE becomes the pack's chat template (tokenizer/chat_template.jinja and the
                     tokenizer.chat_template metadata), instead of the one --sections-from carries. For a tuned template
                     of the same model; its tokenizer and vocabulary are unchanged.
                     Every other language-model tensor is computed from its EXL3 form in double and stored once in
                     the form the engine reads: projections and shared experts as Q6_K where the source matrix has at most
                     6 bits per weight and its rows are whole 256-value blocks, else Q8_0; output head and token
                     embedding as Q8_0, the rest BF16, F32 or F16 as in the NVFP4 conversion. The n-gram table is the
                     checkpoint's ngram_embedding.safetensors when DIR holds it (its rows byte for byte, with its head
                     biases), BASE's otherwise or with --ngram-from-base; the conversion prints which. The GGUF metadata, tokenizer, drafter and vision sections
                     are BASE's, so BASE must be a pack of the same model (its vocabulary must be DIR's tokenizer's,
                     its merges those of merges.txt or, with tiktoken.model in DIR, the ones a pack built from it has).
                     BASE's other forms of its own projections, head and hyper-connection matrices (dense_i8, head_i8,
                     hc_fp8) are left out; so is an MTP layer whose matrices only hc_fp8 held (a --one-copy BASE), as
                     with --sections-from.
  --dense-q8-0       Q8_0 projections and shared experts whatever the source bitrate
  --ngram-from-base  BASE's n-gram table even when DIR holds ngram_embedding.safetensors

Qwen4 routed experts as MXFP8 (a qwen4exp pack spliced)
    python3 tools/convert/convert.py --splice BASE.xolotl --experts-mxfp8 LAYERS --checkpoint DIR --out MODEL.xolotl [--workers N] [--force]
  BASE is a qwen4exp pack built from DIR, a BF16 checkpoint. The routed experts of LAYERS (0-39 for every layer of
  Qwen4-35B-A3B) are rounded once from DIR's BF16 weights to MXFP8 (type 46: per 32 values the UE8M0 scale that brings
  the largest magnitude within 448, E4M3 codes to nearest), gate, up and down alike; the other layers keep BASE's
  experts and every other section is copied byte for byte. A Q8_0 n-gram table is a separate --splice --ple-q q8_0 pass.

The 8-bit Qwen4 pack (MXFP8 experts, Q8_0 projections), straight from the BF16 checkpoint
    python3 tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 --drafter DFLASH2_DIR --out MODEL.xolotl [--workers N] [--force]
  DIR is the BF16 checkpoint (its mtp.* tensors become the draft layer; its vision tower the vision sections). Every
  layer's routed experts are rounded once to MXFP8 (as in the splice above, with no NVFP4 pack to start from), the
  projections and shared experts stay Q8_0 blocks, the n-gram table is Q8_0, the output head also gets the head_i8
  section (int8 rows, rounded once from the BF16 lm_head), and DFLASH2_DIR (model.safetensors and config.json of a
  DFlash 2 block drafter) becomes the dflash2 section. The hc8 section is written as for every pack. --head-i8,
  --drafter, --dense-q8-0 and --ple-q also work without --experts-mxfp8 (NVFP4 experts).

Dense requantization
    python3 tools/convert/convert.py --requant-dense-q6k PACK.xolotl [--checkpoint DIR] --out MODEL.xolotl [--workers N] [--force]
  Every Q8_0 dense projection whose rows are whole 256-value blocks (GDN qkv/z/out, attention q/k/v/o, the shared
  experts' gate and up) is written as Q6_K; everything else is copied byte for byte. --checkpoint DIR quantizes from the
  BF16 shards (each tensor is checked against the Q8_0 copy in PACK); without it the Q8_0 values are requantized.

Adding the drafter to a deepseek41 pack that exists
  --dspark FILE --into PACK.xolotl --undo-dir DIR
                     writes dspark/gguf and a new meta past the file's end and replaces the header in one write: no other
                     section moves or changes. DIR (new) keeps the old header and meta;
  --roll-back --into PACK.xolotl --undo-dir DIR
                     puts them back and cuts the file to its old size.

Options
  --name NAME        the model's name, reported by the server
  --compat-bf16      convert small projections stored in another form to BF16 (round-to-nearest-even, recorded in
                     meta.conversions)
  --no-vision        leave out the vision projector
  --force            overwrite --out

Every mode writes a version 2 file; its `hc8` section is computed from the file's own hyper-connection matrices
(tools/convert/hc8.py). Sections are listed in include/xolotl/core/model_format.hpp. Everything is streamed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q4  # noqa: E402
import tiktoken_tokenizer as TT  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter  # noqa: E402
from convert_job import (DryWriter, Job, MTP_LAYER_SECTIONS, die, fingerprint, mtp_lost_matrices,  # noqa: E402
                         mtp_lost_note, source_record)
from convert_splice import (add_dense_i8, add_dspark, check_dspark, dspark_record, splice_dense_i8,  # noqa: E402
                            splice_experts_mxfp8, splice_head_i8, splice_mtp, splice_one_copy, splice_ple)
from convert_sources import from_checkpoint, from_exl3, requant_dense  # noqa: E402
from convert_sources import exl3_meta  # noqa: E402,F401


def json_safe(v):
    """GGUF metadata as JSON: non-finite floats become strings, which JSON cannot carry."""
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v


def load_vision_helper():
    import pack_vision
    return pack_vision.vision_sections


def export_tokenizer(first_gguf: Path, out_dir: Path) -> list[Path]:
    """The tokenizer files (tools/tokenizer.py) of the model's first shard, written under `out_dir`/tokenizer."""
    import tokenizer
    tokenizer.extract(first_gguf, out_dir)
    return sorted(p for p in (out_dir / "tokenizer").iterdir() if p.is_file())


def source_architecture(first_gguf: Path) -> str | None:
    """`general.architecture` from the first shard's header."""
    from gguf_reader import GGUFFile
    return GGUFFile(first_gguf).metadata.get("general.architecture")


def source_tensors(model: S.SourceModel, own_sections=()):
    """(kv, [(name, shard path, absolute offset, size, TensorInfo)]) over every shard, expert tensors and the tensors
    that get a section of their own (`own_sections`) excluded."""
    kv, tensors = {}, []
    for p, g in zip(model.paths, model.files):
        for k, v in g.metadata.items():
            kv.setdefault(k, json_safe(v))
    for name, (g, t, p) in model.where.items():
        if S.is_expert(name) or name in own_sections:
            continue
        a, n = g.data_start + t.offset, t.expected_bytes()
        tensors.append((name, p, a, n, t))
    order = {p: i for i, p in enumerate(model.paths)}
    tensors.sort(key=lambda x: (order[x[1]], x[2]))      # sequential reads per shard
    return kv, tensors


def source_paths(given) -> list[Path]:
    paths = [Path(p) for p in given]
    for p in paths:
        if not p.is_file():
            die(f"missing input: {p}")
    return S.expand_shards(paths[0]) if len(paths) == 1 else paths


def same_tokens(a, b) -> bool:
    """Two token lists of one vocabulary: equal, except that an unused id may be `[PADn]` in one (llama.cpp's name) and
    `<|reserved_token_n|>` in the other (tiktoken_tokenizer.py's, as in a pack built from the Qwen4 checkpoint)."""
    if a is None or b is None or len(a) != len(b):
        return a == b
    return all(x == y or {x, y} == {f"[PAD{i}]", TT.reserved_name(i)} for i, (x, y) in enumerate(zip(a, b)))


def convert(a) -> None:
    out = Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = None
    dry = getattr(a, "dry_run", False)
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    arch = A.for_architecture(source_architecture(paths[0]))
    if not arch.side_sections:
        given = [o for o, v in (("--mmproj", a.mmproj and not arch.mmproj_only), ("--mtp-source", a.mtp_source), ("--mtp-dense", a.mtp_dense),
                                ("--draft-vocab", a.draft_vocab))
                 if v]
        if given:
            die(f"{arch.name} packs have no MTP drafter or hc8 sections; drop {', '.join(given)}")
    hf_dir = Path(a.hf_dir) if getattr(a, "hf_dir", None) else None
    if arch.needs_hf_dir != (hf_dir is not None):
        die(f"{arch.name} packs {'need' if arch.needs_hf_dir else 'take no'} --hf-dir")
    dspark = Path(a.dspark) if getattr(a, "dspark", None) else None
    draft_dir = dspark is not None and dspark.is_dir()
    if dspark is not None:
        if not arch.dspark_ok:
            die(f"{arch.name} packs take no --dspark drafter")
        if not draft_dir:
            check_dspark(dspark)
    vision = arch.side_sections and not a.no_vision
    if arch.mmproj_only and a.mmproj and not a.no_vision:
        vision = True
        with open(a.mmproj, "rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or arch.projector_type.encode() not in head:
            die(f"{a.mmproj} is not a {arch.projector_type} projector GGUF")
    if a.sections_from:
        base = ModelFile(a.sections_from, one_file=True) if Path(a.sections_from).is_file() else die(f"missing input: {a.sections_from}")
        if a.mtp_source or a.mtp_dense or a.draft_vocab or a.mmproj or a.no_vision or getattr(a, "dspark", None):
            die("--sections-from supplies the drafter and vision sections; do not combine it with "
                "--mtp-source, --mtp-dense, --draft-vocab, --mmproj, --dspark or --no-vision")
        base_meta = json.loads(base.read("meta"))
    mmproj = Path(a.mmproj) if a.mmproj else None
    side = [Path(x) for x in (a.draft_vocab, a.mtp_dense) if x]
    if vision and base is None:
        side.append(mmproj if mmproj else Path("<--mmproj>"))
    for p in side:
        if not p.is_file():
            die(f"missing input: {p}")
    if a.draft_vocab and not a.mtp_source:
        die("--draft-vocab needs --mtp-source")
    if a.mtp_dense and not a.mtp_source:
        die("--mtp-dense needs --mtp-source")

    err = None
    try:
        print("reading the source GGUFs ...", flush=True)
        model = S.SourceModel(paths, frozenset(arch.own_sections) if base is not None else frozenset(),
                              size_of=lambda name, t: arch.own_section_bytes(name, t),
                              ignore_meta=getattr(a, "ignore_meta", None) or ())
        arch.split_source(model, {k: v for g in model.files for k, v in g.metadata.items()})
        kv, tensors = source_tensors(model, arch.own_sections)
        own = {n: model.where[n][1] for n in arch.own_sections if n in model.where}
        if not arch.side_sections:
            arch.check(kv, own)
        arch.check_tensors({n: t for n, _, _, _, t in tensors}, kv)
        for k, v in arch.sampling_kv.items():
            kv.setdefault(k, v)
        hf_meta = arch.hf_meta(hf_dir) if hf_dir else {}
        mtp_ids = arch.mtp_layers(kv)
        in_mtp = lambda n: (m := re.match(r"blk\.(\d+)\.", n)) is not None and int(m.group(1)) in mtp_ids
        mtp_gguf = None
        if mtp_ids:
            # the drafter's layers come from the GGUF itself: its own dense pool and experts, the main sections without them
            # the drafter's float tensors move to mtp/dense; its quantized ones stay where every other quantized
            # tensor is served from, the `gguf` section, and are listed as kind-0 rows of mtp/dense.index
            tensors = [x for x in tensors if not in_mtp(x[0]) or x[4].type_name not in S.FLOAT]
            dense = S.Dense(model, a.compat_bf16, arch, only=lambda n: not in_mtp(n))
            experts = S.Experts(model, [l for l in range(min(mtp_ids)) if f"blk.{l}.ffn_gate_exps.weight" in model.where])
            mtp_gguf = (S.Dense(model, a.compat_bf16, arch, only=in_mtp), S.Experts(model, mtp_ids))
        else:
            dense = S.Dense(model, a.compat_bf16, arch)
            # a dense model (no routed experts, qwen4exp's n_expert 0) has no experts section
            experts = S.Experts(model) if any(n.endswith("_exps.weight") for n in model.where) else None
        if a.mtp_source:
            n_embd = int(kv.get(f"{arch.name}.embedding_length") or 0)
            if n_embd and n_embd != S.MTP_H:
                raise S.ConvertError(
                    f"--mtp-source provides a {S.MTP_H}-wide Flash-Next MTP draft layer, but this {arch.name} model "
                    f"has embedding_length={n_embd}; use DFlash2 (--dflash2 / --sections-from) instead"
                )
        mtp = S.Mtp(a.mtp_source, a.mtp_dense) if a.mtp_source else None
        n_vocab = len(kv.get("tokenizer.ggml.tokens") or []) or None
        draft_vocab = S.draft_vocab_bytes(a.draft_vocab, n_vocab) if a.draft_vocab else None
        if base is not None:
            if not same_tokens(base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens"), kv.get("tokenizer.ggml.tokens")):
                die(f"{a.sections_from}'s vocabulary differs from the GGUF's; its drafter and vision sections would not fit")
    except S.ConvertError as e:
        err = str(e)
    if err is not None:
        # Drop every view of the source files so they are unmapped (and deletable) before the process exits.
        model = dense = experts = mtp = None
        gc.collect()
        die(err)

    vision_extra = []
    if vision and base is None and not arch.mmproj_only:
        fn = load_vision_helper()
        if fn is None:
            print("note: pack_vision.py (vision_sections) not found; only vision/mmproj is written")
        else:
            vision_extra = list(fn(str(mmproj), [str(p) for p in model.paths],
                                   fix_types=getattr(arch, "vision_projector_types", False)))

    if out.parent and not out.parent.exists():
        die(f"{out.parent} does not exist")
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in export_tokenizer(model.paths[0], Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            draft_sources = []
            if draft_dir:
                import checkpoint_deepseek41 as D
                draft_sources = D.write_dspark(job, dspark, kv, a.name, a.workers, source_record)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if experts is not None:
                job.chunks("experts", experts.chunks(), experts.total)
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            gguf_parts = []
            gguf_meta = []
            q8_records = []
            for name, src, off, size, tensor in tensors:
                if a.compat_bf16 and arch.needs_q8_proj(name, tensor.type_name, tensor.shape):
                    q8_nb = (tensor.elements // 32) * 34
                    if dry:
                        gguf_parts.append((src, 0, q8_nb))
                        gguf_meta.append(("Q8_0", 8, q8_nb))
                    else:
                        try:
                            q8_bytes, rec = S.q8_0_tensor(model.bytes(name), tensor.type_name)
                        except ValueError as e:
                            die(f"{name}: {e}")
                        q8_path = Path(tmp) / f"q8_{len(q8_records)}.bin"
                        q8_path.write_bytes(q8_bytes)
                        gguf_parts.append((q8_path, 0, len(q8_bytes)))
                        q8_records.append({"name": name, "shard": Path(src).name, **rec})
                        gguf_meta.append(("Q8_0", 8, len(q8_bytes)))
                else:
                    gguf_parts.append((src, off, size))
                    gguf_meta.append((tensor.type_name, tensor.type_id, size))
            offs = w.add_parts("gguf", gguf_parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip((x[0] for x in tensors), offs))
            tensor_meta = dict(zip((x[0] for x in tensors), gguf_meta))
            own_entries = {}
            copied = []
            for name, section in arch.own_sections.items():
                t = own[name]
                if name in model.short:   # its shard stops after the header: the same tensor's section in the base
                    size = arch.own_section_bytes(name, t)
                    bt = base_meta.get("tensors", {}).get(name, {})
                    if (bt.get("section"), bt.get("type_id"), bt.get("shape"), bt.get("bytes")) != \
                            (section, t.type_id, [int(d) for d in t.shape], size) or section not in base.sections:
                        die(f"{name}: its shard holds only the header, and {a.sections_from} has no section of that tensor")
                    off, _ = base.section(section)
                    job.file(section, a.sections_from, off, size)
                    if not dry and w.entries[-1][3] != base.sections[section][2]:
                        die(f"section {section}: the copy's SHA-256 differs from {a.sections_from}'s")
                    copied.append(section)
                else:
                    src, off, _ = model.abs_range(name)
                    size = arch.own_section_bytes(name, t)
                    # Bound the copy by the nearest tensor that starts after it in the shard (the directory lists
                    # tensors in name order, not offset order); the last tensor is bounded by the end of the file
                    # (its own directory offset is all the shard tells us of it).
                    g = model.where[name][0]
                    after = [x.offset for x in g.tensors if x.offset > t.offset]
                    if after:
                        limit = g.data_start + min(after) - off
                        if size > limit:
                            die(f"{name}: its shard holds {limit} bytes from its offset before the next tensor, "
                                f"the section needs {size}")
                    else:
                        avail = Path(src).stat().st_size - off
                        if size > avail:
                            die(f"{name}: its shard holds {avail} bytes from its offset, the section needs {size}")
                    job.file(section, src, off, size)
                own_entries[name] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                     "bytes": size, "offset": 0, "section": section}
            mtp_lost = mtp_lost_matrices(base, base_meta) if base is not None and mtp_gguf is None else []
            if base is not None:
                prefixes = ("vision/", "dspark/") if mtp_gguf is not None else ("mtp/", "vision/", "dspark/")
                if mtp_lost:
                    print(mtp_lost_note(a.sections_from), flush=True)
                drafter_sections = {"dfly", "dflash2", "dflash2/data"}
                if isinstance(base_meta.get("dflash2"), dict) and isinstance(base_meta["dflash2"].get("section"), str):
                    if base_meta["dflash2"]["section"]:
                        drafter_sections.add(base_meta["dflash2"]["section"])
                for name in base.names():
                    if mtp_lost and name in MTP_LAYER_SECTIONS:
                        continue
                    # the block drafters (hy4flash's DFly 2, qwen4exp's DFlash 2) read the model's own hidden states and
                    # tokens, so a pack of the same model takes them as they are
                    if name != "vision/text_vocab" and (name in drafter_sections or name.startswith(prefixes)):
                        off, size = base.section(name)
                        job.file(name, a.sections_from, off, size)
                        if not dry and w.entries[-1][3] != base.sections[name][2]:
                            die(f"section {name}: the copy's SHA-256 differs from {a.sections_from}'s")
                        copied.append(name)
                if "vision/text_vocab" in base.sections:
                    import pack_vision
                    for p in model.paths:
                        data = pack_vision.vocab_only_gguf(str(p))
                        if data is not None:
                            job.bytes("vision/text_vocab", data)
                            break
                    else:
                        die("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
            if mtp_gguf is not None:
                m_dense, m_experts = mtp_gguf
                job.chunks("mtp/dense", m_dense.chunks())
                job.bytes("mtp/dense.index", m_dense.index_text())
                job.chunks("mtp/experts", m_experts.chunks(), m_experts.total)
                job.bytes("mtp/experts.layout", m_experts.layout_text())
            if mtp is not None:
                job.chunks("mtp/dense", mtp.dense_chunks())
                job.bytes("mtp/dense.index", mtp.dense_index())
                if dry:
                    job.chunks("mtp/experts", iter(()), mtp.expert_bytes)
                else:
                    import multiprocessing
                    workers = max(1, min(getattr(a, "workers", 16), S.MTP_NE))
                    if workers > 1:
                        with multiprocessing.Pool(workers) as pool:
                            job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
                    else:
                        job.chunks("mtp/experts", mtp.expert_chunks(), mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            if arch.side_sections:
                job.hc8()
            written = {e[0] for e in w.entries}
            if vision and base is None:
                if not any(e[0] == "vision/mmproj" for e in vision_extra):
                    job.file("vision/mmproj", mmproj)
                for name, data, src, off, size in vision_extra:
                    if name in written:
                        print(f"note: vision section {name} already written, skipped")
                        continue
                    if data is not None:
                        job.bytes(name, data)
                    else:
                        job.file(name, src, off, size)
            if dspark and not draft_dir:
                job.file("dspark/gguf", dspark)
                draft_sources.append(source_record(dspark))

            sources = [source_record(p) for p in model.paths + ([mmproj] if vision and base is None else [])] + draft_sources
            meta = {
                "format": "xolotl", "version": 2, "name": a.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": {**{n: {"type": tensor_meta[n][0], "type_id": tensor_meta[n][1], "shape": [int(d) for d in t.shape],
                                   "bytes": tensor_meta[n][2], "offset": tensor_offsets[n]}
                               for n, _, _, _, t in tensors}, **own_entries},
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": dense.records + q8_records},
                "license": arch.license(kv),
                **arch.meta_extra(kv, {n: t for n, _, _, _, t in tensors}, own),
                "mtp": base_meta.get("mtp") if base is not None else None if mtp is None else {"source_sha256": mtp.source_sha256(),
                                                  "expert_format": "q2_0", "draft_vocab": draft_vocab is not None,
                                                  "dense": ({"tuning": "self_distilled", "sha256": mtp.tuned_sha256}
                                                            if mtp.tuned else {"tuning": None})},
                "vision": base_meta.get("vision") if base is not None else None if not vision else {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size,
                                                    "extra": [v[0] for v in vision_extra]},
                **({"dspark": dspark_record(dict(job.rows)["dspark/gguf"])} if dspark else {}),
                **({"dspark": base_meta["dspark"]} if base is not None and "dspark" in base_meta else {}),
                **({"dfly2": base_meta["dfly2"]} if base is not None and "dfly2" in base_meta else {}),
                **({"dflash2": base_meta["dflash2"]} if base is not None and "dflash2" in base_meta else {}),
            }
            if mtp_lost:
                meta["mtp"] = None   # the MTP layer was left out
            if mtp_gguf is not None:
                meta["mtp"] = {"source": "gguf", "layers": mtp_ids, "format": "as stored in the GGUF",
                               "sections": list(MTP_LAYER_SECTIONS),
                               "dense_shapes": {n: [int(d) for d in model.where[n][1].shape] for n in model.where if in_mtp(n)
                                                and not S.is_expert(n)},
                               "experts": {"layers": m_experts.layers, "gate_type_id": m_experts.layout[0][1],
                                           "down_type_id": m_experts.layout[0][2], "bytes": m_experts.total}}
            if hf_dir is not None:
                lic = meta["license"]
                meta.update(hf_meta)
                if "license" in hf_meta:
                    meta["license"] = {**lic, **hf_meta["license"]}
                meta["sources"] += [{"path": f"hf/{n}", "size": (hf_dir / n).stat().st_size,
                                     "sha256": hashlib.sha256((hf_dir / n).read_bytes()).hexdigest()}
                                    for n in ("config.json", "LICENSE")]
            if base is not None:
                meta["sections_from"] = {"path": Path(a.sections_from).name, "size": Path(a.sections_from).stat().st_size,
                                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(Path(a.sections_from)),
                                         "copied": copied, "regenerated": ["vision/text_vocab"]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    finally:
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        model = dense = experts = mtp = job = None
        gc.collect()
        die(err)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for name, off, size, _ in w.entries:
            print(f"         {name:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    S.publish_pack(partial, out, a.force)
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def convert_bf16(a) -> None:
    """--nvfp4: the hy4flash release pack from the BF16 GGUF."""
    import hy4flash_bf16
    hy4flash_bf16.build(a, Job, DryWriter, fingerprint, source_record, source_tensors, export_tokenizer)


def warn_unofficial():
    msg = ("WARNING: packs converted yourself are significantly slower than the official .xolotl files. "
           "Download them from https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Xolotl")
    if sys.stderr.isatty():
        msg = f"\033[1;31m{msg}\033[0m"
    print(msg, file=sys.stderr, flush=True)


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections-from", metavar="PACK.xolotl",
                    help="with --checkpoint or --gguf: the drafter and vision projector come from this .xolotl; everything "
                         "else from the checkpoint or the GGUF")
    ap.add_argument("--gguf", action="append", metavar="FILE",
                    help="the model's GGUF: shard 1 of a split model (the others are found beside it), or repeat per shard")
    ap.add_argument("--mmproj", help="vision projector GGUF (required unless --no-vision)")
    ap.add_argument("--hf-dir", metavar="DIR", help="Hy4-flash directory or NemoChonk release components (params, Tekken, MTP, optional vision)")
    ap.add_argument("--verify", metavar="PACK.xolotl", help="read PACK back against its source --gguf and report; writes nothing")
    ap.add_argument("--dspark", metavar="FILE|DIR", help="deepseek41: DSpark GGUF or (with --gguf) the matching release directory")
    ap.add_argument("--dfly", metavar="FILE", help="hy4flash: the DFly2 drafter's safetensors (model.dfly_layers.*), stored whole as dfly")
    ap.add_argument("--experts-mxfp8", metavar="LAYERS",
                    help="the layers (e.g. 0,5,10-12) whose routed experts are MXFP8, rounded once from BF16: with a gemma4 "
                         "--checkpoint (the others NVFP4), or with --splice PACK, a qwen4exp BF16 --checkpoint DIR and --out "
                         "(the others keep PACK's experts)")
    ap.add_argument("--nvfp4", action="store_true",
                    help="hy4flash: from the BF16 GGUF, the routed experts as NVFP4, projections Q8_0, the Engram table E4M3 (needs --hf-dir)")
    ap.add_argument("--dense-q6k", action="store_true", help="with --nvfp4: the attention, shared-expert and dense FFN projections as Q6_K")
    ap.add_argument("--into", metavar="PACK.xolotl", help="with --dspark, --dfly, --drafter or --dmtp: add it to this pack, whose other sections stay as they are")
    ap.add_argument("--undo-dir", metavar="DIR", help="with --into: a new directory for what --roll-back restores")
    ap.add_argument("--roll-back", action="store_true", help="with --into and --undo-dir: restore the pack as it was")
    ap.add_argument("--legacy-pack", action="store_true",
                    help="with --into PACK --undo-dir DIR: upgrade an older pack's GGUF dense projections to Q8_0 (or "
                         "refuse if unconvertible); see tools/convert/legacy_pack.py")
    ap.add_argument("--out", help="the .xolotl file to write")
    ap.add_argument("--max-part-gb", type=float, default=480, metavar="GB",
                    help="largest file of a pack, in GB of 10^9 bytes (default 480; Hugging Face takes 500): a pack over it "
                         "is cut at section boundaries into NAME-01.xolotl, NAME-02.xolotl, ...; one section over it is an error")
    ap.add_argument("--mtp-source", metavar="DIR", help="the drafter's BF16 tensors written by tools/convert/mtp_fetch.py fetch")
    ap.add_argument("--mtp-dense", metavar="FILE", help="a tuned (self-distilled) mtp/dense section to embed (needs --mtp-source)")
    ap.add_argument("--draft-vocab", metavar="FILE", help="int32 token ids the draft head may propose (needs --mtp-source)")
    ap.add_argument("--name")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="convert small projections stored in another form to BF16 (rounds)")
    ap.add_argument("--ignore-meta", action="append", default=[], metavar="PREFIX",
                    help="ignore GGUF metadata keys under PREFIX with a warning (repeatable; e.g. wisp)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--expert-stats", metavar="STATS.npz",
                    help="round each routed expert to NVFP4 against its inputs' statistics (tools/convert/"
                         "qwen4_expert_stats.py; see checkpoint.expert_stats): mean squares weigh each column's error, "
                         "and second moments, when the file has them, feed each column's error forward (GPTQ); a BF16 or "
                         "FP8 checkpoint")
    ap.add_argument("--expert-device", choices=("cpu", "cuda"), default="cpu",
                    help="where a BF16 or FP8 checkpoint's routed experts are rounded to NVFP4: cpu (the default) or "
                         "cuda (torch on the GPU, a layer at a time, --expert-batch experts at once; the same rule, its "
                         "float sums in another order, so a few near-tied codes may differ)")
    ap.add_argument("--expert-batch", type=int, default=32, metavar="N",
                    help="with --expert-device cuda: experts rounded at once (32 fits a 32 GB card for Qwen4-35B-A3B)")
    ap.add_argument("--dense-i8", choices=("both", "only"),
                    help="qwen4 --checkpoint: the dense projections also as int8 (the dense_i8 section: codes "
                         "[out][in], then one scale per row [out]; the layers' Q6_K/Q8_0 projections, the indexer's q "
                         "and k, the draft layer's Q8_0 projections, the hyper-connections' down and up matrices). "
                         "both: beside their other copies (with --into PACK --undo-dir DIR, added to a qwen4exp pack "
                         "built from the same checkpoint); only: in place of the layers' Q6_K/Q8_0 projections (the "
                         "indexer's BF16 q and k, the draft layer's Q8_0 and the hyper-connections' BF16 copies stay)")
    ap.add_argument("--head-i8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the head_i8 section (the output head "
                         "as int8 rows, one FP32 scale per row, rounded once from DIR's BF16 lm_head)")
    ap.add_argument("--hc-fp8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the hc_fp8 section (the "
                         "hyper-connections' down and up matrices as E4M3 codes with one BF16 scale per row, rounded "
                         "once from DIR's BF16 matrices; NInfer's fp8_row rounding)")
    ap.add_argument("--one-copy", action="store_true",
                    help="with --splice PACK and --out: PACK (qwen4exp, with its hc_fp8 section) with every tensor in one "
                         "form: the hyper-connection down and up matrices only as hc_fp8, the draft layer's int8 rows out of "
                         "dense_i8, the dense pool's tensors out of gguf, the head only as head_i8")
    ap.add_argument("--mtp", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK (qwen4exp, --one-copy) with its draft layer "
                         "converted again from DIR's mtp.* tensors (mtp/dense, mtp/experts and the draft layer's hc_fp8 "
                         "matrices); DIR holds the same tensors at the same shapes, every other section is copied byte "
                         "for byte")
    ap.add_argument("--splice", metavar="PACK.xolotl",
                    help="with --dense-i8 only, --checkpoint DIR and --out: PACK (built from DIR, without an int8 copy) "
                         "with the int8 copy in place of the layers' Q6_K/Q8_0 projections; the rest of gguf keeps its "
                         "tensors' bytes and every other section is copied byte for byte")
    ap.add_argument("--dense-i8-scale", choices=("fp32", "fp16"), default="fp32",
                    help="with --dense-i8: the scales' type (default fp32); the codes are rounded against the stored scale")
    ap.add_argument("--ple-q", choices=("iq4_nl", "q8_0", "bf16"),
                    help="the PLE n-gram table's rows: iq4_nl (90 B/row, what the engine calls the model's own format "
                         "and 24 GiB smaller), q8_0 (170 B/row, the default; the FP8 source is re-rounded either way) "
                         "or bf16 (two bytes a value, which the engine reads natively: a BF16 source is kept as "
                         "stored, an F32 or FP8 one is rounded once, never requantized); an NVFP4 source stays Q8_0; "
                         "with --splice PACK, --checkpoint DIR and --out: PACK with its table taken from DIR again")
    ap.add_argument("--requant-dense-q6k", metavar="PACK.xolotl",
                    help="copy PACK with its Q8_0 dense projections requantized to Q6_K")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="an NVFP4, FP4-Local, or ERNIE-5.5 safetensors checkpoint: with --sections-from, the language model is read from it; "
                         "with --requant-dense-q6k, the BF16 projections; alone, a whole qwen35, inkling2, or ernie55 pack")
    ap.add_argument("--dense-q8-0", action="store_true",
                    help="with --sections-from and --checkpoint or --exl3: Q8_0 projections instead of Q6_K")
    ap.add_argument("--stream-shards", action="store_true",
                    help="with a DeepSeek-V4.1 --checkpoint: shards arrive in file order and are deleted once used")
    ap.add_argument("--exl3", metavar="DIR",
                    help="an EXL3 checkpoint: with --sections-from, the language model is read from it")
    ap.add_argument("--chat-template", metavar="FILE",
                    help="with --exl3: FILE becomes the pack's chat template instead of --sections-from's")
    ap.add_argument("--ngram-from-base", action="store_true",
                    help="with --exl3: the n-gram table is BASE's even when DIR holds ngram_embedding.safetensors")
    ap.add_argument("--workers", type=int, default=16, help="with --checkpoint or --exl3: converter processes")
    ap.add_argument("--drafter", metavar="PATH", help="with a Muse Glimmer --gguf: its matching DFlash GGUF; with a qwen35 --checkpoint: a DFlash 2 block drafter (z-lab's "
                    "DFlash2DraftModel safetensors and config.json) added as dflash.* tensors; with a gemma4 "
                    "--checkpoint: Google's assistant drafter added as assistant.* tensors; with --into a qwen4exp pack: "
                    "a DFlash 2 block drafter as the dflash2 section (its projections rounded to Q8_0); with --splice PACK and --out: "
                         "that section in place of PACK's")
    ap.add_argument("--dmtp", metavar="DIR", help="with --into a qwen4exp pack: the DMTP block drafter (a DFlash2DraftModel over hyper-connections with the T1 conditioner: model.safetensors and config.json) stored whole as dmtp; the pack's model must be one a published draft exists for")
    ap.add_argument("--dflash2", metavar="DIR", help="with an inkling2 --checkpoint: a DFlash 2 block drafter "
                    "(DFlash2DraftModel safetensors and config.json) embedded as dflash2.* tensors in place of dspark.*")
    ap.add_argument("--trunk", choices=("q8", "bf16"),
                    help="with an inkling2 --checkpoint: store the fused attention projections (q, k, v, output, gate, "
                         "rel, sink) as BF16 instead of Q8_0, so the pack carries the trunk losslessly; decode then "
                         "reads twice the trunk bytes")
    ap.add_argument("--head", choices=("fp8", "nvfp4"),
                    help="with a qwen35 --checkpoint whose head is BF16: round it to FP8 rows with a scale per row "
                         "(default) or to NVFP4")
    ap.add_argument("--mlp-nvfp4", action="store_true",
                    help="with a gemma4 --checkpoint: the MLP's projections as NVFP4 (the attention's stay FP8)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --gguf (except inkling2): print every section's offset and size without writing the output pack")
    a = ap.parse_args()
    if a.max_part_gb <= 0:
        ap.error("--max-part-gb must be above 0")
    global _PART_CUT
    _PART_CUT = (a.out, int(a.max_part_gb * 1e9)) if a.out and not (a.into or a.dry_run or a.verify) else None
    ModelWriter.section_limit = int(a.max_part_gb * 1e9)
    if a.ngram_from_base and not a.exl3:
        ap.error("--ngram-from-base needs --exl3")
    if a.exl3 and (a.verify or a.dspark or a.dfly or a.dmtp or a.into or a.undo_dir or a.roll_back or a.requant_dense_q6k
                   or a.experts_mxfp8 or a.mlp_nvfp4 or a.dense_q6k):
        ap.error("--exl3 takes --sections-from, --out, --dense-q8-0, --chat-template, --ngram-from-base, --name, "
                         "--workers and --force, and no other operation")
    if a.chat_template and not a.exl3:
        ap.error("--chat-template goes with --exl3; a --checkpoint pack takes the checkpoint's own chat_template.jinja")
    if a.mlp_nvfp4 and (not a.checkpoint or a.sections_from or a.requant_dense_q6k):
        ap.error("--mlp-nvfp4 goes with a gemma4 --checkpoint")
    if a.experts_mxfp8 and (not a.checkpoint or a.sections_from):
        ap.error("--experts-mxfp8 goes with a --checkpoint (gemma4 or Qwen4 MoE) and no --sections-from, or with --splice and a qwen4exp --checkpoint")
    a.trunk_bf16 = (a.trunk == "bf16")
    if a.dry_run and (
        a.mtp or a.splice or a.into or a.roll_back or a.undo_dir or a.verify
        or (not a.gguf and not (a.requant_dense_q6k or a.exl3 or a.checkpoint))
    ):
        ap.error("--dry-run goes with --gguf conversion only")
    if a.mtp:
        if not a.splice or not a.checkpoint or not a.out or a.one_copy or a.ple_q or a.head_i8 or a.hc_fp8 or a.drafter \
                or a.dense_i8 or a.into or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--mtp takes --splice, --checkpoint and --out")
        splice_mtp(a)
        return
    if a.splice and a.one_copy:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.checkpoint or not a.out or a.into or a.undo_dir \
                or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--one-copy takes --splice and --out")
        splice_one_copy(a)
        return
    if a.splice and a.experts_mxfp8:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.one_copy or a.ple_q or not a.out or a.into \
                or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf:
            ap.error("--splice with --experts-mxfp8 takes --checkpoint and --out")
        splice_experts_mxfp8(a)
        return
    if a.splice and a.ple_q:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.one_copy or not a.checkpoint or not a.out or a.into \
                or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--splice with --ple-q takes --checkpoint and --out")
        splice_ple(a)
        return
    if a.splice and (a.head_i8 or a.drafter or a.hc_fp8):
        if a.dense_i8 or ((a.head_i8 or a.hc_fp8) and not a.checkpoint) or not a.out or a.into or a.undo_dir or a.roll_back \
                or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--splice with --head-i8 or --hc-fp8 (and --checkpoint) or --drafter takes --out")
        splice_head_i8(a)
        return
    if a.splice:
        if a.dense_i8 != "only" or not a.checkpoint or not a.out or a.into or a.undo_dir or a.roll_back or a.dspark \
                or a.dfly or a.drafter or a.gguf or a.sections_from:
            ap.error("--splice takes --dense-i8 only, --checkpoint and --out")
        splice_dense_i8(a)
        return
    if a.into and a.dense_i8:
        if a.dense_i8 != "both" or not a.undo_dir or not a.checkpoint or a.roll_back or a.dspark or a.dfly \
                or a.drafter or a.out or a.gguf or a.sections_from:
            ap.error("--dense-i8 with --into takes both, --checkpoint and --undo-dir")
        add_dense_i8(a)
        return
    if a.into or a.roll_back or a.undo_dir or a.legacy_pack:
        if not a.into or not a.undo_dir or bool(a.dspark) + bool(a.dfly) + bool(a.drafter) + bool(a.dmtp) + bool(a.legacy_pack) + a.roll_back != 1 or a.out or a.gguf or a.sections_from or a.checkpoint or a.requant_dense_q6k or a.dflash2:
            ap.error("--into takes --undo-dir and one of --dspark, --dfly, --drafter, --dmtp, --legacy-pack or --roll-back, and nothing else")
        if a.drafter:
            from dflash2_attach import add_dflash2
            add_dflash2(a, source_record)
        elif a.dmtp:
            from dmtp_attach import add_dmtp
            add_dmtp(a, source_record)
        elif a.dfly:
            from dfly_attach import add_dfly
            add_dfly(a, source_record)
        elif a.legacy_pack:
            from legacy_pack import add_legacy_pack
            add_legacy_pack(a, die)
        else:
            add_dspark(a)
        return
    if a.dmtp:
        ap.error("--dmtp takes --into and --undo-dir")
    if a.dfly and not a.nvfp4:
        ap.error("--dfly takes --into and --undo-dir, or --nvfp4")
    if a.dense_q6k and not a.nvfp4:
        ap.error("--dense-q6k needs --nvfp4")
    if a.verify and a.checkpoint and not a.gguf:   # a pack built from Mistral's or Meta's release: repeat its conversion
        glimmer = checkpoint_model_type(Path(a.checkpoint)) == "muse_glimmer"
        if a.out or a.sections_from or a.dspark or a.dflash2 or (a.drafter and not glimmer):
            ap.error("--verify with --checkpoint takes nothing else but --workers (and --drafter for a Muse Glimmer pack)")
        try:
            if glimmer:
                import verify_museglimmer
                ok = verify_museglimmer.verify(a.verify, a.checkpoint, a.drafter)
            else:
                import verify_mistral5
                ok = verify_mistral5.verify(a.verify, a.checkpoint, a.workers)
        except S.ConvertError as e:
            die(str(e))
        sys.exit(0 if ok else 1)
    if a.verify:
        if not a.gguf or a.out or a.sections_from or a.checkpoint or a.dspark or a.dflash2:
            ap.error("--verify takes --gguf and nothing else")
        if len(a.gguf) == 1 and source_architecture(Path(a.gguf[0])) == "muse-glimmer":
            import museglimmer_gguf
            museglimmer_gguf.build(a, Job, fingerprint, die)
            return
        import verify_pack
        try:
            ok = verify_pack.verify(a.verify, a.gguf, a.workers)
        except S.ConvertError as e:
            die(str(e))
        sys.exit(0 if ok else 1)
    if not a.out:
        ap.error("--out is required")
    if a.dspark and (a.checkpoint or a.requant_dense_q6k or a.sections_from):
        ap.error("--dspark goes with --gguf")
    if a.requant_dense_q6k:
        if a.sections_from or a.gguf or a.dense_q8_0 or a.dry_run or a.dflash2:
            ap.error("--requant-dense-q6k takes only --checkpoint, --out, --workers and --force")
        requant_dense(a)
        return
    if a.exl3:
        if not a.sections_from or a.checkpoint or a.gguf or a.mmproj or a.mtp_source or a.mtp_dense or a.draft_vocab \
                or a.compat_bf16 or a.no_vision or a.stream_shards or a.drafter or a.head or a.dry_run or a.dflash2 \
                or a.nvfp4 or a.hf_dir:
            ap.error("--exl3 takes --sections-from, --out, --dense-q8-0, --chat-template, --ngram-from-base, "
                     "--name, --workers and --force")
        if not Path(a.exl3).is_dir():
            ap.error(f"missing input: {a.exl3}")
        if a.chat_template and not Path(a.chat_template).is_file():
            ap.error(f"missing input: {a.chat_template}")
        from_exl3(a)
        return
    if a.checkpoint and Path(a.checkpoint).is_dir() and checkpoint_model_type(Path(a.checkpoint)) == "deepseek_v41":
        if a.gguf or a.mmproj or a.mtp_source or a.mtp_dense or a.draft_vocab or a.dense_q8_0 or a.dry_run or a.drafter \
                or a.dflash2 or a.head or a.trunk or a.experts_mxfp8 or a.mlp_nvfp4 or a.head_i8 or a.dense_i8 \
                or a.ple_q or a.expert_stats or a.compat_bf16 or a.no_vision or a.sections_from:
            ap.error("a DeepSeek-V4.1 --checkpoint takes only --out, --name, --stream-shards, --workers and --force")
        import checkpoint_deepseek41 as D
        D.build(a, Job, source_record)
        return
    if a.sections_from and a.checkpoint:
        if a.gguf or a.mmproj or a.mtp_source or a.draft_vocab or a.dry_run or a.dflash2:
            ap.error("--checkpoint with --sections-from takes only --out, --name, --mtp-dense, --dense-q8-0, "
                     "--workers and --force")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if a.mtp_dense and not Path(a.mtp_dense).is_file():
            ap.error(f"missing input: {a.mtp_dense}")
        from_checkpoint(a)
        return
    if a.dense_i8 and not (a.checkpoint and Path(a.checkpoint).is_dir()
                               and (a.sections_from or checkpoint_model_type(Path(a.checkpoint)) in Q4.TEXT_TYPES)):
        ap.error("--dense-i8 goes with a qwen4 --checkpoint")
    if a.checkpoint:
        qwen4 = Path(a.checkpoint).is_dir() and checkpoint_model_type(Path(a.checkpoint)) in Q4.TEXT_TYPES
        omni = Path(a.checkpoint).is_dir() and checkpoint_model_type(Path(a.checkpoint)) == "minicpmo"   # its vision tower comes as a GGUF
        if a.gguf or (a.mmproj and not omni) or a.mtp_source or a.mtp_dense or a.draft_vocab or (a.dense_q8_0 and not qwen4) \
                or a.stream_shards or a.dry_run:
            ap.error("--checkpoint without --sections-from takes only --out, --name, --drafter, --dflash2, --head, "
                     "--experts-mxfp8, --mlp-nvfp4, --workers and --force (a Qwen4 checkpoint also --dense-q8-0, "
                     "--ple-q, --head-i8, --expert-stats and the --dense-i8 options)")
        if a.head_i8 and not qwen4:
            ap.error("--head-i8 goes with a Qwen4 --checkpoint")
        if a.drafter and not Path(a.drafter).is_dir():
            ap.error(f"missing input: {a.drafter}")
        if a.dflash2 and not Path(a.dflash2).is_dir():
            ap.error(f"missing input: {a.dflash2}")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if a.experts_mxfp8 and not qwen4 and checkpoint_model_type(Path(a.checkpoint)) != "gemma4":
            ap.error("--experts-mxfp8 goes with a gemma4 or Qwen4 MoE checkpoint")
        if a.mlp_nvfp4 and checkpoint_model_type(Path(a.checkpoint)) not in ("gemma4", "gemma4_unified"):
            ap.error("--mlp-nvfp4 goes with a gemma4 --checkpoint")
        if checkpoint_model_type(Path(a.checkpoint)) in ("gemma4", "gemma4_unified"):
            if a.head:
                ap.error("--head goes with a qwen35 checkpoint")
            import checkpoint_gemma4 as G
            G.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "muse_glimmer":
            if a.head or a.dflash2:
                ap.error("a Muse Glimmer --checkpoint takes only --out, --drafter, --name, --workers and --force")
            import checkpoint_museglimmer as MG
            MG.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "inkling2_loop":
            if a.drafter or a.head:
                ap.error("--drafter and --head go with a qwen35 checkpoint; Inkling 2 uses --dflash2 or its built-in drafter")
            import checkpoint_inkling2 as I
            I.build(a, Job, fingerprint, die)
            return
        if a.dflash2:
            ap.error("--dflash2 goes with an inkling2 checkpoint; use --drafter for qwen35")
        if a.trunk:
            ap.error("--trunk goes with an inkling2 checkpoint")
        if (Path(a.checkpoint) / "params.json").is_file() and (Path(a.checkpoint) / "tekken.json").is_file():
            if a.drafter or a.head:
                ap.error("--drafter and --head go with a qwen35 checkpoint")
            import checkpoint_mistral5 as M5
            M5.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "ernie5_5_moe":
            if a.drafter or a.head:
                ap.error("--drafter and --head go with a qwen35 checkpoint")
            import checkpoint_ernie55 as E
            E.build(a, Job, fingerprint, die)
            return
        if qwen4:
            if a.head:
                ap.error("--head goes with a qwen35 checkpoint")
            from_checkpoint(a)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "minicpmo":
            import checkpoint_minicpmo as O
            O.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "qwen3_5_moe":
            import checkpoint_qwen35moe as M
            M.build(a, Job, fingerprint, die)
            return
        import checkpoint_qwen35 as Q
        Q.build(a, Job, fingerprint, die)
        return
    if a.dflash2:
        ap.error("--dflash2 needs --checkpoint")
    if a.dense_q8_0:
        ap.error("--dense-q8-0 needs --sections-from with --checkpoint or --exl3")
    if a.stream_shards:
        ap.error("--stream-shards needs a DeepSeek-V4.1 --checkpoint")
    if not a.gguf:
        ap.error("--gguf is required")
    if not Path(a.gguf[0]).is_file():
        ap.error(f"missing input: {a.gguf[0]}")
    if a.nvfp4:
        if a.sections_from or a.mtp_source or a.mtp_dense or a.draft_vocab or a.dspark:
            ap.error("--nvfp4 takes --gguf, --hf-dir, --mmproj, --dfly, --dense-q6k, --name, --workers, --dry-run, --no-vision and --force")
        if source_architecture(Path(a.gguf[0])) != "hy_v4_flash" or not a.hf_dir:
            ap.error("--nvfp4 takes a hy_v4_flash BF16 GGUF and --hf-dir")
        if not a.mmproj and not a.no_vision:
            ap.error("--mmproj is required unless --no-vision")
        convert_bf16(a)
        return
    src_arch = source_architecture(Path(a.gguf[0]))
    if src_arch == "nemochonk":
        if (not a.hf_dir or a.dry_run or a.mmproj or a.sections_from or a.mtp_source or a.mtp_dense or a.draft_vocab
                or a.dspark or a.dfly or a.drafter or a.head or a.compat_bf16):
            ap.error("nemochonk needs --gguf and --hf-dir with params.json, tekken.json, mtp.safetensors and "
                     "vision.safetensors (unless --no-vision), or the consolidated release")
        import checkpoint_mistral5 as M5
        M5.build(a, Job, fingerprint, die, source_paths(a.gguf))
        return
    if src_arch == "muse-glimmer":
        if len(a.gguf) != 1 or a.sections_from or a.dry_run or a.mtp_source or a.compat_bf16 or a.head or a.dfly or a.dspark or (a.mmproj and a.no_vision):
            ap.error("Muse Glimmer needs one --gguf, optional --drafter and --mmproj, and --out")
        import museglimmer_gguf
        museglimmer_gguf.build(a, Job, fingerprint, die)
        return
    if src_arch in ("inkling2_loop", "inkling2"):
        if a.dry_run:
            ap.error("--dry-run is not supported for inkling2 GGUF conversions")
        import inkling2_gguf as IG
        IG.build(a, Job, source_paths, export_tokenizer, fingerprint, die)
        return
    arch = A.for_architecture(src_arch)
    if arch.side_sections:
        a.name = a.name or arch.default_name(a.gguf[0], {}, bool(a.sections_from))
        if not a.no_vision and not a.mmproj and not a.sections_from:
            ap.error("--mmproj is required unless --no-vision")
        warn_unofficial()
    else:
        from gguf_reader import GGUFFile
        a.name = a.name or arch.default_name(a.gguf[0], GGUFFile(Path(a.gguf[0])).metadata)
    convert(a)


_PART_CUT: tuple[str, int] | None = None


def cut_into_parts() -> list[str]:
    """After a conversion: a pack over --max-part-gb is cut where it lies into NAME-01.xolotl, NAME-02.xolotl, ..."""
    if _PART_CUT is None or not Path(_PART_CUT[0]).is_file() or Path(_PART_CUT[0]).stat().st_size <= _PART_CUT[1]:
        return []
    import model_file as M
    try:
        files = M.split_in_place(_PART_CUT[0], _PART_CUT[1])
        M.ModelFile(files[0])
    except (ValueError, OSError) as e:
        die(f"{_PART_CUT[0]}: {e}")
    for f in files:
        print(f"part {f}  {Path(f).stat().st_size} bytes")
    return files


if __name__ == "__main__":
    main()
    cut_into_parts()
