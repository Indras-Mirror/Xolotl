"""A checkpoint's routed experts: NVFP4, MXFP4 and MXFP8 rows, the expert jobs and the expert readers."""
from __future__ import annotations

import re

import numpy as np

import model_sections as S
from checkpoint_file import (CSF_EXC, CSF_FIXED, FP8_BLOCK, NVFP4, Checkpoint, bounded_imap,
                             fp8_block_dequant)
from fp8_fp4_codecs import _E4M3_CHUNK, _FP8_ROW_CHUNK, _e4m3_f32_into, _e4m3_f64_into


# ------------------------------------------------------------------ routed experts
def nvfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Model Optimizer's NVFP4 rows -> Xolotl's blocks. `codes` [rows, cols/2]: value 2i in the low nibble of byte i,
    2i+1 in the high one; `scales` [rows, cols/16] UE4M3. A Xolotl block of 64 values is 4 scale bytes then 32 code
    bytes where sub-block s keeps value j in the low nibble of byte 8 s + j and value j + 8 in its high nibble."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    nb = cols // 64
    c32 = np.ascontiguousarray(codes, dtype=np.uint8).view(np.uint32).reshape(rows, nb, 4, 2)
    lo, hi = c32[..., 0], c32[..., 1]
    ev = (lo & np.uint32(0x0F0F0F0F)) | ((hi & np.uint32(0x0F0F0F0F)) << np.uint32(4))
    od = ((lo >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) | (hi & np.uint32(0xF0F0F0F0))
    out = np.empty((rows, nb, 36), np.uint8)
    out[..., :4] = scales.reshape(rows, nb, 4)
    q = out[..., 4:].reshape(rows, nb, 4, 4, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 4, 4)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 4, 4)
    return out.reshape(-1)


def nvfp4_quantize(w: np.ndarray, col_weight: np.ndarray | None = None,
                   hessian: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """A float matrix [rows, cols] (cols a multiple of 16) -> Model Optimizer's NVFP4 tensors: (codes U8 [rows, cols/2],
    UE4M3 scales U8 [rows, cols/16], the FP32 matrix scale).  The matrix scale is amax / (6 * 448); each block of 16
    values takes the UE4M3 scale of least squared error among half to four times amax(block) / 6, each column's error
    weighed by `col_weight` [cols] when given, and a value the nearest E2M1 magnitude (checkpoint_qwen35.fp4q_rows).
    With `hessian` [cols, cols] (the inputs' second moment) the values are rounded column by column with error feedback
    instead (checkpoint_qwen35.fp4q_gptq), the scales weighed by its diagonal."""
    import checkpoint_qwen35 as Q35      # it imports this module
    w = np.asarray(w, dtype=np.float32)
    if w.shape[1] % 16:
        raise S.ConvertError(f"an NVFP4 matrix has a multiple of 16 columns, not {w.shape[1]}")
    s2 = Q35.fp4q_global(float(np.abs(w).max()))
    codes, sc = Q35.fp4q_rows(w, s2, col_weight) if hessian is None else Q35.fp4q_gptq(w, s2, hessian)
    return codes, sc, s2


def mxfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """A checkpoint's MXFP4 rows -> ggml MXFP4 (type 39), codes and scales unchanged. `codes` [rows, cols/2]: value 2i
    in the low nibble of byte i, 2i + 1 in the high one; `scales` [rows, cols/32] E8M0. A ggml block of 32 values is
    the scale byte, then 16 bytes whose low nibble is value j and high nibble value j + 16."""
    rows, half = codes.shape
    cols = half * 2
    if cols % 32 or scales.shape != (rows, cols // 32):
        raise S.ConvertError(f"MXFP4 rows: codes {codes.shape} and scales {scales.shape} do not match")
    nb = cols // 32
    m = np.uint64(0x0F0F0F0F0F0F0F0F)
    c64 = np.ascontiguousarray(codes, dtype=np.uint8).view(np.uint64).reshape(rows, nb, 2)
    lo, hi = c64[..., 0], c64[..., 1]
    ev = (lo & m) | ((hi & m) << np.uint64(4))                     # values 0, 2, .. 30: bytes 0..7 of the block
    od = ((lo >> np.uint64(4)) & m) | (hi & (m << np.uint64(4)))   # values 1, 3, .. 31
    out = np.empty((rows, nb, 17), np.uint8)
    out[..., 0] = scales
    q = out[..., 1:].reshape(rows, nb, 8, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 8)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 8)
    return out.reshape(-1)


def mxfp4_experts_job(batch) -> bytes | str:
    """A batch of experts as ggml MXFP4 blobs, each its roles' rows back to back: `batch` [(label, [(weight path,
    offset, scale path, offset, rows, cols) per role])]. A message instead when a scale is NaN (0xFF)."""
    out = []
    for label, spec in batch:
        for wp, woff, sp, soff, rows, cols in spec:
            codes = np.fromfile(wp, np.uint8, rows * cols // 2, offset=woff).reshape(rows, cols // 2)
            scales = np.fromfile(sp, np.uint8, rows * cols // 32, offset=soff).reshape(rows, cols // 32)
            if (scales == 255).any():
                return f"{label}: an E8M0 scale is NaN (0xFF)"
            out.append(mxfp4_rows(codes, scales).tobytes())
    return b"".join(out)


def mxfp8_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """MXFP8 rows -> Xolotl's blocks (type 46). `codes` [rows, cols] E4M3; `scales` [rows, cols/32] UE8M0. A block of
    128 values is the 4 scale bytes of its 32-value sub-blocks, then the 128 code bytes."""
    rows, cols = codes.shape
    return np.concatenate([scales.reshape(rows, cols // 128, 4), codes.reshape(rows, cols // 128, 128)], axis=2).reshape(-1)


def mxfp8_matrix(x: np.ndarray) -> bytes:
    """[rows][K] values (K a multiple of 128) as MXFP8 (type 46): per 32 values the UE8M0 scale, the smallest power of
    two that brings the largest magnitude within E4M3's 448, then the codes to nearest (ties to even). E4M3's error is
    relative, so another power of two rounds a block no better short of its subnormal codes."""
    rows, K = x.shape
    nb = K // 128
    if rows == 0 or K == 0:
        return b""
    out = np.empty((rows, nb, 132), dtype=np.uint8)
    chunk_rows = max(1, min(rows, _FP8_ROW_CHUNK // K))
    e4m3_step = min(_E4M3_CHUNK, chunk_rows * K)
    if x.dtype == np.float32:
        mag_buf = np.empty(e4m3_step, dtype=np.uint32)
        tmp_buf = np.empty(e4m3_step, dtype=np.uint32)
        lsb_buf = np.empty(e4m3_step, dtype=np.uint32)
        sub_buf = np.empty(e4m3_step, dtype=np.bool_)
        work_buf = np.empty((chunk_rows, K // 32, 32), dtype=np.float32)
        codes_buf = np.empty(chunk_rows * K, dtype=np.uint8)
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            nr = r1 - r0
            xc = np.ascontiguousarray(x[r0:r1], dtype=np.float32)
            b = xc.reshape(nr, K // 32, 32)
            work = work_buf[:nr]
            np.abs(b, out=work)
            amax = work.max(axis=2)
            au = amax.view(np.uint32)
            exp = (au >> np.uint32(23)).astype(np.int32)
            if (exp == 255).any():
                raise S.ConvertError("mxfp8_matrix: non-finite input value")
            mant = au & np.uint32(0x7FFFFF)
            # Smallest e with amax <= 448 * 2^e = 1.75 * 2^(e + 8): 0.75 in 23-bit mantissa is 0x600000.
            e = np.where(exp > 0, exp - 135 + (mant > np.uint32(0x600000)), -127)
            e = np.clip(e, -127, 127)
            if (e == 127).any():
                np.ldexp(b, -e[:, :, None], out=work)
            else:
                inv = ((127 - e).astype(np.uint32) << np.uint32(23)).view(np.float32)
                np.multiply(b, inv[:, :, None], out=work)
            codes = codes_buf[:nr * K]
            _e4m3_f32_into(work.reshape(-1), codes, mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=False)
            out[r0:r1, :, :4] = (e + 127).astype(np.uint8).reshape(nr, nb, 4)
            out[r0:r1, :, 4:] = codes.reshape(nr, nb, 128)
        return out.tobytes()
    mag_buf = np.empty(e4m3_step, dtype=np.uint64)
    tmp_buf = np.empty(e4m3_step, dtype=np.uint64)
    lsb_buf = np.empty(e4m3_step, dtype=np.uint64)
    sub_buf = np.empty(e4m3_step, dtype=np.bool_)
    work_buf = np.empty((chunk_rows, K // 32, 32), dtype=np.float64)
    codes_buf = np.empty(chunk_rows * K, dtype=np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        xc = np.ascontiguousarray(x[r0:r1], dtype=np.float64)
        b = xc.reshape(nr, K // 32, 32)
        work = work_buf[:nr]
        np.abs(b, out=work)
        amax = work.max(axis=2)
        au = amax.view(np.uint64)
        exp = (au >> np.uint64(52)).astype(np.int64)
        if (exp == 2047).any():
            raise S.ConvertError("mxfp8_matrix: non-finite input value")
        mant = au & np.uint64(0xFFFFFFFFFFFFF)
        e = np.where(exp > 0, exp - 1031 + (mant > np.uint64(0xC000000000000)), -127)
        e = np.clip(e, -127, 127)
        inv = ((1023 - e).astype(np.uint64) << np.uint64(52)).view(np.float64)
        np.multiply(b, inv[:, :, None], out=work)
        codes = codes_buf[:nr * K]
        _e4m3_f64_into(work.reshape(-1), codes, mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=False)
        out[r0:r1, :, :4] = (e + 127).astype(np.uint8).reshape(nr, nb, 4)
        out[r0:r1, :, 4:] = codes.reshape(nr, nb, 128)
    return out.tobytes()


def csf_decode(fixed: np.ndarray, exceptions: np.ndarray) -> np.ndarray:
    """A CSF stream pair (Model Optimizer's compressed block scales) -> the UE4M3 scale bytes [rows, cols] it holds.

    fixed       uint8 [rows / 16, 16 + 8 cols]: per slab of 16 rows, the rows' base bytes, then each row's cols 4-bit
                codes, two to a byte, low nibble first; a scale byte is base + code
    exceptions  uint32: low 24 bits the flat position row * cols + col, high 8 bits the scale byte there"""
    if fixed.ndim != 2 or fixed.shape[1] < 32 or fixed.shape[1] % 16:
        raise S.ConvertError(f"a CSF fixed stream of shape {list(fixed.shape)}")
    rows, cols = fixed.shape[0] * 16, (fixed.shape[1] // 16 - 1) * 2
    base = fixed[:, :16].reshape(rows, 1)
    if (base > 240).any():
        raise S.ConvertError("a CSF base byte above 240")
    packed = fixed[:, 16:].reshape(rows, cols // 2)
    out = np.empty((rows, cols), np.uint8)
    out[:, 0::2] = packed & np.uint8(15)
    out[:, 1::2] = packed >> np.uint8(4)
    out += base
    if exceptions.size:
        pos = exceptions & 0xFFFFFF
        if int(pos.max()) >= rows * cols:
            raise S.ConvertError("a CSF exception past the end of its matrix")
        out.reshape(-1)[pos] = (exceptions >> 24).astype(np.uint8)
    return out


def _scales(ent) -> np.ndarray:
    """An expert matrix's UE4M3 scale bytes: from the plain tensor, ent = (path, offset, shape), or from its CSF stream
    pair, ent = ((path, offset, shape), (path, offset, count))."""
    if len(ent) == 3:
        p, off, shape = ent
        return np.fromfile(p, dtype=np.uint8, count=shape[0] * shape[1], offset=off).reshape(shape)
    (fp, fo, fshape), (ep, eo, n) = ent
    fixed = np.fromfile(fp, dtype=np.uint8, count=fshape[0] * fshape[1], offset=fo).reshape(fshape)
    return csf_decode(fixed, np.fromfile(ep, dtype="<u4", count=n, offset=eo))


def _source_matrix(ent):
    """A BF16 or block-FP8 expert matrix as float32, or a message when it holds a non-finite value."""
    if ent[0] == "bf16":
        _, (wp, wo, (rows, cols)) = ent
        x = S._bf16_to_f32(np.fromfile(wp, dtype="<u2", count=rows * cols, offset=wo).reshape(rows, cols))
    else:
        _, (wp, wo, (rows, cols)), (sp, so, sdt) = ent
        sshape = (-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK))
        ns = sshape[0] * sshape[1]
        sc = (np.fromfile(sp, dtype="<f4", count=ns, offset=so) if sdt == "F32"
              else S._bf16_to_f32(np.fromfile(sp, dtype="<u2", count=ns, offset=so))).reshape(sshape)
        codes = np.fromfile(wp, dtype=np.uint8, count=rows * cols, offset=wo).reshape(rows, cols)
        x = fp8_block_dequant(codes, sc, np.arange(rows), cols)
    if not np.isfinite(x).all():
        return f"an expert matrix with a non-finite value at {wp.name}+{wo}"
    return x


def _expert_job(args):
    """Blobs of experts [s, s + n) of one layer: [gate | up | down] blocks, and for NVFP4 the FP32 scale tail."""
    entries, n = args[0], args[1]
    weights = args[2] if len(args) > 2 else None      # per expert (gate/up, down) column weights
    corr = args[3] if len(args) > 3 else None         # the layer's (gate/up, down) input correlation matrices
    down_h = args[4] if len(args) > 4 else None       # per expert, its own down input second moment
    out = []
    for e in range(n):
        parts, tail = [], []
        for r, ent in enumerate(entries[e]):
            if ent[0] in ("bf16", "fp8b"):     # a BF16 or block-FP8 matrix, quantized here
                x = _source_matrix(ent)
                if isinstance(x, str):
                    return x
                cw = None if weights is None else weights[e][r // 2]
                if r == 2 and down_h is not None:
                    w, sc, s2 = nvfp4_quantize(x, hessian=down_h[e])
                elif corr is None:
                    w, sc, s2 = nvfp4_quantize(x, cw)
                else:      # the expert's second moment: its own mean squares on the layer's correlations
                    sq = np.sqrt(cw.astype(np.float64))
                    w, sc, s2 = nvfp4_quantize(x, hessian=sq[:, None] * corr[r // 2] * sq[None, :])
                tail.append(s2)
                parts.append(nvfp4_rows(w, sc))
                continue
            (wp, wo, wshape), sent, (tp, to) = ent
            w = np.fromfile(wp, dtype=np.uint8, count=wshape[0] * wshape[1], offset=wo).reshape(wshape)
            try:
                sc = _scales(sent)
            except S.ConvertError as err:
                return f"{err} (the matrix at {wp.name}+{wo})"
            if (sc & 0x80).any() or (sc == 0x7F).any():
                return f"a UE4M3 scale with the sign bit set or NaN at {wp.name}+{wo}"
            tail.append(np.fromfile(tp, dtype="<f4", count=1, offset=to)[0])
            parts.append(nvfp4_rows(w, sc))
        t = np.array(tail + [0.0], dtype="<f4")
        if not (np.isfinite(t).all() and (t[:3] > 0).all()):
            return f"a weight_scale_2 that is not finite and positive: {t[:3].tolist()}"
        out.append(np.concatenate(parts).tobytes())
        out.append(t.tobytes())
    return b"".join(out)


STATS_PRIOR = 16       # routed tokens' worth of the layer's mean statistics added to each expert's own


def expert_stats(path: str, n_layers: int, n_expert: int, hidden: int, ff: int):
    """The routed experts' input statistics (a .npz: per layer l, x2_l [experts, hidden] the sum of x^2 over the tokens
    routed to each expert at its gate and up input, h2_l [experts, ff] the same at its down input, n_l [experts] those
    tokens) -> per-column weights ([layer][expert] gate/up [hidden], [layer][expert] down [ff], float32, mean 1): each
    expert's mean square, with STATS_PRIOR tokens of the layer's mean square added so a rarely routed expert leans on
    its layer. A file that also holds cx_l [hidden, hidden] and ch_l [ff, ff], the layer's sums of x x^T and h h^T over
    every routed token, adds per layer those matrices' correlations (float64): the rounding then feeds each column's
    error forward (nvfp4_quantize's hessian), each expert's second moment taken as its mean squares on them; and one that
    holds hh_l [experts, ff, ff], each expert's own sum of h h^T, gives the down matrices that second moment instead
    (with STATS_PRIOR tokens of the layer's)."""
    try:
        z = np.load(path)
    except (OSError, ValueError) as err:
        raise S.ConvertError(f"--expert-stats {path}: {err}")
    full, own = "cx_0" in z, "hh_0" in z
    out = ([], [], [] if full else None, [] if own else None)
    for l in range(n_layers):
        try:
            x2, h2, n = (np.asarray(z[f"{k}_{l}"], np.float64) for k in ("x2", "h2", "n"))
        except KeyError as err:
            raise S.ConvertError(f"--expert-stats {path}: no {err.args[0]}")
        if x2.shape != (n_expert, hidden) or h2.shape != (n_expert, ff) or n.shape != (n_expert,):
            raise S.ConvertError(f"--expert-stats {path}: layer {l} has shapes {x2.shape} {h2.shape} {n.shape}")
        if not (np.isfinite(x2).all() and np.isfinite(h2).all()) or (x2 < 0).any() or (h2 < 0).any() or n.sum() <= 0:
            raise S.ConvertError(f"--expert-stats {path}: layer {l} has a negative or non-finite sum, or no tokens")
        for s, dst in ((x2, out[0]), (h2, out[1])):
            c = (s + STATS_PRIOR * s.sum(0) / n.sum()) / (n + STATS_PRIOR)[:, None]
            dst.append((c / c.mean(1, keepdims=True)).astype(np.float32))
        if full:
            pair = []
            for k, m in (("cx", hidden), ("ch", ff)):
                c = np.asarray(z[f"{k}_{l}"], np.float64)
                if c.shape != (m, m) or not np.isfinite(c).all():
                    raise S.ConvertError(f"--expert-stats {path}: {k}_{l} is not a finite [{m}, {m}] matrix")
                d = np.sqrt(np.maximum(np.diag(c), 1e-30))
                pair.append(c / d[:, None] / d[None, :])
            out[2].append(tuple(pair))
        if own:
            hh = np.asarray(z[f"hh_{l}"], np.float32)
            if hh.shape != (n_expert, ff, ff) or not np.isfinite(hh).all():
                raise S.ConvertError(f"--expert-stats {path}: hh_{l} is not a finite [{n_expert}, {ff}, {ff}] array")
            mean = hh.sum(0) / np.float32(n.sum())
            out[3].append((hh + np.float32(STATS_PRIOR) * mean) / (n + STATS_PRIOR).astype(np.float32)[:, None, None])
    return out


class CheckpointExperts:
    """The `experts` section from the checkpoint's per-expert NVFP4 tensors (`input_scale` is not used), kept as
    NVFP4_PLANES blocks: codes and scales unchanged, the nibbles moved into 64-value blocks, and the FP32 scale tail
    {s_gate, s_up, s_down, 0} per expert."""

    ROLES = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, ck: Checkpoint, stats: str | None = None, device: str = "cpu", batch: int = 32):
        tc = ck.text
        self.ck = ck
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["num_experts"])
        h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        shapes = {"gate_proj": (ff, h), "up_proj": (ff, h), "down_proj": (h, ff)}
        self.blob = 2 * ff * S.nvfp4_row_bytes(h) + h * S.nvfp4_row_bytes(ff) + S.NVFP4_TAIL
        self.gu_type = self.d_type = NVFP4
        known = {f"{r}.{k}" for r in self.ROLES for k in ("weight", "weight_scale", "weight_scale_2", "input_scale",
                                                          "weight_scale" + CSF_FIXED, "weight_scale" + CSF_EXC,
                                                          "weight_scale_inv")}
        for k in ck.t:
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)", k)
            if m and (int(m.group(1)) >= self.n_layers or int(m.group(2)) >= self.n_expert or m.group(3) not in known):
                raise S.ConvertError(f"unexpected expert tensor {k} (the model has {self.n_layers} layers of "
                                     f"{self.n_expert} experts)")
        self.entries, self.csf = [], False
        self.quantized = self._bf16_source(shapes)
        self.source_form = None if not self.quantized else \
            "fp8" if any(ex[r][0] == "fp8b" for ex in self.quantized[0] for r in self.ROLES) else "bf16"
        for l in range(self.n_layers):
            layer = []
            for e in range(self.n_expert):
                ex = []
                for r in self.ROLES:
                    if self.quantized:
                        ex.append(self.quantized[l][e][r])
                        continue
                    p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                    rows, cols = shapes[r]
                    ck.need(p + "weight", "U8", (rows, cols // 2))
                    sc = self._scales_at(p + "weight_scale", rows, cols)
                    ck.need(p + "weight_scale_2", "F32", ())
                    w, t = ck.t[p + "weight"], ck.t[p + "weight_scale_2"]
                    ex.append(((w[0], w[1], w[3]), sc, (t[0], t[1])))
                layer.append(ex)
            self.entries.append(layer)
        self.layout = [(l, self.gu_type, self.d_type, l * self.blob * self.n_expert, self.blob)
                       for l in range(self.n_layers)]
        self.total = self.n_layers * self.n_expert * self.blob
        self.stats = None if stats is None else expert_stats(stats, self.n_layers, self.n_expert, h, ff)
        if self.stats is not None and not self.quantized:
            raise S.ConvertError("--expert-stats weighs the rounding of BF16 or FP8 experts; these experts are NVFP4 already")
        self.device, self.batch = device, batch
        if device == "cuda" and not self.quantized:
            raise S.ConvertError("--expert-device cuda rounds BF16 or FP8 experts; these experts are NVFP4 already")

    def _bf16_source(self, shapes):
        """The experts of a BF16 checkpoint, to be quantized to NVFP4 here: per-expert `{e}.{role}.weight` BF16 matrices,
        or transformers' fused `experts.gate_up_proj` [E, 2 ff, h] (gate rows, then up rows) and `experts.down_proj`
        [E, h, ff].  Returns None when the checkpoint's experts are NVFP4; else [layer][expert][role] = ("bf16",
        (path, offset, (rows, cols)))."""
        ck, ff = self.ck, shapes["gate_proj"][0]
        out = []
        for l in range(self.n_layers):
            p = f"model.language_model.layers.{l}.mlp.experts."
            fused = p + "gate_up_proj" in ck.t
            per = p + "0.gate_proj.weight" in ck.t and ck.t[p + "0.gate_proj.weight"][2] == "BF16"
            fp8 = p + "0.gate_proj.weight_scale_inv" in ck.t
            if fp8:     # Qwen's FP8 release: per-expert E4M3 matrices with 128 x 128 block scales, quantized to NVFP4 here
                layer = []
                for e in range(self.n_expert):
                    ex = {}
                    for r in self.ROLES:
                        n = f"{p}{e}.{r}.weight"
                        rows, cols = shapes[r]
                        ck.need(n, "F8_E4M3", shapes[r])
                        si = f"{p}{e}.{r}.weight_scale_inv"
                        if si not in ck.t or ck.t[si][2] not in ("F32", "BF16") or \
                                ck.t[si][3] != [-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)]:
                            raise S.ConvertError(f"{si}: expected an F32 [{-(-rows // FP8_BLOCK)}, {-(-cols // FP8_BLOCK)}] block scale")
                        ex[r] = ("fp8b", (ck.t[n][0], ck.t[n][1], shapes[r]), (ck.t[si][0], ck.t[si][1], ck.t[si][2]))
                    layer.append(ex)
                out.append(layer)
                continue
            if not fused and not per:
                if out:
                    raise S.ConvertError(f"layer {l} has NVFP4 experts after BF16 ones")
                return None
            layer = []
            if fused:
                gu, dn = ck.t[p + "gate_up_proj"], ck.t[p + "down_proj"] if p + "down_proj" in ck.t else None
                if dn is None:
                    raise S.ConvertError(f"the checkpoint has {p}gate_up_proj and no {p}down_proj")
                h = shapes["gate_proj"][1]
                for t, shp, nm in ((gu, [self.n_expert, 2 * ff, h], "gate_up_proj"), (dn, [self.n_expert, h, ff], "down_proj")):
                    if t[2] != "BF16" or t[3] != shp:
                        raise S.ConvertError(f"{p}{nm} is {t[2]} {t[3]}, expected BF16 {shp}")
                for e in range(self.n_expert):
                    gb = gu[1] + e * 2 * ff * h * 2
                    layer.append({"gate_proj": ("bf16", (gu[0], gb, (ff, h))),
                                  "up_proj": ("bf16", (gu[0], gb + ff * h * 2, (ff, h))),
                                  "down_proj": ("bf16", (dn[0], dn[1] + e * h * ff * 2, (h, ff)))})
            else:
                for e in range(self.n_expert):
                    ex = {}
                    for r in self.ROLES:
                        n = f"{p}{e}.{r}.weight"
                        ck.need(n, "BF16", shapes[r])
                        ex[r] = ("bf16", (ck.t[n][0], ck.t[n][1], shapes[r]))
                    layer.append(ex)
            out.append(layer)
        return out

    def _scales_at(self, s, rows, cols):
        """Where a matrix's UE4M3 scales are read (see _scales): the plain tensor, or the CSF stream pair stored in its
        place."""
        ck = self.ck
        if s + CSF_FIXED not in ck.t:
            ck.need(s, "F8_E4M3", (rows, cols // 16))
            return ck.t[s][0], ck.t[s][1], ck.t[s][3]
        if rows % 16:
            raise S.ConvertError(f"{s}{CSF_FIXED}: a CSF stream codes whole slabs of 16 rows, the matrix has {rows}")
        ck.need(s + CSF_FIXED, "U8", (rows // 16, 16 + cols // 2))
        ck.need(s + CSF_EXC, "U32")
        f, x = ck.t[s + CSF_FIXED], ck.t[s + CSF_EXC]
        if len(x[3]) != 1:
            raise S.ConvertError(f"{s}{CSF_EXC} has shape {x[3]}; it is one row of words")
        self.csf = True
        return (f[0], f[1], f[3]), (x[0], x[1], x[3][0])

    def repack_text(self) -> str:
        """How a BF16 or FP8 checkpoint's experts were rounded, for meta.checkpoint.experts.repack."""
        st = self.stats
        rule = "per 16 the UE4M3 scale of least squared error among half to four times amax / 6, nearest E2M1"
        if st is not None and st[2] is not None:
            rule = ("columns rounded in order with error feedback through the inverse of each expert's input second "
                    "moment (GPTQ, damp 0.01, blocks of 128), each 16 values' UE4M3 scale the one of least weighted "
                    "squared error among half to four times amax / 6 when its group is reached; gate and up: the "
                    "layer's routed input correlation scaled by the expert's own mean squares; down: "
                    + ("the expert's own routed second moment" if st[3] is not None else "the same for its inputs"))
        elif st is not None:
            rule += ", each column's error weighed by the mean square of the expert's routed inputs"
        return ("dequantized and quantized to NVFP4" + (" against calibration statistics (--expert-stats)" if st else "")
                + ": matrix scale amax / (6 * 448), " + rule)

    def layout_text(self) -> bytes:
        return S.nvfp4_layout_text(self.n_expert, self.total, self.layout)

    def jobs(self, group: int):
        for l in range(self.n_layers):
            for s in range(0, self.n_expert, group):
                n = min(group, self.n_expert - s)
                if self.stats is None:
                    yield self.entries[l][s:s + n], n
                    continue
                w = [(self.stats[0][l][e], self.stats[1][l][e]) for e in range(s, s + n)]
                yield (self.entries[l][s:s + n], n, w, None if self.stats[2] is None else self.stats[2][l],
                       None if self.stats[3] is None else self.stats[3][l][s:s + n])

    def chunks(self, pool, group: int | None = None, depth: int = 32):
        if self.device == "cuda":
            yield from self._cuda_chunks(pool)
            return
        for b in bounded_imap(pool, _expert_job, self.jobs(group or 32), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


    def _cuda_chunks(self, pool):
        """The experts rounded on the GPU (nvfp4_gptq_cuda), a layer at a time and `batch` experts of a role at once;
        the pool reads the matrices."""
        import nvfp4_gptq_cuda as G
        st = self.stats
        for l in range(self.n_layers):
            got = [[None] * 3 for _ in range(self.n_expert)]
            for r in range(3):
                for s in range(0, self.n_expert, self.batch):
                    ex = range(s, min(s + self.batch, self.n_expert))
                    xs = list(pool.imap(_source_matrix, [self.entries[l][e][r] for e in ex]))
                    for x in xs:
                        if isinstance(x, str):
                            raise S.ConvertError(x)
                    cw = h = corr = None
                    if st is not None:
                        cw = np.stack([st[r // 2][l][e] for e in ex])
                        if r == 2 and st[3] is not None:
                            h = st[3][l][s:s + len(ex)]
                        elif st[2] is not None:
                            corr = st[2][l][r // 2]
                    for e, q in zip(ex, G.quantize(np.stack(xs), cw, h, corr)):
                        got[e][r] = q
            out = []
            for e in range(self.n_expert):
                t = np.array([q[2] for q in got[e]] + [0.0], dtype="<f4")
                if not (np.isfinite(t).all() and (t[:3] > 0).all()):
                    raise S.ConvertError(f"layer {l} expert {e}: a matrix scale that is not finite and positive")
                out.append(np.concatenate([nvfp4_rows(q[0], q[1]) for q in got[e]]).tobytes())
                out.append(t.tobytes())
            yield b"".join(out)


MXFP8 = 46


def mxfp8_expert_bytes(h: int, ff: int) -> int:
    """An MXFP8 expert blob [gate | up | down]: 132 bytes per 128 values, no tail (h and ff multiples of 128)."""
    return 2 * ff * (h // 128 * 132) + h * (ff // 128 * 132)


def _mxfp8_expert_job(entries):
    """MXFP8 blobs of a run of BF16 experts ([expert][role] source entries), or a message on a non-finite value."""
    out = []
    for ex in entries:
        for ent in ex:
            x = _source_matrix(ent)
            if isinstance(x, str):
                return x
            out.append(mxfp8_matrix(x))
    return b"".join(out)


class ExpertsMxfp8:
    """The routed experts of `layers` rounded once from a BF16 checkpoint's weights to MXFP8 (mxfp8_matrix), gate, up
    and down alike; every other layer keeps its blobs in `base` (path, the experts section's offset, its layout lines)."""

    GROUP = 8      # experts a job rounds

    def __init__(self, ck: Checkpoint, layers: list[int], base_layout: list[tuple[int, int, int, int, int]] | None = None,
                 base: tuple | None = None):
        """`base_layout` and `base` (see above) are None for a pack whose every layer is MXFP8, with no other pack to keep."""
        ce = CheckpointExperts(ck)
        if not ce.quantized or ce.source_form != "bf16":
            raise S.ConvertError("--experts-mxfp8 rounds a BF16 checkpoint's experts; this checkpoint's are not BF16")
        tc = ck.text
        self.h, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        if self.h % 128 or self.ff % 128:
            raise S.ConvertError(f"MXFP8 experts need widths that are multiples of 128, not {self.h} x {self.ff}")
        self.n_layers, self.n_expert = ce.n_layers, ce.n_expert
        bad = sorted(set(layers) - set(range(self.n_layers)))
        if bad:
            raise S.ConvertError(f"--experts-mxfp8: layers {bad} do not exist (the model has {self.n_layers})")
        if base_layout is None:
            if sorted(set(layers)) != list(range(self.n_layers)):
                raise S.ConvertError(f"--experts-mxfp8 without a base pack names every layer (0-{self.n_layers - 1})")
            base_layout, base = [(l, MXFP8, MXFP8, 0, 0) for l in range(self.n_layers)], (None, 0)
        if [x[0] for x in base_layout] != list(range(self.n_layers)):
            raise S.ConvertError("the base pack's expert layout does not list every layer once, in order")
        self.layers = frozenset(layers)
        self.entries = [[[ex[r] for r in range(3)] for ex in layer] for layer in ce.entries]
        self.base_path, self.base_off = base
        self.blob = mxfp8_expert_bytes(self.h, self.ff)
        self.layout, off = [], 0
        for l, gt, dt, boff, bb in base_layout:
            if l in self.layers:
                gt, dt, bb = MXFP8, MXFP8, self.blob
            self.layout.append((l, gt, dt, off, bb, boff))
            off += bb * self.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        return S.nvfp4_layout_text(self.n_expert, self.total, [x[:5] for x in self.layout])

    def parts(self, pool, depth: int = 16):
        """The experts section as add_parts parts: a layer's MXFP8 blobs streamed, another layer's base bytes copied."""
        from model_file import Stream
        for l, _, _, _, bb, boff in self.layout:
            if l not in self.layers:
                yield (self.base_path, self.base_off + boff, bb * self.n_expert)
                continue

            def chunks(l=l):
                jobs = (self.entries[l][s:s + self.GROUP] for s in range(0, self.n_expert, self.GROUP))
                for b in bounded_imap(pool, _mxfp8_expert_job, jobs, depth):
                    if isinstance(b, str):
                        raise S.ConvertError(f"layer {l}: {b}")
                    yield b
            yield Stream(bb * self.n_expert, chunks())

    def repack_text(self) -> str:
        return ("layers " + ", ".join(map(str, sorted(self.layers))) + ": rounded once from the BF16 weights to MXFP8 "
                "(type 46; gate, up and down): per 32 values the UE8M0 scale that brings the largest magnitude within "
                "448, E4M3 to nearest (ties to even); no tail")
