"""NemoChonk GGUF text weights with the release's Tekken, MTP and optional vision components."""
from __future__ import annotations

import re

import numpy as np

import checkpoint_mistral5 as M
import gguf_rows as R
import model_sections as S
from gguf_reader import GGUFFile

# Native expert rows supported by both grouped products and the CPU pool.
EXPERT_TYPES = {8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39}


def head_major(x, heads, steps):
    """Undo the GGUF update-major permutation of GDP K, V and beta rows."""
    return x.reshape(steps, heads, -1, x.shape[1]).swapaxes(0, 1).reshape(x.shape)


def residual_logits(x, kind, forget):
    """Reconstruct the logits consumed by read_norm and write_streams from folded coefficients."""
    if kind == "retain":
        matrix = x.reshape(3, 3)
        if np.any(matrix != np.diag(np.diag(matrix))) or forget <= 0:
            raise S.ConvertError("expected diagonal residual retention")
        x = 1 - (1 - matrix.diagonal()) / forget
    elif kind == "write":
        x = x / 2
    if not np.isfinite(x).all() or np.any((x < -0.005) | (x > 1.005)):
        raise S.ConvertError(f"invalid residual {kind} coefficients")
    # F16 rounding of the diagonal can put an endpoint just outside [0, 1].
    p = np.clip(x.astype(np.float64), 1e-12, 1 - 1e-12)
    return (np.log(p) - np.log1p(-p)).astype("<f4")


def dense_job(args):
    path, offset, dtype, cols, count, out, heads, steps = args
    x = R.read_f32(path, offset, count * R.row_bytes(dtype, cols), dtype).reshape(count, cols)
    if heads:
        x = head_major(x, heads, steps)
    if out == "BF16":
        return R.f32_to_bf16(x).tobytes()
    return M.mxfp8_scaled(x, None)


class Source:
    def __init__(self, paths, g):
        self.tensors = {}
        files = [GGUFFile(path) for path in paths]
        S.check_split(files)
        self.kv = files[0].metadata
        if self.kv.get("general.architecture") != "nemochonk":
            raise S.ConvertError(f"{paths[0]}: expected nemochonk")
        for path, f in zip(paths, files):
            if f.metadata.get("general.architecture", "nemochonk") != "nemochonk":
                raise S.ConvertError(f"{path}: expected nemochonk")
            end = path.stat().st_size
            previous = f.data_start
            for t in sorted(f.tensors, key=lambda t: t.offset):
                off = f.data_start + t.offset
                n = t.expected_bytes()
                if not n or off < previous or off + n > end or t.name in self.tensors:
                    raise S.ConvertError(f"{path}: invalid, truncated or duplicate tensor {t.name}")
                self.tensors[t.name] = (str(path), off, t)
                previous = off + n

        blocks = re.findall(r"[M*][-E]?", g.pattern)
        self.block = [i for i, b in enumerate(blocks) for _ in b]
        for key, expected in {
            "block_count": len(blocks), "embedding_length": g.n_embd, "expert_count": g.n_expert,
            "expert_used_count": g.top_k, "moe_latent_size": g.latent, "attention.head_count": g.n_head,
            "attention.head_count_kv": [int("*" in b) for b in blocks],
            "expert_feed_forward_length": [g.ff_exp if "E" in b else 0 for b in blocks],
            "feed_forward_length": [g.ff if "-" in b else 0 for b in blocks],
            "ssm.group_count": g.gdp_heads, "ssm.conv_kernel": g.gdp_conv,
            "hyper_connection.count": 3, "router_bias_space": "score",
        }.items():
            if self.kv.get("nemochonk." + key) != expected:
                raise S.ConvertError(f"nemochonk.{key} disagrees with params.json")

    def need(self, name, shape):
        if name not in self.tensors:
            raise S.ConvertError(f"missing GGUF tensor {name}")
        path, off, t = self.tensors[name]
        # GGUF quantizers may retain trailing singleton axes.
        dims = t.shape + [1] * max(0, len(shape) - len(t.shape))
        if dims != list(reversed(shape)) + [1] * (len(dims) - len(shape)):
            raise S.ConvertError(f"{name}: GGUF shape {t.shape}, expected {list(reversed(shape))}")
        return path, off, t


class Plan(M.Plan):
    """Reuse the release's complete tensor plan. Only text weights come from GGUF."""

    def __init__(self, ck, g, vision, source):
        self.source = source
        super().__init__(ck, g, vision)

    def split(self, name):
        if not name.startswith("blk."):
            return "", name
        _, layer, key = name.split(".")
        return f"blk.{self.source.block[int(layer)]}.", key

    def f32(self, name, src, shape):
        if name.startswith(("mtp.", "v.")):
            return super().f32(name, src, shape)
        prefix, key = self.split(name)
        suffix = {
            "gdp_a_log": "ssm_a.weight", "gdp_dt_bias": "ssm_dt.bias", "gdp_norm": "ssm_norm.weight",
            "moe_router_bias": "exp_probs_b.bias", "moe_norm": "ffn_pre_exp_norm.weight",
            "moe_lat_norm": "ffn_routed_norm.weight", "idx_q_norm": "indexer.q_norm.weight",
            "idx_q_norm_b": "indexer.q_norm.bias", "idx_k_norm": "indexer.k_norm.weight",
            "idx_k_norm_b": "indexer.k_norm.bias",
        }.get(key, key + ".weight")
        kind = "read" if key == "readout" else key.split("_")[-1]
        if kind in ("read", "write", "retain"):
            suffix = "hc_" + ("head_read" if key == "readout" else key.replace("retain", "mix")) + ".weight"
        path, off, t = self.source.need(prefix + suffix, [3, 3] if kind == "retain" else shape)

        def produce():
            x = R.read_f32(path, off, t.expected_bytes(), t.type_name)
            if kind in ("read", "write", "retain"):
                x = residual_logits(x, kind, self.ck.params["residual"]["wide_residual"]["retention"]["max_forget"])
            if key == "gdp_a_log":
                if not np.all(x < 0):
                    raise S.ConvertError(f"{t.name}: expected negative decay")
                x = np.log(-x)
            return x.astype("<f4").tobytes()
        self.add(name, "F32", shape, produce, "gguf_f32")

    def conv(self, name, srcs, rows, k):
        prefix, _ = self.split(name)
        path, off, t = self.source.need(prefix + "ssm_conv1d.weight", [sum(rows), k])

        def produce():
            x = R.read_f32(path, off, t.expected_bytes(), t.type_name).reshape(-1, k)
            q, key, v = np.split(x, np.cumsum(rows[:-1]))
            return q.tobytes() + b"".join(head_major(a, self.g.gdp_heads, self.g.gdp_n).tobytes() for a in (key, v))
        self.add(name, "F32", [sum(rows), k], produce, "gguf_conv")

    def matrix(self, name, rows, cols, out, pad_to=0):
        prefix, key = self.split(name)
        suffixes = {
            "gdp_in": ("attn_q", "attn_k", "attn_v", "attn_gate"), "gdp_out": ("attn_output",),
            "gdp_ab": ("ssm_alpha", "ssm_beta"), "attn_qkv": ("attn_q", "attn_k", "attn_v"),
            "attn_out": ("attn_output",), "idx_q": ("indexer.attn_q_b",),
            "idx_kw": ("indexer.attn_k", "indexer.proj"), "moe_router": ("ffn_gate_inp",),
            "moe_lat_down": ("ffn_latent_down",), "moe_lat_up": ("ffn_latent_up",),
            "shexp_up": ("ffn_up_shexp",), "shexp_down": ("ffn_down_shexp",),
        }.get(key, (key,))
        jobs = []
        for suffix, n in zip(suffixes, rows, strict=True):
            path, off, t = self.source.need(prefix + suffix + ".weight", [n, cols])
            stride = R.row_bytes(t.type_name, cols)
            permute = key.startswith("gdp_") and suffix in ("attn_k", "attn_v", "ssm_beta")
            # A job holds complete heads of all updates or a contiguous slice of ordinary rows.
            chunk = n if permute else M.ROWS_PER_JOB
            for start in range(0, n, chunk):
                jobs.append((dense_job, (path, off + start * stride, t.type_name, cols, min(chunk, n - start),
                                         out, self.g.gdp_heads if permute else 0, self.g.gdp_n)))
        pad = -sum(rows) % pad_to if pad_to else 0
        if pad:
            jobs.append((bytes, pad * cols * 2))
        self.add(name, out, [sum(rows) + pad, cols], ("gguf", jobs), "gguf_" + out.lower())

    def mx_jobs(self, spec):
        if spec[0] == "gguf":
            yield from spec[1]
        else:
            yield from super().mx_jobs(spec)

    def mx(self, name, srcs, rows, cols, own=False):
        if name.startswith("mtp."):
            return super().mx(name, srcs, rows, cols, own)
        self.matrix(name, rows, cols, "MXFP8")

    def bf16(self, name, src, shape):
        if name.startswith(("mtp.", "v.")):
            return super().bf16(name, src, shape)
        self.matrix(name, [shape[0]], shape[1], "BF16")

    def bf16_cat(self, name, srcs, rows, cols, pad_to=0):
        if name.startswith(("mtp.", "v.")):
            return super().bf16_cat(name, srcs, rows, cols, pad_to)
        self.matrix(name, rows, cols, "BF16", pad_to)


class Experts(M.Experts):
    def __init__(self, ck, g, source):
        super().__init__(ck, g, mtp_only=True)
        self.layers, self.stored = [], []
        offset = 0
        for layer, i in enumerate(g.moe):
            pair, types = [], []
            for role, rows, cols in (("up", g.ff_exp, g.latent), ("down", g.latent, g.ff_exp)):
                name = f"blk.{source.block[i]}.ffn_{role}_exps.weight"
                path, start, t = source.need(name, [g.n_expert, rows, cols])
                if t.type_id not in EXPERT_TYPES:
                    raise S.ConvertError(f"{name}: unsupported expert type {t.type_name}")
                pair.extend((path, start, rows * R.row_bytes(t.type_name, cols)))
                types.append(t.type_id)
            self.stored.append(pair)
            size = pair[2] + pair[5]
            self.layers.append((layer, *types, offset, size))
            offset += size * g.n_expert
        if g.mtp:
            self.layers.append((len(g.moe), M.MXFP4, M.MXFP4, offset, self.blob_bytes))
            offset += self.blob_bytes * g.n_expert
        self.total = offset

    def jobs(self):
        for pair in self.stored:
            for e in range(0, self.g.n_expert, M.EXPERTS_PER_JOB):
                yield R.expert_stored_job, (*pair, e, min(e + M.EXPERTS_PER_JOB, self.g.n_expert))
        yield from super().jobs()


def prepare(paths, directory, vision, name):
    components = [directory / "mtp.safetensors"]
    if vision:
        components.append(directory / "vision.safetensors")
    ck = M.Checkpoint(directory, components if components[0].is_file() else None)
    g = M.Geometry(ck.params)
    if not g.mtp or g.gdp_n != 3 or ck.params["squared_relu_tanh_clamp_scale"] != 16:
        raise S.ConvertError("expected Mistral 5 Nano Preview with three GDP updates and MTP")
    source = Source(paths, g)
    plan = Plan(ck, g, vision, source)
    experts = Experts(ck, g, source)
    name = name or re.sub(r"-00001-of-\d{5}$", "", paths[0].stem)
    kv = M.model_kv(ck, g, name, vision)
    if kv["tokenizer.ggml.tokens"] != source.kv.get("tokenizer.ggml.tokens"):
        raise S.ConvertError("GGUF vocabulary does not match tekken.json")
    kv["general.file_type"] = source.kv.get("general.file_type", experts.layers[0][1])
    ck.files.extend(paths)
    return ck, plan, experts, name, kv
