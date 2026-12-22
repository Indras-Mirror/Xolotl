"""Stream a single Qwen4 BF16 n-gram table into a standalone safetensors file.

Usage: python tools/convert/export_ple.py CHECKPOINT OUTPUT.safetensors

The output contains only the n-gram weights, in numeric shard order.
Source __metadata__ is intentionally omitted. Check that
the target models use the same table and indexing before sharing it. Exporting
does not change a Xolotl pack or select the table at inference time.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile

from model_sections import ConvertError, publish_pack, read_safetensors_header


def plan(directory):
    """Return the output header and ordered source extents without reading weights."""
    shards = {}
    prefix = width = None
    for path in sorted(directory.glob("*.safetensors")):
        try:
            header, base = read_safetensors_header(path)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ConvertError(f"{path}: invalid safetensors header or data offsets") from exc
        for name, t in header.items():
            if name.endswith("ngram_embedding.weight"):
                raise ConvertError(f"{name}: unsharded n-gram tables are not supported")
            match = re.fullmatch(r"(.*ngram_embedding\.)shard_(\d+)\.weight", name)
            if not match:
                continue
            index = int(match[2])
            if index in shards or prefix not in (None, match[1]):
                raise ConvertError(f"{name}: expected a single table with unique shard indices")
            shape = t.get("shape")
            if not isinstance(shape, list) or len(shape) != 2 or any(type(i) is not int or i <= 0 for i in shape):
                raise ConvertError(f"{name}: expected a nonempty matrix shape")
            if t.get("dtype") != "BF16":
                raise ConvertError(f"{name}: expected BF16 weights")
            start, end = t["data_offsets"]
            if type(start) is not int or type(end) is not int:
                raise ConvertError(f"{name}: expected integer data offsets")
            if width not in (None, shape[1]) or end - start != 2 * shape[0] * shape[1]:
                raise ConvertError(f"{name}: inconsistent row width or byte count")
            prefix, width = match[1], shape[1]
            shards[index] = name, shape, path, base + start, end - start
    index_file = directory / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
            raise ConvertError(f"{index_file}: expected a weight_map object")
        weights = index_data["weight_map"]
        expected = {k: v for k, v in weights.items() if "ngram_embedding.shard_" in k and k.endswith(".weight")}
        if expected != {name: path.name for name, _, path, _, _ in shards.values()}:
            raise ConvertError("n-gram shards do not match the checkpoint index")
    if not shards or sorted(shards) != list(range(len(shards))):
        raise ConvertError("expected n-gram shards numbered consecutively from zero")
    header, extents, pos = {}, [], 0
    for i in range(len(shards)):
        name, shape, path, start, size = shards[i]
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[pos, pos + size])
        extents.append((path, start, size))
        pos += size
    return header, extents


def write_table(output, header, extents):
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    output.write(struct.pack("<Q", len(data)))
    output.write(data)
    digest = hashlib.sha256()
    for path, offset, remaining in extents:
        with path.open("rb") as source:
            source.seek(offset)
            while remaining:
                chunk = source.read(min(remaining, 8 << 20))
                if not chunk:
                    raise ConvertError(f"{path}: truncated n-gram shard")
                output.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
    return digest.hexdigest()


def export(directory, dest):
    if dest.exists() or dest.suffix != ".safetensors" or dest.parent.resolve() == directory.resolve():
        raise ConvertError("choose a new .safetensors path outside the checkpoint directory")
    header, extents = plan(directory)
    output = NamedTemporaryFile(dir=dest.parent, delete=False)
    tmp = Path(output.name)
    try:
        with output:
            digest = write_table(output, header, extents)
        publish_pack(tmp, dest, False)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print("BF16 payload SHA-256:", export(args.checkpoint, args.output))
    except (OSError, ValueError, ConvertError) as exc:
        parser.error(str(exc))
