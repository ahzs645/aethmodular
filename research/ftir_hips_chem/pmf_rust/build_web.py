"""Build the local PMF explorer. Embed layout metadata and random starts, never spectra or results."""

import argparse
import base64
import hashlib
import io
import itertools
import json
import struct
import zipfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SHAPES = {"X": (101, 1591), "F": (5, 1591), "K": (101, 5), "V": (101,), "blank": (19, 1591)}


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def describe(src):
    """Each local ZIP header may contain extra fields (e.g. ZIP64). Derive offsets for this bundle."""
    raw = src.read_bytes()
    fields = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name, shape in SHAPES.items():
            entry = archive.getinfo(f"{name}.npy")
            if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError(f"Unsupported compression for {name}")
            file_len, extra_len = struct.unpack_from("<HH", raw, entry.header_offset + 26)
            start = entry.header_offset + 30 + file_len + extra_len
            arr = np.load(io.BytesIO(archive.read(entry)), allow_pickle=False)
            if arr.shape != shape or arr.dtype.str != "<f8" or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite little-endian float64 {name} with shape {shape}")
            if name == "V" and (arr <= 0).any():
                raise ValueError("Sample volumes must be positive")
            fields[name] = dict(
                start=start,
                length=entry.compress_size,
                header=entry.file_size - arr.nbytes,
                compressed=entry.compress_type == zipfile.ZIP_DEFLATED,
                columnMajor=bool(arr.flags.f_contiguous and arr.ndim == 2),
            )
        ids = np.load(io.BytesIO(archive.read("ids.npy")), allow_pickle=False)
        if ids.shape != (19,) or len(set(ids)) != 19:
            raise ValueError("Expected 19 distinct ETAD field blank IDs")
        numbers = [str(s)[5:9] for s in ids]
        if any(
            not n.isascii() or not n.isdigit() or str(s) != f"ETAD-{n}-7"
            for n, s in zip(numbers, ids)
        ):
            raise ValueError("Invalid ETAD field blank ID")
    return dict(fields=fields, ids=numbers, hash=hashlib.sha256(raw).hexdigest(), size=len(raw))


def build(src, dest, module):
    if dest.suffix.lower() != ".html" or src.resolve() == dest.resolve():
        raise ValueError("Write to a separate .html file")
    bundle = describe(src)
    starts = {}
    for m in (398, 1591):
        for seed in (1, 10, 100):
            rng = np.random.default_rng(seed)
            init = rng.uniform(0.2, 1.8, size=(m + 101) * 5)
            starts[f"{m}_{seed}"] = encoded(init.astype("<f8").tobytes())
    order = np.random.default_rng(12).permutation(50388)
    sets = list(itertools.combinations(range(19), 12))
    bundle.update(
        wasm=encoded(module.read_bytes()), starts=starts, first=sets[order[0]], example=sets[40725]
    )
    page = (HERE / "web/template.html").read_text(encoding="utf-8")
    page = page.replace("__WORKER__", (HERE / "web/worker.js").read_text(encoding="utf-8"))
    dest.write_text(
        page.replace("__BUNDLE__", json.dumps(bundle, separators=(",", ":"))), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.input, args.output, HERE / "target/wasm32-unknown-unknown/release/pmf5.wasm")
