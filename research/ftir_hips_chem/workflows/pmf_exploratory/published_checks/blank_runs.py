"""Checkpoint handling shared by the Torch and Rust backends of workflow 14."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def blocks(order, size):
    return [order[i : i + size] for i in range(0, len(order), size)]


def validate(z, expected, path):
    """Workflow 14's fixed three-start, six-state archive. Never skip a file based on its name alone."""
    n = len(expected)
    shapes = dict(
        sets=(n,),
        objective=(n, 3),
        iterations=(n, 3),
        converged=(n, 3),
        rise=(n, 3, 6),
        scores=(n, 3, 6, 8),
    )
    if set(z) != set(shapes):
        raise ValueError(f"Unexpected fields in {path}")
    for name, shape in shapes.items():
        if z[name].shape != shape or not np.isfinite(z[name]).all():
            raise ValueError(f"Invalid {name} in {path}")
    if z["sets"].dtype.kind not in "iu" or not np.array_equal(z["sets"], expected):
        raise ValueError(f"Wrong blank sets or order in {path}")
    if (z["objective"] <= 0).any() or (z["rise"][:, :, 0] != 0).any():
        raise ValueError(f"Invalid objective or initial rise in {path}")
    steps = z["iterations"]
    if (
        (steps <= 0).any()
        or (steps > 10000).any()
        or (steps % 10).any()
        or z["converged"].dtype.kind != "b"
    ):
        raise ValueError(f"Invalid stopping information in {path}")
    scores = z["scores"]
    if (
        (scores[..., 0] < 0).any()
        or (scores[..., 3:] < 0).any()
        or not np.allclose(scores[..., 3:].sum(-1), 100, atol=0.001)
    ):
        raise ValueError(f"Invalid misfit or source shares in {path}")
    return z


def read_part(path, expected, partial=False):
    with np.load(path, allow_pickle=False) as file:
        z = dict(file)
    if partial:
        expected = expected[: len(z["sets"])]
    return validate(z, expected, path)


def replace(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def bind(out, src, protocol, adopt=False):
    """Do not mix results from different input bundles, orders or model settings."""
    path = out / "run.json"
    receipt = dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), **protocol)
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError(
                "Input or model differs from run.json. Use the original bundle or a new output folder."
            )
    else:
        if not adopt and (any(out.rglob("*.npz"))):
            raise ValueError(
                "Unlabelled checkpoints. Verify their provenance before using --adopt-legacy."
            )
        replace(path, lambda f: f.write(json.dumps(receipt, indent=2).encode()))


def collect(out, settings, parts):
    """Check the complete files and the order, including the shorter last part."""
    done = {}
    for setting in settings:
        for path in sorted((out / setting).glob("*.npz")):
            if (
                not path.stem.isdecimal()
                or int(path.stem) >= len(parts)
                or path.stem != f"{int(path.stem):03d}"
            ):
                raise ValueError(f"Unexpected checkpoint {path}")
            k = int(path.stem)
            z = read_part(path, parts[k])
            done[setting, k] = (len(z["sets"]), int(z["converged"].sum()))
    return done


def status(out, settings, parts):
    done = collect(out, settings, parts)
    total = sum(map(len, parts))
    for s in settings:
        entries = [v for (method, k), v in done.items() if method == s]
        n = sum(v[0] for v in entries)
        pending = 0
        for k, expected in enumerate(parts):
            path = out / "partial" / s / f"{k:03d}.npz"
            if (s, k) not in done and path.exists():
                pending += len(read_part(path, expected, partial=True)["sets"])
        print(
            f"{s}: {n:,}/{total:,} sets in {len(entries)} complete parts, {pending} additional saved sets, "
            f"{3 * n - sum(v[1] for v in entries)} capped starts in complete parts"
        )
    shared = sum(len(p) for k, p in enumerate(parts) if all((s, k) in done for s in settings))
    print(f"{shared:,}/{total:,} sets in complete parts across all requested methods.")
    return shared


def run(data, out, settings, parts, first, stop, solve, chunk):
    done = collect(out, settings, parts)
    todo = [
        (s, k)
        for k in range(first - 1, stop)
        for s in settings
        if len(parts[k]) and (s, k) not in done
    ]
    print(f"{len(todo)} method-parts left in requested range", flush=True)
    elapsed = {s: 0.0 for s in settings}
    processed = {s: 0 for s in settings}
    for i, (s, k) in enumerate(todo):
        started = time.monotonic()
        chosen = parts[k]
        name = f"{k:03d}.npz"
        final = out / s / name
        partial = out / "partial" / s / name
        z = read_part(partial, chosen, partial=True) if partial.exists() else None
        n = len(z["sets"]) if z else 0
        resumed = n
        while n < len(chosen):
            ids = chosen[n : n + chunk]
            batch = validate(solve(data, ids, s), ids, final)
            z = (
                batch
                if z is None
                else {field: np.concatenate((z[field], batch[field])) for field in batch}
            )
            n += len(ids)
            if n < len(chosen):
                replace(partial, lambda f: np.savez_compressed(f, **z))
                print(f"{s} part {k + 1}: saved {n}/{len(chosen)} sets", flush=True)
        replace(final, lambda f: np.savez_compressed(f, **z))
        read_part(final, chosen)
        partial.unlink(missing_ok=True)
        duration = time.monotonic() - started
        elapsed[s] += duration
        processed[s] += n - resumed
        remaining = todo[i + 1 :]
        eta = ""
        if remaining and all(processed[m] for m, _ in remaining):
            seconds = sum(elapsed[m] * len(parts[j]) / processed[m] for m, j in remaining)
            eta = f", roughly {seconds / 3600:.2f} hours left in this range"
        print(
            f"{s} part {k + 1}/{stop}: {duration:.1f} s this session, "
            f"{z['converged'].mean():.2%} converged, closest {z['scores'][..., 0].min():.4f}, "
            f"{len(remaining)} method-parts left{eta}",
            flush=True,
        )
