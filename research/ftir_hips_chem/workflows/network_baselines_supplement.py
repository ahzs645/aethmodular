"""Baselines for native SPARTAN FTIR analyses that the 19 Oct network run does not cover.

A new AQRC export adds analyses (3 Dec 2026: 123 at CLST, CLTA, INDH and INJA). Rather than
rerun the whole network, this applies the 19 Oct method unchanged to the missing ones only and
writes a separate dated folder with the 19 Oct file layout, which export_spartan_network.py
loads after the 19 Oct run:

* AIRSpec: the vendored APRLssb port, DF1=6, DF2=4, on each analysis's native grid.
* VIBES: the same 87-blank rank-70 background, the same area-preserving resampling onto its
  grid and the same fit (vibes_baseline_matrix, tau 0.1, PB loss, maxiter 10000), run locally.

    uv run python research/ftir_hips_chem/workflows/network_baselines_supplement.py --out DIR [--workers N]

The spectra come from the gallery's own shards, so rerun export_spartan_network.py first.
Nothing in the 19 Oct folder or any earlier supplement is changed; an analysis any of them already
attempted (even where that fit failed) is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
TABLES = ROOT / "research/ftir_hips_chem/output/tables"
LOT241 = TABLES / "vibes_lot241_20261026/apply"
spec = importlib.util.spec_from_file_location("nb1019", HERE.parent / "network_baselines_20261019.py")
nb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nb)


def attempted(folders):
    """Analysis ids an earlier run already attempted, by method, whatever the outcome.

    A fit that failed there (the 19 Oct run has early-stopped VIBES fits on a few field blanks) is not
    refitted here: that would change an analysis the gallery already shows, which is a separate decision.
    """
    air, vib = set(), set()
    for f in folders:
        if (f / "airspec_cases.csv").exists():
            air |= set(pd.read_csv(f / "airspec_cases.csv", dtype={"analysis_id": str}).analysis_id)
        if (f / "vibes_bundle/cases.csv").exists():
            vib |= set(pd.read_csv(f / "vibes_bundle/cases.csv", dtype={"analysis_id": str}).analysis_id)
        if (f / "cases.csv").exists():   # the lot 241/241a override layout
            vib |= set(pd.read_csv(f / "cases.csv", dtype={"analysis_id": str}).analysis_id)
    return air, vib


def current_analyses():
    """nb.native_analyses, but only from the shards the current index names.

    The native/ folder keeps content-addressed shards from earlier exports, so globbing it would read
    stale copies of a site as well and list their analyses more than once.
    """
    index = json.loads((nb.NET / "index.json").read_text())
    out, seen = [], set()
    for site in index["sites"]:
        d = json.loads(nb.gzip.decompress((nb.NET.parent / site["native"]).read_bytes()))
        for key, s in sorted(d["spectra"].items()):
            buf = nb.gzip.decompress((nb.NET.parent / s["file"]).read_bytes())
            for a in s["analyses"]:
                if a["analysis_id"] in seen:
                    raise ValueError(f"analysis {a['analysis_id']} listed twice in the current shards")
                seen.add(a["analysis_id"])
                y = nb.decode(buf, a["series"]["raw"], a["series"]["raw"]["offset"])
                wn = np.linspace(a["first"], a["last"], a["n"])
                out.append(({**a, "code": d["code"], "filter_key": key, "file": s["file"]}, wn, y))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="new folder, e.g. output/tables/network_baselines_20261203")
    ap.add_argument("--previous", type=Path, nargs="+", default=[nb.OUT, LOT241], help="runs already covering analyses")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; runs are never overwritten")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    air_done, vib_done = attempted(args.previous)
    todo = [(a, wn, y) for a, wn, y in current_analyses()
            if a["analysis_id"] not in air_done or a["analysis_id"] not in vib_done]
    if not todo:
        print("Every native analysis already has both baselines; nothing to do.")
        return
    out = args.out
    (out / "vibes_bundle").mkdir(parents=True)
    t0 = time.perf_counter()

    # AIRSpec, grouped by native grid as in the 19 Oct run
    sys.path.insert(0, str(ROOT / "research/ftir_ec_phase3/scripts"))
    from airspec_baseline import airspec_baseline_matrix
    groups, store, rec = {}, {}, []
    for a, wn, y in todo:
        if a["analysis_id"] not in air_done:
            groups.setdefault((a["first"], a["last"], a["n"]), []).append((a, y))
    for (first, last, n), items in groups.items():
        wn = np.linspace(first, last, n)
        base, _ = airspec_baseline_matrix(wn, np.stack([y for _, y in items]), df1=6, df2=4, n_jobs=args.workers, chunksize=4)
        for (a, _), b in zip(items, base):
            ok = np.isfinite(b)
            i0, i1 = int(np.argmax(ok)), int(len(ok) - np.argmax(ok[::-1]))
            store[a["analysis_id"]] = (i0, b[i0:i1].astype(np.float32))
            rec.append({"analysis_id": a["analysis_id"], "code": a["code"], "filter_key": a["filter_key"], "filter_type": a["filter_type"],
                        "start": i0, "n": i1 - i0, "native_n": n, "success": bool(ok.any())})
    if store:
        np.savez_compressed(out / "airspec_baselines.npz", **{f"a{k}_{v[0]}": v[1] for k, v in store.items()})
        pd.DataFrame(rec).to_csv(out / "airspec_cases.csv", index=False)
    print(f"AIRSpec: {len(rec)} analyses, {sum(r['success'] for r in rec)} with a baseline ({time.perf_counter() - t0:.0f} s)")

    # VIBES bundle in the 19 Oct layout, then the same per-spectrum fit
    z = np.load(nb.MODEL)
    grid = z["wn"]
    rows, X = [], []
    for a, wn, y in todo:
        if a["analysis_id"] in vib_done:
            continue
        if not np.isfinite(y).all():
            raise ValueError(f"non-finite native absorbance: analysis {a['analysis_id']}")
        v, n_ext = nb.resample(wn, y, grid)
        rows.append({"case_row": len(rows), "analysis_id": a["analysis_id"], "media_id": a["media_id"], "code": a["code"],
                     "filter_key": a["filter_key"], "filter_id": a["filter_id"], "filter_type": a["filter_type"],
                     "date": a["date"], "qc": a["qc"], "native_first": a["first"], "native_last": a["last"], "native_n": a["n"],
                     "model_channels_extended": n_ext})
        X.append(v.astype(np.float32))
    bundle = out / "vibes_bundle"
    if rows:
        cases = pd.DataFrame(rows)
        X = np.stack(X)
        np.save(bundle / "X_model_grid.npy", X)
        cases.to_csv(bundle / "cases.csv", index=False)
        np.savez_compressed(bundle / "background_model.npz", **{k: z[k] for k in z.files})
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(bundle.iterdir())}
        (bundle / "MANIFEST.json").write_text(json.dumps({
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_cases": len(cases),
            "by_type": cases.filter_type.value_counts().to_dict(), "sites": int(cases.code.nunique()),
            "model": str(nb.MODEL.relative_to(ROOT)), "model_rank": int(z["components"].shape[1]),
            "model_blanks": int(len(z["blank_ids"])), "grid": [float(grid[0]), float(grid[-1]), int(len(grid))],
            "resampling": "mean of the native linear interpolant over each model channel; ends extended flat",
            "supplements": [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in args.previous],
            "files": files, "content_hash": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}, indent=2) + "\n")
        vargs = argparse.Namespace(scripts=ROOT / "research/ftir_hips_chem/scripts", root=out / "vm", bundle=bundle,
                                   workers=args.workers, batch=max(1, len(rows)), rows="")
        nb.vibes(vargs)
        # collect, but into this folder
        nb.OUT = out
        nb.collect(argparse.Namespace(result=[out / "vm" / "checkpoints"]))
    print(f"done in {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
