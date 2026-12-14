"""Beijing's HIPS: field blanks and filter lots (3 December 2026). Needs the SPARTAN HIPS network bundle (Drive).

Beijing is the outlier among SPARTAN's ceilings (tau_inf 0.75 against its aethalometer, docs/notes/hips-ceiling-evidence-2026-11-30.md).
ceiling_season_test_20261203.py shows that most of that is the aethalometer (FTIR EC is sublinear against it too, 0.79,
where it is linear at Addis and Delhi), but HIPS against FTIR EC still bends more than the curve predicts (0.73 against 0.89).
This script checks the two HIPS-side explanations the 30 Nov doc asked for:

  blanks  HIPS on Beijing (CHTS) field blanks against the network's: a high blank, subtracted from light and heavy filters
          alike, flattens Fabs against loading.
  lots    Fabs per FTIR EC by filter lot at Beijing, on light filters (tau < median) where the loading effect is small: a
          step between lots is a level change that a fit can read as a bend.

    uv run --no-sync python research/improve_hips_offset/beijing_hips_lots_20261203.py [--hips-bundle DIR]

Finds the bundle as export_spartan_filter_checks.py does (--hips-bundle, $AETHMODULAR_SPARTAN_HIPS_BUNDLE, or the Drive copy).
Prints each bundle file's columns first, so a run on an unfamiliar bundle still says where the HIPS blank values are.
Writes research/improve_hips_offset/output/beijing_hips_lots_20261203.json (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gallery/data"))
import export_spartan_filter_checks as fc  # noqa: E402  (hips_bundle, load_bundle_filters)

D = ROOT / "gallery/app/public/data"
OUT = ROOT / "research/improve_hips_offset/output/beijing_hips_lots_20261203.json"
SITE = "CHTS"


def r(v, nd=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def describe_bundle(bundle: Path) -> dict:
    files = {}
    for p in sorted(bundle.glob("*.csv")):
        try:
            cols = list(pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns)
        except Exception as e:  # noqa: BLE001
            cols = [f"<unreadable: {e}>"]
        files[p.name] = cols
        print(f"  {p.name}: {cols}")
    return files


def hips_on_blanks(bundle: Path, filters: pd.DataFrame) -> dict:
    """Any bundle table with a Fabs/HIPS column, joined to field blanks (ExternalFilterType FB)."""
    fb_ids = set(filters.loc[filters.ExternalFilterType == "FB", "ExternalFilterId"].astype(str))
    out = {}
    for p in sorted(bundle.glob("*.csv")):
        t = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        val = [c for c in t.columns if "fabs" in c.lower() or c.lower() in ("hips", "hips_fabs", "abs", "absorption")]
        key = [c for c in t.columns if c.lower() in ("externalfilterid", "filter_id", "filterid", "externalid")]
        if not val or not key:
            continue
        t = t[t[key[0]].astype(str).isin(fb_ids)].copy()
        if t.empty:
            continue
        t["code"] = t[key[0]].astype(str).str[:4]
        v = pd.to_numeric(t[val[0]], errors="coerce")
        t = t.assign(v=v).dropna(subset=["v"])
        site = t[t.code == SITE].v
        out[p.name] = {"column": val[0], "network_n": int(len(t)), "network_median": r(t.v.median()), "network_p90": r(t.v.quantile(0.9)),
                       "site_n": int(len(site)), "site_median": r(site.median()), "site_values": [r(x) for x in sorted(site)][:60],
                       "by_site_median": {k: r(g.v.median()) for k, g in t.groupby("code") if len(g) >= 5}}
    return out


def lots(filters: pd.DataFrame) -> dict:
    ref = pd.DataFrame(json.loads((D / "spartan_reference.json").read_text())["rows"])
    ref = ref[(ref.code == SITE) & ~ref.excluded]
    lot = filters[filters.ExternalFilterType == "PM2.5"].drop_duplicates("base").set_index("base").ExternalLotId
    ref = ref.assign(lot=ref.id.map(lot), tau=ref["HIPS Fabs"] * ref["Sampled volume"] / 353.0)
    x = ref[(ref["HIPS Fabs"] > 0) & (ref["EC (FTIR)"] > 0)].copy()
    x["ratio"] = x["HIPS Fabs"] / x["EC (FTIR)"]
    light = x[x.tau < x.tau.median()]
    by = light.groupby("lot").agg(n=("ratio", "size"), ratio_median=("ratio", "median"), first=("date", "min"), last=("date", "max"),
                                  tau_median=("tau", "median"))
    print(by.to_string())
    return {"n_light": int(len(light)), "n_lot_known": int(light.lot.notna().sum()),
            "by_lot_light_filters": {str(k): {c: (r(v) if c not in ("first", "last") else v) for c, v in row.items()} for k, row in by.iterrows()},
            "ratio_spread_between_lots": r(by[by.n >= 5].ratio_median.max() / by[by.n >= 5].ratio_median.min()) if (by.n >= 5).sum() >= 2 else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hips-bundle", default=None)
    args = ap.parse_args()
    bundle = fc.hips_bundle(args.hips_bundle)
    if bundle is None:
        sys.exit("no SPARTAN HIPS bundle found: pass --hips-bundle DIR or set AETHMODULAR_SPARTAN_HIPS_BUNDLE (needs Drive)")
    print(f"bundle: {bundle}")
    files = describe_bundle(bundle)
    filters = fc.load_bundle_filters(bundle)
    fb = filters[filters.ExternalFilterType == "FB"].assign(code=lambda f: f.ExternalFilterId.str[:4])
    mass = pd.to_numeric(fb.MassCollectedOnFilter, errors="coerce")
    payload = {"bundle_files": files,
               "field_blank_mass_ug": {"site_n": int((fb.code == SITE).sum()), "site_median": r(mass[fb.code == SITE].median(), 2),
                                       "network_median": r(mass.median(), 2)},
               "hips_on_field_blanks": hips_on_blanks(bundle, filters),
               "lots": lots(filters)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, allow_nan=False, default=str))
    print(json.dumps({k: v for k, v in payload.items() if k != "bundle_files"}, indent=1, default=str)[:4000])
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
