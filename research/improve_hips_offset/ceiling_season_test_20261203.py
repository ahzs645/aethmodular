"""Is the Addis season effect in HIPS-per-EC the loading ceiling in disguise? (3 December 2026)

The two 30 Nov notes point the Addis ceiling tau_inf two ways: SPARTAN's own aethalometer gives 1.9 to 2.2
(docs/notes/hips-ceiling-evidence-2026-11-30.md), and IMPROVE without smoke gives about 3 (docs/notes/hips-alpha-tau-2026-11-30.md).
At Addis the ceiling, the FTIR intercept and the season difference in absorption per EC trade off: the sampled volume
never changes and Kiremt's filters are the darkest, so "tau_inf 3 and Bega absorbs 1.4x more per EC" and "tau_inf 2 and
most of the season gap is the loading effect" fit the FTIR data about equally. See docs/notes/hips-ceiling-position-2026-12-03.md.

This script separates them with references that do not involve FTIR:

  A  FTIR EC (committed linearise.json): the ceiling at which the FTIR-on-linearised-HIPS intercept is zero, pooled and
     with a slope per season, and Bega/Kiremt HIPS per FTIR EC at each ceiling. Runs anywhere.
  B  Aethalometer (committed 9am pickles): HIPS tau against aethalometer loading with one absorption per ug for the
     record, and with one per season. If tau_inf stays near 2 once each season has its own a, the low end holds and the
     season gap in HIPS per FTIR EC is mostly loading (or FTIR). If it rises to about 3, the season effect is real
     absorption. Also HIPS/aethalometer by season at each ceiling: the ceiling that makes it flat across seasons.
  C  Beijing, the outlier (tau_inf 0.75 against its aethalometer): whether the bend survives dropping the filters whose
     window is long or whose daily coverage is thin, and whether it tracks date (lots and HIPS batches run in date order).

    uv run --no-sync python research/improve_hips_offset/ceiling_season_test_20261203.py            # about 1 min
    uv run --no-sync python research/improve_hips_offset/ceiling_season_test_20261203.py --minute   # B on the minute
        windows as well (needs gallery/app/public/data/experimental/aeth_loading_k.json, built from Drive; see the doc)

Writes research/improve_hips_offset/output/ceiling_season_test_20261203.json (git-ignored) and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gallery/data"))
import export_spartan_curve as sc  # noqa: E402  (hyper, deming)

D = ROOT / "gallery/app/public/data"
PICKLES = ROOT / "research/ftir_hips_chem/processed_sites"
OUT = ROOT / "research/improve_hips_offset/output/ceiling_season_test_20261203.json"
AREA_DIV, MAC, LAM = 353.0, 10.0, 2.96
SEED, N_BOOT = 20261203, 400
GRID = (1.6, 1.9, 2.0, 2.26, 2.5, 3.0, 3.26)
SEASONS = ("Bega", "Belg", "Kiremt")


def r(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# ----------------------------------------------------------------------------- data
def load():
    lin = json.loads((D / "hips_linearise/linearise.json").read_text())
    ref = {row["id"]: row for row in json.loads((D / "spartan_reference.json").read_text())["rows"]}
    windows = json.loads((D / "weather/filters.json").read_text())["windows"]
    season = {f["id"]: f["season"] for f in lin["filters"]}
    return lin, ref, windows, season


def pickle_pairs(name: str, code: str, windows: dict, ref: dict, column="IR BCc") -> pd.DataFrame:
    """Filter-window mean of the 9am daily BC (half the window's days needed), as export_hips_ceiling_evidence does."""
    df = pd.read_pickle(PICKLES / f"df_{name}_9am_resampled.pkl")
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[df[column].notna()].copy()
    df["d"] = pd.to_datetime(df["day_9am"]).dt.tz_localize(None).dt.normalize()
    bc = df.set_index("d")[column]
    rows = []
    for fid, w in sorted(windows.items()):
        if not fid.startswith(code + "-"):
            continue
        row = ref.get(fid, {})
        fabs, V = row.get("HIPS Fabs"), row.get("Sampled volume")
        if row.get("excluded") or not (isinstance(fabs, (int, float)) and isinstance(V, (int, float)) and fabs > 0 and V > 0):
            continue
        a, b = pd.Timestamp(w[0]).normalize(), pd.Timestamp(w[1]).normalize()
        days = pd.date_range(a, b - pd.Timedelta(days=1) if b > a else a)
        v = bc.reindex(days)
        if v.notna().sum() >= max(1, 0.5 * len(days)) and v.mean() > 0:
            rows.append({"id": fid, "date": row.get("date"), "X": v.mean() / 1000 * V, "tau": fabs * V / AREA_DIV,
                         "window_days": len(days), "coverage": float(v.notna().mean()), "V": V})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- fits
def fit_groups(X, t, g, offset=False):
    """log tau = log(c + hyper(a_g X, T)): one a per group, one shared T (bounded 0.3..50). Returns (T, {g: a}, c, rss)."""
    G = sorted(set(g))
    idx = np.array([G.index(x) for x in g])
    lt = np.log(t)

    def unpack(q):
        a = np.exp(q[:len(G)])
        return a, np.exp(q[len(G)]), (q[len(G) + 1] if offset else 0.0)

    def res(q):
        a, T, c = unpack(q)
        return np.log(np.maximum(c + sc.hyper(a[idx] * X, T), 1e-6)) - lt

    x0 = [np.log(np.median(t[idx == k] / X[idx == k])) for k in range(len(G))] + [np.log(2.0)] + ([0.0] if offset else [])
    lb = [-10.0] * len(G) + [np.log(0.3)] + ([-1.0] if offset else [])
    ub = [5.0] * len(G) + [np.log(50.0)] + ([1.5] if offset else [])
    q = optimize.least_squares(res, x0, bounds=(lb, ub)).x
    a, T, c = unpack(q)
    return float(T), dict(zip(G, map(float, a))), float(c), float(np.sum(res(q) ** 2))


def boot_groups(X, t, g, offset=False, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        j = rng.integers(0, len(X), len(X))
        if len(set(g[j])) < len(set(g)):
            continue
        out.append(fit_groups(X[j], t[j], g[j], offset)[0])
    b = np.array(out)
    return {"lo": r(np.percentile(b, 5)), "hi": r(np.percentile(b, 95)), "share_at_bound": r(np.mean(b > 49), 3), "n_boot": len(b)}


def aic(rss, n, k):
    return n * np.log(rss / n) + 2 * k


def ceiling_report(X, t, g, label):
    n = len(X)
    one = fit_groups(X, t, np.array(["all"] * n))
    per = fit_groups(X, t, g)
    per_off = fit_groups(X, t, g, offset=True)
    res = {
        "label": label, "n": int(n), "n_by_season": {s: int(np.sum(g == s)) for s in sorted(set(g))},
        "tau_median_by_season": {s: r(np.median(t[g == s])) for s in sorted(set(g))},
        "one_a": {"tau_inf": r(one[0]), **boot_groups(X, t, np.array(["all"] * n))},
        "a_per_season": {"tau_inf": r(per[0]), **boot_groups(X, t, g), "a": {k: r(v, 5) for k, v in per[1].items()}},
        "a_per_season_offset": {"tau_inf": r(per_off[0]), "c": r(per_off[2]), **boot_groups(X, t, g, offset=True)},
        "delta_aic_per_season_vs_one": r(aic(per[3], n, 2 + len(set(g)) - 1) - aic(one[3], n, 2), 2),
    }
    # HIPS (linearised at T) per unit aethalometer loading, by season: the ceiling that makes it flat
    flat = {}
    for T in GRID:
        if np.any(t >= 0.97 * T):
            flat[str(T)] = None
            continue
        ratio = sc.inv(t, T) / X
        m = {s: float(np.median(ratio[g == s])) for s in SEASONS if np.any(g == s)}
        flat[str(T)] = {**{s: r(v, 4) for s, v in m.items()}, "bega_over_kiremt": r(m["Bega"] / m["Kiremt"]) if "Bega" in m and "Kiremt" in m else None}
    res["hips_per_aeth_by_season"] = flat
    return res


# ----------------------------------------------------------------------------- A: FTIR EC
def part_a(lin) -> dict:
    F = [f for f in lin["filters"] if f["ftir"] is not None and f["hips_bc"] is not None]
    tau = np.array([f["tau"] for f in F])
    hb = np.array([f["hips_bc"] for f in F])
    ft = np.array([f["ftir"] for f in F])
    seas = np.array([f["season"] for f in F])

    def intercept(T, i, by_season):
        x = hb[i] / (1 - tau[i] / T)
        if not by_season:
            return sc.deming(x, ft[i], LAM)[1]
        cols = [np.ones(len(i))] + [x * (seas[i] == s) for s in SEASONS]
        return np.linalg.lstsq(np.column_stack(cols), ft[i], rcond=None)[0][0]

    def zero(i, by):
        try:
            return optimize.brentq(lambda T: intercept(T, i, by), 1.5, 8.0)
        except ValueError:
            return np.nan

    rng = np.random.default_rng(SEED)
    a = np.arange(len(ft))
    out = {"n": int(len(ft)), "tau_median_by_season": {s: r(np.median(tau[seas == s])) for s in SEASONS}}
    for by, key in ((False, "zero_intercept_pooled_deming"), (True, "zero_intercept_slope_per_season_ols")):
        b = np.array([zero(rng.integers(0, len(a), len(a)), by) for _ in range(N_BOOT)])
        out[key] = {"tau_inf": r(zero(a, by)), "lo": r(np.nanpercentile(b, 5)), "hi": r(np.nanpercentile(b, 95))}
    grid = []
    for T in GRID:
        x = hb / (1 - tau / T)
        s, c = sc.deming(x, ft, LAM)
        m = {s_: float(np.median(x[seas == s_] / ft[seas == s_])) for s_ in SEASONS}
        grid.append({"tau_inf": T, "slope": r(s), "intercept": r(c, 2), "mac_for_slope_1": r(MAC / s, 1),
                     "median_factor": r(np.median(1 / (1 - tau / T)), 2), "bega_over_kiremt": r(m["Bega"] / m["Kiremt"])})
    out["grid"] = grid
    return out


# ----------------------------------------------------------------------------- B: aethalometer
def part_b(ref, windows, season, minute: bool) -> dict:
    out = {}
    for column in ("IR BCc", "Red BCc", "IR BC1 smoothed"):
        p = pickle_pairs("Jacros", "ETAD", windows, ref, column)
        p["season"] = p.id.map(season)
        p = p.dropna(subset=["season"])
        out[f"pickle_{column}"] = ceiling_report(p.X.to_numpy(), p.tau.to_numpy(), p.season.to_numpy(), f"Addis, Jacros 9am pickle, {column}")
    if minute:
        aeth = json.loads((D / "experimental/aeth_loading_k.json").read_text())
        import export_hips_ceiling_evidence as ev  # noqa: E402
        _, pts, _ = ev.aeth_minute_site("ETAD-JACROS", aeth, ref)
        p = pd.DataFrame(pts)
        p["season"] = p.id.map(season)
        p = p.dropna(subset=["season"])
        out["minute_ir_tape"] = ceiling_report(p.x.to_numpy(), p.tau.to_numpy(), p.season.to_numpy(), "Addis, minute windows, IR BC1 at the tape-step k")
    return out


# ----------------------------------------------------------------------------- C: Beijing
def part_c(ref, windows) -> dict:
    p = pickle_pairs("Beijing", "CHTS", windows, ref)
    p["date"] = pd.to_datetime(p["date"])
    X, t = p.X.to_numpy(), p.tau.to_numpy()

    def one(mask, label):
        if mask.sum() < 15:
            return {"label": label, "n": int(mask.sum()), "tau_inf": None}
        T, a, _, _ = fit_groups(X[mask], t[mask], np.array(["all"] * int(mask.sum())))
        b = boot_groups(X[mask], t[mask], np.array(["all"] * int(mask.sum())), n=300)
        return {"label": label, "n": int(mask.sum()), "tau_inf": r(T), **b, "tau_p90": r(np.percentile(t[mask], 90))}

    res = {"n": int(len(p)), "window_days": {"median": r(p.window_days.median(), 1), "max": int(p.window_days.max())},
           "fits": [one(np.ones(len(p), bool), "all"),
                    one(p.window_days.to_numpy() <= 9, "window <= 9 days"),
                    one(p.coverage.to_numpy() >= 0.9, "aethalometer coverage >= 90 % of window days"),
                    one((p.date < p.date.median()).to_numpy(), "first half by date"),
                    one((p.date >= p.date.median()).to_numpy(), "second half by date")]}
    # HIPS per aethalometer loading against date at low tau (a level change by date = lot or HIPS batch, not loading)
    light = t < np.percentile(t, 50)
    yr = (p.date - p.date.min()).dt.days.to_numpy() / 365.25
    res["light_filters_log_ratio_per_year"] = r(np.polyfit(yr[light], np.log(t[light] / X[light]), 1)[0], 3)
    res["light_filters_n"] = int(light.sum())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minute", action="store_true", help="also fit the minute windows (needs experimental/aeth_loading_k.json)")
    args = ap.parse_args()
    lin, ref, windows, season = load()
    payload = {"source": "research/improve_hips_offset/ceiling_season_test_20261203.py", "seed": SEED, "n_boot": N_BOOT,
               "A_ftir": part_a(lin), "B_aethalometer": part_b(ref, windows, season, args.minute), "C_beijing": part_c(ref, windows)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, allow_nan=False))
    A = payload["A_ftir"]
    print("A  FTIR EC, zero-intercept ceiling: pooled", A["zero_intercept_pooled_deming"], "| slope per season", A["zero_intercept_slope_per_season_ols"])
    for g in A["grid"]:
        print(f"   tau_inf {g['tau_inf']:>4}: {g['slope']:.3f}x {g['intercept']:+.2f}  MAC {g['mac_for_slope_1']:>5}  Bega/Kiremt {g['bega_over_kiremt']}")
    for k, v in payload["B_aethalometer"].items():
        print(f"B  {v['label']}: n {v['n']}  one a {v['one_a']['tau_inf']} [{v['one_a']['lo']}, {v['one_a']['hi']}]  "
              f"a per season {v['a_per_season']['tau_inf']} [{v['a_per_season']['lo']}, {v['a_per_season']['hi']}] (dAIC {v['delta_aic_per_season_vs_one']})  "
              f"+offset {v['a_per_season_offset']['tau_inf']} c {v['a_per_season_offset']['c']}")
        print("   HIPS/aeth Bega/Kiremt by ceiling:", {T: (x or {}).get("bega_over_kiremt") for T, x in v["hips_per_aeth_by_season"].items()})
    C = payload["C_beijing"]
    print(f"C  Beijing: n {C['n']}, window days median {C['window_days']['median']} max {C['window_days']['max']}; light-filter HIPS/aeth trend {C['light_filters_log_ratio_per_year']} log/yr")
    for f in C["fits"]:
        print("  ", f)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
