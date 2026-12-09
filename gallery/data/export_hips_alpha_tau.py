#!/usr/bin/env python
"""Warren White's alpha beside our ceiling tau_inf, and whether IMPROVE's dark filters are fire smoke (30 Nov 2026).

    uv run --no-sync python gallery/data/export_hips_alpha_tau.py [--cache improve_all.parquet] [--boot 60]

Two questions from Ann's 24 Nov meeting, for the Experimental page "Warren's alpha and our ceiling"
(pages/experimental/AlphaTauStudy.tsx) and research/improve_hips_offset/hips_alpha_tau_fire_20261130.ipynb:

  alpha   Our curve tau = L / (1 + L / tau_inf), L = a x TOR EC on the filter, and White et al. (2025) Eq. 15,
          tau = -ln[h exp(-alpha x / w) + (1 - h) exp(-x / w)], w = 1 + (alpha - 1) h, h = 0.638, side by side:
          the alpha that best mimics each tau_inf (correction factors matched over tau 0 to 1.5 and over the Addis
          range 0.5 to 1.6), both families fitted to the IMPROVE group medians and the IMPROVE/CSN pairs, and what
          each does to the median Addis and Delhi filter and to the Addis fit of FTIR EC on HIPS BC.
  fire    Every IMPROVE filter on a standard 3.53 cm2 deposit: the share past tau 0.45 and past the pixelation limit
          1.016 by month, season and year, for the six urban sites, the other city sites and the rest (rural); a smoke
          flag that does not use HIPS (TOR OC/EC >= 5, the organic-rich threshold of improve_smoke_event_qc.ipynb,
          and western US in July to October); and the ceiling refitted without the smoke-flagged filters.

Inputs: hips_linearise/{improve_periods,csn,linearise}.json, experimental/spartan_curve.json, spartan_reference.json
(committed or rebuilt exports); every IMPROVE sample (export_hips_ceiling_checks.improve_all, `--cache` parquet); TOR OC
from the FTIR local database's results_tor.csv (cached beside --cache as <stem>_oc.parquet, since improve_all keeps EC
only); site states from the cleaned IMPROVE FED cache (improve_io). Writes
gallery/app/public/data/experimental/hips_alpha_tau.json: aggregates of public IMPROVE and EPA data only (no filter rows,
nothing from the private Phoenix drain-disc pairs).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "research/ftir_hips_chem/workflows"), str(ROOT / "research/ftir_hips_chem/scripts")]

import data_paths  # noqa: E402
import export_hips_ceiling_checks as checks  # noqa: E402
import export_hips_improve_periods as periods  # noqa: E402
import export_hips_warren as warren  # noqa: E402
import export_spartan_curve as sc  # noqa: E402
import improve_io  # noqa: E402

D = ROOT / "gallery/app/public/data"
OUT = D / "experimental/hips_alpha_tau.json"
H, LIMIT, CUT, AREA = warren.H, warren.LIMIT, warren.CUT, warren.AREA
MAC, LAMBDA = 10.0, 2.96
RANGES = (("full", "τ 0 to 1.5", 0.02, 1.5), ("addis", "Addis range, τ 0.5 to 1.6", 0.5, 1.6))
# IMPROVE sites in cities that are not among the six urban sites of the 24 Nov meeting (warren.URBAN). Named by hand from
# the darkest site medians: New York (IS 52), Washington DC, Baltimore, Chicago, Detroit, Houston, Rubidoux (Riverside),
# the border city Nogales, and Baengnyeong Island (Korea, downwind of Chinese cities). The meeting's "rural" includes them.
CITY = ["NEYO1", "WASH1", "BALT1", "CHIC1", "DETR1", "HOUS1", "RUBI1", "NOGA1", "BYIS1"]
WEST = {"CA", "OR", "WA", "MT", "ID", "NV", "AZ", "NM", "CO", "UT", "WY"}   # improve_smoke_event_qc.ipynb western_states
OCEC_SMOKE = 5.0                                                            # improve_smoke_event_qc.ipynb OC_EC_SMOKE_MIN
FIRE = (7, 8, 9, 10)
FIT_FROM = 2008                                                             # the pooled fits of export_hips_improve_periods
SEED = 20261130


def r(v, nd=4):
    return None if v is None or not np.isfinite(v) else float(round(float(v), nd))


def rinf(v, nd=4):
    """a number, or the string 'inf' for an unbounded parameter (alpha past every screen, tau_inf with no bend)"""
    return "inf" if v is not None and np.isinf(v) else r(v, nd)


# ============================================================================= part 1: the two families
def screen(x, alpha, h=H):
    """White et al. (2025) Eq. 15; alpha = inf is the fully pixelated deposit (everything in the holes)."""
    x = np.asarray(x, dtype=float)
    if np.isinf(alpha):
        return -np.log(h * np.exp(-x / h) + 1 - h)
    return warren.two_zone(x, alpha, h)


def curve(x, tau_inf):
    x = np.asarray(x, dtype=float)
    return x if np.isinf(tau_inf) else x / (1 + x / tau_inf)


X_GRID = np.concatenate([np.linspace(0, 10, 20001), np.geomspace(10.0005, 1e6, 4000)])
_SCREEN_Y: dict[float, np.ndarray] = {}


def screen_inv(tau, alpha):
    """the uniform-deposit depth x that reads tau on a screen of contrast alpha; NaN where it never gets there"""
    y = _SCREEN_Y.get(alpha)
    if y is None:
        y = np.maximum.accumulate(screen(X_GRID, alpha))
        if len(_SCREEN_Y) < 400:                      # the grid values and named alphas; a refinement's trial values are not kept
            _SCREEN_Y[alpha] = y
    t = np.asarray(tau, dtype=float)
    x = np.interp(t, y, X_GRID)
    return np.where(t < y[-1] - 1e-9, x, np.nan)


def curve_inv(tau, tau_inf):
    t = np.asarray(tau, dtype=float)
    if np.isinf(tau_inf):
        return t
    return np.where(t < tau_inf, t / (1 - t / tau_inf), np.nan)


def factor(kind, value, tau):
    """the factor a correction multiplies Fabs (or HIPS BC) by at optical depth tau"""
    t = np.asarray(tau, dtype=float)
    return (curve_inv(t, value) if kind == "curve" else screen_inv(t, value)) / t


def tau_grid(lo, hi, n=71):
    return np.linspace(lo, hi, n)


def misfit(alpha, tau_inf, lo, hi):
    """RMS over a tau grid of the log ratio of the two correction factors (≈ relative difference); inf where either
    model has no answer somewhere in the range"""
    t = tau_grid(lo, hi)
    d = np.log(factor("screen", alpha, t) / factor("curve", tau_inf, t))
    return float(np.sqrt(np.mean(d ** 2))) if np.all(np.isfinite(d)) else np.inf


def top_curve(tau_inf, hi):
    """the range a curve is matched over stops at 0.9 of its ceiling (its factor runs to infinity there)"""
    return float(min(hi, 0.9 * tau_inf))


def top_screen(alpha, hi):
    """…and a fully pixelated screen's just below the pixelation limit, past which it has no answer"""
    return float(min(hi, 0.98 * LIMIT)) if np.isinf(alpha) else float(hi)


ALPHAS = np.r_[np.geomspace(1, 1e5, 301), np.inf]
BENDS = np.linspace(0, 3, 601)                     # 1 / tau_inf; 0 is no bend


def best_alpha(tau_inf, lo, hi):
    """the screen contrast whose correction is closest to the curve's, over the range the curve answers in"""
    hi = top_curve(tau_inf, hi)
    m = np.array([misfit(a, tau_inf, lo, hi) for a in ALPHAS])
    i = int(np.argmin(m))
    if not np.isfinite(m[i]):
        return np.nan, np.inf
    if 0 < i < len(ALPHAS) - 2:
        res = optimize.minimize_scalar(lambda q: misfit(float(np.exp(q)), tau_inf, lo, hi),
                                       bounds=(np.log(ALPHAS[i - 1]), np.log(ALPHAS[i + 1])), method="bounded")
        if res.fun <= m[i]:
            return float(np.exp(res.x)), float(res.fun)
    return float(ALPHAS[i]), float(m[i])


def best_tau_inf(alpha, lo, hi):
    """the ceiling whose correction is closest to the screen's, over the range the screen answers in"""
    hi = top_screen(alpha, hi)
    m = np.array([misfit(alpha, (1 / b if b > 0 else np.inf), lo, hi) for b in BENDS])
    i = int(np.argmin(m))
    if 0 < i < len(BENDS) - 1:
        res = optimize.minimize_scalar(lambda b: misfit(alpha, 1 / b if b > 0 else np.inf, lo, hi), bounds=(BENDS[i - 1], BENDS[i + 1]), method="bounded")
        if res.fun <= m[i]:
            return (1 / res.x if res.x > 1e-9 else np.inf), float(res.fun)
    return (1 / BENDS[i] if BENDS[i] > 0 else np.inf), float(m[i])


def variance_alpha(tau_inf, h=H):
    """the alpha whose deposit has the same thickness variance (the same early bend) as the curve: h(1-h)(alpha-1)^2/w^2
    = 2/tau_inf. None when 2/tau_inf passes the most the screen can make, (1-h)/h, i.e. tau_inf < 2h/(1-h)."""
    s, c = np.sqrt(2 / tau_inf), np.sqrt(h * (1 - h))
    return None if c - s * h <= 0 else float(1 + s / (c - s * h))


NAMED_TAU_INF = (1.18, 1.42, 1.9, 2.07, 2.26, 2.29, 2.76, 2.96, 3.26, 4.88)   # the ceilings quoted on the page and in the doc


def mapping() -> dict:
    grid = np.unique(np.r_[np.round(np.geomspace(0.8, 30, 49), 4), NAMED_TAU_INF])
    rows = []
    for T in grid:
        row = {"tau_inf": float(T), "variance_alpha": r(variance_alpha(T), 4)}
        for key, _, lo, hi in RANGES:
            a, m = best_alpha(T, lo, hi)
            row[f"{key}_alpha"], row[f"{key}_rms"], row[f"{key}_top"] = rinf(a, 4), r(m, 5), r(top_curve(T, hi), 3)
        rows.append(row)
    inverse = []
    for alpha in (1.0, 2.0, 3.0, 5.0, 10.0, 14.6, 30.0, 100.0, np.inf):
        row = {"alpha": rinf(alpha, 2), "variance": r(warren.H * (1 - H) * (alpha - 1) ** 2 / (1 + (alpha - 1) * H) ** 2, 4) if np.isfinite(alpha) else r((1 - H) / H, 4)}
        for key, _, lo, hi in RANGES:
            T, m = best_tau_inf(alpha, lo, hi)
            row[f"{key}_tau_inf"], row[f"{key}_rms"], row[f"{key}_top"] = rinf(T, 4), r(m, 5), r(top_screen(alpha, hi), 3)
        inverse.append(row)
    return {"ranges": [{"key": k, "label": label, "lo": lo, "hi": hi} for k, label, lo, hi in RANGES],
            "variance_limit_tau_inf": r(2 * H / (1 - H), 4), "rows": rows, "inverse": inverse}


# ----------------------------------------------------------------------------- both families against the data
def fit_scale(x, t, model, a0):
    """the scale a in model(a x) that fits log t best, and the RMS of the log residuals"""
    f = lambda q: float(np.sqrt(np.mean((np.log(np.maximum(model(np.exp(q) * x), 1e-12)) - np.log(t)) ** 2)))  # noqa: E731
    res = optimize.minimize_scalar(f, bounds=(np.log(a0 / 4), np.log(a0 * 4)), method="bounded", options={"xatol": 1e-7})
    return float(np.exp(res.x)), float(res.fun)


PROFILE_T = np.r_[np.round(np.geomspace(0.8, 30, 49), 4), np.inf]
PROFILE_A = np.r_[np.round(np.geomspace(1, 1e4, 49), 4), np.inf]


def families(x, t, a0) -> dict:
    out = {}
    for kind, grid, model in (("curve", PROFILE_T, curve), ("screen", PROFILE_A, screen)):
        prof = [fit_scale(x, t, lambda u, v=v: model(u, v), a0) for v in grid]
        rms = np.array([p[1] for p in prof])
        i = int(np.argmin(rms))
        best, (a, m) = grid[i], prof[i]
        if 0 < i < len(grid) - 2:                         # refine between the neighbouring grid values, on a log scale
            g = lambda q: fit_scale(x, t, lambda u: model(u, float(np.exp(q))), a0)[1]  # noqa: E731
            res = optimize.minimize_scalar(g, bounds=(np.log(grid[i - 1]), np.log(grid[i + 1])), method="bounded")
            if res.fun <= m:
                best = float(np.exp(res.x))
                a, m = fit_scale(x, t, lambda u: model(u, best), a0)
        out[kind] = {"best": rinf(best, 4), "scale": r(a, 6), "rms_log": r(m, 5), "aic": r(len(x) * np.log(m ** 2) + 4, 2),
                     "grid": [rinf(v, 4) for v in grid], "profile": [r(p[1], 5) for p in prof], "scales": [r(p[0], 6) for p in prof]}
    return out


def datasets() -> list[dict]:
    p = json.load(open(D / "hips_linearise/improve_periods.json"))
    lin = json.load(open(D / "hips_linearise/linearise.json"))
    csn = json.load(open(D / "hips_linearise/csn.json"))
    pooled = {c["season"]: c for c in p["pooled"]}
    sets = [("rest", "IMPROVE, November to June, 2008–2025", "TOR EC on the filter (µg)", pooled["rest"]["groups"], "loading_ug"),
            ("all", "IMPROVE, all months, 2008–2025", "TOR EC on the filter (µg)", pooled["all"]["groups"], "loading_ug"),
            ("published", "IMPROVE, the published 17 groups (2005–2025)", "TOR EC on the filter (µg)",
             [s for s in lin["strata"] if s["population"] == "all sites"], "loading_ug"),
            ("fire", "IMPROVE, July to October, 2008–2025", "TOR EC on the filter (µg)", pooled["fire"]["groups"], "loading_ug"),
            ("csn", "IMPROVE against CSN, four cities, 2020–2025", "depth IMPROVE's filter would have at CSN's Fabs (τ)",
             next(s for s in csn["sets"] if s["key"] == "all")["groups"], "x")]
    out = []
    for key, label, xlabel, groups, col in sets:
        x, t = np.array([g[col] for g in groups], float), np.array([g["tau"] for g in groups], float)
        n = [int(g["n"]) for g in groups]
        a0 = 1.0 if key == "csn" else 0.038
        fam = families(x, t, a0)
        out.append({"key": key, "label": label, "x_label": xlabel, "scale_start": a0,
                    "groups": [{"x": r(a, 4), "tau": r(b, 5), "n": c} for a, b, c in zip(x, t, n)], **fam})
        print(f"{label:52s} curve τ∞ {fam['curve']['best']} rms {fam['curve']['rms_log']}; screen α {fam['screen']['best']} rms {fam['screen']['rms_log']}")
    return out


# ----------------------------------------------------------------------------- applied to Addis and Delhi
def spartan_filters():
    lin = json.load(open(D / "hips_linearise/linearise.json"))
    addis = [f for f in lin["filters"] if f["ftir"] is not None]
    ref = json.load(open(D / "spartan_reference.json"))["rows"]
    num = lambda v: v if isinstance(v, (int, float)) else np.nan  # noqa: E731
    delhi = []
    for row in ref:
        if not row["id"].startswith("INDH-") or row.get("excluded"):
            continue
        fabs, V, ec = num(row.get("HIPS Fabs")), num(row.get("Sampled volume")), num(row.get("EC (FTIR)"))
        if fabs > 0 and V > 0 and np.isfinite(ec):
            delhi.append(fabs * V / (100 * AREA))
    return (np.array([f["tau"] for f in addis]), np.array([f["hips_bc"] for f in addis]), np.array([f["ftir"] for f in addis]),
            np.array(delhi))


def applied(candidates: list[dict]) -> dict:
    tau, bc, ec, delhi = spartan_filters()
    med_a, med_d = float(np.median(tau)), float(np.median(delhi))
    rows = []
    for c in [{"key": "none", "label": "As measured", "kind": "none", "value": None}, *candidates]:
        if c["kind"] == "none":
            k, fa, fd, fc = np.ones_like(tau), 1.0, 1.0, 1.0
        else:
            k = factor(c["kind"], c["value"], tau)
            fa, fd, fc = (float(factor(c["kind"], c["value"], v)) for v in (med_a, med_d, CUT))
        ok = np.isfinite(k)
        s, b = sc.deming(bc[ok] * k[ok], ec[ok], LAMBDA)
        other = None
        if c["kind"] == "curve":
            other = best_alpha(c["value"], 0.5, 1.6)
        elif c["kind"] == "screen":
            other = best_tau_inf(c["value"], 0.5, 1.6)
        rows.append({**{k_: c[k_] for k_ in ("key", "label", "kind", "why") if k_ in c}, "value": rinf(c["value"], 4) if c["value"] is not None else None,
                     "factor_addis": r(fa, 3), "factor_delhi": r(fd, 3), "factor_cut": r(fc, 3), "n": int(ok.sum()), "past": int((~ok).sum()),
                     "slope": r(s, 3), "intercept": r(b, 3), "mac": r(MAC / s, 2),
                     "matched": None if other is None else {"value": rinf(other[0], 3), "rms": r(other[1], 4)}})
        print(f"  {c['label']:52s} × {fa:.2f} Addis, × {fd:.2f} Delhi; Addis {s:.2f}x {b:+.2f}, MAC {MAC / s:.1f}, past {(~ok).sum()}")
    return {"addis_median_tau": r(med_a, 4), "addis_n": int(tau.size), "delhi_median_tau": r(med_d, 4), "delhi_n": int(delhi.size),
            "mac": MAC, "lambda": LAMBDA, "rows": rows}


# ============================================================================= part 2: the dark filters and smoke
def samples_with_chemistry(cache: Path | None) -> pd.DataFrame:
    s = warren.with_area(checks.improve_all(cache))
    side = cache.with_name(cache.stem + "_oc.parquet") if cache else None
    if side and side.is_file():
        oc = pd.read_parquet(side)
    else:
        t = pd.read_csv(data_paths.ftir_local_db() / "tables/results_tor.csv", encoding="utf-8-sig", low_memory=False,
                        usecols=["Site", "SampleDate", "Parameter", "Value"])
        t = t[t["Parameter"] == "OC"].copy()
        t["OC"] = pd.to_numeric(t["Value"], errors="coerce")
        t["date"] = pd.to_datetime(t["SampleDate"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        oc = t.groupby(["Site", "date"])["OC"].first().reset_index()
        if side:
            oc.to_parquet(side)
    states = improve_io.load_improve_clean(usecols=["SiteCode", "State"]).drop_duplicates("SiteCode").rename(columns={"SiteCode": "Site"})
    s = s.merge(oc, on=["Site", "date"], how="left").merge(states, on="Site", how="left")
    s = s[s["area"] == AREA].copy()
    s["ocec"] = s["OC"] / s["EC"]
    s["month"], s["year"] = s["date"].dt.month, s["date"].dt.year
    s["fire"] = s["month"].isin(FIRE)
    s["west"] = s["State"].isin(WEST)
    s["cls"] = np.where(s["Site"].isin(warren.URBAN), "urban", np.where(s["Site"].isin(CITY), "city", "rural"))
    s["organic"] = s["ocec"] >= OCEC_SMOKE
    s["westfire"] = s["west"] & s["fire"]
    s["wildfire"] = s["organic"] & s["westfire"]
    return s


POPS = (("meeting_rural", "Rural as in the meeting (not the six urban sites)", lambda s: s["cls"] != "urban"),
        ("rural", "Rural (without the other city sites)", lambda s: s["cls"] == "rural"),
        ("city", "Other city sites (New York, Washington, Nogales…)", lambda s: s["cls"] == "city"),
        ("urban", "The six urban sites", lambda s: s["cls"] == "urban"))


def share(frame: pd.DataFrame) -> dict:
    t = frame["tau"]
    return {"n": int(len(frame)), "past_cut": r((t > CUT).mean(), 5), "past_limit": r((t > LIMIT).mean(), 5),
            "n_cut": int((t > CUT).sum()), "n_limit": int((t > LIMIT).sum())}


def shares(s: pd.DataFrame) -> dict:
    meeting = s.dropna(subset=["previous_ug"])
    out = {"meeting": [{"key": k, "label": label, **share(meeting[f(meeting)])} for k, label, f in POPS],
           "all": [{"key": k, "label": label, **share(s[f(s)])} for k, label, f in POPS]}
    for by in ("month", "year"):
        out[by] = [{"key": k, "rows": [{by: int(v), **share(g)} for v, g in s[f(s)].groupby(by)]} for k, _, f in POPS]
    out["season"] = [{"key": k, "rows": [{"season": name, **share(s[f(s) & keep])} for name, keep in (("Nov–Jun", ~s["fire"]), ("Jul–Oct", s["fire"]))]}
                     for k, _, f in POPS]
    rural = s[s["cls"] == "rural"]
    out["rural_region"] = [{"key": f"{reg}_{sea}", "region": reg, "season": sea, **share(rural[(rural["west"] == (reg == "West")) & (rural["fire"] == (sea == "Jul–Oct"))])}
                           for reg in ("West", "East") for sea in ("Nov–Jun", "Jul–Oct")]
    top = s[s["tau"] > LIMIT].groupby(["Site", "cls"]).size().sort_values(ascending=False).head(15)
    out["top_sites_past_limit"] = [{"site": a, "cls": c, "n": int(n), "of": int((s["Site"] == a).sum())} for (a, c), n in top.items()]
    return out


FLAGS = (("organic", f"TOR OC/EC ≥ {OCEC_SMOKE:g} (organic-rich)"), ("westfire", "Western US, July to October"),
         ("wildfire", "Both: organic-rich, western US, July to October"))


def smoke(s: pd.DataFrame) -> list[dict]:
    rows = []
    for k, label, f in POPS:
        p = s[f(s) & s["ocec"].notna()]
        for band, keep in (("all", p["tau"] > -np.inf), ("past_cut", p["tau"] > CUT), ("past_limit", p["tau"] > LIMIT), ("below_cut", p["tau"] <= CUT)):
            q = p[keep]
            rows.append({"pop": k, "band": band, "n": int(len(q)), "ocec_median": r(q["ocec"].median(), 3),
                         **{flag: r(q[flag].mean(), 4) for flag, _ in FLAGS}})
    return rows


def refits(s: pd.DataFrame, n_boot: int) -> list[dict]:
    base = s[s["year"] >= FIT_FROM]
    sets = [("all", "All months (reference)", base["tau"] > -np.inf),
            ("rest", "November to June", ~base["fire"]),
            ("fire", "July to October", base["fire"]),
            ("no_wildfire", "All months, without smoke-flagged filters", ~base["wildfire"]),
            ("wildfire_only", "Smoke-flagged filters only", base["wildfire"]),
            ("no_westfire", "All months, without western US July to October", ~base["westfire"]),
            ("no_organic", "All months, without organic-rich filters (OC/EC ≥ 5)", ~base["organic"].fillna(False).astype(bool)),
            ("rest_no_organic", "November to June, without organic-rich filters", ~base["fire"] & ~base["organic"].fillna(False).astype(bool)),
            ("fire_east", "July to October, outside the western US", base["fire"] & ~base["west"]),
            ("fire_west", "July to October, western US", base["fire"] & base["west"]),
            ("fire_no_organic", "July to October, without organic-rich filters", base["fire"] & ~base["organic"].fillna(False).astype(bool)),
            ("rural_all", "Rural sites only (no city or urban site), all months", base["cls"] == "rural"),
            ("rural_no_wildfire", "Rural sites only, without smoke-flagged filters", (base["cls"] == "rural") & ~base["wildfire"]),
            ("city_urban", "The six urban and the other city sites only, all months", base["cls"] != "rural")]
    rows = []
    for key, label, keep in sets:
        f = periods.fitted(base[keep], n_boot)
        lo, hi = 1 / f["bend_hi"], (1 / f["bend_lo"] if f["bend_lo"] > 0 else np.inf)
        darkest = f["groups"][-1]
        rows.append({"key": key, "label": label, "filters": f["filters"], "sites": f["sites"], "groups": len(f["groups"]),
                     "tau_inf": f["tau_inf"], "lo": r(lo, 4), "hi": rinf(hi, 4), "fabs_per_ec": f["fabs_per_ec"], "a": f["a"], "rms_log": f["rms_log"],
                     "darkest_tau": darkest["tau"], "darkest_loading": darkest["loading_ug"],
                     "medians": [[g["loading_ug"], g["tau"], g["n"]] for g in f["groups"]]})
        print(f"{label:80s} n={f['filters']:>7,} τ∞ {f['tau_inf']:.2f} [{lo:.2f}, {hi:.2f}] darkest τ {darkest['tau']:.2f}", flush=True)
    return rows


# ============================================================================= assemble
def build(cache: Path | None, n_boot: int) -> dict:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # a model with no answer gives inf or NaN on purpose
        return _build(cache, n_boot)


def _build(cache: Path | None, n_boot: int) -> dict:
    print("part 1: mapping", flush=True)
    mp = mapping()
    print("part 1: both families against the data", flush=True)
    sets = datasets()
    print("part 2: IMPROVE filters", flush=True)
    s = samples_with_chemistry(cache)
    sh, sm = shares(s), smoke(s)
    rf = refits(s, n_boot)
    no_smoke = next(x for x in rf if x["key"] == "no_wildfire")
    sp = json.load(open(D / "experimental/spartan_curve.json"))
    tape = next(f for f in sp["addis"]["fits"] if f["key"] == "tape")
    csn = {k: v["p"] for k, v in next(x for x in json.load(open(D / "hips_linearise/csn.json"))["sets"] if x["key"] == "all")["fits"].items()}
    pooled = {c["season"]: c for c in json.load(open(D / "hips_linearise/improve_periods.json"))["pooled"]}
    free_rest = next(m for m in pooled["rest"]["models"] if m["key"] == "free")["params"][1]
    cands = [
        {"key": "c_fire", "label": "τ∞ 1.42, IMPROVE July to October", "kind": "curve", "value": pooled["fire"]["tau_inf"]},
        {"key": "c_aeth", "label": f"τ∞ {tape['tau_inf']:.2f}, Addis against its aethalometer (a lower bound)", "kind": "curve", "value": tape["tau_inf"]},
        {"key": "c_all08", "label": "τ∞ 2.07, IMPROVE all months 2008–2025", "kind": "curve", "value": pooled["all"]["tau_inf"]},
        {"key": "c_pub", "label": "τ∞ 2.26, the published IMPROVE curve", "kind": "curve", "value": 2.2596},
        {"key": "c_csn", "label": "τ∞ 2.29, IMPROVE against CSN (networks may differ by a constant)", "kind": "curve", "value": csn["curve"][1]},
        {"key": "c_csn1", "label": "τ∞ 2.76, IMPROVE against CSN (no constant)", "kind": "curve", "value": csn["curve1"][0]},
        {"key": "c_nosmoke", "label": f"τ∞ {no_smoke['tau_inf']:.2f}, IMPROVE all months without smoke-flagged filters", "kind": "curve", "value": no_smoke["tau_inf"]},
        {"key": "c_rest", "label": "τ∞ 3.26, IMPROVE November to June", "kind": "curve", "value": pooled["rest"]["tau_inf"]},
        {"key": "s3", "label": "α 3 (a less patterned deposit)", "kind": "screen", "value": 3.0},
        {"key": "s_rest", "label": f"α {free_rest:.1f}, best screen for IMPROVE November to June", "kind": "screen", "value": float(free_rest)},
        {"key": "s10", "label": "α 10, White et al. (2025) for the network", "kind": "screen", "value": 10.0},
        {"key": "s_csn", "label": f"α {csn['alpha'][1]:.1f}, IMPROVE against CSN (constant free)", "kind": "screen", "value": csn["alpha"][1]},
        {"key": "s_inf", "label": "α → ∞, fully pixelated (the most IMPROVE's screen can do)", "kind": "screen", "value": np.inf},
    ]
    print("part 1: Addis and Delhi", flush=True)
    ap = applied(cands)
    return {"schema_version": 1, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": "gallery/data/export_hips_alpha_tau.py; research/improve_hips_offset/hips_alpha_tau_fire_20261130.ipynb; IMPROVE TOR and HIPS tables, "
                      "EPA AQS (CSN), White et al. (2025) Eq. 15",
            "settings": {"h": H, "limit_tau": r(LIMIT, 4), "cut": CUT, "area_cm2": AREA, "a_per_ug": 0.0372, "ocec_smoke": OCEC_SMOKE, "fire_months": list(FIRE),
                         "west": sorted(WEST), "urban": warren.URBAN, "city": CITY, "fit_from": FIT_FROM, "n_boot": n_boot},
            "mapping": mp, "datasets": sets, "applied": ap, "shares": sh, "smoke": sm, "refits": rf}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", type=Path, help="parquet of every IMPROVE sample (export_hips_ceiling_checks --cache)")
    parser.add_argument("--boot", type=int, default=60, help="site resamples for the refitted ceilings (default %(default)s)")
    args = parser.parse_args()
    payload = build(args.cache, args.boot)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    print(f"wrote {OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1024:.1f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
