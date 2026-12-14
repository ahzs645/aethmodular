"""Two checks on SPARTAN's own filters, for the Experimental page "Delhi placebo and filters above 1:1" (30 Nov 2026).

    uv run --no-sync python gallery/data/export_spartan_filter_checks.py [--hips-bundle DIR]

The same numbers as research/improve_hips_offset/spartan_filter_checks_20261130.ipynb.

C1, the Delhi placebo (docs/notes/hips-status-2026-11-24.md, open question 2). Delhi ran 12 h (2024 to Oct 2025) and then 6 h
(Nov 2025 on) of each 9am-9am day at 5 L/min. delhi_run_length_test_20261124.ipynb found HIPS Fabs per unit reference falls
with sampled volume at fixed month, but the placebo FTIR EC / PM2.5 rises (b_V +0.24). Here, with the same loader and the
same regression (log(num/ref) = b_V log V + b_C log ref + month, SE clustered by month):

  regressions  b_V for HIPS against every reference, every species / PM2.5 and FTIR EC against other species, under four
               specifications: month effects (the original), season + year, month + filter lot, and month effects without
               the two 12 h filters of November 2025 (which carry the run-length contrast)
  pm_offset    PM2.5 = PM_true + c / V: the placebo b_V as c grows, the c that zeroes it, and Delhi's field-blank masses
  ec_offset    the same for an additive FTIR EC offset e (ug per filter)
  november     November 2025 alone: the two 12 h filters against the nine 6 h ones, exact permutation p, and what the IMPROVE
               curve expects for HIPS from their optical depths
  months       month medians: run length, PM2.5, optical depth, species shares, semi-volatile share of PM2.5
  aeth         FTIR EC, HIPS Fabs and PM2.5 against the Delhi aethalometer (IR BCc, 9am-9am days) on the filters it covers

C2, filters above 1:1 (Ann, 24 Nov: "not every heavy filter is affected"). Addis (linearise.json, 189 filters) and Delhi
(spartan_reference.json, FTIR EC > 0): how many sit above the MAC 10 1:1 line as measured, above it after linearising
(Fabs / (1 - tau / 2.26)), and above the IMPROVE curve tau = aL / (1 + aL / tau_inf) (a = 0.0372 /ug, L = FTIR EC x volume);
and how many would from measurement error (EC 5.9 %, Fabs 4.4 %, Phoenix collocated pair) and the real spread in absorption
per EC (27 %) alone, the IMPROVE curve taken as truth (IMPROVE's level, or the site's own level), 2,000 draws, fixed seed.
Then whether the filters above the site's own curve differ (season, lot, dust, OC/EC, K, volume, date).

Inputs: spartan_reference.json, weather/filters.json, hips_linearise/linearise.json, hips_linearise/ceiling_checks.json,
experimental/spartan_curve.json (the original numbers, checked), research/ftir_hips_chem/processed_sites/
df_Delhi_9am_resampled.pkl, and from the SPARTAN HIPS network bundle (--hips-bundle, AETHMODULAR_SPARTAN_HIPS_BUNDLE, or the
Drive copy) spartan_Filters.csv for field-blank masses and filter lots. Writes
gallery/app/public/data/experimental/spartan_filter_checks.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "gallery/app/public/data"
OUT = D / "experimental/spartan_filter_checks.json"
AETH = ROOT / "research/ftir_hips_chem/processed_sites/df_Delhi_9am_resampled.pkl"
BUNDLE_ON_DRIVE = "New Folder With Items/oct/spartan_hips_network_20261019_074717"
TINF = 2.2596
MAC = 10.0
TAU_PER = 353.0           # tau = Fabs (Mm-1) x volume (m3) / 353 (3.53 cm2 deposit)
HEAVY = 0.45              # the caution point of the linearise rule
SEED = 20261130
N_SIM = 2000

SPECIES = {  # key: (reference field, label)
    "ec": ("EC (FTIR)", "FTIR EC"), "oc": ("OC (FTIR)", "FTIR OC"), "pm": ("PM2.5 mass", "PM2.5 mass"),
    "so4": ("Sulfate", "sulfate (IC)"), "no3": ("Nitrate", "nitrate (IC)"), "nh4": ("Ammonium", "ammonium (IC)"),
    "kion": ("Potassium", "K⁺ (IC)"), "S": ("Sulfur", "S (XRF)"), "K": ("Potassium (element)", "K (XRF)"),
    "Si": ("Silicon", "Si (XRF)"), "Al": ("Aluminum", "Al (XRF)"), "Fe": ("Iron", "Fe (XRF)"), "Ca": ("Calcium (element)", "Ca (XRF)"),
    "Zn": ("Zinc", "Zn (XRF)"), "Cl": ("Chlorine", "Cl (XRF)"),
}


def r(v, nd=4):
    return None if v is None or not np.isfinite(v) else float(round(float(v), nd))


def hyper(x, T=TINF):
    return x / (1 + x / T)


def num(v):
    return v if isinstance(v, (int, float)) else np.nan


def delhi_season(m):
    return "winter" if m in (11, 12, 1, 2) else "pre-monsoon" if m in (3, 4, 5) else "monsoon" if m in (6, 7, 8, 9) else "post-monsoon"


# ------------------------------------------------------------------------------------------------ inputs
def hips_bundle(arg: str | None = None) -> Path | None:
    """The SPARTAN HIPS network bundle: --hips-bundle, the env var, or the Drive copy (the .env path can go stale)."""
    for c in (arg, os.environ.get("AETHMODULAR_SPARTAN_HIPS_BUNDLE")):
        if c and (Path(c).expanduser() / "spartan_Filters.csv").is_file():
            return Path(c).expanduser()
    sys.path.insert(0, str(ROOT / "research/ftir_hips_chem/scripts"))
    try:
        from pls_transfer import drive_root  # noqa: E402
        p = drive_root() / BUNDLE_ON_DRIVE
        return p if (p / "spartan_Filters.csv").is_file() else None
    except Exception:  # noqa: BLE001
        return None


def load_bundle_filters(bundle: Path | None) -> pd.DataFrame | None:
    if bundle is None:
        return None
    f = pd.read_csv(bundle / "spartan_Filters.csv", encoding="utf-8-sig", dtype={"ExternalLotId": str})
    f["base"] = f.ExternalFilterId.str.rsplit("-", n=1).str[0]
    return f


def load_delhi(filters: pd.DataFrame | None = None) -> pd.DataFrame:
    """delhi_run_length_test_20261124.ipynb's loader (same filters, same tau), with the other species, lot and mass added."""
    windows = json.load(open(D / "weather/filters.json"))["windows"]
    ref = {row["id"]: row for row in json.load(open(D / "spartan_reference.json"))["rows"]}
    rows = []
    for fid, w in windows.items():
        if not fid.startswith("INDH-"):
            continue
        row = ref.get(fid, {})
        if row.get("excluded"):
            continue
        fabs, V = num(row.get("HIPS Fabs")), num(row.get("Sampled volume"))
        if not (fabs > 0 and V > 0):
            continue
        rec = dict(id=fid, start=pd.Timestamp(w[0]), end=pd.Timestamp(w[1]), hours=w[2], V=V, fabs=fabs, tau=fabs * V / TAU_PER)
        rec.update({k: num(row.get(f)) for k, (f, _) in SPECIES.items()})
        rows.append(rec)
    d = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    d["ym"] = d.start.dt.strftime("%Y-%m"); d["lv"] = np.log(d.V); d["year"] = d.start.dt.year
    d["season"] = d.start.dt.month.map(delhi_season)
    d["semivol"] = d[["no3", "nh4", "Cl"]].clip(lower=0).sum(axis=1, min_count=3)
    d["pmnv"] = d.pm - d.semivol                        # PM2.5 without ammonium nitrate / chloride
    d["svf"] = d.semivol / d.pm
    d["mass_ug"] = d.pm * d.V
    d["lot"] = None
    if filters is not None:
        lots = filters[filters.ExternalFilterType == "PM2.5"].drop_duplicates("base").set_index("base").ExternalLotId
        d["lot"] = d.id.map(lots)
    return d


def nov_12h_ids(d: pd.DataFrame) -> list[str]:
    """the 12 h filters of November 2025, the month in which Delhi switched from 12 h to 6 h"""
    return d[(d.ym == "2025-11") & (d.hours >= 11)].id.tolist()


# ------------------------------------------------------------------------------------------------ C1 regressions
SPECS = [("month", "month effects (original)", "lr ~ lc + lv + C(ym)", None),
         ("season_year", "season + year effects", "lr ~ lc + lv + C(season) + C(year)", None),
         ("month_lot", "month + filter lot effects", "lr ~ lc + lv + C(ym) + C(lot)", None),
         ("drop_nov12", "month effects, without the two 12 h November filters", "lr ~ lc + lv + C(ym)", "drop_nov12")]

RATIOS = (  # (numerator, reference, group, label)
    [("fabs", den, "hips", f"HIPS Fabs ÷ {lab}") for den, lab in (("pm", "PM2.5 mass"), ("pmnv", "PM2.5 without NH₄NO₃/Cl"),
                                                                  ("ec", "FTIR EC"), ("oc", "FTIR OC"), ("K", "K (XRF)"),
                                                                  ("S", "S (XRF)"), ("so4", "sulfate (IC)"))]
    + [(sp, "pm", "placebo", f"{SPECIES[sp][1]} ÷ PM2.5") for sp in ("ec", "oc", "K", "S", "Fe", "Zn", "Si", "Al", "Ca",
                                                                       "so4", "nh4", "no3", "kion", "Cl")]
    + [("ec", "pmnv", "placebo_nv", "FTIR EC ÷ PM2.5 without NH₄NO₃/Cl"), ("oc", "pmnv", "placebo_nv", "FTIR OC ÷ PM2.5 without NH₄NO₃/Cl"),
       ("K", "pmnv", "placebo_nv", "K (XRF) ÷ PM2.5 without NH₄NO₃/Cl")]
    + [("ec", den, "ec_vs", f"FTIR EC ÷ {SPECIES[den][1]}") for den in ("oc", "K", "S", "Fe")]
)


def regress(d, num_, den, form="lr ~ lc + lv + C(ym)", drop=None):
    x = d if drop is None else d[~d.id.isin(drop)]
    x = x[(x[num_] > 0) & (x[den] > 0)].copy()
    if "lot" in form:
        x = x[x.lot.notna()]
    x["lr"] = np.log(x[num_] / x[den]); x["lc"] = np.log(x[den])
    m = smf.ols(form, x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.ym)[0]})
    return dict(n=int(len(x)), b_V=m.params["lv"], se_V=m.bse["lv"], b_C=m.params["lc"], se_C=m.bse["lc"], tau_median=x.tau.median())


def delhi_regressions(d):
    drop = nov_12h_ids(d)
    out = []
    for num_, den, group, label in RATIOS:
        for skey, slabel, form, sub in SPECS:
            if skey == "month_lot" and d.lot.isna().all():
                continue
            g = regress(d, num_, den, form, drop if sub == "drop_nov12" else None)
            out.append({"ratio": label, "num": num_, "den": den, "group": group, "spec": skey, "spec_label": slabel, "n": g["n"],
                        "b_V": r(g["b_V"], 3), "se_V": r(g["se_V"], 3), "b_C": r(g["b_C"], 3), "se_C": r(g["se_C"], 3),
                        "expected": r(-g["tau_median"] / TINF, 3) if num_ == "fabs" else 0.0})
    return out


def check_original(regs):
    """the original notebook's month-effects numbers (spartan_curve.json) must come back unchanged"""
    orig = json.load(open(D / "experimental/spartan_curve.json"))["delhi"]["regressions"]
    pairs = {("fabs", "pm"): "HIPS Fabs ÷ PM2.5 mass", ("fabs", "ec"): "HIPS Fabs ÷ FTIR EC", ("fabs", "so4"): "HIPS Fabs ÷ sulfate",
             ("ec", "pm"): "FTIR EC ÷ PM2.5 mass (placebo)", ("so4", "pm"): "sulfate ÷ PM2.5 mass (placebo)"}
    rows = []
    for (n_, d_), olabel in pairs.items():
        for spec in ("month", "season_year"):
            o = next(x for x in orig if x["ratio"] == olabel and x["spec"] == spec)
            m = next(x for x in regs if x["num"] == n_ and x["den"] == d_ and x["spec"] == spec)
            rows.append({"ratio": olabel, "spec": spec, "original": o["b_V"], "here": m["b_V"], "original_se": o["se_V"], "here_se": m["se_V"],
                         "same": bool(abs(o["b_V"] - m["b_V"]) < 1e-3 and abs(o["se_V"] - m["se_V"]) < 1e-3)})
    return rows


# ------------------------------------------------------------------------------------------------ C1 offsets
def _root(f, lo, hi):
    try:
        return float(optimize.brentq(f, lo, hi))
    except ValueError:
        return None


def pm_offset(d, filters):
    """PM2.5 as reported = PM_true + c / V (a fixed mass c in ug on every filter): placebo b_V against c, and the blanks"""
    grid = np.round(np.arange(0, 60.01, 1.0), 1)
    curves = {}
    for sp in ("ec", "oc", "K"):
        bs, ses = [], []
        for c in grid:
            x = d.assign(pmc=d.pm - c / d.V)
            g = regress(x, sp, "pmc")
            bs.append(r(g["b_V"], 4)); ses.append(r(g["se_V"], 4))
        curves[sp] = {"b_V": bs, "se_V": ses}

    def bv(c, sp="ec", z=0.0):
        g = regress(d.assign(pmc=d.pm - c / d.V), sp, "pmc")
        return g["b_V"] - z * g["se_V"]
    c_star = _root(lambda c: bv(c), 0, 60)
    c_lo = _root(lambda c: bv(c, z=1.645), 0, 60)       # the c at which the lower 90 % bound of b_V reaches 0
    c_hi = _root(lambda c: bv(c, z=-1.645), 0, 60)
    blanks = None
    if filters is not None:
        fb = filters[(filters.ExternalFilterType == "FB")].copy()
        fb["code"] = fb.ExternalFilterId.str[:4]
        dl = fb[fb.code == "INDH"].MassCollectedOnFilter.dropna().to_numpy(float)
        net = fb.MassCollectedOnFilter.dropna().to_numpy(float)
        blanks = {"n": int(len(dl)), "median": r(np.median(dl), 2), "mean": r(dl.mean(), 2), "q25": r(np.percentile(dl, 25), 2),
                  "q75": r(np.percentile(dl, 75), 2), "max": r(dl.max(), 1), "values": sorted(r(v, 1) for v in dl),
                  "n_above_c_star": int((dl >= c_star).sum()) if c_star else None,
                  "network_n": int(len(net)), "network_median": r(np.median(net), 2),
                  "placebo_at_median": {k: r(v, 3) for k, v in zip(("b_V", "se_V"), _bse(d, np.median(dl)))},
                  "placebo_at_mean": {k: r(v, 3) for k, v in zip(("b_V", "se_V"), _bse(d, dl.mean()))},
                  "hips_pm_at_median": {k: r(v, 3) for k, v in zip(("b_V", "se_V"), _bse(d, np.median(dl), "fabs"))},
                  "hips_pm_at_mean": {k: r(v, 3) for k, v in zip(("b_V", "se_V"), _bse(d, dl.mean(), "fabs"))}}
    masses = d[d.pm > 0].mass_ug
    by_run = {f"{int(h)} h": r(d[(d.pm > 0) & (d.hours.round() == h)].mass_ug.median(), 1) for h in (12, 6)}
    # does public PM2.5 subtract a blank? it equals MassCollectedOnFilter / SampleVolume_m3 to rounding
    identity = None
    if filters is not None:
        f = filters[filters.ExternalFilterType == "PM2.5"].drop_duplicates("base").set_index("base")
        x = d.join(f[["MassCollectedOnFilter", "SampleVolume_m3"]], on="id").dropna(subset=["pm", "MassCollectedOnFilter"])
        rel = x.pm / (x.MassCollectedOnFilter / x.SampleVolume_m3) - 1
        identity = {"n": int(len(x)), "median_rel_diff": r(float(np.median(rel)), 6), "max_abs_rel_diff": r(float(np.abs(rel).max()), 4)}
    return {"c_grid": grid.tolist(), "curves": curves, "c_star": r(c_star, 1), "c_lo": r(c_lo, 1), "c_hi": r(c_hi, 1),
            "blanks": blanks, "filter_mass": {"median": r(masses.median(), 1), "p5": r(masses.quantile(0.05), 1),
                                              "p95": r(masses.quantile(0.95), 1), "by_run": by_run},
            "public_pm_is_mass_over_volume": identity}


def _bse(d, c, sp="ec"):
    g = regress(d.assign(pmc=d.pm - c / d.V), sp, "pmc")
    return g["b_V"], g["se_V"]


def ec_offset(d):
    """FTIR EC as reported = EC_true + e / V (e ug per filter): the placebo and HIPS / EC against e"""
    grid = np.round(np.arange(-6, 1.01, 0.25), 2)
    pl, hp = [], []
    for e in grid:
        x = d.assign(ecc=d.ec - e / d.V)
        g, h = regress(x, "ecc", "pm"), regress(x, "fabs", "ecc")
        pl.append([r(g["b_V"], 4), r(g["se_V"], 4)]); hp.append([r(h["b_V"], 4), r(h["se_V"], 4)])
    e_star = _root(lambda e: regress(d.assign(ecc=d.ec - e / d.V), "ecc", "pm")["b_V"], -6, 1)
    loading = d[d.ec > 0].ec * d[d.ec > 0].V
    mdl = 0.248  # public EC MDL at Delhi, ug/m3 (FilterBased_ChemSpecPM25_INDH.csv, median)
    return {"e_grid": grid.tolist(), "placebo": pl, "hips": hp, "e_star": r(e_star, 2),
            "ec_on_filter": {"median": r(loading.median(), 1), "p5": r(loading.quantile(0.05), 1), "p95": r(loading.quantile(0.95), 1)},
            "mdl_ug_per_filter": r(mdl * d.V.median(), 2), "mdl_ugm3": mdl}


# ------------------------------------------------------------------------------------------------ C1 November and months
def november(d):
    x = d[(d.ym == "2025-11") & (d.ec > 0)].copy()
    long_ = x.hours >= 11
    out = []
    ratios = [("fabs", "ec", "HIPS Fabs ÷ FTIR EC"), ("fabs", "pm", "HIPS Fabs ÷ PM2.5"), ("fabs", "pmnv", "HIPS Fabs ÷ PM2.5 without NH₄NO₃/Cl"),
              ("ec", "pm", "FTIR EC ÷ PM2.5"), ("oc", "pm", "FTIR OC ÷ PM2.5"), ("K", "pm", "K (XRF) ÷ PM2.5"),
              ("ec", "pmnv", "FTIR EC ÷ PM2.5 without NH₄NO₃/Cl"), ("svf", None, "semi-volatile share of PM2.5"),
              ("Cl", "pm", "Cl (XRF) ÷ PM2.5"), ("no3", "pm", "nitrate ÷ PM2.5")]
    idx = np.arange(len(x))
    combos = list(itertools.combinations(idx, int(long_.sum())))
    for n_, d_, label in ratios:
        v = np.log(x[n_] if d_ is None else x[n_] / x[d_]).to_numpy()
        obs = v[long_.to_numpy()].mean() - v[~long_.to_numpy()].mean()
        perm = np.array([v[list(c)].mean() - np.delete(v, list(c)).mean() for c in combos])
        p = float(np.mean(np.abs(perm) >= abs(obs) - 1e-12))
        row = {"ratio": label, "diff_log": r(obs, 3), "factor": r(np.exp(obs), 3), "p_exact": r(p, 3), "n_perm": len(combos)}
        if n_ == "fabs":
            u = np.log(1 - x.tau / TINF).to_numpy()
            row["expected_from_tau"] = r(u[long_.to_numpy()].mean() - u[~long_.to_numpy()].mean(), 3)
        out.append(row)
    pts = [{"id": i, "date": s.strftime("%Y-%m-%d"), "hours": r(h, 1), "V": r(v, 3), "tau": r(t, 3), "fabs_ec": r(fa / e, 2),
            "ec_pm": r(e / p, 4), "svf": r(sv, 3), "pm": r(p, 1), "oc_ec": r(o / e, 2)}
           for i, s, h, v, t, fa, e, p, sv, o in zip(x.id, x.start, x.hours, x.V, x.tau, x.fabs, x.ec, x.pm, x.svf, x.oc)]
    return {"n_12h": int(long_.sum()), "n_6h": int((~long_).sum()), "ids_12h": x[long_].id.tolist(), "tests": out, "filters": pts}


def months(d):
    x = d[d.ec > 0].copy()
    for k in ("ec", "oc", "K", "S", "Cl", "no3"):
        x[k + "_pm"] = x[k] / x.pm
    x["fabs_ec"] = x.fabs / x.ec
    g = x.groupby("ym")
    t = pd.DataFrame({"n": g.size(), "hours": g.hours.median(), "pm": g.pm.median(), "tau": g.tau.median(), "ec_pm": g.ec_pm.median(),
                      "oc_pm": g.oc_pm.median(), "K_pm": g.K_pm.median(), "S_pm": g.S_pm.median(), "Cl_pm": g.Cl_pm.median(),
                      "no3_pm": g.no3_pm.median(), "svf": g.svf.median(), "fabs_ec": g.fabs_ec.median(),
                      "lots": g.lot.agg(lambda s: "/".join(sorted(set(map(str, s.dropna())))) or None)})
    return {"ym": t.index.tolist(), **{c: [None if pd.isna(v) else (v if isinstance(v, str) else r(v, 4)) for v in t[c]] for c in t.columns}}


# ------------------------------------------------------------------------------------------------ C1 aethalometer
def deming_log(x, y, lam=1.0):
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = ((x - mx) ** 2).sum(), ((y - my) ** 2).sum(), ((x - mx) * (y - my)).sum()
    dd = syy - lam * sxx
    return (dd + np.sqrt(dd * dd + 4 * lam * sxy * sxy)) / (2 * sxy)


def aeth(d):
    a = pd.read_pickle(AETH)
    a = a.loc[:, ~a.columns.duplicated()].copy()
    a["day"] = pd.to_datetime(a["day_9am"]).dt.normalize()
    x = d.assign(day=d.start.dt.normalize()).merge(a[["day", "IR BCc", "data_completeness_pct"]], on="day")
    x = x[x["IR BCc"].notna()].copy()
    n_any = int(len(x)); x = x[x.ec > 0].copy()
    x["bc"] = x["IR BCc"] / 1000
    lb = np.log(x.bc.to_numpy())
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(x), len(x)) for _ in range(2000)]
    fits = []
    for key, label, col in (("ec", "FTIR EC", "ec"), ("fabs", "HIPS Fabs", "fabs"), ("pm", "PM2.5 mass", "pm")):
        ly = np.log(x[col].to_numpy())
        b = deming_log(lb, ly); bb = [deming_log(lb[i], ly[i]) for i in boots]
        fits.append({"key": key, "label": label, "n": int(len(x)), "slope": r(b, 3), "lo": r(np.percentile(bb, 5), 3), "hi": r(np.percentile(bb, 95), 3),
                     "ols": r(np.polyfit(lb, ly, 1)[0], 3), "r": r(np.corrcoef(lb, ly)[0, 1], 3)})
    exp_hips = float(np.median(1 - x.tau / TINF))  # local log-log slope of the IMPROVE curve, d log tau / d log x = 1 - tau / tau_inf
    pts = [{"id": i, "date": s.strftime("%Y-%m-%d"), "hours": r(h, 1), "V": r(v, 3), "bc": r(b, 3), "ec": r(e, 3), "fabs": r(f, 2), "tau": r(t, 3),
            "pm": r(p, 2), "completeness": r(c, 1)}
           for i, s, h, v, b, e, f, t, p, c in zip(x.id, x.start, x.hours, x.V, x.bc, x.ec, x.fabs, x.tau, x.pm, x.data_completeness_pct)]
    return {"n_days_matched": n_any, "n": int(len(x)), "hours": sorted({r(h, 0) for h in x.hours}), "first": x.start.min().strftime("%Y-%m-%d"),
            "last": x.start.max().strftime("%Y-%m-%d"), "volume_range": [r(x.V.min(), 3), r(x.V.max(), 3)],
            "aeth_last_day": a.day.max().strftime("%Y-%m-%d"), "fits": fits, "expected_hips_slope": r(exp_hips, 3),
            "ec_on_filter": [r((x.ec * x.V).min(), 1), r((x.ec * x.V).max(), 1)], "points": pts}


# ------------------------------------------------------------------------------------------------ C2 filters above the line
def c2_sites(filters: pd.DataFrame | None):
    lin = json.load(open(D / "hips_linearise/linearise.json"))
    ref = {row["id"]: row for row in json.load(open(D / "spartan_reference.json"))["rows"]}
    a_imp = float(lin["a_per_ug"])
    rows = []
    for f in lin["filters"]:
        if f["ftir"] is None or not f["volume_known"]:
            continue
        rows.append(dict(site="Addis Ababa", code="ETAD", id=f["id"], season=f["season"], lot=f["lot"], tau=f["tau"], V=f["volume_m3"],
                         fabs=f["tau"] * TAU_PER / f["volume_m3"], ec=f["ftir"]))
    lots = None
    if filters is not None:
        lots = filters[filters.ExternalFilterType == "PM2.5"].drop_duplicates("base").set_index("base").ExternalLotId
    for fid, row in ref.items():
        if row["code"] != "INDH" or row.get("excluded"):
            continue
        fabs, V, ec = num(row.get("HIPS Fabs")), num(row.get("Sampled volume")), num(row.get("EC (FTIR)"))
        if not (fabs > 0 and V > 0 and ec > 0):
            continue
        m = pd.Timestamp(row["date"]).month
        rows.append(dict(site="Delhi", code="INDH", id=fid, season=delhi_season(m), lot=None if lots is None else lots.get(fid),
                         tau=fabs * V / TAU_PER, V=V, fabs=fabs, ec=ec))
    s = pd.DataFrame(rows)
    s["date"] = s.id.map(lambda i: ref.get(i, {}).get("date"))
    s["t"] = pd.to_datetime(s.date)
    s["dec_year"] = s.t.dt.year + (s.t.dt.dayofyear - 1) / 365.25
    for k in ("pm", "oc", "K", "Si", "Al", "Fe", "Ca", "S", "kion"):
        s[k] = s.id.map(lambda i, k=k: num(ref.get(i, {}).get(SPECIES[k][0])))
    s["L"] = s.ec * s.V
    return s, a_imp


def site_level(L, tau, T=TINF):
    """the site's own absorption per ug EC, with the IMPROVE bend: least squares on log tau"""
    f = lambda q: np.log(hyper(np.exp(q[0]) * L, T)) - np.log(tau)  # noqa: E731
    return float(np.exp(optimize.least_squares(f, [np.log(0.04)]).x[0]))


VIEWS = [("measured", "as measured: HIPS BC (Fabs ÷ 10) above FTIR EC"),
         ("linearised", "linearised at τ∞ 2.26: Fabs ÷ (1 − τ/τ∞) ÷ 10 above FTIR EC"),
         ("curve", "above the IMPROVE curve: τ above aL/(1 + aL/τ∞)")]


def above(view, tau, fabs, ec, V, a_imp):
    if view == "measured":
        return fabs / MAC > ec
    if view == "linearised":
        return fabs / (1 - tau / TINF) / MAC > ec
    return tau > hyper(a_imp * ec * V)


def c2(filters, errs):
    s, a_imp = c2_sites(filters)
    e_ec, e_fabs, spread = errs["ECf"]["relative"], errs["fAbs"]["relative"], errs["light"]["real_spread"]
    rng = np.random.default_rng(SEED)
    sites, sims = [], []
    for site in ("Addis Ababa", "Delhi"):
        x = s[s.site == site]
        tau, fabs, ec, V, L = (x[k].to_numpy(float) for k in ("tau", "fabs", "ec", "V", "L"))
        a_site = site_level(L, tau)
        resid = np.log(tau) - np.log(hyper(a_site * L))
        heavy = tau >= HEAVY
        obs = {v: {"all": int(above(v, tau, fabs, ec, V, a_imp).sum()), "heavy": int((above(v, tau, fabs, ec, V, a_imp) & heavy).sum())} for v, _ in VIEWS}
        # the straight line at the site's own level: a heavy filter above it shows no loading effect at all
        obs["unbent_site"] = {"all": int((tau > a_site * L).sum()), "heavy": int(((tau > a_site * L) & heavy).sum())}
        for truth, a_true in (("improve", a_imp), ("site", a_site)):
            for ec_err, ekey in ((e_ec, "phoenix"), (0.147, "wide")):
                if ekey == "wide" and truth == "improve":
                    continue
                counts = {v: {"all": [], "heavy": []} for v, _ in VIEWS + [("unbent_site", "")]}
                sds = []
                for _ in range(N_SIM):
                    t_true = hyper(a_true * np.exp(rng.normal(0, spread, len(L))) * L)
                    t_sim = t_true * np.exp(rng.normal(0, e_fabs, len(L)))
                    ec_sim = ec * np.exp(rng.normal(0, ec_err, len(L)))
                    f_sim = t_sim * TAU_PER / V
                    hv = t_sim >= HEAVY
                    for v, _ in VIEWS:
                        ab = above(v, t_sim, f_sim, ec_sim, V, a_imp)
                        counts[v]["all"].append(int(ab.sum())); counts[v]["heavy"].append(int((ab & hv).sum()))
                    ab = t_sim > a_site * ec_sim * V
                    counts["unbent_site"]["all"].append(int(ab.sum())); counts["unbent_site"]["heavy"].append(int((ab & hv).sum()))
                    sds.append(np.std(np.log(t_sim) - np.log(hyper(a_true * ec_sim * V))))
                for v in counts:
                    for sub in ("all", "heavy"):
                        c = np.array(counts[v][sub]); o = obs[v][sub]
                        sims.append({"site": site, "truth": truth, "ec_error": ekey, "view": v, "subset": sub, "observed": o,
                                     "sim_median": r(np.median(c), 1), "sim_lo": r(np.percentile(c, 5), 1), "sim_hi": r(np.percentile(c, 95), 1),
                                     "p_at_least": r(float(np.mean(c >= o)), 4), "p_at_most": r(float(np.mean(c <= o)), 4),
                                     "hist": np.bincount(c, minlength=len(L) + 1).tolist()})
                sims.append({"site": site, "truth": truth, "ec_error": ekey, "view": "resid_sd", "subset": "all", "observed": r(resid.std(), 4),
                             "sim_median": r(np.median(sds), 4), "sim_lo": r(np.percentile(sds, 5), 4), "sim_hi": r(np.percentile(sds, 95), 4),
                             "p_at_least": r(float(np.mean(np.array(sds) >= resid.std())), 4), "p_at_most": None, "hist": None})
        # the spread in absorption per EC the residuals imply, once measurement error is taken out
        implied = float(np.sqrt(max(resid.var() - e_ec ** 2 - e_fabs ** 2, 0)))
        sites.append({"site": site, "code": x.code.iloc[0], "n": int(len(x)), "n_heavy": int(heavy.sum()), "a_site": r(a_site, 5),
                      "a_ratio": r(a_site / a_imp, 3), "resid_sd": r(resid.std(), 4), "implied_real_spread": r(implied, 4),
                      "tau_median": r(np.median(tau), 3), "observed": obs,
                      "points": {"id": x.id.tolist(), "tau": [r(v, 4) for v in tau], "ec": [r(v, 3) for v in ec], "V": [r(v, 3) for v in V],
                                 "L": [r(v, 2) for v in L], "resid": [r(v, 4) for v in resid], "season": x.season.tolist(),
                                 "lot": [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in x.lot]}})
    return s, a_imp, sites, sims


COVARIATES = [("season", "season", "cat"), ("lot", "filter lot", "cat"),
              ("si_pm", "Si ÷ PM2.5 (dust)", "num"), ("al_pm", "Al ÷ PM2.5 (dust)", "num"), ("fe_pm", "Fe ÷ PM2.5 (dust)", "num"),
              ("ca_pm", "Ca ÷ PM2.5 (dust)", "num"), ("Si", "Si (µg/m³)", "num"), ("oc_ec", "FTIR OC ÷ FTIR EC", "num"),
              ("k_ec", "K (XRF) ÷ FTIR EC", "num"), ("k_pm", "K (XRF) ÷ PM2.5", "num"), ("oc_pm", "FTIR OC ÷ PM2.5", "num"),
              ("ec", "FTIR EC (µg/m³)", "num"), ("pm", "PM2.5 (µg/m³)", "num"), ("V", "sampled volume (m³)", "num"),
              ("dec_year", "date", "num"), ("tau", "HIPS optical depth τ", "num")]


def distinguishing(s, sites):
    res = {x["site"]: dict(zip(x["points"]["id"], x["points"]["resid"])) for x in sites}
    s = s.copy()
    s["resid"] = [res[a][b] for a, b in zip(s.site, s.id)]
    s["si_pm"], s["al_pm"], s["fe_pm"], s["ca_pm"] = s.Si / s.pm, s.Al / s.pm, s.Fe / s.pm, s.Ca / s.pm
    s["oc_ec"], s["k_ec"], s["k_pm"], s["oc_pm"] = s.oc / s.ec, s.K / s.ec, s.K / s.pm, s.oc / s.pm
    out = []
    for site in ("Addis Ababa", "Delhi"):
        x = s[s.site == site]
        for key, label, kind in COVARIATES:
            y = x[[key, "resid"]].dropna()
            if kind == "cat":
                if y[key].nunique() < 2:
                    continue
                tab = pd.crosstab(y[key], y.resid > 0)
                chi = stats.chi2_contingency(tab) if tab.shape[1] == 2 else None
                groups = [{"level": str(k), "n": int(len(g)), "share_above": r(float((g.resid > 0).mean()), 3), "median_resid": r(g.resid.median(), 3)}
                          for k, g in y.groupby(key)]
                out.append({"site": site, "key": key, "label": label, "kind": kind, "n": int(len(y)), "groups": groups,
                            "p": r(chi[1], 4) if chi else None, "kruskal_p": r(stats.kruskal(*[g.resid for _, g in y.groupby(key)]).pvalue, 4)})
            else:
                rho, p = stats.spearmanr(y[key], y.resid)
                ya, yb = y[y.resid > 0][key], y[y.resid <= 0][key]
                out.append({"site": site, "key": key, "label": label, "kind": kind, "n": int(len(y)), "rho": r(rho, 3), "p": r(p, 4),
                            "median_above": r(ya.median(), 4), "median_below": r(yb.median(), 4),
                            "mw_p": r(stats.mannwhitneyu(ya, yb).pvalue, 4) if len(ya) and len(yb) else None,
                            "mechanical": key in ("oc_ec", "k_ec", "ec", "tau")})
    return out


# ------------------------------------------------------------------------------------------------ build
def build(bundle_arg: str | None = None) -> dict:
    bundle = hips_bundle(bundle_arg)
    filters = load_bundle_filters(bundle)
    d = load_delhi(filters)
    regs = delhi_regressions(d)
    errs = json.load(open(D / "hips_linearise/ceiling_checks.json"))["errors"]
    s, a_imp, sites, sims = c2(filters, errs)
    by_run = d[d.ec > 0].groupby(d.hours.round()).size()
    return {
        "schema_version": 1, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "gallery/data/export_spartan_filter_checks.py",
        "settings": {"tau_inf": TINF, "a_per_ug": r(a_imp, 6), "mac": MAC, "heavy_tau": HEAVY, "seed": SEED, "n_sim": N_SIM,
                     "ec_error": errs["ECf"]["relative"], "fabs_error": errs["fAbs"]["relative"], "real_spread": errs["light"]["real_spread"],
                     "ec_error_wide": 0.147, "bundle": "SPARTAN HIPS network bundle 2026-10-19 (spartan_Filters.csv)" if bundle else None},
        "delhi": {"n": int(len(d)), "n_with_ec": int((d.ec > 0).sum()), "by_run_with_ec": {f"{int(k)} h": int(v) for k, v in by_run.items()},
                  "nov_12h": nov_12h_ids(d), "regressions": regs, "original_check": check_original(regs),
                  "pm_offset": pm_offset(d, filters), "ec_offset": ec_offset(d), "november": november(d), "months": months(d), "aeth": aeth(d)},
        "above": {"sites": sites, "sims": sims, "distinguishing": distinguishing(s, sites),
                  "views": [{"key": k, "label": lab} for k, lab in VIEWS] + [{"key": "unbent_site", "label": "above the straight line at the site's own level (no loading effect at all)"}]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hips-bundle", default=None, help="unpacked SPARTAN HIPS network bundle (spartan_Filters.csv)")
    args = ap.parse_args()
    payload = build(args.hips_bundle)
    if payload["settings"]["bundle"] is None:
        print("warning: no SPARTAN HIPS bundle found; field blanks and lots are left out")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
