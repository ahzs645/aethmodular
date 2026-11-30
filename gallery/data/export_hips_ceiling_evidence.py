"""Which data set should define the HIPS ceiling tau_inf, and does each SPARTAN site need its own? For the Experimental page
"Which ceiling, and one per site?" (Ann's 24 Nov asks; status doc open questions 1 and 3).

    uv run --no-sync python gallery/data/export_hips_ceiling_evidence.py          # about 70 s, fixed seeds

The same numbers as research/improve_hips_offset/tau_ceiling_evidence_20261130.ipynb (30 Nov 2026). The curve is
tau = a L / (1 + a L / tau_inf): tau is HIPS optical depth (Fabs x sampled volume / 353 for SPARTAN's 3.53 cm2 deposit),
L the reference loading on the filter (ug), a the absorption per ug of the reference (free here), tau_inf the ceiling.

  estimates     every tau_inf estimate, grouped by what it is calibrated against (IMPROVE TOR EC, CSN HIPS, SPARTAN's
                own aethalometers, run lengths and FTIR EC), recomputed from the committed exports where they hold the
                inputs (group medians, CSN groups, Delhi regressions, aethalometer and FTIR filters), with the Addis and
                Delhi fit of FTIR EC on HIPS BC linearised at each one (Deming lambda 2.96 at MAC 10; MAC for slope 1 =
                10 / slope). White's screen (alpha) estimates linearise through the screen model itself.
  mac           Addis and Delhi MAC for slope 1 and intercept on a grid of ceilings
  aeth          HIPS tau against aethalometer loading (filter-window BC x the filter's volume) at Addis (Jacros) and
                Pasadena (JPL) from aeth_loading_k.json's minute-level filter windows (tape-step k), and at Delhi and
                Beijing from the 9am daily pickles (the instrument's own DualSpot BCc); a free; 1,000 filter resamples;
                tau coverage; and the ceiling after errors in x, bracketed by simulation
  ftir          the same curve against FTIR EC x volume at every SPARTAN site with 20 filters: per-site a with one shared
                ceiling, or a ceiling per site, compared by likelihood ratio and AIC, without and with a constant offset in tau
                per site; per-site ceilings with intervals; for every site (and aethalometer) four shapes by AIC (line, line +
                offset, ceiling, ceiling + offset): the bend is "identified" only if a ceiling beats a line with an offset
  site_ceilings {site_code: {tau_inf, lo, hi, n, basis}} for the sites with an informative estimate
  verdict       the short answers

Inputs: hips_linearise/{linearise,improve_periods,ceiling_checks,improve_density,warren,csn}.json,
experimental/{spartan_curve,aeth_loading_k}.json, spartan_reference.json, weather/filters.json, src/lib/hipsSites.json,
research/ftir_hips_chem/processed_sites/df_{Delhi,Beijing}_9am_resampled.pkl.
Writes gallery/app/public/data/experimental/hips_ceiling_evidence.json (no Phoenix drain-disc data).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_hips_ceiling_checks as checks  # noqa: E402  (fit_medians; puts research/ftir_hips_chem on the path)
import export_hips_csn as csn  # noqa: E402  (fit, MODELS)
import export_hips_warren as warren  # noqa: E402  (two_zone, White 2025 Eq. 15)
import export_spartan_curve as sc  # noqa: E402  (hyper, inv, fit_ceiling, deming)

ROOT = HERE.parents[1]
D = ROOT / "gallery/app/public/data"
OUT = D / "experimental/hips_ceiling_evidence.json"
PICKLES = ROOT / "research/ftir_hips_chem/processed_sites"
SEED = 20261130
N_BOOT = 1000          # filter resamples for single-site fits
N_BOOT_SHARED = 200    # within-site resamples for the shared-ceiling fit
LAM, MAC, AREA_DIV = 2.96, 10.0, 353.0
TINF = 2.2596          # IMPROVE 17-group ceiling
HIPS_ERR = 0.04        # HIPS reading error per filter (IMPROVE collocated, ceiling_checks.json)
TAU_INFORMATIVE = 0.4  # a site whose filters stay below this cannot identify the ceiling
MIN_N = 20
T_MAX = 50.0           # sc.fit_ceiling's upper bound: a fit there found no ceiling


def r(v, nd=4):
    return None if v is None or not np.isfinite(v) else float(round(float(v), nd))


# ----------------------------------------------------------------------------- SPARTAN filters and the MAC at a ceiling
def spartan_frames(lin: dict, ref: dict) -> dict[str, pd.DataFrame]:
    """Addis: linearise.json's 189 FTIR filters (the set of every earlier Addis fit). Delhi: spartan_reference.json."""
    a = pd.DataFrame([f for f in lin["filters"] if f["ftir"] is not None])[["id", "tau", "hips_bc", "ftir"]]
    rows = []
    for row in ref.values():
        if row["code"] != "INDH" or row.get("excluded"):
            continue
        fabs, V, ec = (row.get(k) for k in ("HIPS Fabs", "Sampled volume", "EC (FTIR)"))
        if all(isinstance(v, (int, float)) for v in (fabs, V, ec)) and fabs > 0 and V > 0:
            rows.append({"id": row["id"], "tau": fabs * V / AREA_DIV, "hips_bc": fabs / MAC, "ftir": ec})
    return {"addis": a, "delhi": pd.DataFrame(rows)}


def hyper_factor(T: float):
    return lambda tau: np.where(tau < T, 1 / (1 - tau / T), np.nan)


def screen_factor(alpha: float):
    x = np.linspace(0, 40, 400001)
    t = warren.two_zone(x, alpha)
    return lambda tau: np.interp(tau, t, x) / tau


def outcome(frame: pd.DataFrame, factor) -> dict:
    tau = frame["tau"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        u = factor(tau)
    keep = np.isfinite(u) & (u > 0)
    s, b = sc.deming(frame["hips_bc"].to_numpy()[keep] * u[keep], frame["ftir"].to_numpy()[keep], LAM)
    return {"slope": r(s, 3), "intercept": r(b, 2), "mac": r(MAC / s, 1) if s > 0 else None, "filters": int(keep.sum()),
            "past": int((~keep).sum()), "median_factor": r(float(np.median(u[keep])), 3)}


def consequences(frames: dict, factor) -> dict:
    return {k: outcome(f, factor) for k, f in frames.items()}


def mac_grid(frames: dict) -> dict:
    grid = np.round(np.arange(1.4, 6.0001, 0.02), 2)
    out = {"tau_inf": grid.tolist()}
    for k, f in frames.items():
        rows = [outcome(f, hyper_factor(T)) for T in grid]
        out[k] = {"mac": [x["mac"] for x in rows], "intercept": [x["intercept"] for x in rows], "past": [x["past"] for x in rows]}
    out["measured"] = {k: outcome(f, lambda t: np.ones_like(t)) for k, f in frames.items()}
    return out


def equivalent_ceiling(alpha: float, tau: float) -> float:
    """The tau_inf whose correction at optical depth tau equals White's screen at alpha (1 / (1 - tau / T) = x / tau)."""
    u = float(screen_factor(alpha)(np.array([tau]))[0])
    return tau / (1 - 1 / u)


# ----------------------------------------------------------------------------- IMPROVE and CSN estimates
def improve_estimates(ex: dict, frames: dict, tau_addis: float) -> list[dict]:
    lin, per, chk, dens, war, cs = (ex[k] for k in ("linearise", "periods", "checks", "density", "warren", "csn"))
    out = []

    def add(key, label, basis, against, T, lo, hi, n, n_what, doc, how, bias, factor=None, extra=None):
        out.append({"key": key, "label": label, "basis": basis, "against": against, "tau_inf": r(T, 3), "lo": r(lo, 3), "hi": r(hi, 3),
                     "n": n, "n_what": n_what, "doc": doc, "how": how, "bias": bias, **(extra or {}),
                     **consequences(frames, factor or hyper_factor(T))})

    s = pd.DataFrame([x for x in lin["strata"] if x["population"] == "all sites"])
    (_, T), _ = checks.fit_medians(s["loading_ug"].to_numpy(), s["tau"].to_numpy())
    pub = lin["improve_ceilings"][0]
    add("improve_groups", "IMPROVE, 17 group medians (published)", "IMPROVE", "TOR EC, grouped by the previous sample", T, pub["tau_inf_lo"], pub["tau_inf_hi"],
        pub["samples"], "filters", "2.26 [1.82, 2.70]", "refitted from linearise.json's 17 medians; interval from 200 site resamples (export)",
        "Jul-Oct samples pull it low (see the season rows)")
    for f in dens["fits"]:
        if f["population"] == "all sites" and f["from_ug"] == 0.0:
            add(f"improve_single_{f['residual']}", f"IMPROVE, single filters, {'τ' if f['residual'] == 'absolute' else 'log τ'} residuals", "IMPROVE",
                "TOR EC, each filter's own", f["tau_inf"], f["tau_inf_lo"], f["tau_inf_hi"], f["samples"], "filters",
                "2.68 / 1.72 (range 1.7 to 2.9)", "copied from improve_density.json (needs every sample)",
                "TOR's error on x: log residuals bias low, absolute residuals weight the dark filters")

    def by_bend(c):
        return 1 / c["bend_hi"], 1 / c["bend_lo"]

    for c in per["cells"]:
        if c["season"] == "all":
            (_, T), _ = checks.fit_medians(np.array([g["loading_ug"] for g in c["groups"]]), np.array([g["tau"] for g in c["groups"]]))
            lo, hi = by_bend(c)
            add(f"improve_{c['era']}", f"IMPROVE, {c['era_label']}", "IMPROVE", "TOR EC, grouped by the previous sample", T, lo, hi, c["filters"], "filters",
                "2.97" if c["era"] == "old" else "1.73", "refitted from improve_periods.json's medians; interval 60 site resamples",
                "the 2017-25 bend is the Jul-Oct months" if c["era"] == "new" else "")
    for c in per["pooled"]:
        if c["season"] == "all":
            continue
        (_, T), _ = checks.fit_medians(np.array([g["loading_ug"] for g in c["groups"]]), np.array([g["tau"] for g in c["groups"]]))
        lo, hi = by_bend(c)
        nj = c["season"] == "rest"
        add(f"improve_{c['season']}", f"IMPROVE, {c['label']} only, 2008-2025", "IMPROVE", "TOR EC, grouped by the previous sample", T, lo, hi, c["filters"], "filters",
            "3.26 (3.20 in both eras)" if nj else "1.42", "refitted from improve_periods.json's pooled medians",
            "no fire season; the cleanest TOR-based estimate of a pure loading effect" if nj else "smoke, TOR charring or brown carbon may add to the bend")
    for c in per["cells"]:
        if c["season"] == "rest":
            lo, hi = by_bend(c)
            add(f"improve_rest_{c['era']}", f"IMPROVE, Nov-Jun, {c['era_label']}", "IMPROVE", "TOR EC, grouped by the previous sample", c["tau_inf"], lo, hi,
                c["filters"], "filters", "3.20 [2.52, 4.56] / 3.20 [2.00, 4.68]", "improve_periods.json cell", "")
    sets = {x["key"]: x for x in war["sets"]}
    for key, label, doc in (("white2025", "IMPROVE, White 2025's samples (2010-2020, sites with 1,000)", "2.20 (meeting: about 2.2)"),
                            ("white2016", "IMPROVE, White 2016's years (2005-2014, unmasked)", "2.42"),
                            ("unmasked", "IMPROVE, masked-area filters dropped", "2.23 [1.80, 2.64]")):
        x = sets[key]
        add(f"improve_{key}", label, "IMPROVE", "TOR EC, grouped by the previous sample", x["tau_inf"], x["lo"], x["hi"], x["filters"], "filters", doc,
            "copied from warren.json (needs every sample)", "")
    ws = chk["within_site"]
    add("improve_within_site", "IMPROVE, within sites (a per site, one ceiling)", "IMPROVE", "TOR EC, grouped by the previous sample within each site",
        ws["tau_inf"], ws["tau_inf_lo"], ws["tau_inf_hi"], ws["groups"], "site groups", "1.45 [1.10, 1.76]", "copied from ceiling_checks.json",
        "sites' own darkest groups carry the bend; smoke sites dominate the dark end")
    e = next(x for x in chk["eiv"] if x["key"] == "measured_real")
    add("improve_eiv", "IMPROVE, single filters, errors in both axes", "IMPROVE", "TOR EC, each filter's own (ODR)", e["tau_inf"], e["tau_inf_lo"], e["tau_inf_hi"],
        e["samples"], "filters", "1.63 [1.48, 1.84]", "copied from ceiling_checks.json", "swings 1.6 to 2.3 with the error model")

    # CSN: refit the 11 medians of the all-pairs set, intervals from the export's 300 site-month resamples
    for st in cs["sets"]:
        if st["key"] not in ("all", "rest", "fire"):
            continue
        g = pd.DataFrame(st["groups"])
        tag = {"all": "", "rest": ", Nov-Jun", "fire": ", Jul-Oct"}[st["key"]]
        fit_c, _, _ = csn.fit(g, "curve")
        e = st["fits"]["curve"]
        add(f"csn_curve_{st['key']}", f"CSN, our curve, networks differ by a constant{tag}", "CSN", "CSN HIPS (Met One SASS) on the same days", fit_c[1], e["lo"][1], e["hi"][1],
            st["pairs"], "daily pairs", {"all": "2.29 [2.09, 2.50], constant 1.10", "rest": "2.44 [2.13, 2.62]", "fire": "2.04 [1.65, 2.43]"}[st["key"]],
            "refitted from csn.json's medians", "days sorted by IMPROVE TOR EC; sorting another way moves it 1.5 to 3.3",
            extra={"constant": r(fit_c[0], 3)})
        if st["key"] != "all":
            continue
        fit_1, _, _ = csn.fit(g, "curve1")
        e = st["fits"]["curve1"]
        add("csn_curve1", "CSN, our curve, no constant", "CSN", "CSN HIPS on the same days", fit_1[0], e["lo"][0], e["hi"][0], st["pairs"], "daily pairs",
            "2.76 [2.60, 2.90]", "refitted from csn.json's medians", "")
        for key, label, doc in (("alpha", "CSN, White's screen, constant free", "α 14.6 [11.9, 19.2]"), ("alpha1", "CSN, White's screen, no constant", "α 13.3 [11.5, 16.4]")):
            p, _, _ = csn.fit(g, key)
            alpha = p[-1]
            e = st["fits"][key]
            add(f"csn_{key}", label, "CSN", "CSN HIPS on the same days", equivalent_ceiling(alpha, tau_addis),   # more contrast, lower ceiling
                equivalent_ceiling(e["hi"][-1], tau_addis), equivalent_ceiling(e["lo"][-1], tau_addis), st["pairs"], "daily pairs", doc,
                f"α refitted; τ∞ is the curve with the same correction at the median Addis τ {tau_addis:.2f}", "",
                factor=screen_factor(alpha), extra={"alpha": r(alpha, 2), "alpha_lo": r(e["lo"][-1], 2), "alpha_hi": r(e["hi"][-1], 2)})
    add("white_alpha10", "White 2025, α = 10 (set on CSN means, 4 cities)", "CSN", "CSN HIPS network means", equivalent_ceiling(10, tau_addis), None, None, 1628, "daily pairs",
        "α 10 (no interval published)", f"τ∞ is the curve with the same correction at the median Addis τ {tau_addis:.2f}", "",
        factor=screen_factor(10), extra={"alpha": 10.0})
    return out


# ----------------------------------------------------------------------------- aethalometer fits
def boot_fit(X, T, n_boot=N_BOOT, seed=SEED):
    a, c = sc.fit_ceiling(X, T)
    rng = np.random.default_rng(seed)
    b = np.array([sc.fit_ceiling(X[j], T[j])[1] for j in (rng.integers(0, len(X), len(X)) for _ in range(n_boot))])
    at_bound = float(np.mean(b > 0.98 * T_MAX))
    lo, hi = np.percentile(b, [5, 95])
    res = np.log(sc.hyper(a * X, c)) - np.log(T)
    return {"a": r(a, 5), "tau_inf": r(c, 3) if c < 0.98 * T_MAX else None, "lo": r(lo, 3), "hi": r(hi, 3) if hi < 0.98 * T_MAX else None,
            "share_no_ceiling": r(at_bound, 3), "loglog": r(np.polyfit(np.log(X), np.log(T), 1)[0], 3), "rms_log": r(np.sqrt(np.mean(res ** 2)), 4)}


def coverage(tau) -> dict:
    tau = np.asarray(tau)
    return {"n": int(len(tau)), "min": r(tau.min(), 3), "p10": r(np.percentile(tau, 10), 3), "p50": r(np.median(tau), 3),
            "p90": r(np.percentile(tau, 90), 3), "max": r(tau.max(), 3), "share_over": r(np.mean(tau > TAU_INFORMATIVE), 3)}


def eiv_bracket(X, T, a, c, rms, n_rep=60, seed=SEED) -> dict:
    """The ceiling after errors in x. All scatter beyond HIPS's 4 % is put on x (the most it can be), the true loadings
    taken as the observed ones, and the true ceiling found whose fits (median of n_rep) land on the observed one."""
    if c is None or not np.isfinite(c):
        return {"sigma_x": None, "tau_inf_corrected": None}
    slope = 1 - np.median(T) / c
    sx = float(np.sqrt(max(rms ** 2 - HIPS_ERR ** 2, 0)) / slope)
    rng = np.random.default_rng(seed)

    def fitted(Tt):
        est = []
        for _ in range(n_rep):
            t = sc.hyper(a * X, Tt) * np.exp(rng.normal(0, HIPS_ERR, len(X)))
            est.append(sc.fit_ceiling(X * np.exp(rng.normal(0, sx, len(X))), t)[1])
        return float(np.median(est))

    grid = np.round(np.arange(c, c * 3 + 1e-9, 0.05), 3)
    vals = []
    for Tt in grid:
        vals.append(fitted(Tt))
        if vals[-1] >= c:
            break
    vals = np.array(vals)
    if vals[-1] < c:
        return {"sigma_x": r(sx, 3), "tau_inf_corrected": None, "at_true": [], "fitted": []}
    i = len(vals) - 1
    Tc = grid[i] if i == 0 else grid[i - 1] + (c - vals[i - 1]) * (grid[i] - grid[i - 1]) / (vals[i] - vals[i - 1])
    return {"sigma_x": r(sx, 3), "tau_inf_corrected": r(Tc, 3), "at_true": grid[:len(vals)].tolist(), "fitted": [r(v, 3) for v in vals]}


def tape_k(site: dict, ch: str, grid) -> float:
    """The k whose tape-advance step is 1 (fresh spot reads what the loaded one should)."""
    step = np.array([np.nan if v is None else v for v in site["channels"][ch]["step"]])
    ok = np.isfinite(step)
    g, s = np.asarray(grid)[ok], step[ok]
    i = int(np.flatnonzero((s[:-1] - 1) * (s[1:] - 1) <= 0)[0])
    return float(g[i] + (1 - s[i]) * (g[i + 1] - g[i]) / (s[i + 1] - s[i]))


def aeth_minute_site(code: str, aeth: dict, ref: dict) -> tuple[dict, list]:
    site = aeth["sites"][code]
    grid = np.array(aeth["settings"]["k_grid"])
    fl = site["filters"]
    variants, results = [], {}
    for ch in ("IR", "Red"):
        k = tape_k(site, ch, grid)
        variants.append((f"{ch.lower()}_tape", f"{ch} BC1 with the tape-step k {k:.4f}", ch, k))
    variants.append(("ir_instrument", "IR BCc, the instrument's live DualSpot K", "IR", None))
    variants.append(("ir_bc1", "IR BC1, no loading correction", "IR", 0.0))
    pts = None
    for key, label, ch, k in variants:
        c = site["channels"][ch]["filters"]
        X, T, ids = [], [], []
        for j, fid in enumerate(fl["id"]):
            row = ref.get(fid, {})
            if row.get("excluded"):
                continue
            hips, V = fl["hips"][j], fl["volume"][j]
            if k is None:
                bc = c["bc_instrument"][j]
            else:
                v = np.array([np.nan if x is None else x for x in c["bc_k"][j]])
                bc = float(np.interp(k, grid, v))
            if hips is None or V is None or bc is None or not (np.isfinite(bc) and bc > 0 and hips > 0 and V > 0):
                continue
            X.append(bc * V)
            T.append(hips * MAC * V / AREA_DIV)
            ids.append(fid)
        X, T = np.array(X), np.array(T)
        fit = boot_fit(X, T)
        results[key] = {"key": key, "label": label, "channel": ch, "k": r(k, 5) if k is not None else None, **fit}
        if pts is None:
            pts = [{"id": i, "x": r(x, 3), "tau": r(t, 4)} for i, x, t in zip(ids, X, T)]
            primary = (X, T, fit)
    return results, pts, primary


def aeth_pickle_site(name: str, code: str, windows: dict, ref: dict) -> tuple[dict, list, tuple, dict]:
    df = pd.read_pickle(PICKLES / f"df_{name}_9am_resampled.pkl")
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[df["IR BCc"].notna()].copy()
    df["d"] = pd.to_datetime(df["day_9am"]).dt.tz_localize(None).dt.normalize()   # the 9am day starting on this date
    df = df.set_index("d")
    meta = {"device": str(df["Device_ID"].iloc[0]), "days": int(len(df)), "flow_ratio": r((df["Flow1 (mL/min)"] / df["Flow2 (mL/min)"]).median(), 2),
            "k_effective": r(((1 - df["IR BC1 smoothed"] / df["IR BCc"]) / df["IR ATN1"]).median(), 4),
            "bc1_over_bcc": r((df["IR BC1 smoothed"] / df["IR BCc"]).median(), 3)}
    variants = [("ir_instrument", "IR BCc, the instrument's live DualSpot K", "IR BCc"), ("red_instrument", "Red BCc, the instrument's live DualSpot K", "Red BCc"),
                ("ir_bc1", "IR BC1 (smoothed), no loading correction", "IR BC1 smoothed")]
    results, pts, primary = {}, None, None
    for key, label, column in variants:
        bc = df[column]
        X, T, ids = [], [], []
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
                X.append(v.mean() / 1000 * V)
                T.append(fabs * V / AREA_DIV)
                ids.append(fid)
        X, T = np.array(X), np.array(T)
        fit = boot_fit(X, T)
        results[key] = {"key": key, "label": label, "channel": column.split()[0], "k": None, **fit}
        if pts is None:
            pts = [{"id": i, "x": r(x, 3), "tau": r(t, 4)} for i, x, t in zip(ids, X, T)]
            primary = (X, T, fit)
    return results, pts, primary, meta


AETH_SITES = [  # code, label, how, source
    ("ETAD", "Addis Ababa (Jacros, MA350-0238)", "minute", "ETAD-JACROS"),
    ("INDH", "Delhi (MA350-0216)", "pickle", "Delhi"),
    ("CHTS", "Beijing (WF0010)", "pickle", "Beijing"),
    ("USPA", "Pasadena (JPL, MA350-0229)", "minute", "USPA"),
]
AETH_NOTES = {
    "ETAD": "Minute records over each filter's own window; BC1 corrected with one k for the record, the k whose tape-advance step is 1 "
            "(0.0115 IR, no FTIR). Flow split near 55:45, so the live DualSpot K is noise here and is shown only for comparison.",
    "USPA": "Minute records over each filter's own window; tape-step k as at Addis (few advances, so k is loose). Pasadena filters stay light.",
    "INDH": "Daily 9am-to-9am means from the legacy pickle (window matched by date, half the window's days needed). BC is the instrument's own "
            "DualSpot BCc (live K every minute, Flow1:Flow2 about 2.3, nearer the 3:1 target than Addis); no k of ours.",
    "CHTS": "As Delhi: legacy 9am pickle, instrument DualSpot BCc, Flow1:Flow2 about 1.8. Beijing filters span 8 days for 24 h of sampling.",
}


def aeth_part(aeth: dict, ref: dict, windows: dict) -> list[dict]:
    out = []
    for code, label, how, src in AETH_SITES:
        if how == "minute":
            fits, pts, (X, T, fit) = aeth_minute_site(src, aeth, ref)
            meta = {}
        else:
            fits, pts, (X, T, fit), meta = aeth_pickle_site(src, code, windows, ref)
        cov = coverage(T)
        informative = bool(cov["n"] >= MIN_N and cov["p90"] >= TAU_INFORMATIVE and fit["hi"] is not None and fit["tau_inf"] is not None)
        bracket = eiv_bracket(X, T, fit["a"], fit["tau_inf"], fit["rms_log"]) if informative else {"sigma_x": None, "tau_inf_corrected": None}
        models = site_models(X, T)
        off = boot_offset(X, T) if informative else {"lo": None, "hi": None, "share_no_ceiling": None}
        for m in models.values():
            if isinstance(m, dict):
                m["loglik"] = r(m["loglik"], 3)
        a_pub = _fit_site(X, T, TINF)[0]     # this site's a with the published ceiling, for drawing that curve over the points
        out.append({"code": code, "label": label, "source": how, "note": AETH_NOTES[code], "meta": meta, "coverage": cov, "informative": informative,
                    "a_published": r(a_pub, 5),
                    "primary": next(iter(fits)), "fits": list(fits.values()), "eiv": bracket, "models": models,
                    "offset": {"tau_inf": models["ceiling_offset"]["tau_inf"], "c": models["ceiling_offset"]["c"], **off}, "points": pts})
        print(f"aeth {code}: n {cov['n']} tau p90 {cov['p90']} -> " + "; ".join(f"{f['key']} {f['tau_inf']} [{f['lo']}, {f['hi']}]" for f in fits.values())
              + f"; EIV {bracket.get('tau_inf_corrected')}; offset {models['ceiling_offset']['tau_inf']} [{off['lo']}, {off['hi']}] c {models['ceiling_offset']['c']}; "
              + f"bend {'identified' if models['bend_identified'] else 'not identified'} (" + ", ".join(f"{k} {v['delta_aic']}" for k, v in models.items() if isinstance(v, dict)) + ")", flush=True)
    return out


# ----------------------------------------------------------------------------- FTIR EC per site
def ftir_frame(ref: dict) -> pd.DataFrame:
    rows = []
    for row in ref.values():
        if row.get("excluded"):
            continue
        fabs, V, ec = (row.get(k) for k in ("HIPS Fabs", "Sampled volume", "EC (FTIR)"))
        if all(isinstance(v, (int, float)) for v in (fabs, V, ec)) and fabs > 0 and V > 0 and ec > 0:
            rows.append({"id": row["id"], "code": row["code"], "L": ec * V, "tau": fabs * V / AREA_DIV, "V": V})
    f = pd.DataFrame(rows)
    n = f.groupby("code").size()
    return f[f["code"].isin(n[n >= MIN_N].index)].reset_index(drop=True)


C_BOUNDS = (-1.0, 1.5)   # a constant offset in optical depth (absorption HIPS sees that the reference does not, or a blank offset)


def model_tau(L, a, T, c=0.0):
    """tau = c + a L / (1 + a L / T); T = inf is a straight line"""
    return c + (a * L if not np.isfinite(T) else sc.hyper(a * L, T))


def _fit_site(L, t, T=None, offset=False):
    """Least squares on log tau for one site. T None: free (bounded 0.3..50); a number (or inf): fixed. Returns (a, T, c, rss)"""
    lt = np.log(t)
    free_T = T is None

    def unpack(q):
        a = np.exp(q[0])
        TT = np.exp(q[1]) if free_T else T
        c = q[-1] if offset else 0.0
        return a, TT, c

    def res(q):
        a, TT, c = unpack(q)
        return np.log(np.maximum(model_tau(L, a, TT, c), 1e-6)) - lt

    x0, lb, ub = [np.log(np.median(t / L))], [-10.0], [5.0]
    if free_T:
        x0, lb, ub = x0 + [np.log(2.0)], lb + [np.log(0.3)], ub + [np.log(T_MAX)]
    if offset:
        x0, lb, ub = x0 + [0.0], lb + [C_BOUNDS[0]], ub + [C_BOUNDS[1]]
    q = optimize.least_squares(res, x0, bounds=(lb, ub)).x
    a, TT, c = unpack(q)
    return float(a), float(TT), float(c), float(np.sum(res(q) ** 2))


def _loglik(rss, n):
    return float(-0.5 * n * (np.log(2 * np.pi * rss / n) + 1))


def site_models(L, t) -> dict:
    """Four shapes for one site, compared by AIC (each with its own residual spread): a straight line through 0, a line with
    an offset, the ceiling, the ceiling with an offset. The bend is identified only if a ceiling beats the line with an offset."""
    n = len(L)
    out = {}
    for key, T, off, k in (("line", np.inf, False, 2), ("line_offset", np.inf, True, 3), ("ceiling", None, False, 3), ("ceiling_offset", None, True, 4)):
        a, TT, c, rss = _fit_site(L, t, T, off)
        out[key] = {"a": r(a, 5), "tau_inf": r(TT, 3) if np.isfinite(TT) and TT < 0.98 * T_MAX else None, "c": r(c, 4) if off else None,
                    "aic": r(2 * k - 2 * _loglik(rss, n), 2), "loglik": _loglik(rss, n)}
    best = min(v["aic"] for v in out.values())
    for v in out.values():
        v["delta_aic"] = r(v["aic"] - best, 2)
    out["bend_identified"] = bool(min(out["ceiling"]["aic"], out["ceiling_offset"]["aic"]) < out["line_offset"]["aic"] - 2)
    return out


def boot_offset(L, t, n_boot=500, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    b = np.array([_fit_site(L[j], t[j], None, True)[1] for j in (rng.integers(0, len(L), len(L)) for _ in range(n_boot))])
    lo, hi = np.percentile(b, [5, 95])
    return {"lo": r(lo, 3), "hi": r(hi, 3) if hi < 0.98 * T_MAX else None, "share_no_ceiling": r(float(np.mean(b > 0.98 * T_MAX)), 3)}


def shared_fit(groups, offset=False):
    """One ceiling for every site, a (and the offset) and the residual spread per site: maximise sum of -n/2 log(RSS/n) over T"""
    def obj(lT):
        return sum(len(L) * np.log(_fit_site(L, t, np.exp(lT), offset)[3] / len(L)) for L, t in groups)
    res = optimize.minimize_scalar(obj, bounds=(np.log(0.5), np.log(T_MAX)), method="bounded", options={"xatol": 1e-4})
    T = float(np.exp(res.x))
    return T, fixed_fit(groups, T, offset)


def fixed_fit(groups, T, offset=False):
    return sum(_loglik(_fit_site(L, t, T, offset)[3], len(L)) for L, t in groups)


def _root(fn, a, b):
    try:
        if fn(a) * fn(b) > 0:
            return None
        return optimize.brentq(fn, a, b, xtol=1e-4)
    except ValueError:
        return None


def compare(f: pd.DataFrame, sites: list[dict], codes: list[str], label: str, offset: bool) -> dict:
    """One shared ceiling against a ceiling per site (a, and the offset if any, always per site), by likelihood ratio and AIC"""
    groups = [(f.loc[f.code == c, "L"].to_numpy(), f.loc[f.code == c, "tau"].to_numpy()) for c in codes]
    S, n = len(groups), sum(len(L) for L, _ in groups)
    m = "ceiling_offset" if offset else "ceiling"
    base = 3 * S if offset else 2 * S        # a, sigma (and c) per site
    T, ll_shared = shared_fit(groups, offset)
    ll_per = sum(next(s["models"][m]["loglik"] for s in sites if s["code"] == c) for c in codes)
    rows = [("per_site", "a ceiling per site", ll_per, base + S, None), ("shared", "one ceiling, fitted", ll_shared, base + 1, T),
            ("pub", f"one ceiling fixed at {TINF:.2f} (IMPROVE groups)", fixed_fit(groups, TINF, offset), base, TINF),
            ("nj", "one ceiling fixed at 3.26 (IMPROVE Nov-Jun)", fixed_fit(groups, 3.2577, offset), base, 3.2577),
            ("line", "no ceiling (straight line)", fixed_fit(groups, np.inf, offset), base, None)]
    aic = [{"key": k, "label": lab, "loglik": r(ll, 2), "params": p, "aic": r(2 * p - 2 * ll, 2), "tau_inf": r(Tv, 3)} for k, lab, ll, p, Tv in rows]
    best = min(x["aic"] for x in aic)
    for x in aic:
        x["delta_aic"] = r(x["aic"] - best, 2)
    lr = 2 * (ll_per - ll_shared)
    cut = ll_shared - stats.chi2.ppf(0.90, 1) / 2
    lo = _root(lambda lT: fixed_fit(groups, np.exp(lT), offset) - cut, np.log(0.5), np.log(T))
    hi = _root(lambda lT: fixed_fit(groups, np.exp(lT), offset) - cut, np.log(T), np.log(T_MAX))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT_SHARED if not offset else N_BOOT_SHARED // 2):
        boot.append(shared_fit([(L[j], t[j]) for L, t in groups for j in [rng.integers(0, len(L), len(L))]], offset)[0])
    blo, bhi = np.percentile(boot, [5, 95])
    # heterogeneity of the per-site ceilings on the log scale, SE from each site's 90 % interval (sites with a finite one)
    key_lo, key_hi = ("off_lo", "off_hi") if offset else ("lo", "hi")
    ss = [s for s in sites if s["code"] in codes and s.get(key_hi) is not None and s.get(key_lo) and (s["models"][m]["tau_inf"])]
    lt = np.log([s["models"][m]["tau_inf"] for s in ss])
    se = np.array([(np.log(s[key_hi]) - np.log(s[key_lo])) / (2 * 1.645) for s in ss])
    w = 1 / se ** 2
    pooled = float(np.sum(w * lt) / np.sum(w))
    Q = float(np.sum(w * (lt - pooled) ** 2))
    q_df = len(ss) - 1
    print(f"ftir {label}{' +offset' if offset else ''}: shared {T:.3f} [{blo:.3f}, {bhi:.3f}] LR {lr:.2f} df {S - 1} p {stats.chi2.sf(lr, S - 1):.3g} "
          f"Q {Q:.1f} on {q_df}; AIC " + ", ".join(f"{x['key']} {x['delta_aic']}" for x in aic), flush=True)
    return {"label": label, "offset": offset, "sites": list(codes), "filters": int(n),
            "shared": {"tau_inf": r(T, 3), "lo": r(blo, 3), "hi": r(bhi, 3), "profile_lo": r(np.exp(lo), 3) if lo is not None else None,
                       "profile_hi": r(np.exp(hi), 3) if hi is not None else None},
            "lr": {"stat": r(lr, 2), "df": S - 1, "p": float(f"{stats.chi2.sf(lr, S - 1):.3g}")}, "aic": aic,
            "heterogeneity": {"sites": len(ss), "pooled": r(np.exp(pooled), 3), "Q": r(Q, 2), "df": q_df, "p": float(f"{stats.chi2.sf(Q, q_df):.3g}"),
                              "I2": r(max(0.0, (Q - q_df) / Q), 3) if Q > 0 else 0.0}}


def ftir_part(ref: dict, names: dict) -> dict:
    f = ftir_frame(ref)
    sites = []
    for code, g in f.groupby("code"):
        L, t = g["L"].to_numpy(), g["tau"].to_numpy()
        fit = boot_fit(L, t, n_boot=500)
        cov = coverage(t)
        models = site_models(L, t)
        informative = bool(cov["p90"] >= TAU_INFORMATIVE and fit["hi"] is not None and fit["tau_inf"] is not None)
        off = boot_offset(L, t) if informative else {"lo": None, "hi": None, "share_no_ceiling": None}
        sites.append({"code": code, "name": names.get(code, code), **fit, "coverage": cov, "informative": informative, "models": models,
                      "off_tau_inf": models["ceiling_offset"]["tau_inf"], "off_c": models["ceiling_offset"]["c"], "off_lo": off["lo"], "off_hi": off["hi"],
                      "volume_cv": r(g["V"].std() / g["V"].mean(), 3), "share_tau_var_from_volume": r(np.var(np.log(g["V"])) / np.var(np.log(t)), 4),
                      "factor_p90": r(1 / (1 - cov["p90"] / fit["tau_inf"]), 2) if fit["tau_inf"] is not None and fit["tau_inf"] > cov["p90"] else None,
                      "factor_p90_published": r(1 / (1 - cov["p90"] / TINF), 2)})
        print(f"ftir {code}: n {cov['n']} p90 {cov['p90']} tau_inf {fit['tau_inf']} [{fit['lo']}, {fit['hi']}] offset {models['ceiling_offset']['tau_inf']} "
              f"[{off['lo']}, {off['hi']}] c {models['ceiling_offset']['c']} bend {'yes' if models['bend_identified'] else 'no'} {'informative' if informative else ''}", flush=True)
    sites.sort(key=lambda s: -(s["coverage"]["p50"] or 0))
    for s in sites:
        for m in s["models"].values():
            if isinstance(m, dict):
                m["loglik"] = r(m["loglik"], 3)
    informative = [s["code"] for s in sites if s["informative"]]
    comparisons = [compare(f, sites, informative, "informative sites", False), compare(f, sites, informative, "informative sites", True)]
    return {"min_n": MIN_N, "tau_informative": TAU_INFORMATIVE, "sites": sites, "comparisons": comparisons,
            "points": {c: {"id": g["id"].tolist(), "L": [r(v, 3) for v in g["L"]], "tau": [r(v, 4) for v in g["tau"]]} for c, g in f.groupby("code") if c in informative}}


# ----------------------------------------------------------------------------- SPARTAN-internal estimates
def spartan_estimates(curve: dict, aeth: list[dict], ftir: dict, frames: dict, eiv_addis: dict) -> list[dict]:
    out = []

    def add(key, label, against, T, lo, hi, n, n_what, doc, how, bias, extra=None):
        out.append({"key": key, "label": label, "basis": "SPARTAN", "against": against, "tau_inf": r(T, 3), "lo": r(lo, 3), "hi": r(hi, 3), "n": n,
                    "n_what": n_what, "doc": doc, "how": how, "bias": bias, **(extra or {}),
                    **(consequences(frames, hyper_factor(T)) if T is not None and np.isfinite(T) else {})})

    for s in aeth:
        if not s["informative"]:
            continue
        for f in s["fits"]:
            if f["key"] not in ("ir_tape", "red_tape", "ir_instrument") or (s["code"] != "ETAD" and f["key"] == "ir_tape"):
                continue
            if s["code"] == "ETAD" and f["key"] == "ir_instrument":
                continue
            place = s["label"].split(" (")[0]
            add(f"aeth_{s['code']}_{f['key']}", f"{place} HIPS vs aethalometer, {f['label'].split(',')[0]}", f"aethalometer {f['channel']} loading ({f['label']})",
                f["tau_inf"], f["lo"], f["hi"], s["coverage"]["n"], "filters",
                "1.90 [1.79, 1.99] (168 filters with FTIR)" if f["key"] == "ir_tape" and s["code"] == "ETAD" else "new",
                "1,000 filter resamples", "errors in x bias it low (a lower bound); a dark filter is a dirty day",
                extra={"eiv_corrected": s["eiv"]["tau_inf_corrected"] if f["key"] == s["primary"] else None})
        if s["code"] == "ETAD":
            e = s["eiv"]
            add("aeth_ETAD_eiv", "Addis HIPS vs aethalometer, after errors in x (upper bracket)", "aethalometer IR loading, all scatter beyond HIPS's 4 % put on x",
                e["tau_inf_corrected"], None, None, s["coverage"]["n"], "filters", "new",
                f"simulated: x error {e['sigma_x']} (log), true ceiling whose fits land on {s['fits'][0]['tau_inf']}", "the most errors in x can move it")
            o = s["offset"]
            add("aeth_ETAD_offset", "Addis HIPS vs aethalometer, with a constant offset", "aethalometer IR loading, tau = c + aL/(1 + aL/τ∞)",
                o["tau_inf"], o["lo"], o["hi"], s["coverage"]["n"], "filters", "new", f"500 filter resamples; offset c {o['c']}",
                "an offset (absorption HIPS sees that the aethalometer does not) takes part of the bend")
    regs = [g for g in curve["delhi"]["regressions"] if g["spec"] == "month" and g["kind"] == "test" and g["ratio"] != "HIPS Fabs ÷ sulfate"]
    for g in regs:
        T = -g["tau_median"] / g["b_V"]
        bl, bh = g["b_V"] - 1.645 * g["se_V"], g["b_V"] + 1.645 * g["se_V"]
        lo = -g["tau_median"] / bl
        hi = -g["tau_median"] / bh if bh < 0 else None
        ref = "PM2.5 mass" if "PM2.5" in g["ratio"] else "FTIR EC"
        add(f"delhi_runlength_{'pm' if ref.startswith('PM') else 'ec'}", f"Delhi run lengths, HIPS ÷ {ref}", f"same-month filters of 24, 12 and 6 h ({ref} as the yardstick)",
            T, lo, hi, g["n"], "filters", "1.2 to 1.9", "τ∞ = −median τ ÷ b_V (b_V from spartan_curve.json, month effects, SE clustered by month)",
            "PM2.5 if light filters weigh heavy (biases high); FTIR EC if FTIR reads high on heavy filters (biases low): the placebo says one of the two",
            extra={"b_V": g["b_V"], "se_V": g["se_V"], "tau_median": g["tau_median"]})
    addis = next(s for s in ftir["sites"] if s["code"] == "ETAD")
    add("ftir_ETAD", "Addis HIPS vs FTIR EC", "FTIR EC × volume", addis["tau_inf"], addis["lo"], addis["hi"], addis["coverage"]["n"], "filters", "1.57 [1.39, 1.75] (189)",
        "500 filter resamples", "circular for the Addis MAC (FTIR on both sides); errors in x bias it low",
        extra={"eiv_corrected": eiv_addis.get("tau_inf_corrected")})
    for c in ftir["comparisons"]:
        tag = ", with an offset per site" if c["offset"] else ""
        add(f"ftir_shared{'_offset' if c['offset'] else ''}", f"Shared ceiling, FTIR EC at {len(c['sites'])} informative sites{tag}", f"FTIR EC × volume, a per site{tag}",
            c["shared"]["tau_inf"], c["shared"]["lo"], c["shared"]["hi"], c["filters"], "filters", "new", "within-site resamples",
            "errors in x bias it low; FTIR EC may itself read high on heavy filters (Delhi placebo); composition rides along")
    return out


# ----------------------------------------------------------------------------- assemble
def load() -> dict:
    j = lambda p: json.loads((D / p).read_text())  # noqa: E731
    return {"linearise": j("hips_linearise/linearise.json"), "periods": j("hips_linearise/improve_periods.json"), "checks": j("hips_linearise/ceiling_checks.json"),
            "density": j("hips_linearise/improve_density.json"), "warren": j("hips_linearise/warren.json"), "csn": j("hips_linearise/csn.json"),
            "curve": j("experimental/spartan_curve.json"), "aeth": j("experimental/aeth_loading_k.json"),
            "ref": {row["id"]: row for row in j("spartan_reference.json")["rows"]}, "windows": j("weather/filters.json")["windows"],
            "names": {s["code"]: s["site"] for s in json.loads((ROOT / "gallery/app/src/lib/hipsSites.json").read_text())["sites"]}}


def disagreement(est: list[dict]) -> dict:
    """IMPROVE Nov-Jun against each SPARTAN-internal estimate on the bend scale 1/tau_inf (the scale the intervals are symmetric on)"""
    def se(e):
        if e["lo"] is None or e["hi"] is None:
            return None
        return (1 / e["lo"] - 1 / e["hi"]) / (2 * 1.645)
    nj = next(e for e in est if e["key"] == "improve_rest")
    rows = []
    for e in est:
        if e["basis"] != "SPARTAN" or e["tau_inf"] is None:
            continue
        s1, s2 = se(nj), se(e)
        if s1 is None or s2 is None:
            continue
        d = 1 / e["tau_inf"] - 1 / nj["tau_inf"]
        z = d / np.hypot(s1, s2)
        rows.append({"key": e["key"], "label": e["label"], "tau_inf": e["tau_inf"], "bend_difference": r(d, 3), "z": r(z, 2), "p": r(2 * stats.norm.sf(abs(z)), 5)})
        if e.get("eiv_corrected"):
            d2 = 1 / e["eiv_corrected"] - 1 / nj["tau_inf"]
            rows[-1]["z_eiv_corrected"] = r(d2 / np.hypot(s1, s2), 2)
    return {"against": nj["key"], "rows": rows}


def site_ceilings(aeth: list[dict], ftir: dict) -> dict:
    """{site: {tau_inf, lo, hi, n, basis}} for every site with an informative estimate: the aethalometer where there is one, else FTIR EC"""
    out = {}
    for s in aeth:
        if s["informative"]:
            f = next(x for x in s["fits"] if x["key"] == s["primary"])
            out[s["code"]] = {"tau_inf": f["tau_inf"], "lo": f["lo"], "hi": f["hi"], "n": s["coverage"]["n"],
                              "basis": f"aethalometer ({f['label']}); a lower bound (errors in x)", "bend_identified": s["models"]["bend_identified"],
                              "eiv_corrected": s["eiv"]["tau_inf_corrected"], "with_offset": {k: s["offset"][k] for k in ("tau_inf", "lo", "hi", "c")}}
    for s in ftir["sites"]:
        if not s["informative"]:
            continue
        e = {"tau_inf": s["tau_inf"], "lo": s["lo"], "hi": s["hi"], "n": s["coverage"]["n"], "basis": "FTIR EC x volume, a per site",
             "bend_identified": s["models"]["bend_identified"], "with_offset": {"tau_inf": s["off_tau_inf"], "lo": s["off_lo"], "hi": s["off_hi"], "c": s["off_c"]}}
        if s["code"] in out:
            out[s["code"]]["ftir"] = e
        else:
            out[s["code"]] = e
    return out


def verdict_part(est: list[dict], aeth: list[dict], ftir: dict, mac: dict) -> dict:
    E = {e["key"]: e for e in est}
    dis = {d["key"]: d for d in disagreement(est)["rows"]}
    inf = [s for s in ftir["sites"] if s["informative"]]
    lo, hi = E["aeth_ETAD_ir_tape"]["tau_inf"], max(E["aeth_ETAD_eiv"]["tau_inf"], E["aeth_ETAD_offset"]["tau_inf"])
    grid = np.array(mac["tau_inf"])
    at = lambda T, site="addis", k="mac": float(np.interp(T, grid, np.array(mac[site][k], float)))  # noqa: E731
    c0, c1 = ftir["comparisons"]
    return {
        "recommended": {"basis": "SPARTAN: Addis HIPS against its self-calibrated aethalometer (tape-step k, no FTIR), checked by Delhi run lengths",
                        "lo": lo, "hi": hi, "addis_mac_lo": r(at(hi), 1), "addis_mac_hi": r(at(lo), 1), "addis_intercept_lo": r(at(hi, k="intercept"), 2),
                        "addis_intercept_hi": r(at(lo, k="intercept"), 2), "delhi_mac_lo": r(at(hi, "delhi"), 1), "delhi_mac_hi": r(at(lo, "delhi"), 1),
                        "published_vs_hi": r(TINF - hi, 3)},
        "disagreement": {k: dis[k]["z"] for k in ("aeth_ETAD_ir_tape", "aeth_ETAD_offset", "aeth_INDH_ir_instrument", "delhi_runlength_pm", "delhi_runlength_ec") if k in dis}
                        | {"aeth_ETAD_eiv": dis["aeth_ETAD_ir_tape"].get("z_eiv_corrected")},
        "aeth_informative": [s["code"] for s in aeth if s["informative"]], "aeth_uninformative": [s["code"] for s in aeth if not s["informative"]],
        "ftir_informative": [s["code"] for s in inf], "ftir_bend_not_identified": [s["code"] for s in inf if not s["models"]["bend_identified"]],
        "ftir_below_1": [s["code"] for s in inf if s["tau_inf"] < 1], "ftir_range": [min(s["tau_inf"] for s in inf), max(s["tau_inf"] for s in inf)],
        "ftir_lr_p": c0["lr"]["p"], "ftir_lr_p_offset": c1["lr"]["p"], "one_ceiling": True,
    }


def build() -> dict:
    ex = load()
    frames = spartan_frames(ex["linearise"], ex["ref"])
    tau_addis = float(np.median(frames["addis"]["tau"]))
    aeth = aeth_part(ex["aeth"], ex["ref"], ex["windows"])
    ftir = ftir_part(ex["ref"], ex["names"])
    fa = ftir_frame(ex["ref"])
    ga = fa[fa.code == "ETAD"]
    s = next(x for x in ftir["sites"] if x["code"] == "ETAD")
    eiv_addis = eiv_bracket(ga["L"].to_numpy(), ga["tau"].to_numpy(), s["a"], s["tau_inf"], s["rms_log"])
    s["eiv"] = eiv_addis
    est = improve_estimates(ex, frames, tau_addis) + spartan_estimates(ex["curve"], aeth, ftir, frames, eiv_addis)
    mac = mac_grid(frames)
    verdict = verdict_part(est, aeth, ftir, mac)
    return {"schema_version": 1, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": "gallery/data/export_hips_ceiling_evidence.py",
            "settings": {"tau_inf_published": TINF, "a_per_ug": ex["linearise"]["a_per_ug"], "lambda": LAM, "mac": MAC, "area_divisor": AREA_DIV,
                         "hips_error": HIPS_ERR, "tau_informative": TAU_INFORMATIVE, "min_n": MIN_N, "n_boot": N_BOOT, "n_boot_shared": N_BOOT_SHARED, "seed": SEED,
                         "addis_median_tau": r(tau_addis, 3), "addis_filters": int(len(frames["addis"])), "delhi_filters": int(len(frames["delhi"]))},
            "estimates": est, "disagreement": disagreement(est), "mac": mac, "aeth": aeth, "ftir": ftir, "site_ceilings": site_ceilings(aeth, ftir), "verdict": verdict}


def main() -> dict:
    payload = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")
    return payload


if __name__ == "__main__":
    main()
