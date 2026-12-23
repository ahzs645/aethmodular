"""Filter-level Addis carbon diagnostics. No new calibration or PMF fit.

The saved optical/network screening, PMF and weather exports have different
denominators. Match physical filters before computing any ratio or association.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import resolve_seasons, season_for_month
from data_matching import base_filter_id
import hips_loading as hl

SEASONS = {s.split()[0]: v["color"] for s, v in resolve_seasons("belg_feb").items()}
WEATHER = {
    "Boundary-layer height (ERA5)": "Mixing height",
    "Precipitation (ERA5)": "Rain",
    "Relative humidity (ERA5)": "Humidity",
    "Wind speed (ERA5)": "Wind",
    "Temperature (ERA5)": "Temperature",
}
MET = list(WEATHER.values())
TARGETS = ["EC share", "OC share", "TC share", "OC / EC", "EC", "OC", "PM₂.₅"]
CALENDAR = "Within season and year"
ADJUSTED = "Plus weather"
POOLED = "Pooled"
MONTH = "Within month and year"
MONTH_MET = "Month and year plus weather"


def join_dates(left, right, how="inner"):
    """One-to-one by base ID, asserting dates rather than losing mismatches in a compound join."""
    left = left.copy()
    left["id"] = left["id"].map(base_filter_id)
    right = right.copy()
    right["id"] = right["id"].map(base_filter_id)
    right["date"] = pd.to_datetime(right["date"], errors="raise")
    if right[["id", "date"]].isna().any().any() or left[["id", "date"]].isna().any().any():
        raise ValueError("missing filter identity or date")
    out = left.merge(right, on="id", how=how, validate="one_to_one", suffixes=("", "_check"))
    if (out.date_check.notna() & out.date.ne(out.date_check)).any():
        raise ValueError("sampling dates disagree for a matched filter")
    return out.drop(columns="date_check")


def make_cohorts(network, reference, optical, weather, fields, archive):
    """Network has already applied central exclusions and positive HIPS and volume checks."""
    site = network.loc[network.code.eq("ETAD")].copy()
    site["Season"] = [season_for_month(m, "belg_feb").split()[0] for m in site.date.dt.month]
    # October–January is a single Bega. Use the year that ends the season.
    site["cycle"] = site.date.dt.year + (site.date.dt.month >= 10).astype(int)
    site["period"] = site.cycle.astype(str) + " " + site.Season
    site["ym"] = site.date.dt.strftime("%Y-%m")
    chemistry = pd.DataFrame(reference["rows"])[["id", "date", "OC (FTIR)", "HIPS Fabs"]]
    site = join_dates(site, chemistry.rename(columns={"OC (FTIR)": "OC"}), "left")
    site = site.merge(
        pd.DataFrame(optical["filters"])[["id", "lot"]], on="id", how="left", validate="1:1"
    )
    site = site.rename(columns={"pm25": "PM₂.₅", "ftir_ec": "EC"})
    valid = (site["PM₂.₅"] > 0) & (site.EC > 0) & site.OC.notna()
    pairs = site.loc[valid].copy()
    for carbon in ("EC", "OC"):
        pairs[carbon + " share"] = pairs[carbon] / pairs["PM₂.₅"]
    pairs["TC share"] = (pairs.EC + pairs.OC) / pairs["PM₂.₅"]
    pairs["OC / EC"] = pairs.OC / pairs.EC
    pairs["Reported HIPS"] = pairs.fabs / pairs["PM₂.₅"]
    met = pd.DataFrame.from_dict(weather["rows"], orient="index", columns=fields)
    met["date"] = [weather["windows"][key][0][:10] for key in met.index]
    station = {
        k.replace("(ERA5)", "(station)"): v + " station"
        for k, v in WEATHER.items()
        if v != "Mixing height"
    }
    met = met.rename(columns={**WEATHER, **station}).rename_axis("id").reset_index()
    pairs = join_dates(pairs, met[["id", "date", *MET, *station.values()]], "left")
    if pairs[MET].isna().any().any():
        raise ValueError("incomplete ERA5 sampling windows; review common cohort before scoring")
    # `fraction` in pmf.json is each source's K_F over the filter's K_F total: shares of organic matter.
    labels = [s["label"] for s in archive["sources"]]
    legacy = pd.DataFrame(
        [dict(id=r["filter_id"], date=r["date"], **r["fraction"]) for r in archive["rows"]]
    )
    if (
        legacy[labels].isna().any().any()
        or (legacy[labels] < 0).any().any()
        or not np.allclose(legacy[labels].sum(axis=1), 1, atol=3e-6)
    ):
        raise ValueError("expected PMF source shares that sum to 1")
    return site, pairs, join_dates(pairs, legacy), labels


def spectral_overlap(pairs, pmf):
    """Unlabelled amplitudes of the full robust fit, deliberately separate from the historical labels."""
    case = pmf["contributions"]["etad246_huber"]
    coords = {f"Factor {i}": values for i, values in enumerate(case["g"], 1)}
    rows = pd.DataFrame(dict(id=case["id"], date=case["date"], **coords))
    if len(coords) != 5 or not np.isfinite(rows[list(coords)]).all().all():
        raise ValueError("unexpected robust factor matrix")
    return join_dates(pairs, rows), list(coords)


def rank_matrix(frame, xs, ys, mode):
    """Partial Spearman correlations by linear residualization of midranks on the same rows."""
    cols = [*xs, *ys]
    if frame[cols].isna().any().any():
        raise ValueError("select the complete comparison population first")
    ranks = frame[cols].rank().to_numpy(dtype=float)
    if mode == POOLED:
        controls = np.ones((len(frame), 1))
    else:
        group = frame.ym if mode in (MONTH, MONTH_MET) else frame.period
        controls = pd.get_dummies(group, dtype=float).to_numpy()
        if mode in (ADJUSTED, MONTH_MET):
            controls = np.column_stack((controls, frame[MET].rank().to_numpy()))
        elif mode not in (CALENDAR, MONTH):
            raise ValueError(mode)
    residuals = ranks - controls @ np.linalg.lstsq(controls, ranks, rcond=None)[0]
    norms = np.linalg.norm(residuals, axis=0)
    unit = residuals / np.where(norms > 1e-8, norms, np.nan)
    return unit[:, : len(xs)].T @ unit[:, len(xs) :]


def links(frame, xs, ys, modes, *, sensitivity=False):
    """Omit one whole calendar month at a time, reranking/refitting inside each replicate."""
    rows = []
    for mode in modes:
        matrix = rank_matrix(frame, xs, ys, mode)
        if sensitivity:
            reps = np.stack(
                [rank_matrix(frame.loc[frame.ym.ne(m)], xs, ys, mode) for m in frame.ym.unique()]
            )
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                row = dict(variable=x, outcome=y, mode=mode, rho=matrix[i, j], n=len(frame))
                if sensitivity:
                    row.update(lo=reps[:, i, j].min(), hi=reps[:, i, j].max(), months=len(reps))
                rows.append(row)
    return pd.DataFrame(rows)


def by_season(pairs):
    """Compare weather effects inside each season, under both registered calendars."""
    rows = []
    for calendar, label in [
        ("belg_feb", "February in Belg"),
        ("dry_feb", "February in dry season"),
    ]:
        f = pairs.copy()
        f["Season"] = [season_for_month(m, calendar).split()[0] for m in f.date.dt.month]
        f["period"] = f.cycle.astype(str) + " " + f.Season
        for key in resolve_seasons(calendar):
            season = key.split()[0]
            subset = f.loc[f.Season.eq(season)]
            part = links(subset, MET, TARGETS, [POOLED, CALENDAR, MONTH])
            part["calendar"] = label
            part["season"] = season
            part["group"] = f"{season} · {len(subset)}"
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def seasonal_change(pairs, ceilings):
    groups = {
        "All matched": pairs,
        "Lot 251": pairs.loc[pairs.lot.eq("251")],
        "2023 and 2024": pairs.loc[pairs.date.dt.year.isin([2023, 2024])],
        "2023 only": pairs.loc[pairs.date.dt.year.eq(2023)],
        "2024 only": pairs.loc[pairs.date.dt.year.eq(2024)],
        "Oct 2023 – Sep 2024": pairs.loc[pairs.cycle.eq(2024)],
        "Direct HIPS": pairs.loc[pairs["HIPS Fabs"].notna()],
        "Depth ≤ 1.179": pairs.loc[pairs.tau.le(hl.IMPROVE_CEILING.reach)],
    }
    rows = []
    for cohort, subset in groups.items():
        for label, top in ceilings.items():
            b = subset.copy()
            b["Adjusted HIPS"] = b["Reported HIPS"] * hl.factor(b.tau, top)
            if not np.isfinite(b["Adjusted HIPS"]).all():
                raise ValueError("Addis optical depth at or above chosen ceiling")
            for metric in ["EC share", "OC share", "Reported HIPS", "Adjusted HIPS"]:
                stats = b.groupby("Season")[metric].agg(["median", "size"])
                for season in ["Belg", "Kiremt"]:
                    ref, val = stats.loc["Bega"], stats.loc[season]
                    rows.append(
                        dict(
                            cohort=cohort,
                            ceiling=label,
                            measure=metric,
                            Season=season,
                            change=val["median"] / ref["median"] - 1,
                            ref=ref["median"],
                            median=val["median"],
                            n=val["size"],
                            bega_n=ref["size"],
                            label=f"{metric} · {season}",
                        )
                    )
    return pd.DataFrame(rows)


def replay(site, ceilings):
    out = []
    for label, top in ceilings.items():
        for volume in [None, 3.6, 1.8]:
            tau = site.tau if volume is None else hl.at_volume(site.tau, site.volume, volume, top)
            loss = hl.under_read(tau, top)
            for season in [*SEASONS, "All"]:
                s = loss if season == "All" else loss[site.Season.eq(season)]
                count = (s <= hl.USE_UP_TO).sum()
                out.append(
                    dict(
                        ceiling=label,
                        Season=season,
                        volume="As sampled" if volume is None else f"{volume} m³",
                        pass_n=count,
                        n=len(s),
                        rate=count / len(s),
                        median=np.median(s),
                    )
                )
    return pd.DataFrame(out)
