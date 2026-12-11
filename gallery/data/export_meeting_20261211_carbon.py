"""Rebuild the seasonal carbon investigation from existing gallery exports.

The default path reads public inputs only. --spectral writes a separate
Research-only diagnostic for the unnamed Python PMF fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parents[1] / "research/ftir_hips_chem"
DATA = HERE.parent / "app/public/data"
sys.path[:0] = [str(HERE), str(AREA / "scripts"), str(AREA / "workflows")]

import hips_loading as hl  # noqa: E402
import run_hips_network_20261111 as network  # noqa: E402
import seasonal_carbon as sc  # noqa: E402
from meeting_bundle import columns, write_bundle  # noqa: E402

ID = "seasonal-carbon-20261211"
BASE_MODES = [sc.POOLED, sc.CALENDAR, sc.MONTH]
MODES = [*BASE_MODES, sc.ADJUSTED, sc.MONTH_MET]


def read(path):
    return json.loads((DATA / (path + ".json")).read_text())


def cohorts():
    full = network.load(network.ceiling())
    optical = read("hips_linearise/linearise")
    names = {"central": "central", "lo": "low", "hi": "high", "era": "2015–25"}
    ceilings = {
        f"{r['tau_inf']:.2f} · {names[r['key']]}": r["tau_inf"] for r in optical["ceilings"]
    }
    site, paired, historical, labels = sc.make_cohorts(
        full,
        read("spartan_reference"),
        optical,
        read("weather/filters/ETAD"),
        read("weather/index")["fields"],
        read("pmf"),
    )
    return full, ceilings, site, paired, historical, labels


def correlations(frame, variables, modes):
    all_rows = sc.links(frame, variables, sc.TARGETS, modes, sensitivity=True)
    # Per-season correlations use their own ranks and no adjustment.
    parts = [
        sc.links(frame.loc[frame.Season.eq(s)], variables, sc.TARGETS, [sc.POOLED]).assign(mode=s)
        for s in sc.SEASONS
    ]
    matrix = pd.concat([all_rows, *parts], ignore_index=True)
    matrix["row"] = matrix.variable + " · " + matrix.n.astype(str)
    return matrix, all_rows.loc[all_rows.outcome.isin(sc.TARGETS[:2])].copy()


def station_check(pairs):
    metrics = sc.MET[1:]
    cols = [v + " station" for v in metrics]
    subset = pairs.dropna(subset=cols)
    out = []
    for source, predictors in [("Bole station", cols), ("ERA5", metrics)]:
        x = sc.links(subset, predictors, sc.TARGETS[:2], [sc.CALENDAR])
        x["source"] = source
        x["variable"] = x.variable.str.removesuffix(" station")
        x["row"] = x.variable + " · " + source
        out.append(x)
    return pd.concat(out).sort_values(["variable", "source"])


def overview(frame):
    output = []
    for season in sc.SEASONS:
        b = frame.loc[frame.Season.eq(season)]
        x = {col: b[col].median() for col in [*sc.TARGETS, *sc.MET]}
        x.update(Season=season, n=len(b))
        # A mixing-depth sensitivity only. Multiplying both masses by h cancels in a fraction.
        for c in ["EC", "OC", "PM₂.₅"]:
            x[c + "_column"] = (b[c] * b["Mixing height"]).median()
        output.append(x)
    return pd.DataFrame(output)


def coverage(site, paired, legacy, optical):
    cut = {r["population"]: r["max_stratum_tau"] for r in optical["improve_ceilings"]}
    limits = {"All sites": cut["all sites"], "Any subset": max(cut.values())}
    rows = []
    for season in sc.SEASONS:
        x = site.loc[site.Season.eq(season)]
        for source, limit in limits.items():
            count = (x.tau > limit).sum()
            rows.append(
                dict(
                    Season=season,
                    n=len(x),
                    depth=x.tau.median(),
                    source=source,
                    limit=limit,
                    beyond=count,
                    rate=count / len(x),
                    label=f"{season} · {count}/{len(x)}",
                    matched=paired.Season.eq(season).sum(),
                    archive=legacy.Season.eq(season).sum(),
                )
            )
    return pd.DataFrame(rows)


def network_ranks(full, ceilings):
    # Same finite filters in every column, including the lower, recent-era ceiling.
    b = full.loc[full.tau.lt(min(ceilings.values()))].copy()
    out = []
    for label, top in [("Reported", None), *ceilings.items()]:
        b["level"] = b.fabs if top is None else b.fabs * hl.factor(b.tau, top)
        stats = b.groupby("code").agg(
            site=("site", "first"), n=("id", "size"), level=("level", "median")
        )
        stats["scenario"] = label
        stats["lost"] = full.groupby("code").size() - stats.n
        stats["rank"] = stats.level.rank(ascending=False, method="min")
        stats["label"] = stats.site.str.split(",").str[0] + " · " + stats.n.astype(str)
        out.append(stats.sort_values("rank").reset_index())
    return pd.concat(out, ignore_index=True)


def calibration():
    tables = read("meetings/vibes-settings-20261116")["tables"]
    errors = pd.DataFrame(tables["domain"])
    errors["components"] = errors.k.str.removeprefix("k ").astype(int)
    medians = pd.DataFrame(tables["domain_addis"]).rename(columns={"k": "components"})
    matched = errors.merge(
        medians, on=["training", "components"], validate="1:1", suffixes=("", "_crosscheck")
    )
    if len(matched) != len(errors) or not np.allclose(
        matched.addis_slope, matched.addis_slope_crosscheck
    ):
        raise ValueError("calibration runs do not reconcile")
    cols = [
        "training",
        "components",
        "heldout_rmse_below25",
        "heldout_rmse_below150",
        "addis_median_ec",
        "addis_n",
        "repeat_gap",
        "blank_median",
        "train_spectra",
    ]
    sites = pd.DataFrame(tables["domain_sites"])
    ref = sites.loc[sites.training.eq("All QC-passed")].set_index("site").median_ec
    sites["shift"] = sites.median_ec / sites.site.map(ref) - 1
    sites["spread"] = sites.spread_pct / 100
    return matched[cols], sites.sort_values(["site", "training"])


def public_tables():
    full, ceilings, site, pairs, old, names = cohorts()
    change = sc.seasonal_change(pairs, ceilings)
    volume = sc.replay(site, ceilings)
    volume["label"] = volume.Season + " · " + volume.pass_n.astype(str) + "/" + volume.n.astype(str)
    cycles = (
        pairs.groupby(["cycle", "Season"])
        .agg(
            n=("id", "size"),
            ec=("EC share", "median"),
            oc=("OC share", "median"),
            tc=("TC share", "median"),
            months=("ym", "nunique"),
        )
        .reset_index()
    )
    cycles["period"] = cycles.cycle.map(lambda y: f"Oct {y - 1} – Sep {y}")
    met, met_stability = correlations(pairs, sc.MET, BASE_MODES)
    pmf, pmf_stability = correlations(old, names, MODES)
    mix = sc.links(old, names, sc.MET, BASE_MODES)
    # Separate medians need not sum to one. Keep the five relative shares separate.
    profile = old.melt(id_vars=["Season"], value_vars=names, var_name="factor", value_name="share")
    profile = (
        profile.groupby(["factor", "Season"], sort=False)
        .share.agg(["size", "median"])
        .reset_index()
    )
    profile["group"] = profile.Season + " · " + profile["size"].astype(str)
    cal, sites = calibration()
    points = pairs[["id", "date", "Season", "lot", *sc.TARGETS, *sc.MET]].copy()
    points["date"] = points.date.dt.date.astype(str)
    points["EC %"] = 100 * points["EC share"]
    points["OC %"] = 100 * points["OC share"]
    points["TC %"] = 100 * points["TC share"]
    source_points = points.merge(old[["id", *names]], on="id", validate="1:1")
    source_points[names] = source_points[names] * 100
    sensitivity = pd.concat([met_stability.assign(group="ERA5"), pmf_stability.assign(group="PMF")])
    sensitivity["label"] = sensitivity.variable + " · " + sensitivity.outcome
    # Keep only available combinations when cycling through the sensitivity menu.
    sensitivity["check"] = sensitivity.group + " · " + sensitivity["mode"]
    return dict(
        change=change,
        volume=volume,
        overview=overview(pairs),
        points=points,
        source_points=source_points,
        reach=coverage(site, pairs, old, read("hips_linearise/linearise")),
        ranks=network_ranks(full, ceilings),
        cycles=cycles,
        seasonal_weather=sc.by_season(pairs),
        weather=met,
        pmf=pmf,
        pmf_weather=mix,
        station=station_check(pairs),
        profile=profile,
        stability=sensitivity,
        calibration=cal,
        sites=sites,
    )


def private_tables():
    _, _, _, pairs, old, _ = cohorts()
    joined, factors = sc.spectral_overlap(pairs, read("research/python_pmf/python_pmf"))
    # Amplitudes from ONE full fit. Partition by membership, never align across independently fitted models.
    inside = joined.id.isin(old.id)
    parts = []
    for name, f in [
        ("All matched", joined),
        ("Historical overlap", joined[inside]),
        ("Additional filters", joined[~inside]),
    ]:
        links = sc.links(f, factors, sc.TARGETS, MODES, sensitivity=True)
        links["cohort"] = name
        links["label"] = links.variable + " · " + str(len(f))
        parts.append(links)
    return pd.concat(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spectral", action="store_true", help="Only rebuild the private Python PMF comparison"
    )
    if parser.parse_args().spectral:
        path = DATA / "research/python_pmf/seasonal_carbon.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                dict(schema_version=1, links=columns(private_tables())),
                allow_nan=False,
                separators=(",", ":"),
            )
        )
        print(f"Wrote {path.relative_to(DATA)}")
        return
    tables = public_tables()
    info = tables["overview"].set_index("Season")
    counts = info.n.astype(int)
    change = info.loc["Kiremt"] / info.loc["Bega"] - 1
    volume = tables["volume"]
    central = volume[volume.ceiling.str.contains("central") & volume.Season.eq("All")].set_index(
        "volume"
    )
    monthly = tables["seasonal_weather"].query(
        "calendar == 'February in Belg' and variable == 'Humidity' and mode == @sc.MONTH"
    )
    humid = monthly.pivot(index="season", columns="outcome", values="rho")
    charcoal = (
        tables["pmf"]
        .query("variable == 'Charcoal'")
        .pivot(index="mode", columns="outcome", values="rho")
    )
    text = {
        "intro": f"**{counts.sum()} paired Addis filters.** Bega covers October–January, Belg February–May and Kiremt June–September. "
        "Each comparison uses measurements on the same physical filters. The samples are unevenly distributed across years. "
        "EC and OC come from FTIR. No paired Addis thermal EC reference is available.",
        "carbon": f"From Bega to Kiremt the median EC share changes by **{change['EC share']:+.1%}** and OC by **{change['OC share']:+.1%}**. "
        f"Median OC/EC moves from {info.loc['Bega', 'OC / EC']:.2f} to {info.loc['Kiremt', 'OC / EC']:.2f}. "
        "Restrict the comparison to one lot or one year to see how much of that result depends on the sample.",
        "weather": f"Humidity and carbon fractions track each other most closely in **Belg**, even within the same month and year "
        f"(EC {humid.loc['Belg', 'EC share']:.2f}, OC {humid.loc['Belg', 'OC share']:.2f}). "
        f"In Bega those correlations are {humid.loc['Bega', 'EC share']:.2f} and {humid.loc['Bega', 'OC share']:.2f}. "
        "Several weather variables move together. The correlations cannot isolate their individual effects.",
        "pmf": f"On the 2023 filters, the **charcoal** share correlates with EC and OC shares at "
        f"{charcoal.loc[sc.POOLED, 'EC share']:.2f} and {charcoal.loc[sc.POOLED, 'OC share']:.2f}. "
        f"Controlling for month, year and weather reduces these to {charcoal.loc[sc.MONTH_MET, 'EC share']:.2f} and {charcoal.loc[sc.MONTH_MET, 'OC share']:.2f}. "
        "The residual association is a clue to investigate. The PMF and carbon measurements share FTIR information.",
        "volume": f"With the central response curve, {central.loc['3.6 m³', 'pass_n']:.0f} of {central.iloc[0].n:.0f} filters meet the screen at 3.6 m³ "
        f"and {central.loc['1.8 m³', 'pass_n']:.0f} at 1.8 m³. Each replay assumes identical air and a different sampled volume. "
        "A simultaneous comparison at several volumes would test that assumption.",
    }
    write_bundle(
        ID,
        generated_from="SPARTAN filters, historical PMF, ERA5 and Bole windows, IMPROVE HIPS response and Nov 16 calibration runs",
        colors=sc.SEASONS,
        tables=tables,
        text=text,
        digits={"points": 5, "source_points": 5},
    )


if __name__ == "__main__":
    main()
