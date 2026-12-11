"""Out-of-month HIPS comparisons and rank checks on fixed, already screened gallery cohorts."""

from __future__ import annotations

import numpy as np
import pandas as pd

import hips_loading as hl
import reference_closure as rc
import seasonal_carbon as sc

# The central IMPROVE fit and two previously proposed SPARTAN scenarios.
CENTRAL = hl.IMPROVE_CEILING.central
TOPS = {"1.90": 1.90, "2.26": CENTRAL, "2.60": 2.60}
LINEAR = "Uncorrected"
SITE_NAMES = {"ETAD": "Addis", "INDH": "Delhi", "CHTS": "Beijing", "USPA": "Pasadena"}
CHEM = {
    "Potassium": "Ionic K",
    "Potassium (element)": "XRF K",
    "Iron": "Iron",
    "Aluminum": "Aluminium",
    "Silicon": "Silicon",
    "Sulfur": "Sulfur",
    "Sulfate": "Sulfate",
    "Nitrate": "Nitrate",
}


def aeth_points(evidence, full):
    """Use the exact existing primary comparisons, checking base IDs and HIPS against the network."""
    frames = []
    for s in evidence["aeth"]:
        code = s["code"]
        p = pd.DataFrame(s["points"]).rename(columns={"tau": "recorded", "x": "loading"})
        f = p.merge(full[full.code == code], on="id", validate="one_to_one", how="left")
        if (
            f.date.isna().any()
            or not np.isfinite(f[["loading", "tau"]]).all().all()
            or (f[["loading", "tau"]] <= 0).any().any()
            or not np.allclose(f.recorded, f.tau, atol=0.0002, rtol=0)
        ):
            raise ValueError(f"unmatched or inconsistent HIPS records for {code}")
        # Use exactly the rounded points the site comparison draws.
        f["tau"] = f.recorded
        f["ym"] = f.date.dt.strftime("%Y-%m")
        f["city"] = SITE_NAMES[code]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def held_errors(depth, loading, month):
    """Signed log(predicted / observed). Fit one scale, without an offset, on every other month.

    The median log ratio minimizes absolute log error on the training filters.
    Hold out an entire sampling-start month so a tested point cannot set its own scale.
    """
    depth = np.asarray(depth, float)
    loading = np.asarray(loading, float)
    month = np.asarray(month)
    if (
        not (len(depth) == len(loading) == len(month))
        or pd.isna(month).any()
        or len(np.unique(month)) < 2
    ):
        raise ValueError("need aligned filters in at least two months")
    if not (
        np.isfinite(depth).all()
        and np.isfinite(loading).all()
        and (depth > 0).all()
        and (loading > 0).all()
    ):
        raise ValueError("nonpositive loading or undefined inverse")
    ratio = np.log(depth / loading)
    error = np.empty_like(ratio)
    for key in np.unique(month):
        test = month == key
        error[test] = ratio[test] - np.median(ratio[~test])
    return error


def score(errors):
    """Convert absolute log errors to dimensionless distances from parity on a factor scale."""
    d = np.abs(errors)
    return dict(
        typical=np.expm1(np.median(d)),
        average=np.expm1(d.mean()),
        tail=np.expm1(np.quantile(d, 0.9)),
    )


def optical_tables(frame, white_inverse):
    summary, months, sweep, points, bands = [], [], [], [], []
    for city, f in frame.groupby("city", sort=False):
        t = f.tau.to_numpy()
        raw = held_errors(t, f.loading, f.ym)
        site = f"{city} · {len(f)}"
        models = {
            LINEAR: t,
            **{k: rc.linearise(t, v) for k, v in TOPS.items()},
            "White α 10": white_inverse(t),
        }
        for name, depth in models.items():
            err = held_errors(depth, f.loading, f.ym)
            gain = pd.Series(np.abs(raw) - np.abs(err), index=f.index)
            monthly = gain.groupby(f.ym).mean()
            summary.append(
                dict(
                    site=site,
                    city=city,
                    model=name,
                    filters=len(f),
                    months=len(monthly),
                    wins=int((monthly > 0).sum()),
                    **score(err),
                )
            )
            if name == LINEAR:
                continue
            for m, g in monthly.items():
                months.append(
                    dict(city=city, model=name, month=m, gain=g, label=f"{m} · {f.ym.eq(m).sum()}")
                )
            for (i, row), e in zip(f.iterrows(), err, strict=True):
                points.append(
                    dict(
                        city=city,
                        model=name,
                        id=row.id,
                        date=str(row.date.date()),
                        tau=row.tau,
                        observed=row.loading,
                        predicted=row.loading * np.exp(e),
                        error=100 * np.expm1(e),
                        gain=gain.at[i],
                    )
                )
            for label, mask in [
                ("τ < 0.30", t < 0.30),
                ("0.30 to <0.35", (t >= 0.30) & (t < 0.35)),
                ("0.35 to <0.45", (t >= 0.35) & (t < 0.45)),
                ("τ ≥ 0.45", t >= 0.45),
            ]:
                bands.append(
                    dict(
                        site=site,
                        band=label,
                        model=name,
                        n=int(mask.sum()),
                        gain=gain[mask].mean() if mask.any() else np.nan,
                    )
                )
        for ceiling in sorted({*np.round(np.arange(1.7, 3.401, 0.05), 2), CENTRAL}):
            err = held_errors(rc.linearise(t, ceiling), f.loading, f.ym)
            sweep.append(dict(site=site, ceiling=ceiling, **score(err)))
    curves = pd.DataFrame(sweep)
    curves[["typical", "average", "tail"]] *= 100
    return dict(
        scores=pd.DataFrame(summary),
        months=pd.DataFrame(months),
        sweep=curves,
        errors=pd.DataFrame(points),
        support=pd.DataFrame(bands),
    )


def chemistry(reference):
    rows = pd.DataFrame(reference["rows"])
    return rows.loc[~rows.excluded, ["id", "date", *CHEM]].rename(columns=CHEM)


def partial_rank(frame, xs, ys, controls=(), *, monthly=True):
    """Partial Spearman on one complete cohort. Return residuals as well for the point plot."""
    cols = [*xs, *ys, *controls]
    if (
        len(set(cols)) != len(cols)
        or not np.isfinite(frame[cols]).all().all()
        or (monthly and frame.ym.isna().any())
    ):
        raise ValueError("require distinct, complete variables on a fixed cohort")
    ranks = frame[cols].rank(method="average")
    group = (
        pd.get_dummies(frame.ym, dtype=float).to_numpy() if monthly else np.ones((len(frame), 1))
    )
    z = np.column_stack([group, ranks[list(controls)]])
    values = ranks[[*xs, *ys]].to_numpy()
    res = values - z @ np.linalg.lstsq(z, values, rcond=None)[0]
    norm = np.linalg.norm(res, axis=0)
    unit = res / np.where(norm > 1e-8, norm, np.nan)
    return unit[:, : len(xs)].T @ unit[:, len(xs) :], res


def rank_sensitivity(f, xs, ys, modes):
    """Every deletion re-ranks the remaining sample and re-fits the nuisance controls."""
    result = []
    for mode, controls in modes.items():

        def estimate(data, controls=controls):
            return partial_rank(data, xs, ys, controls or [], monthly=controls is not None)[0]

        matrix = estimate(f)
        drops = np.stack([estimate(f[f.ym != m]) for m in f.ym.unique()])
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                result.append(
                    dict(
                        mode=mode,
                        factor=x,
                        metric=y,
                        n=len(f),
                        months=f.ym.nunique(),
                        rho=matrix[i, j],
                        low=drops[:, i, j].min(),
                        high=drops[:, i, j].max(),
                    )
                )
    return pd.DataFrame(result)


def tracer_tables(ref, aeth, pairs, pmf, names):
    ma = aeth.loc[aeth.code.eq("ETAD"), ["id", "date", "loading"]]
    ma = sc.join_dates(ma, chemistry(ref), how="left")
    b = sc.join_dates(pmf, ma).copy()
    b["Aeth BC"] = b.loading / b.volume
    b["HIPS Fabs"] = b.fabs
    b["Wood + charcoal"] = b["Wood Burning"] + b.Charcoal
    b["Charcoal mix"] = b.Charcoal / b["Wood + charcoal"]
    metrics = [
        "Aeth BC",
        "HIPS Fabs",
        "Ionic K",
        "XRF K",
        "Iron",
        "Aluminium",
        "Silicon",
        "Sulfate",
        "Sulfur",
        "Nitrate",
        "EC",
        "OC",
        "EC share",
        "OC share",
    ]
    modes = {
        "Pooled": None,
        "Month": [],
        "Month + weather": sc.MET,
        "Add PM₂.₅": [*sc.MET, "PM₂.₅"],
    }
    tracers = rank_sensitivity(b, [*names, "Wood + charcoal", "Charcoal mix"], metrics, modes)
    tracers["factor"] = tracers.factor.replace({"Fossil Fuel Combustion": "Fossil fuel"})
    raw = b[
        [
            "id",
            "date",
            "Season",
            "Charcoal",
            "Wood Burning",
            "Aeth BC",
            "Ionic K",
            "Iron",
            "EC",
            "PM₂.₅",
        ]
    ].copy()
    raw["date"] = b.date.dt.strftime("%Y-%m-%d")
    raw[["Charcoal", "Wood Burning"]] *= 100
    adj = []
    for mode, controls in modes.items():
        _, res = partial_rank(
            b,
            ["Charcoal"],
            ["Aeth BC", "Ionic K", "Iron"],
            controls or [],
            monthly=controls is not None,
        )
        adj.append(
            pd.DataFrame(res, columns=["charcoal", "bc", "k", "iron"]).assign(
                mode=mode, id=b.id.to_numpy(), date=raw.date.to_numpy(), Season=b.Season.to_numpy()
            )
        )
    # Within Addis: align the two sulfur measurements and estimate on the same filters.
    m = sc.join_dates(pairs, ma).dropna(subset=["Sulfate", "Sulfur"]).copy()
    m["Sulfate share"] = m.Sulfate / m["PM₂.₅"]
    m["Sulfur share"] = m.Sulfur / m["PM₂.₅"]
    at_load = {
        "Month + loading": ["loading"],
        "Add weather": ["loading", *sc.MET],
        "Add weather, PM₂.₅ and volume": ["loading", *sc.MET, "PM₂.₅", "volume"],
    }
    within = rank_sensitivity(
        m,
        ["tau"],
        [
            "Sulfate share",
            "Sulfur share",
            "Sulfate",
            "Sulfur",
            "Iron",
            "Aluminium",
            "Silicon",
            "Ionic K",
        ],
        at_load,
    )
    return dict(tracers=tracers, pmf_points=raw, adjusted=pd.concat(adj), within=within)


def network_tables(ref, full, optical):
    """Compare site chemistry to observed minus predicted response exponents on common sites."""
    net = pd.DataFrame(optical["network"])
    f = sc.join_dates(full.loc[full.ftir_ec.gt(0) & full.pm25.gt(0)], chemistry(ref))
    # Elemental sulfur is a separate assay from sulfate ion. No stoichiometric conversion.
    measures = ["Sulfur", "Sulfate", "Iron", "Aluminium", "Silicon", "Ionic K", "Nitrate"]
    ratios = f[measures].div(f.pm25, axis=0) * 100
    med = ratios.groupby(f.code).median()
    n = ratios.groupby(f.code).count()
    z = net.join(med, on="code")
    z["gap"] = z.exponent - z.predicted
    z["width"] = z.hi - z.lo
    out, points, predict = [], [], []
    for width in [0.35, 0.45, 0.6, 0.8, 1, np.inf]:
        d = z[z.width < width].dropna(subset=measures + ["gap"])
        group = "All" if not np.isfinite(width) else f"< {width:.2f}"
        for x in measures:
            values = d[x].to_numpy()
            y = d.gap.to_numpy()
            rho = d.gap.corr(d[x], method="spearman")
            omissions = []
            baseline, fit = [], []
            for i in range(len(d)):
                keep = np.arange(len(d)) != i
                rest = d.loc[keep]
                omissions.append(rest.gap.corr(rest[x], method="spearman"))
                # Prediction from one pre-specified chemical fraction. Each site has equal weight.
                slope, offset = np.polyfit(values[keep], y[keep], 1)
                pred = slope * values[i] + offset
                null = y[keep].mean()
                baseline.append(abs(y[i] - null))
                fit.append(abs(y[i] - pred))
                if width == 0.6 and x in ("Sulfate", "Sulfur"):
                    row = d.iloc[i]
                    predict.append(
                        dict(
                            site=row.site.split(",")[0],
                            code=row.code,
                            measure=x,
                            gap=y[i],
                            predicted=pred,
                            baseline=null,
                            gain=baseline[-1] - fit[-1],
                        )
                    )
            out.append(
                dict(
                    measure=x,
                    group=group,
                    n=len(d),
                    sample=f"{group} · {len(d)}",
                    rho=rho,
                    adjusted=partial_rank(d, ["gap"], [x], ["median_optical_depth"], monthly=False)[
                        0
                    ].item(),
                    low=min(omissions),
                    high=max(omissions),
                    baseline=np.mean(baseline),
                    mae=np.mean(fit),
                    wins=sum(a < b for a, b in zip(fit, baseline, strict=True)),
                )
            )
            if width in (0.60, np.inf):
                for row in d.itertuples():
                    points.append(
                        dict(
                            site=row.site,
                            code=row.code,
                            measure=x,
                            group=group,
                            share=med.at[row.code, x],
                            filters=n.at[row.code, x],
                            gap=row.gap,
                            observed=row.exponent,
                            expected=row.predicted,
                            depth=row.median_optical_depth,
                        )
                    )
    return dict(
        site_checks=pd.DataFrame(out),
        site_points=pd.DataFrame(points),
        predicted=pd.DataFrame(predict),
    )


def volume_tables(site):
    """Volume giving a 20% loss for a filter, conditional on fixed ambient air and response."""
    goal = hl.USE_UP_TO
    curves, thresholds = [], []
    for label, ceiling in TOPS.items():
        linear = rc.linearise(site.tau.to_numpy(), ceiling)
        if not np.isfinite(linear).all():
            raise ValueError("cannot replay a filter at or above its assumed ceiling")
        vmax = site.volume * (goal * ceiling / (1 - goal)) / linear
        for season in [*sc.SEASONS, "All"]:
            values = vmax if season == "All" else vmax[site.Season == season]
            for v in sorted({*np.round(np.arange(0.1, 4.01, 0.05), 2), 1.8, 3.6}):
                curves.append(
                    dict(ceiling=label, Season=season, volume=v, rate=100 * (values >= v).mean())
                )
            for target in [0.50, 0.80, 0.90]:
                needed = int(np.ceil(target * len(values)))
                cap = np.sort(values)[-needed]
                thresholds.append(
                    dict(
                        ceiling=label,
                        Season=season,
                        target=f"{target:.0%}",
                        n=len(values),
                        cap=np.floor(cap * 100) / 100,
                        pass18=int((values >= 1.8).sum()),
                        pass36=int((values >= 3.6).sum()),
                    )
                )
    return dict(replay=pd.DataFrame(curves), limits=pd.DataFrame(thresholds))
