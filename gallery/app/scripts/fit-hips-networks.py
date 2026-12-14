"""Rebuild the paper's network comparison. Run from gallery/app with the folder
containing the original IMPROVE results_hips.csv and results_tor.csv as argument.
Only grouped observations, model settings and summary statistics are written.
Requires numpy, pandas and scipy. The data release under public/data is read-only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "public/data"


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def collocations(folder):
    csn = read("hips_linearise/csn")
    pairs = pd.DataFrame(csn["pairs"], columns=["index", "date", "depth", "ratio"])
    pairs["Site"] = [csn["sites"][i]["code"] for i in pairs["index"]]
    pairs.date = pd.to_datetime(pairs.date)
    for name, param in [("hips", "fAbs"), ("tor", "EC")]:
        df = pd.read_csv(folder / f"results_{name}.csv",
                         usecols=["Site", "SampleDate", "Value", "Parameter", "AverageFlowRate", "ElapsedTime", "SampleDepositArea"])
        df = df.loc[df.Site.isin(pairs.Site) & (df.Parameter == param)].copy()
        df["date"] = pd.to_datetime(df.SampleDate, format="%m/%d/%Y %I:%M:%S %p")
        df[param] = pd.to_numeric(df.Value, errors="coerce")
        df["v"] = df.AverageFlowRate * df.ElapsedTime / 1000
        df = df[(df[param] > 0) & df.v.between(20, 45)]
        if name == "hips":
            df = df[np.isclose(df.SampleDepositArea, 3.53)]
        df = df.merge(pairs[["Site", "date"]], on=["Site", "date"])
        # Omit ambiguous site dates instead of selecting an arbitrary instrument.
        df = df.drop_duplicates(["Site", "date"], keep=False)
        pairs = pairs.merge(df[["Site", "date", param]], validate="1:1")
    assert (pairs.ratio > 0).all()
    # The public pair export rounds Fabs_CSN / Fabs_IMPROVE to three decimals.
    return pd.DataFrame(dict(x=pairs.EC / 1000, IMPROVE=pairs.fAbs, CSN=pairs.fAbs * pairs.ratio))


def addis():
    evidence = read("experimental/hips_ceiling_evidence")["aeth"]
    site = next(t for t in evidence if t["code"] == "ETAD")
    assert site["primary"] == "ir_tape"
    dates = {r["id"]: r["date"] for r in read("spartan_reference")["rows"]}
    vol = {r["id"]: r["volume_m3"] for r in read("hips_linearise/linearise")["filters"] if r["volume_known"]}
    a = pd.DataFrame(site["points"]).rename(columns={"x": "mass"})
    a["month"] = [dates[i][:7] for i in a.id]
    a["v"] = [vol[i] for i in a.id]
    assert a.id.is_unique and (a[["mass", "tau", "v"]] > 0).all().all()
    return a.assign(x=a.mass / a.v, SPARTAN=a.tau * 353 / a.v)


def groups(df, network, count):
    bins = np.array_split(df.x.argsort().to_numpy(), count)
    return [dict(n=len(ix), x=np.median(df.x.iloc[ix]), y=np.median(df[network].iloc[ix]),
                 lo=np.quantile(df[network].iloc[ix], .25), hi=np.quantile(df[network].iloc[ix], .75))
            for ix in bins]


def predict(load, h, alpha, p=np.inf):
    z = load / (1 + h * (alpha - 1))

    def log_t(t):
        return -t / (1 + t / p)

    return -np.logaddexp(np.log(h) + log_t(alpha * z), np.log1p(-h) + log_t(z))


def gain(m, t, h, alpha):
    """Match the mean log reading in the lightest third, ranked only on the reference."""
    i = np.argsort(m)[:len(m) // 3]
    return brentq(lambda a: np.log(predict(a * m[i], h, alpha) / t[i]).mean(), .000001, 100)


def slope(x, y):
    z = np.log(x)
    z -= z.mean()
    return z @ np.log(y) / (z @ z)


def bend(m, t, h=.81, alpha=10):
    b = slope(m, t)
    a = gain(m, t, h, alpha)
    pred = slope(m, predict(a * m, h, alpha))
    return dict(observed=b, predicted=pred, share=100 * (1 - pred) / (1 - b), gain=a * 353)


def fit(m, t, h, alpha, extra):
    # Fit both coefficients inside each training fold, using the same log residuals.
    def residual(params):
        a, p = np.exp(params[0]), np.exp(params[1]) if extra else np.inf
        return np.log(predict(a * m, h, alpha, p) / t)

    fit = least_squares(residual, np.log([.04, 2.] if extra else [.04]), bounds=(-10., 10.))
    assert fit.success
    a = np.exp(fit.x[0])
    return a, np.exp(fit.x[1]) if extra else np.inf


def validate(df, h, alpha, extra):
    m, t = df.mass.values, df.tau.values
    residual = np.full_like(t, np.nan)
    for month in df.month.unique():
        test = df.month.values == month
        a, p = fit(m[~test], t[~test], h, alpha, extra)
        residual[test] = np.log(predict(a * m[test], h, alpha, p) / t[test])
    a, p = fit(m, t, h, alpha, extra)
    return dict(error=np.sqrt(np.mean(residual ** 2)), gain=353 * a, p=p if extra else None)


def study(df):
    m, t = df.mass.values, df.tau.values
    result = bend(m, t)
    rng = np.random.default_rng(12014)
    blocks = list(df.groupby("month").indices.values())
    shares = []
    for _ in range(2000):
        i = np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))])
        shares.append(bend(m[i], t[i])["share"])
    result.update(months=len(blocks), lo=np.quantile(shares, .05), hi=np.quantile(shares, .95))
    result["sensitivity"] = [dict(h=h, alpha=alpha, **bend(m, t, h, alpha))
                             for h in [.77, .81, .85] for alpha in [1, 3, 10, 100]]
    result["models"] = {name: validate(df, .81, a, extra) for name, a, extra in [
        ("uniform", 1, False), ("mesh", 10, False), ("strong", 100, False),
        ("clumps", 1, True), ("combined", 10, True)]}
    a = result["models"]["mesh"]["gain"] / 353
    result["allShare"] = 100 * (1 - slope(m, predict(a * m, .81, 10))) / (1 - result["observed"])
    return result


def main(folder):
    paired, etad = collocations(folder), addis()
    data = {"test": study(etad)}
    for net, frame, h, alpha, area, flow in [
        ("IMPROVE", paired, .638, 10, 3.53, 22.8), ("CSN", paired, .283, 1, 11.86, 6.7),
        ("SPARTAN", etad, .81, 10, 3.53, 7.272 / 1.44),
    ]:
        b = flow * 1.44 / (100 * area)
        a = gain(frame.x.to_numpy() * b, frame[net].to_numpy() * b, h, alpha)
        data[net] = dict(n=len(frame), area=area, flow=flow, alpha=alpha, gain=a,
                         groups=groups(frame, net, 12))
    path = ROOT / "src/lib/hipsNetworkData.json"
    rounded = json.loads(json.dumps(data, allow_nan=False), parse_float=lambda x: round(float(x), 8))
    path.write_text(json.dumps(rounded, indent=2) + "\n")
    print(path, len(paired), len(etad), data["test"]["models"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
