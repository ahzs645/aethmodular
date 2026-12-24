"""The official EPA PMF 5.0 run of 3 December 2026 (246 Addis filters, five factors, three starts) against the published factors.

    python 11_epa_native_run.py RUN_DIR MODEL_NPZ [--figure OUT.png] [--python CONTRIBUTIONS_CSV]

RUN_DIR    ETAD-native-robust-*/k05 of the private run (seed_*.npz with G, H, sample_ids, features)
MODEL_NPZ  the published spectra (F, wn), as built by `aeth pmf published-build`
--python   k05/contributions.csv of the 30 October Python PMF, to compare the two programs

EPA factors have no mass units. Each gets one weight, fitted (non-negative) so that the five add up to the published organic
matter of the shared filters. The weights set the shares; r and the spectra do not depend on them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from src.pmf.published import calibrate

DATA = Path(__file__).resolve().parents[3] / "Filter Data"
NAMES = ["Sea salt mixed", "Wood", "Charcoal", "Polluted marine", "Fossil fuel"]     # K_F1 .. K_F5


def published():
    c = pd.read_csv(DATA / "ETAD Factor Contributions .csv")
    f = pd.read_csv(DATA / "ETAD Filter ID.csv", encoding="utf-8-sig")
    c["day"], f["day"] = pd.to_datetime(c.oldDate), pd.to_datetime(f.oldDate)
    f = f[f.FilterType == "PM2.5"].drop_duplicates("day")
    p = c.merge(f[["day", "FilterId"]], on="day").set_index("FilterId")
    p = p[[k for k in p if k.startswith("K_F")]]
    p.columns = NAMES
    return p


def match(path, K, F, wn):
    with np.load(path, allow_pickle=False) as d:
        G, H, ids, x = d["G"], d["H"], d["sample_ids"].astype(str), d["features"].astype(float)
    g = pd.DataFrame(G * H.sum(1), index=ids)
    both = K.index.intersection(g.index)
    r = np.array([[np.corrcoef(K.loc[both, a], g.loc[both, j])[0, 1] for j in g] for a in NAMES])
    order = list(linear_sum_assignment(-r)[1])
    total = K.sum(axis=1).reindex(g.index).to_numpy()
    mass = pd.DataFrame(calibrate(g, total, use=g.index.get_indexer(both))[0], index=ids)[order]
    mass.columns = NAMES
    o, s = np.argsort(x), H[order]
    y = np.array([np.interp(wn, x[o], h[o]) for h in s])
    cos = (F * y).sum(1) / np.linalg.norm(F, axis=1) / np.linalg.norm(y, axis=1)
    return mass, both, r[range(5), order], cos, g[order]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--figure", type=Path)
    ap.add_argument("--python", type=Path)
    a = ap.parse_args()
    K, z = published(), np.load(a.model, allow_pickle=False)
    for p in sorted(a.run.glob("seed_*.npz")):
        mass, both, r, cos, g = match(p, K, z["F"], z["wn"])
        k, m = K.loc[both], mass.loc[both]
        t = pd.DataFrame({"r": r, "spectrum cosine": cos, "published %": 100 * k.sum() / k.sum().sum(),
                          "EPA %": 100 * m.sum() / m.sum().sum(), "EPA %, all filters": 100 * mass.sum() / mass.sum().sum()}, NAMES)
        print(f"\n{p.name}: {len(mass)} filters, {len(both)} shared\n{t.round(3).to_string()}")
        b, q = m.Charcoal + m.Wood, k.Charcoal + k.Wood
        print(f"charcoal + wood: published {100 * q.sum() / k.sum().sum():.1f} %, EPA {100 * b.sum() / m.sum().sum():.1f} %, "
              f"R2 filter by filter {np.corrcoef(b, q)[0, 1] ** 2:.3f}")
    if a.python:
        c = pd.read_csv(a.python).set_index("sample_id").filter(like="Factor_").loc[g.index]
        R = np.array([[np.corrcoef(g[i], c[j])[0, 1] for j in c] for i in g])
        print("EPA against the Python PMF, r per factor:", dict(zip(NAMES, R.max(1).round(4))))
    if a.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
        for x, c, lab, col in ((ax[0], ["Charcoal"], "charcoal", "#22252A"), (ax[1], ["Wood"], "wood burning", "#7A4FA3"),
                               (ax[2], ["Charcoal", "Wood"], "charcoal + wood", "#2C6E9E")):
            u, v = k[c].sum(axis=1), m[c].sum(axis=1)
            top = 1.05 * max(u.max(), v.max())
            x.plot([0, top], [0, top], color="#8F8C84", lw=1)
            x.scatter(u, v, s=24, color=col, alpha=.7, linewidths=0)
            x.set(xlim=(-.02 * top, top), ylim=(-.02 * top, top), aspect="equal", xlabel=f"Published {lab} (µg m$^{{-3}}$)",
                  ylabel=f"EPA run {lab} (µg m$^{{-3}}$)")
            x.text(0, 1.03, f"n = {len(u)}   R² = {np.corrcoef(u, v)[0, 1] ** 2:.2f}", transform=x.transAxes)
        fig.tight_layout(w_pad=2)
        fig.savefig(a.figure, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
