"""Pretoria the way the dissertation does it, on the filters this repository has spectra for.

The dissertation fits seven factors to 106 filters of April 2021 to December 2022 and groups them in two: biomass burning
with biogenic aerosol, and fossil fuel. The laboratory export here starts in April 2022, so this is not the same sample.
Like the dissertation it leaves out the 15 % of filters with the weakest organic signal and uses 13 field blanks.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from checks_common import *

from src.pmf.solver import fit

SEASONS = {12: "Summer", 1: "Summer", 2: "Summer", 3: "Autumn", 4: "Autumn", 5: "Autumn"}
SEASONS |= {6: "Winter", 7: "Winter", 8: "Winter", 9: "Spring", 10: "Spring", 11: "Spring"}
ids, wn, Y, inventory = load("ZAPR")
keep = windows(wn)
wn, Y = wn[keep], Y[:, keep]
status = inventory.status.reindex(ids).to_numpy()
blanks = Y[status == "blank"][-13:]
carbonyl = (wn > 1650) & (wn < 1800)
alkane = (wn > 2800) & (wn < 3000)
signal = np.clip(Y[:, carbonyl | alkane], 0, None).sum(1)
chosen = np.flatnonzero(status == "eligible")
chosen = chosen[signal[chosen] >= np.quantile(signal[chosen], 0.15)]
X = Y[chosen]
info = inventory.loc[ids[chosen]]


def one(job):
    p, seed = job
    f = fit(X, np.tile(blank_error(blanks), (len(X), 1)), p, seed, loss="huber", max_iter=600, tol=1e-6)
    return p, seed, f["metrics"]["objective"], f["G"], f["H"]


if __name__ == "__main__":
    reference = pd.DataFrame(json.loads((ROOT / "gallery/app/public/data/spartan_reference.json").read_text())["rows"])
    reference = reference[reference.code == "ZAPR"].set_index("id")
    chem = reference.reindex(info.index.str.rsplit("-", n=1).str[0])
    volume = info.volume_m3.astype(float).to_numpy()
    om = pd.to_numeric(chem["OM (FTIR)"], errors="coerce").to_numpy()
    ok = np.isfinite(om) & (om > 0)
    season = pd.to_datetime(info.date).dt.month.map(SEASONS).to_numpy()
    print(len(X), "filters,", ok.sum(), "with organic matter,", info.date.min(), "to", info.date.max())
    with ProcessPoolExecutor(WORKERS) as pool:
        for p, seed, q, G, H in pool.map(one, [(p, s) for p in (2, 7) for s in (1, 10, 100)]):
            ratio = H[:, carbonyl].sum(1) / H[:, (wn > 3000) & (wn < 3300)].sum(1)
            biomass = ratio > 0.25  # clear carbonyl beside the ammonium band
            M = G * nnls(G[ok], om[ok] * volume[ok])[0] / volume[:, None]
            part = lambda m: 100 * M[m][:, biomass].sum() / M[m].sum()
            r = lambda x, name: pd.Series(x).corr(pd.to_numeric(chem[name], errors="coerce").reset_index(drop=True))
            print(
                f"{p} factors seed {seed} | objective {q:.5g} | carbonyl ratios {np.sort(ratio).round(2)} | biomass {part(ok):.0f} %",
                {s: f"{part(ok & (season == s)):.0f} % (n {(ok & (season == s)).sum()})" for s in ("Autumn", "Winter", "Spring", "Summer")},
                f"| r biomass-K {r(M[:, biomass].sum(1), 'Potassium'):.2f}, rest-sulfate {r(M[:, ~biomass].sum(1), 'Sulfate'):.2f}",
                flush=True,
            )  # fmt: skip
    published = json.loads((Path(__file__).parent / "dissertation_values.json").read_text())["pretoria"]
    print("dissertation, 2021-22, 51 % overall:", published)
