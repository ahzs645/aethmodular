"""Can the published five factors be reproduced from the published filters alone (2023, not the later record)?

Settings from the paper and the dissertation: five factors, 4000-2500 and 2300-1520 cm-1, error = standard error of 12 field
blanks. The 12 blanks are not named, so every run of 12 consecutive blanks around 2023 is tried, with both losses (EPA PMF
offers both) and six random starts, run to full convergence (stopping at 2,000 iterations still moves wood by 10 points). Each fit is compared with the archived GF, K_F and the recovered spectra.

`same space` asks if the published spectra are a mix of the fitted ones (cosine after the best 5 x 5 rotation). A value near 1
with a low plain cosine means the two solutions explain the same data and differ only by a rotation, which PMF leaves open.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor

from checks_common import *

from src.pmf.solver import fit, objective_from_residual, profile_match

SEEDS = (1, 10, 100, 2, 3, 4)
FIRST = (15, 23, 31, 39, 47, 55, 63)       # filter number of the first of 12 field blanks, one every 8 filters
t = training()
ok = t["ok"]
F = np.load(out() / "recovered_F.npz")["F"]
scans, _, spectra, _ = load("ETAD")
at = {k: i for i, k in enumerate(scans)}
keep = windows(load("ETAD")[1])
X, GF0, K, V = (t[n][ok] for n in ("X", "GF", "KF", "V"))
OM = K.sum(1)


def cosines(A, B):
    return (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)


def error(first):
    ids = [f"ETAD-{first + 8 * i:04d}-7" for i in range(12)]
    ids = [i for i in ids if i in at]
    return (np.tile(blank_error(spectra[[at[i] for i in ids]][:, keep]), (len(X), 1)), len(ids)) if len(ids) >= 10 else (None, len(ids))


def one(job):
    first, loss, seed = job
    U, n = error(first)
    if U is None:
        return None
    f = fit(X, U, 5, seed, loss=loss, max_iter=10000, tol=1e-7)
    _, column, cosine, _ = profile_match(F, f["H"])
    G, H = f["G"][:, column], f["H"][column]
    M = G * nnls(G, OM * V)[0] / V[:, None]
    r = [np.corrcoef(GF0[:, i], G[:, i])[0, 1] for i in range(5)]
    mixed = np.linalg.lstsq(H.T, F.T, rcond=None)[0].T @ H
    q0 = objective_from_residual((X - rows(F.T, X) @ F) / U, loss, 4.0)
    bio = np.corrcoef(M[:, 1] + M[:, 2], K[:, 1] + K[:, 2])[0, 1] ** 2
    q = f["metrics"]["objective"]
    row = dict(first=first, blanks=n, loss=loss, seed=seed, converged=f["metrics"]["converged"], objective=q, published_above=100 * (q0 / q - 1))
    for name, a, b, c, d in zip(("sea", "wood", "char", "marine", "fossil"), r, cosine, cosines(F, mixed), 100 * M.sum(0) / M.sum()):
        row |= {f"r_{name}": a, f"cos_{name}": b, f"space_{name}": c, f"share_{name}": d}
    return row | dict(biomass=row["share_wood"] + row["share_char"], biomass_R2=bio, same_dominant=(M.argmax(1) == K.argmax(1)).mean())


if __name__ == "__main__":
    print("filters", len(X), "published shares", (100 * K.sum(0) / K.sum()).round(1), flush=True)
    jobs = list(itertools.product(FIRST, ("quadratic", "huber"), SEEDS))
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame([x for x in pool.map(one, jobs) if x])
    table.to_csv(out() / "reproduce_102.csv", index=False)
    best = table.loc[table.groupby(["first", "loss"]).objective.idxmin()]
    pd.set_option("display.width", 250)
    for title, prefix in (("r with the archived contributions", "r_"), ("spectrum cosine", "cos_"), ("same space", "space_"), ("share of organic matter, %", "share_")):
        print(f"\n{title}, lowest-objective start\n", best[["first", "blanks", "loss", *[c for c in best if c.startswith(prefix)]]].round(3).to_string(index=False))
    print("\n", best[["first", "loss", "converged", "published_above", "biomass", "biomass_R2", "same_dominant"]].round(3).to_string(index=False))
    spread = table.groupby(["loss"])[["share_wood", "share_char", "biomass", "r_wood", "r_char"]].agg(["min", "median", "max"]).round(2)
    print("\nall starts and blank sets\n", spread.T.to_string())
