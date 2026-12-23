"""Which 12 field blanks, which loss and which rotation bring the 2023 refit to the published factors?

    python 13_blanks_loss_rotation.py quick     every set of 12 of the 19 scanned field blanks up to ETAD-0167 (1 min)
    python 13_blanks_loss_rotation.py refit     refits: 240 best sets of `quick` and 80 random ones (about 1.5 h on 4 cores)

`quick` holds the recovered spectra fixed, solves the contributions with each set's error and compares them with the archived GF.
`refit` starts from random numbers, on every fourth wavenumber (checked against the full grid), then rotates in small steps: G -> G T,
H -> T^-1 H, T = 1 on the diagonal and `push` off it, each step followed by four fitting iterations. It stands in for FPEAK, which
belongs to EPA PMF; `push` is not an FPEAK value. `misfit` is the relative distance to the archived K_F. Sets and pushes are ranked by
agreement with the published result, so a good match shows settings that could have been used, not those that were.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

from checks_common import *

from src.pmf.solver import fit, profile_match

m = import_module("12_reproduce_102")
X, F, GF0, K, V, OM = m.X, m.F, m.GF0, m.K, m.V, m.OM
IDS = [i for i in (f"ETAD-{n:04d}-7" for n in range(7, 168, 8)) if i in m.at]
BLANK = m.spectra[[m.at[i] for i in IDS]][:, m.keep]
SETS = np.array(list(itertools.combinations(range(len(IDS)), 12)))
PUSH = (-0.0005, -0.001, -0.002, -0.003, -0.005)
# loss, robust limit in standard errors (13.9 standard errors of 12 blanks = 4 standard deviations)
LOSSES = (("quadratic", 4.0), ("huber", 4.0), ("huber", 4 * 12**0.5))
SEEDS = (1, 10, 100)
SCALE = GF0.mean(0)


def quick(rows_):
    w = 1 / BLANK[SETS[rows_]].var(1, ddof=1)
    w /= w.mean(1, keepdims=True)
    A = (w @ np.einsum("aj,bj->abj", F, F).reshape(25, -1).T).reshape(-1, 5, 5)
    b = (w @ np.einsum("aj,ij->iaj", F, X).reshape(-1, F.shape[1]).T).reshape(-1, len(X), 5)
    g = np.repeat(GF0[None], len(w), 0)
    for _, a in itertools.product(range(60), range(5)):
        g[:, :, a] = np.maximum(0, g[:, :, a] + (b[:, :, a] - np.einsum("kib,kb->ki", g, A[:, :, a])) / A[:, a, a][:, None])
    return np.sqrt((((g - GF0) / SCALE) ** 2).sum(1) / ((GF0 / SCALE) ** 2).sum(0))


def score(G, H, f):
    _, c, cosine, _ = profile_match(f, H)
    M = G[:, c] * nnls(G[:, c], OM * V)[0] / V[:, None]
    r = [np.corrcoef(K[:, i], M[:, i])[0, 1] if M[:, i].any() else 0 for i in range(5)]
    share = 100 * M.sum(0) / M.sum()
    names = ("sea", "wood", "char", "marine", "fossil")
    return dict(misfit=np.sqrt(((M - K) ** 2).sum() / (K**2).sum()), lowest_r=min(r), lowest_cosine=cosine.min(),
                **{f"share_{n}": s for n, s in zip(names, share)}, biomass=share[1] + share[2])  # fmt: skip


def refit(job):
    index, group, (loss, delta) = job
    x, f, u = X[:, ::4], F[:, ::4], (BLANK[SETS[index]].std(0, ddof=1) / 12**0.5)[::4]
    U = np.tile(u, (len(x), 1))
    fits = [fit(x, U, 5, s, loss=loss, delta=delta, max_iter=10000, tol=1e-7) for s in SEEDS]
    lowest = min(z["metrics"]["objective"] for z in fits)
    lines = []
    for seed, z in zip(SEEDS, fits):
        q = z["metrics"]["objective"]
        info = dict(blanks=" ".join(IDS[i][5:9] for i in SETS[index]), group=group, loss=loss, delta=round(delta, 1), seed=seed,
                    above_lowest=100 * (q / lowest - 1))  # fmt: skip
        G, H = z["G"], z["H"]
        lines.append(info | dict(push=0.0, rise=0.0) | score(G, H, f))
        for push in PUSH:
            T = np.eye(5) + push * (1 - np.eye(5))
            for _ in range(60):
                s = G.mean(0)
                G, H = np.maximum(G / s @ T, 1e-9), np.maximum(np.linalg.solve(T, H * s[:, None]), 1e-12)
                y = fit(x, U, 5, seed, loss=loss, delta=delta, initial_G=G, initial_H=H, max_iter=4, tol=1e-9)
                G, H = y["G"], y["H"]
            lines.append(info | dict(push=push, rise=100 * (y["metrics"]["objective"] / q - 1)) | score(G, H, f))
    return lines


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    stage = sys.argv[1] if len(sys.argv) > 1 else "quick"
    with ProcessPoolExecutor(WORKERS) as pool:
        if stage == "quick":
            errors = np.concatenate(list(pool.map(quick, np.array_split(np.arange(len(SETS)), 260))))
            distance = np.sqrt((errors**2).mean(1))
            np.save(out() / "blank_sets_quick.npy", distance)
            best = np.argsort(distance)[:500]
            print(len(SETS), "sets; relative error, lowest, median, highest", np.quantile(distance, [0, 0.5, 1]).round(3))
            print("share of the 500 best sets that hold each blank (chance 0.63)")
            print({i[5:9]: round(float((SETS[best] == k).any(1).mean()), 2) for k, i in enumerate(IDS)})
        else:
            order = np.argsort(np.load(out() / "blank_sets_quick.npy"))
            chosen = [(i, "best") for i in order[:240]]
            chosen += [(i, "random") for i in np.random.default_rng(1).choice(len(SETS), 80, replace=False)]
            table = pd.DataFrame(itertools.chain.from_iterable(pool.map(refit, [(i, g, z) for i, g in chosen for z in LOSSES])))
            table.to_csv(out() / "blanks_loss_rotation.csv", index=False)
            low = table[table.above_lowest < 0.01]
            print(low.groupby(["group", "loss", "delta", "push"]).median(numeric_only=True).drop(columns=["seed", "above_lowest"]).round(2).to_string())
            print(table.sort_values("misfit").head(20).round(3).to_string(index=False))
