"""Refit five factors from random starts under five error models, and match them to the published ones.

About 15 fits; allow an hour on two workers.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor

from checks_common import *

from src.pmf.solver import fit, profile_match

# label: blank set, loss, standard error (or standard deviation) of the blanks
MODELS = {
    "A, quadratic": ("A", "quadratic", True),
    "B, quadratic": ("B", "quadratic", True),
    "A, Huber": ("A", "huber", True),
    "A, Huber, blank SD": ("A", "huber", False),
    "B, Huber": ("B", "huber", True),
}
SEEDS = (1, 10, 100)
t = training()
F = np.load(out() / "recovered_F.npz")["F"]


def one(job):
    label, seed = job
    blanks, loss, standard_error = MODELS[label]
    ok, X, K, V = t["ok"], t["X"], t["KF"], t["V"]
    u = np.tile(blank_error(t["blanks"][blanks], standard_error), (len(X), 1))
    f = fit(X, u, 5, seed, loss=loss, max_iter=1500, tol=1e-6)
    _, column, cosine, _ = profile_match(F, f["H"])
    G = f["G"][:, column]
    r = np.array([np.corrcoef(t["GF"][ok, i], G[ok, i])[0, 1] for i in range(5)])
    M = (G * nnls(G[ok], (t["OM"] * V)[ok])[0] / V[:, None])[ok]
    same = (K[ok].argmax(1) == M.argmax(1)).mean()
    return label, seed, f["metrics"]["objective"], f["metrics"]["converged"], cosine, r, M.sum(0) / M.sum(), same


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print("order:", ", ".join(NAMES))
    print("published shares of organic matter", t["KF"].sum(0) / t["KF"].sum())
    with ProcessPoolExecutor(WORKERS) as pool:
        for label, seed, q, done, cosine, r, share, same in pool.map(one, itertools.product(MODELS, SEEDS)):
            print(f"{label} seed {seed} | objective {q:.5g} converged {done} | cosine {cosine} | r {r} | share {share}",
                  f"| same dominant factor {same:.2f}", flush=True)  # fmt: skip
