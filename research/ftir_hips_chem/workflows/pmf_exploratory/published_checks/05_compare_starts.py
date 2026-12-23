"""Is the published solution one of several near-equal minima? Start from it and from nine random points.

Huber loss, blank set A, without the flat spectrum. Needs model_v1.npz from 03.
"""

from concurrent.futures import ProcessPoolExecutor

from checks_common import *

from src.pmf.solver import fit, objective_from_residual, profile_match

t = training()
ok = t["ok"]
X, G0, K, V, OM = (t[n][ok] for n in ("X", "GF", "KF", "V", "OM"))
U = np.tile(blank_error(t["blanks"]["A"]), (len(X), 1))
F = np.load(out() / "model_v1.npz")["F"]


def one(start):
    given = dict(initial_G=G0, initial_H=F + 1e-12) if start == "published" else {}
    f = fit(X, U, 5, 0 if start == "published" else start, loss="huber", max_iter=2500, tol=1e-6, **given)
    _, column, cosine, _ = profile_match(F, f["H"])
    G = f["G"][:, column]
    M = G * nnls(G, OM * V)[0] / V[:, None]
    r = np.array([np.corrcoef(K[:, i], G[:, i])[0, 1] for i in range(5)])
    burning = np.corrcoef(M[:, 1] + M[:, 2], K[:, 1] + K[:, 2])[0, 1]
    return start, f["metrics"]["objective"], f["metrics"]["converged"], cosine, r, M.sum(0) / M.sum(), burning


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print("order:", ", ".join(NAMES))
    print("objective at the published solution %.5g" % objective_from_residual((X - G0 @ F) / U, "huber", 4.0))
    with ProcessPoolExecutor(WORKERS) as pool:
        results = sorted(pool.map(one, ["published", 1, 10, 100, 2, 3, 4, 5, 6]), key=lambda x: x[1])
    for start, q, done, cosine, r, share, burning in results:
        print(f"start {start} | +{100 * (q / results[0][1] - 1):.3f} % converged {done} | cosine {cosine} | r {r}",
              f"| share {share} | wood + charcoal {share[1] + share[2]:.2f}, r {burning:.2f}")  # fmt: skip
