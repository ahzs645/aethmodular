"""Fit each site's own three and five factors and compare them with the Addis ones on that site's spectra.

One start per fit, so this shows whether a site needs other factors, not what its sources are.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

from checks_common import *

from src.pmf.solver import fit, profile_match

warnings.filterwarnings("ignore")
network = import_module("06_score_network")


def own(site):
    ids, X, m, inventory = network.spectra(site)
    eligible = set(inventory.index[inventory.status == "eligible"])
    X = X[[i for i, k in enumerate(ids) if k in eligible and np.abs(X[i]).sum() > 0]][:, m]
    if len(X) < 20:
        return site, len(X), None
    u = np.tile(network.se[m], (len(X), 1))
    fits = {p: fit(X, u, p, 1, loss="huber", max_iter=600, tol=1e-5) for p in (3, 5)}
    addis = rows(network.Fw[m], X / network.se[m]) @ network.F[:, m]
    residuals = [np.median(residual(X, y)) for y in (addis, *(f["G"] @ f["H"] for f in fits.values()))]
    return site, len(X), residuals, profile_match(network.F[:, m], fits[5]["H"])[2]


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print("median relative residual with the Addis factors, own 3, own 5; cosine of own 5 to", ", ".join(NAMES))
    with ProcessPoolExecutor(WORKERS) as pool:
        for site, n, *rest in pool.map(own, sites()):
            print(
                site,
                n,
                "too few filters" if rest[0] is None else " ".join(f"{v:.3f}" for v in rest[0]) + f" | {rest[1]}",
                flush=True,
            )
