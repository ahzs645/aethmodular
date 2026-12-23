"""Paths and helpers for the checks of the published Addis Ababa PMF.

Everything here needs laboratory spectra, so inputs and outputs live in one private folder outside the
repository, named by AETHMODULAR_PMF_PRIVATE:

    prep/<SITE>/   what `aeth pmf prepare` or 01_prepare_sites.py writes (processed_scans.npz, inventory.csv)
    checks/        what these scripts write: factor spectra and per-filter scores; never commit them
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from aethmodular_cli.env import load_repo_env

load_repo_env()

FILTERS = ROOT / "research/ftir_hips_chem/Filter Data"
NAMES = ["Sea Salt Mixed", "Wood Burning", "Charcoal", "Polluted Marine", "Fossil Fuel"]
GF = [f"GF{i}" for i in range(1, 6)]
KF = [f"K_F{i}(ug/m3)" for i in range(1, 6)]
# the scan archived for this filter is flat, unlike the one behind the published run
FLAT = "ETAD-0037-5"
# the paper uses 12 field blanks without naming them: two candidate sets, 24 filters apart
BLANKS = {
    "A": [f"ETAD-{i:04d}-7" for i in range(39, 128, 8)],
    "B": [f"ETAD-{i:04d}-7" for i in range(63, 152, 8)],
}
WORKERS = int(os.environ.get("AETHMODULAR_PMF_WORKERS", "2"))


def private():
    value = os.environ.get("AETHMODULAR_PMF_PRIVATE")
    if not value:
        raise SystemExit("Set AETHMODULAR_PMF_PRIVATE to a folder outside the repository (see checks_common.py)")
    path = Path(value).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise SystemExit("AETHMODULAR_PMF_PRIVATE must be outside the repository: it holds laboratory spectra")
    return path


def out():
    path = private() / "checks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sites():
    return sorted(p.name for p in (private() / "prep").iterdir() if (p / "processed_scans.npz").is_file())


def load(site):
    """One prepared site: filter ids, ascending wavenumbers, baseline-corrected spectra, inventory by filter."""
    folder = private() / "prep" / site
    with np.load(folder / "processed_scans.npz") as z:
        ids, wn, y = z["sample_ids"].astype(str), z["wavenumbers"], z["corrected"]
    order = np.argsort(wn)
    inventory = pd.read_csv(folder / "inventory.csv", dtype={"filter_id": str}).set_index("filter_id")
    return ids, wn[order], y[:, order], inventory


def windows(wn):
    """The published wavenumber windows: 4000-2500 and 2300-1520 cm-1."""
    return ((wn >= 2500) & (wn <= 4000)) | ((wn >= 1520) & (wn <= 2300))


def rows(A, Y):
    """Non-negative least squares for every row of Y."""
    return np.stack([nnls(A, y)[0] for y in Y])


def residual(X, fit):
    """Relative residual of each spectrum."""
    return np.sqrt(((X - fit) ** 2).sum(1) / (X**2).sum(1))


def training():
    """The published filters: spectra in the windows, archived GF and K_F, volumes and organic matter."""
    archive = pd.read_csv(FILTERS / "ETAD Factor Contributions .csv", encoding="utf-8-sig")
    archive["date"] = pd.to_datetime(archive.oldDate, format="%m/%d/%Y")
    ids = pd.read_csv(FILTERS / "ETAD Filter ID.csv", encoding="utf-8-sig")
    ids["date"] = pd.to_datetime(ids.oldDate)
    h = archive.merge(ids[["date", "FilterId"]], on="date", how="left")
    if len(h) != len(archive) or h.FilterId.isna().any():
        raise SystemExit("Each archived date must have exactly one filter in ETAD Filter ID.csv")
    scans, wn, y, inventory = load("ETAD")
    at = {k: i for i, k in enumerate(scans)}
    keep = windows(wn)
    K = h[KF].to_numpy()
    return dict(
        ids=h.FilterId.to_numpy(str),
        X=y[[at[k] for k in h.FilterId]][:, keep],
        GF=h[GF].to_numpy(),
        KF=K,
        V=inventory.loc[h.FilterId, "volume_m3"].astype(float).to_numpy(),
        # K_F sums to the measured organic matter to within a few percent, so its total stands in for it
        OM=K.sum(1),
        ok=h.FilterId.to_numpy(str) != FLAT,
        wn=wn[keep],
        blanks={name: y[[at[k] for k in b]][:, keep] for name, b in BLANKS.items()},
    )


def blank_error(blanks, standard_error=True):
    s = blanks.std(0, ddof=1)
    return s / np.sqrt(len(blanks)) if standard_error else s
