"""Exploratory weighted non-negative factorisation (the PMF objective) of the Addis Ababa chemistry.

Q = sum(((X - GF) / U)^2) with G >= 0 and F >= 0, many random starts at once; an optional loss reduces
the weight of scaled residuals above 4. This is not EPA PMF5 or ME-2, and it is not the published
Addis PMF, which factors FTIR spectra. See ../README.md.
"""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from aethmodular_cli.env import load_repo_env

load_repo_env()
DATA = ROOT / "gallery/app/public/data"
# every table and figure goes here (gitignored); set the variable to use another folder
TABLES = Path(
    os.environ.get("AETHMODULAR_PMF_OUTPUT")
    or ROOT / "research/ftir_hips_chem/output/tables/pmf_exploratory/chemistry"
).expanduser()
TABLES.mkdir(parents=True, exist_ok=True)
AREA = 3.53  # cm2 of deposit


def reference():
    """Every filter of the public SPARTAN reference the gallery commits."""
    return pd.DataFrame(json.loads((DATA / "spartan_reference.json").read_text())["rows"])


def raw(site="ETAD"):
    d = reference().query("code == @site").set_index("id").sort_values("date")
    d["date"] = pd.to_datetime(d.date)
    return d


# XRF 1-sigma UNC and MDL, printed "ng/m3" by SPARTAN but ug/cm2 in fact (see 02_uncertainty_units.py)
XRF = dict(
    Sulfur=(0.0131, 0.0080),
    Chlorine=(0.0750, 0.0456),
    Aluminum=(0.0190, 0.0115),
    Silicon=(0.0536, 0.0326),
    Titanium=(0.0032, 0.0020),
    Manganese=(0.0074, 0.0045),
    Iron=(0.0160, 0.0098),
    Zinc=(0.0100, 0.0061),
    Lead=(0.0029, 0.0018),
    Rubidium=(0.0020, 0.0012),
    Strontium=(0.0032, 0.0020),
    Vanadium=(0.0004, 0.0002),
    Arsenic=(0.0016, 0.0010),
    Selenium=(0.0005, 0.0003),
    Copper=(0.0247, 0.0150),
    Nickel=(0.0068, 0.0042),
    Chromium=(0.0037, 0.0023),
)
XRF.update(
    {
        "Calcium (element)": (0.0321, 0.0195),
        "Potassium (element)": (0.0424, 0.0258),
        "Sodium (element)": (0.1638, 0.0996),
        "Magnesium (element)": (0.1634, 0.0993),
    }
)
ION = dict(Nitrate=1.2016, Ammonium=0.3186, Potassium=0.3005, Sulfate=0.2256, Calcium=1.8345, Sodium=0.4828)
FTIR = {"EC (FTIR)": 0.414, "OC (FTIR)": 0.862}
STRONG = [
    "EC (FTIR)",
    "OC (FTIR)",
    "Sulfur",
    "Potassium (element)",
    "Calcium (element)",
    "Silicon",
    "Aluminum",
    "Titanium",
    "Iron",
    "Manganese",
    "Zinc",
    "Chlorine",
]
WEAK = ["Lead", "Rubidium", "Strontium", "Sodium (element)", "Nitrate", "Ammonium", "Arsenic", "Selenium"]
TOTAL = "PM2.5 mass"


def linearised(d, top=2.2596):
    tau = d["HIPS BC"] * 10 * d["Sampled volume"] / (100 * AREA)
    return (d["HIPS BC"] / (1 - tau / top)).where(tau < 0.98 * top), tau


def build(
    d,
    strong=STRONG,
    weak=WEAK,
    frac=0.10,
    ftir_frac=0.15,
    censor=False,
    ion_mdl="filter",
    total=True,
    weakf=3.0,
    hips=None,
    top=2.2596,
    xrfscale=1.0,
):
    sp = list(strong) + list(weak)
    X = pd.DataFrame(index=d.index)
    U = pd.DataFrame(index=d.index)
    V = d["Sampled volume"]
    if hips:
        sp = [("HIPS" if s == "EC (FTIR)" else s) for s in sp]
    for s in sp:
        if s == "HIPS":
            if hips == "raw":
                c = d["HIPS BC"].copy()
                u = np.sqrt((frac * c) ** 2 + (d["HIPS Fabs uncertainty"] / 10) ** 2)
            else:
                c, tau = linearised(d, top)
                f = c / d["HIPS BC"]
                u = np.sqrt((frac * c) ** 2 + (f**2 * d["HIPS Fabs uncertainty"] / 10) ** 2)
        else:
            c = d[s].astype(float)
            if s in XRF:
                mdl = XRF[s][0] * AREA / V * xrfscale
                add = XRF[s][1] * AREA / V * xrfscale
                fr = frac
            elif s in ION:
                mdl = ION[s] / (V if ion_mdl == "filter" else 1.0)
                add = mdl / 3
                fr = frac
            else:
                mdl = pd.Series(FTIR[s], d.index)
                add = mdl / 3
                fr = ftir_frac
            u = np.sqrt((fr * c.clip(lower=0)) ** 2 + add**2)
            if censor:
                b = c < mdl
                c = c.where(~b, mdl / 2)
                u = u.where(~b, 5 / 6 * mdl)
        if s in weak:
            u = u * weakf
        X[s] = c
        U[s] = u
    if total:
        X[TOTAL] = d[TOTAL]
        U[TOTAL] = 3 * np.sqrt((0.1 * d[TOTAL]) ** 2 + 1.0)
    return X, U


BAD = ["ETAD-0158", "ETAD-0037"]  # documented hole; flat spectrum (FTIR values invalid)


def data(**k):
    d = raw()
    d = d[d["Iron"].notna() & ~d.index.isin(BAD)]
    X, U = build(d, **k)
    return d, X, U


def arrays(X, U):
    x = X.values.astype(float)
    u = U.values.astype(float)
    ok = np.isfinite(x) & np.isfinite(u)
    return np.where(ok, x, 0), np.where(ok, 1 / np.where(ok, u, 1) ** 2, 0)


def _nn(A, b, Y, sweeps):  # min over Y>=0 rows: A (...,k,k), b (...,k)
    k = b.shape[-1]
    for _ in range(sweeps):
        for a in range(k):
            den = A[..., a, a]
            g = b[..., a] - np.einsum("...j,...j->...", A[..., a, :], Y)
            Y[..., a] = np.maximum(0, Y[..., a] + g / np.maximum(den, 1e-30))
    return Y


def nnls_g(x, w, H, G, sweeps):
    S, k, m = H.shape
    HH = (H[:, :, None, :] * H[:, None, :, :]).reshape(S, k * k, m)
    A = np.matmul(w, HH.transpose(0, 2, 1)).reshape(S, -1, k, k)
    b = np.matmul(w * x, H.transpose(0, 2, 1))
    return _nn(A, b, G, sweeps)


def rob(x, w0, G, H, delta=4.0):
    r = np.abs(x - np.matmul(G, H)) * np.sqrt(w0)
    return w0 * np.minimum(1, delta / np.maximum(r, 1e-12))


def fit(x, w, k, starts=20, seed=0, iters=3000, tol=1e-7, robust=False, H0=None, sweeps=4):
    """x,w: n x m (or S x n x m). Returns dict of arrays over starts sorted by Q."""
    rng = np.random.default_rng(seed)
    if x.ndim == 2:
        x = np.broadcast_to(x, (starts,) + x.shape)
        w = np.broadcast_to(w, x.shape)
    S, n, m = x.shape
    sc = np.nanmean(x[0], 0)
    sc = np.where(sc > 0, sc, np.abs(x[0]).max(0) + 1e-12)
    xs = x / sc
    ws = w * sc**2
    H = np.broadcast_to(H0 / sc, (S, k, m)).copy() if H0 is not None else rng.gamma(1.0, 1.0, (S, k, m)) / k
    G = np.ones((S, n, k)) if H0 is not None else rng.gamma(2.0, 0.5, (S, n, k))
    last = None
    done = False
    for it in range(iters):
        W = rob(xs, ws, G, H) if robust and it > 20 else ws
        G = nnls_g(xs, W, H, G, sweeps)
        H = nnls_g(
            xs.transpose(0, 2, 1), W.transpose(0, 2, 1), G.transpose(0, 2, 1), H.transpose(0, 2, 1).copy(), sweeps
        ).transpose(0, 2, 1)
        gm = G.mean(1)
        gm = np.where(gm > 0, gm, 1)
        G = G / gm[:, None, :]
        H = H * gm[:, :, None]
        if it % 50 == 49:
            r2 = (xs - np.matmul(G, H)) ** 2 * ws
            q = (np.where(r2 > 16, 8 * np.sqrt(r2) - 16, r2) if robust else r2).sum((1, 2))
            if last is not None and np.all(np.abs(last - q) < tol * q):
                done = True
                break
            last = q
    r = (xs - np.matmul(G, H)) * np.sqrt(ws)
    qt = (r**2).sum((1, 2))
    o = np.argsort(q)
    return dict(G=G[o], H=(H * sc)[o], Q=q[o], Qtrue=qt[o], r=r[o], it=it + 1, conv=done)


def project(x, w, H, robust=False, iters=300):
    G = np.ones((1, x.shape[0], H.shape[0]))
    sc = np.abs(x).mean(0) + 1e-12
    xs = (x / sc)[None]
    ws = (w * sc**2)[None]
    Hs = (H / sc)[None]
    for i in range(iters):
        W = rob(xs, ws, G, Hs) if robust and i > 5 else ws
        Gn = nnls_g(xs, W, Hs, G.copy(), 10)
        if np.abs(Gn - G).max() < 1e-9:
            G = Gn
            break
        G = Gn
    return G[0]


def match(Ga, Gb):  # correlate contribution columns, returns perm of b to a, r
    k = Ga.shape[1]
    c = np.corrcoef(Ga.T, Gb.T)[:k, k:]
    c = np.nan_to_num(c, nan=-1)
    i, j = linear_sum_assignment(-c)
    return j, c[i, j]


def matchH(Ha, Hb):
    s = Ha.sum(0) + 1e-12
    a = Ha / s
    b = Hb / s
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    c = a @ b.T
    i, j = linear_sum_assignment(-c)
    return j, c[i, j]
