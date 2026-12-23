"""Refit one rank under other error models, species and periods, and match the factors: 07_sensitivity.py 5."""

import sys

from pmf_chem import *

k = int(sys.argv[1])
d0 = raw()
d0 = d0[d0["Iron"].notna() & ~d0.index.isin(BAD)]
kf = pd.read_csv(TABLES / "historical_kf_joined.csv", index_col="id")
K = [c for c in kf if c.startswith("K_F")]
KN = ["Sea Salt Mixed", "Wood Burning", "Charcoal", "Polluted Marine", "Fossil Fuel"]
hp = d0[d0["HIPS BC"].notna()]
sNC = [s for s in STRONG if s != "EC (FTIR)"]
sNF = [s for s in STRONG if s not in ("EC (FTIR)", "OC (FTIR)")]
wNI = [s for s in WEAK if s not in ION]
C = {
    "base": (d0, {}),
    "base, HIPS subset": (hp, {}),
    "HIPS BC as reported": (hp, dict(hips="raw")),
    "HIPS linearised 2.26": (hp, dict(hips="lin")),
    "HIPS linearised 1.90": (hp, dict(hips="lin", top=1.9)),
    "HIPS linearised 2.60": (hp, dict(hips="lin", top=2.6)),
    "no EC": (d0, dict(strong=sNC)),
    "no FTIR carbon (EC, OC)": (d0, dict(strong=sNF)),
    "5% proportional error": (d0, dict(frac=0.05)),
    "20% proportional error": (d0, dict(frac=0.2, ftir_frac=0.2)),
    "FTIR error 25%": (d0, dict(ftir_frac=0.25)),
    "MDL substitution (MDL/2, 5/6 MDL)": (d0, dict(censor=True)),
    "ion MDL as printed (ug/m3)": (d0, dict(ion_mdl="air")),
    "XRF sigma x2": (d0, dict(xrfscale=2.0)),
    "no PM2.5 total": (d0, dict(total=False)),
    "no ions": (d0, dict(weak=wNI)),
    "weak species as strong": (d0, dict(strong=STRONG + WEAK, weak=[])),
    "robust loss": (d0, {}),
    "to Jun 2024 only": (d0[d0.date < "2024-07-01"], {}),
    "2023 only (KF year)": (d0[d0.date.dt.year == 2023], {}),
}
b = None
rows = []
prof = []
for nm, (d, kw) in C.items():
    X, U = build(d, **kw)
    x, w = arrays(X, U)
    f = fit(x, w, k, starts=8, seed=5, iters=1500, robust=nm == "robust loss")
    G, H = f["G"][0], f["H"][0]
    g = pd.DataFrame(G, index=X.index)
    h = pd.DataFrame(H, columns=X.columns)
    if b is None:
        b = (g, h)
        o = np.arange(k)
        r = np.ones(k)
    else:
        i = g.index.intersection(b[0].index)
        o, r = match(b[0].loc[i].values, g.loc[i].values)
    g = g[o]
    g.columns = range(k)
    h = h.iloc[o].reset_index(drop=True)
    car = "HIPS" if "HIPS" in h else "EC (FTIR)"
    j = g.join(kf[K], how="inner")
    for a in range(k):
        kc = [j[a].corr(j[q]) for q in K]
        e = dict(
            k=k,
            case=nm,
            n=len(g),
            factor=a + 1,
            r_vs_base=r[a],
            Q=f["Qtrue"][0],
            near=int((f["Q"] < 1.005 * f["Q"][0]).sum()),
        )
        if TOTAL in h:
            e["PM_ug"] = h[TOTAL][a]
            e["PM_share"] = h[TOTAL][a] / h[TOTAL].sum()
        if car in h:
            e["carbon_share"] = h[car][a] / h[car].sum()
            e["carbon_ug"] = h[car][a]
        if "OC (FTIR)" in h:
            e["OC_share"] = h["OC (FTIR)"][a] / h["OC (FTIR)"].sum()
        e["S_share"] = h.Sulfur[a] / h.Sulfur.sum()
        e["K_share"] = h["Potassium (element)"][a] / h["Potassium (element)"].sum()
        e["Si_share"] = h.Silicon[a] / h.Silicon.sum()
        e["Zn_share"] = h.Zinc[a] / h.Zinc.sum()
        e.update({"r_KF_" + q: v for q, v in zip(KN, kc)})
        rows.append(e)
    print(nm, f["Q"][:3].round(0), r.round(2), flush=True)
t = pd.DataFrame(rows)
t.to_csv(TABLES / f"sensitivity_k{k}.csv", index=False)
print(
    t.pivot_table(index="case", columns="factor", values=["r_vs_base", "PM_share", "carbon_share"], sort=False)
    .round(2)
    .to_string()
)
