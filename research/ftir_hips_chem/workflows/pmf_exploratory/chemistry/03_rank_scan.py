"""Signal-to-noise of each species, and the fit at 2 to 9 factors (40 random starts each)."""

from pmf_chem import *
import time

d, X, U = data()
print(X.shape, d.date.min(), d.date.max())
allsp = [s for s in XRF] + ["Nitrate", "Ammonium", "EC (FTIR)", "OC (FTIR)"]
X1, U1 = build(d, strong=allsp, weak=[], total=False)
V = d["Sampled volume"]
t = pd.DataFrame(index=allsp)
t["n"] = X1.notna().sum()
t["median_ug_m3"] = X1.median()
t["sigma_add"] = U1.min()
t["MDL_ug_m3"] = [
    (XRF[s][0] * AREA / V).median() if s in XRF else (ION[s] / V).median() if s in ION else FTIR[s] for s in allsp
]
t["pct_below_MDL"] = [100 * (X1[s] < t.MDL_ug_m3[s]).mean() for s in allsp]
t["SN_epa"] = ((X1 - U1) / U1).where(X1 > U1, 0).mean()
t["role"] = ["strong" if s in STRONG else "weak" if s in WEAK else "excluded" for s in allsp]
print(t.sort_values("SN_epa").round(4).to_string())
t.to_csv(TABLES / "species_screen.csv")
x, w = arrays(X, U)
m0 = len(X.columns) - 1
rows = []
for k in range(2, 10):
    t0 = time.time()
    f = fit(x, w, k, starts=40, seed=1, iters=2500)
    r = f["r"][:, :, :m0]
    q = (r**2).sum((1, 2))
    n = x.shape[0]
    nstr = len(STRONG)
    qe = (w[:, :m0] > 0).sum() - k * (n + m0)
    qs = (r[0][:, :nstr] ** 2).sum()
    qes = n * nstr - k * (n + nstr)
    near = np.sum(f["Q"] < f["Q"][0] * 1.005)
    cors = [match(f["G"][0], f["G"][i])[1].min() for i in range(1, min(40, max(2, near)))]
    rows.append(
        dict(
            k=k,
            Q=q[0],
            Qexp=qe,
            ratio=q[0] / qe,
            ratio_strong=qs / qes,
            frac_gt3=(np.abs(r[0]) > 3).mean(),
            n_within_0p5pct=near,
            min_r_among_near=min(cors),
            it=f["it"],
            conv=f["conv"],
            sec=time.time() - t0,
        )
    )
    print({a: (round(float(b), 3)) for a, b in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(TABLES / "rank_scan.csv", index=False)
