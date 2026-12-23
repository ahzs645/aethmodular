"""Profiles, months and correlation with the published factors at the ranks given: 04_profiles.py 4 5 6."""

import sys

from pmf_chem import *

np.set_printoptions(linewidth=200)
d, X, U = data()
x, w = arrays(X, U)
sp = list(X.columns)
kf = pd.read_csv(TABLES / "historical_kf_joined.csv", index_col="id")
K = [c for c in kf if c.startswith("K_F")]
N = ["SeaSalt", "Wood", "Charcoal", "PollMar", "Fossil"]
for k in map(int, sys.argv[1:]):
    f = fit(x, w, k, starts=16, seed=2, iters=2500)
    G, H = f["G"][0], f["H"][0]
    pct = pd.DataFrame(100 * H / H.sum(0), columns=sp, index=[f"F{i + 1}" for i in range(k)]).T.round(0).astype(int)
    print("k", k, "Q", f["Q"][:6].round(0))
    print(pct.T.to_string())
    print("PM ug/m3", H[:, -1].round(2), "EC", H[:, 0].round(2), "OC", H[:, 1].round(2), "S", H[:, 2].round(2))
    g = pd.DataFrame(G, index=X.index, columns=pct.columns)
    mo = g.groupby(d.date.dt.month).mean().round(1)
    print(mo.T.to_string())
    c = g.join(kf[K], how="inner")
    C = c.corr(method="pearson").loc[g.columns, K]
    C.columns = N
    print(C.round(2).to_string())
