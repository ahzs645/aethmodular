"""Freeze profiles on the filters before a date, score the later ones and compare with a full refit.

    08_project_later_filters.py 5 2024-07-01 [noions]

Also predicts each species left out of the scoring, and the mean residual by quarter.
"""

import sys

from pmf_chem import *
from scipy.stats import spearmanr

k = int(sys.argv[1])
cut = sys.argv[2]
noion = len(sys.argv) > 3
d, X, U = data(**({"weak": [s for s in WEAK if s not in ION]} if noion else {}))
x, w = arrays(X, U)
sp = list(X.columns)
m = len(sp)
tag = f"k{k}_{cut}" + ("_noions" if noion else "")
tr = (d.date < cut).values
te = ~tr
print(tag, "train", tr.sum(), "test", te.sum())
A = fit(x, w, k, starts=12, seed=1, iters=4000, tol=1e-8)
T = fit(x[tr], w[tr], k, starts=12, seed=2, iters=4000, tol=1e-8)
E = fit(x[te], w[te], k, starts=12, seed=3, iters=2500)
Ha, Ga, Ht = A["H"][0], A["G"][0], T["H"][0]
oh, ch = matchH(Ha, Ht)
Gp = project(x, w, Ht)
o, _ = match(Ga[tr], Gp[tr])
Ht = Ht[o]
Gp = Gp[:, o]
oe, ce = matchH(Ha, E["H"][0])
_, cs = matchH(Ha, Ht)
pm = sp.index(TOTAL)
rows = []
for a in range(k):
    full = Ga[:, a] * Ha[a, pm]
    pr = Gp[:, a] * Ht[a, pm]
    F, Q = full[te], pr[te]
    rows.append(
        dict(
            run=tag,
            factor=a + 1,
            main="+".join([sp[j][:8] for j in np.argsort(-(Ha / Ha.sum(0))[a])[:3]]),
            r_test=np.corrcoef(F, Q)[0, 1],
            rho_test=spearmanr(F, Q)[0],
            slope=np.polyfit(F, Q, 1)[0],
            mean_full=F.mean(),
            mean_proj=Q.mean(),
            bias_pct=100 * (Q.mean() / F.mean() - 1),
            rmse=np.sqrt(((F - Q) ** 2).mean()),
            cos_train_vs_full=cs[a],
            cos_testonly_vs_full=ce[a],
        )
    )
t = pd.DataFrame(rows)
print(t.round(2).to_string())
t.to_csv(TABLES / f"projection_{tag}.csv", index=False)
r = (x - Gp @ Ht) * np.sqrt(w)
core = [j for j in range(m) if j != pm]
q = (r[:, core] ** 2).sum(1)
lim = np.percentile(q[tr], 97.5)
rf = (x - Ga @ Ha) * np.sqrt(w)
qf = (rf[:, core] ** 2).sum(1)
print(
    "chi2/species train median",
    np.median(q[tr]).round(2),
    "test",
    np.median(q[te]).round(2),
    "full-refit test",
    np.median(qf[te]).round(2),
    "| train 97.5 pct",
    lim.round(1),
    "test over",
    (q[te] > lim).mean().round(2),
    "nominal chi2 97.5 dof",
    m - 1 - k,
)
# leave-one-species-out prediction on held-out filters
out = []
for j in core:
    wj = w.copy()
    wj[:, j] = 0
    Gj = project(x[te], wj[te], Ht)
    p = Gj @ Ht[:, j]
    ok = w[te][:, j] > 0
    y = x[te][ok, j]
    p = p[ok]
    fr = (Gp @ Ht)[te][ok, j]
    out.append(
        dict(
            run=tag,
            species=sp[j],
            n=ok.sum(),
            r_loso=np.corrcoef(y, p)[0, 1],
            ratio_loso=np.median(p) / np.median(y),
            nrmse_loso=np.sqrt(((p - y) ** 2).mean()) / y.mean(),
            nmae_mean_baseline=np.sqrt(((x[tr][w[tr][:, j] > 0, j].mean() - y) ** 2).mean()) / y.mean(),
            r_insample=np.corrcoef(y, fr)[0, 1],
            mean_scaled_resid=r[te][ok, j].mean(),
            mean_scaled_resid_train=r[tr][w[tr][:, j] > 0, j].mean(),
        )
    )
s = pd.DataFrame(out)
print(s.round(2).to_string())
s.to_csv(TABLES / f"loso_{tag}.csv", index=False)
# drift by quarter: mean scaled residual (signed) per species
rr = pd.DataFrame(np.where(w > 0, r, np.nan), columns=sp, index=d.date.dt.to_period("Q").astype(str))
dq = rr.groupby(level=0).mean()
dq["chi2_med"] = pd.Series(q, index=rr.index).groupby(level=0).median()
dq["n"] = rr.groupby(level=0).size()
dq.to_csv(TABLES / f"drift_{tag}.csv")
print(dq.round(1).T.to_string())
z = pd.DataFrame(Gp * Ht[:, pm], index=d.index, columns=[f"F{a + 1}_proj" for a in range(k)]).join(
    pd.DataFrame(Ga * Ha[:, pm], index=d.index, columns=[f"F{a + 1}_full" for a in range(k)])
)
z.insert(0, "date", d.date)
z["heldout"] = te
z["chi2"] = q
z["flag"] = q > lim
z["PM_obs"] = x[:, pm]
z["PM_unexplained"] = x[:, pm] - (Gp @ Ht)[:, pm]
z.to_csv(TABLES / f"contributions_{tag}.csv")
# collinearity: condition number of weighted profiles and pairwise cosine
W = Ht[:, core] * np.sqrt(np.median(w[:, core], 0))
Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
print("condition number", np.linalg.cond(Wn.T).round(1), "max cosine", (np.abs(Wn @ Wn.T) - np.eye(k)).max().round(2))
