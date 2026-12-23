"""Ways to score later filters (five factors): fixed profiles, effective variance, a bounded refit, random forest, ridge."""

from pmf_chem import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

k = 5
clean = [s for s in WEAK if s not in ION]
d, X, U = data(weak=clean)
X = X.copy()
m0 = X.columns.get_loc("Manganese")
x, w = arrays(X, U)
drift_from = "2025-09-01"
w2 = w.copy()
w2[(d.date >= drift_from).values, m0] = 0  # Mn masked after the Mn/Fe step
sp = list(X.columns)
pm = sp.index(TOTAL)
n, m = x.shape
A = fit(x, w2, k, starts=12, seed=1, iters=4000, tol=1e-8)
Ga, Ha = A["G"][0], A["H"][0]
nm = ["Combustion", "Sulfate", "Zn-Pb", "Dust", "Ca-Cl"]
key = ["EC (FTIR)", "Sulfur", "Zinc", "Aluminum", "Chlorine"]
o = [int((Ha / Ha.sum(0))[:, sp.index(q)].argmax()) for q in key]
assert len(set(o)) == 5
Ga, Ha = Ga[:, o], Ha[o]
full = Ga * Ha[:, pm]
rows = []


def score(tag, cut, te, P_):
    for a in range(k):
        F, Q = full[te, a], P_[:, a]
        rows.append(
            dict(
                method=tag,
                cut=cut,
                n_test=te.sum(),
                factor=nm[a],
                r=np.corrcoef(F, Q)[0, 1],
                slope=np.polyfit(F, Q, 1)[0],
                bias_pct=100 * (Q.mean() / F.mean() - 1),
                nrmse=np.sqrt(((F - Q) ** 2).mean()) / F.mean(),
            )
        )


def bounded(
    xx, ww, H0, aval, it=400
):  # refit G and H with H within +-aval of H0 in units of G-mean on the reference scale
    H = H0.copy()
    G = project(xx, ww, H)
    for _ in range(it):
        for j in range(m):
            Aj = (G * ww[:, j : j + 1]).T @ G
            bj = (G * ww[:, j : j + 1]).T @ xx[:, j]
            h = H[:, j]
            for __ in range(5):
                for a in range(k):
                    if Aj[a, a] > 0:
                        h[a] = np.clip(
                            h[a] + (bj[a] - Aj[a] @ h) / Aj[a, a], (1 - aval) * H0[a, j], (1 + aval) * H0[a, j]
                        )
        G = project(xx, ww, H, iters=15)
    return G, H


for cut in ["2024-01-01", "2024-07-01", "2025-01-01"]:
    tr = (d.date < cut).values
    te = ~tr
    T = fit(x[tr], w2[tr], k, starts=12, seed=2, iters=4000, tol=1e-8)
    Ht = T["H"][0]
    o1, cs = matchH(Ha, Ht)
    Ht = Ht[o1]
    Gt = project(x[tr], w2[tr], Ht)
    Gp = project(x[te], w2[te], Ht)
    score("fixed profiles", cut, te, Gp * Ht[:, pm])
    Gm = project(x[te], w[te], Ht)
    score("fixed profiles, Mn step not masked", cut, te, Gm * Ht[:, pm])
    # bootstrap profile sd -> effective variance
    rng = np.random.default_rng(3)
    I = np.where(tr)[0]
    Hb = []
    for b in range(40):
        q = np.concatenate([np.arange(s, s + 6) % len(I) for s in rng.integers(0, len(I), len(I) // 6 + 1)])[: len(I)]
        f = fit(x[I[q]], w2[I[q]], k, starts=1, H0=Ht, iters=300, tol=1e-6)
        oo, _ = matchH(Ht, f["H"][0])
        Hb.append(f["H"][0][oo])
    Hb = np.array(Hb)
    sH = Hb.std(0)
    Ge = Gp.copy()
    for _ in range(6):
        v = np.where(w2[te] > 0, 1 / np.where(w2[te] > 0, w2[te], 1), 0) + (Ge**2) @ (sH**2)
        we = np.where(w2[te] > 0, 1 / v, 0)
        Ge = project(x[te], we, Ht)
    score("effective variance (CMB style)", cut, te, Ge * Ht[:, pm])
    # contribution uncertainty: measurement (WLS covariance) + profile (bootstrap)
    Cb = np.array([project(x[te], w2[te], h) * h[:, pm] for h in Hb])
    sm = np.array([np.sqrt(np.diag(np.linalg.pinv((Ht * w2[te][i]) @ Ht.T))) for i in range(te.sum())]) * Ht[:, pm]
    tot = np.sqrt(sm**2 + Cb.std(0) ** 2)
    cov = (np.abs(full[te] - Gp * Ht[:, pm]) < 1.96 * tot).mean(0)
    print(
        cut,
        "cos train vs full",
        cs.round(2),
        "median rel unc",
        np.round(np.median(tot, 0) / full[te].mean(0), 2),
        "coverage of full refit by 95%",
        cov.round(2),
    )
    if cut == "2024-07-01":
        pd.DataFrame(np.c_[Gp * Ht[:, pm], tot], index=d.index[te], columns=nm + [f"{q}_u" for q in nm]).to_csv(
            TABLES / "projected_with_uncertainty_2024-07-01.csv"
        )
    for av in (0.2, 0.5):
        Gc, Hc = bounded(np.r_[x[tr], x[te]], np.r_[w2[tr], w2[te]], Ht, av, 60)
        score(f"bounded refit of all filters (a={av})", cut, te, (Gc * Hc[:, pm])[tr.sum() :])
    xi = np.where(w2 > 0, x, np.median(x[tr], 0))
    Y = Gt * Ht[:, pm]
    use = [j for j in range(m) if j not in (pm, m0)]
    rf = RandomForestRegressor(400, min_samples_leaf=3, random_state=0, n_jobs=1).fit(xi[tr][:, use], Y)
    score("random forest on PMF contributions", cut, te, rf.predict(xi[te][:, use]))
    rd = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))).fit(xi[tr][:, use], Y)
    score("ridge on PMF contributions", cut, te, np.maximum(0, rd.predict(xi[te][:, use])))
    r = (x - project(x, w2, Ht) @ Ht) * np.sqrt(w2)
    c = [j for j in range(m) if j != pm]
    q = (r[:, c] ** 2).sum(1) / ((w2[:, c] > 0).sum(1) - k)
    L = np.percentile(q[tr], 97.5)
    print(
        "   reduced chi2 train",
        np.median(q[tr]).round(2),
        "test",
        np.median(q[te]).round(2),
        "limit",
        L.round(2),
        "test flagged",
        (q[te] > L).mean().round(2),
    )
t = pd.DataFrame(rows)
t.to_csv(TABLES / "pathway_comparison.csv", index=False)
print(
    t.pivot_table(index=["cut", "method"], columns="factor", values=["r", "bias_pct", "nrmse"], sort=False)
    .round(2)
    .to_string()
)
