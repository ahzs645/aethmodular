"""Block bootstrap (100 resamples of 6 filters in a row) at one rank: 05_bootstrap.py 5. Saves the base fit that 06, 09 and 11 use."""

import sys

from pmf_chem import *

k = int(sys.argv[1])
B = 100
NS = 3
d, X, U = data()
x, w = arrays(X, U)
sp = list(X.columns)
f = fit(x, w, k, starts=20, seed=3, iters=6000, tol=1e-9)
G0, H0 = f["G"][0], f["H"][0]
print(k, "base Q", f["Q"][:3], f["it"], f["conv"])
np.savez(TABLES / f"base_k{k}.npz", G=G0, H=H0, Q=f["Q"], ids=np.array(X.index, str), species=np.array(sp, str))
rng = np.random.default_rng(11)
n = len(x)
L = 6
idx = np.stack(
    [np.concatenate([np.arange(s, s + L) % n for s in rng.integers(0, n, n // L + 1)])[:n] for _ in range(B)]
)
xx = np.repeat(x[idx], NS, 0)
ww = np.repeat(w[idx], NS, 0)
# batched over resamples x starts, no sorting: call the solver in chunks of one resample group
out = []
cnt = np.zeros((k, k + 1), int)
rs = []
for c in range(0, B, 10):
    for b in range(c, min(c + 10, B)):
        g = fit(x[idx[b]], w[idx[b]], k, starts=NS, seed=100 + b, iters=700, tol=1e-6)
        Gb, Hb = g["G"][0], g["H"][0]
        cc = np.corrcoef(Gb.T, G0[idx[b]].T)[:k, k:]
        best = cc.argmax(1)
        mapped = []
        # EPA style: count, for each base factor, resamples in which exactly one bootstrap factor maps to it
        for a in range(k):
            m = [q for q in range(k) if best[q] == a and cc[q, a] >= 0.6]
            if len(m) == 1:
                cnt[a, a] += 1
                out.append((b, a, *Hb[m[0]]))
        rs.append(cc.max(1).min())
o = pd.DataFrame(out, columns=["rep", "factor"] + sp)
o.to_csv(TABLES / f"bootstrap_k{k}.csv", index=False)
print("k", k, "mapped of", B, [int(cnt[a, a]) for a in range(k)])
rows = []
for a in range(k):
    z = o[o.factor == a]
    for j, s in enumerate(sp):
        rows.append((k, a + 1, s, H0[a, j], *np.percentile(z[s], [5, 50, 95]), 100 * H0[a, j] / H0[:, j].sum()))
pd.DataFrame(rows, columns=["k", "factor", "species", "base", "bs05", "bs50", "bs95", "pct_of_species"]).to_csv(
    TABLES / f"bootstrap_summary_k{k}.csv", index=False
)
for a in range(k):
    z = o[o.factor == a]
    print(
        "F",
        a + 1,
        "PM",
        H0[a, -1].round(2),
        np.percentile(z[TOTAL], [5, 95]).round(2),
        "EC",
        H0[a, 0].round(2),
        np.percentile(z["EC (FTIR)"], [5, 95]).round(2),
    )
