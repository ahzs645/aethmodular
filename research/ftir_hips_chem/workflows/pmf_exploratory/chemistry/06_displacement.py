"""Displacement at one rank: how far each profile value moves before Q rises by dQ: 06_displacement.py 5 4 15."""

import sys

from pmf_chem import *

k = int(sys.argv[1])
DQ = [float(a) for a in sys.argv[2:]] or [4.0]
b = np.load(TABLES / f"base_k{k}.npz")
G0, H0 = b["G"], b["H"]
d, X, U = data()
x, w = arrays(X, U)
sp = list(X.columns)
sc = x.mean(0)
xs = x / sc
ws = w * sc**2
n, m = x.shape


def disp(tg, fa, js, iters=400):  # tg scaled target of H[fa,js]; G mean of fa held at 1 (exact constraint)
    S = len(tg)
    I = np.arange(S)
    H = np.broadcast_to(H0 / sc, (S, k, m)).copy()
    G = np.broadcast_to(G0, (S, n, k)).copy()
    W = np.broadcast_to(ws, (S, n, m))
    XX = np.broadcast_to(xs, (S, n, m))
    H[I, fa, js] = tg
    for it in range(iters):
        HH = (H[:, :, None, :] * H[:, None, :, :]).reshape(S, k * k, m)
        A = np.matmul(W, HH.transpose(0, 2, 1)).reshape(S, n, k, k)
        B = np.matmul(W * XX, H.transpose(0, 2, 1))
        for _ in range(3):
            for a in range(k):
                den = np.maximum(A[:, :, a, a], 1e-12)
                num = B[:, :, a] - np.einsum("snj,snj->sn", A[:, :, a, :], G) + den * G[:, :, a]
                g = np.maximum(0, num / den)
                c = np.where(fa == a)[0]
                if len(c):
                    dn, nm = den[c], num[c]
                    lo = (nm - dn * n).min(1)
                    hi = nm.max(1)
                    for _b in range(45):
                        mid = (lo + hi) / 2
                        mean = np.maximum(0, (nm - mid[:, None]) / dn).mean(1)
                        up = mean > 1
                        lo = np.where(up, mid, lo)
                        hi = np.where(up, hi, mid)
                    g[c] = np.maximum(0, (nm - ((lo + hi) / 2)[:, None]) / dn)
                G[:, :, a] = g
        GG = (G[:, :, :, None] * G[:, :, None, :]).reshape(S, n, k * k)
        A = np.matmul(W.transpose(0, 2, 1), GG).reshape(S, m, k, k)
        B = np.matmul((W * XX).transpose(0, 2, 1), G)
        Y = H.transpose(0, 2, 1).copy()
        for _ in range(3):
            for a in range(k):
                den = np.maximum(A[:, :, a, a], 1e-12)
                y = np.maximum(0, Y[:, :, a] + (B[:, :, a] - np.einsum("smj,smj->sm", A[:, :, a, :], Y)) / den)
                c = np.where(fa == a)[0]
                y[c, js[c]] = tg[c]
                Y[:, :, a] = y
        H = Y.transpose(0, 2, 1)
    return (((xs - np.matmul(G, H)) ** 2) * ws).sum((1, 2)), G, H


Q0 = (((x - G0 @ H0) ** 2) * w).sum()
key = [
    j
    for j, s in enumerate(sp)
    if s
    in (
        "EC (FTIR)",
        "OC (FTIR)",
        "Sulfur",
        "Potassium (element)",
        "Calcium (element)",
        "Silicon",
        "Iron",
        "Zinc",
        "Chlorine",
        TOTAL,
    )
]
FA, JS = np.meshgrid(range(k), key, indexing="ij")
fa = np.tile(FA.ravel(), 2)
js = np.tile(JS.ravel(), 2)
sgn = np.r_[-np.ones(FA.size), np.ones(FA.size)]
h = H0[fa, js] / sc[js]
print("k", k, "Q0", Q0, "runs", len(fa), flush=True)
rows = []
for dq in DQ:
    lo = np.zeros(len(fa))
    hi = np.where(sgn < 0, h, np.maximum(1.2 - h, 0.3))  # displacement size bounds, scaled units
    for s in range(8):
        mid = (lo + hi) / 2 if s else hi
        q, G, H = disp(np.maximum(0, h + sgn * mid), fa, js, 250)
        same = np.array([np.all(np.corrcoef(G[i].T, G0.T)[:k, k:].argmax(1) == np.arange(k)) for i in range(len(fa))])
        ok = (
            (q - Q0) <= dq
        ) & same  # a swapped solution is a relabelled base solution, not an admissible displacement
        if s == 0:
            full = ok.copy()
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
        hi = np.where(full, np.maximum(hi, lo), hi)
    q, G, H = disp(np.maximum(0, h + sgn * lo), fa, js, 250)
    sw = 0
    swl = []
    for i in range(len(fa)):
        c = np.corrcoef(G[i].T, G0.T)[:k, k:]
        bad = np.any(c.argmax(1) != np.arange(k))
        sw += bad
        swl.append(bad)
    v = (h + sgn * lo) * sc[js]
    t = pd.DataFrame(
        dict(
            k=k,
            dQmax=dq,
            factor=fa + 1,
            species=[sp[j] for j in js],
            side=np.where(sgn < 0, "min", "max"),
            value=np.maximum(0, v),
            base=H0[fa, js],
            total=H0.sum(0)[js],
            swap=swl,
        )
    )
    rows.append(t)
    print("dQmax", dq, "min dQ found", (q - Q0).min().round(2), "swaps", sw, "of", len(fa), flush=True)
r = pd.concat(rows)
r.to_csv(TABLES / f"disp_k{k}.csv", index=False)
p = r[r.dQmax == DQ[0]].pivot_table(index=["factor", "species"], columns="side", values="value")
p["base"] = [H0[f - 1, sp.index(s)] for f, s in p.index]
p["pct_lo"] = 100 * p["min"] / [H0[:, sp.index(s)].sum() for f, s in p.index]
p["pct_hi"] = 100 * p["max"] / [H0[:, sp.index(s)].sum() for f, s in p.index]
print(p.round(2).unstack(0)[["pct_lo", "pct_hi"]].to_string())
