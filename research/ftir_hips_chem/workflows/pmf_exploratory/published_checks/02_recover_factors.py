"""What the archived columns are: K_F against GF and volume, and the factor spectra that GF implies.

Leaves out ETAD-0037-5, whose archived scan is flat. Writes recovered_F.npz (factor spectra from laboratory data: private).
"""

from checks_common import *

t = training()
ok = t["ok"]
X, V, G = t["X"][ok], t["V"][ok], t["GF"][ok]
k = t["KF"][ok] * V[:, None] / np.where(G > 0, G, np.nan)
print("K_F x volume / GF, median by factor", np.nanmedian(k, 0).round(1))
print("  relative sd", (np.nanstd(k, 0) / np.nanmean(k, 0)).round(4))
print("GF row sums", G.sum(1).min().round(3), "to", G.sum(1).max().round(3))


def recover(Y):
    F = rows(G, Y.T).T
    return 1 - ((Y - G @ F) ** 2).sum() / (Y**2).sum(), F


print("uncentred R2, absorbance per m3  %.4f" % recover(X / V[:, None])[0])
r2, F = recover(X)
print("uncentred R2, absorbance per filter  %.4f" % r2)
print("total absorbance against the GF sum, r = %.3f" % np.corrcoef(X.sum(1), G.sum(1))[0, 1])
rel = residual(X, G @ F)
print("largest relative residuals", np.sort(rel)[:-6:-1].round(2))
np.savez(out() / "recovered_F.npz", F=F, wn=t["wn"], k=np.nanmedian(k, 0), ids=t["ids"])
