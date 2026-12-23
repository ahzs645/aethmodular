"""Score filters with the recovered factors held fixed, in sample and in five held-out blocks of dates.

Writes model_v1.npz (private), which 05 to 08 read. `aeth pmf published-build` makes the supported version
of this model; this script adds the block test and the comparison of weightings.
"""

from checks_common import *

t = training()
ok = t["ok"]
X, G, K, V = t["X"][ok], t["GF"][ok], t["KF"][ok], t["V"][ok]
k = np.load(out() / "recovered_F.npz")["k"]
se = blank_error(t["blanks"]["A"])


def recover(X, G):
    return rows(G, X.T).T


def score(X, F, u, V):
    return rows((F / u).T, X / u) * k / V[:, None]


F = recover(X, G)
fold = np.arange(len(X)) * 5 // len(X)
np.set_printoptions(precision=3, suppress=True)
for name, u in (("unweighted", np.ones(X.shape[1])), ("blank standard error", se)):
    held = np.zeros_like(K)
    for f in range(5):
        test = fold == f
        held[test] = score(X[test], recover(X[~test], G[~test]), u, V[test])
    for label, Q in (("in sample", score(X, F, u, V)), ("held-out blocks", held)):
        r = np.array([np.corrcoef(Q[:, i], K[:, i])[0, 1] for i in range(5)])
        print(name, "|", label, "| r", r, "bias", Q.sum(0) / K.sum(0) - 1,
              "| same dominant factor %.2f" % (Q.argmax(1) == K.argmax(1)).mean())  # fmt: skip
np.savez(out() / "model_v1.npz", F=F, K=k, wn=t["wn"], se=se)
