"""Write X and U as CSV for `aeth pmf fit` (all filters, before and after 1 July 2024).

Missing cells get the species median with an uncertainty 1,000 times larger, because that reader has no mask.
"""

from pmf_chem import *

OUT = TABLES / "cli_inputs"
OUT.mkdir(exist_ok=True)
d, X, U = data()
med = X.median()
X2 = X.fillna(med)
U2 = U.copy()
for c in X:
    m = X[c].isna()
    U2.loc[m, c] = 1e3 * med[c]  # weight ~0 for missing: the repo reader has no missing mask
X2.index.name = U2.index.name = "id"
tr = d.date < "2024-07-01"
for t, m in (("all", tr | True), ("train", tr), ("test", ~tr)):
    X2[m].to_csv(OUT / f"X_{t}.csv", float_format="%.10g")
    U2[m].to_csv(OUT / f"U_{t}.csv", float_format="%.10g")
