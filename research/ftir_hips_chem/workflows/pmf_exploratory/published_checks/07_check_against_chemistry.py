"""Do the scores follow chemistry they did not use? Rank correlations with the public SPARTAN measurements.

Reads network_scores.csv from 06 and the gallery's committed SPARTAN reference.
"""

import json

from checks_common import *

SPECIES = ["EC (FTIR)", "OC (FTIR)", "Sulfate", "Sulfur", "Ammonium", "Nitrate", "Potassium", "Potassium (element)",
           "Sodium (element)", "Chlorine", "Silicon", "Calcium (element)", "Zinc"]  # fmt: skip
a = pd.read_csv(out() / "network_scores.csv").query("status == 'eligible'")
published = set(np.load(out() / "recovered_F.npz")["ids"])
limit = a[a.filter_id.isin(published - {FLAT})].rel.quantile(0.95)
reference = pd.DataFrame(json.loads((ROOT / "gallery/app/public/data/spartan_reference.json").read_text())["rows"])
a["id"] = a.filter_id.str.rsplit("-", n=1).str[0]
m = a.merge(reference[["id", *SPECIES]], on="id")
groups = [("ETAD, published 102", m[m.filter_id.isin(published)]),
          ("ETAD, other", m[(m.site == "ETAD") & ~m.filter_id.isin(published)])]  # fmt: skip
groups += [(s, m[m.site == s]) for s in ("ETBI", "INDH", "CHTS", "USPA")]
for name, g in groups:
    v = g.dropna(subset=["OC (FTIR)"])
    if len(v) < 3:
        continue
    high = v[v["OC (FTIR)"] > 0.3]
    print(f"\n{name}: n {len(v)}, scored organic matter against FTIR OC r {v.OM.corr(v['OC (FTIR)']):.2f},",
          f"median ratio {(high.OM / high['OC (FTIR)']).median():.2f}, within the residual limit {(v.rel <= limit).mean():.2f}")  # fmt: skip
    table = {n: [g[f"K{i + 1}"].corr(g[c], method="spearman") if g[c].notna().sum() > 15 else np.nan for c in SPECIES]
             for i, n in enumerate(NAMES)}  # fmt: skip
    print(pd.DataFrame(table, index=SPECIES).round(2).to_string())
