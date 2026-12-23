"""Compare the committed reference with a newer public ChemSpec release, and follow Mn at every site.

    12_release_check.py path/to/FilterBased_ChemSpecPM25_ETAD.csv

The ion values were revised after the reference was built; Mn/Fe steps up late in the Addis record.
"""

import argparse

from pmf_chem import *

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("chemspec", type=Path, help="the site's public ChemSpecPM25 file (aeth spartan pull)")
path = parser.parse_args().chemspec
with path.open(encoding="latin1") as handle:
    skip = next(i for i, line in enumerate(handle) if "Filter_ID" in line)
e = pd.read_csv(path, skiprows=skip, encoding="latin1", low_memory=False)
e["Value"] = pd.to_numeric(e.Value, errors="coerce")
q = (
    e[e.Method_Code.isin([316, 516])]
    .drop_duplicates(["Filter_ID", "Parameter_Name"])
    .pivot(index="Filter_ID", columns="Parameter_Name", values="Value")
)
d = raw()
d = d[d.Iron.notna()]
j = d.join(q, how="left")
Q = j.date.dt.to_period("Q").astype(str)
t = pd.DataFrame(
    {
        "SO4/S committed": j.Sulfate / j.Sulfur,
        "SO4/S release": j["Sulfate Ion PM2.5"] / j.Sulfur,
        "K+/K committed": j.Potassium / j["Potassium (element)"],
        "K+/K release": j["Potassium Ion PM2.5"] / j["Potassium (element)"],
        "NH4/S committed": j.Ammonium / j.Sulfur,
        "NH4/S release": j["Ammonium Ion PM2.5"] / j.Sulfur,
        "Mn ng": j.Manganese * 1000,
        "Mn/Fe": j.Manganese / j.Iron,
        "Fe/Si": j.Iron / j.Silicon,
        "S": j.Sulfur,
        "EC/HIPS": j["EC (FTIR)"] / j["HIPS BC"],
        "NO3": j.Nitrate,
    }
)
o = t.groupby(Q).median().round(3)
o["n"] = t.groupby(Q).size()
print(o.to_string())
o.to_csv(TABLES / "ion_and_mn_drift.csv")
c = (j["Sulfate Ion PM2.5"] - j.Sulfate).abs() > 0.011
print("revised sulfate", c.sum(), j[c].date.min(), j[c].date.max())
c = (j["Potassium Ion PM2.5"] - j.Potassium).abs() > 0.011
print("revised K+", c.sum(), j[c].date.min(), j[c].date.max())

# ---- manganese by site and quarter
d = reference()
d["q"] = pd.to_datetime(d.date).dt.to_period("Q").astype(str)
d["MnFe"] = d.Manganese / d.Iron
d["Mn"] = d.Manganese * 1000
t = d[d.q >= "2024Q3"]
p = t.pivot_table(index="code", columns="q", values="Mn", aggfunc="median").round(1)
print(p.dropna(how="all").to_string())
