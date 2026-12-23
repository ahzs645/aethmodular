"""The published contributions, joined to the public chemistry: what K_F and GF are, and how they differ.

Writes historical_kf_joined.csv, which 04, 07, 09 and 11 read. It holds per-filter rows, so it stays local.
"""

from pmf_chem import *

FILTERS = ROOT / "research/ftir_hips_chem/Filter Data"
rf = raw()
f = pd.read_csv(FILTERS / "ETAD Factor Contributions .csv")
f["date"] = pd.to_datetime(f.oldDate, format="%m/%d/%Y")
i = pd.read_csv(FILTERS / "ETAD Filter ID.csv")
i["date"] = pd.to_datetime(i.oldDate)
i["id"] = i.FilterId.str.replace(r"-\d+$", "", regex=True)
print(
    len(f), f.date.min(), f.date.max(), i.LotId.value_counts().to_dict() if "LotId" in i else "", f.isna().sum().sum()
)
m = f.merge(i[["date", "id", "FilterId"]], on="date")
print(len(m))
m = m.set_index("id")
K = [c for c in f if c.startswith("K_F")]
G = [f"GF{k}" for k in range(1, 6)]
j = m.join(rf, rsuffix="_ref")
print("date mismatch", (pd.to_datetime(j.date_ref) != j.date).sum(), "no ref", j["PM2.5 mass"].isna().sum())
j["Ksum"] = j[K].sum(axis=1)
j["Gsum"] = j[G].sum(axis=1)
print(j[["Ksum", "Gsum", "OM (FTIR)", "OC (FTIR)", "EC (FTIR)", "PM2.5 mass"]].describe().to_string())
for c in ["OM (FTIR)", "OC (FTIR)", "PM2.5 mass", "EC (FTIR)"]:
    o = j[["Ksum", c]].dropna()
    s = np.polyfit(o[c], o.Ksum, 1)
    print(
        "Ksum vs",
        c,
        "r",
        o.corr().iloc[0, 1].round(3),
        "slope",
        s.round(3),
        "median ratio",
        (o.Ksum / o[c]).median().round(3),
    )
for k in range(1, 6):
    rat = j[K[k - 1]] / j[G[k - 1]]
    print(
        k,
        "KF/GF ratio vs PM",
        np.corrcoef(rat[j[G[k - 1]] > 1e-3], j["PM2.5 mass"][j[G[k - 1]] > 1e-3])[0, 1].round(3),
        "mean K",
        j[K[k - 1]].mean().round(3),
        "share",
        (j[K[k - 1]].sum() / j.Ksum.sum()).round(3),
        "KF/(GF*PM) med",
        (j[K[k - 1]] / (j[G[k - 1]] * j["PM2.5 mass"])).median().round(3),
    )
names = dict(zip(K, ["SeaSalt", "Wood", "Charcoal", "PollMarine", "Fossil"]))
sp = [
    "EC (FTIR)",
    "OC (FTIR)",
    "OM (FTIR)",
    "PM2.5 mass",
    "HIPS BC",
    "Sulfate",
    "Sulfur",
    "Ammonium",
    "Nitrate",
    "Potassium",
    "Potassium (element)",
    "Chlorine",
    "Sodium (element)",
    "Sodium",
    "Silicon",
    "Calcium (element)",
    "Iron",
    "Zinc",
    "Lead",
    "Alkane CH",
    "Alcohol COH",
    "Carboxylic COOH",
    "Non-acid CO",
]
print(
    j.rename(columns=names)[list(names.values()) + sp]
    .corr(method="spearman")
    .loc[sp, list(names.values())]
    .round(2)
    .to_string()
)
from scipy.optimize import nnls

o = j.dropna(subset=["OM (FTIR)"])
c, rn = nnls(o[K].values, o["OM (FTIR)"].values)
print("OM ~ KF nnls", c.round(2))
print(np.linalg.lstsq(o[K].values, o["OM (FTIR)"].values, rcond=None)[0].round(2))
j.to_csv(TABLES / "historical_kf_joined.csv")


# ---- K_F against GF
N = ["Sea Salt Mixed", "Wood Burning", "Charcoal", "Polluted Marine", "Fossil Fuel Combustion"]
for k in range(5):
    ok = j[G[k]] > 1e-3
    q = (j[K[k]] / j[G[k]])[ok]
    print(
        N[k],
        "KF/GF median",
        q.median().round(2),
        "CV",
        (q.std() / q.mean()).round(3),
        "range",
        q.min().round(1),
        q.max().round(1),
    )
gs = j[G].div(j[G].sum(axis=1), axis=0)
ks = j[K].div(j[K].sum(axis=1), axis=0)
gs.columns = ks.columns = N
print(
    pd.DataFrame(
        {
            "GF share mean": gs.mean(),
            "KF share mean": ks.mean(),
            "KF tot share": j[K].sum().values / j[K].sum().sum(),
            "rho": [gs[c].corr(ks[c], method="spearman") for c in N],
        }
    ).round(3)
)
print("dominant GF", gs.idxmax(axis=1).value_counts().to_dict())
print("dominant KF", ks.idxmax(axis=1).value_counts().to_dict())
print("dominant differs on", (gs.idxmax(axis=1) != ks.idxmax(axis=1)).sum())
pm = json.loads((DATA / "pmf.json").read_text())
pr = pd.DataFrame({x["id"]: x["fraction"] for x in pm["rows"]}).T
print(
    "pmf.json vs GF share max diff",
    (pr[N] - gs.loc[pr.index, N]).abs().max().max(),
    "vs KF",
    (pr[N] - ks.loc[pr.index, N]).abs().max().max(),
)
seas = pd.to_datetime(j.date).dt.month.map(
    lambda m: "Bega" if m in (10, 11, 12, 1) else "Belg" if m <= 5 else "Kiremt"
)
print((100 * gs).groupby(seas).median().round(1))
print((100 * ks).groupby(seas).median().round(1))
for a in ["EC (FTIR)", "Sulfate"]:
    for c, s in (("Charcoal", 1), ("Fossil Fuel Combustion", 1)):
        y = j[a] / j["PM2.5 mass"]
        print(
            a + "/PM vs",
            c,
            "GF",
            gs[c].corr(y, method="spearman").round(2),
            "KF",
            ks[c].corr(y, method="spearman").round(2),
        )
