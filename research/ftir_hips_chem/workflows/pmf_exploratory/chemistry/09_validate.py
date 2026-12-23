"""The five-factor fit against measurements it did not use, the published factors, season and weekday, and other sites.

Factor names here are labels for this script; they are not the published factors.
"""

from pmf_chem import *

d, X, U = data()
x, w = arrays(X, U)
sp = list(X.columns)
b = np.load(TABLES / "base_k5.npz")
G, H = b["G"], b["H"]
pm = sp.index(TOTAL)


def name(H):
    p = H / H.sum(0)
    ix = lambda s: sp.index(s)
    return {
        int(p[:, ix("EC (FTIR)")].argmax()): "Combustion (EC-OC-K)",
        int(p[:, ix("Sulfur")].argmax()): "Sulfate / secondary",
        int(p[:, ix("Zinc")].argmax()): "Zn-Pb",
        int(p[:, ix("Aluminum")].argmax()): "Mineral dust",
        int(p[:, ix("Chlorine")].argmax()): "Ca-Cl mixed",
    }


nm = name(H)
assert len(nm) == 5
cols = [nm[i] for i in range(5)]
g = pd.DataFrame(G * H[:, pm], index=d.index, columns=cols)
ix = json.loads((DATA / "aethalometer/index.json").read_text())["fields"]
a = pd.DataFrame(json.loads((DATA / "aethalometer/filters/ETAD.json").read_text())["rows"], index=ix).T.apply(
    pd.to_numeric, errors="coerce"
)
wj = json.loads((DATA / "weather/filters.json").read_text())
we = pd.DataFrame({k: v for k, v in wj["rows"].items() if k.startswith("ETAD")}, index=wj["fields"]).T.apply(
    pd.to_numeric, errors="coerce"
)
kf = pd.read_csv(TABLES / "historical_kf_joined.csv", index_col="id")
K = [c for c in kf if c.startswith("K_F")]
KN = ["KF Sea Salt", "KF Wood", "KF Charcoal", "KF Polluted Marine", "KF Fossil Fuel"]
E = (
    g.join(a[["IR BCc smoothed (aethalometer)", "AAE UV-IR (aethalometer)", "AAE Blue-IR (aethalometer)"]])
    .join(
        we[
            [
                "Precipitation (ERA5)",
                "Relative humidity (ERA5)",
                "Wind speed (ERA5)",
                "Boundary-layer height (ERA5)",
                "Temperature (ERA5)",
            ]
        ]
    )
    .join(d[["HIPS BC", "Alkane CH", "Alcohol COH", "Carboxylic COOH", "Non-acid CO", "OM (FTIR)"]])
    .join(kf[K].set_axis(KN, axis=1))
)
C = E.corr(method="spearman").loc[E.columns[5:], cols].round(2)
C.insert(0, "n", E[E.columns[5:]].notna().sum())
print(C.to_string())
C.to_csv(TABLES / "validation_correlations_k5.csv")
Cp = E.corr().loc[KN, cols].round(2)
print("pearson\n", Cp.to_string())
Cp.to_csv(TABLES / "kf_vs_chem_pearson_k5.csv")


def partial(u, v, Z):
    j = pd.concat([u, v, Z], axis=1).dropna()
    R = j.rank().values
    A = np.c_[np.ones(len(j)), R[:, 2:]]
    f = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return np.corrcoef(f(R[:, 0]), f(R[:, 1]))[0, 1], len(j)


mo = pd.get_dummies(d.date.dt.month, dtype=float).iloc[:, 1:]
Z = mo.join(
    we[
        [
            "Precipitation (ERA5)",
            "Relative humidity (ERA5)",
            "Wind speed (ERA5)",
            "Boundary-layer height (ERA5)",
            "Temperature (ERA5)",
        ]
    ]
)
for u, v in [
    ("Combustion (EC-OC-K)", "KF Charcoal"),
    ("Combustion (EC-OC-K)", "KF Wood"),
    ("Sulfate / secondary", "KF Fossil Fuel"),
    ("Mineral dust", "KF Sea Salt"),
    ("Ca-Cl mixed", "KF Sea Salt"),
    ("Combustion (EC-OC-K)", "IR BCc smoothed (aethalometer)"),
]:
    print("partial (month+weather)", u, "~", v, np.round(partial(E[u], E[v], Z), 2))
s = d.date.dt.month.map(lambda m: "Bega" if m in (10, 11, 12, 1) else "Belg" if m <= 5 else "Kiremt")
q = g.groupby(s).mean().round(2)
print(q.to_string())
q.to_csv(TABLES / "seasonal_contributions_k5.csv")
print(
    (100 * g.mean() / d[TOTAL].mean()).round(1).to_dict(),
    "sum/obs",
    (g.sum(axis=1).mean() / d[TOTAL].mean()).round(3),
    "r recon",
    np.corrcoef(g.sum(axis=1), d[TOTAL])[0, 1].round(3),
)
wd = d.date.dt.dayofweek
for c in cols:
    A, B = g[c][wd.isin([5, 6])], g[c][~wd.isin([5, 6])]
    rng = np.random.default_rng(0)
    bs = [rng.choice(A, len(A)).mean() / rng.choice(B, len(B)).mean() for _ in range(2000)]
    print(
        "weekend/weekday start-day", c, len(A), round(A.mean() / B.mean(), 2), np.percentile(bs, [2.5, 97.5]).round(2)
    )
pr = pd.DataFrame(H, index=cols, columns=sp).T
pr.to_csv(TABLES / "profiles_k5_ug_m3.csv")
print((100 * pr.div(pr.sum(axis=1), axis=0)).round(0).astype(int).to_string())
print("EC/OC, OC/EC", (pr.loc["OC (FTIR)"] / pr.loc["EC (FTIR)"]).round(2).to_dict())
print(
    "S in sulfate factor as (NH4)2SO4",
    (pr.loc["Sulfur", "Sulfate / secondary"] * 4.125).round(2),
    "of PM",
    pr.loc[TOTAL, "Sulfate / secondary"].round(2),
)
print(
    "dust factor Fe/Si, Al/Si, Ca/Si",
    [
        (pr.loc[z, "Mineral dust"] / pr.loc["Silicon", "Mineral dust"]).round(2)
        for z in ("Iron", "Aluminum", "Calcium (element)")
    ],
    " mixed Ca/Si",
    (pr.loc["Calcium (element)", "Ca-Cl mixed"] / pr.loc["Silicon", "Ca-Cl mixed"]).round(2),
    "Cl/Na",
    (pr.loc["Chlorine", "Ca-Cl mixed"] / pr.loc["Sodium (element)", "Ca-Cl mixed"]).round(2),
    "ambient Cl/Na median",
    (d.Chlorine / d["Sodium (element)"]).median().round(2),
    "K/EC comb",
    (pr.loc["Potassium (element)", "Combustion (EC-OC-K)"] / pr.loc["EC (FTIR)", "Combustion (EC-OC-K)"]).round(3),
)
g.insert(0, "date", d.date)
g.to_csv(TABLES / "contributions_k5_ug_m3.csv")
# transfer: project other sites on Addis profiles
o = raw("ETAD")
al = reference()
out = []
core = [j for j in range(len(sp)) if j != pm]
r0 = (((x - G @ H) ** 2 * w)[:, core]).sum(1)
for s_ in ["ETAD", "ETBI", "INDH", "CHTS", "ZAPR", "ZAJB", "NGIL", "BDDU", "ILNZ", "USPA", "IDBD", "TWTA"]:
    q = al[al.code == s_].set_index("id")
    q = q[q.Iron.notna() & q["Sampled volume"].notna() & q["PM2.5 mass"].notna() & q["EC (FTIR)"].notna()]
    if s_ == "ETAD":
        q = q[~q.index.isin(BAD)]
    if len(q) < 8:
        print(s_, "too few", len(q))
        continue
    Xs, Us = build(q)
    xs, ws = arrays(Xs, Us)
    Gs = project(xs, ws, H)
    rs = (xs - Gs @ H) * np.sqrt(ws)
    c2 = (rs[:, core] ** 2).sum(1) / np.maximum((ws[:, core] > 0).sum(1) - 5, 1)
    worst = pd.Series(np.nanmedian(np.where(ws > 0, rs, np.nan), 0), sp)[[sp[j] for j in core]]
    w3 = worst.abs().sort_values(ascending=False).index[:3]
    out.append(
        dict(
            site=s_,
            n=len(q),
            median_red_chi2=np.median(c2),
            share_below_Addis_p975=(c2 < np.percentile(r0 / 15, 97.5)).mean(),
            PM_explained=np.median((Gs @ H)[:, pm] / xs[:, pm]),
            worst="; ".join(f"{z} {worst[z]:+.1f}" for z in w3),
        )
    )
t = pd.DataFrame(out)
print(t.round(2).to_string())
t.to_csv(TABLES / "site_transfer_k5.csv", index=False)
