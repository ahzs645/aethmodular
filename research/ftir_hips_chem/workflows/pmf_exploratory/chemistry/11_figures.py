"""Three figures from the tables of 01, 05, 08 (5 2024-07-01) and 09."""

from pmf_chem import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
pr = pd.read_csv(TABLES / "profiles_k5_ug_m3.csv", index_col=0)
C = ["Combustion (EC-OC-K)", "Sulfate / secondary", "Mineral dust", "Ca-Cl mixed", "Zn-Pb"]
col = dict(zip(C, ["#3b3b3b", "#2b7bba", "#c28e2c", "#7a9a5b", "#a0508c"]))
b = pd.read_csv(TABLES / "bootstrap_summary_k5.csv")
base = np.load(TABLES / "base_k5.npz")["H"]
fig, ax = plt.subplots(5, 1, figsize=(8.5, 8.5), sharex=True)
tot = pr.sum(axis=1)
for a, c in zip(ax, C):
    f = int(np.argmin([np.abs(base[i] - pr[c].values).sum() for i in range(5)])) + 1
    q = b[b.factor == f].set_index("species").loc[pr.index]
    y = 100 * pr[c] / tot
    a.bar(range(len(pr)), y, color=col[c])
    a.errorbar(
        range(len(pr)),
        y,
        yerr=[np.maximum(0, y - 100 * q.bs05 / tot), np.maximum(0, 100 * q.bs95 / tot - y)],
        fmt="none",
        ecolor="k",
        lw=0.7,
    )
    a.set_ylim(0, 110)
    a.set_title(f"{c}: {pr.loc[TOTAL, c]:.1f} µg/m³ of PM2.5", loc="left", fontsize=9)
ax[2].set_ylabel("% of each species in the factor (bars: 5–95 % bootstrap)")
ax[-1].set_xticks(
    range(len(pr)), [s.replace(" (element)", "").replace(" (FTIR)", "") for s in pr.index], rotation=60, ha="right"
)
fig.suptitle("Exploratory chemistry PMF, Addis Ababa, 244 filters, five factors", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(TABLES / "fig1_profiles_k5.png")
g = pd.read_csv(TABLES / "contributions_k5_ug_m3.csv", index_col="id", parse_dates=["date"])
kf = pd.read_csv(TABLES / "historical_kf_joined.csv", index_col="id")
K = [c for c in kf if c.startswith("K_F")]
pairs = [
    ("Combustion (EC-OC-K)", K[2], "Charcoal"),
    ("Combustion (EC-OC-K)", K[1], "Wood Burning"),
    ("Sulfate / secondary", K[4], "Fossil Fuel Combustion"),
    ("Mineral dust", K[0], "Sea Salt Mixed"),
]
fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
for a, (c, k_, n_) in zip(ax, pairs):
    j = g[[c]].join(kf[k_], how="inner")
    a.scatter(j[k_], j[c], s=14, color=col[c], alpha=0.75)
    a.set_xlabel(f'Historical "{n_}"\n(µg/m³ of OM)')
    a.set_ylabel(f"Chemistry PMF: {c}\n(µg/m³ of PM2.5)", fontsize=8)
    a.set_title(f"r = {j.corr().iloc[0, 1]:.2f}, n = {len(j)}", loc="left", fontsize=9)
fig.tight_layout()
fig.savefig(TABLES / "fig2_vs_historical.png")
fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
bot = np.zeros(len(g))
for c in C:
    ax[0].bar(g.date, g[c], width=3, bottom=bot, color=col[c], label=c)
    bot += g[c].values
ax[0].legend(fontsize=7, ncol=5, frameon=False, loc="upper left")
ax[0].set_ylim(0, 65)
ax[0].set_ylabel("PM2.5 by factor (µg/m³)")
z = pd.read_csv(TABLES / "contributions_k5_2024-07-01.csv", parse_dates=["date"])
lim = np.percentile(z.chi2[~z.heldout], 97.5)
ax[1].semilogy(z.date, z.chi2, ".", color="#888")
ax[1].semilogy(z.date[z.flag & z.heldout], z.chi2[z.flag & z.heldout], ".", color="#c0392b")
ax[1].axhline(lim, color="k", lw=0.8, ls="--")
ax[1].axvline(pd.Timestamp("2024-07-01"), color="k", lw=0.8)
ax[1].set_ylabel("Fit χ² per filter,\nprofiles frozen Jun 2024")
ax[1].text(
    pd.Timestamp("2024-07-10"),
    200,
    "held out: ion values understated to May 2025,\nMn/Fe step from Nov 2025",
    fontsize=8,
    va="top",
)
fig.tight_layout()
fig.savefig(TABLES / "fig3_series_and_projection_flags.png")
