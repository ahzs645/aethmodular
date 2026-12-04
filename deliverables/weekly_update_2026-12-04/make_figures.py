"""Figures for the weekly update slide, week of 30 Nov - 4 Dec 2026 (HIPS loading effect).

Reads only committed gallery bundles, so the slide matches the gallery:
  gallery/app/public/data/hips_linearise/{improve_density,linearise,csn,warren}.json
  gallery/app/public/data/meetings/hips-network-20261111.json
Run: python deliverables/weekly_update_2026-12-04/make_figures.py  (needs numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "gallery/app/public/data"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

GREY, BLUE, PURPLE, ACCENT, AMBER, INK = "#8F8C84", "#2C6E9E", "#7A4FA3", "#B23327", "#C49442", "#22252A"
CUT, CUT2 = 0.45, 0.68          # 20 % and 30 % expected under-read (docs/hips-loading-protocol.md)
TAU_INF = 2.2596                # published IMPROVE ceiling, operating value (docs/hips-ceiling-position-2026-12-03.md)
LAMBDA = 2.96                   # Deming error-variance ratio, Addis

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": "#55585E",
    "axes.labelcolor": INK, "xtick.color": "#55585E", "ytick.color": "#55585E",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "savefig.facecolor": "white", "figure.facecolor": "white",
})
SIZE = (3.95, 2.3)


def load(rel):
    return json.loads((DATA / rel).read_text())


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    # flatten to RGB: RGBA PNGs misbehave in PowerPoint
    from PIL import Image
    Image.open(path).convert("RGB").save(path)
    print("wrote", path)


def deming(x, y, d=LAMBDA):
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean(), ((x - mx) * (y - my)).mean()
    b = (syy - d * sxx + np.sqrt((syy - d * sxx) ** 2 + 4 * d * sxy ** 2)) / (2 * sxy)
    return b, my - b * mx


lin = load("hips_linearise/linearise.json")
A = lin["a_per_ug"]

# ---------------------------------------------------------------- f1 IMPROVE density + curve
dens = load("hips_linearise/improve_density.json")["loading"]
gx, gy = dens["x"], dens["y"]
nx = int(round((gx["upper"] - gx["lower"]) / gx["step"]))
ny = int(round((gy["upper"] - gy["lower"]) / gy["step"]))
H = np.full((ny, nx), np.nan)
for i, j, c in dens["cells"]:
    H[j, i] = c
fig, ax = plt.subplots(figsize=SIZE)
im = ax.imshow(H, origin="lower", aspect="auto", cmap="Purples", norm=LogNorm(1, np.nanmax(H)),
               extent=[gx["lower"], gx["upper"], gy["lower"], gy["upper"]], interpolation="nearest")
L = np.linspace(0, gx["upper"], 300)
ax.plot(L, A * L, ls=":", color=GREY, lw=1.6, label="Linear (light filters)")
ax.plot(L, A * L / (1 + A * L / TAU_INF), color=ACCENT, lw=2, label=f"Ceiling curve, τ∞ {TAU_INF:.2f}")
s = lin["strata"]
ax.plot([r["loading_ug"] for r in s], [r["tau"] for r in s], "o", ms=4, mfc="white", mec=INK, mew=1,
        label="Group medians (17)")
ax.axhline(CUT, color=AMBER, lw=1, ls="--")
ax.text(gx["upper"] * 0.99, CUT + 0.05, "τ 0.45", color=AMBER, ha="right", fontsize=8.5)
ax.set_xlim(gx["lower"], gx["upper"]); ax.set_ylim(gy["lower"], gy["upper"])
ax.set_xlabel("IMPROVE TOR EC on filter (µg)"); ax.set_ylabel("HIPS optical depth τ")
ax.legend(loc="upper left")
cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04); cb.set_label("filters", fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
cb.outline.set_visible(False)
save(fig, "f1_improve_bend.png")

# ---------------------------------------------------------------- f2 CSN / IMPROVE ratio
csn = load("hips_linearise/csn.json")
grp = next(s for s in csn["sets"] if s["key"] == "all")["groups"]
tau = np.array([g["tau"] for g in grp]); ratio = np.array([g["x"] / g["tau"] for g in grp])
lo = np.array([g.get("lo", np.nan) for g in grp]); hi = np.array([g.get("hi", np.nan) for g in grp])
h = load("hips_linearise/warren.json")["hole_fraction"]


def white_tau(x, alpha):
    w = 1 + (alpha - 1) * h
    return -np.log(h * np.exp(-alpha * x / w) + (1 - h) * np.exp(-x / w))


fig, ax = plt.subplots(figsize=SIZE)
xg = np.linspace(1e-4, 4, 2000)
tw = white_tau(xg, 10)
k = tw <= 1.5
ax.plot(tw[k], xg[k] / tw[k], color=BLUE, lw=2, label="White et al. 2025, α = 10")
tg = np.linspace(0, 1.5, 200)
ax.plot(tg, 1 / (1 - tg / TAU_INF), color=AMBER, lw=2, label=f"Ceiling curve, τ∞ {TAU_INF:.2f}")
ax.errorbar(tau, ratio, yerr=[ratio - lo, hi - ratio], fmt="o", ms=5, color=INK, mfc=ACCENT, mec=INK,
            ecolor="#9A9A9A", elinewidth=1, capsize=0, label=f"Group medians ({csn['sets'][0]['pairs']:,} pairs)")
ax.axhline(1, color=GREY, lw=1, ls=":")
ax.axvline(CUT, color=AMBER, lw=1, ls="--")
ax.text(CUT + 0.02, 0.84, "τ 0.45", color=AMBER, fontsize=8.5)
ax.set_xlim(0, 1.5); ax.set_ylim(0.8, 2.15)
ax.set_xlabel("IMPROVE HIPS optical depth τ"); ax.set_ylabel("CSN ÷ IMPROVE (Fabs)")
ax.legend(loc="upper left")
save(fig, "f2_csn_check.png")

# ---------------------------------------------------------------- f3 SPARTAN sites past the cutoffs
net = load("meetings/hips-network-20261111.json")["tables"]["sites"]
rows = [dict(zip(net.keys(), v)) for v in zip(*net.values())]
keep = ["ETAD", "INKA", "BDDU", "NGIL", "BIBU", "IDBD", "INJA", "AEAZ", "ZAJB", "INDH", "CHTS"]
rows = sorted((r for r in rows if r["code"] in keep), key=lambda r: r["median_tau"])
names = [f"{r['site'].split(',')[0]} ({int(r['n'])})" for r in rows]
over30 = np.array([r["share_over_30"] for r in rows]) * 100
mid = np.array([r["share_over_20"] for r in rows]) * 100 - over30
fig, ax = plt.subplots(figsize=SIZE)
y = np.arange(len(rows))
ax.barh(y, over30, color=ACCENT, height=0.7, label="τ > 0.68: shape only")
ax.barh(y, mid, left=over30, color=AMBER, height=0.7, label="τ 0.45–0.68: caution")
for yi, r in zip(y, rows):
    if r["code"] == "ETAD":
        ax.text(101, yi, "100 %", va="center", fontsize=8.5, color=INK, fontweight="bold")
ax.set_yticks(y, names, fontsize=8)
for t, r in zip(ax.get_yticklabels(), rows):
    if r["code"] == "ETAD":
        t.set_fontweight("bold")
ax.set_xlim(0, 112); ax.set_xlabel("Filters past τ 0.45 (%), site (n)")
ax.legend(loc="lower right")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "f3_spartan_sites.png")

# ---------------------------------------------------------------- f4 Addis before / after
F = [f for f in lin["filters"] if f["ftir"] is not None]
xm = np.array([f["hips_bc"] for f in F]); yv = np.array([f["ftir"] for f in F]); t = np.array([f["tau"] for f in F])
xl = xm / (1 - t / TAU_INF)
b0, a0 = deming(xm, yv); b1, a1 = deming(xl, yv)
assert abs(b0 - lin["fit_measured"]["slope"]) < 1e-3 and abs(a0 - lin["fit_measured"]["intercept"]) < 1e-3
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(xm, yv, "o", ms=3, color=GREY, alpha=0.75, mec="none", label="HIPS as reported")
ax.plot(xl, yv, "o", ms=3, color=BLUE, alpha=0.75, mec="none", label=f"Linearised, τ∞ {TAU_INF:.2f}")
xx = np.linspace(0, max(xl.max(), 26), 50)
ax.plot(xx, b0 * xx + a0, color=GREY, lw=1.8)
ax.plot(xx, b1 * xx + a1, color=BLUE, lw=1.8)
ax.plot([0, 30], [0, 30], ls=":", color="#9A9A9A", lw=1)
ax.text(0.98, 0.04, f"Reported:   {b0:.2f}x {a0:+.2f}\nLinearised: {b1:.2f}x {a1:+.2f}\nDeming λ {LAMBDA}, MAC 10, n {len(F)}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK, family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#D5D5D5"))
hi_ = max(xl.max(), yv.max()) * 1.04
ax.set_xlim(0, hi_); ax.set_ylim(-7, max(yv.max() * 1.1, 26))
ax.set_xlabel("HIPS BC, MAC 10 (µg/m³)"); ax.set_ylabel("FTIR EC (µg/m³)")
ax.legend(loc="upper left")
save(fig, "f4_addis_linearised.png")
print(f"Addis: reported {b0:.4f}x{a0:+.4f}  linearised {b1:.4f}x{a1:+.4f}  MAC for slope 1 {10/b1:.1f}")
