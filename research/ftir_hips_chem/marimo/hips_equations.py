# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1",
#     "wigglystuff>=0.6.3",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "scipy",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import re
    import sys
    import tempfile
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import sklearn  # noqa: F401  (pls_transfer needs it; named here so the browser installs it)
    from scipy.optimize import brentq
    from wigglystuff import MATH_COLORS, FormulaDAG

    # Runs in the repo (files from disk) or in the browser through molab / WebAssembly, where the same files are
    # fetched from GitHub at the branch the notebook was opened from (main when that cannot be read).
    GITHUB = "ahzs645/aethmodular"
    SCRIPTS = "research/ftir_hips_chem/scripts"

    def _find_repo():
        here = Path(str(mo.notebook_dir() or Path.cwd()))
        for p in (here, *here.parents):
            if (p / "pyproject.toml").exists() and (p / SCRIPTS).is_dir():
                return p
        return None

    def _branch():
        loc = str(mo.notebook_location() or "")
        # a branch may hold slashes (claude/…): take everything up to this folder
        m = (re.search(r"/(?:blob|tree|raw)/(.+?)/research/ftir_hips_chem/", loc)
             or re.search(r"raw\.githubusercontent\.com/[^/]+/[^/]+/(.+?)/research/ftir_hips_chem/", loc))
        return m.group(1) if m else "main"

    REPO, BRANCH = _find_repo(), _branch()

    def repo_text(rel):
        """A repo file's text: from disk in the repo, else from GitHub (molab, WebAssembly)."""
        if REPO is not None:
            return (REPO / rel).read_text(encoding="utf-8")
        from pyodide.http import open_url
        return open_url(f"https://raw.githubusercontent.com/{GITHUB}/{BRANCH}/{rel}").read()

    if REPO is not None:
        sys.path.insert(0, str(REPO / SCRIPTS))
    else:  # the pipeline's own modules, written where the browser's Python can import them
        _tmp = Path(tempfile.mkdtemp())
        for _name in ("hips_loading", "reference_closure", "pls_transfer"):
            (_tmp / f"{_name}.py").write_text(repo_text(f"{SCRIPTS}/{_name}.py"))
        sys.path.insert(0, str(_tmp))

    import hips_loading as hl
    import reference_closure as rc
    from pls_transfer import deming_regression

    return (
        FormulaDAG, MATH_COLORS, brentq, deming_regression, hl, json, mo, np, plt, rc, repo_text,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # HIPS on dark filters: the equations and how they connect

    Every equation the gallery uses to read HIPS on a loaded filter, drawn as a graph: an arrow runs from
    the formula that makes a quantity to every place that quantity is used. **Drag any number** (the dotted
    ones, or the chips under each graph) and every value downstream follows. Hover a formula to light up
    what it depends on and what depends on it.

    Each formula's live value is computed by the repo's own code (`scripts/hips_loading.py`,
    `scripts/reference_closure.py`), not re-typed here, so the graph is also a check that the equations
    written on the gallery pages are the ones the pipeline runs. The gallery's TypeScript copies are
    `gallery/app/src/lib/hipsLinearise.ts` and `lib/hipsPattern.ts`.
    """)
    return


@app.cell
def _(json, repo_text):
    LIN = json.loads(repo_text("gallery/app/public/data/hips_linearise/linearise.json"))
    ADDIS = [f for f in LIN["filters"] if f["ftir"] is not None]
    # the worked example: the first Addis filter in the closure table (ETAD-0017)
    EXAMPLE = LIN["filters"][0]
    return ADDIS, EXAMPLE, LIN


@app.cell
def _(brentq, hl, np, rc):
    def white_tau(x, alpha, h):
        """White et al. (2025) Eq. 15: the optical depth HIPS reports for a two-zone deposit of mean density x."""
        w = 1 + (alpha - 1) * h
        return -np.log(h * np.exp(-alpha * x / w) + (1 - h) * np.exp(-x / w))

    def white_inverse(tau, alpha, h):
        """The mean density x that reads tau; x lies in [tau, w tau] (gallery lib/hipsPattern.twoZoneInverse)."""
        if tau <= 0 or alpha == 1:
            return tau
        w = 1 + (alpha - 1) * h
        return brentq(lambda x: white_tau(x, alpha, h) - tau, tau, w * tau, xtol=1e-14)

    # one value per formula; argument names pick the draggable parameters or other formulas
    FNS = {
        "tau": lambda fabs, vol, area: float(hl.optical_depth(fabs, vol, area)),
        "bc": lambda fabs, mac: fabs / mac,
        "u": lambda tau, tinf: float(hl.under_read(tau, tinf)),
        "k": lambda tau, tinf: float(hl.factor(tau, tinf)),
        "tlin": lambda tau, tinf: float(rc.linearise(tau, tinf)),
        "bclin": lambda bc, k: bc * k,
        "w": lambda alpha, h: 1 + (alpha - 1) * h,
        "xw": lambda tau, alpha, h: white_inverse(tau, alpha, h),
        "kw": lambda xw, tau: xw / tau,
        "bcw": lambda bc, kw: bc * kw,
    }
    return FNS, white_inverse, white_tau


@app.cell
def _(EXAMPLE, FNS, FormulaDAG, LIN, MATH_COLORS, hl, mo):
    _fabs = round(EXAMPLE["hips_bc"] * LIN["mac"], 1)
    reading = FormulaDAG(
        {
            "tau": {
                "tex": r"\tau = \frac{\tangle{fabs}\,\tangle{vol}}{100\,\tangle{area}}",
                "label": "HIPS optical depth of the filter", "fn": FNS["tau"],
            },
            "bc": {"tex": r"\mathrm{BC} = \frac{\tangle{fabs}}{\tangle{mac}}", "label": "HIPS BC, µg/m³", "fn": FNS["bc"]},
            "u": {
                "tex": r"u = \frac{\use{tau}}{\tangle{tinf}}",
                "label": "share HIPS under-reads (use ≤ 0.20, caution ≤ 0.30)", "fn": FNS["u"], "digits": 3,
            },
            "k": {
                "tex": r"k = \frac{1}{1 - \use{tau}/\tangle{tinf}}",
                "label": "our factor (ceiling τ∞)", "fn": FNS["k"], "color": MATH_COLORS["orange"],
            },
            "tlin": {
                "tex": r"\tau_{\mathrm{lin}} = \frac{\use{tau}}{1 - \use{tau}/\tangle{tinf}} = \use{k}\,\use{tau}",
                "label": "linearised optical depth", "fn": FNS["tlin"],
            },
            "bclin": {
                "tex": r"\mathrm{BC}_{\mathrm{lin}} = \use{k}\cdot\use{bc}",
                "label": "BC, linearised at τ∞", "fn": FNS["bclin"],
            },
            "w": {
                "tex": r"\omega = 1 + (\tangle{alpha} - 1)\,\tangle{h}",
                "label": "White: keeps the mean thickness at 1", "fn": FNS["w"],
            },
            "xw": {
                "tex": r"x = \text{root of}\;\; \use{tau} = -\ln\!\left[h\,e^{-\alpha x/\use{w}} + (1-h)\,e^{-x/\use{w}}\right]",
                "symbol": "x", "label": "White Eq. 15, solved for the even-deposit depth", "fn": FNS["xw"],
            },
            "kw": {
                "tex": r"k_W = \frac{\use{xw}}{\use{tau}}",
                "label": "White's factor (screen α)", "fn": FNS["kw"], "color": MATH_COLORS["purple"],
            },
            "bcw": {
                "tex": r"\mathrm{BC}_W = \use{kw}\cdot\use{bc}",
                "label": "BC, corrected on White's screen", "fn": FNS["bcw"],
            },
        },
        parameters={
            "fabs": {"value": _fabs, "min_value": 0, "max_value": 200, "step": 0.5, "digits": 1, "symbol": r"F_{\mathrm{abs}}", "label": "HIPS Fabs, Mm⁻¹"},
            "vol": {"value": round(EXAMPLE["volume_m3"], 2), "min_value": 1, "max_value": 40, "step": 0.1, "digits": 2, "symbol": "V", "label": "sampled volume, m³"},
            "area": {"value": LIN["deposit_area_cm2"], "min_value": 2, "max_value": 4, "step": 0.01, "digits": 2, "symbol": "A", "label": "deposit area, cm²"},
            "mac": {"value": LIN["mac"], "min_value": 4, "max_value": 20, "step": 0.1, "digits": 1, "symbol": r"\mathrm{MAC}", "label": "MAC, m²/g"},
            "tinf": {"value": hl.IMPROVE_CEILING.central, "min_value": 1.2, "max_value": 4, "step": 0.01, "digits": 2, "symbol": r"\tau_\infty", "label": "IMPROVE ceiling"},
            "alpha": {"value": 10, "min_value": 1, "max_value": 60, "step": 0.5, "digits": 1, "symbol": r"\alpha", "label": "White's screen contrast"},
            "h": {"value": 0.638, "min_value": 0.3, "max_value": 0.9, "step": 0.001, "digits": 3, "symbol": "h", "label": "IMPROVE screen hole share"},
        },
    )
    reading_ui = mo.ui.anywidget(reading)
    mo.vstack([
        mo.md(f"""
        ## 1 · Reading one filter: ours and White's correction, side by side

        Starts on **{EXAMPLE['id']}** (Addis, {EXAMPLE['season']}), the first filter in the closure table.
        Left branch: our saturating curve, read back through τ∞. Right branch: White et al. (2025) Eq. 15 on
        IMPROVE's support screen. Both multiply the same HIPS BC.
        """),
        reading_ui,
    ])
    return reading, reading_ui


@app.cell
def _(hl, mo, reading_ui):
    _v, _o = reading_ui.value["values"], reading_ui.value["outputs"]
    _status = str(hl.status_of(_o["u"])) if _o.get("u") is not None else "past the ceiling"
    _bclin = "no finite answer (τ ≥ τ∞)" if _o.get("bclin") is None else f"{_o['bclin']:.2f} µg/m³"
    mo.callout(
        mo.md(
            f"τ = **{_o['tau']:.3f}** → under-read **{100 * (_o['u'] or 1):.0f} %**, protocol status "
            f"**{_status}**. Linearised BC {_bclin}; on White's screen (α {_v['alpha']:g}) "
            f"{_o['bcw']:.2f} µg/m³. The two corrections differ by "
            f"**{100 * (_o['k'] / _o['kw'] - 1):+.1f} %**." if _o.get("k") else
            f"τ = **{_o['tau']:.3f}** is at or past τ∞ = {_v['tinf']:.2f}: our curve has no answer; "
            f"White's screen gives × {_o['kw']:.2f}."
        ),
        kind="info" if _status == "use, linearised" else "warn",
    )
    return


@app.cell
def _(FormulaDAG, MATH_COLORS, hl, mo, np):
    def _sigma_w(alpha, h):
        return h * (1 - h) * (alpha - 1) ** 2 / (1 + (alpha - 1) * h) ** 2

    curve = FormulaDAG(
        {
            "a": {"tex": r"a = \frac{\tangle{sigma}}{100\,\tangle{area}}", "label": "absorption per µg EC on light filters, µg⁻¹",
                  "fn": lambda sigma, area: sigma / (100 * area), "digits": 4},
            "L": {"tex": r"L = \use{a}\cdot\tangle{mec}", "label": "optical depth if every µg read alike",
                  "fn": lambda a, mec: a * mec},
            "tau": {"tex": r"\tau = \frac{\use{L}}{1 + \use{L}/\tangle{tinf}}", "label": "what HIPS reports (our curve)",
                    "fn": lambda L, tinf: L / (1 + L / tinf), "color": MATH_COLORS["orange"]},
            "tauw": {"tex": r"\tau_W = -\ln\!\left[h\,e^{-\alpha \use{L}/\omega} + (1-h)\,e^{-\use{L}/\omega}\right]",
                     "label": "what HIPS reports (White's screen)",
                     "fn": lambda L, alpha, h: float(-np.log(h * np.exp(-alpha * L / (1 + (alpha - 1) * h))
                                                            + (1 - h) * np.exp(-L / (1 + (alpha - 1) * h)))),
                     "color": MATH_COLORS["purple"]},
            "vc": {"tex": r"\sigma^2_c = \frac{2}{\tangle{tinf}}", "label": "early bend of our curve (thickness variance)",
                   "fn": lambda tinf: 2 / tinf},
            "vw": {"tex": r"\sigma^2_W = \frac{\tangle{h}(1-h)(\tangle{alpha}-1)^2}{\omega^2}", "label": "early bend of White's screen",
                   "fn": lambda alpha, h: _sigma_w(alpha, h)},
            "teq": {"tex": r"\tau_\infty^{\,\mathrm{eq}} = \frac{2}{\use{vw}}", "label": "the ceiling with White's early bend",
                    "fn": lambda vw: 2 / vw if vw > 0 else float("inf")},
            "pix": {"tex": r"\tau_{\mathrm{pix}} = -\ln(1 - \tangle{h})", "label": "White as α → ∞: HIPS cannot pass this",
                    "fn": lambda h: -np.log(1 - h)},
        },
        parameters={
            "sigma": {"value": 13.1, "min_value": 8, "max_value": 18, "step": 0.1, "digits": 1, "symbol": r"\sigma_{\mathrm{abs}}", "label": "Fabs ÷ EC on light filters, m²/g"},
            "area": {"value": 3.53, "min_value": 2, "max_value": 4, "step": 0.01, "digits": 2, "symbol": "A", "label": "deposit area, cm²"},
            "mec": {"value": 40, "min_value": 0, "max_value": 150, "step": 1, "digits": 0, "symbol": r"m_{\mathrm{EC}}", "label": "TOR EC on the filter, µg"},
            "tinf": {"value": round(hl.IMPROVE_CEILING.central, 2), "min_value": 1.2, "max_value": 6, "step": 0.01, "digits": 2, "symbol": r"\tau_\infty", "label": "our ceiling"},
            "alpha": {"value": 10, "min_value": 1, "max_value": 60, "step": 0.5, "digits": 1, "symbol": r"\alpha", "display": "symbol", "label": "White's screen contrast"},
            "h": {"value": 0.638, "min_value": 0.3, "max_value": 0.9, "step": 0.001, "digits": 3, "symbol": "h", "display": "symbol", "label": "screen hole share"},
        },
    )
    curve_ui = mo.ui.anywidget(curve)
    mo.vstack([
        mo.md(r"""
        ## 2 · The forward curve, and where the two models meet

        From TOR EC on the filter to what HIPS reports, under both deposit models. Near zero both bend by their
        thickness variance, $\tau \approx L - \sigma^2 L^2/2$, so the early bend compares on one number:
        $\tau_\infty^{\mathrm{eq}}$ is the ceiling whose early bend equals White's at this $\alpha$. It exists only
        while $\sigma^2_W \le (1-h)/h$, i.e. $\tau_\infty \ge 2h/(1-h) \approx 3.52$ on IMPROVE's screen.
        """),
        curve_ui,
    ])
    return curve, curve_ui


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · What τ∞ does to Addis

    Drag $\tau_\infty$ in graph 1. These panels re-run from the graph's value (marimo re-executes the cells that
    read it): every Addis filter with a published FTIR EC, its factor $1/(1-\tau/\tau_\infty)$, and the Deming fit
    of FTIR EC on HIPS BC (λ from the closure workflow) as measured and linearised.
    """)
    return


@app.cell
def _(ADDIS, LIN, deming_regression, hl, np, plt, reading_ui, white_inverse):
    _v = reading_ui.value["committed_values"]
    tinf, alpha, h = _v["tinf"], _v["alpha"], _v["h"]
    taus = np.array([f["tau"] for f in ADDIS])
    bc = np.array([f["hips_bc"] for f in ADDIS])
    ec = np.array([f["ftir"] for f in ADDIS])
    k = hl.factor(taus, tinf)
    kw = np.array([white_inverse(t, alpha, h) / t for t in taus])
    ok = np.isfinite(k)
    fit_m = deming_regression(bc, ec, LIN["lambda"])
    fit_l = deming_regression(bc[ok] * k[ok], ec[ok], LIN["lambda"])
    fit_w = deming_regression(bc * kw, ec, LIN["lambda"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    # out to just past the darkest Addis filter (the factor runs to infinity at τ∞)
    grid = np.linspace(0, min(tinf * 0.92, taus.max() * 1.15), 200)
    ax1.plot(grid, hl.factor(grid, tinf), color="#a04f1b", lw=2, label=f"ours, τ∞ {tinf:.2f}")
    ax1.plot(grid[1:], [white_inverse(t, alpha, h) / t for t in grid[1:]], color="#5932ce", lw=2, ls="--", label=f"White, α {alpha:g}")
    ax1.scatter(taus, np.where(ok, k, np.nan), s=14, color="#a04f1b", alpha=0.55, zorder=3)
    for lo, hi, c in ((0, tinf * hl.USE_UP_TO, "#2b6a4e"), (tinf * hl.USE_UP_TO, tinf * hl.SHAPE_ONLY_FROM, "#df7f42")):
        ax1.axvspan(lo, hi, color=c, alpha=0.07, lw=0)
    ax1.set(xlabel="measured τ", ylabel="factor on BC", title="Each Addis filter's factor", ylim=(0.95, None))
    ax1.legend(frameon=False)

    top = np.nanmax(np.r_[bc * np.where(ok, k, 1), ec]) * 1.05
    ax2.scatter(bc, ec, s=12, color="0.6", label=f"as measured: slope {fit_m['slope']:.2f}")
    ax2.scatter(bc[ok] * k[ok], ec[ok], s=14, color="#a04f1b", alpha=0.7, label=f"linearised: slope {fit_l['slope']:.2f}")
    ax2.plot([0, top], [0, top], color="0.3", lw=0.8, ls=":")
    ax2.set(xlabel="HIPS BC, µg/m³", ylabel="FTIR EC, µg/m³", title="FTIR EC on HIPS BC (Deming)", xlim=(0, top), ylim=(0, top))
    ax2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    addis_fits = {"measured": fit_m, "linearised": fit_l, "white": fit_w, "past_ceiling": int((~ok).sum()), "n": len(ADDIS)}
    fig
    return addis_fits, fig


@app.cell
def _(LIN, addis_fits, hl, mo, np, reading_ui):
    _t = reading_ui.value["committed_values"]["tinf"]
    _f = addis_fits
    _taus = np.array([f["tau"] for f in LIN["filters"] if f["ftir"] is not None])
    _st = hl.status_of(hl.under_read(_taus, _t))
    _counts = {s: int((_st == s).sum()) for s in hl.STATUSES}
    mo.md(
        f"""
        | at τ∞ {_t:.2f} | slope (FTIR EC on HIPS BC) | MAC for slope 1 (m²/g) | filters |
        |---|---:|---:|---:|
        | as measured | {_f['measured']['slope']:.3f} | {LIN['mac'] / _f['measured']['slope']:.1f} | {_f['measured']['n']} |
        | linearised (ours) | {_f['linearised']['slope']:.3f} | {LIN['mac'] / _f['linearised']['slope']:.1f} | {_f['linearised']['n']} ({_f['past_ceiling']} past τ∞) |
        | White's screen, α {reading_ui.value['committed_values']['alpha']:g} | {_f['white']['slope']:.3f} | {LIN['mac'] / _f['white']['slope']:.1f} | {_f['white']['n']} |

        Protocol status of the {_f['n']} filters at this ceiling: {', '.join(f'**{v}** {k}' for k, v in _counts.items())}.
        At the published 2.26 the gallery's export has slope {LIN['fit_measured']['slope']:.3f} as measured
        and {LIN['fits_linearised'][0]['slope_vs_linearised_hips']:.3f} linearised; this notebook recomputes both
        from the same filters (tests/test_marimo_notebooks.py checks they agree).
        """
    )
    return


if __name__ == "__main__":
    app.run()
