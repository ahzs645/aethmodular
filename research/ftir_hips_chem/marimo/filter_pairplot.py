# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.26.1",
#     "wigglystuff>=0.6.3",
#     "numpy",
#     "pandas",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import re
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    from wigglystuff import PairPlot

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

    return PairPlot, json, mo, np, pd, repo_text


@app.cell
def _(json, pd, repo_text):
    _raw = json.loads(repo_text("gallery/app/public/data/filters.json"))
    FILTERS = pd.DataFrame(_raw["rows"])
    # two ratios people brush on: FTIR EC against HIPS BC (the closure question) and OC/EC (smoke vs traffic)
    FILTERS["FTIR EC ÷ HIPS BC"] = FILTERS["EC (FTIR)"] / FILTERS["HIPS BC"]
    FILTERS["OC/EC (FTIR)"] = FILTERS["OC (FTIR)"] / FILTERS["EC (FTIR)"]
    SITE_COLORS = dict(FILTERS.groupby("site")["color"].first())
    NUMERIC = [c for c in FILTERS.columns
               if FILTERS[c].dtype.kind in "fi" and c not in ("year", "month", "lat", "lon")
               and FILTERS[c].notna().sum() >= 50]
    GENERATED = _raw["generated"][:10]
    return FILTERS, GENERATED, NUMERIC, SITE_COLORS


@app.cell
def _(GENERATED, FILTERS, mo):
    mo.md(f"""
    # Filter chemistry, every variable against every other

    The gallery's multi-site filter set (`gallery/app/public/data/filters.json`, {len(FILTERS)} filters at
    {FILTERS['site'].nunique()} sites, exported {GENERATED}) as a scatterplot matrix. **Drag a box or a lasso in any
    cell**, or across a histogram on the diagonal, and the same filters light up in every other cell. **Keep** or
    **Exclude** turns the selection into a filter and rescales the axes; filters stack, **Reset** clears them. The
    tables below follow the selection, so a cluster seen in one pair can be named filter by filter.
    """)
    return


@app.cell
def _(NUMERIC, mo):
    columns = mo.ui.multiselect(
        options=NUMERIC,
        value=["EC (FTIR)", "HIPS BC", "OC (FTIR)", "Iron", "Potassium", "FTIR EC ÷ HIPS BC"],
        label="Variables (µg/m³; ratios unitless)", max_selections=8,
    )
    log_scale = mo.ui.switch(value=True, label="log₁₀ axes (skewed concentrations)")
    with_excluded = mo.ui.switch(value=False, label="include hand-excluded filters")
    mo.hstack([columns, mo.vstack([log_scale, with_excluded])], justify="start", gap=2)
    return columns, log_scale, with_excluded


@app.cell
def _(FILTERS, columns, log_scale, mo, np, with_excluded):
    mo.stop(len(columns.value) < 2, mo.callout(mo.md("Pick at least two variables."), kind="warn"))
    _rows = FILTERS if with_excluded.value else FILTERS[~FILTERS["excluded"]]
    _cols = list(columns.value)
    # PairPlot needs complete rows; log axes also need positive values
    _ok = _rows[_cols].notna().all(axis=1)
    if log_scale.value:
        _ok &= (_rows[_cols] > 0).all(axis=1)
    complete = _rows[_ok].reset_index(drop=True)
    plotted = np.log10(complete[_cols]) if log_scale.value else complete[_cols]
    plotted = plotted.rename(columns={c: f"log₁₀ {c}" for c in _cols} if log_scale.value else {})
    _by_site = complete["site"].value_counts().reindex(sorted(FILTERS["site"].unique()), fill_value=0)
    mo.md(
        f"**{len(complete)}** of {len(_rows)} filters have all {len(_cols)} variables"
        + (" (positive)" if log_scale.value else "") + ": "
        + ", ".join(f"{s} {n}" for s, n in _by_site.items())
    )
    return complete, plotted


@app.cell
def _(PairPlot, SITE_COLORS, complete, mo, plotted):
    # columns= is required here: wigglystuff 0.6.3 compares each column name to an array `color` when it is left out
    pair = PairPlot(plotted, columns=list(plotted.columns), color=complete["site"].to_numpy(),
                    color_map=SITE_COLORS, layout="lower", mode="lasso")
    pair_ui = mo.ui.anywidget(pair)
    pair_ui
    return pair, pair_ui


@app.cell
def _(columns, complete, mo, pair, pair_ui):
    _state = pair_ui.value  # re-run when the selection or the filters change
    _active = pair.get_active_mask()
    _idx = pair.get_indices()
    _sel = complete.iloc[_idx]
    _pool = complete[_active]
    _what = _state.get("selection", {}).get("type")
    if len(_sel) == 0:
        _summary = mo.md(
            f"_No selection. {_active.sum()} of {len(complete)} filters remain after "
            f"{len(_state.get('filters', []))} Keep/Exclude step(s). Draw a box or lasso in any cell._"
        )
    else:
        _per = _sel.groupby("site").agg(
            filters=("id", "size"), first=("date", "min"), last=("date", "max"),
            **{f"median {c}": (c, "median") for c in columns.value},
        )
        _per["share of site in view"] = (_per["filters"] / _pool["site"].value_counts().reindex(_per.index)).map("{:.0%}".format)
        _summary = mo.vstack([
            mo.md(f"**{len(_sel)}** filters in the {_what} selection, out of {len(_pool)} in view"),
            mo.ui.table(_per.round(3).reset_index(), selection=None, label="Selection by site"),
        ])
    _summary
    return


@app.cell
def _(columns, complete, mo, pair, pair_ui):
    _ = pair_ui.value
    _sel = complete.iloc[pair.get_indices()]
    mo.ui.table(
        _sel[["id", "site", "date", "season", *columns.value]].round(3),
        label="Selected filters (open one in the gallery's sample drawer by its id)",
        page_size=10,
    ) if len(_sel) else None
    return


if __name__ == "__main__":
    app.run()
