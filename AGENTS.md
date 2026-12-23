# AGENTS.md

Guidance for AI agents (and new humans) working in this repo. Lives at the
repo root so it's discoverable from any working directory. Read this before
touching notebooks or `scripts/`.

## Scope

This repo has several subprojects; the active analysis area is
**`research/ftir_hips_chem/`** — multi-site aethalometer + filter chemistry
across Beijing, Delhi, JPL, and Addis Ababa. The conventions below apply
there. Other areas (`src/`, top-level `scripts/`, `notebooks/archive/`) use
different patterns — do not mix them.

## Python environment

Python 3.13 is the recommended interpreter. The environment is defined by
`pyproject.toml` and `uv.lock`; create it with `uv sync --python 3.13 --extra vibes` and run
repo commands with `uv run`. Without `--extra vibes` (cvxpy) 14 VIBES-continuum and closeout-acceptance
tests fail on import; CI installs it the same way. Do not use the macOS system `python3`, which lacks
the scientific dependencies. Run `uv run aeth doctor` to verify the active
environment and data paths before executing notebooks or pipelines.

Machine-specific locations (Drive root, dataset overrides, `ZOER_URL`,
OpenResearch) go in the gitignored repo-root `.env`; `.env.example` lists every
variable. `aethmodular_cli/env.py` loads it from the central resolvers
(`pls_transfer.py` and so `data_paths.py`, `scripts/common/paths.py`, the CLI;
deliberately not `config.py`, whose hash the frozen audits pin), so never
write `/Users/<name>/...`, a Drive account, or a server URL into code, docs, or
receipts. Read the variable, and record paths with `env.display_path()`.

## Where things live (paths from repo root)

```
aethmodular/
├── AGENTS.md                            # <-- this file
├── CLAUDE.md                            # pointer to this file
├── README.md
├── docs/                                # repo-layout.md, open-items.md, etc.
├── src/                                 # production visualization system (separate)
├── research/ftir_hips_chem/             # <-- the main active workspace
│   ├── scripts/                         # all reusable logic lives here
│   │   ├── __init__.py                  # re-exports everything; one-stop import
│   │   ├── config.py                    # SITES, paths, MAC_VALUE, flow periods
│   │   ├── outliers.py                  # EXCLUDED_SAMPLES + exclusion API
│   │   ├── data_matching.py             # load + match aeth/filter data
│   │   ├── etad_factors.py              # ETAD PMF factor loaders + match helpers
│   │   ├── flow_periods.py              # before/after flow-fix period helpers
│   │   ├── prep.py                      # to_ugm3, find_repo_root
│   │   ├── optics.py                    # AAE + source classification
│   │   ├── pls_transfer.py              # FTIR PLS calibration transfer
│   │   └── plotting/                    # standardized plot package
│   │       ├── __init__.py              # PlotConfig (global state)
│   │       ├── crossplots.py            # scatter + regression
│   │       ├── timeseries.py            # time-series BC/wavelength
│   │       ├── distributions.py         # histograms, boxplots, CDFs
│   │       ├── comparisons.py           # before/after, threshold tiles
│   │       ├── overlays.py              # axes-level primitives (take ax=)
│   │       └── utils.py                 # regression stats, axis helpers
│   ├── addis_01..05_*.ipynb             # Addis analyses (use scripts/)
│   ├── notebooks/archive/               # old executed/scratch notebooks
│   ├── workflows/                       # one-off/report asset builders
│   ├── Filter Data/                     # raw + unified filter datasets
│   ├── AERONET/                         # local-only AERONET exports (git-ignored)
│   ├── processed_sites/                 # resampled aethalometer pickles
│   └── output/                          # generated figures (git-ignored usually)
```

All paths in this doc are **relative to repo root** unless they appear inside
a notebook setup cell (where they're relative to the notebook that contains
them).

## Organization conventions

- Keep active analysis notebooks at `research/ftir_hips_chem/`.
- Move executed notebook copies to `research/ftir_hips_chem/notebooks/archive/executed/`.
- Move scratch, copy, or superseded notebooks to `research/ftir_hips_chem/notebooks/archive/scratch/`.
- Put generated tables under `research/ftir_hips_chem/output/tables/`.
- Put generated figures under `research/ftir_hips_chem/output/plots/`.
- Put resampled aethalometer pickles under `research/ftir_hips_chem/processed_sites/`.
- Put local AERONET exports under `research/ftir_hips_chem/AERONET/` (git-ignored).
- Keep `scripts/` for importable reusable logic. Put one-off deck/report builders in `research/ftir_hips_chem/workflows/`.

## Standard notebook setup cell

Every notebook under `research/ftir_hips_chem/` should start with this. Do
not invent your own plot style or redefine season colors inline.

```python
import sys
# For notebooks inside research/ftir_hips_chem/:
sys.path.insert(0, './scripts')
# For notebooks under notebooks/ (e.g. plotting_gaps_scenarios.ipynb):
# sys.path.insert(0, '../research/ftir_hips_chem/scripts')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Config + data
from config import (
    SITES, PROCESSED_SITES_DIR, FILTER_DATA_PATH,
    AERONET_DATA_DIR, WEATHER_DATA_DIR, MAC_VALUE,
)

# Exclusions (use these — do not hand-filter)
from outliers import (
    EXCLUDED_SAMPLES, MANUAL_OUTLIERS,
    apply_exclusion_flags, apply_threshold_flags,
    get_clean_data, print_exclusion_summary,
)

# Data loading / matching
from data_matching import (
    load_aethalometer_data, load_filter_data,
    match_aeth_filter_data, match_all_parameters,
)
from etad_factors import load_etad_factor_contributions, match_etad_factors

# External datasets — these resolve their own location, so do NOT hardcode a
# Drive path. Each checks an env var, then a config constant, then discovers the
# Drive mount: AETHMODULAR_AERONET_DIR / AETHMODULAR_IMPROVE_DIR.
from aeronet import load_aeronet, aeronet_dir, COLS as AERONET_COLS
from improve_io import load_improve_clean

# Plotting — importing the package auto-applies the white-background default
# style (apply_default_style()). Do NOT call plt.style.use('seaborn-v0_8-darkgrid')
# afterwards — it re-adds the grey axes facecolor we don't want.
from plotting import PlotConfig, crossplots, timeseries, distributions, comparisons
from plotting.utils import calculate_regression_stats

PlotConfig.set(sites='all', layout='individual', show_stats=True, show_1to1=True)
```

### Plot style — why the background is white

The plotting package applies a white-background default the moment you
`import plotting` (via `apply_default_style()` in `plotting/__init__.py`).
This matches the look in `Analysis_Tasks_Jan2025.ipynb` and prints/publishes
cleanly. If a notebook upstream called `plt.style.use('seaborn-v0_8-darkgrid')`
and you want to reset mid-session:

```python
from plotting import apply_default_style
apply_default_style()
```

If you genuinely want a different style (e.g. ggplot for one figure), call
`plt.style.use(...)` **after** importing plotting, and call
`apply_default_style()` when you're done.

## The standard analysis recipe

Load → match → flag exclusions → get clean data → plot. Every analysis
notebook should follow this flow unless there's a documented reason not to.

```python
# 1. Load
aeth = load_aethalometer_data()            # dict[site] -> DataFrame
filters = load_filter_data()                # DataFrame

# 2. Match per site
matched = match_aeth_filter_data(
    'Beijing', aeth['Beijing'], filters, SITES['Beijing']['code']
)

# 3. Flag exclusions (adds is_excluded / exclusion_reason columns)
matched = apply_exclusion_flags(matched, 'Beijing')
matched = apply_threshold_flags(matched, 'Beijing')  # optional

# 4. Audit
print_exclusion_summary(matched, 'Beijing')

# 5. Clean subset for stats & plots
clean = get_clean_data(matched)

# 6. Plot — use the module, not inline matplotlib
crossplots.bc_vs_ec(clean)
timeseries.bc(aeth['Beijing'], wavelength='IR')
```

**Never** drop rows by hand (`df = df[df['col'] < x]`) for exclusion purposes.
Add the sample to `outliers.EXCLUDED_SAMPLES` with a reason, or add a rule to
`MANUAL_OUTLIERS`. The exclusion system is *flagging-based* (non-destructive):
it adds `is_excluded` / `is_outlier` columns so you can always inspect what
was removed and why.

### Adding a new exclusion

Edit `scripts/outliers.py`, append to `EXCLUDED_SAMPLES[<site>]`:

```python
{
    'date': 'YYYY-MM-DD',
    'filter_id': 'SITE-XXXX' or None,
    'aeth_bc_approx': <value>,
    'filter_ec_approx': <value>,
    'reason': 'Why this sample is excluded (be specific — EC contamination,
               flow anomaly, instrument malfunction, etc.)',
}
```

Every exclusion needs a `reason`. Reviewers read these.

## Plotting module API

### PlotConfig (global state)

Set once at the top of a notebook. All plotting functions read from it.

| Key | Default | Meaning |
|---|---|---|
| `sites` | `'all'` | `'all'`, a list, or a single site name |
| `layout` | `'individual'` | `'individual'`, `'grid'`, `'combined'` |
| `figsize` / `figsize_grid` | `(10,8)` / `(14,12)` | figure dims |
| `show_stats` | `True` | overlay R²/slope/n box |
| `show_1to1` | `True` | 1:1 reference line |
| `equal_axes` | `True` | 1:1 aspect ratio |
| `marker_size` | `80` | scatter marker size |
| `font_size` / `title_size` | `11` / `13` | typography |
| `dpi` | `100` | figure dpi |

Helpers: `PlotConfig.get_site_color(site)`, `PlotConfig.get_sites_list()`,
`PlotConfig.reset()`, `PlotConfig.show()`.

### What's available

| Module | Functions | Use for |
|---|---|---|
| `crossplots` | `scatter`, `bc_vs_ec`, `hips_vs_ftir`, `hips_vs_aeth`, `with_iron_gradient` | scatter + regression with per-site or combined layout |
| `timeseries` | `bc`, `bc_multiwavelength`, `data_completeness`, `filter_vs_aeth`, `flow_ratio` | time-series BC, completeness, flow QC |
| `distributions` | `bc_boxplot`, `wavelength_boxplot`, `smooth_raw_histogram`, `uv_ir_ratio_histogram`, `correlation_matrix` | distributions & correlation heatmaps |
| `comparisons` | `before_after_outliers`, `threshold_analysis`, `flow_periods`, `summary_bars` | before/after panels, threshold sweeps |
| `utils` | `calculate_regression_stats`, `add_regression_line`, `add_one_to_one_line`, `add_stats_textbox`, `style_axes`, `create_grid_layout` | low-level helpers if extending a plot |

### Layouts

`layout='individual'` → one figure per site.
`layout='grid'` → all sites in a 2×2 grid.
`layout='combined'` → all sites overlaid on one axes (color by site).

### Outlier visualization in plots

`crossplots.scatter(..., outlier_col='is_excluded')` highlights excluded points
as red X's on the "before" panel in `comparisons.before_after_outliers`. For
standalone scatters the default is to plot clean data only.

### Reporting correlation / regression strength

Prefer **R²** over raw `r` when ranking or describing relationship strength in
figures, summary tables, and mechanism screens. Keep signed `r` (Pearson or
Spearman) only when the direction matters, and label it clearly as `r` alongside
the corresponding `R²` if both are shown.

## Known gaps (where you still need inline matplotlib)

The module covers the common cases but not everything. When you hit these,
add inline matplotlib **on top of** a standard plot (retrieve the figure/axes
via `plt.gcf()` / `plt.gca()`) rather than rebuilding from scratch. If you
find yourself doing any of these in more than one notebook, raise it — it's
a candidate for promotion into `plotting/overlays.py`.

Current inline patterns used across notebooks:

1. **Seasonal/period shading** — Ethiopia seasons shaded via `ax.axvspan`.
   **Do not redefine the season dict inline.** The canonical calendar shipped in
   `config.ETHIOPIA_SEASONS` (`scripts/config.py`) and carries its own colors:
   ```python
   from config import ETHIOPIA_SEASONS, season_for_month

   for name, spec in ETHIOPIA_SEASONS.items():
       # spec['months'] -> list[int], spec['color'] -> hex
       ...
   ```
   Keys are `'Dry (Oct-Feb)'`, `'Belg (Mar-May)'`, `'Kiremt (Jun-Sep)'`; colors
   are unchanged from the older inline dict (`#E67E22` / `#27AE60` / `#3498DB`),
   so migrating a notebook does not change its output. Older notebooks still
   carry an inline `SEASON_COLORS` with `'Dry Season'`-style keys — those are the
   migration backlog, not the pattern to copy. Still planned:
   `plotting.overlays.add_seasonal_shading(ax)`.

   **If you need the other February convention, select it by name — never
   redeclare a calendar inline.** Dry-owns-February and Belg-owns-February are
   both published Ethiopian calendars, so `config` registers both:
   ```python
   from config import resolve_seasons, season_for_month, season_convention_name

   seasons = resolve_seasons('belg_feb')   # or 'dry_feb' (the default)
   season_for_month(2, seasons)            # -> 'Belg (Feb-May, short rains)'
   season_convention_name(seasons)         # -> 'belg_feb', for labelling output
   ```
   February is a high-BC month, so the two calendars do NOT give interchangeable
   seasonal means. Say which convention you used whenever you report seasonal
   statistics; `season_convention_name()` returns `'custom'` for an unregistered
   mapping so a report can never imply a non-standard calendar was canonical.
   `ETAD_Factor_Analysis.ipynb` is the one notebook on `'belg_feb'`.
   Moving February is not cosmetic for season-specific calibrations: see
   `addis_feb_season_sensitivity_20261028.ipynb` and docs/site-seasonality.md.
   The four-site calendars in `src/config/multi_site_seasons.py` are versioned the same way:
   `research_2026_04` (default, legacy outputs) and `local_2026_10` (the gallery's bins). Pass the id.

2. **Reference / threshold lines** — `ax.axhline`, `ax.axvline` for flow ratio
   (target 3.0, the 1:3 split; unfixed 1.2, 55:45), smooth/raw thresholds (1, 2.5, 4, 5 %), AAE source-region
   boundaries (fossil fuel / mixed / biomass). Some are hardcoded inside
   `timeseries.flow_ratio` and `distributions.smooth_raw_histogram` — don't
   duplicate those calls on top.

3. **Event date markers** — flow-fix dates are in
   `config.FLOW_FIX_PERIODS[<site>]`. Draw with
   `ax.axvline(pd.to_datetime(FLOW_FIX_PERIODS[site]['before_end']), ...)`.
   Do **not** hardcode the date.

4. **Uncertainty bands** — `ax.fill_between(x, q25, q75, alpha=0.08)` for
   percentile ranges. Used in `smoothing_comparison.ipynb` and `addis_05*`.

5. **PMF region highlights** — `ax.axvspan(pmf_min, pmf_max, alpha=0.08)`
   for date-range emphasis (ETAD factor analysis).

## Regression on a comparison plot — read this before fitting

**If a panel draws a 1:1 line, do not report an OLS slope alone.** The 1:1 line
asserts both axes measure the same quantity, so *x* carries measurement error
too, and ordinary least squares of y-on-x is biased toward a shallower slope
(regression dilution). Report an errors-in-variables slope beside it:

```python
from plotting.utils import calculate_regression_stats

stats = calculate_regression_stats(x, y, errors_in_variables=True)
stats['slope']                  # OLS, unchanged
stats['deming_slope']           # errors-in-variables
stats['slope_attenuation_pct']  # how much OLS understates it
```

`plotting.overlays.crossplot_on_axes` does this **automatically** whenever
`one_to_one` and `equal_axes` are on, and prints both in the stats box — prefer
it over hand-drawing the panel.

Why it matters here, measured on `unified_filter_dataset.pkl`: for Fabs/MAC vs
EC the Deming slope is **22–37 % steeper** than OLS (ETAD 1.898 → 2.379). Where
two variables already track each other closely the two agree to 0.0 %, so the
gap is dilution, not estimator noise. Across the estate 114 of 115 one-to-one
panels currently report OLS only.

`deming_lambda` defaults to 1.0 (orthogonal, equal error variance). Pass
`sigma_x=`/`sigma_y=` when you know the measurement uncertainties: the
*direction* of the correction is robust, its *magnitude* depends on lambda.

**For HIPS you do know sigma_x — don't accept the default.** The `Uncertainty`
*column* is indeed empty on `HIPS_Fabs` rows, but the value is not missing: it is
carried as its own `HIPS_Uncertainty` parameter, populated 190/190 for ETAD with
median 2.9075 Mm⁻¹ (6.17% of median Fabs). `HIPS_MDL` is stored the same way.
Read it as a parameter row, not as a column on the Fabs row:

```python
unc = etad[etad.Parameter == 'HIPS_Uncertainty']['Uncertainty']
```

With sigma_x = 0.308 µg/m³ (that uncertainty ÷ MAC) against sigma_y ≈ 0.531 from
the AIRSpec held-out TOR RMSE, lambda* = (sigma_y/sigma_x)² ≈ **2.96**, not 1.0.
That matters: on the AIRSpec setup, lambda = 1 puts the errors-in-variables
intercept at −2.66 while lambda* puts it at −2.09, so defaulting to 1.0
overstates the correction by ~55%.

OLS remains correct when x is genuinely a controlled or known-exact predictor
(calibration standards, nominal loadings) — those panels have no 1:1 line, and
`crossplot_on_axes` leaves them alone.

## Figure resolution

Do not hardcode a `savefig` dpi. `config.SAVEFIG_DPI` (200) and
`config.FIGURE_DPI` (110) are applied by `apply_default_style()`, which runs on
`import plotting`. An explicit `savefig(dpi=...)` still wins where a figure
family genuinely needs a different value.

## Notebook coverage (current state)

| Notebook | Plotting module | Exclusions | Notes |
|---|---|---|---|
| `Analysis_Tasks_Jan2025` | ✅ | ✅ | |
| `Example_Modular_Analysis` | ✅ | ✅ | template for new analyses |
| `FlowFix_BeforeAfter_Analysis` | ✅ | ✅ | inline flow-fix date markers |
| `Task_Analysis_Notebook` | ✅ | ✅ | |
| `primary_tasks_notebook` | ✅ | ✅ | |
| `addis_01_source_apportionment` (+`_daily`) | ✅ | ✅ | inline AAE region shading |
| `addis_02_temporal_patterns` (+`_daily`) | ✅ | ✅ | inline seasonal shading |
| `addis_03_meteorology` (+`_daily`) | — | ✅ | custom met plots |
| `addis_05_diurnal_wavelength_analysis` | — | ✅ | inline uncertainty bands |
| `multisite_diurnal_wavelength_analysis` | ✅ | ✅ | |
| `HIPS_Aeth_SmoothRaw_Analysis` | ✅ | ❌ | smooth/raw compare — exclusions skipped by design |
| `addis_04_aeronet` (+`_daily`) | ❌ | ❌ | AERONET-only; not wired in yet |
| `source_apportionment_regression` | ❌ | ❌ | legacy — migrate before extending |

When creating a new notebook, follow the `Example_Modular_Analysis.ipynb` or
`addis_01_source_apportionment.ipynb` pattern.

## Gallery maps and controls (geo-toolkit submodule)

The gallery's maps and drag-or-type number fields come from
[`@pgmaps/geo-toolkit`](https://github.com/ahzs645/geo-toolkit), the git
submodule `gallery/packages/geo-toolkit` (run `git submodule update --init`).
Build new map features on it: `gallery/app/src/components/GeoMap.tsx` (offline
MapLibre basemap) and `components/ScrubField.tsx` (number fields; use it, not
`<input type="range">`). What the toolkit lacks goes into the toolkit repo
first (its AGENTS.md lists the checks), then the submodule pointer moves here.
`npm install` in `gallery/app` builds it (`scripts/ensure-toolkit.mjs`).

## Gallery charts: extend the shared pieces, never redefine them

The gallery kept growing one-off copies of the same machinery (hover, focus,
hit testing, scales, legends), and each copy drifted: slower, or with a bug the
shared one had already fixed. Before drawing anything in `gallery/app`, find
the shared piece in [docs/gallery-chart-standards.md](docs/gallery-chart-standards.md)
§1 and `gallery/README.md` "Define it once", and use it. If it cannot do what
you need, **extend the shared piece** (and keep its other callers working);
do not work around it in your chart, copy it, or write a second version
beside it. If two charts need the same new thing, it belongs in
`components/` or `lib/`, not in either chart.

The pieces most often re-written by hand, and where they live: site and
season colours (`lib/siteColours`, never `meta.sites.find(...)?.color` or a
typed Tableau hex), statistics (`lib/stats` only), loading (`lib/data`
`useLoaded`/`useExport` with `LoadState`, never a `let live` effect), label
gutters (`lib/fitLabel`, never characters × px), modals (`components/Dialog`),
heat maps (`HeatMatrix`, `SiteMonthMatrix`), bar rows (`BarRows`), x-y
scatters of two different quantities (`ScatterPlot`), panels on one time axis
(`StackedPanels`), multi-panel figures (`Panels`, `FacetGrid` and `PanelGrid`,
with the panel group's `share` for shared ranges and `usePanelPick` for the
reader's panel choice). Tooltips on bars, cells and bands use `tip.bind`, never
a native `<title>` beside it (`gallery/app/src/lib/tooltips.test.mjs`).

**Points that stand for filters** (crossplots, timelines, strips, outliers)
go through `components/ScatterLayer.tsx`. Give it the marks (memoised with
`useMemo`, not depending on the hover), their positions (`xy`, memoised), the
filter id (`idOf`), how the focused one looks (`focus`) and the tooltip
(`tipOf`). It provides the hover shared across the gallery, the dashed ring
on a pin, click to open the record, the right-click filter menu, and one
pointer layer that picks the nearest point. Fits, labels and lines that sit
over the dots go in its `children`. Do not:

- put `onMouseEnter`/`onClick` on each mark, or a per-mark invisible hit
  circle (`components/HitLayer` finds the nearest point);
- restyle or reorder every mark on hover (`FocusLayer` draws the focused
  filter again on top and dims the group with one class);
- call `useHighlight()` with no keys in a chart: it re-renders on every hover
  anywhere. Use `useHighlightActions()` to pin, open or brush, and
  `useHighlight(keys)` to read the hover of your own filters;
- clear a stuck hover by hand: `lib/highlight` clears a hover whose mark has
  gone or that the pointer has left.

The scatter matrix (`charts/correlation/Correlogram.tsx`) arranges the same
pieces on an overlay because it draws up to ~140,000 dots; follow it only for
that kind of density. Marks that are not single filters (hex bins, medians,
table rows, whole spectra) keep their own hover.

**Performance rules for dense SVG**, all learned from traces:

- memoise every array, object or scale you pass down (`useMemo`, keyed on
  e.g. `domain.join()`): a tooltip re-renders the chart, and a fresh array
  redraws every memoised child (the matrix redrew 30 panels per mouse move);
- no CSS transitions on thousands of marks (the `.animated` class animates
  every circle; dense layers opt out), and no `:has()` on `html`/`body`
  (it restyled the whole page on every node insert);
- a state class over many marks changes one property of their group
  (`.scatter-dots.has-focus` is group opacity), never a rule per mark:
  Chrome restyles every descendant matching such a rule. Past tens of
  thousands of marks, change nothing inside their `<svg>` at all: any change
  there repaints every dot, so the matrix keeps its dots alone in one `<svg>`
  and draws the dimming veil, focus and pointer layer in an overlay `<svg>`.

`gallery/app/src/lib/pointLayers.test.mjs` fails on the first four patterns
above and on a root `:has()`; a genuine exception goes in its `ALLOWED` list
with the reason. To measure a change, profile the built app (`vite preview`)
with Playwright and Chrome's performance metrics and compare it with the live
site, phase by phase (script, style, paint), not by counting events.

## Gallery data (rebuild, don't hand-edit)

`gallery/app/public/data/` is generated. `gallery/data/rebuild.py` lists every
step that makes it (script, inputs, outputs, order); run it through
`uv run aeth gallery plan | rebuild | check`. When you add an exporter, add a
step there and run `uv run aeth gallery markdown --write`, or
`tests/test_gallery_rebuild.py` fails. Before publishing, run
`uv run aeth gallery check`: it includes the check that the private sections
(`instruments`, `research` in `gallery/app/src/sections/sections.json`) leave
no data paths in the public build. Without Drive for Desktop, run
`uv run aeth drive mirror` to copy the raw data down. Keep the folder id in
`.env` as `DAVIS_DRIVE_FOLDER_ID` and never commit the share link. Treat the
mirror as data and never run its scripts. The full guide, and the matching
rules (filter windows, MA350 "Time local" is UTC, AAE from absorption, AERONET
absorption trusted only where AOD 440 ≥ 0.4), is in [docs/gallery-data-pipeline.md](docs/gallery-data-pipeline.md).

## Data join quirks (easy to get wrong)

- **PMF source shares are K_F shares of organic matter.** In
  `ETAD Factor Contributions .csv`, `K_F1`–`K_F5` are each source's organic
  matter in µg/m³, and the paper reports its sources from them (charcoal 37 %,
  wood 25 %, fossil fuel 17 %, polluted marine 12 %, sea salt 9 % over the 102
  filters pooled). `GF1`–`GF5` are the factors' *spectral amplitudes* (sum
  0.03–0.46 per row): `K_F = k × GF / volume`, with one `k` per factor, and `k`
  differs up to 3.6-fold between factors. They are not mass fractions of
  anything, and normalizing them gives other shares (charcoal 20 %, fossil fuel
  26 % pooled) and another dominant source on 40 of the 102 filters. Keep the
  published factor order and names. **Don't hand-roll this**; use the helpers:
  ```python
  from etad_factors import source_shares, add_dominant_source
  factors = add_dominant_source(source_shares(load_etad_factors_with_filter_ids()))
  # option, for the notebooks that used the amplitudes: source_shares(factors, basis="GF")
  ```
  `normalize_gf_fractions` still works and is that `GF` option. The helpers also guard the all-zero row (NaN rather than inf) and the all-NA
  `idxmax` that raises in newer pandas.
- **ETAD join chain:** `ETAD Factor Contributions .csv` (oldDate `M/D/YYYY`) →
  `ETAD Filter ID.csv` (oldDate `YYYY-MM-DD`) → merged on parsed `date`. Use
  `load_etad_factors_with_filter_ids()`. `base_filter_id` strips the `-N`
  suffix to match `unified_filter_dataset.pkl` FilterId format
  (`ETAD-0035-3` → `ETAD-0035`).
- **Date-column notebooks** (`addis_02.5_temporal_patterns_filter`) use
  `pd.merge(df, factor_merge, on='date')`. All other notebooks map via
  datetime index: `df.index.normalize().tz_localize(None)`.

## Reader-facing names for the calibration work

Figures, decks, notebooks and the gallery use the names agreed with Ann on
2026-09-23 in [docs/naming-conventions.md](docs/naming-conventions.md) (mirrored
in `gallery/app/src/lib/labels.ts`): **calibration set** (IMPROVE filters a model
is built on), **cross-validation** (IMPROVE sites held out of it), **test set**
(the Addis filters); "spline baseline" for AIRSpec; "raw spectra"; Deming only,
no OLS, on comparison plots. Internal codes (k, AIRSpec, held-out TOR) do not go
on reader-facing figures without those names.

## Carbon measurement provenance — do not infer TOR from ChemSpec

The four focus sites in `unified_filter_dataset.pkl` (CHTS/Beijing,
INDH/Delhi, USPA/JPL, ETAD/Addis Ababa) have **no thermal-optical EC or OC
reference on their SPARTAN filters**. SPARTAN public ChemSpec `EC PM2.5` and
`OC PM2.5` are FTIR-derived products (method codes 217/218), not TOR/TOT.
`ChemSpec_EC_PM2.5` and `ChemSpec_OC_PM2.5` are public, two-decimal reports
of the same FTIR-derived products as the in-house `EC_ftir` and `OC_ftir`.
In the gallery export, 494 physical filters have both EC feeds; their median
absolute difference is
about 0.003 µg/m³. Their near-perfect correlation is a duplicate-product
check, **not independent method agreement or validation**. Do not label a
ChemSpec carbon column “TOR,” fit `EC_ftir` against `ChemSpec_EC_PM2.5` as a
validation, or count the two feeds as separate observations.

`HIPS_Fabs` is a separate optical readout on matched SPARTAN filters, reported
in Mm⁻¹. `HIPS_Fabs / MAC_VALUE` is an optical BC conversion, not another
independent carbon measurement; the matched public BC product generally uses
MAC 10. A HIPS-vs-FTIR crossplot is a transfer/optical-agreement diagnostic;
it cannot establish
EC accuracy without an outside EC reference. Check public BC method codes
before assuming every network BC row came directly from HIPS: some are
HIPS–SSR curve estimates.

**TOR belongs to a different population here.** IMPROVE supplies the
thermal-optical EC used to train and test FTIR calibrations. A held-out
IMPROVE TOR score measures source-domain performance, not accuracy at Addis
or the other SPARTAN sites. The separate five-filter Adama AMOD quartz TOR
campaign is not part of these four SPARTAN site cohorts or the gallery's
filter counts. Site and season chips in the gallery count physical SPARTAN
filters after exclusions, regardless of which measurement fields are present;
check non-null field coverage and matching FilterIds before reporting pairs.
The gallery bins seasons by each filter's own site calendar by default
(Beijing four seasons, Delhi IMD monsoon bins, JPL wet/dry windows, Addis
Bega/Belg/Kiremt; see docs/site-seasonality.md), with site-qualified labels
such as "Beijing · Winter (Dec–Feb)". The Ethiopian `dry_feb`/`belg_feb` month
bins remain as a shared option for like-month comparison across sites. Do not
call those shared bins local Beijing, Delhi, or JPL seasons.
Whether any of these SPARTAN filters were included in the upstream FTIR
calibration training set remains unresolved; the duplicate ChemSpec column
cannot answer that question.

For method-code evidence see `research/spartan_ec_2026_06_16/README.md` and
`_build_01_carbon_methods_audit.py`; for the duplicate-column audit see
`docs/open-items.md` and `research/ftir_ec_phase3/ftir_25_intercept_invariant.md`.
The current claim limits are in `docs/current-research-summary.md`.

## AQRC / Davis database access

For bounded live database reads, start with [docs/aqrc-cli-access.md](docs/aqrc-cli-access.md)
and `$aqrc-cli-access` when installed. Reuse the current private CLI connection
before asking for Windows interaction or preparing a new bundle. Supported
commands include `capabilities`, `probe`, `databases`, `tables`, `views`,
`synonyms`, `objects`, `columns`, `preview`, guarded `query` and filter `notes`.
Queries are single SELECT statements validated by Microsoft's ScriptDom parser;
writes, EXEC, hints, ad hoc external sources and shell commands stay blocked.
Check the remote protocol/capabilities before using new commands: local source
edits do not upgrade a running Windows helper. Keep bridge tokens and
Windows SQL configuration private. `prepare` creates a new token and is for
first setup or deliberate rotation, not routine reconnection. The guide records
verified setup, the authorized Process-scoped policy wrapper, lifetimes and
coverage limits. Historical approval is not blanket authorization for future
policy changes. Full profiles, binary scans and large exports still use the
reviewed Davis survey/export scripts and verified receipts.

## Agent rules

For site-specific seasonal reporting, use [docs/site-seasonality.md](docs/site-seasonality.md).
The gallery's season chips default to each site's local calendar; the
Ethiopian `dry_feb`/`belg_feb` options are shared month bins across all four
sites. PMF is Addis-only and uses the Addis local `belg_feb` mapping by default.
Local month labels alone do not establish measured wet or dry conditions.

Do:

- Always start from the standard setup cell. Import from `scripts/`, not by
  retyping paths or redefining `MAC_VALUE`, site colors, etc.
- Use `apply_exclusion_flags` + `get_clean_data`. Document new exclusions
  with a `reason`.
- Use `PlotConfig.set(...)` once per notebook rather than passing `figsize`
  to every call.
- Prefer `crossplots.scatter` and friends over raw `plt.scatter`.
- When an inline overlay is needed (seasonal shading, event line, etc.),
  copy the canonical pattern from this file's "Known gaps" section so
  colors and semantics stay consistent.
- Gallery charts (`gallery/app/src/charts/`): a new chart reads its height
  from `useFitHeight()` (`lib/chartFit`; null outside a Dashboard tile, so it
  keeps its own height elsewhere), keeps view settings in `useChartOptions` or
  `useSearchParam` rather than bare `useState` (`useTileSetting` is now an
  alias of `useSearchParam`; a moved key lists the old one in `legacy`), draws
  one `ChartFrame`, and
  registers itself in `components/dashboard/registry.tsx` so the Dashboard's
  Add chart menu offers it. Run `npm run index:charts` after adding one.

Don't:

- Don't hand-filter bad samples with `df[df['col'] < x]` for exclusion —
  that silently removes the audit trail.
- Don't `import matplotlib` and build a plot from scratch when a module
  function covers it. If a function is close-but-not-quite, post-process the
  returned axes rather than bypassing.
- Don't rebuild an axes-level plot by hand. `plotting_legacy.py` was deleted
  2026-07-26; use `plotting.overlays` when you need to draw onto an axes you
  already hold (`scatter_on_axes`, `iron_gradient_on_axes`,
  `bc_timeseries_on_axes`). Everything else should use the figure-owning
  `crossplots` / `timeseries` / `distributions` / `comparisons` modules.
- Don't redefine site colors — read from `SITES[site]['color']` or
  `PlotConfig.get_site_color(site)`.
- Don't commit generated PNGs unless asked.
- Don't hardcode flow-fix dates — read from `config.FLOW_FIX_PERIODS`.
- Don't compute AAE inline. Use `optics.aae` / `optics.aae_from_columns`. Four
  notebooks used `ln(IR/UV)/ln(880/375)`, the exact negative of the standard
  `AAE = -ln(b_short/b_long)/ln(wl_short/wl_long)`; that is always <= 0 for real
  aerosol, so every sample classified as fossil fuel. The helper raises if the
  wavelengths are passed short/long the wrong way round.
- Don't assume what `hips_fabs` is in. `pivot_filter_by_id` returns Mm^-1;
  `match_all_parameters` returns the same name already divided by `MAC_VALUE`.
  Pass `hips_units='both'` and reference `hips_bc_ugm3` when you mean ug/m3.
- Don't hardcode channel wavelengths. Use `config.WAVELENGTHS_NM` (MA350:
  375/470/528/625/880). The AE33 set (370/520/660) is a *different instrument* —
  `config.AE33_WAVELENGTHS_NM`, for `BC1..BC7` exports only. Mixing them inflates
  AAE(Red,IR) by ~16 % and roughly doubles any biomass fraction derived from it.
- Don't hand-write the FilterId replicate strip. Use `base_filter_id` /
  `add_base_filter_id`, or `config.BASE_FILTER_ID_PATTERN` directly.

## Quick reference

```python
# Set up
PlotConfig.set(sites='all', layout='individual')

# Standard exclusion flow
matched = apply_exclusion_flags(matched, site_name)
matched = apply_threshold_flags(matched, site_name)
print_exclusion_summary(matched, site_name)
clean = get_clean_data(matched)

# Standard plots
crossplots.bc_vs_ec(clean)
crossplots.hips_vs_ftir(clean)
timeseries.bc(aeth[site], wavelength='IR')
distributions.bc_boxplot(clean)
comparisons.before_after_outliers(matched, x_col='aeth_bc', y_col='ec')
```
