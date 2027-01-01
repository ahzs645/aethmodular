# gallery/ — the notebook figure estate, as an interactive gallery

## Seasonal carbon in Addis Ababa

Open **Investigations → Meetings → Dec 11, 2026 · Seasonal carbon**.
[Results, filter matching, weather adjustment and rebuild commands](../docs/notes/seasonal-carbon-2026-12-11.md)
also cover the separate Python PMF comparison in Research diagnostics.

## Optional free-form chart builder

Open **Display and data settings → Interface → Free-form chart builder → On**,
then **Open chart builder** or **Charts → Chart builder**. It is off by default
and remembered per browser. A direct `#tab=builder` link offers the same opt-in.
Restricted share builds offer it only when `builder` is in `VITE_SHARE_TABS`.

This workspace embeds [Graphic Walker](https://github.com/Kanaries/graphic-walker)
for combinations the curated charts do not offer: multiple measures, arbitrary
Rows/Columns encodings, and nested site/season facets. Use it to discover a figure,
then review and implement recurring figures with the gallery's shared chart pieces.
It is an exploration page, not a Dashboard tile or an automatic promotion path.
Gallery regression, linked point selection, and publication export remain features
of the curated charts. Graphic Walker supplies its own chart controls and exports.

The builder receives the existing filtered `rows` and declared `meta.fields`:
network/site, date, season, PMF and hand exclusions have already been applied;
units, MAC and ratios come from the existing view transformation. Hidden duplicate
ChemSpec carbon fields stay hidden. Missing/nonfinite measurements remain null,
zero is retained, and site/season labels and colours come from gallery metadata. Field identifiers
encode both the original name and unit to avoid Vega path interpretation and
unit collisions. Aggregation starts **off**; choose an appropriate mean/median
when aggregating concentrations. No server computation or AI endpoint is configured.

**Download draft** saves versioned chart definitions, field metadata, the gallery
URL hash, filter IDs, export timestamp, source-generation timestamp, units basis,
MAC and season convention. It does not save measurement rows. **Import draft**
requires matching fields/units and applies the definitions to the current selection;
it does not restore data or filters. A gallery share link carries gallery filters,
not builder definitions. Download the draft before reloading the page. The current
session retains up to eight field/unit schemas across tab switches; changing schema
starts a separate draft, and returning to a retained schema restores its charts.

The editor is a React component in the same page, with an open shadow root for
style isolation. It uses the gallery's colours and typography, compact framing,
and a responsive field list. `app/src/components/chartBuilder/GraphicWalkerAdapter.tsx`
contains the vendor component and public chart import/export API. The adjacent
theme module contains the small amount of CSS tied to upstream markup.
`GraphicWalkerWorkspace.tsx` handles gallery draft actions and session retention;
`app/src/lib/chartBuilder.ts` handles data/field conversion and draft validation.
The opt-in wrapper in `app/src/pages/ChartBuilderPage.tsx` imports the editor only
when enabled and opened and provides an error boundary.

Version **0.4.82** is pinned with its styled-components 5 peer because
0.4.83 and newer require React 19; the gallery uses React 18. The build checks
that the installed dependency matches the reviewed adapter version. A browser
script constructs a faceted chart through the actual shadow-root controls and
reopens frozen saved charts to detect upgrade regressions. See the
[integration and upgrade guide](app/docs/graphic-walker-integration.md) for the
contract, commands and compatibility fixtures. The package includes a remote
Leaflet stylesheet request even for non-map charts; data computations stay in the
browser. Its sizable editor bundle is excluded from the ordinary page load.
Upstream branding is retained; the pinned source's Apache and branding licenses
ship in `app/public/licenses/graphic-walker.txt` and are linked from the builder.

Equations are typeset by [KaTeX](https://katex.org), bundled from npm and loaded
on first use (`app/src/lib/katex.ts`; `components/Tex` for inline and numbered
equations). Graphs of connected, draggable equations (`components/FormulaGraph`)
use the front-end of [wigglystuff](https://github.com/koaning/wigglystuff)'s
FormulaDAG, vendored in `app/src/vendor/wigglystuff/` (MIT,
`app/public/licenses/wigglystuff.txt`) and patched for KaTeX loading, the page theme,
unit labels on live quantities and arrows to stacked denominators. Its Python layout is ported in `lib/formulaDag.ts`, which a
fixture written by the Python widget checks (`formulaDag.test.mjs`); the HIPS
graphs and their reference values are in `lib/hipsEquations.ts`.

In **Connected**, use **Show units** to label quantities inside their equations.
**Unit flow** traces the units alone or shows **Worked steps** with editable values.
The two displays use the same units as the calculation. A `dim` rule in
`lib/formulaUnits.ts` names its inputs with `@key` and specifies how they combine.
A parameter with a `unitLabel` has its own card for the conversion to metres or
micrograms. Formulas without dependencies stay in **Standalone** when available.

Two things live here, in three subfolders:

1. **A census** of every figure the repo's notebooks draw, classified against
   the chart taxonomy at <https://www.react-graph-gallery.com/>.
2. **A React + D3 app** that rebuilds the recurring chart families as
   interactive charts over the real filter dataset, so a question like
   "does iron track EC at Addis but not Beijing?" is a dropdown rather than a
   new notebook cell.

```
gallery/
├── census/                 # what the notebooks already draw
│   ├── build_census.py     # scans every .ipynb, classifies each figure cell
│   ├── CENSUS.md           # human-readable rollup
│   ├── chart_census.json   # one record per figure cell
│   └── chart_census.csv    # same, flat
├── data/                   # repo data -> JSON the browser can read
│   ├── export_data.py      # the exporter (reads the pickle via scripts/)
│   ├── export_calibration.py       # calibration_explorer batch results -> calibration.json
│   ├── export_calibration_runs.py  # explorer per-filter readouts + diagnostics -> calibration_runs.json
│   ├── export_similarity.py        # frozen AIRSpec/VIBES spectra -> similarity/ (Spectral similarity tab)
│   ├── export_meeting_followup.py  # 17 Sep meeting follow-up tables -> meeting/ (Follow up meeting view)
│   ├── export_satoshi_followup.py  # Satoshi's 2 Oct questions -> satoshi/ (Satoshi 2 Oct view in Meeting)
│   ├── export_oct1_remaining.py    # rest of the 1 Oct list (blank banks, groupings) -> satoshi/ (Satoshi 2 Oct view in Meeting)
│   ├── export_blanks.py            # PTFE blanks behind the VIBES background -> blanks/ (Blanks tab)
│   └── fetch_basemap.py    # one-off Natural Earth download for the map
└── app/                    # the React + D3 gallery
    ├── public/data/        # generated JSON — committed, so the app just runs
    └── src/
        ├── charts/         # one subfolder per react-graph-gallery category
        │   ├── correlation/    Scatterplot (combined / per-site grid; colour or size by a
        │   │                   third variable; brush to select), DensityHexbin,
        │   │                   ConnectedScatter, Correlogram (r matrix / scatter matrix),
        │   │                   SpeciesGraph (groups as a network / tree), AvailabilityHeatmap
        │   ├── distribution/   DistributionPanel (box / box+points / violin / beeswarm),
        │   │                   Histogram (overlay / density / small multiples / mirror
        │   │                   with two-sample statistics), Ridgeline
        │   ├── evolution/      Timeseries (overlay / per-site, synchronized date cursor),
        │   │                   MonthlyBand, SeasonalClock (circular barplot), MonthlyHeatmap
        │   ├── ranking/        CorrelationRanking (lollipop), Barplot, SiteRadar,
        │   │                   ParallelCoordinates (brushable axes)
        │   ├── partOfWhole/    CompositionTreemap (treemap / circle pack / donut / stacked
        │   │                   bars, family → species hierarchy; over time via
        │   │                   CompositionTimeline), FunctionalGroups (the
        │   │                   Composition tab's FTIR functional groups, stacked)
        │   ├── map/            SiteBubbleMap
        │   ├── flow/           MethodSankey (site → EC method → HIPS / season)
        │   ├── pmf/            SourceStack (the composition chart on the PMF sources; by season replaces SourceSeasonality; over time takes a Right axis variable, joined from the filter rows)
        │   └── calibration/    the grid: SpecCurve, CutoffSweep, KSweep, SlopeInterceptTrap,
        │                                 SpectraDumbbell, CrossSiteHeatmap
        │                       one run: CVCurve, RunCrossplot, RunSeries, SplitCheck
        │                       cross-site: CrossSiteTransfer (every site under one calibration,
        │                                   transfer table, site ordering across calibrations)
        │                       cohorts: CohortComposition, SelectionRanking, OverlapMatrix
        │                                (matrix / chord), SpectraOverlay, AnalogLab, HipsYork
        ├── components/     ChartFrame (+ SVG/PNG export), SubsetBar, DateBrush, Legend,
        │                   ColorLegend (continuous ramp + bubble-size key), FieldSelect,
        │                   Axes, SampleDrawer
        ├── hooks/          useGalleryData (loading + responsive size), useTooltip
        ├── lib/            stats (OLS/Deming/KDE/box), highlight (cross-chart hover/pin),
        │                   axes (shared crossplot axis policy), url (hash state), export,
        │                   derived, theme, types
        ├── pages/          CensusPage, CalibrationPage, DashboardPage (full-window tiles for one site,
        │                   compare sites or the network; chart kinds in components/dashboard/registry,
        │                   layout in lib/dashboard, charts fit a tile through lib/chartFit; a new chart
        │                   joins the Add chart menu with registerDashboardChart)
        └── styles.css      the one stylesheet for everything that isn't an SVG mark
```

## Running it

**Header settings.** The **Aa** button opens display and data settings: text size,
theme, options placement and the SPARTAN source. Text size still supports all
charts or the most-visible chart; the SPARTAN source applies to the selected
SPARTAN sites on chart tabs, independently of that display scope.

**Live SPARTAN chemistry.** Choose sites in **Filters**, then **Aa → SPARTAN
data → Live from SPARTAN**. The browser downloads each chosen site's
current `ChemSpecPM25` CSV directly from the public SPARTAN S3 bucket. **Refresh
selected sites** rechecks those files; selecting another site loads that site,
and reloading the page also fetches fresh data. The source choice is remembered
in this browser. The header indicates live/loading status, and **Source and
update dates** lists each file's update date, retrieval time and any fallback.
This is an on-demand refresh, without background polling.

Live mode uses the public file as served, including its missing/withdrawn
measurements. Duplicate reports of a parameter are averaged per physical filter,
nanograms are converted to micrograms, and public BC stays split by its HIPS or
HIPS–SSR-estimate method. Public carbon must identify FTIR. Lab HIPS, functional
groups, native spectra, saved predictions and exclusion flags stay bundled.
Existing bundled physical filters are retained when no longer in the public
file, with their public fields cleared in live mode. Unavailable, empty or
unrecognized public files use the bundled data for that site and show the
reason. **Bundled** restores the saved data. Live mode updates selected-site
chart data; static maps, independent reference populations and frozen analysis
pages keep their exported sources. It does not rewrite exports or the local
raw-data mirror, and does not fetch hourly products or PM10.

**Rebuilding the data.** Every committed file under `public/data/` comes from
a script listed in `gallery/data/rebuild.py`. Run `uv run aeth gallery plan` to
see the steps and which inputs this machine has, `uv run aeth gallery rebuild`
to regenerate them in order, and `uv run aeth gallery check` before publishing.
[docs/gallery-data-pipeline.md](../docs/gallery-data-pipeline.md) covers the
steps, the Drive mirror for machines without Drive, and which sections stay
out of the public build.

**Investigations → Data availability** incorporates the existing SPARTAN product and
HIPS coverage notebooks, four-site FTIR/HIPS/aethalometer day overlaps,
sampling cadence and gaps, the filter inventory, and the historical
SPARTAN–IMPROVE comparison. Repackage its sources with
`uv run python gallery/data/export_availability.py` after `uv run aeth doctor`.
This reuses saved network tables and recomputes study coverage through the
shared loaders; it does not download or refresh remote observations.
See [the source and counting notes](../docs/gallery-data-availability.md).

The bubble map offers **Selected sites**, **All SPARTAN sites** and **All
IMPROVE sites**. Selected sites draws the sites picked in the Filters panel (the
same pick as the chart tabs, starting on the four focus sites) with its season,
date and exclusion choices; old `mapscope=Four focus sites` links open on it.
The site list beside the map only hides and shows sites already drawn. IMPROVE uses its
own measurement picker (TOR EC/OC, absorption, mass, iron and soil) and the
locally available canonical cleaned IMPROVE population. Sample-count bubbles
count all samples in that population, independently of measurement coverage.
The compact, committed `improve_map.json` contains site summaries rather than
individual records; regenerate it with
`uv run python gallery/data/export_improve_map.py` after updating IMPROVE data.
Map scope, focus, measurement and size choices survive in a copied URL.
The validated IMPROVE refresh uses yearly FED Aerosol ZIPs for 2003–2025
and a current-year Query Wizard report. Preliminary `IMPAERPRE` exports stay
outside the gallery cache. The map displays the release dates and any known
absorption coverage gaps. Its sample counts still describe the paired,
positive EC/absorption population, rather than every downloaded measurement.

To refresh, export **IMPROVE Aerosol** (validated) in Query Wizard with all
sites, parameters and fields; the current year and all months; text output,
normalized rows, pipe delimiter, and data plus metadata. Then run:

```bash
uv run aeth doctor
uv run python research/ftir_hips_chem/workflows/refresh_improve_gallery.py --refresh-downloads --query "$IMPROVE_VALIDATED_REPORT"
uv run python gallery/data/export_improve_map.py
uv run python gallery/share/build_share.py
```

Set `IMPROVE_VALIDATED_REPORT` to the downloaded file. Raw downloads, flagged
sample Parquets, checksums, monthly coverage and the comparison with the old
cache live under `research/ftir_hips_chem/output/tables/improve_validated_archive/`.
The previous cache is backed up before replacement. Module A and C flow and
duration records remain separate; missing historical volumes stay missing.

Every scope supports dragging to pan, wheel/pinch zoom and +/− buttons.
IMPROVE opens on the US mainland; **All sites** fits the entire available
network, including Alaska, Hawaii and overseas sites. Bubble radii stay fixed
on screen so zooming does not change the size legend.
The SPARTAN network view uses the local site inventory and public ChemSpecPM25
files, with hollow markers where the selected measurement is unavailable.
The four focus sites keep their canonical colours and names in that network
view. Regenerate its compact summaries with
`uv run python gallery/data/export_spartan_map.py`.

```bash
git submodule update --init --recursive gallery/packages/geo-toolkit gallery/packages/graph-kit
cd gallery/app
npm ci               # postinstall installs and builds both packages (scripts/ensure-toolkit.mjs)
npm run dev          # http://localhost:5178
```

**Shared chart rendering comes from [GraphKit](https://github.com/ahzs645/graph-kit).**
The gallery pins `gallery/packages/graph-kit` and links it as
`@ahzs645/graph-kit`. Existing imports in `src/lib` and `src/components`
forward to the package or bind the gallery's hooks once at module scope.
GraphKit owns axis ranges, fitted ticks, formatting, ink and print colour pairs,
reference lines, statistics, scatter geometry and picking, line and interval
plots, distribution calculations, heat matrices and spectral traces. Gallery
code owns site colours, unit policy, data loading, sample exclusions, linked
selection, field pickers, overlays, menus and exports. Station-specific and
research-specific logic belongs here.

For a change to a renderer, first commit and push it in GraphKit, then update
the submodule pin and run `npm run toolkit` from `gallery/app`. Run the kit's
own numerical and SVG tests with `npm --prefix ../packages/graph-kit test`.
The gallery source guards also inspect the linked renderers.

To compare two full production builds, use the same data, fonts and Chromium
for each. Build both checkouts with `npm run build` and run these commands
from the newer checkout's `gallery/app` directory. Point `CHROMIUM_PATH` at
an installed Chromium or use Playwright's bundled browser.

```bash
npm run test:parity -- /path/to/original/gallery/app/dist /tmp/gallery-before.json
npm run test:parity -- dist /tmp/gallery-after.json /tmp/gallery-before.json
npm run test:dashboard
```

To recheck the saved observations without opening a browser, run
`npm run test:parity -- --compare /tmp/gallery-after.json /tmp/gallery-before.json`.

The parity check visits the catalogue's routes with explanations enabled,
then selects additional sites, topics, archived results, York regression and
a dashboard tile. It exercises empty and unavailable states using isolated browser
responses and a same-field scatter selection. It ignores the elapsed time of
the VIBES solver while retaining its results. It checks every indexed id or title, records each
mounted panel's plotted geometry, text and control counts, and fails on
differences, unmatched entries or unexpected page errors. It complements
Playwright's interaction tests. A matching SVG fingerprint cannot verify
canvas pixels or every possible combination of settings.

**Maps and number fields come from geo-toolkit.** The maps (bubble map, SPARTAN
composition, the site picker's Map… dialog, the TOR study's network map) and the
drag-or-type number fields are built on
[`@pgmaps/geo-toolkit`](https://github.com/ahzs645/geo-toolkit), pinned as the
git submodule `gallery/packages/geo-toolkit` and linked from `package.json`
(`file:../packages/geo-toolkit`). `components/GeoMap` wraps its MapLibre `Map`
over the offline `world.geojson` (no tile server), with a Flat / Globe toggle;
`components/ScrubField` wraps its `ScrubNumberField` (drag sideways, click to
type, arrow keys). The SPARTAN composition's Figure view is the toolkit's
`DonutRingMap`, its Map view `MapDonutMarker`s. Toolkit changes go to that
repository first: commit and push there, then move the submodule pointer here
and run `node scripts/ensure-toolkit.mjs` (or `npm run toolkit` to force a
rebuild). The maps load lazily (`charts/map/lazy.tsx`), so MapLibre is fetched
only when a map is first shown.

(From the Claude desktop app the same server is registered as `gallery` in
`.claude/launch.json`.)

The core JSON in `app/public/data/` (census, filters, meta, pmf, calibration,
calibration_runs, world) is committed, so the Census and Calibration pages run
without touching the pickles. The larger study exports are **gitignored** and
must be regenerated locally before their pages load: `baseline_*`,
`spec_curve.json`, `meeting/` and `similarity/` (see the second block below).
Regenerate after the data or the notebooks change:

```bash
python gallery/census/build_census.py     # re-scan notebooks -> census
python gallery/data/export_data.py        # re-export filter data -> app JSON
python gallery/data/export_calibration.py # calibration explorer batch results -> calibration.json
~/anaconda3/bin/python gallery/data/export_calibration_runs.py  # explorer per-filter readouts (needs the explorer's env)
python gallery/data/export_spec_curve.py  # every scored Addis specification -> spec_curve.json
# meeting follow-up: run the two workflows first (~3 min + ~45 min on 12 threads), then export
uv run --no-sync python research/ftir_hips_chem/workflows/run_meeting_followup_20260917.py
uv run --no-sync python research/ftir_hips_chem/workflows/run_meeting_grid_20260917.py
uv run --no-sync python gallery/data/export_meeting_followup.py
# Satoshi's 2 Oct questions (analog overlap, swap test, VIP, fit ladder, envelope): ~5 min, then export
uv run --no-sync python research/ftir_hips_chem/workflows/run_satoshi_followup_20261002.py
uv run --no-sync python gallery/data/export_satoshi_followup.py
# Rest of the 1 Oct list (blank-bank runs on Drive, fingerprint groupings): ~5 min, then export
uv run --no-sync python research/ftir_hips_chem/workflows/run_oct1_remaining_20261007.py
uv run --no-sync python gallery/data/export_oct1_remaining.py
# Blanks tab (reads the bundle, the capped run and the Drive blank-bank runs): ~2 min
uv run --no-sync python gallery/data/export_blanks.py
python gallery/data/fetch_basemap.py      # only if world.geojson goes missing
```

Gitignored study exports (each reads results the matching research workflow
wrote under `research/*/output/`, so run that workflow first if they are absent):

```bash
uv run python gallery/data/export_baseline_comparison.py      # baseline_comparison.json + pool/addis/paired CSVs
uv run python gallery/data/export_baseline_applicability.py   # baseline_applicability.json
uv run python gallery/data/export_baseline_external_pilot.py  # baseline_external_pilot.json
uv run python gallery/data/export_pilot_filters.py  # pilot_filters.json, pilot_spectra.json (the filter drawer's Adama / Bishoftu records)
uv run python gallery/data/export_baseline_followup.py        # baseline_followup.json, *_followup_*.csv, notebooks
uv run python gallery/data/export_similarity.py               # similarity/*.bin + similarity.json
uv run python gallery/data/export_vibes_fullrange_traces.py   # similarity/traces_VIBES-full.*
uv run python gallery/data/export_vibes_fullrange_traces.py --rank 70  # similarity/traces_VIBES-full-r70.*
uv run python gallery/data/export_vibes_fullrange_results.py  # vibes_fullrange_results.json
uv run python gallery/data/export_etad_ids.py                 # similarity/etad_ids.json
```

### Define it once

Before adding a constant, picker or chart to a page, use the shared one
(full list and what is still open: `docs/gallery-chart-standards.md` §4b):
colours, regions and trace styles in `lib/theme.ts`, site and season colours
through `lib/siteColours.ts` (`siteColor`, `seasonColor`; never
`meta.sites.find(...)?.color`) and categorical series from `lib/palettes.ts`;
names and axis titles in `lib/labels.ts`; number formats in `lib/format.ts`;
every statistic in `lib/stats.ts`; season names and the two Addis calendars in
`lib/seasons.ts`; every data file through `lib/data.ts` (`useExport`,
`loadJson`, `useLoaded` for any other load, never a hand-written `let live`
effect) with `LoadState` / `ExportState` for loading and errors, and spectra
through `lib/similarity.loadTraces`; label room from `lib/fitLabel.ts`;
`components/Pickers`, `Controls` (`Select`, `Segmented`, `Toggle`, also
importable from `ChartFrame`), `Crossplot`, `Key`, `SpectralRegions`,
`IntervalStrip`, `Dialog` and `FindingsList` for the recurring UI. URL keys
must be unique across pages (development builds warn when two controls share
one); view settings live in `useChartOptions` or `useSearchParam`, and a moved
key lists the old one in `legacy`.

A mark that is not a filter point (a bar, a cell, a band) takes the gallery
tooltip with `tip.bind(body)` and no native `<title>` beside it;
`src/lib/tooltips.test.mjs` fails on a file with both.

Any chart that draws filters as points (a crossplot, a timeline, a strip of
dots) draws them through `components/ScatterLayer`: it gives the linked hover,
the pin ring, click to open, the right-click menu and nearest-point picking,
and keeps a hover from redrawing the dots. When a shared piece lacks
something, extend it for every caller instead of writing a local copy
([AGENTS.md](AGENTS.md), "Gallery charts: extend the shared pieces"); `src/lib/pointLayers.test.mjs`
fails on the patterns that used to be copied chart by chart.

Four chart types cover most research figures; draw with them instead of
hand-rolling d3 and axes: `Crossplot` (1:1), `SpectrumPlot` (reversed
wavenumber axis, drag-to-zoom, faint traces, emphasised lines, median/IQR bands, regions,
hover that names a trace or reads out every line, pin linked to the page
through `highlight={useHighlight()}`), `SweepPlot` (a metric against k, a
cutoff, a rank, a stage or a date: bands or whiskers, the agreement line,
labelled markers, the chosen setting ringed, clipped points drawn hollow at
the edge) and `IntervalStrip` (dot-interval rows). Beside them: `ScatterPlot` for an
x-y scatter of two different quantities (log, time or category axes),
`HeatMatrix` (and `SiteMonthMatrix`) for every heat map, `BarRows` for
labelled horizontal bars, and `StackedPanels` for panels stacked on one time
axis. `FacetGrid` lays out small
multiples (one panel per site or season); `Panels` lays out a composite
(different charts in one frame, e.g. a crossplot beside its threshold sweep);
`PanelGrid` is the research and meeting `Grid`.
All three share the panel chrome (a title row with a/b letters and a readout, ⤢ to
open a panel larger, and in a Dashboard tile each panel's share of the height)
and the panel group (`components/PanelGroup`): `share` gives the charts inside
one axis range, `legend` is drawn once, `show`/`order`/`pick` choose the
panels, and a chart that lets the reader pick its panels uses `usePanelPick`
with `PanelPicker`. Never compute a shared domain by hand, and
do not wrap panels in a hand-made `flexWrap` div with width arithmetic. Each takes a `children` render prop for the odd extra mark, so a
chart that needs one more line does not have to be rebuilt from scratch.

### Declaring a figure or a whole meeting

`components/Figure` draws a chart from a description: the kind and which
columns of a long table (one row per point) to use.

```tsx
<Figure kind="spectrum" data={rows} wn="wn" y="median" lo="q25" hi="q75" series="series" title="…" />
<Figure kind="sweep" data={splits} x="k" y="addis_intercept" series="baseline" facet="group"
        aggregate={{ stat: 'median', interval: 'iqr' }} xLabel="PLS factors (k)" yLabel="Addis intercept" reference={0} title="…" />
```

Kinds: `crossplot`, `spectrum`, `sweep`, `intervals` (median and interval per
row and series, summarised in the browser from repeated splits), `histogram`
(densities on shared, optionally log, bins), `heatmap`, `bars`, `table`, and `custom`
for anything a description cannot say (linked charts, live refits): a
component registered with `registerFigure(name, Component)`. `choose` adds a
control that keeps the rows with the picked value of a column; `where`
filters rows; colours come from the figure, then the meeting bundle, then the
gallery's baseline colours.

A meeting page needs no TSX:

1. An exporter, `gallery/data/export_meeting_<date>.py`, that builds long
   tables and the answer text from the saved outputs and calls
   `meeting_bundle.write_bundle(id, tables=…, text=…, colors=…)`. It writes
   `public/data/meetings/<id>.json`. Write the text from the same numbers the
   figures draw, so prose and charts cannot disagree.
2. A spec, `app/src/meetings/<id>.meeting.ts`: sections of Markdown text
   (`@key` = a paragraph from the bundle) and `FigureSpec`s naming its
   tables. It shows up in the Meeting tab's picker by itself.

`ann-20261009` (the 9 Oct questions from Ann) is the worked example:
`gallery/data/export_meeting_20261009.py` and
`app/src/meetings/ann-20261009.meeting.ts`.

### A page's own controls: the sidebar's page tab

The side dock has a tab for each kind of setting: **Samples** (which filters are in view), **Plot** (how they are
drawn) and, when the open page has any, the page's own controls. A page puts a switch there with
`<SidebarControls title="…" tab="…">` (`app/src/lib/pageSidebar.tsx`), never in a panel at the top of the page;
`tab` names the dock tab (default "Page"). The one-site **analysis** choice (Compare sites / One site,
`lib/siteFocus`) sits first on that tab. On tabs without the Samples panel (Spline vs VIBES, Meeting, Blanks) the same
controls go in App's sidebar, and with no dock at all (an embed) they render where they are written.

A setting that drives more than one chart on a page (one URL key read by several charts: the HIPS ceiling, rule and
site statistic, the aethalometer wavelength, a research page's site or case) goes there once, not in each chart's
options row; a chart's options keep only what changes that chart alone. The same holds for a group of charts drawn
from one table (`components/PredictionDiagnostics`: one choice per group, under the group's name, and each chart
says which rows it draws in its options row). The exception is Panel axes
(`lib/panelAxes`), the gallery's one setting that every multi-panel chart offers on purpose.

Notes under a chart are either data caveats (always shown) or reading guidance, provenance and method remarks,
which use `<Note explain>` (or the `legend-note` class) and show only with **Explain** on. Longer explanations,
such as how per-site fits are drawn, live in this README rather than under every chart.

### Networks in the Filters sidebar

**A site that never measured a field.** Older SPARTAN sites have no FTIR
carbon or HIPS (those exist only for SS5i stretched-Teflon filters), only the
smoke-stain reflectometer's BC. The dashboard, site cards and sidebar move
such a field to SPARTAN's documented stand-in (HIPS BC → public HIPS → SSR
estimate → SSR eBC; FTIR carbon → public FTIR → TOR), labelled on the tile, and
say why with the source where there is none. Rules and sources:
[docs/spartan-field-availability.md](../docs/spartan-field-availability.md)
(`app/src/lib/fieldEquivalents.ts`).

The chart tabs (Correlation, Distribution, Evolution, Ranking, Composition) draw a
network chosen at the top of the Samples sidebar. **SPARTAN** is the default and starts on
the four focus sites, which keep their `filters.json` rows (HIPS, FTIR groups, exclusions,
local calendars), so the default view is unchanged; any other SPARTAN site can be added and
brings its public ChemSpec rows from `spartan_reference.json`. **IMPROVE** offers TOR EC/OC,
HIPS absorption, mass, iron, silicon and soil, one file per site (`improve_samples/`, from
`uv run python gallery/data/export_improve_samples.py`, gitignored, ~26 MB), ten at a time
because the SVG charts cannot draw all ~388,000 samples. Sites are picked in a searchable
checkbox list (picked first), with **Focus sites**, **Select all** and **Deselect all**
(which shows nothing), or on a large map (**Map…**). With only focus sites picked the local
calendars are the default; with others, shared three-month bins. Map, Flow and the research
tabs always show the focus sites. URL: `net` (spartan default; `net=focus` keeps the old
focus-only view for links), `ssites` (absent = focus sites, `*` = all, `-` = none, else
codes), `isites` (IMPROVE codes).

Builds for outside readers (`publish_pages.py`, `build_share.py`) set
`VITE_HIDE_EXPLAIN=1`, which removes the header's Explain toggle; local dev keeps it.

**Investigations → Areas** (`?investigations.view=areas#tab=investigations`) shows one card per area of work beyond the chart tabs.
Each card links directly to every page in its area. The public gallery lists Meetings, HIPS loading effect,
Protocol review, VIBES method, Aethalometer, Data availability and Census. Full builds also list
Research diagnostics and Machine learning. The header menu's Investigations group lists the areas, or,
while one is open, that area's own pages (plus a link back to the cards). Each area opens with the same heading (`app/src/components/AreaHeader.tsx`): a way
back to the cards, "Area · Page", and one Page dropdown, shown only with Explain on (the header menu
already names the page). The old links still work (`#tab=research&aep=…`,
`#tab=aethalometer&aep=…`, `#tab=hips-loading&xp=…`, `?availability.view=…#tab=availability`).

**Investigations → Concept map** follows the Addis EC question from calibration choices and spectral baselines
through optical loading, MAC, seasonality and the independent thermal reference. Select a concept to open
its finding, limits and supporting figures. Lines join concepts that share a figure. Builds that include
the Meeting tab offer the map. The [gallery review](../docs/gallery-consolidation-review.md) identifies
repeated meeting tables, distinct tests and candidates for consolidation.

Full builds also offer **Timeline** and **Connections** on Investigations. The private Research section
contributes a source-backed catalog of the top-level FTIR/HIPS and phase-3 notebooks, retrospective
release/audit records and experiment contracts. Search by question or finding, filter by family or
evidence, select a record to inspect saved execution evidence and qualifications, and open its existing
graph pages. Connections shows all documented direct neighbours of a selected record, including
neighbours outside the filters; each edge retains its type and source. Its Mermaid download exports
that neighbourhood; **Export full Mermaid** exports the entire catalog. Dates are explicitly **last source changes**, not inferred historical run dates.
Saved outputs, verified reproductions, completed diagnostics and blocked work have separate labels.
The original cards remain under **Areas**. View, selection and filters live in `investigations.*` query
keys so a copied URL reopens them. Public builds omit the Research section and its catalog together.

Refresh this index after changing sources or retrospective curation with `npm run index:investigations`
in `gallery/app` (`scripts/build-investigation-history.mjs`; `--check` checks freshness). The checked-in
`src/sections/research/history.generated.json` is built from source records without running analyses.
Its primary-export declarations are independent of files in the indexer's local `public/data` directory.
Selecting a record checks those exports through the current build's shared data loader. The details
show the paths and export dates, or the actual load error; **Recheck exports** retries a failed load
after inputs are restored. A loaded primary export does not certify every graph or validate a result.
Pages without declared primary exports defer availability checks to the page itself. Historical
execution/evidence labels remain separate from these runtime file-availability observations.
Archived notebooks and other research folders are outside its stated coverage. Later notebooks with
no curated edges stay visible without invented dependencies.

The pages that used to sit under one **Experimental** tab are grouped by topic into three areas (30 Nov 2026):
**HIPS loading effect** (`#tab=hips-loading`: SPARTAN's own HIPS curve, which ceiling, Warren's α, the Delhi checks),
**Protocol review** (`#tab=protocol`: the 22 Oct tests, quick fixes, season or composition, the Adama TOR
study) and **VIBES method** (`#tab=vibes`: VIBES to convergence, side by side, on one spectrum, lot-aware blanks, the continuum).
The aethalometer loading k page moved to Aethalometer (`#tab=aethalometer&aep=loading-k`). Pages and their areas are
in `app/src/experiments/index.ts`. An old link (`#tab=experimental&xp=<key>`) is rewritten to the page's new home
before the app reads it. The three areas and Census appear in the header menu and ⌘K search in public and full builds.

**FTIR regions.** Choose **Range** for a spectral band or drag over the plot to zoom.
**+ Regions** opens one dialog with two parts. **Your regions** names intervals: type or drag the high
and low limits in cm⁻¹, choose a color and hide individual ones. After a zoom, a button there adds the
visible interval. **Common bands on this chart** marks the listed functional-group bands on that chart
alone. Nothing changes until **Apply regions**, which saves both parts in the link. Other FTIR charts in that view show the parts their grids cover.
**Shaded** shows the traces over the bands. **Gaps** hides the traces and ribbons inside
those bands. Selecting a hidden range from the menu reveals it. Neither changes a fit or
a similarity score. The built-in bands belong to each chart. The raw VIP comparison marks
PTFE at 1250–1050 cm⁻¹ and the Oct 9 Addis reference chart marks 1250–1150 cm⁻¹.

On the two Oct 28 VIP charts, Python fits each calibration and exports its VIP scores.
**VIP² share** squares those saved scores in the browser and divides each by the sum over
the model's full grid. The legend totals the channels in the current range (low < wavenumber ≤ high),
including any hidden by gaps. It reports predictor importance. A model with no channels there
shows **No coverage**. Links keep the preset and measure. Drag zoom is temporary.

**VIBES side by side** (`#tab=vibes&xp=vibes-comparison`) starts with ETAD-0053 and ETAD-0001.
Hold each scan’s saved noise scale fixed to isolate the baseline calculation, then refit it with Newton.
The chart shares axes and a wavenumber cursor across panels. Use the arrow keys on a spectrum to step
through channels. Drag across any spectrum in either direction to magnify the same band on every sample.
The band stays selected when switching solvers or expanding a panel. **Reset zoom** returns to the selected
range, such as C–H (3000–2800 cm⁻¹). **Full spectrum** restores the complete scan. The baseline fit, EC prediction,
quiet-window statistic and CSV still use their original channels. With **Hold σ fixed**, **Samples → Browse library** lists the starting pair and
nine other Addis examples first, then groups scans by site. **Refit σ with Newton** adds EC percentages
and a sort control. The default ranking uses the magnitude of the unrounded change, calculated as
100 × (Newton EC − original pyvibes EC) / original pyvibes EC. A dash indicates a missing comparison,
a nonpositive original EC prediction or a scan outside PM2.5. **Sort → Presets & sites** restores the
grouped order. Switching modes preserves selected panels and remembers the Newton sort preference.
Search by filter, analysis, site, date, type, QC code or early stop. Newton mode also supports increase and decrease. Tick
scans to add or remove them, drag chips to reorder, and reset to the starting pair. Repeat scans have
separate analysis IDs. The three field blanks without an original baseline can be inspected under
**Refit σ with Newton**. The comparison holds the 87-blank background constant, including for filters
with a lot-specific background in other charts. It shows EC predictions for PM2.5 samples only.
The query keys `vc.fit`, `vc.window`, `vc.order` and `vc.panels` restore the comparison.
Use **Focus on this chart** to enlarge the comparison with its controls. The expand button
beside a sample opens just that scan, with the active method, legend, cursor, comparison
table and a separate plot export. **Esc** returns to the comparison with the same selections.
The CSV includes all channels in absorbance
units, independent of the displayed window. Both predictions use one frozen IMPROVE calibration.
Rebuild its index and spectra with `uv run aeth gallery rebuild --only vibes-background vibes-comparison`
after the SPARTAN network export. The exporter uses the saved matched predictions where available and
runs `vibes_batch` on the same 87-blank model for the lot-specific cases and the later supplement.
Ship the index and its `experimental/vibes_comparison/` blocks together.
The browser fetches the blocks for the selected analyses on demand.
The browser checks that the comparison’s model identifier and grid match the installed background.

### HIPS linearised: which sites, and the story page

The Plot side panel's HIPS row linearises HIPS on every chart tab (`hips=<ceiling>`), and **Apply to** chooses the
sites it covers (`hipsat=expected|seen`; absent, all sites), or only the filters past an optical depth (`hipsat=past`,
cut `?hipscut=`, default 0.45). The ceiling is a live field (1 to 4, with the IMPROVE fits and the November to June
fit 3.26 as quick picks); a drag redraws the charts 150 ms after the pointer pauses, since one change takes about 0.35 s
with every SPARTAN site in view. **Model** reads HIPS back through our ceiling (default) or White et al. (2025)'s screen
(`?hipsm=alpha`, contrast `?hipsa=`, 1 to 30, default 10; `lib/hipsPattern.ts` `twoZoneInverse`, tested against the
Python model in `lib/hipsScreenInverse.test.mjs`); units then read ", linearised (α 10)", and exports carry
`hips_model` and `hips_alpha` beside `hips_ceiling`. Every network row with a sampled volume also carries
`HIPS optical depth` and `HIPS expected under-read` as fields (group "HIPS loading"). The Meeting page "Linearising
HIPS across SPARTAN" (`meeting=hips-story`, `pages/HipsStoryPage.tsx`, `lib/hipsRules.ts`) compares five ways of
applying the correction on the same filters. The site readings it uses are bundled as `src/lib/hipsSites.json`,
written by `gallery/data/export_hips_linearise.py`. Account: `docs/notes/hips-linearise-rules-2026-11-19.md`.

The Meeting page "HIPS bend checks" (`meeting=hips-checks`, `pages/HipsBendChecks.tsx`, `pages/hipsDensity.tsx`) has
the 19 Nov follow-ups: every IMPROVE filter as a count grid under the bend (the bend chart's "IMPROVE: Every filter",
`?hl.bend.improve=filters`) with the curve fitted to single filters, the curve in Fabs against EC, and the crossplot
with only filters below a τ (`?hl.hips.cut=`) and the MAC for slope 1, for every site. Its part 2 regroups the IMPROVE
filters in the browser (`lib/hipsGroupings.ts`; Page options, IMPROVE grouping, `?hc.g.*`) and refits the ceiling, with
the fit's error at every ceiling, a sweep of 70 groupings and a leave-one-group-out check; a refitted ceiling can drive the
page (`?hl.ceil=custom&hl.ceilv=`). Data: `hips_linearise/improve_density.json` and `improve_groupings.json` from
`gallery/data/export_hips_improve_density.py` and `export_hips_improve_groupings.py` (need the FTIR local database's
TOR and HIPS tables). Account: `docs/notes/hips-bend-checks-2026-11-20.md`.

### Publishing

`python3 gallery/share/publish_pages.py` publishes the public site
(https://projects.ahmadjalil.com/aethmodular-gallery/) without building anything here:

1. It packs `gallery/app/public/data` into one archive. Machine paths and account names are
   scrubbed, and it refuses to continue if any remain. The same data always gives the same bytes.
2. It attaches the archive to a release of `ahzs645/aethmodular-gallery` (`data-<hash>`). If that
   data is already there, it skips the upload.
3. It starts that repo's deploy workflow (`gallery/share/pages-deploy.yml`, installed there as
   `.github/workflows/deploy.yml`). GitHub then checks out `gallery/app` at the pushed commit,
   unpacks the data over the exports committed there (the release wins where both have a file; the
   private sections' data is removed), builds, re-checks and deploys. This takes about a minute.

Linked export folders are included in the snapshot; broken links and directory cycles stop
publication. After deployment succeeds, the gallery repo's README records the exact source
commit, data release and Actions run.

Commit and push the gallery source first: the script refuses uncommitted changes under
`gallery/app` (exports in `public/data` excepted), because GitHub builds the pushed commit.
`--dry-run` packs and checks only. `--branch` is the earlier way (build here, push the built
files to the repo's `main`). It preserves the source-build workflow and installs a second
workflow that deploys the prebuilt files on push. It publishes `build-info.json` with the
exact source commit and keeps the existing Pages workflow mode. This fallback also works
when release-asset uploads or Pages settings changes are unavailable.

### Views, sharing and embeds

**Views ▾** in the header holds built-in presets (`lib/views.ts` PRESETS), the reader's own
saved views (this browser only, localStorage) and two share actions. **Copy link** puts the
whole view (tab, networks, sites, fields, seasons, dates, hand-excluded or kept filters, and
the per-chart controls in the query string) into one `#v=<token>` made with
`@firstform/json-url` (the webforms share codec): a preset left unchanged is a ~30-character
reference, anything else is lz-compressed or raw, whichever is shorter (a view keeping 101
brushed filters: 564 characters against 1,352 for the plain URL). **Copy embed code** gives an
iframe with `?embed=1`, which hides the header and filter panel and adds an "Open in the gallery"
link. Plain hash links still work. A link that cannot be read (usually cut off when copied) says
so at the top of the page instead of quietly opening the default view, and a view too long for a
link says so in the menu.

**Ref → Copy link to this chart** uses the same JSON URL format and adds chart focus.
Custom FTIR regions are part of the view under `ftir.regions`. Their names, bounds, colors,
visibility and built-in band setting reopen in a fresh browser, including in an iframe.
To share a manual zoom, save the interval with **+ Regions** and pick it in **Range** before copying.

### Custom sections

Any chart can join a page of your own as you browse. **+** on a chart's title line (⋯ on a phone)
puts it in the section being built, exactly as it is on screen; pressing it again takes it out.
The same chart at other settings is a second item, so two seasons can sit side by side. The header's
section button shows the count, chooses which section charts go to, starts a new one and opens it.
**Custom sections** is also in the Charts menu.

On the page (`pages/SectionPage`, tab `custom`) each chart has an editable title, a note, Half or
Full width, ↑ ↓ to reorder and Open ↗ to go to its page. Taking one out can be undone. The chart
keeps its own options, and a change made there is saved to the section. **Copy link** gives one link
(`#tab=custom&sec=<token>`, the same `@firstform/json-url` codec as views): twelve charts sharing
their settings take about 1,600 characters. The link holds the section, not a pointer to it, so
it needs no server and later changes need a new link. A reader sees a shared section read-only
until **Save a copy**; opening your own unchanged link takes you to your section. A section's own
address (`sec=s-…`) only opens in the browser that made it, and the page says so elsewhere; the
Views menu's Copy link swaps in the token.

**Add text** (or ¶ on a chart, to put it just before that chart) adds a heading with an optional
paragraph; `**bold**`, `*italic*` and `- ` lists work in a shared section. **Height** on a chart is Auto,
which grows to fit it, or a set S, M or L, where a taller chart scrolls inside its card. Dashboard tiles join
from their ⋯ menu (**+ Add to section**) and open maximised. **PDF** saves one landscape file with a
page per chart, still vector and with Inter embedded; **Deck** saves one PowerPoint in the house style
(`docs/deck-style-prompt.md`): 13.33 × 7.5 in, white, a bold title and one figure on each slide. A
chart's title goes on the slide, so write it as the claim. Its note is the SAY of the speaker notes, and
NOTES names its page; a heading alone is a divider, a heading with text a text slide. No slide carries an
em dash. Each chart is drawn one at a time in a hidden frame (`lib/sectionExport`), at its export dialog's
defaults; a chart that cannot be drawn is named when the file is saved and marked on its page.

How it works (`lib/sections.ts`): an item is the chart's frame key (`tile:<id>` for a Dashboard tile) and
the whole view it was picked in, not a copy of the chart. Each one draws in its own same-origin iframe of
that view (`?embed=1&embedchart=1&view=single&chart=<key>`, or `dmax=<id>` for a tile; `components/SectionFrame`),
so charts from different pages, under different sites and filters, sit together exactly as picked, and every
chart can be picked with no list of what can be drawn. `lib/embedChart` reports the chart in view and the view
around it to the card, which is how it knows the chart has drawn, keeps a changed setting, and grows to a tall
chart. A chart that is no longer on its page, or that comes from a page this build leaves out (a private
section in a public build), says so instead of drawing something else.

Three things keep a section light. An embed runs its chart's whole page, but only the wanted chart draws
(`useEmbedDraw`, used by ChartFrame; the rest keep their frame, which is how the page finds the wanted one by key,
and if it has not appeared after 12 s everything draws, so a key that depends on the drawing still resolves).
Embeds read their files from the page around them (`lib/data`): one parse and one copy, for files and for derived
values marked `plain`. **That shared data must never be changed in place**, across a frame as across a page.
And only the charts near the screen stay alive: 8, or 3 on a phone; the longest out of view is let go and reopens
from its saved settings when scrolled back to, so memory does not grow with a section's length and a section can
hold 40 charts. Measured on a production build, Chrome's JS heap: 6 Calibration charts 429 → 256 MB, 6
Correlation 197 → 75, and 24 mixed charts 246 MB against 245 for 12. An option changed in a shared
(read-only) section's chart is not saved, so it is lost if that chart is let go.

SPARTAN and IMPROVE are a multi-select: with both on, sites from either network share the list,
the map and the charts (HIPS absorption and PM₂.₅ mass are measured by both; EC/OC by FTIR in
SPARTAN and TOR in IMPROVE).

With **Brush to select** on the scatterplot, a bar offers **Keep only these** or **Exclude these**:
hand edits that filter every chart on top of the dataset's exclusions, listed (and clearable) in
the Filters panel and carried in the link (`keep`, `drop`). Picking the field the other axis
already shows swaps x and y, so a crossplot never plots a field against itself.

### Pickers and axes

Every dropdown is the one styled `components/Combobox` (native-select height; groups, long
lists and type-ahead), including the chart controls, field pickers, calendar and Jump to.
Axis titles that show the shared x, y or measurement (crossplots, distribution, evolution,
bar plot) are clickable: they open a searchable field popover that edits the same choice as
the sidebar. **Panel axes** in the sidebar's crossplot row switches per-site panels between
one shared range (the default, so slopes compare by eye) and each panel's own range; with
the 1:1 line on, every panel stays square either way. Rendered text shows chemical
subscripts (PM₂.₅, SO₄, NO₃, …) via `lib/format.chemText`; field names stay plain in data
and URLs.

### Sharing a read-only copy

The full app carries ~126 MB of data, most of it gitignored, so a clone is not
a way to share it. `gallery/share/build_share.py` builds a static copy that
offers only the listed tabs (via `VITE_SHARE_TABS`) and keeps only the data
those tabs fetch: Meeting + Map is ~34 MB.

```bash
python3 gallery/share/build_share.py                       # Meeting + Map
python3 gallery/share/build_share.py --tabs meeting,map,blanks
```

The result in `gallery/share/dist/` (gitignored) uses relative paths and must
be served over HTTP, not opened as a file; the `gallery-share` entry in
`.claude/launch.json` serves it on port 5180. It holds unpublished data, so
it stays local until someone decides where to host it.

The Meeting tab's "all held-out IMPROVE" crossplots need
`pool_test_predictions.csv` from
`research/ftir_hips_chem/workflows/run_pool_test_points_20261009.py`, then
`uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py export-meeting`.

## What the census found

The **Meeting** tab groups **Follow up meeting** and **Satoshi 2 Oct** under a
Meeting dropdown. Each view retains its charts and controls. Copied links keep
the selected view (`#tab=meeting` or `#tab=meeting&meeting=satoshi`); existing
`#tab=satoshi` links still open Satoshi's follow-up.
The picker is a styled combobox with keyboard navigation. The full-range VIBES
status, Satoshi's "Where we stand, 7 Oct" conclusion and short-answer table appear only with
**Explain** enabled, keeping the presentation view focused on charts.
In Satoshi's view, **Filters → Similarity region** chooses the saved exclusion
range. **600–3600 cm⁻¹ · exclude CO₂ + PTFE** is the default; the alternative
is **500–3600 cm⁻¹ · exclude CO₂**. The sidebar describes the excluded bands.
Copied links preserve explicit region choices. The short-answer table is
labelled as a summary of the original 1 Oct region.
The Satoshi view's **Spectra** panel overlays every frozen Addis test-set filter
in the chosen season with the top 50, 100, 250 or 500 saved IMPROVE analogs.
Ranks use correlation to the median Addis spectrum from the meeting analysis;
they are not recomputed from the display traces or the Spectral similarity
page's mean-pair scores. Baseline and season controls, an outer-test-site
toggle, gaps/shading and hover/click filter details use the shared spectra
renderer. The sidebar region controls the saved cohort and excluded channels;
CO₂ is labelled explicitly as 1800–2500 cm⁻¹. Top-N and site controls affect
the display only, leaving the saved calibration scores unchanged.

The Follow up meeting view displays an Addis coverage table independently of
the regression selection. The current gallery has 190 paired filters; the
frozen test-set evaluation has 233 filters, sharing 189 with the gallery and
adding 44 later filters. Gallery filter ETAD-0248 is absent from the frozen
spectral run. The existing SPARTAN product therefore has 189 complete pairs
within that evaluation, while new predictions have 233. Missing pairs never
become zeros. Re-exporting the meeting data preserves its Addis Deming error
ratio (about 3.3354); it must not silently become the equal-error default.
Regression options control the displayed lines and equations, with Deming
selected by default; they do not change the fitted calibrations or guardrails.

The Follow up meeting view also includes Addis seasonal chemistry, with stacked
bars in concentration units or percentages. It uses the existing gallery
chemistry after exclusions, with FTIR EC and OC counted once. Its default is
the Addis local `belg_feb` calendar; a control switches to the frozen meeting's
`dry_feb` bins. Sample windows, counts and per-species coverage accompany the
bars. Percentages are shares of the positive visible species means or medians,
not shares of measured PM2.5. The selected-calibration crossplots show actual
IMPROVE fitting and holdout counts plus held-out R² and RMSE in µg/filter.

211 notebooks, 184 of which draw something: **827 figure-producing cells**.

| Category | Figures | Share |
|---|---:|---:|
| correlation | 478 | 58 % |
| evolution | 179 | 22 % |
| distribution | 89 | 11 % |
| ranking | 81 | 10 % |

The estate is overwhelmingly crossplots (281 scatter + 123 colour-by-third-
variable). There is almost nothing in *part of a whole* (1 stacked area,
2 pie calls) and nothing at all in *flow* — not because the questions aren't
there but because matplotlib makes those awkward. Full breakdown in
[CENSUS.md](census/CENSUS.md).

## Conventions this app inherits from the repo

It reads `research/ftir_hips_chem/scripts/` rather than restating anything, so
the gallery and the matplotlib figures cannot drift apart:

- **Site and season colours** come from `config.SITES[...]['color']` and
  `config.ETHIOPIA_SEASONS`; the per-site local calendars (the default season
  filter) are in `app/src/siteSeasons.ts`, sourced in docs/site-seasonality.md.
- **MAC** is `config.MAC_VALUE`. `HIPS Fabs` stays in Mm⁻¹; the µg/m³ form is
  exported under the unambiguous name `HIPS BC`, never as a same-named column
  that silently differs by a factor of 10.
- **Exclusions** come from `outliers.EXCLUDED_SAMPLES` via
  `apply_exclusion_flags`. They are flagged, not dropped: the header toggle
  puts the 3 excluded samples back so you can see what was removed and why.
- **SPARTAN carbon is FTIR-derived.** The public `ChemSpec_EC_PM2.5` and
  `ChemSpec_OC_PM2.5` values are labelled `EC/OC (ChemSpec FTIR)` in the app.
  They are two-decimal reports of the same in-house FTIR-derived products, not TOR measurements
  or independent EC references. TOR in the calibration and AIRSpec/VIBES tabs
  belongs to the separate IMPROVE calibration/test filters. The site and season
  chips on the main gallery count SPARTAN filters, regardless of field coverage.
- **Deming.** Every crossplot that draws a 1:1 line also reports an
  errors-in-variables slope, per AGENTS.md. The implementation reproduces the
  published numbers exactly — ETAD Fabs/MAC vs FTIR EC, n=190: OLS 1.8983,
  Deming 2.3790, +25.3 %.
- **R² for ranking.** The lollipop chart ranks by R² and carries the sign of
  *r* in colour, never in bar length.

## The subset bar

Every tab except the census carries one set of global controls, and all the
charts below it read from that single subset rather than re-picking per chart.
**The bar renders to match what the active tab's data can support** — a control
that would do nothing is absent, not disabled:

- **Axis fields.** The correlation tab has one x/y pair (with swap) that the
  scatterplot, hexbin, connected scatter and coverage heatmap all read; every
  other filter tab has one *measurement* that its charts share. Previously each
  chart kept its own picker and the hexbin's "same pair as the scatterplot"
  claim was only true by coincidence.
- **Counted regions** (2D density, correlation tab) — drag a box or a lasso on
  the hexbin: the filters inside are counted on their values, the count and
  its share are printed in the shape and in the saved figure, and the same
  filters are highlighted on every chart of the tab. "List" opens them.
- **Where the filters went** (correlation tab) — every filter at the picked
  sites, then what each Samples setting and each of the two measurements takes
  away, down to the fit. Click a bar to list what it removed.
- **Legends** — a click hides a series, a double-click shows it alone (again
  shows all), shift-click holds its highlighted view.
- **Crossplot axes** (correlation tab) — one policy for the scatterplot, hexbin
  and connected scatter together: the 1:1 line (squares the panels and keeps
  equal units per pixel), an axes mode — `Data` (0 always visible, negatives
  kept), `From 0,0` (the default; both axes start at zero; points below are not
  drawn but stay in the fit, and the chart says how many), `Show intercept`
  (keep all observations and mark the selected fits' intercepts, with compact
  margins and independently positioned axes of equal span) — and log axes. Fit
  lines are clipped to the axes so a slope above 1 no longer leaves through
  the top margin.
- **Date range** — a brushable timeline of filters per month, stacked by site.
  Drag to keep a range; it snaps to whole months and every tab respects it.
  Beijing reaches back to 2013 and Delhi starts mid-2022, so "only the overlap"
  used to mean editing a notebook.

- **Season calendar** — `dry_feb` (the repo default) or `belg_feb` apply
  shared Ethiopian month bins across sites. Select one site to enable its
  source-backed local calendar; the PMF archive offers the Addis local calendar because its
  factor solution is Addis-only. Switching calendars relabels and filters by
  month without re-exporting. The sources and current per-site filter counts
  are in [site-seasonality.md](../docs/site-seasonality.md).
- **Seasons** and **sites** — click to include/exclude.
- **Excluded samples** — off by default (`get_clean_data`), toggle to put the
  3 back. **Mark** draws them as × instead; on the scatterplot it also dots in
  the fit with the filters you excluded by hand put back, with both slopes.

Each chip carries its own count, computed *before* that dimension's filter is
applied, so a chip always shows what selecting it would give you. The counts
cross-update. Under the default per-site calendar the season chips are grouped
by site (Beijing 73/84/100/118, Delhi 7/45/22/22, JPL 163/115, Addis 55/69/66);
under the shared Ethiopian `dry_feb` bins, with Belg selected the site chips read
84/45/70/51 (= the 250 in the Belg chip). The filters live in a floating side
panel opened from the tab on the left edge. A chip whose count is zero is struck through and
disabled rather than silently yielding an empty chart — though no combination
in the current data reaches zero, so that path is unexercised.

In **PMF sources → Addis archive** the site chips and the excluded toggle are gone
entirely, because the factor solution is ETAD-only and carries no exclusion
flags; the bar says so and the count switches to "102 of 102 PMF filters".
The per-tab capability table is `CAPS` in `App.tsx`.

Why the calendar is a control and not a caption: February is a high-BC month
and the two published Ethiopian calendars assign it to different seasons, so
seasonal means are genuinely not interchangeable. Measured in the app, the dry
cohort is **358 filters under `dry_feb`** but **293 under `belg_feb`** — the
same 65 February filters landing on either side. Say which convention you used
whenever you report a seasonal statistic; `ETAD_Factor_Analysis.ipynb` is the
one notebook on `belg_feb`.

The correlogram and the composition treemap are computed from the live subset
in the browser, not read from a precomputed file — a precomputed copy would
silently ignore these filters. `correlation.json` and `composition.json` were
removed for exactly that reason.

Per-chart *site* selects are gone from every chart except the lollipop (where
pooling sites manufactures correlation out of site offsets, so "one site" has
to stay an explicit choice). They used to fight the site chips: deselect Addis
in the bar, pick Addis in the chart, get an empty panel. Where a chart needs
per-site separation it now has a **layout** control — `Combined` / `Per site`
on the scatterplot, `Overlay` / `Per site` on the timeseries — mirroring
`PlotConfig.layout` in the repo's plotting package, with the axis domain shared
across panels so slopes stay comparable.

## State lives in the URL

Tab, calendar, seasons, sites, date range, excluded toggle, axis fields and a
pinned filter are all in the hash:

```
#tab=correlation&x=HIPS+BC&y=EC+(FTIR)&sites=Addis+Ababa&from=2023-01-01&to=2023-12-31&pin=ETAD-0088
```

Copy the link into a message or a notebook and it reopens exactly that view.
The back button and a pasted link both apply.

Because every setting is in the URL, **⌘Z / Ctrl+Z undoes** the last change to
the view (sites, exclusions, dates, seasons, fields, chart options, dashboard
tiles) and **⇧⌘Z / Ctrl+Y redoes** it (`lib/undo`, `lib/undoHistory`). Writes
within half a second are one step (a drag on a number field is one undo), only
changes that follow your own click, key or edit are recorded, and text fields
keep the browser's own undo. A note at the bottom says what came back.

## Linked views: hover, click, and the sample drawer

Hovering a filter in any point-based chart (scatterplot, crossplots, scatter
matrix, beeswarm, timelines) enlarges the same filter in the other charts of
its card (`ChartFrame`) and dims the rest; other cards stay as they are. A click
pins the filter on every chart on the tab, with a dashed ring. Every one of
them draws its points through `components/ScatterLayer`, which finds the point
nearest the pointer (`components/HitLayer`: one `d3.Delaunay` over the drawn
points, one hit rectangle) rather than a mouse handler per circle, so a 2 px
mark in a dense cloud answers from 18 px away. A hover left behind by a mark
that was redrawn under the pointer clears on the next move (`lib/highlight`),
and Esc lets go of a pin. The timeseries carries a **synchronized cursor**: moving across
any panel drops the same *date* on every other panel with each series'
nearest value labelled, which is how "was Delhi high the same month" gets
read off per-site panels whose time axes differ.
**Clicking opens the sample drawer** and pins the filter (it stays highlighted
on every tab, with a summary card in the subset bar). The drawer shows:

- every measurement the filter carries, grouped by family, with a **Reference population** picker: its own site (default), any other gallery site, the four gallery sites pooled, or the available public SPARTAN network. The range, IQR, median, coverage and percentile follow that reference while the selected filter stays fixed. Values outside the range stay visible at the edge and are labelled;
- the ratios worth reading off one filter (HIPS BC/FTIR EC, OC/EC,
  OM/OC, EC/PM2.5) against the selected reference median of the same ratio, using its paired coverage;
- **a mini crossplot with its own axis pickers** — using the same reference population, with this filter ringed even when it falls outside the reference cloud. Its selected regression fits and confidence bands follow the global controls;
- its neighbours in time at the site, click-through, plus ← / → keys to step.
- the baseline-corrected spectrum where available: spline baseline uses its
  4000–1425 cm⁻¹ grid; VIBES uses the full-range 4000–500 cm⁻¹ fit. Selecting
  **both** shares axes while preserving each trace's native grid and endpoint.
  The default VIBES export is the completed rank-70 correction, including
  the two separately recovered held-out blanks. A labelled rank-30 selector
  preserves the earlier correction. A failed full-range load never substitutes the archived truncated fit.
  As on other FTIR spectra, drag horizontally to zoom in, use +/− for centred zoom,
  or pinch the trackpad or scroll with ⌘/Ctrl to zoom at the pointer. Shift-drag to pan.
  Absorbance rescales to the visible wavenumber window. **Reset zoom** restores the
  selected range. A new filter starts at its full range.
  **Expand spectrum** opens a larger modal with the same baseline choices,
  full-range traces and selected zoom window. Close, Escape or a backdrop click returns
  to the drawer while keeping the filter pinned; keyboard focus returns to the
  Expand button.

Clicking empty plot or page space, closing the drawer, pressing Escape, or
unpinning clears the sample pin, closes its drawer and removes `pin` from the
view URL. Drawer controls and brush selections keep their own interactions.

This is the question a static figure can never answer: "which point in the
crossplot is that spike in the timeseries, and what else is odd about it?"

Legends are interactive: click a series to drop it from the chart (the
react-graph-gallery "inline legend" pattern). Anything coloured by a number
(the hexbin, the cross-site heatmap, the overlap matrix, the scatterplot's
`Value` mode) draws its ramp through one `ColorLegend` component that samples
the chart's own scale, so the legend cannot disagree with the marks; the
bubble map and the scatterplot's size channel use the matching `SizeLegend`.

The existing **Colours** picker also supports categorical colour sets. **Stacked
bars** (and its treemap, circle-pack and donut views) and **SPARTAN PM2.5
composition** default to **SPARTAN composition**: matching components keep the
map's fixed colours across legends, charts and themes. Extra species use Gallery
colours; selecting a set changes colour only, not the measurements or mass
reconstruction. **Gallery** retains the original Stacked bars colours; the
colour-vision-safe **Okabe–Ito**, **Tol bright**, **Tol vibrant** and **Tol muted**
sets, **Tableau 10**, **Observable 10**, **Dark 2** and the pale **Set 3** (for
filled areas) are also available. Generic sets can reverse;
the SPARTAN set keeps colours attached to named components. Choices travel in
the chart's `.palette` / `.reverse` URL parameters and dashboard tile settings.

Every palette, sequential, diverging and categorical, is one entry in
`lib/palettes` with its colours, its `source`, and flags (`safe` for
colour-vision safe, `greyscale` for prints in black and white) that build the
note under its name in the picker. Adding an entry there lists it in every
picker of that kind; `lib/colourSchemes` derives its dark-theme steps and
export colours. Sequential ramps add Batlow (Crameri), Inferno,
Yellow–green–blue and Yellow–orange–red to the earlier set. A categorical colour
that would vanish on the dark page gets a `dark` twin (Okabe–Ito's black shows
grey there); charts still draw the original, so exports print it.
A fixed set (one with named colours: SPARTAN composition, FTIR functional
groups, PMF paper) is listed only on a chart that opens on it
(`paletteChoices` in `lib/colourSchemes`); on other categories it would only
repeat Gallery.

Charts that colour groups from a set offer the categorical picker, defaulting to
Tableau 10: the species network, the census, the Applicability configurations,
both MAC-choice charts, the meeting slope-vs-intercept grid, and the run series
and crossplot (whose seasons keep their config colours; the picker appears only
when a group is not a season, via `groupColorFn(meta, groups, palette, reverse)`).

Other categorical charts can reuse `useColourScheme(id, 'categorical', defaultSet)`
from `lib/colourSchemes`, put its `picker` in their controls, and build their
category scale with `categoricalScale(name, fields, reverse)` from
`lib/palettes`. The map and Stacked bars share this registry. A chart
that keeps colours fixed across themes declares the scale's colours on its
wrapper with `data-export-fixed-colours={scale.range().join(' ')}`, preserving
those colours in exports as well.

## Patterns lifted from react-graph-gallery.com

A 2026-09-21 walk of the gallery's 41 chart pages against this app, and what
it added. The census's second-largest family is 123 crossplots that colour
by a third measured quantity ("iron colour-coded IR BCc vs FTIR EC"), which
had no gallery form:

- **Scatterplot `Value` colour + `size`** — a third measurement on a
  sequential ramp (2–98 % of its range so one outlier doesn't wash the rest
  out) and a fourth in the mark area (sqrt scale, 98 % clamp). Iron is the
  default third variable, per the census.
- **Histogram layouts** — `Overlay`, `Small multiples` (one panel per site,
  shared axes) and `Mirror` (any two groups, site or season, back to back),
  with the bin count on a slider because the bin size changes what a
  histogram appears to say.
- **Box + points** — the boxplot-with-jitter variant: the five-number summary
  over every filter it summarises.
- **Spectra-space dumbbell** (calibration) — each configuration's readout on
  raw, AIRSpec and second-derivative spectra joined so the *change* is the
  mark; every "raw vs AIRSpec" table in the write-ups, in one chart.
- **Chord view of cohort overlap** — the same shared-membership rows as the
  matrix, as ribbons; the first chart in the gallery's *flow* category that
  the estate had never drawn.
- **Transitions** — about 18 charts carry the `animated` class, so a subset,
  field or encoding change moves marks rather than snapping (CSS transitions,
  no animation library). Their axis ticks slide with the marks, ranked rows
  (sites ranked, correlation ranking, every `BarRows`) slide to their new
  place, and nothing moves under the system's reduced-motion setting.
- **Connected scatter, Play** — draws every site's path month by month
  together, so the direction of the seasonal loop and who turns first can be
  seen. It stops on the last step, and a saved picture names the month it
  stopped at. *IQR* adds each month's spread in both directions.

Second pass, same day, the chart types the site has that the estate never
drew, each over the live subset:

- **Brush to select** (scatterplot toggle) and **brushable axes** (parallel
  coordinates) write one shared set of filter ids (`selected` in
  `lib/highlight`). Every point-based chart on any tab dims what is not in the
  set; the subset bar shows "N brushed" with a clear button. It is a
  highlight, not a filter: fits and counts still use the whole subset.
- **Scatter matrix** — the gallery's actual correlogram, as an encoding of
  the Correlogram panel: up to six species of a family (or the six best
  covered), histograms on the diagonal, OLS line and r in each pair, points
  linked to hover and the drawer. Selection as in marimo/wigglystuff's
  PairPlot: drag a box or a lasso (Select: Box / Lasso) in any cell, or a
  range across a histogram; a drawn box or range can be dragged, and a click
  on empty space clears. The filters inside, tested on their values
  (`lib/brushRegion`, drawn by `components/RegionBrush` on the cell's
  `HitLayer`), become the shared brush, so every chart dims to them; the
  matrix greys the rest and stacks the selected share on each histogram, in
  an `<svg>` of its own between the dots and the hover overlay. **Keep** /
  **Exclude** / **Reset** narrow this matrix only ("163 of 465 filters";
  `correlogram.keep` / `correlogram.drop` in the link); the brush bar and
  the right-click menu still keep or exclude the selection on every chart.
- **Species network · arc · dendrogram** — the same r matrix as a graph.
  Network and arc draw only the pairs above an `|r|` threshold; the
  dendrogram is average-linkage clustering on 1 − |r| with a cut line that
  colours the clusters. The first *flow*-category and hierarchy charts over
  chemistry rather than cohorts.
- **Parallel coordinates** — every species of a family, every filter, one
  polyline each, per-axis brushes intersected. What the radar shows as site
  medians, per filter.
- **Seasonal clock** — the circular barplot: monthly medians around the year
  with the active calendar's seasons shaded, so Dec–Jan are neighbours and
  February's move between calendars is visible.
- **Monthly heatmap** — site × year-month coloured by the measurement (the
  coverage heatmap on the correlation tab counts filters; this one shows the
  value), with a season strip and a continuous legend.
- **Composition hierarchy** — the treemap and donut gained a family → species
  level, plus **circle pack** and **stacked bars** (the one encoding that
  compares sites on one axis). Over time → Seasons side by side has two label
  levels: **Group time by → Year, then season** shows each year's seasons;
  **Season, then year** puts the available years of each season side by side.
  Whole cross-year seasons belong to their ending year (Bega Oct 2022–Jan 2023
  is in 2023), including partially sampled seasons. The choice is saved in
  `composition.seasonOrder`; crowded panels scroll horizontally.
- **Density layout** and **mirror statistics** on the histogram: the mirror
  reports median difference, Welch t and p, Cohen's d and the Mann–Whitney
  AUC, effect sizes first (`lib/stats.twoSample`, checked against hand
  calculations).
- **Direct labels** at the end of each line in the timeseries overlay.

## Export

Every chart panel has **SVG** and **PNG** buttons. SVG is the editable form for
Illustrator/Inkscape; PNG is rendered at 2× for a slide. The serialiser adds a
white background and the app font so the file looks the same outside the page.
The decks in this repo are built from figures, so a chart that could only be
screenshotted was a chart that would be redrawn in matplotlib.

## AERONET tab

**Sites → AERONET** puts the AERONET sun photometer over the SPARTAN filters,
laid out like Weather and driven by the Filters panel's site pick:

- **One site**: AERONET's daily AOD 500, fine-mode fraction, AAOD 675 and SSA 440
  above the chosen measurement, the measurement against any AERONET quantity,
  and the absorption scale height by season.
- **Several sites**: which station stands for each site and how much of its
  record it covers, the scale height `H = AAOD 675 / (Fabs × 10⁻⁶)` by site,
  and the same scatter.

Every filter also carries sixteen AERONET fields: AOD, Ångström exponent,
precipitable water, fine/coarse AOD, AAOD, AAE, SSA and the inversion's own
AOD 440. Each is the mean of the individual retrievals inside the filter's
sampling window, and they appear in every picker as "AERONET (sampling
window)". Photometers retrieve only in daylight and clear sky. Level 1.5
absorption is uncertain below AOD 440 = 0.4, so the timeline draws those days
hollow.

```bash
uv run python research/ftir_hips_chem/workflows/fetch_aeronet_spartan.py   # ~15 min, resumable
uv run --with timezonefinder python gallery/data/export_aeronet.py          # ~1 min -> public/data/aeronet/ (both levels, 5.9 MB, committed)
```

The fetch picks, for each site, the station within 50 km whose daily AOD covers
the most filter days (`stations_lev15.csv`). It downloads six products by year:
direct-sun AOD, SDA and almucantar inversions, each as every retrieval and as
daily means. It keeps the raw text (gzipped, ~400 MB) and parses it to parquet
under `research/ftir_hips_chem/output/tables/aeronet_spartan/` (gitignored).
`--sites`, `--level 20`, `--refresh` and `--parse-only` narrow or redo a pull.
The export reads each filter's window from `weather/filters.json`, so run the
weather export first when filters change.

Since 27 Oct 2026 there are 26 fields per filter. The new ones are SSA 870 and
1020, the two-band AAEs 440–675 and 675–870, the scattering exponent SAE
440–675 (from AOD × SSA), the inversion's extinction AE, dAOD and dSSA
(440 − 870), sphericity, and an aerosol-type class. Every derived quantity is
computed per retrieval and then averaged over the window. The class follows
Giles et al. (2012): fine-mode fraction ≤ 0.33 or ≤ 0.66, then SSA 440 at
0.90 and 0.95 (`aerosol_type()`). The built-in grouping `nb-aeronet-type`
names it.

Level 2.0 is pulled with `--level 20`, which reuses the Level 1.5 stations. It
is exported to `public/data/aeronet/lev20/`, and the tab's **Level** toggle
(`?aerlev=20`) switches to it; every other tab stays on Level 1.5. Level 2.0
keeps absorption only at AOD 440 ≥ 0.4, so absorption is scarce: 9 of 169 Addis
windows have it, 26 of 48 at Delhi and none at Pasadena. The page says so. The
whole export is 5.9 MB.

The tab also draws the surface–column notebooks' figures:

- the scale height through time, by HIPS lot period (Addis: the dates in
  `SPARTAN_LOT_INVENTORY_2026-08-23.md`), year or season
- the monthly climatology, site × month
- the SSA spectral shape by season or site
- AAE against SAE on the Cazorla et al. (2013) Ångström matrix, and against
  EAE in the Russell (2010) / Giles (2012) frame
- Eom et al. (2025): w against SSA by wavelength, dAOD and dSSA against
  BC − fine soil, and the BC/AOD exclusion curve

The saved views prefixed "Addis ·" and "Focus sites ·" with "AERONET" in
`lib/views.ts` reproduce the notebooks' crossplots:

- MAC against precipitable water
- the PW and AOD tertile fits
- HIPS/FTIR against AOD and against coarse AOD
- BC/AOD and PM2.5/AOD distributions

## PMF source apportionment

For the study results, validation limits and a map of the implementation, read the
[PMF study record](../docs/pmf-study-2026-12-24.md).

### The PMF page

**Charts → PMF sources** opens on seven questions. Each row gives the current
answer and a button that opens the view showing it. With no file open, the five
Addis questions are answered from the public scans or from saved aggregates. The two about other sites
need libraries, which their views fit here or a study file brings. A link
to `#tab=pmf` with no view still opens the published **Addis archive**.

The bar above the views holds what every view shares: the private file, **Blank
weights** and the **Review limit**. A Dashboard tile draws its own copy.
**What do the names mean?** defines Published, Recreated, Recovered and Fixed.
Anything that trains new shapes is under **Refit** on each chart.

### Without a file: the public Addis scans

Every view except the archive starts from the scans this gallery already
publishes. The browser reads one file with the 290 Addis scans, puts them on one grid, fits
the AIRSpec 6/4 baselines, solves for the five shapes from the published amounts
and scores all 245 filters. **Published PMF vs Recreated PMF** and **Questions**
then run the three closest refits with the Rust solver as WebAssembly. That
takes about ten seconds and uses three workers.

- Steps, misfits and leading factors match the private study. Amounts for single
  filters differ by up to 0.06 µg/m³, because the published amounts are rounded.
- The code is `app/src/lib/publicPmf.ts`. Its test checks the study's step
  counts and misfits. The baselines stored with the network spectra are not used:
  they were fitted on each scan's own grid, and that difference is enough to
  send a refit to another minimum.
- **Load all sites**, on the network heatmap, adds the other 27 sites (about 15 MB,
  a few seconds). Each site gets its own shared grid, then its scans are read onto
  the Addis grid, as in `src/pmf/prepare.py`. All 3,295 filters of the private
  study come back, with errors within 0.13 points. Twelve more qualify, because
  the public chemistry has a volume that the laboratory export lacked (Abu Dhabi
  5, Beijing 6, Fajardo 1). **Fit all sites** then takes about two minutes. At the 25
  sites with unchanged filters the matrix agrees with the study to 0.01 points.
- The scan files come from `data/export_spartan_scans.py` (step `spartan-scans`),
  which copies the published per-filter traces. Run it after `spartan-network`.
- `python research/ftir_hips_chem/pmf_rust/build_gallery.py` rebuilds the solver.
- **Unload** stops using the scans. **Use public Addis scans** brings them back.

### Fixed profiles in the browser

To score other sites, choose **Open PMF file** in the bar, pick a private `.pmf`
file and open **Fixed profiles**. Use **PMF site** for one site or the full file, or use
**Samples** for a subset of sites, seasons and dates. The filter picker shows
eligible scans matched to those gallery rows by physical ID. A date discrepancy
is flagged at the sample. Site-year cells pin a filter near the median residual.

- **Profiles** compares the five recovered shapes. Select a bar to isolate one.
  **Fitted amplitude** scales it by the fitted amplitude. **Reconstruction**
  compares the prepared scan with their sum and plots the signed residual.
- **+ Regions** works in the expanded panel as well as in the card. On these
  charts it lists the common bands and applies each choice at once.
  The empty PMF gap from 2300 to 2500 cm⁻¹ is shaded by default. Pick a
  **Window** or drag across the plot to zoom. Click legend entries to hide
  traces. Adjust **Height** in the card and expanded view independently.
  Turn off **Fitted mixture** to give the spectra the full width.
- **Blank weights** switches between fits using two sets of blank standard errors. Both fits use the
  same shapes and conversion factors. **Reference** keeps one residual cutoff
  for both fits. **Follow weights** uses the selected weighting's stored cutoff.
  **Custom** changes the review flag, and turning **Follow weights** off returns to it. Zooming or masking changes the display only.
- **Plot** opens the selected field in a time series or against HIPS BC. The pin
  follows the filter. A matched record can return via **Inspect fixed PMF**.
  Look for the **Fixed PMF** fields in other charts or add either tile to the Dashboard.
- The browser fits five nonnegative amplitudes per scan in a worker. Mass shares
  use the sum of the five modelled organic matter contributions. A low relative
  residual indicates resemblance to the Addis patterns. Assigning local sources
  at another site needs independent evidence. Review flags leave the rows intact.

For new batches, prepare the scans with the PMF pipeline first. Build a file
outside the checkout from two intact published-model directories and one or
more preparation directories. The bundle carries measured spectra and private
model arrays. Keep it out of version control, public exports and shared links.

```bash
uv run python -m src.pmf.gallery --model "$REFERENCE_MODEL" --alternative "$ALTERNATIVE_MODEL" \
  --prepared "$PREPARED"/* --output "$PRIVATE_BUNDLE"
```

Static builds accept a local file each session. **Unload** removes the data
from the gallery. Settings and pins may appear in links. The file contents do
not. To load the file automatically on a trusted local development machine,
run `AETHMODULAR_PMF_FILE="$PRIVATE_BUNDLE" npm run dev` from `gallery/app`
and open the printed loopback address. The development route requires a
same-origin request to the loopback address. Keep it off proxies and tunnels.

**Across sites**, lower on the same page, has coverage and band residuals by
site, threshold curves, private downloads and **Compare site profiles with
Addis**, which fits 2, 5 or 7 local factors in a worker, holds out later scans,
and projects both libraries onto the same spectral channels. **Profile library &
papers** and **Save or restore view** are on the first card. Follow the
[profile transfer guide](../docs/pmf-gallery-guide.md) to evaluate a new model.
Links to the former Advanced dashboard open this page.

**Network heatmap** trains one library per site on earlier dates and compares
every row on each column's held-out filters. **Single split** and **Repeated
windows** share the pair, the measure and the weights. The card above the matrix
gives the chosen pair both ways under both weightings, with a plain verdict. A
hatched column is a site where at least half the local tests fitted zero, so no
library can be told apart there. See the [network transfer protocol](../docs/pmf-gallery-guide.md)
for the split, browser settings, export format, checks and interpretation limits.

**Compare profiles** shows the two sites' shapes. Over repeated windows a
factor's label is carried from each window to the next. An orange bar marks a
step where the label is uncertain: the shapes match below cosine 0.90, or
trading labels with another factor would cost less than 0.02 (`chainRule` in
`app/src/lib/pmfCompare.ts`). A study with bundled window libraries opens these
profiles automatically. Under **Refit**, **Save window profiles** keeps a custom
run privately and **Open window profiles** reopens it with the same study.

**Published PMF vs Recreated PMF** has five parts: the walkthrough, linked
crossplots, the filters whose leading factor changes between the two libraries,
**Blank sets**, the wood and charcoal split over the choice of field blanks, and
**Factor count**, how many factors come back from half the data at Addis and at
every site with enough filters, and what the VIBES baseline changes. The last two need no scans or file: their aggregates are
in `app/src/lib/pmfSplit.ts` and `app/src/lib/pmfCount.ts`, one row each. See the [walkthrough and validation protocol](../docs/pmf-gallery-guide.md).

**Every filter** draws the public Addis filters themselves. "Every Addis spectrum
at once" gives each filter one column, with its spectrum above and its factors
below, in the order the reader picks. "A map of Addis air" places filters by how
alike their spectra are; a box dragged on it compares those filters with the rest
and marks them in the other charts. "When does the soot come?" shows the 24 hours
each filter sampled. "What goes with each factor?" places every measurement by its
rank correlation with two factors. The bonfire night, the wind roses and the mixer
follow. The first four and the mixer are worked out in the browser by
`app/src/lib/everyFilter.ts` and `addisFilters.ts`; the night and the roses read
`app/src/lib/smokeStory.json`, written by `data/export_smoke_story.py`.

**Read a spectrum** takes the spectra apart. "What is a spectrum made of?" (`charts/pmf/Ingredients.tsx`,
`lib/spectrumIngredients.ts`) fits every Addis spectrum in the browser as the sum of five measured ingredients, with no
reference spectrum, and splits the PMF factors the same way. "What can each part of the spectrum tell you?"
(`BandSkill.tsx`) and "Where is there gypsum in the air?" (`Gypsum.tsx`) draw `lib/bandSkill.json` and `lib/gypsum.json`,
both written from published files by `gallery/data/export_spectral_methods.py`. All methods tried, with their scores, are in
`docs/spectral-methods-2026-12-28.md`.

**Wood smoke** needs no PMF file for its first chart. That chart fits the narrow
lignin peak of wood smoke (1515 cm⁻¹) and the broad hump most sites have there
(1526 cm⁻¹) in the mean raw scan of each site and calendar month, less field
blanks. `data/export_wood_smoke.py` reads the public scan packs and the chamber
spectra of Yazdani et al. (2021, Zenodo 4882967) and writes
`app/src/lib/woodSmoke.json`: means of at least four filters, with 5 to 95 %
ranges. A cell is outlined when its whole range is above every laboratory coal
smoke. Rerun it by hand after new scans are published.

The second chart sets the 2015–16 levoglucosan and source estimates of Tefera et
al. (2021) beside our factors by calendar month (`app/src/lib/addisMonths.ts`).

The third chart compares laboratory smoke of known origin with the five recovered
factors, in the browser. `data/export_smoke_references.py` writes the spectra from
Zenodo 4882967 and 10970006 (both CC BY 4.0) to `app/src/lib/smokeReferences.json`.

### Archived Addis solution


The **Addis archive** reads the ETAD factor solution (102 filters,
Jan–Dec 2023) through `etad_factors.load_etad_factors_with_filter_ids()` →
`source_shares()` → `add_dominant_source()`.

A source's share is its **organic matter** (`K_F`, µg/m³) over the filter's
`K_F` total, the quantity the PMF paper reports, in the paper's factor order.
Pooled over the 102 filters the `K_F` columns give the paper's shares to within
about a point (charcoal 36 %, wood burning 25 %, fossil fuel 17 %, polluted
marine 13 %, sea salt 10 %). The mean of the per-filter shares is another
number (29 / 26 / 17 / 17 / 10 %), because it weights clean and polluted days
alike. The mean dominant fraction is **0.478**, which the exporter prints on
every run as a check.

`GF1`–`GF5` are spectral amplitudes, not mass fractions. Their normalised
values stay in `pmf.json` as `gf_fraction`, an option for the charts that
compare the two rules (dominance histogram, Aethalometer › Sources); they name
another dominant source on 40 of the 102 filters. Until 23 Dec 2026 the gallery
used them for every share.

Five sources: charcoal, wood burning, fossil fuel, polluted marine, sea salt
mixed. `pmf.json` carries both the shares of organic matter and the absolute
`K_Fn` µg/m³ contributions, so the stacked area can switch between a
100 %-relative mix and apportioned mass. Each source ships an explicit `key`
matching what `add_dominant_source` writes, so the app never has to match a
source by a prefix of its display label.

This tab is also where the two emptiest gallery categories get filled: the
estate has exactly **one** stacked-area figure in 827, and source
apportionment is the question it answers.

## Units

The source table mixes units: trace metals are stored in **ng/m³** while ions
and carbon are in **µg/m³**. The exporter reads the declared
`Concentration_Units` column and converts everything to µg/m³ (30 columns
converted), rather than relying on `prep.to_ugm3`'s median>100 heuristic. Units
per field travel in `meta.json` and appear in every axis label and dropdown.

Sanity check after conversion — speciated mass as a fraction of measured PM2.5:
Beijing 56 %, Delhi 71 %, JPL 75 %, Addis 79 %. Before the fix, silicon alone
read 906 µg/m³ against a 41 µg/m³ PM2.5 total.

## Calibration tab

The phase-3 FTIR-EC calibration and optimisation work, read out of the
calibration explorer's batch results (`calibration_explorer/cache/
batch_results.jsonl`, 109,924 configuration × site × k rows). No models are
refitted: `export_calibration.py` keeps the rule-k row per configuration ×
evaluation site (14,356 rows) and the full k sweep for Addis under protocol A
(14,092 rows), plus the dated write-ups' first paragraphs. Four charts follow
the argument in those write-ups:

- **Cutoff sweep** — readout vs cohort size, one line per calibration spectra
  space, locked cutoff marked. The 2026-08-20 dense sweep's basin at
  ocec-440–490 × AIRSpec is visible here; the coarse ladder never looked below 600.
  The calibration panel selects held-out IMPROVE R², held-out RMSE, or internal
  RMSECV used during factor selection. Both RMSE measures use TOR loading in
  µg/filter; evaluation-site RMSE is a separate concentration score. The
  horizontal axis defaults to actual filters used in fitting when saved counts
  are available, with requested cutoff retained as an option. A table reports
  selected cohort, fitted and held-out counts at the clicked or locked cutoff.
  Export enrichment reads matching saved fit/CV caches without refitting;
  unavailable historical values remain missing.
- **k sweep** — intercept, slope, R² and held-out TOR R² against component
  count for one configuration, rule k marked: the intercept keeps shrinking
  with k while the guardrails deteriorate.
- **Slope vs intercept** — every configuration as a point, the slope box
  shaded, guardrail failures dimmed, top 5 by score numbered. The full-scale
  slope trap in one picture.
- **Spectra-space dumbbell** — one row per cohort × cutoff × selection space,
  the same configuration on raw / AIRSpec / second-derivative spectra joined.
  `Locked cutoffs` is the setup matrix; `One cohort, every cutoff` is the
  dense sweep, row by row.
- **Cross-site heatmap** — the best Addis configurations at all five SPARTAN
  sites: blue at Addis and Delhi, white at Beijing and Pasadena is the
  compositional-offset signature.

To recover counts and calibration errors from existing caches:

```bash
uv run aeth doctor
uv run python gallery/data/export_calibration.py --enrich-cache
```

If the external TOR file is still hydrating, use the locally prepared metadata:

```bash
uv run python gallery/data/export_calibration.py --enrich-cache \
  --staged-metadata research/ftir_hips_chem/output/tables/vibes_colab_bundle/stage/data/pool_metadata.csv
```

The staged table supplies candidate filter identities and sites; an exact
resolved-cohort cache hash, matching fitted count, rule factor count and
held-out R² are still required. The adjacent `etad_metadata.csv` also permits
the corrected-space Ethiopia ranking to be reproduced with the shared
selection helper. No PLS model or CV curve is refitted. A gitignored sidecar
in the explorer cache preserves these matches for later ordinary exports.
On 1 October 2026, 14,212 of 14,356 grid rows have counts and internal RMSECV;
10,596 have outer held-out RMSE. Interleaved protocols deliberately have no
outer held-out score. The remaining 144 rows are historical lowest-OC/EC or
raw-space spectral-analog configurations whose exact cache checks failed;
they display unavailable values. For example, the 800-filter spline-baseline
site-grouped configuration fits 606 filters and holds out 194, with outer
RMSE 3.8587 µg/filter and inner RMSECV 6.5587 µg/filter.

One configuration is selected across the page (click a point or a heatmap
row); when it matches an exported preset, the per-filter section below
follows.

The left dock's **Calibration** tab holds **Shared selections**. **Cohort**
narrows the specification search, sweeps, slope/intercept plot, heatmap,
dumbbell, transfer, selection ranking and exported **Configuration** choices.
**Cross-validation protocol** filters the specification curve, cutoff sweep
and slope/intercept plot. PLS-factor sweeps and per-filter run diagnostics
retain their exported site-grouped CV; unavailable search results stay empty.
**Per-chart choices** retains the charts' individual settings. Configuration
and **Test set** drive the per-filter diagnostics; the configuration summary
opens the same sidebar. `calibration.cohort`, `calibration.cv`,
`calibration.preset` and `calibration.target` preserve these choices in shared
links and reloads, including the single-chart view.

The **Specification curve** has dropdowns for cohort selection method,
selection spectra, cohort cutoff, model spectra, cross-validation protocol,
PLS factor count, and calibration lot where available. These filters intersect
with clicked choice strips and the guardrail toggle; the shown/pass counts
refer to the filtered configurations. Reset filters restores the full search.
Multiple clicked choices within the same setting (such as three cohort methods
or both cross-validation protocols) are combined. Choices across different
settings intersect, so selecting cohort methods and a factor range retains
those methods only within that range. Selected choices can also be removed
using the buttons above the plot, including when no saved configuration matches.
The search selector switches between the original spline/raw/derivative export
and the 17 Sep spline/VIBES export. In the latter, selection and model baselines
are paired in the saved runs, so mixed-baseline selections have no results.
Only original-search curve points select configurations in the original
k-sweep and per-filter readouts below.

Graph view switches between one selection at a time (with a selection dropdown),
side-by-side or vertically stacked selection cohorts on a shared vertical
scale, a combined overlay ordered by percentile within each selection, and
the pooled ordered curve with choice strips. The main Calibration tab opens
the spline/VIBES search with those two selections stacked; all baseline
variants are also available. Overlay percentiles compare distributions and do
not pair configurations. Red dots can be hidden independently, or highlight
saved guardrail passers, a configurable near-zero intercept band, slope plus
cross-validation R², or all three custom criteria. Custom criteria omit the
saved OOD/negative-prediction conditions and never alter saved guardrail flags.
The optional matches-only filter follows the active highlight rule.
Choice strips omit the spectral preprocessing block: selection panels and
the baseline controls already identify it. Calibration cohort and settings
rows retain their original saved-mask indices and remain clickable filters.

The VIBES **fit restricted to 4000–1425 cm⁻¹** is archived. Calibration hides
its configurations and dropdown entries unless **Show archived VIBES fit** is
enabled; reset filters retains that archive choice. Counts use the available
active population and separately report hidden archived configurations. The
Follow up meeting view follows the same default. The full-range fit cropped to
4000–1425 for prediction stays available as a clearly labelled sensitivity
comparison, rather than being conflated with the older truncated fit.

The Spline vs VIBES tab's **One physical filter, both corrections** also supports
overlay, one method at a time, and stacked spectra with a shared vertical scale.
Its range selector offers 4000–1425 or 4000–500 cm⁻¹. The full range adds the
current full-range VIBES correction on its own 8-channel display grid, matched
by physical filter ID; all 12 inspection cases are in that export. The archived
raw spectra, corrections and their difference stop near 1425 cm⁻¹. No values
are extrapolated, and the archived predictions and earlier selection masks
retain their original meaning. Range, layout and method choices persist in
the view URL.

The Spline vs VIBES tab now opens with the completed rank-70 benchmark, paired
site-bootstrap RMSE intervals, population spectral overlays, held-out blank
residuals, synthetic signal recovery, and current per-filter traces. The
calibration-cohort selector switches the paired source-domain evaluation;
preliminary rank-30 and archived variants can be included explicitly. Spectral
population and range selectors control the median/IQR overlay, whose legend
can hide each correction independently. These results do not establish EC
accuracy in the Addis test set. The run includes all 12,808 finite corrections,
including two held-out blanks recovered separately from the original export.
Seasonal predictions, combined sets, repeat fits and the specification grid
on Follow up meeting use completed rank-70 models by default. The VIBES
analysis selector preserves the earlier rank-30 models as an archive.
**Show archived
benchmark** reveals the original scores, diagnostics and paired inspection
curves without changing their saved data. The default current inspection
uses completed rank-70 full-range VIBES traces by default, with a separate
preliminary rank-30 selector, and omits archived predictions and archived
better/worse labels, and starts on 4000–500 with no selection mask. A shared
window crops only the display of the full-range fit. Spectral similarity also
offers separately recomputed rank-70 full-range and shared-window matrices,
rankings and traces. Its archived truncated VIBES option is hidden by default.
Archive visibility is preserved in the view URL (`carchive`, `barchive`,
`sarchive`; the meeting tab uses `marchive`). Current/earlier seasonal and
specification versions persist as `mversion` and `cversion`.

### One configuration, every filter

`export_calibration_runs.py` imports the explorer in-process, waits for its
data to load, and calls its own HTTP handlers through Flask's test client, so
every number is exactly the explorer's. It exports nine named configurations
(the six built-in presets, the dense-sweep basin ocec-440 × AIRSpec, ocec-450
× 2nd derivative, and Ethiopia-shaped × AIRSpec) at all five SPARTAN sites,
plus the cohort diagnostics. That gives the explorer's Calibrate, Series,
Target-readout, Selection, Analogs, Sites and HIPS tabs a gallery form:

- **CV curve** — RMSECV vs components with the fold SE band and the rule k.
- **Crossplot + residuals** — predicted EC vs HIPS Fabs ÷ MAC, season
  colours, the explorer's own fit row (estimator, evaluation set, MAC 6/10/17
  are controls), or vs deployed SPARTAN EC on the same filters. Addis and
  Beijing points open the sample drawer.
- **Dated series** — with the 45-day rolling median, deployed EC hollow, and
  the plausibility card (negative days, days above 8, group medians).
- **Blind-half check** — early/late and odd/even halves, same n.
- **Cohort composition** — OC/EC of the cohort vs the pool, Addis marker.
- **Selection ranking** — metric vs rank, raw and corrected, cutoff marked;
  or the pool distribution with the cutoff value.
- **Cohort overlap** — pairwise shared members as a fraction of the smaller,
  as a matrix or a chord diagram (hover an arc to isolate its ribbons).
- **Cohort spectra / site spectra** — median ± IQR, raw or AIRSpec.
- **Analog lab** — PCA of the pool with the committed analogs and Addis
  starred; committed rank vs each alternative metric with Spearman ρ. The
  PCA axes follow the 0.5–99.5 % bulk: 28 extreme spectra (PC2 ≈ −2 against
  a bulk at ±0.06) used to flatten the whole pool into one pixel row and hide
  its arc; they are pinned hollow at the edge and counted under the chart.
- **HIPS diagnostics** — per-site York fits under three blank-line
  conventions, ± SE, plus the blank ledger.

What is still only in the explorer: any configuration not in the preset list,
manual k, the evaluation-view levers (lot, season, half), the stability
bootstrap, and running a new batch. `python calibration_explorer/app.py` →
port 5058. The gallery is the reading view; the explorer is the lab.

## What it does not cover

- **Aethalometer time series.** The app is filter-based (942 filters, 4 sites).
  The `processed_sites/*.pkl` minute-resolution aethalometer data, diurnal
  profiles and wavelength/AAE work are not exported yet — that is the obvious
  next dataset, and would light up the `flow/` category too.
- **FTIR spectra.** The phase-3 spectral notebooks are the other large family
  with no representation here; a spectrum overlay is a line chart the estate
  genuinely needs.
- **A network view of spectral similarity** (ftir_52's spectral map) and a
  **dendrogram of spectral clusters** (the explorer's k-means-3 sub-types)
  need pairwise similarities or a linkage exported from the explorer; the
  analog-lab export carries ranks and PCA coordinates only. The species graph
  is the same three chart types over chemistry, where the data is in hand.
- **Edge bundling**, **choropleth / hexbin / connection maps**, **cartogram**,
  **wordcloud** and **pie** are not planned: four sites and 28 species do
  not carry them.
- **Canvas rendering of whole charts.** Axes, fits, labels and every sparse
  chart stay SVG. Only a dense cloud's dots (2,000 up: the scatter matrix, the
  analog lab) are a canvas, through graph-kit's `DotLayer`, which keeps the
  theme and hands the export its dots as circles, so a saved figure is still a
  vector ([what we took from billboard.js](../docs/billboard-review-2026-12-31.md)).

## Regression display controls

The sidebar's **Regression fits** checkboxes select OLS, Deming and York
independently. Deming alone is the default; deselect all to hide fits and
equations. **Reset fits** restores the default. The choice persists across
tabs and in copied URLs (`fits=ols|deming|york`, or `fits=none`). Live crossplots,
scatter matrices, density plots, filter detail panels and calibration readouts
share this selection. Saved coefficient comparisons display one view per
selected estimator; historical exports without the requested coefficients
show an explicit unavailable message.

York uses the uncorrelated-error iteration already implemented in
`calibration_explorer/hips_lab.py`. Live chemistry plots use relative per-filter
HIPS uncertainty when all paired filters carry it, normalized to its median;
the other axis uses a common error scale based on the chart's Deming ratio.
Otherwise both errors are constant. Saved summary views also use constant
errors with their saved Deming ratio, so their York coefficients coincide with
Deming. Captions identify this assumption. These controls change displayed
comparison fits, not PLS calibration models, saved scores or Deming guardrails.

Run `npm test` from `gallery/app` for URL-selection and numerical checks,
including parity with the existing Python York implementation.

## Rendering invariants

Charts are checked in-browser for geometry that escapes its SVG canvas
(every `text`/`rect`/`circle`/`path`/`line` outside a `clipPath` against its
`<svg>` box); all tabs render clean as of 2026-09-21. Two classes of bug that check caught, worth not
reintroducing:

- **Never floor an axis domain at zero.** `EC (FTIR)` carries 6 genuinely
  negative values near the detection limit (min −4.0, a Delhi filter).
  `Math.max(0, …)` on the domain drew those points outside the axes entirely.
  Floor at `Math.min(0, dataMin)` instead.
- **Size gutters from the content.** Ridgeline row labels
  ("Belg (Feb-May, short rains)") and the lollipop's `0.939 · n=190`
  annotations both overran fixed margins. Both now measure the text.

- **Drop by-construction pairs.** `HIPS BC` is `HIPS Fabs ÷ MAC`, so their
  correlation is 1.000 by arithmetic. `src/fieldLineage.ts` (`sameProduct`) knows such pairs; the
  correlogram omits them and the lollipop draws them hollow and grey rather
  than letting a unit conversion top the ranking.

Histogram and ridgeline clip to 1–99 % by default so a long right tail doesn't
squeeze the bulk into a few pixels — and both state how many values fall
outside rather than dropping them silently. The ridgeline's clip is a toggle.

## AIRSpec / VIBES comparison

Open `http://localhost:5178/#tab=baseline` for the completed paired baseline
comparison. Regenerate its separate export with:

```bash
uv run --locked --no-sync python gallery/data/export_baseline_comparison.py
```

The page uses frozen Colab predictions and the subsequent audit. It provides
full/restricted cohort selection, site/loading display subsets, RMSE/MAE/bias/
predictive R², residual plots, paired loading-band intervals, 12 individual
inspection spectra, blank/injection diagnostics and downloadable inclusion
ledgers. Display subsets never refit the models or change the frozen scores.
The complete-cohort interval and loading-band chart remain explicitly labelled
when a display subset is selected. All negative predictions remain in the errors.

**Spectral-cut distinction:** the September 10 experiment excluded
1800–2500 cm⁻¹, optionally also >3600 or >3500, from **analog matching only**.
All its PLS fits retained the complete 2002-channel AIRSpec grid. The paired
Colab benchmark does not repeat masked analog selection: it compares the full
pool and the earlier lowest-OC/EC membership. The gallery's amber regions are
an explanatory overlay and do not claim that the displayed predictions use
masked features. Historical membership changes appear separately.

In the spectrum panel, **Excluded regions → Hide excluded regions** hides the
selected channels from the curves, preserves gaps on the true wavenumber axis,
and fits the y-axis to visible values. **Shade excluded regions** restores all
channels. The **VIBES − AIRSpec** spectrum view shows the pointwise difference
between corrected spectra, with zero as the agreement reference. Neither control
recomputes corrections or EC predictions. SVG/PNG exports label the selected mask
and its display-only status.

The paired-error histogram, inspired by the
[React Graph Gallery histogram](https://www.react-graph-gallery.com/histogram),
shows `abs(VIBES − TOR) − abs(AIRSpec − TOR)` for every selected physical filter.
Negative values favor VIBES. All tails remain included, bins share a boundary
at zero, and the mean equals the methods' MAE difference. Bin counts, spectral
display choices and existing filters persist in copied URLs. The counts and
median describe the selected filters; they are not a significance test.

The exporter checks the frozen bundle hashes, original prediction hashes,
paired metric reconciliation and retained physical-filter IDs. It does not
require Drive or repeat any correction/model fit. The 253 Addis target spectra
have no independent thermal EC reference in this comparison. Global gallery
sample controls are hidden on this page because they describe a different dataset.

### Research diagnostics

The baseline page also shows training spectral distance, paired region
contributions, site × EC-loading error differences, and individual held-out
blank residuals. The region contributions are the saved VIBES − AIRSpec
decomposition and reconcile to the paired predictions. The site/loading matrix
is a retrospective screen using measured IMPROVE test EC, not a fitted routing
rule. Cells with fewer than five filters are left uncolored.

Rebuild the spectral-distance export separately with:

```bash
uv run --locked --no-sync python gallery/data/export_baseline_applicability.py
```

It verifies the frozen input hashes and fits an exploratory, eight-component
PCA to each method's 10,066 IMPROVE **training** spectra only. The displayed
T² and reconstruction-error percentile ranks compare 2,327 held-out IMPROVE
spectra and 253 Addis target spectra to those training distributions. These are
not saved PLS scores or validated applicability cutoffs. Addis has no thermal
EC truth here, so its transfer bars report spectral distance only; no Addis
error or accuracy is inferred. The gallery does not display prospective-study
cards. The follow-up analyses are instead in the CLI-executable
`research/ftir_hips_chem/vibes_followup_experiments.ipynb`, with frozen inputs,
saved result tables, and an independent-reference gate for Addis. The separate
`gallery/data/export_baseline_followup.py` exporter validates and publishes its
selection and routing scores under a clearly labelled **executed notebook
follow-up** panel. The original Colab score table remains unchanged. Rebuild it
after executing the notebook with:

```bash
uv run --locked --no-sync python gallery/data/export_baseline_followup.py
```

The gallery's follow-up chart compares all six selections for each correction
method on the same 2,327 IMPROVE test filters. The restricted-membership table
separates its 137 original test members from the 2,190 outside members. The
routing chart shows grouped training-site folds and the previously inspected
outer sites, with the severe VIBES fold error retained. Download links expose
the executed notebook, per-filter predictions, membership and metrics. These
analyses are exploratory because the original test outcomes had already been
inspected. The Addis readiness gate found no independent thermal EC matches,
so no Addis accuracy score appears.

## Spectral similarity tab

The **Spectral similarity** tab answers "what looks most like this?" for any
target: one of the 158 sites in the frozen full-profile AIRSpec / VIBES run
(157 IMPROVE sites plus Addis), or one season at a site. Every other site and
site-season is ranked by the **mean signed Pearson r** over all filter pairs,
excluding self-pairs. The 500 most similar individual filters from other sites
are scored exactly as `seasonal_analogs.mean_correlation_scores` scores an
analog library, and the exporter asserts parity to within 1e-9. The page shows
the ranking, a season-by-season matrix for the target's site, the target's
spectra over its closest matches, where those matches come from by site and
season, and a downloadable filter list. Spectra method (AIRSpec / VIBES) and
all four analog-selection masks are switchable. The masks change which
channels are compared, never the spectra.

Site names, states and coordinates come from the `Sites` sheet of the
IMPROVE Query Wizard workbooks, located by `improve_io.improve_dir()` (set
`AETHMODULAR_IMPROVE_DIR` if the Drive folder isn't mounted); Addis comes from
the frozen ETAD metadata. They appear wherever a site code does: tooltips, the
filter table, and both CSVs. In the spectra chart, hover a trace to identify
it and click to pin it.

Seasons are fixed month bins. Addis uses the canonical Dry Oct–Feb, Belg
Mar–May and Kiremt Jun–Sep; IMPROVE sites use meteorological seasons. Six
Addis filters have no date in the frozen ledger and count toward all-year Addis
only. Rebuild with:

```bash
uv run --locked --no-sync python gallery/data/export_similarity.py
```

The export takes about ten seconds and writes about 27 MB to
`app/public/data/similarity/`. Each method × mask pair has a group × group
score triangle and a top-500 list, and each method has binned per-filter
traces. The page loads only the files for the current method and mask.

The **95% fit uncertainty** checkbox is off by default and persists across tabs
and shared URLs (`ci=1`). It shows pointwise line confidence bands and marginal
slope/intercept intervals for each selected estimator. Live plots use 500
deterministic bootstrap resamples of the displayed finite pairs, preserving
x/y/uncertainty alignment and joint slope/intercept covariance. Where all paired
filters have site/date metadata, whole calendar months are resampled within each
site; otherwise the readout identifies a paired bootstrap that assumes independent
pairs. At least eight pairs, six months in each site for block resampling, and
90% valid fits are required. Hover the stats box for the resampling assumptions.
These are exploratory intervals conditional on the displayed PLS model, exclusions,
Deming ratio and York error assumptions; they do not include calibration-training
uncertainty, MAC uncertainty, or individual measurement/prediction errors.

Saved seasonal coefficient intervals follow the toggle; saved weighted York
standard errors become explicitly labelled approximate 95% normal intervals
(±1.96 SE). Cross-site intervals are calculated only when the raw pairs reproduce
the saved estimator coefficients. Saved specification/sweep summaries without
intervals remain point estimates with an availability notice. Separate 10–90%
variability ranges across cross-validation splits and spectral percentile envelopes
retain their own meaning and are unaffected by the 95% fit control. Reset fits
restores Deming alone with fit uncertainty off.

**Fit grouping** in the Fits sidebar switches between one pooled fit and a
separate fit per site (`fitgroup=site` in shared URLs). It applies to the main
scatterplot, density plot, scatter matrix, sample-drawer crossplot, multi-site
meeting analog crossplots, and the Addis/Bishoftu Baselines plots. The same
styled control is available beside those charts. Per-site fits use only finite
paired values from that site, including aligned uncertainty vectors and month
blocks, and cover that site's observed x range. Sites need at least three pairs
and nonconstant axes; the others draw no line. Point colours keep the selected
grouping, not the fit grouping. Statistics appear below the plot; meeting analog plots
keep their longer per-site readouts in an expandable section. Site colours come
from gallery metadata where available; meeting point colours retain their
role/season meaning. Matrix correlation summaries remain pooled for the selected
population. Baselines chart controls can explicitly override the gallery setting;
their default follows it, while two-band fits stay hidden in default pooled mode.
Reset fits also restores pooled grouping. Single-site calibration plots and
existing per-site transfer panels already have one fit for each displayed site.

Drawer reference choices persist in copied URLs (`sampleRef` query parameter).
Site/four-site references use the complete gallery export after canonical
exclusion flags, independently of the main graph's subset. The public-network
reference is `data/spartan_reference.json`, generated with
`uv run python gallery/data/export_spartan_reference.py`: 4,363 physical filters
at 37 locally available ChemSpecPM25 sites over all available dates, with known
study exclusions flagged and removed by the reference selector. It uses actual
filter values, not averaged site medians. Carbon is the public, rounded FTIR
product; the EC/OC labels do not represent independent measurements. Public BC
is not substituted for HIPS BC. HIPS and FTIR functional groups have no network
reference here, so their selected-filter values remain visible with an explicit
unavailable comparison. The public reference retains upstream quality decisions
at sites without a study exclusion registry. Ratios require paired fields;
percentiles need at least four finite reference values. Network points lacking a
full gallery record have hover details without opening a nonexistent record.

### Completed rank-70 VIBES migration (2 October 2026)

Current Baselines views include paired residuals, loading strata, exact spectral
region decomposition, blank distributions, common-test calibration selection,
spectrum-only routing, training-only PCA and the 31-spectrum external pilot.
The Addis/Bishoftu optical and two-band scatterplots offer no fitted lines,
one pooled fit, or separate fits per site. Site fits match the point colours,
use only that site's paired values, and cover its observed x range. Equations,
R² and pair counts appear beside the plot; the Fits sidebar controls estimators
and uncertainty. Optical Deming fits retain the configured HIPS error ratio;
two-band Deming fits assume equal error variance. These display fits do not
refit the frozen EC prediction models.
Seasonal/combined calibrations were refitted on both the full (2,722 channels)
and shared (2,002 channels) corrected grids. The category grid is complete:
9,010 fits, including 3,138 unchanged spline fits and 2,936 per VIBES window.
Original calibration panels below the specification curve use spline/raw/derivative
inputs; they have no VIBES results to migrate. Existing SPARTAN chemistry products
remain measured/source products and are not replaced with these experimental models.

Rebuild from the validated recovered correction with these commands, in order:

```bash
uv run aeth doctor
uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py meeting
uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py grid
uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py export-meeting
uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py followup
uv run python research/ftir_hips_chem/workflows/migrate_vibes_gallery_rank70.py export-followup
uv run python research/ftir_hips_chem/workflows/export_vibes_rank70_paired.py
uv run python gallery/data/export_baseline_applicability.py --completed
uv run python gallery/data/export_similarity.py --completed
uv run python research/ftir_hips_chem/workflows/migrate_vibes_external_rank70.py
```

The grid and external corrections resume only against identical input hashes.
The meeting export rejects incomplete or duplicated grids. Derived outputs live
in `output/tables/vibes_fullrange/gallery_rank70_20261002`; generated gallery
assets are git-ignored. See [migration audit](../docs/vibes-gallery-rank70-migration.md)
for source provenance and coverage.

### Native SPARTAN network data and loading

A preview workspace without the native source bundles can restore the existing
published export with `uv run python gallery/data/restore_spartan_assets.py`.
The command verifies every asset against its content-addressed filename and
records source/asset hashes in `spartan_network/restoration.json`. It copies
existing measurements and corrections without refitting. Include the complete
`spartan_network/` directory when packaging a Site; its index alone is not enough.

The chart site picker uses `public/data/spartan_network/index.json`, a small
site/coverage directory. Only the selected sites' compressed filter tables load.
Opening a filter loads that site's native record directory and that filter's
spectrum file, independently of its chemistry. All spectra stay at native
resolution; repeat analyses are selectable. The drawer's **FTIR spectrum** block
switches between Raw, Spline (AIRSpec), VIBES and Both; the corrections are
precomputed for every analysis (below), never fitted in the browser. For Addis
filters, “Calibration-run spectrum” (collapsed) still loads the frozen runs'
corrected traces, 10 cm⁻¹ bins, the ones the calibration used.

**Stored traces** (`gallery/data/spectrum_codec.py`, decoded by `lib/spartan.ts`):
integer steps of 1e-8 absorbance, stored as differences from the previous point,
with each 32-bit difference split into four byte planes, then gzip. The rounding
(≤ 5e-9) is below float32's own spacing, and a file is about half the size of
float32: measured on 400 spectra, 10.6 KB → 5.5 KB per filter (1e-7 steps would give
4.3 KB with rounding still ~40× below the point noise; `--step 1e-7`). Gaps are kept
as runs. Each analysis carries `series.raw`, and where the baseline run has it,
`series.airspec_baseline` (native grid, 1425–4000 cm⁻¹; corrected = raw − baseline)
and `series.vibes_corrected` (on the VIBES background's 2,722-point grid, given in
`index.json` `baselines.vibes.grid`).

**Baselines** come from `research/ftir_hips_chem/workflows/network_baselines_20261019.py`:
AIRSpec (APRLssb spline, df 6/4) on each native grid, locally (~2 min for all
4,452 analyses); VIBES with the gallery's saved background (87 blanks, rank 70; no
refit), after averaging each native spectrum onto that background's grid, on a
Colab VM. The exporter picks them up from that run's folder when present and
checks each against its spectrum's length. Non-Addis VIBES traces use a background
learned from IMPROVE and Addis blanks, which the drawer says.

Configure the unpacked source folders through `AETHMODULAR_SPARTAN_FTIR_BUNDLE`
and `AETHMODULAR_SPARTAN_HIPS_BUNDLE` in the gitignored repo `.env`, then run:

```sh
uv run aeth doctor
# Rebuild the existing public/lab chemistry first if those sources changed:
uv run python gallery/data/export_spartan_reference.py
uv run python gallery/data/export_spartan_network.py
```

The exporter verifies both native bundles' source hashes, keeps the native
archives outside the gallery, derives `−log10(sample/background)` with each
analysis's own scans and scaling, and writes gzip assets with content hashes
in their names. Nonpositive single-beam pairs become gaps; unsupported formats,
missing scan references, and background extrapolation stop the export. The
index is replaced only after its assets are complete. Native FTIR and HIPS
coverage is reported separately from public and delivered measurements. Raw
HIPS transmittance/reflectance is never substituted for delivered Fabs or BC.

The 19 October 2026 snapshot has 40 known site entries (38 with filter rows),
5,182 physical PM2.5 filters across the existing chemistry and native metadata,
and 4,452 native FTIR analyses across 28 sites. The native spectrum archive also
retains PM10 and field blanks with their types; chart rows and the PM2.5 drawers
never substitute those for PM2.5 measurements. It includes 4,274 registered-site
HIPS sample readings. Unassigned native lab blanks stay in the original bundle.
Missing native records are coverage gaps; public measurements are retained.
Filter counts are distinct from non-null measurement or matched-pair counts.

Measured files for this snapshot: the default four sites' filter payloads total
about 173 KB compressed. The previous monolithic network reference is 4.44 MB
as JSON, or about 701 KB gzipped: the default site transfer is about 75% smaller
when comparing compressed sizes. All sites' filter payloads total about 730 KB; a filter's spectrum
file (raw plus AIRSpec) is about 7 KB compressed, 32 MB for the network. These are data-transfer sizes, not a
page load-time benchmark. Calibration exports load separately after the initial
filter view and only on pages that use them.

Both full publication and `gallery/share/build_share.py` retain the site and
spectrum shards, so online site picks and drawers have the same coverage as
local ones. The loader decompresses explicit `.gz` files in the browser; static
hosting needs no special `Content-Encoding` setup. The publication scanner
inspects compressed JSON as well as ordinary text. Regenerated shards are
ignored by Git and travel with the existing gallery data snapshot, rather than
in the source repository.

### Checking what a network update adds

```sh
uv run python gallery/data/audit_spartan_update.py
```

This compares physical IDs against the union of the old focus and network
exports, FTIR analysis IDs against the previously staged site pulls and Addis
spectra, raw HIPS readings against the previous archive, and downloaded public
chemistry files against the local mirror. Summary JSON and per-ID/site CSVs go
to `research/ftir_hips_chem/output/tables/spartan_network_update/`; hashes pin the
compared inputs. Override the previous-source options when comparing another
snapshot. Counts retain native repeats and identify their filter populations.

The October 19 bundle adds 81 physical PM2.5 filters beyond both old gallery
exports, 3,383 FTIR analyses beyond the previous 1,069 (23 additional sites),
and 152 raw HIPS sample analyses / 304 sample-and-reference readings. No previous
analysis IDs or raw HIPS readings were lost, and common HIPS measurement values
were unchanged. All 74 downloaded public chemistry files match the local mirror.

When combining focus filters with network sources, the app now fills both absent
fields and explicit nulls. This recovers 96 EC values, 96 OC values, and 51 HIPS
Fabs values on existing focus filters, alongside other chemistry. These are
previously unshown available products, not new independent carbon measurements;
ChemSpec carbon remains a duplicate FTIR product. Existing non-null values,
including zero and the more precise in-house FTIR values, retain precedence.
Exclusions from either source remain flagged. The drawer lists fields filled
from the network export. Frozen calibration predictions are not rerun.

The Pages workflow uses one concurrency group with cancellation enabled: a new
deployment supersedes older ones. Run names include the source commit and data
snapshot so the current version can be identified in Actions.

## Dashboard cohorts, contributing data and snapshots

On **Network → Map**, the SPARTAN picker groups sites by their last dated sample in the loaded
inventory. **Recent** covers the two calendar years ending on the newest sample in that release,
including both dates. **Earlier** covers last samples before the cutoff. **All** also includes
sites without a dated sample. The picker describes sampling history. It cannot establish which
stations are operating. The choice follows the Network sheets. Dates, seasons and exclusions
then narrow the filters at those sites, leaving each site's classification unchanged.

The table above the map shows PM₂.₅ mass, FTIR EC and HIPS BC. Choose a measurement name to
map it, or use the picker for another field. The median, mean and middle 50% use individual
physical filters pooled across sites, so sites with more measurements contribute more weight.
Select a count to inspect the contributing filters and download all three fields together.
The bubbles summarize each site separately.

**Available** uses each measurement's own filters. **Matched** keeps only physical filters
with all three values, including the selected FTIR variant. **Linearised only** narrows that
set to filters with a finite corrected HIPS BC value. These choices apply to the SPARTAN
Network sheets, including the site cards. Switching HIPS to **Measured** shows **Matched**
in place of **Linearised only** until the correction is enabled again. Changing the cutoff
can change the PM₂.₅ and FTIR summaries by changing which filters qualify.

**FTIR vs HIPS** always plots matched filters, colored by PM₂.₅ mass. Select the count
beside R² for the exact rows in the plot. HIPS BC is optical absorption divided by the
selected MAC. The comparison describes association with FTIR EC and cannot establish EC
accuracy. Public BC and SSR estimates never substitute for lab HIPS BC in this comparison.

Use **HIPS** above the network map to switch between **Measured** (the default), **From τ**
and **All filters**. Drag or type the cutoff in **From τ**. Filters below the cutoff keep
their measured response. The full correction starts at the cutoff, creating a step of about
×1.25 at τ = 0.45 with the default ceiling. The cutoff is a sensitivity setting. **Plot**
opens the gallery's shared model, ceiling, MAC and site rules. The link keeps these choices.

The **HIPS BC** row selects the lab series for the bubbles. The dashboard
count includes any physical filter with lab or public HIPS once. A missing volume or undefined
correction leaves the affected HIPS values unavailable. Each card and the map report how many
of their own contributors were linearised. The before and after means use the same lab HIPS
contributors, MAC and units on both sides. Public SSR estimates, PM₂.₅ mass and FTIR EC keep
their original values. Ratios involving HIPS follow the chosen correction. Saved summaries
such as the separate All SPARTAN sites map retain their exported values.

**Site cards** opens in groups on the Network dashboard. Choose **Auto**, 1, 2, 4, 6 or **All sites**.
Step through groups, or press **Play** and choose a time per side. **Flip** shows Medians and
Stats in turn. Switch it off to keep the chosen side. Playback pauses while a card is hovered
or focused, and while the tab is hidden. Shared links reopen paused. The first card tile rings
its current group on the map. **Follow cards** fits the map to those sites with mapped values.
**Compare** opens the group together. Select a site name for its own dashboard or a measurement
count for its contributing filters.

Bars scale positive medians to the largest site median across all groups in the tile. Lines show
monthly medians. Stats adds the mean, measurement coverage and quartile bounds (at least four
values). The actual field name identifies any documented substitute. Use **⋯ → Card accent** for
a dot, a straight line on any edge, an outline or no accent. The same menu sets the three
measurements and sort order.

**TV mode** shows the current dashboard sheet without chart controls or legends. Choose the filters, card
group size, **Flip**, **Time per side** and **Follow cards** in the interactive dashboard,
then select **TV** beside **Present**. Site cards advance automatically, even with the pointer
over them. Playback pauses in a hidden tab. Groups shrink to fit the display, including when
**All sites** is selected. The map rings the displayed sites with mapped measurements.
The totals still describe the full selection. On the Charts
sheet, long correlation rankings advance every 12 seconds and show the current row range.

TV mode opens in the current window, including from **Aa → Copy TV link**. Move the pointer,
tap, or press **Tab** to reveal **Quit TV mode** and, in supported browsers, **Full screen**.
The buttons fade after three idle seconds and stay visible during keyboard use. Leaving full
screen keeps TV mode running. Use the left and right arrows to change sheets. **Quit TV mode**
or a double-click returns to the dashboard. **Esc** leaves full screen first and quits TV mode
when windowed. A local preview link works only on the computer running the gallery.

When adding dashboard UI, mark interactive-only groups with `data-tv="hide"` on their outer
element. A single rule under `html.dash-tv` hides them. Use `useDashboardTV()` when a component
needs different behaviour, such as automatic playback, or a read-only replacement. TV applies
the tile legend's Off setting temporarily and preserves the saved setting for the interactive view.

Dashboard tiles have an information strip showing the physical-filter count and whether they follow
page filters, additional tile filters, or a retained reference cohort. Open the strip for the effective
sites, seasons, dates, measurement methods, finite-value coverage and source provenance. **View data**
opens the finite measurement inputs; the dialog explicitly distinguishes these inputs from any later
chart-specific clipping or grouping. Its table supports search, pagination, CSV download and opening
an individual sample record.

A headline number opens its exact contributors when clicked. Monthly-band aggregate markers support
click or Enter/Space to open that site's calendar-month contributors. Distribution charts offer each
existing group's contributors below the plot. Scatterplot controls offer **Show fit observations**;
these are the current panels' observations after legend/log filtering, including below-zero values
that the fit uses even when the displayed axes clip them.

Use a tile's **⋯ → Filters for this tile** to narrow it by site, season and date. **Retain reference
cohort** stores its physical IDs in the view, so page date/season/site/exclusion changes do not silently
change its membership. It retains membership rather than historical values: data refresh, unit/MAC,
baseline and estimator choices remain shared. If a different source selection no longer supplies some
retained IDs, the information dialog reports the missing count. **Use page filters** reconnects it.

**Edit → + Add** searches chart names, groups and descriptions and shows schematic previews. Calibration
charts remain discoverable before their data loads; adding one requests only the run export. A data
failure offers **Retry data**, and a render failure stays inside its own tile. Research-note tiles
store plain text in the view, including citations and hypotheses; text is never evaluated as markup.
On a phone, **+ Add chart** is in the dashboard header's overflow menu.

**Aa → Save this sheet** offers named browser checkpoints and a versioned JSON snapshot. Checkpoints
reuse saved views and reopen against available data. Snapshots include the resolved active sheet,
per-tile row populations, metadata, view choices, source provenance, available auxiliary files and a
SHA-256 checksum. Calibration snapshots retain their run inputs. Weather/map snapshots retain their
available auxiliary exports; unavailable optional files remain unavailable in replay. Snapshots above
25 MiB must be split into smaller sheets. The checksum detects accidental changes, not authorship.

**Open snapshot** validates the file and replays its saved populations separately from the live-source
cache. A banner identifies replay mode. The application/build assets are still needed; a snapshot is
not an executable offline copy of the site. View links do not carry the imported file, and reloading
requires opening it again. **Return to current data** ends replay. Private data is not published by
these controls; the existing public-build exclusion checks still apply.

For browser verification, build the production app, then run `npm run test:dashboard`. The Playwright
configuration uses `/usr/bin/chromium` when available, accepts `CHROMIUM_PATH`, and otherwise uses the
Playwright browser installed with `npx playwright install chromium`. The suite covers the new workflows
and all registered chart kinds. Screenshots and machine-readable results are written to
`deliverables/dashboard_superset/` at the repository root. The implementation review and measurement
notes are in that directory's README.
