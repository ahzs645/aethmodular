# AGENTS.md — `gallery/`

Rules for the React/D3 gallery (`gallery/app`) and the exporters that build its
data (`gallery/data`). Read this before drawing a chart, adding a page, or
changing an exporter. The repo-wide rules (environment, machine paths, carbon
provenance, naming) are in the [root AGENTS.md](../AGENTS.md); they apply here
too. The long reference is [README.md](README.md), with
[docs/gallery-chart-standards.md](../docs/gallery-chart-standards.md) and
[docs/gallery-data-pipeline.md](../docs/gallery-data-pipeline.md).

These sections moved here from the root AGENTS.md on 2026-12-14, unchanged.

## Seasons in the gallery

The gallery's season chips default to each site's local calendar (see
[docs/site-seasonality.md](../docs/site-seasonality.md)); the Ethiopian
`dry_feb`/`belg_feb` options are shared month bins across all four sites, not
local Beijing, Delhi, or JPL seasons.

## Adding a chart

- Gallery charts (`gallery/app/src/charts/`): a new chart reads its height
  from `useFitHeight()` (`lib/chartFit`; null outside a Dashboard tile, so it
  keeps its own height elsewhere), keeps view settings in `useChartOptions` or
  `useSearchParam` rather than bare `useState` (`useTileSetting` is now an
  alias of `useSearchParam`; a moved key lists the old one in `legacy`), draws
  one `ChartFrame`, and
  registers itself in `components/dashboard/registry.tsx` so the Dashboard's
  Add chart menu offers it. Run `npm run index:charts` after adding one.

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
the shared piece in [docs/gallery-chart-standards.md](../docs/gallery-chart-standards.md)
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
absorption trusted only where AOD 440 ≥ 0.4), is in [docs/gallery-data-pipeline.md](../docs/gallery-data-pipeline.md).
