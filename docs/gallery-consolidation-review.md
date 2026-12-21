# Gallery review: repeated figures and distinct tests

## Investigations, navigation and chart reuse

This pass starts from `aefe233a`. The public directory has 49 pages in six areas. Meetings accounts for 19 topics on 11 dates. Each topic retains its link and its place in the sequence. Grouping topics by date in both the directory and the page drawer keeps the distinctions visible. Use the Investigations menu to change area, **Browse pages** to change page, and the page contents to jump to a section where available.

The dock shows **Samples** for the population, **Plot** for shared display settings and **Page** for controls specific to the current analysis. Calibration and Target keep their descriptive labels. A page with fixed data can explain its sample set without offering filters that would have no effect. A chart's own options stay with the chart.

The [experiment guide inventory](gallery-experiments.md) tracks the 19 research questions, the figures they use, and which comparisons depend on historical summaries.

The search index now covers 694 chart entries in 179 files, including all five Data availability views and seven Aethalometer pages. Regenerate it with `npm run index:charts` in `gallery/app`. A search entry, a rendered chart, a saved table and a scientific test each count a different thing.

| Evidence | Finding | Maintenance decision |
| --- | --- | --- |
| 12 declarative meetings | 212 figures use nine kinds in [Figure](../gallery/app/src/components/Figure.tsx), including 85 tables and 26 heatmaps. | Add display behavior to the shared renderer. Keep the question, labels, data and short caveat with each definition. |
| 193 tables in 12 default meeting exports | 187 distinct payloads. The six identical pairs in the earlier review below still account for all exact repeats. | Preserve the frozen exports and bidirectional links. The same rows sometimes support different calculations. |
| Oct 28 all-filters option | Its 20 tables include seven unchanged from the default run. Including this option brings the total to 213 tables and 200 distinct payloads. | Keep both snapshots available through the same meeting. The other 13 tables change or add evidence. |
| Held-out site comparison | The flag study had its own interval plot, label offsets and pointer handling. | [IntervalStrip](../gallery/app/src/components/IntervalStrip.tsx) now draws both estimates and moves the kept and missed counts below the row on small screens. |
| HIPS and research results | Both used the same table layout. | They now use [DataTable](../gallery/app/src/components/DataTable.tsx). Keep interactive selection tables separate where row actions differ. |
| Pollution rose and polar plot | Both grouped wind observations by site or season. | [windGroups](../gallery/app/src/charts/weather/roseParts.tsx) prepares both views. The rose and polar statistics remain separate. |
| Reading guidance | Long captions crowded the charts even with Explain off. | Use `<ReadingNote>` for optional interpretation. Keep critical warnings, units and exclusions visible. Explain and exports retain the full caption. |

### Reading guidance and phone checks

The **How to read** action starts off. Readers can enable it in **Display and data → Interface**. The browser saves this preference independently of chart notes and Explain. Compact dashboard tiles keep it in their menu. A [chart guide](../gallery/app/src/components/ChartGuide.tsx) combines the current subtitle, tip, meeting commentary and detailed captions. For saved figures that need a reading instruction, [Figure](../gallery/app/src/components/Figure.tsx) uses the selected variant’s field labels, groups, units and reference. Keep conclusions specific to the study in the source page. Use `noteSummary` or `<Note summary={…}>` for a short lead inside the dialog. Use `<Note>` or `noteAlways` without a summary for essential context on the chart.

The browser review covers 68 public routes and 34 additional private routes. At 375 px, all 45 previously flagged charts fit their cards. Eight fit without horizontal scrolling and 37 retained a scrollable plot, diagram or table. In 22 of those frames a scale, site name or row identifier stays fixed while panning. A focusable scroll area and a cue next to the guide appear when content exceeds the available width. The complete plot uses its original coordinates during export.

| View | Change |
| --- | --- |
| Calibration | Choice labels wrap in specification curves. The choice and value axes stay aligned with the strips. Cross-site configuration labels wrap in the common heatmap. |
| Composition and functional groups | The stacked bars share a fixed vertical axis with grid lines behind the moving bars. A site’s seasonal bars remain together. |
| Site comparisons and sampling | [SiteSummary](../gallery/app/src/components/SiteSummary.tsx) draws both instrument summaries. Sample-day timelines keep the three instrument names beside each site. |
| HIPS and meetings | The Warren yearly comparison uses [HeatMatrix](../gallery/app/src/components/HeatMatrix.tsx). Meeting matrices split at column boundaries when the formatted values need more space. The five prediction columns fit together at 375 px and use two groups at 320 px. |
| Protocol review | [MetricBarRows](../gallery/app/src/components/BarRows.tsx) keeps the three SPARTAN scales, missing values and above-reference indicators. [RangeBandMarks](../gallery/app/src/components/RangeRows.tsx) draws both TOR reference populations and the site ticks. The paired filter points retain their original editing and selection logic. |

The filter explorer and instrument timelines count different events. Retain the distinction between sampled filters, daily bins, missing months and measurement coverage when sharing their components. Network layouts and scientific diagrams still have dedicated geometry.

### Private data availability

The local rebuild produced `baseline_lab.json` and `seasonal_carbon.json`. The lab now checks the export manifest before showing optional model panels and download links. The raw scans, metadata, lot map and matched baseline data needed to rebuild the seasonal model and lot checks were unavailable locally. The two optional files are `seasonal_ml.json` and `seasonal_checks.json`. The portable review supplies the available diagnostics. It cannot replace native spectra for model training. Follow the [gallery data pipeline](gallery-data-pipeline.md) for private exports.

## Earlier inventory

The chart search, meeting figures and research timeline count different things. This review uses the gallery source and saved meeting bundles at revision `6d224f4e` as its starting point.

| Inventory | What repeated | What was distinct |
| --- | --- | --- |
| Chart search | 341 entries across 16 tabs included one repeated Spectra entry and four entries for a page control. Two distinct plots also had the same search title. | After cleanup, 336 entries. The optical comparison and the two-band spectral plot now have their own searchable titles. |
| Nine declarative meeting bundles | Six pairs of tables contain identical columns and values under different bundle or table names. | Of 152 tables, 140 occur once. The six pairs bring the total to 146 distinct table payloads. |
| Research history | Four records each listed their evidence page twice. Fourteen destinations serve multiple records. | After deduplication, 59 of 120 records have 66 links to 32 distinct destinations. Eighteen destinations serve exactly one record. The other 61 records remain available through the timeline, including source-only work and evidence gaps. |

The search index covers navigable titles it can extract. Private diagnostics and notebooks also appear in the research history. The table comparison checks whole column arrays, including row order, while ignoring JSON formatting and the order of column names. Distinct payloads can still be subsets, transpositions or different summaries of the same filters. Neither count estimates how many independent experiments ran. [Chart index](../gallery/app/src/chartIndex.json) · [Meeting definitions](../gallery/app/src/meetings) · [History catalog](../gallery/app/src/sections/research/history.generated.json)

## Repeated meeting figures

| Presentations | Evidence reused | How to use the paired figures |
| --- | --- | --- |
| Oct 9 loading summary / Nov 9 status | Identical `loading_summary` and `loading` tables. The October table shows additional percentile columns. | Use Oct 9 for the full loading comparison and label Nov 9 as a recap. |
| Oct 28 seasonal calibration / Nov 9 status | Identical `cals` tables. Both figures show slope, intercept and R² for the same five calibration sets and 189 Addis filters. | Link the concept map to Oct 28 once. Keep Nov 9 as the dated interpretation. |
| Nov 10 offset / calibration procedure | `ftir_selection` and `selection_bias` repeat the same selection-bias sweep. | Use the procedure figure for how the choice of filter changes the answer. |
| Same two Nov 10 pages | `ftir_level` and `level` repeat the held-out FTIR/TOR ratio and site-resampled intervals. | Keep one analytical destination for the held-out ratio. Preserve the offset page’s caveat about selection on TOR measurement error. |
| Same two Nov 10 pages | `ftir_values` and `ocec_values` repeat the same OC/EC histogram. | Use one composition histogram as the entry point for both questions. |
| Same two Nov 10 pages | `ftir_by_site` and `by_site` contain the same rows. One plot puts FTIR/TOR on the vertical axis. The other puts thermal EC mass there. | Keep both figures. One shows transfer performance and the other describes the calibration population. |

Each pair links both ways from the figures. The first five share chart settings or table columns, including the histogram bins, reference lines and interval endpoints. The October loading table includes its two extra percentiles. Each meeting keeps its figure IDs, captions and frozen tables so earlier citations still open the dated evidence. [Shared calibration figures](../gallery/app/src/meetings/calibrationFigures.ts)

The Nov 11 network, procedure and seasons bundles contain 14, 14 and 13 tables respectively. The Nov 16 VIBES settings bundle contains 26. Every one of those 67 tables occurs only once in the nine-bundle comparison. Several reuse filters while changing the test, as in the pooled and within-season optical checks.

## One-off charts moved to shared components

| Where | What is now shared | What the reader can still check |
| --- | --- | --- |
| Baselines · Common-test calibration selection | Labelled horizontal bars and the method key. The dashed line marks the full-pool spline baseline (AIRSpec) result. | Select both corrections to read them under each calibration choice. Hover a row for training size, MAE and the interval on the RMSE difference. |
| Baselines · Spectra beyond the training 95th percentile | The same horizontal bars, grouped by population on a fixed 0–100% axis. | Switch the spectral diagnostic to see the share above its own training threshold. Hover for the numerator and denominator. |
| Aethalometer · High days and day-to-day change | The season, weekday and month panels now use the same plotting component as the adjacent day-to-day histogram. | Season and weekday bars count high days. Monthly bars show signed mean changes, with positive and negative values on opposite sides of zero. |
| AERONET · SSA spectral shape | The shared line plot draws the four measured wavelengths and their standard-error whiskers. | Use the legend to isolate a site or season when lines overlap. The point readout gives the wavelength, mean SSA, standard error and contributing window count. |
| Weather · Measurement by wind speed | The shared line plot draws site medians for bins with at least three filters and an interquartile band from four. It also serves the one-site view and dashboard tile. | Beijing has adjacent 0.25 m/s bins with five, three and five FTIR EC measurements. The median continues through all three. The band has a gap in the middle. Bins with fewer than three break both. |

Baseline labels distinguish the spline correction, current VIBES and archived VIBES. The calibration-method and spectral-diagnostic choices travel in copied URLs. Both diagnostic figures show the active choice. [Wind-speed concentration](../gallery/app/src/charts/weather/WindSpeedConcentration.tsx) · [Shared chart components](gallery-chart-standards.md)

## Evidence worth keeping separate

| Similar-looking views | What the second view adds |
| --- | --- |
| Published FTIR EC versus measured HIPS / versus linearised HIPS | Changes the optical comparator on the same filters. The change in intercept tests a proposed explanation for the disagreement. |
| Frozen-model VIBES rank and tau sweep / refitted IMPROVE cross-validation | The first measures the cost of changing preprocessing under a fixed calibration. The second measures prediction error against thermal EC after refitting. |
| Held-out IMPROVE thermal EC / five Adama quartz pairs / Addis HIPS agreement | Three different populations or reference measurements. Adama supplies a limited external check. Addis absolute EC accuracy remains open. |
| Earlier residual learner / later paired increment test | Both open “Residual learners.” The later test compares spectra against a metadata baseline on paired filters. Its uncertainty interval includes zero. This qualification warrants its own record. |
| Baselines / September meeting, both titled “Baseline versions” | Both explain the archived VIBES range. The former points to the current comparisons and the latter records the historical prediction window. A shared methods note could hold the common definition. |

Four history records had duplicate within-record links: the decision workbook and the three filter-only notebooks. Each now lists its destination once. Different records can still link to the same evidence page. “Protocols and transfer” serves nine records, “Model form and VIP” five, and “Components and CV,” “Filter-only transfer limits,” “Spline baseline vs VIBES” and “What counts as EC” four each. The network spectral map, February calendar sensitivity, mass lead and Adama TOR study are examples of single-record destinations. [History records and corrections](../gallery/app/src/sections/research/history.generated.json)

## Following a research question

In **Investigations → Concept map**, six questions lead to 19 figures across the nine dated meetings. A line connects questions that share a figure. Each question gives its finding, its limits and the figures used to reach it. The meeting labels distinguish presentations held on the same day. Full builds also link to the underlying research records, including later corrections and the blocked Addis validation test. [Questions and figure references](../gallery/app/src/lib/researchQuestions.ts)

For example, the November 10 fit brought the Addis intercept close to zero. The November 11 follow-up asked whether the corrected response was proportional. Its exponent at Addis was 0.84 (95% interval 0.77–0.91), below the proportional value of 1. Both results appear under **HIPS loading**. Absolute Addis EC accuracy remains open under **Thermal reference**. [November 10 fit](../gallery/app/src/meetings/closure-20261110.meeting.ts) · [November 11 proportionality check](../gallery/app/src/meetings/hips-procedure-20261111.meeting.ts)

The Baselines signal-preservation export in the gallery repository at `6cee194` contains the **6 November rerun**. The recorded hashes match the validation code and workflow in this checkout. At 0.05 AU in the shared spectral window, eight of nine held-out blanks contributed VIBES recovery values and all nine contributed spline values. For the broad hump, median recovery was 18.80% and 0.96% respectively. The original run reported 18.92% and 0.95% across nine blanks per method. [VIBES experiments and run comparison](vibes-gallery-continuum-check.md)
