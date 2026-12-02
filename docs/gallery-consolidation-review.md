# Gallery review: repeated figures and distinct tests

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
