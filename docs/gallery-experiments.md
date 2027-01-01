# Experiment guides in the gallery

Open **Investigations → Experiments**. Choose a question, then select a figure. Open **Guide** beside the page controls to see the question, finding and numbered figures. On phones the tabs sit at the bottom and return when you scroll up. **← Experiments** returns to the question and date. **End guide** removes the tab. The mobile picker and desktop list use the same question keys.

For chart methodology, enable **Display and data → Interface → How to read**. On phones open **More (⋯)** first. Reading links start off and the browser remembers your choice. **Equations** remains available independently on charts with formulas.

**By topic** lists each question once. Choose a report under **How the question developed** to open that update in **By date**. For example, [the November 24 ceiling checks](https://projects.ahmadjalil.com/aethmodular-gallery/?investigations.view=experiments&investigations.order=date&investigations.experiment=bend&investigations.date=2026-11-24#tab=investigations) connect the HIPS question to the meeting, earlier and later reports, and the existing figures. Dates identify reports, meetings or source updates. Model runs and sampling periods have their own dates. Questions with no confirmed report date remain searchable.

The public gallery includes 22 updates for 13 questions. Three questions have no report date. The saved Jacros record appears separately under **Study context** and on its November 9 source date. Public Timeline bookmarks open the date view and keep saved groups. Record bookmarks still select Jacros. In the full gallery, **Timeline** and **Connections** retain the source history. Guides and records link both ways when they open the same gallery page. Sharing a date or a page does not establish a scientific dependency.

Each key below can be used in a link such as `?investigations.view=experiments&investigations.experiment=transfer#tab=investigations`. The public bundle contains 16 questions. The full bundle includes three additional guides for June splits, excluded calibration filters and PMF.

| # | Question key | View | Availability | What to check |
| --- | --- | --- | --- | --- |
| 1 | `spectra` | Paired spectra and predictions | Both builds | Selecting a matrix cell updates a prediction plot and spectra for the same test season. Switch from the middle 50% to individual traces. |
| 2 | `transfer` | Training and test seasons | Both builds | Four reference selections cross three Addis seasons. Each cell reports the sample count. Switch between the RMS gap to optical HIPS and squared correlation. |
| 3 | `hours` | Sampled time and elapsed time | Both builds | Paired bars show the 23 timing flags in the September audit. Grouped windows show their range. Active periods inside a window remain unknown. |
| 4 | `retention` | Analogs across resamples | Both builds | Switch between retention intervals and a stable core chosen in at least 160 of 200 draws. The report gives counts but lacks individual dropout histories. |
| 5 | `baseline` | Before and after correction | Both builds | Start with two methods on common axes. Expand to the other methods or inspect one filter. |
| 6 | `winner` | Reselection across sites | Both builds | The site matrix links to win frequencies for the August finalists under two resampling schemes. A new model selection leaves those historical frequencies unchanged. |
| 7 | `pilot` | Adama pairings | Both builds | The five-date pilot keeps both flagged dates and the quartz comparison visible. A shared date can involve two different filters. |
| 8 | `dates` | Date matching | Both builds | The Candidates view counts each selected physical filter once and lists its IR dates. September’s timing audit has a separate tab. Nearby readings do not establish active overlap. |
| 9 | `source` | Source and target scores | Both builds | Transfer mode in the slope plot compares held-out TOR performance with target HIPS disagreement. Select a point or table entry to read the cohort and both scores. |
| 10 | `correction` | Optical correction by site | Both builds | The site summary keeps the Addis improvement and Pasadena deterioration together. The guide links the held-out months and labels the volume simulation. |
| 11 | `bend` | HIPS response | Both builds | The response plot explains the decision rule at τ = 0.45 and links to ceiling sensitivity and the held-out scores. |
| 12 | `splits` | Component selection and transfer | Full only | The June summaries retain their reported uncertainty. A separate September view pairs component frequencies with Addis performance for each saved site split. June split curves cannot be reconstructed from the summary. |
| 13 | `outliers` | Filter exclusions | Full only | Start with the original 906 filters, see the 61 exclusions and 845 retained, and inspect residuals and removed IDs. |
| 14 | `closeout` | Six-figure review | Both builds | The guide uses the same order and settings as the saved review, from physical filters through seasonal contrasts to tradeoffs. |
| 15 | `factors` | PMF validation | Full only | Follow the existing factor colors and numbering from profiles to contributions and the organic mass test on 158 held-out filters. |
| 16 | `wavelength` | Local hour and wavelengths | Both builds | Switch between both wavelength pairs, UV/IR and Blue/IR. The guide links to hourly coverage, and each pair reports its usable hours. |
| 17 | `pooled` | Overall and seasonal fits | Both builds | Choose a measurement pair. Overall and seasonal panels share axes and include counts. On a narrow screen the panels stack. |
| 18 | `trace` | Single-filter baseline | Both builds | Inspect the raw spectrum, the spline removed and the signed residual on the same filter and wavenumber grid. |
| 19 | `poster` | The poster argument | Both builds | Follow the reference population, cross-validation and Addis predictions. Guided figures carry the question and finding. Longer explanations remain in How to read. |

## Maintaining the guide

- The [core questions](../gallery/app/src/lib/experiments.ts) and section registries use the existing tab and chart IDs. Add a private question to the section that owns it. [ExperimentBrowser](../gallery/app/src/components/ExperimentBrowser.tsx) opens the existing charts and applies only the specified URL settings. The closeout list comes from [closeoutFigures](../gallery/app/src/lib/closeoutReview.ts).
- [ComparisonMatrix](../gallery/app/src/components/ComparisonMatrix.tsx) uses HeatMatrix for the seasonal scores, model frequencies and sampling tables. Crossplot and SpectrumPlot share the test season. BarRows, ScatterPlot and IntervalStrip render the split and retention summaries. Keep numerical comparisons in [stats](../gallery/app/src/lib/stats.ts).
- The season matrix compares saved calibrations on existing Addis filters. It does not retrain on a season. The fixed September analog report, August finalist frequencies and currently selected baseline have different populations. The component chart uses saved site splits from the follow-up export.
- [Date matching](../gallery/app/src/sections/instruments/quality/dateMatches.ts) uses finite daily IR values within one local calendar day, with exact dates taking precedence. The quality page uses the longer Jacros series for Addis. The [September audit](notes/matched-sample-audit-2026-09-10.md) precedes registry exclusions and uses different coverage. Its aggregate counts must stay separate from a current query.
- Individual analog dropout histories, verified active collection periods and the original June split arrays cannot be recovered from the displayed summaries. The November baseline lab exports remain optional. The gallery makes no synthetic observations to fill these gaps.

Run `npm run index:charts`, `npm run typecheck` and `npm run test:source` in `gallery/app`. Run `npm run test:data:public` with the gallery data staged. Use [the browser tests](../gallery/app/tests/experiment-guide.spec.ts) on both builds. Check that row labels remain visible when panning, the selection survives a metric switch, and the page itself does not scroll sideways.
