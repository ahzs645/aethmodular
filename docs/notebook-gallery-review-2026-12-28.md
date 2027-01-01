# What the notebooks still add to the gallery, and what overlaps in it — 28 December 2026

Source commit `dfc41d4`, live data release `data-82ffbdfe728f`. All 244 notebooks in this repository were read against the
gallery, and every gallery page was opened and compared with its neighbours. One row per notebook, with its question, finding,
place in the gallery and what is missing, is in [notebook-gallery-review-2026-12-28.csv](notebook-gallery-review-2026-12-28.csv).
No notebook was run again. The CSV is the reviewers' reading; the numbers used below were recomputed or checked in the source.
This replaces the gap list of the [3 November review](notes/notebook-gallery-review-2026-11-03.md).

## Result

| Status | Notebooks |
|---|---|
| Covered by a gallery chart or page | 192 |
| Partly covered | 27 |
| Missing | 5 |
| Not for the gallery (launchers, setup, synthetic data) | 20 |

Little is missing. The gallery's larger problem was text that later work had overtaken. Only one chart is an exact duplicate.

## Done in this change

**Added**

- `pmf-tracers` (PMF sources → Addis archive): each PMF factor against the species measured on the same filters. "Sea Salt Mixed"
  follows silicon (Spearman 0.63) and iron (0.66), not sodium (0.16). The published names are kept.
- `xd-public-carbon` (Protocol review → Adama TOR study): SPARTAN's public EC is our FTIR EC (R² 0.9999, ratio 1.000, 537 filters) and
  its public BC is our Fabs ÷ 10 (R² 0.9998, 491 filters), so neither is an independent reference.
- `siterank` now also appears on Ranking, where the search already sent readers.

**Corrected**

| Where | It said | Now |
|---|---|---|
| Diurnal channel health (Addis) | Green fails; only IR is trustworthy | Green's loading correction is missing: K is 0 on 65 % of the 515 days and about 0.0001 on the rest, against 0.009 to 0.011 for the other channels. Its uncorrected BC1 is in line with them |
| `hips-york` | An intercept that survives the blank lines is in the aerosol | It only rules out the blank line; lines are labelled per calibration line, not per lot |
| `sc-findings`, `sc-tests` | Delhi run lengths show a loading effect as strong as IMPROVE's | Consistent with one; they do not measure it |
| Which ceiling, and one per site? | Recommends 1.90 to 2.18 | A note above the evidence gives the 3 December position: 2.26, range 1.9 to 2.6 |
| `wp-claims` | HIPS reads low on dark filters | On dark ambient filters; flame soot is straight to τ 2.56 |
| `c1110-season`, `c1110-pathways` | Lot 248 reads low; three rows open | Low only in December to February, so not a lot effect; the 9 December results are noted |
| `mac-chemspec` | Public EC is Fabs ÷ 10 | Public EC is FTIR EC; public BC is Fabs ÷ 10 |
| `ethiopia-band-profile` | Addis is OH-dominated with almost no aromatics | A sloping line with no aerosol gives the same pattern (OH 78 %, aromatic 0.6 %) |
| `june-checks`, `ml-targets-skill`, `ml-protocols-seasons` | Titles stronger than their own or later results | Reworded to what the tables show |

**Interface**

- Data quality → Flow, Smoothing and Dual spot open on an instrument that has the minute record, not on empty cards.
- Data availability opens on a product whose cadence exists. Study overlap says that it covers the study export only.
- A link to a page the build leaves out now says so. It used to open Correlation without a word.
- "Current VIBES" links open the page that holds the comparisons. The Investigations timeline is in date order.
- The two PMF transfer charts and the two AERONET "column / surface" charts have titles that tell them apart.

## Left for a decision

1. **Merge the exact duplicate.** `diurnal-ec-bc880` is the Addis panel of `aeth-filters-agreement` (196 filters, R² 0.884,
   0.659x − 0.016). Removing it needs a redirect for saved links, which the gallery has no mechanism for yet.
2. **Remove or fold away** Census, Prior comparison, Radar and Parallel coordinates; move Flow into Data availability.
3. **Fold near-duplicates into one chart with a switch:** box and bar (`distribution`, `barplot`); month, clock and heatmap (`monthly`,
   `seasonal-clock`, `monthly-heatmap`); scatter and `hexbin`; the four coverage strips; the flow-ratio charts.
4. **Headings are cut at the dash,** so many charts read "Lollipop", "Barplot" or "Heatmap" instead of what they show.
5. **One site-fit rule.** The corrected intercept for Dhaka and Abu Dhabi changes sign between pages, because the pages use different
   filter sets and Deming λ. Reviewers' finding, not recomputed.
6. **`Polluted Marine`** counts as marine in the Filters panel and as fossil fuel on the PMF-weather and Aethalometer Sources pages.

## Worth adding next

| Result | Notebook | Where |
|---|---|---|
| A close spectral match does not mean a close EC (about a third of nearest neighbours within 25 %) | `ftir_52` | Spectral similarity |
| FTIR predicts carbon amounts but not the EC share of carbon | `ftir_42` | Calibration |
| Aromatisation index gives two temperatures for one value | `char_01` | Machine learning → charcoal (private) |
| Low-flow and flagged samples do not explain the July to October ceiling | `improve_lowflow_fire_ceiling_20261204` | one sentence, HIPS paper page |

Do not add as findings: the sulfate-dependent ceiling (`hips_bend_sulfate_addis_20261206`; it weakens once month means are removed),
the withdrawn composition thirds, or the Warren ratio.

## Notebook errors found (notebooks not changed)

These are the reviewers' findings and were not checked again.

- `friday_summary_consolidated`: 276 of 378 filters without PMF data are labelled biomass.
- `archive/data_analysis_figures_pkl`: the FTIR data plotted are synthetic.
- `spartan_ec 02`: "biomass EC" is a placeholder (EC × 1.18). `spartan_ec 04`: the text contradicts its medians.
- `Multi_Site_Analysis_Fixed`: the summary table is mislabelled.
- `catch_up/04`: "0 matched" comes from a date bug.
