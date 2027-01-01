# Open cleanup items

The current action list: what is still open and who decides it, one short entry
each. The full text of every item as of 14 Dec 2026, with its dated updates, is
in [notes/open-items-2026-12-14.md](notes/open-items-2026-12-14.md); each entry
below links to its part of it ("Full text"). Add a new item here in the same
short form and put the evidence in a dated note under [notes/](notes/).

Historical investigations, measurements, and resolved or rejected proposals are
in [`cleanup-history.md`](cleanup-history.md); the plotting census and
measurement details in [`plot-taxonomy.md`](plot-taxonomy.md). Research
questions (as opposed to code decisions) are in
[`research-questions-2026-10.md`](research-questions-2026-10.md); sampled
volumes and the mass-per-filter view in [`mass-per-filter.md`](mass-per-filter.md).

## Decisions needed

Sorted by who decides each one in [decision-backlog-2026-12-03.md](notes/decision-backlog-2026-12-03.md)
(us, Ann and Satoshi, or someone outside), with the Drive-dependent steps in
[colab-runsheet-2026-12-03.md](notes/colab-runsheet-2026-12-03.md) and the drafts to send in
[outreach-drafts-2026-12-03.md](notes/outreach-drafts-2026-12-03.md). An item stays here until the change is made.

### Decide the training set and k of the IMPROVE EC calibration together (16 Nov 2026)

For Ann and Satoshi: (1) whether IMPROVE filter 2008808, which fails raw QC, is left out of new calibrations
(recommended; refreezing the k 4 model changes network EC); (2) the training range and k, as one choice; (3) how EC is
quoted meanwhile, with a per-site spread. Since 19 Nov, against linearised HIPS, judge on intercept and R², and read
the slope with the MAC. Still open: whether the Calibration tab's grid is rerun against linearised HIPS, and what
replaces its slope box. Accounts: [vibes-settings-2026-11-16.md](notes/vibes-settings-2026-11-16.md),
[calibration-linearised-2026-11-19.md](notes/calibration-linearised-2026-11-19.md). [Full text](notes/open-items-2026-12-14.md#decide-the-training-set-and-k-of-the-improve-ec-calibration-together-16-nov-2026)

### Redo or label the results still on the PMF's GF amplitudes (23 Dec 2026)

The gallery, `etad_factors` and the calibration explorer now take PMF source shares as the paper does: `K_F` over the
filter's `K_F` total, a share of organic matter. Before, they used the normalized `GF` spectral amplitudes, which name
another dominant source on 40 of the 102 filters. Three things still rest on the amplitudes.

1. **The 1617 cm⁻¹ band test.** `ftir_38` correlated band strength with the normalized GF factors (charcoal partial r
   0.00, q 0.98). The page and its finding now say so. Rerunning `neutral_band_and_pmf()` in
   `research/ftir_ec_phase3/scripts/theory_test_suite.py` on the `K_F` shares needs the evaluation spectra (Drive).
2. **The notebooks** that split regressions or thresholds by dominant source on `GF`. They are left as executed; the
   gallery offers their rule as an option next to the default.
3. **`deliverables/`** copies are frozen and keep the old rule.

### Questions that wait for someone else (23 Dec 2026)

| Who | Question | Why it matters |
|---|---|---|
| Naveed Anwar | Which 12 field blanks, which FPEAK, and was robust mode on in the published Addis PMF? | The three settings decide the split between wood and charcoal. Many combinations come close, so refitting cannot tell which was used ([results](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md), [what every set gives](pmf-study-2026-12-24.md#the-closest-fit-does-not-identify-the-settings)) |
| Naveed Anwar | Was the Addis paper resubmitted? | Decides how it is cited |
| FTIR team | What was done to instrument 151 between 24 October and 24 November 2025? Can about ten earlier filters be measured again? | Would settle [the FTIR EC step](ftir-ec-step-2026-12-23.md) |
| Ann, FTIR team | Can 10 to 15 SPARTAN filters get thermal EC? | The only direct test of FTIR EC at Addis |
| SPARTAN | Is the public FTIR EC detection limit divided by the volume twice? It is 0.06 µg/m³; the laboratory file has 0.41 µg/m³, or 3 µg per filter | 0.41 over a 7 m³ sample is 0.06, so it looks like a unit slip. Do not quote the public value until answered |
| Ann | Is 3.53 cm² agreed as the deposit area in the HIPS paper? | Used throughout, cited to the SPARTAN procedures |

### Refitting every set of 12 field blanks for the published PMF (done, 24 Dec 2026)

All 50,388 sets are refitted under all three losses, and every close candidate is checked on all channels. The answer is
that refitting cannot name the settings: wood runs from 5 to 42 % of organic matter and charcoal from 24 to 48 % over the
sets, while their sum stays between 53 and 66 % (5th to 95th percentile, wide Huber, no rotation). See the
[study record](pmf-study-2026-12-24.md). Only the authors can settle it (first row above).

### Decide four season-calendar questions the climate check raised (11 Nov 2026)

Frozen results name their calendar, so a change is a new version: (1) December at Delhi, Jaipur and Kanpur; (2)
Kaohsiung's quarters; (3) Bujumbura, weak under both calendars; (4) whether the ERA5 score becomes the standard check
for any new or changed calendar. Also proposed: a season failing its HIPS check is treated as shape only. Account:
[hips-seasons-2026-11-11.md](notes/hips-seasons-2026-11-11.md). [Full text](notes/open-items-2026-12-14.md#decide-four-season-calendar-questions-the-climate-check-raised-11-nov-2026)

### Decide how HIPS is handled across the network, and ask about the Addis sampled volume (11 Nov 2026)

For Ann and the committee: (1) carry the HIPS optical depth beside every HIPS value; (2) use HIPS as a yardstick for
FTIR EC only on filters that lose a fifth or less, linearised; (3) whether to ask SPARTAN for a lower sampled volume at
Addis, Ilorin and Bandung; (4) whether linearised HIPS is shown for every filter, and how; (5) whether
`aeth hips screen` ([hips-loading-protocol.md](hips-loading-protocol.md)) becomes the standard step, with its 20 % and
30 % thresholds. Our position since 3 Dec: operate at τ∞ 2.26, sensitivity 1.9 to 2.6; the level waits for the paired
experiment or the Addis TOR filters ([hips-ceiling-position-2026-12-03.md](notes/hips-ceiling-position-2026-12-03.md)).
Open for Ann since 4 Dec: whether a correction above τ 0.45 uses each filter's whole factor or only the excess past the
cut. Latest status: [hips-status-2026-11-24.md](notes/hips-status-2026-11-24.md),
[hips-paper-outline-2026-12-04.md](notes/hips-paper-outline-2026-12-04.md). [Full text](notes/open-items-2026-12-14.md#decide-how-hips-is-handled-across-the-network-and-ask-about-the-addis-sampled-volume-11-nov-2026)

### Decide what the Addis offset finding changes (10 Nov 2026)

For Ann and the committee: whether HIPS's loading bend (linearising moves the published Addis fit from
2.31x − 6.17 to 0.55x + 0.01) becomes the paper's headline; whether the 28 Oct season, cohort and MAC results are
re-read against linearised HIPS before the draft; and whether Fabs / 10 stays the Addis yardstick anywhere in the
gallery. Ask the Davis HIPS operators what changed between 2005–2014 and 2015–2025. Account:
[addis-reference-closure-2026-11-10.md](notes/addis-reference-closure-2026-11-10.md). [Full text](notes/open-items-2026-12-14.md#decide-what-the-addis-offset-finding-changes-10-nov-2026)

### Decide whether the converged VIBES run becomes the default (10 Nov 2026)

For Ann and Satoshi: make `network_baselines_v2_20261103` the default and cut a data release; describe it in the
methods as the same objective solved to convergence; tell the VIBES authors about the early stops. Season composition
and fingerprint grouping still need rerunning on v2 first. Accounts:
[vibes-newton-adoption-tests-2026-11-03.md](notes/vibes-newton-adoption-tests-2026-11-03.md),
[vibes-rank-and-wasm-2026-11-10.md](notes/vibes-rank-and-wasm-2026-11-10.md),
[vibes-settings-2026-11-16.md](notes/vibes-settings-2026-11-16.md). [Full text](notes/open-items-2026-12-14.md#decide-whether-the-converged-vibes-run-becomes-the-default-10-nov-2026)

### Check three flat network scans that carry the normal QC code (10 Nov 2026)

Confirm what QC codes 0, 1, 2 and 6 mean, then decide whether flat scans (ETAD-0037-5, PRFJ-0073-1, KRSE-0136-8 carry
code 1) are dropped before any network EC is read. Separately, ask whether the cartridges behind 98 blank-looking
sample scans were sampled. List: `flat_scans` in [vibes-rank-check-2026-11-10.json](vibes-rank-check-2026-11-10.json). [Full text](notes/open-items-2026-12-14.md#check-three-flat-network-scans-that-carry-the-normal-qc-code-10-nov-2026)

### Confirm the pass rule for the Addis city TOR filters

Settle the proposed rule before anyone reads a filter against FTIR (none have arrived): the primary baseline, the
0.8–1.25 band, the gates, the minimum filter count and the fail-high branch. Steps and simulation: gallery Experimental
→ Continuum and the baseline (`#xc-proposal`). [Full text](notes/open-items-2026-12-14.md#confirm-the-pass-rule-for-the-addis-city-tor-filters)

### Choose the canonical IMPROVE deposit area

A domain owner chooses 3.5 or 3.53 cm² for `IMPROVE_DEPOSIT_AREA_CM2` (a 0.86 % offset between them) and whether
affected outputs are regenerated. See [the constants audit](cleanup-history.md#other-fixes). [Full text](notes/open-items-2026-12-14.md#choose-the-canonical-improve-deposit-area)

### Establish the provenance of `EC_ftir` — substantially resolved

Resolved: `ChemSpec_EC_PM2.5` is `EC_ftir` rounded, so the crossplots are calibration diagnostics, not independent
validation, and neither ChemSpec column can serve as an EC reference. Still open: whether these filters were in the
calibration training set, which needs whoever produced `Four_Sites_FTIR_data.v2.csv`. See
[the provenance investigation](plot-taxonomy.md#findings). [Full text](notes/open-items-2026-12-14.md#establish-the-provenance-of-ec_ftir--substantially-resolved)

### Confirm the semantics of the HIPS uncertainties (they exist)

`HIPS_Uncertainty` and `HIPS_MDL` are parameter rows, populated at all four sites. Ask SPARTAN what they represent
before using them as `sigma_x`/`sigma_y`, then rerun the Deming sweep at λ\* ≈ 2.96 and port the York estimator into
`calculate_regression_stats` and the explorer. [Full text](notes/open-items-2026-12-14.md#confirm-the-semantics-of-the-hips-uncertainties-they-exist)

### Confirm CODC's station identity before using its calendar

Someone with the SPARTAN Site Details Sheet confirms CODC's code, coordinates (Bogotá, though named Palmira) and
dates, then keeps only the right calendar. No CODC filters are in the current export. See
[site-seasonality-network.md](site-seasonality-network.md#sites-with-two-calendars). [Full text](notes/open-items-2026-12-14.md#confirm-codcs-station-identity-before-using-its-calendar)

### Decide whether season-specific Addis calibrations move to `belg_feb`

Decide which calendar the AAAR poster and paper quote for season-specific results (moving February changes Figure 9's
Belg slope from 0.32 to 0.67), and say so in Methods. See
[site-seasonality.md](site-seasonality.md#addis-february-sensitivity-28-oct-2026). [Full text](notes/open-items-2026-12-14.md#decide-whether-season-specific-addis-calibrations-move-to-belg_feb)

### Exclude ETAD-0158 (documented large hole) from the gallery

Decide whether the gallery's export excludes it, as the Python PMF already does; it shifts Addis numbers slightly
everywhere. [Full text](notes/open-items-2026-12-14.md#exclude-etad-0158-documented-large-hole-from-the-gallery)

### Send ETAD-0037 for laboratory review

Its spectrum is almost flat yet the lab reports 2.87 µg/m³ OM. Keep it until the lab says whether the spectrum or the
reference is wrong, then exclude it with that reason. [Full text](notes/open-items-2026-12-14.md#send-etad-0037-for-laboratory-review)

### Drop ETAD-0139's flat scan, and decide how repeat scans count

(1) Drop SampleAnalysisId 1626 from the ETAD spectra (a failed acquisition) and regenerate the saved tables; (2) decide
whether a filter scanned more than once counts once. Both are upstream of the gallery. [Full text](notes/open-items-2026-12-14.md#drop-etad-0139s-flat-scan-and-decide-how-repeat-scans-count)

### Run the merged PMF workflow on the private data before using its results (8 Nov 2026)

No PMF output counts as a qualified source result until three gates close: native EPA on the private data (closed for
ETAD on 3 Dec, ETBI open), ESAT on signed data, and scientific review. Compared with the published factors on
23 December 2026, the native run agrees on charcoal plus wood but not on the split between them
(`published_checks/11_epa_native_run.py`). Details: [PMF history](pmf-history.md#release-gates), and
[channel counts](pmf-workflow.md#channel-counts) for why the November record has 1,771 channels. [Full text](notes/open-items-2026-12-14.md#run-the-merged-pmf-workflow-on-the-private-data-before-using-its-results-8-nov-2026)

## Unfinished migrations

### Migrate stored-output notebooks to the canonical site palette

Seven stored-output notebooks still carry a rival palette; change each when it is next re-run. [Full text](notes/open-items-2026-12-14.md#migrate-stored-output-notebooks-to-the-canonical-site-palette)

### Finish the remaining helper-migration families

Inline copies remain of `calculate_regression_stats`, the season helpers and `find_repo_root`. Migrate one family at
a time and confirm outputs are unchanged. See
[library-usage.md](library-usage.md#scripts--what-to-import-instead-of-redefining). [Full text](notes/open-items-2026-12-14.md#finish-the-remaining-helper-migration-families)

### Export ftir_36's per-filter di-PLS predictions, for its bootstrap intervals at any MAC

Have `ftir_36_domain_invariant_pls` write `locked_target_predictions.csv` so the gallery can bootstrap its di-PLS RMSE
change at any MAC, not only MAC 10. [Full text](notes/open-items-2026-12-14.md#export-ftir_36s-per-filter-di-pls-predictions-for-its-bootstrap-intervals-at-any-mac)

### Join the last per-filter exports to Filters → excluded

Three exports cannot yet follow the exclusion setting: the IMPROVE baseline pages, `BaselineResearchDiagnostics`,
and `export_improve_envelope` (re-export with `filters.json`'s exclusions). [Full text](notes/open-items-2026-12-14.md#join-the-last-per-filter-exports-to-filters--excluded)

### Bring the later Addis and the Bishoftu filters into the gallery's filter rows

Re-export the filter table from the newer SPARTAN release, with a Bishoftu calendar, so the 58 later ETAD and all ETBI
filters join HIPS, FTIR and PM2.5. [Full text](notes/open-items-2026-12-14.md#bring-the-later-addis-and-the-bishoftu-filters-into-the-gallerys-filter-rows)

### Reconcile the gallery's PM2.5 with the PMF package's on eight 2023 filters

Find which release each side read for ETAD-0094 to ETAD-0104, and keep one. [Full text](notes/open-items-2026-12-14.md#reconcile-the-gallerys-pm25-with-the-pmf-packages-on-eight-2023-filters)

### Fix the Python PMF's negative inputs before naming sources

About 16 % of input cells are negative; an uncertainty budget and a review of the signed baseline residuals come
before more factors or any named-source result. [Full text](notes/open-items-2026-12-14.md#fix-the-python-pmfs-negative-inputs-before-naming-sources)

### Smaller gallery gaps from the exclusion audit (30 Oct 2026)

Out-of-range excluded marks are not drawn; the Python PMF page joins measurements only with Addis in view; the
Research and Machine learning sections are private. [Full text](notes/open-items-2026-12-14.md#smaller-gallery-gaps-from-the-exclusion-audit-30-oct-2026)

### Publish a new data release from a machine that can upload release assets

Run `gallery/share/publish_pages.py` from the Mac after the next export; then the committed
`experimental/vibes_background.*` exception can be dropped. [Full text](notes/open-items-2026-12-14.md#publish-a-new-data-release-from-a-machine-that-can-upload-release-assets)

**Waiting since 23 December 2026:** the live gallery still shows the old BCc names and the PMF shares from `GF`. Its data release
(`data-b87b4dd3ef67`) holds the old `pmf.json`, and that copy wins over the one committed here. The new pages read a field the old
file lacks, so the code cannot be deployed without new data. From `main`, on a machine that can upload:

```bash
git checkout main && git pull && python3 gallery/share/publish_pages.py
```

The current code was built with that release plus the new `pmf.json`: the data tests pass and the changed pages open without errors.

## Decided recently

### Include restores only the export's exclusions (decided, 30 Oct 2026)

Filters → excluded: Include brings back the export's exclusions, not hand exclusions. Revisit only if readers expect
Include to mean "everything". [Full text](notes/open-items-2026-12-14.md#include-restores-only-the-exports-exclusions-decided-30-oct-2026)

### Strict gallery deploy gate is on (decided, 8 Nov 2026)

Every publish verifies the data release and must pass typecheck, `test:source` and `test:data:public`; check
`npm run test:data:public` before publishing. Edit the workflow in `gallery/share/pages-deploy.yml`. [Full text](notes/open-items-2026-12-14.md#strict-gallery-deploy-gate-is-on-decided-8-nov-2026)

## Explicitly declined—not open

### Do not merge `src/analysis/quality` and `src/data/qc`

Investigated and **declined, not deferred**: little overlap, no active consumer of either. Revisit only if active
consumers or a materially different API goal emerge. See
[the measured final verdict](cleanup-history.md#structural-cleanup-2026-07-28).
