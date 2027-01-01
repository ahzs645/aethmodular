# Gallery data pipeline

How the gallery's newer data is rebuilt: AERONET, the **Instruments → Aethalometer** pages,
the **Research diagnostics** pages, the Data availability AERONET view and the MAIA catalogue.
It also covers how private sections are kept out of the public gallery.

One script runs it, in order and checking inputs first: `gallery/data/rebuild.py`, run as
`aeth gallery …`. This page explains it. The step table below is generated from the script,
and `tests/test_gallery_rebuild.py` fails if the two drift apart.

Older exporters (meetings, baselines, similarity, calibration) keep their own instructions in
[gallery/README.md](../gallery/README.md).

## The short version

```bash
uv sync --python 3.13 && (cd gallery/app && npm ci)    # environments
uv run aeth doctor                                      # data paths resolve?
uv run aeth gallery plan                                # every step, and what it is missing
uv run aeth gallery rebuild                             # run every step whose inputs are present
uv run aeth gallery check --profile source              # code checks; does not validate a data snapshot
uv run aeth gallery check --profile public              # code and public-snapshot reconciliation
uv run aeth gallery check                               # full research check, including private evidence
git status gallery/app/public/data                      # review what changed, then commit
```

- `rebuild --fetch` also runs the network steps: the AERONET pulls and the MAIA catalogue.
- `--only STEP…`, `--from STEP` and `--skip STEP…` narrow a run. `--dry-run` shows what would run.
- An export whose inputs are missing is **skipped**, and its committed output is left alone.
  A missing check prerequisite is **unavailable** and makes verification fail. A step after a
  failed one is skipped, including transitive dependents. No test failure is exempted.
- Every run writes `research/ftir_hips_chem/output/tables/gallery_rebuild/last_run.json`
  (gitignored): what ran, how long it took, which data roots resolved, and the commit.

### Verification profiles

| Profile | Required checks | Meaning of a pass |
|---|---|---|
| `source` | Chart index, TypeScript, data-independent Node tests, Python behavior/synthetic-input tests, compiled public visibility | The selected source checks passed. Scientific data and the packed archive were not evaluated. |
| `public` | Source checks, public-data Node reconciliation, public archive visibility/availability | The selected public snapshot passed its declared checks. Private research evidence remains outside scope. |
| `research` (default) | All public checks, private/exported research reconciliation and saved instrument-bin checks | Every currently declared release check ran successfully with its inputs. This is not independent validation of Addis EC accuracy. |

`rebuild --checks` includes all check steps. For code-only work, use the explicit source profile;
do not report it as a full release check. Public publication uses `--profile public` because
private Research and ML exports are intentionally omitted from that archive.

The Node input inventory is [scripts/test-inputs.json](../gallery/app/scripts/test-inputs.json).
It classifies every direct data-reader test, names its required repository-relative inputs,
and records why it belongs in public or research verification. Other test files run in the
source suite. Files containing both synthetic cases and export reconciliation remain in their
declared data suite, so those synthetic cases are not claimed as source-profile coverage.
A new direct data reader must be added to the inventory; it cannot silently enter source checks.

From `gallery/app`, use `npm run test:inputs` to list ready and unavailable test files,
`npm run test:source`, `npm run test:data:public`, or `npm run test:data:research` to run one
suite. `npm test` runs all suites. The runner executes available tests and lists each unavailable
test with its missing inputs. Missing inputs, assertion failures, skipped assertions and TODOs
all produce a nonzero exit. Restore the intended frozen inputs to satisfy a data check;
do not fabricate empty files, change expected scientific values, or suppress a test.

Each Node run writes `research/ftir_hips_chem/output/tables/gallery_rebuild/node-<suite>.json`.
The receipt includes test-file and declared input hashes, process exit status, actual test
counts, unavailable tests, and omitted scopes. Inputs that change during the check fail it.
Keep these receipts with the source commit and the archive SHA-256 for the release under review.
They complement the browser link/export checks; neither source tests nor deployment success
substitutes for those journeys or for a recoverability check.

## 1. Inputs and where they live

| Input | Where | Needed by |
|---|---|---|
| Filter windows (local start/end per filter) | `gallery/app/public/data/weather/filters.json` (committed; made by `weather`) | every per-filter export |
| MA350 daily aggregates | `research/ftir_hips_chem/processed_sites/*.pkl` (committed) | `aethalometer`, `aeth-filters`, `aeth-quality`, `aeth-sources` |
| AERONET cache | `research/ftir_hips_chem/output/tables/aeronet_spartan/` (gitignored, about 1 GB; made by `aeronet-fetch`) | `aeronet`, `aeth-diurnal` |
| "Davis Data" Drive folder | Google Drive, or a local mirror (below) | minute/hourly MA350, IMPROVE exports, FTIR spectra and tables |
| ERA5 hourly cache, public ChemSpec files | `research/ftir_hips_chem/output/tables/weather_era5/`, `data/spartan/raw/` (local only) | `weather` |

### The Drive, or a mirror of it

On a Mac signed in to the research Drive, the resolvers in
`research/ftir_hips_chem/scripts/data_paths.py` find the folder on their own. Anywhere else (a
cloud container, CI), mirror it:

```bash
# .env (gitignored): the folder id from the share link. Never commit the link.
DAVIS_DRIVE_FOLDER_ID=<id>
uv run aeth drive mirror --dest /path/to/davis_data --link-root /path/to/drive_root
```

The mirror script prints the `.env` lines to add:

```bash
AETHMODULAR_MAIA_DATA_ROOT=/path/to/davis_data
AETHMODULAR_FTIR_SPECTRA_DIR=/path/to/davis_data/FTIR
AETHMODULAR_FTIR_LOCAL_DB=/path/to/davis_data/FTIR/local_db
AETHMODULAR_DRIVE_ROOT=/path/to/drive_root
```

`AETHMODULAR_DRIVE_ROOT` is needed because `pls_transfer.FTIRTransferPaths` reads only that
variable, and expects `University/Research/Grad/Data/Davis Data` beneath it. `--link-root`
creates that path as a symlink.

What the mirror takes:

- **All working files, about 17 GB.** It leaves out the `_archive/` zips, the mirrored Shiny app,
  the `*uncleaned*` duplicate pickles and the PNGs. Flags take those too.
- **Resumable.** It stops taking new files below `--min-free-gb`.
- **A manifest.** It writes `MIRROR_MANIFEST.json` in the mirror.
- **Data only.** The mirror holds the lab's `.py`, `.R` and `.ps1` files. Read them; never run
  them from inside the mirror.

The Drive files the exporters read, relative to the root:

- **`Aethalometry Data/Raw/`**: `Jacros_MA350_1-min_2022-2024_Cleaned.csv` (Addis) and
  `Pasadena_MA350_1-min_2023-2024_Cleaned.csv`. These are raw 1-minute MA350 files.
- **`Aethalometry Data/Kyan Data/MAIA data/`**: `{Beijing,Delhi,JPL,Central}_cleaned_corrected_small_hourly.csv`,
  hourly means. "Central" is an unidentified Addis instrument and is not used.
- **`Improve/`**: `IMPROVE_chem-mass-fabs_2026-04-22.xlsx` and `IMPROVE_laser-optics-635nm_2026-04-22.xlsx`.
  See the data-use condition in section 5.
- **`FTIR/local_db/`**: the offline IMPROVE mirror, with `improve_local.sqlite` and `tables/results_*.csv`.
- **`DAVIS/ETAD FTIR/`** and **`DAVIS/SPARTAN FTIR pulls/`**: spectra and metadata.
- **`Spartan/SPARTAN_HIPS_Batch1-51.v2.csv`** and **`DAVIS/SPARTAN HIPS pulls/`**: HIPS batches and raw optics.

## 2. The steps

<!-- STEPS:BEGIN (generated by `uv run aeth gallery markdown`; do not edit by hand) -->
| # | step | group | what it makes | writes | needs | runs after |
|---|---|---|---|---|---|---|
| 1 | `aeronet-fetch` | fetch | AERONET Level 1.5 for every SPARTAN site's best station: raw downloads by year, every retrieval parsed (resumable; add --refresh to re-download reprocessed years)<br>`research/ftir_hips_chem/workflows/fetch_aeronet_spartan.py` | `research/ftir_hips_chem/output/tables/aeronet_spartan/ (gitignored, ~1 GB)` | gallery/app/public/data/weather/filters.json | — |
| 2 | `aeronet-fetch-l20` | fetch | AERONET Level 2.0 for the same stations<br>`research/ftir_hips_chem/workflows/fetch_aeronet_spartan.py --level 20` | `aeronet_spartan/*_lev20.parquet` | gallery/app/public/data/weather/filters.json | aeronet-fetch |
| 3 | `climate-normals` | fetch | ERA5 monthly normals of temperature and precipitation for 1991-2020 at every SPARTAN site, to score the season calendars against (sends only site coordinates to the Open-Meteo archive; the committed file is kept otherwise)<br>`research/ftir_hips_chem/workflows/fetch_climate_normals_era5.py` | `gallery/app/public/data/weather/normals_1991_2020.json` | gallery/app/public/data/spartan_map.json | — |
| 4 | `spartan-pull` | fetch | SPARTAN's public files (spartan-cloud S3), reconciled with the local copy: rows SPARTAN drops are kept, a file with no rows is not installed, rows starting after the file's update are set aside (--as-published takes the bucket as served; sync_log.csv lists what was kept, set aside or flagged)<br>`scripts/pipelines/spartan_pull_and_summarize.py` | `data/spartan/raw/ (gitignored); research/spartan/inventory/ incl. sync_log.csv` | — | — |
| 5 | `maia-catalog` | fetch | MAIA portal and NASA CMR: target areas, layers, monitors, granule coverage<br>`scripts/pipelines/maia_catalog.py catalog` | `research/maia/inventory/` | — | — |
| 6 | `focus-filters` | export | Focus-site physical filters and summaries, retaining central exclusion flags and reasons<br>`gallery/data/export_data.py` | `gallery/app/public/data/{filters,meta,correlation,composition,census,pmf}.json` | research/ftir_hips_chem/Filter Data/unified_filter_dataset.pkl | — |
| 7 | `spartan-reference` | export | Public/lab SPARTAN chemistry and functional groups, retaining central exclusion flags<br>`gallery/data/export_spartan_reference.py` | `gallery/app/public/data/spartan_reference.json` | data/spartan/raw/FilterBased/ChemSpecPM25<br>Drive: Spartan/SPARTAN_HIPS_Batch1-51.v2.csv<br>Drive: EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/SPARTAN_FTIR data batch 2 and 3 resubmitted with MDLs.csv<br>Drive: EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/SPARTAN_FTIR data_batch 4_ Nov2022 to March2024 V2.xlsx<br>Drive: EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/spartan5_OCEC_V_F_OM.csv | spartan-pull |
| 8 | `spartan-network` | export | Lazy network filter/native-spectrum assets, including central exclusions on native-only filters<br>`gallery/data/export_spartan_network.py` | `gallery/app/public/data/spartan_network/` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/spartan_map.json<br>$AETHMODULAR_SPARTAN_FTIR_BUNDLE/manifest.json<br>$AETHMODULAR_SPARTAN_HIPS_BUNDLE/manifest.json | focus-filters, spartan-reference |
| 9 | `spartan-scans` | export | One file of raw PM2.5 and field-blank scans per site, copied from the per-filter files, for the PMF views<br>`gallery/data/export_spartan_scans.py` | `gallery/app/public/data/spartan_network/scans/ and the scans entry of its index.json` | gallery/app/public/data/spartan_network/index.json | spartan-network |
| 10 | `exclusion-flags` | export | Refresh central exclusion flags in existing filter/reference/network snapshots, preserving measurements and source flags<br>`gallery/data/export_spartan_network.py --refresh-exclusions` | `gallery/app/public/data/{filters,spartan_reference}.json and spartan_network/ filter shards` | gallery/app/public/data/filters.json<br>gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/spartan_network/index.json | focus-filters |
| 11 | `weather` | export | ERA5 (and the Addis station) over each filter's sampling window; the filter windows every later step uses (its ERA5 cache and the public ChemSpec files are local only; the committed weather/ is kept otherwise)<br>`gallery/data/export_weather.py` | `gallery/app/public/data/weather/` | research/ftir_hips_chem/output/tables/weather_era5/spartan_hourly.parquet<br>data/spartan/raw/FilterBased/ChemSpecPM25 | spartan-pull |
| 12 | `spartan-composition` | export | SPARTAN's PM2.5 mass reconstruction per filter, for the composition donut map (the public ReconstrPM25 and ChemSpecPM25 files are local only (`uv run aeth spartan pull`); the committed json is kept otherwise)<br>`gallery/data/export_spartan_composition.py` | `gallery/app/public/data/spartan_composition.json` | data/spartan/raw/FilterBased/ReconstrPM25<br>data/spartan/raw/FilterBased/ChemSpecPM25 | spartan-pull |
| 13 | `aeronet` | export | AERONET means over each filter's window (both levels whose parquet exists), daily series, stations<br>`gallery/data/export_aeronet.py` | `gallery/app/public/data/aeronet/ and aeronet/lev20/` | research/ftir_hips_chem/output/tables/aeronet_spartan/inv_points_lev15.parquet<br>gallery/app/public/data/weather/filters.json | weather, aeronet-fetch, aeronet-fetch-l20 |
| 14 | `aeronet-sites` | export | Per-site and per-season medians (AOD, AAOD, AAE, SSA, PM2.5/AOD, scale height) and MAIA targets, for the Map<br>`gallery/data/export_aeronet_sites.py` | `gallery/app/public/data/aeronet/sites_summary.json` | gallery/app/public/data/aeronet/filters.json | aeronet |
| 15 | `aethalometer` | export | MA350 daily bins per site and each filter's overlap-weighted values (the Instruments section's base data)<br>`gallery/data/export_aethalometer.py` | `gallery/app/public/data/aethalometer/{index,sites}.json, filters/, daily/` | research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl<br>gallery/app/public/data/weather/filters.json | weather |
| 16 | `aeth-filters` | export | Smoothed BCc and ATN per filter for the Against the filters page<br>`gallery/data/export_aeth_filters.py` | `aethalometer/filters_extra/` | research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl | aethalometer |
| 17 | `aeth-quality` | export | Daily QC series (flow, ATN, dual spot, smoothing) for the Data quality page<br>`gallery/data/export_aeth_quality.py` | `aethalometer/quality/` | research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl | aethalometer |
| 18 | `aeth-quality-minute` | export | Minute-level flow QC, rolling medians, tape advances, clean mask, and the flow_qc notebook's hourly flow ratio, fractions and checks (Jacros, Pasadena)<br>`gallery/data/export_aeth_quality_minute.py` | `aethalometer/quality/minute/` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv | aeth-quality |
| 19 | `aeth-loading-k` | export | Kyan's manual MA350 loading compensation on a grid of k: filter-window BC, BC-ATN correlation, tape-advance step, diurnal (Jacros, Pasadena) (reads the raw minute CSVs (~3 min each once Drive has them); the Aethalometer page 'Loading compensation k')<br>`gallery/data/export_aeth_loading_k.py` | `gallery/app/public/data/experimental/aeth_loading_k.json` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv | — |
| 20 | `spartan-curve` | export | SPARTAN's own HIPS curve: Delhi run-length test, Addis against the aethalometer, MAC at each ceiling, paired-experiment power (reads committed exports only; ~10 s)<br>`gallery/data/export_spartan_curve.py` | `gallery/app/public/data/experimental/spartan_curve.json` | gallery/app/public/data/experimental/aeth_loading_k.json<br>gallery/app/public/data/hips_linearise/linearise.json<br>gallery/app/public/data/spartan_reference.json | — |
| 21 | `aeth-processing` | export | Aligned ONA/CMA/DEMA minute comparison, adaptive windows, lag and daily agreement (--sample explicitly exports the older repository's short Jacros record; never substitutes it for a full run)<br>`gallery/data/export_processing_comparison.py` | `gallery/app/public/data/aethalometer/quality/processing.json` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv | — |
| 22 | `aeth-sources` | export | The instruments' own AAE and source split against the gallery's, for the Sources page (without the Drive's hourly files the hourly part is dropped)<br>`gallery/data/export_aeth_sources.py` | `aethalometer/sources/instrument.json` | research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl | aethalometer |
| 23 | `aeth-overview` | export | Hourly record, high-BC episodes with minute traces, for the Overview page<br>`gallery/data/export_aeth_overview.py` | `aethalometer/overview/` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv<br>Drive: Aethalometry Data/Kyan Data/MAIA data/JPL_cleaned_corrected_small_hourly.csv | aethalometer |
| 24 | `addis-study` | export | Shlipak 2026 study context: saved Jacros IR BC, full-calendar coverage, named seasons and declared festival windows (saved hourly observations plus attributed source-material summaries and an analytical loading illustration; does not recreate raw QC or infer missing Central/source fractions)<br>`gallery/data/export_addis_study.py` | `aethalometer/addis-study.json` | gallery/app/public/data/aethalometer/overview/hourly/ETAD.json<br>gallery/app/public/data/aethalometer/overview/index.json<br>research/ftir_hips_chem/workflows/profiles/shlipak_2026.json<br>research/ftir_hips_chem/workflows/profiles/ec_bc_jpl_review.json | aeth-overview |
| 25 | `aeth-diurnal` | export | Hour-of-day cycles (surface and column), the brown-carbon test, AERONET's daylight window<br>`gallery/data/export_aeth_diurnal.py` | `aethalometer/diurnal/` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv<br>Drive: Aethalometry Data/Kyan Data/MAIA data/JPL_cleaned_corrected_small_hourly.csv<br>research/ftir_hips_chem/output/tables/aeronet_spartan/inv_points_lev15.parquet | aethalometer, aeronet |
| 26 | `improve-site-quantiles` | export | IMPROVE per-site quantiles of fields and per-filter ratios for the Ranking tab's network rank (IMPROVE data-use condition applies)<br>`gallery/data/export_improve_site_quantiles.py` | `improve_site_quantiles.json` | Drive: Improve/IMPROVE_chem-mass-fabs_2026-04-22.xlsx | — |
| 27 | `research-hips-optics` | export | HIPS raw optics and mass per area per filter (HIPS operating envelope)<br>`gallery/data/export_research_hips_optics.py` | `research/hips_optics/` | — | — |
| 28 | `research-addis-met` | export | The Addis station's day on each sample date (PMF sources and weather)<br>`gallery/data/export_research_addis_met.py` | `research/addis_met/` | — | — |
| 29 | `research-spartan-improve` | export | SPARTAN vs IMPROVE from the notebooks' tracked tables<br>`gallery/data/export_research_spartan_improve.py` | `research/spartan_improve/` | — | — |
| 30 | `research-improve-envelope` | export | The IMPROVE network in loading space (IMPROVE data-use condition applies)<br>`gallery/data/export_research_improve_envelope.py` | `research/improve_envelope/` | Drive: Improve/IMPROVE_chem-mass-fabs_2026-04-22.xlsx | — |
| 31 | `research-improve-origin` | export | IMPROVE HIPS at EC = 0, curvature, blank domain (ftir_26, ftir_37)<br>`gallery/data/export_research_improve_origin.py` | `research/improve_origin/` | Drive: FTIR/local_db/tables/results_tor.csv | — |
| 32 | `hips-linearise` | export | Linearising HIPS at Addis: per-filter optical depths and the 10 Nov closure summary, and each SPARTAN site's reading from the 11 Nov screen for the linearised view (committed inputs only)<br>`gallery/data/export_hips_linearise.py` | `hips_linearise/, src/lib/hipsSites.json` | docs/addis-reference-closure-2026-11-10.json<br>docs/hips-network-2026-11-11.json | — |
| 33 | `hips-linearise-groups` | research | IMPROVE sample members of the saved HIPS bend groups (local research data)<br>`gallery/data/export_hips_linearise.py --improve-groups` | `research/hips_linearise_groups/` | docs/addis-reference-closure-2026-11-10.json<br>FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv | — |
| 34 | `hips-improve-density` | export | Every IMPROVE filter on the HIPS bend, ungrouped: count grids (EC loading against optical depth, EC against Fabs) and the saturating curve fitted to single filters with site-resampled intervals (local TOR and HIPS tables; the committed json is kept otherwise)<br>`gallery/data/export_hips_improve_density.py` | `hips_linearise/improve_density.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv | — |
| 35 | `hips-improve-groupings` | export | How the IMPROVE ceiling depends on the grouping: fine-binned loading and optical-depth histograms to regroup and refit in the browser, and the ceiling under 70 groupings with site-resampled intervals (local TOR and HIPS tables, ~6 min; the committed json is kept otherwise)<br>`gallery/data/export_hips_improve_groupings.py` | `hips_linearise/improve_groupings.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv | — |
| 36 | `hips-ceiling-checks` | export | Whether the IMPROVE HIPS ceiling is defensible: other instruments for the grouping, one ceiling within sites, single-filter fits with errors in both axes (errors from the Phoenix collocated samplers), other curve shapes, and what each does to the Addis fit (local TOR and HIPS tables and the cleaned IMPROVE FED cache, ~10 min)<br>`gallery/data/export_hips_ceiling_checks.py` | `hips_linearise/ceiling_checks.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv<br>research/ftir_hips_chem/output/improve_high_fabs_comparison/improve_valid_cleaned.csv<br>gallery/app/public/data/hips_linearise/linearise.json | — |
| 37 | `hips-warren` | export | Warren White's patterned-deposit model beside the IMPROVE curve: fits to the IMPROVE medians, the bend split between a screen and the rest, the ceiling in his trusted samples (local TOR and HIPS tables, ~2 min). Also writes the private, gitignored research/hips_drain_disc/pairs.json<br>`gallery/data/export_hips_warren.py` | `hips_linearise/warren.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv<br>research/ftir_hips_chem/output/improve_high_fabs_comparison/improve_valid_cleaned.csv | — |
| 38 | `hips-periods` | export | How the IMPROVE groups behind the ceiling are made by period and season: the groups, every group in every year, the bend in five-year windows, the same under other groupings (local TOR and HIPS tables, ~12 min)<br>`gallery/data/export_hips_improve_periods.py` | `hips_linearise/improve_periods.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv | — |
| 39 | `hips-csn` | export | White et al. (2025)'s test rerun: IMPROVE against CSN Fabs at the four collocated cities, and the curve and White's model fitted to it (local HIPS and TOR tables; downloads about 90 MB of public EPA AQS files when missing, ~6 min)<br>`gallery/data/export_hips_csn.py --aqs data/external/aqs_daily_spec` | `hips_linearise/csn.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv | — |
| 40 | `hips-ceiling-evidence` | export | Which data set defines the HIPS ceiling: every tau_inf estimate by basis (IMPROVE, CSN, SPARTAN's own) with the Addis and Delhi fits each implies, HIPS against the aethalometers per site, and per-site ceilings against FTIR EC (committed exports and the 9am pickles; ~70 s; the HIPS loading effect page 'Which ceiling, and one per site?')<br>`gallery/data/export_hips_ceiling_evidence.py` | `gallery/app/public/data/experimental/hips_ceiling_evidence.json` | research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl<br>gallery/app/public/data/experimental/aeth_loading_k.json<br>gallery/app/public/data/experimental/spartan_curve.json<br>gallery/app/public/data/hips_linearise/improve_periods.json<br>gallery/app/public/data/hips_linearise/csn.json | aeth-loading-k, spartan-curve, hips-periods, hips-csn |
| 41 | `hips-alpha-tau` | export | White's screen contrast alpha beside our ceiling tau_inf (mapping, both families on IMPROVE and CSN, Addis and Delhi consequences) and IMPROVE's filters past tau 0.45 and 1.016 by month, site type and a HIPS-free smoke flag (local TOR and HIPS tables (--cache <improve_all.parquet> skips the read; ~20 s with it); the HIPS loading effect page 'Warren's alpha and our ceiling')<br>`gallery/data/export_hips_alpha_tau.py` | `gallery/app/public/data/experimental/hips_alpha_tau.json` | FTIR local database: tables/results_tor.csv<br>FTIR local database: tables/results_hips.csv<br>gallery/app/public/data/hips_linearise/improve_periods.json<br>gallery/app/public/data/hips_linearise/csn.json<br>gallery/app/public/data/experimental/spartan_curve.json | spartan-curve, hips-periods, hips-csn |
| 42 | `spartan-filter-checks` | export | The Delhi placebo (FTIR EC per PM2.5 against run length: mass offset, FTIR, or composition) and whether Addis and Delhi filters above the 1:1 line are more than measurement error and real spread (field blanks and lots need SPARTAN spartan_Filters.csv (--hips-bundle or AETHMODULAR_SPARTAN_HIPS_BUNDLE); ~25 s)<br>`gallery/data/export_spartan_filter_checks.py` | `gallery/app/public/data/experimental/spartan_filter_checks.json` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/hips_linearise/ceiling_checks.json | spartan-curve |
| 43 | `research-spectral` | export | The spectral and calibration diagnostics (1617 band, MAC choice, applicability, network map, …) (recomputes spartan_ec 08 where $AETHMODULAR_DRIVE_ROOT holds University/Research/Grad/Data/Davis Data)<br>`gallery/data/export_research_spectral.py` | `research/spectral/` | — | — |
| 44 | `research-holdout-fabs` | export | Fabs of ftir_36/39's 40 locked holdout filters, rebuilt from the raw HIPS and checked against ftir_36's fits, so the Applicability page follows the MAC<br>`gallery/data/export_holdout_fabs.py` | `research/spectral/holdout_fabs.json` | Drive: DAVIS/SPARTAN HIPS pulls/spartan_hips_raw_all.csv<br>Drive: Spartan/SPARTAN_HIPS_Batch1-51.v2.csv<br>Drive: DAVIS/ETAD FTIR/ETAD_metadata.csv<br>Drive: DAVIS/SPARTAN FTIR pulls/INDH/INDH_filters.csv | research-spectral |
| 45 | `research-filter-only` | export | Filter-only release: per-filter HIPS/FTIR EC pairs and its frozen transfer tables (refit in the browser)<br>`gallery/data/export_research_filter_only.py` | `research/filter_only/` | deliverables/filter_only_scientific_release_2026-09-11/data/diagnostic/analysis_points.parquet<br>deliverables/filter_only_scientific_release_2026-09-11/data/stability/performance_summary.parquet<br>deliverables/filter_only_scientific_release_2026-09-11/data/proportionality/proportionality_summary.parquet | — |
| 46 | `research-charcoal` | export | Charcoal similarity per Addis filter: per-filter scores and the notebooks' tables (char_02/03/05–09, char_12 §6) (reads research/ftir_etad_char/output/tables/char02…char12 and network/ when present, else the executed notebooks)<br>`gallery/data/export_research_charcoal.py` | `research/charcoal/` | — | — |
| 47 | `research-lot-spectra` | export | char_12 §4 PTFE lot comparison for any site: per-filter raw, 2nd-derivative and AIRSpec spectra (int16), lot, date, escape score and band means (AETHMODULAR_FTIR_SPECTRA_DIR must point at Davis Data/FTIR)<br>`gallery/data/export_research_lot_spectra.py` | `research/lot_spectra/` | Drive: DAVIS/ETAD FTIR/ETAD_FTIR_spectra.csv<br>Drive: DAVIS/ETAD FTIR/etad_spectra_lotmap.csv<br>Drive: DAVIS/SPARTAN FTIR pulls/CHTS/CHTS_filters.csv<br>Drive: Spartan/SPARTAN_HIPS_Batch1-51.v2.csv<br>Drive: FTIR/runs/2026-06-24/ftir-spectra-2026-06-24.csv | — |
| 48 | `pilot-filters` | export | The Ethiopia pilot filters (5 Adama quartz/PTFE pairs, 26 Bishoftu) as per-filter records for the filter drawer: TOR and its fractions, the frozen rank-70 FTIR EC, the Addis reference under the same model, and both corrected spectra (after research/ftir_hips_chem/workflows/migrate_vibes_external_rank70.py)<br>`gallery/data/export_pilot_filters.py` | `gallery/app/public/data/pilot_filters.json, pilot_spectra.json` | research/ftir_hips_chem/output/tables/vibes_fullrange/gallery_rank70_20261002/external/manifest.json<br>research/ftir_hips_chem/output/tables/adama_bishoftu_frozen_pilot/external_corrected.npz<br>research/spartan_ec_2026_06_16/tables/adama_char_soot_classification.csv<br>research/ftir_ec_calibration_2026_06_25/tables/adama_tor_vs_ftir.csv | — |
| 49 | `analog-ladder` | export | Seasonal analog calibrations at every cohort size 20–1000 under each selection rule, for the meeting page's analog picker (after research/ftir_hips_chem/workflows/run_analog_ladder_20261103.py (~25 min on 12 cores))<br>`gallery/data/export_analog_ladder.py` | `gallery/app/public/data/meeting-r70/analog_ladder/` | research/ftir_hips_chem/output/tables/analog_ladder_20261103/rank70_inputs.json | — |
| 50 | `research-python-pmf` | export | Python PMF (Oct 2026): the independent Python PMF package's saved five-factor fits, rank screen, bootstrap profile bands, held-out total-OM predictions and QC inventory (its CSV/JSON/NPZ read as data; its code is never run) (AETHMODULAR_PYTHON_PMF_DIR must point at the extracted python_pmf folder (the Drive's Addis_PMF_01/02/03 zips))<br>`gallery/data/export_python_pmf.py` | `research/python_pmf/` | $AETHMODULAR_PYTHON_PMF_DIR/results/five_factor | — |
| 51 | `optical-checks` | export | HIPS held-month prediction, site chemistry, historical PMF tracers and volume replay (reads experimental/hips_ceiling_evidence.json where it was built, else the same paired loadings from this page's committed file)<br>`gallery/data/export_meeting_20261211_checks.py` | `meetings/optical-checks-20261211.json` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/spartan_map.json<br>gallery/app/public/data/weather/filters/ETAD.json<br>gallery/app/public/data/weather/index.json<br>gallery/app/public/data/hips_linearise/linearise.json<br>gallery/app/public/data/pmf.json<br>docs/addis-reference-closure-2026-11-10.json | focus-filters, spartan-reference, exclusion-flags, weather, hips-linearise, hips-ceiling-evidence |
| 52 | `seasonal-carbon` | export | Addis seasonal FTIR fractions, historical PMF and weather, HIPS and calibration sensitivity<br>`gallery/data/export_meeting_20261211_carbon.py` | `meetings/seasonal-carbon-20261211.json` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/spartan_map.json<br>gallery/app/public/data/weather/filters/ETAD.json<br>gallery/app/public/data/weather/index.json<br>gallery/app/public/data/hips_linearise/linearise.json<br>gallery/app/public/data/pmf.json<br>docs/addis-reference-closure-2026-11-10.json<br>gallery/app/public/data/meetings/vibes-settings-20261116.json | focus-filters, spartan-reference, exclusion-flags, weather, hips-linearise |
| 53 | `research-seasonal-carbon` | export | Compare Addis carbon with the saved robust Python PMF amplitudes on matching filters<br>`gallery/data/export_meeting_20261211_carbon.py --spectral` | `research/python_pmf/seasonal_carbon.json` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/spartan_map.json<br>gallery/app/public/data/weather/filters/ETAD.json<br>gallery/app/public/data/weather/index.json<br>gallery/app/public/data/hips_linearise/linearise.json<br>gallery/app/public/data/pmf.json<br>docs/addis-reference-closure-2026-11-10.json<br>gallery/app/public/data/research/python_pmf/python_pmf.json | seasonal-carbon, research-python-pmf |
| 54 | `baseline-review` | research | Existing-data physical-filter, baseline and chronological optical-disagreement diagnostics<br>`research/ftir_hips_chem/workflows/run_portable_baseline_review.py` | `research/ftir_hips_chem/output/tables/baseline_review_20261102/` | gallery/app/public/data/spartan_reference.json<br>gallery/app/public/data/research/lot_spectra/raw.bin | — |
| 55 | `baseline-seasonal-ml` | research | Whole-spectrum season classification and optical-disagreement prediction with temporal holdouts and grouped spectral-interval checks (Uses completed native-control arrays; one physical filter per row. Requires no new sampling or source-calibration data.)<br>`research/ftir_hips_chem/workflows/run_seasonal_spectral_ml.py` | `research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/` | research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv<br>research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/native_method_arrays.npz<br>research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/boundary_sensitivity.csv<br>gallery/app/public/data/research/addis_met/filters.json | baseline-review |
| 56 | `baseline-seasonal-ml-by-season` | research | Within-season spectral-region permutation checks on the complete Addis held-out cycle, using the same pooled training models<br>`research/ftir_hips_chem/workflows/run_seasonal_spectral_ml_by_season.py` | `research/ftir_hips_chem/output/tables/seasonal_spectral_ml_by_season_20261103/` | research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json | baseline-seasonal-ml |
| 57 | `baseline-seasonal-ml-figures` | research | Shared-style figures and matched-ID scan-QC summaries from the saved seasonal-ML results<br>`research/ftir_hips_chem/workflows/plot_seasonal_spectral_ml.py` | `research/ftir_hips_chem/output/figures/seasonal_spectral_ml_20261103/` | research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json | baseline-seasonal-ml |
| 58 | `baseline-spline-transitions` | research | Matched raw/corrected RF sensitivity to masking channels near documented AIRSpec spline transitions<br>`research/ftir_hips_chem/workflows/run_spline_transition_sensitivity.py` | `research/ftir_hips_chem/output/tables/spline_transition_sensitivity_20261103/` | research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json | baseline-seasonal-ml |
| 59 | `baseline-seasonal-pmf` | research | Descriptive within-season triangulation with existing global PMF factor amplitudes; no prediction or new factor fit<br>`research/ftir_hips_chem/workflows/run_seasonal_pmf_triangulation.py` | `research/ftir_hips_chem/output/tables/seasonal_pmf_triangulation_20261103/` | research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv<br>gallery/app/public/data/research/python_pmf/python_pmf.json<br>research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/native_method_arrays.npz | baseline-review |
| 60 | `baseline-seasonal-ml-checks` | research | Lot and FTIR-EC controls for the seasonal ML: lot-held-fixed season tests, an EC-only line on every disagreement fold, and region tests on what that line misses (Needs SPARTAN spartan_Filters.csv (--lots, or AETHMODULAR_SPARTAN_HIPS_BUNDLE) for lots the native lot map lacks.)<br>`research/ftir_hips_chem/workflows/run_seasonal_ml_checks.py` | `research/ftir_hips_chem/output/tables/seasonal_ml_checks_20261103/` | research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json | baseline-seasonal-ml |
| 61 | `research-baseline-lab` | export | Graph-focused baseline investigation: linked filters, signed spectra, existing-data controls and calibration comparisons (Native signed spectra use AETHMODULAR_ETAD_NATIVE_DIR; executed native-control, source-calibration and seasonal-ML tables are optional and labelled.)<br>`gallery/data/export_baseline_lab.py` | `research/baseline_lab/` | research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv | baseline-review |
| 62 | `ml-ftir13-spectra` | research | ftir_13's two Addis calibrations refitted on raw and VIBES spectra, for the Protocols crossplot (reads the full500 bundle, the completed VIBES run and ftir_13's AIRSpec caches; stops unless it reproduces ftir_11 and ftir_13)<br>`research/ftir_hips_chem/workflows/run_ftir13_spectra_20261104.py` | `research/ftir_hips_chem/output/tables/ftir13_spectra_20261104/` | — | — |
| 63 | `ml` | export | The Machine learning section: the notebooks' model-fitting results, as they ran (static)<br>`gallery/data/export_ml.py` | `ml/` | — | research-spectral, ml-ftir13-spectra |
| 64 | `season-composition` | export | Addis FTIR EC by season against the TOR yardstick: season or composition (reads run_season_composition_20261103.py's tables; does not refit)<br>`gallery/data/export_season_composition.py` | `gallery/app/public/data/experimental/season_composition.json` | research/ftir_hips_chem/output/tables/season_composition_20261103/receipt.json | — |
| 65 | `continuum-baseline` | export | Why FTIR EC under-reads at Addis: the BC continuum, the PTFE-anchored background and the aethalometer checks (reads the 2-3 Nov transfer-diagnosis tables; does not refit)<br>`gallery/data/export_continuum_baseline.py` | `gallery/app/public/data/experimental/continuum_baseline.json` | research/ftir_hips_chem/output/tables/transfer_diagnosis_20261102/fit_receipt.json | — |
| 66 | `continuum-closeout-review` | export | Corrected common-filter source scores on the frozen November display export, preserving historical target values and dates (review artifact only; validates the frozen base hash and score/ledger receipt; does not refit or update the live data directory)<br>`gallery/data/export_continuum_baseline.py --saved-export research/ftir_hips_chem/output/tables/closeout_20261107/frozen_public/continuum_baseline.json --saved-sha256 90b8e16bfcb002db7e6bc7553d190c94f462753182fcb80d5bacc1c65a2111c9 --source-scores research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2 --output gallery/review/closeout_20261107/continuum_baseline.json` | `gallery/review/closeout_20261107/continuum_baseline.json` | research/ftir_hips_chem/output/tables/closeout_20261107/frozen_public/continuum_baseline.json<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard_filters.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard_receipt.json | — |
| 67 | `closeout-figure-ledger` | research | Bind the six review figures to their distinct physical-filter populations, references, calendars and verified source-score receipt (one versioned audit; no fitting and no overwrite of an existing receipt; use the script's --output for a subsequent audit)<br>`research/ftir_hips_chem/workflows/audit_closeout_figures_20261107.py --source-scores research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2` | `research/ftir_hips_chem/output/tables/closeout_20261107/figure_audit/` | research/ftir_hips_chem/output/tables/closeout_20261107/frozen_public/continuum_baseline.json<br>research/ftir_hips_chem/output/tables/closeout_20261107/frozen_public/filters.json<br>research/ftir_hips_chem/output/tables/closeout_20261107/decision_bundle/MANIFEST.json<br>research/ftir_hips_chem/output/tables/closeout_20261107/decision_bundle/improve_meta.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/decision_bundle/addis_meta.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/decision_bundle/network_meta.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/decision_bundle/wn_full.npy<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard_filters.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/baseline_scoreboard_receipt.json<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/epo_resolution_control.csv<br>research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2/epo_resolution_control_filters.csv | — |
| 68 | `vibes-newton` | export | VIBES solved to convergence: the v2 run against 19 Oct, the L-BFGS-B port, band areas and the Addis early-stop checks (reads the saved run tables; does not refit)<br>`gallery/data/export_vibes_newton.py` | `gallery/app/public/data/experimental/vibes_newton.json` | research/ftir_hips_chem/output/tables/network_baselines_v2_20261103/MANIFEST.json<br>research/ftir_hips_chem/output/tables/vibes_newton_20261103/addis_premature_checks.csv | — |
| 69 | `vibes-background` | export | The 87-blank rank-70 VIBES background at full precision for the browser solver (also writes the mean and components to vibes_background.bin)<br>`gallery/data/export_vibes_background.py` | `gallery/app/public/data/experimental/vibes_background.json` | research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_bundle/background_model.npz | — |
| 70 | `vibes-comparison` | export | SPARTAN scan library and exact archived pyvibes inputs for comparison at fixed and refitted noise scales (also writes float32 blocks under experimental/vibes_comparison/ and completes missing PM2.5 Newton predictions on the same 87-blank model for EC ranking)<br>`gallery/data/export_vibes_comparison.py` | `gallery/app/public/data/experimental/vibes_comparison.json` | gallery/app/public/data/spartan_network/index.json<br>research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_bundle/cases.csv<br>research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_bundle/background_model.npz<br>research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_bundle/X_model_grid.npy<br>research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_baselines_model_grid.npy<br>research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_fit_diagnostics.csv<br>research/ftir_hips_chem/output/tables/network_baselines_20261203/vibes_bundle/cases.csv<br>research/ftir_hips_chem/output/tables/network_baselines_20261203/vibes_bundle/background_model.npz<br>research/ftir_hips_chem/output/tables/network_baselines_20261203/vibes_bundle/X_model_grid.npy<br>research/ftir_hips_chem/output/tables/network_baselines_20261203/vibes_baselines_model_grid.npy<br>research/ftir_hips_chem/output/tables/network_baselines_20261203/vibes_fit_diagnostics.csv<br>research/ftir_hips_chem/output/tables/network_baselines_v2_20261103/vibes_fit_diagnostics.csv<br>research/ftir_hips_chem/output/tables/vibes_fullrange/interpretation_20261002/benchmark/pls_full_pool_uncapped_full.npz | spartan-network, vibes-background |
| 71 | `vibes-validation` | export | Independent VIBES blank/continuum controls, checked physical-filter identities, recovery curves and measured runtime (reads the bounded local check; does not refit a calibration or launch a cloud runtime)<br>`gallery/data/export_vibes_validation.py` | `gallery/app/public/data/baseline_validation.json` | research/ftir_hips_chem/output/tables/vibes_continuum_check/RUN.json | — |
| 72 | `availability` | export | Sites → Data availability, including the AERONET photometer view<br>`gallery/data/export_availability.py` | `gallery/app/public/data/availability.json` | gallery/app/public/data/aeronet/stations.json | aeronet, aeronet-sites |
| 73 | `diurnal-coverage` | research | 24 h vs AERONET-hours Red BCc ratio (AERONET_SPARTAN_2026-08-22.md, corrected 2026-10-27)<br>`research/ftir_ec_phase3/scripts/ma350_diurnal_coverage.py` | `research/ftir_ec_phase3/output/tables/aeronet/diurnal_coverage_correction.csv` | Drive: Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv | — |
| 74 | `chart-index` | check | Regenerate the ⌘K chart index<br>`npm run index:charts` | `gallery/app/src/chartIndex.json` | gallery/app/node_modules | — |
| 75 | `typecheck` | check | Typecheck the gallery<br>`npx tsc -b` | `-` | gallery/app/node_modules | chart-index |
| 76 | `node-tests` | check | Data-independent Node behavior and contract checks (all failures, skips and TODOs are fatal; data readers are declared in scripts/test-inputs.json)<br>`npm run test:source` | `gallery_rebuild/node-source.json` | gallery/app/node_modules | chart-index |
| 77 | `node-data-public` | check | Scientific reconciliation on publishable gallery exports (minimum profile: public; missing declared inputs are unavailable, never passed)<br>`npm run test:data:public` | `gallery_rebuild/node-data-public.json` | gallery/app/node_modules | chart-index |
| 78 | `node-data-research` | check | Scientific reconciliation requiring research exports or saved analysis tables (minimum profile: research; retains the legacy baseline, VIBES and similarity checks)<br>`npm run test:data:research` | `gallery_rebuild/node-data-research.json` | gallery/app/node_modules | chart-index |
| 79 | `python-tests` | check | The pipeline's source and synthetic-data pytest checks<br>`-m pytest -q tests/test_gallery_rebuild.py tests/test_gallery_sections.py tests/test_aeronet_gallery.py tests/test_aeronet_sites_export.py tests/test_availability_aeronet.py tests/test_aeth_quality_export.py tests/test_aeth_quality_minute.py tests/test_aeth_sources_export.py tests/test_aeth_diurnal_export.py tests/test_aeth_overview_export.py tests/test_gallery_research_hips_met.py tests/test_gallery_research_spectral.py tests/test_maia_catalog.py tests/test_gallery_publication.py tests/test_gallery_continuum_publication.py tests/test_paper_comparison.py tests/test_addis_study_export.py tests/test_source_apportionment_model.py tests/test_aethalometer_model_clipping.py tests/test_site_corrections.py tests/test_spartan_update_check.py tests/test_candidate_metrics.py tests/test_epo_validation.py tests/test_vibes_continuum_regeneration.py tests/test_closeout_workflow_inputs.py tests/test_continuum_source_refresh.py tests/test_closeout_source_acceptance.py tests/test_source_qc.py tests/test_source_scores_control.py tests/test_closeout_figure_audit.py --deselect tests/test_aeth_quality_export.py::test_bins_line_up_with_the_daily_export --deselect tests/test_gallery_research_spectral.py::test_raw_site_similarity_from_the_drive` | `-` | — | — |
| 80 | `python-data-tests` | check | Reconcile exported sampling bins with the saved daily instrument records (minimum profile: research; all five recorded instrument inputs are required)<br>`-m pytest -q tests/test_aeth_quality_export.py::test_bins_line_up_with_the_daily_export` | `-` | research/ftir_hips_chem/processed_sites/df_Beijing_9am_resampled.pkl<br>research/ftir_hips_chem/processed_sites/df_Delhi_9am_resampled.pkl<br>research/ftir_hips_chem/processed_sites/df_JPL_9am_resampled.pkl<br>research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl<br>research/ftir_hips_chem/processed_sites/df_Jacros_9am_resampled.pkl | — |
| 81 | `python-drive-tests` | check | Rebuild ftir_52's raw site similarity from the Davis Data spectra (minimum profile: research; reads Google Drive, minutes when its files are not cached)<br>`-m pytest -q tests/test_gallery_research_spectral.py::test_raw_site_similarity_from_the_drive` | `-` | Drive: DAVIS/ETAD FTIR/ETAD_metadata.csv<br>Drive: DAVIS/SPARTAN FTIR pulls/INDH/INDH_filters.csv | — |
| 82 | `public-build` | check | Compile public visibility and check the publication archive (source profile checks compiled visibility only; public/research also check packed data)<br>`gallery/data/rebuild.py check-public` | `-` | gallery/app/node_modules | typecheck |
<!-- STEPS:END -->

## 3. What the data folders hold, and the public flag

`gallery/app/src/sections/sections.json` marks each **section** public, unlisted or private.
Instruments is public (listed since 18 Nov 2026; unlisted 27 Oct to 18 Nov) and Research is private:

| Section | Tab | Data folder | Size (27 Oct 2026) |
|---|---|---|---|
| `instruments` (public) | Aethalometer (Overview, Against the filters, Sources, Data quality, Diurnal) | `public/data/aethalometer/` | 9.4 MB (2.7 MB gzipped) |
| `research` (private) | Research diagnostics (18 pages) | `public/data/research/` | 0.5 MB (0.1 MB gzipped) |

AERONET (`public/data/aeronet/`, 5.9 MB) is public.

A build with `VITE_PUBLIC_BUILD=1` swaps each private section's module for
`src/sections/omitted.ts` (see `vite.config.ts`), so none of its code is compiled. These builds
set it:

- the GitHub Pages deploy (`gallery/share/pages-deploy.yml`)
- `gallery/share/build_share.py`
- `publish_pages.py --branch`

The publish scripts also leave the section's data folders out of the archive
(`gallery/share/sections.py`), and `build_share.py` refuses a private tab. A local
`npm run dev` or `npm run build` includes everything.

`"public": "unlisted"` makes a section link-only. A public build compiles the section and
publishes its data, but the header menu and the search leave its tabs out. They open from a link
(`#tab=aethalometer`, `&aep=<page>` for a sub-page), and the menu shows the section's group while
one is open. Its per-filter fields (the aethalometer's BCc and AAE columns) join the other tabs'
field pickers only in a full build. Unlisted is not private: the data is in the public release.

`aeth gallery check-public` proves it on the current tree. It builds with the flag, checks that
none of a private section's data paths are in the bundle (and that every published section's, listed
or unlisted, are),
and checks that the publish packer's archive carries none of a private section's files. To publish
a section, set `"public": true` or `"unlisted"` and run the check.

`aeth gallery sizes` prints data per folder, with and without the private sections. On
27 Oct 2026 in a fresh clone that was 41.2 MB in all and 31.4 MB public. The private sections
add about 0.45 MB of JavaScript. On a machine with the gitignored exports (SPARTAN network,
similarity, baselines, IMPROVE samples), the total is about 126 MB more.

## 4. Publishing checklist

1. Restore the intended frozen data and run `uv run aeth gallery rebuild` only for exports
   being deliberately regenerated. Run `uv run aeth gallery check --profile public` for the
   public site, and `uv run aeth gallery check` for a full research release. Any unavailable
   required input or failed test blocks its declared release scope; there is no blanket legacy
   exception. Preserve the check receipts and archive hash together.
2. Review `git diff --stat gallery/app/public/data`. A step that changed nothing should show no
   diff: the exporters are deterministic apart from `generated` timestamps.
3. Commit and push the gallery source (`publish_pages.py` refuses uncommitted `gallery/app` changes).
4. `python3 gallery/share/publish_pages.py --dry-run`, then without `--dry-run`.

## 5. Rules that keep the numbers right

These were each established by checking the data. Keep them when changing an exporter.

- **One set of filter windows.** Every per-filter value (weather, AERONET, aethalometer) is a mean
  over the filter's own sampling window, taken from `weather/filters.json`. Older intermittent
  filters spread 24 h of sampling over about 8 days, and their window is the elapsed period. The
  notebooks' ±1-day averages are not used.
- **The MA350 daily pickles' bins are labelled at their start.** Beijing, Delhi and JPL bins start
  at 15:00; Addis at 09:00 (`docs/notes/matched-sample-audit-2026-09-10.md`). Read that way,
  r(IR BCc, HIPS Fabs) is 0.86–0.93 at all four sites. Shifted a day it falls to 0.45–0.60.
  Filters take the overlap-weighted mean of the bins, kept where they cover at least 12 h.
- **Jacros is the Addis instrument.** `df_Jacros_9am_resampled.pkl` is the same MA350-0238 as the
  Addis file, and BCc is identical on all 515 shared bins. It is the longer record, not a second
  instrument.
  Every aethalometer page lists Addis once, from the Jacros file (`sections/instruments/lib.ts`). Addis's
  filters are matched to it too (`MATCH_FILES` in `export_aethalometer.py`): 197 filters instead of 173, and five from
  Aug to Sep 2024 (ETAD-0241 to 0245) averaged over 7 or 8 days of their window instead of 2.
- **BCc is loading-corrected at all four sites, by different methods** (checked 9 Dec 2026).
  Addis is Kyan's fixed k, stored in the pickle's `denominator 2` columns (IR 0.01185, Red 0.01045, Blue 0.00906): the
  per-filter values match the minute record recomputed at that k within 0.3 %, against 9 % scatter from the
  instrument's own BCc. Beijing and Delhi follow the live two-spot k. JPL is close to a fixed k of 0.007 through
  2022 and two-spot from 2023; this is inferred from the daily means. Addis's Green has k near 0, so it is
  in effect uncorrected, which is why it reads low.
- **In the raw MA350 CSVs, "Time local" is UTC.** `Timezone offset (mins)` is 0 on every row, and
  the column equals `Time (UTC)`. Always take `Time (UTC)` and convert to the site's zone
  (Africa/Addis_Ababa, America/Los_Angeles). The August diurnal-coverage check got this wrong; see
  the correction in `research/ftir_ec_phase3/AERONET_SPARTAN_2026-08-22.md`.
- **AAE comes from absorption, not BCc.** Absorption is BCc × the MA350 cross-section
  (`research/ftir_hips_chem/scripts/optics.py`). An AAE from BCc is about 1.0 lower, which puts
  Addis at 20 % biomass instead of about 52 %.
- **The pickles' "smoothed" BCc is the cleaning pipeline's 10-minute DEMA per tape spot**
  (`src/data/qc/pkl_cleaning.py`), not the instrument's smoothing.
- **Known bad channels at Addis.** UV is negative on 145 of 515 days, and Green reads about half
  the other channels. The pages flag both.
- **AERONET Level 1.5** is cloud-screened but not final-calibrated. Absorption (AAOD, SSA, AAE) is
  uncertain where AOD 440 < 0.4, so the timeline draws those days hollow. Level 2.0 drops most
  absorption retrievals: Addis has 9 of 169 filters, Pasadena 0 of 213.
- **AERONET retrieves only in daylight and clear sky.** At Addis the inversions fall at 07–10 and
  14–17 local. The 24 h ÷ AERONET-hours ratio is 0.88 at Addis and about 0.98 at Pasadena.
- **IMPROVE data-use condition.** The Overview sheet of the FED exports asks that Anthony Prenni
  (NPS) be notified of any planned journal publication. Results derived from them
  (`research/improve_envelope`, `research/improve_origin`) stay in the private Research section.
- **The MAIA catalogue** (`aeth maia catalog`) is public metadata. Downloading granules needs
  `EARTHDATA_TOKEN`.

## 6. Adding a step or a section

- **A new exporter.**
  1. Write it under `gallery/data/`, with a docstring naming its inputs, outputs and run command.
  2. Add a `Step` to `STEPS` in `gallery/data/rebuild.py`: its key, inputs (`needs`) and the
     steps it must follow (`after`).
  3. Regenerate the table above with `uv run aeth gallery markdown`, and paste it between the
     markers.
  4. `tests/test_gallery_rebuild.py` checks the order, that every script exists, and that this
     page matches.
- **Private data** goes under a private section's data folder. Anything below
  `public/data/<folder>/` is covered by the flag once the folder is listed in `sections.json`.
- **A new private section.**
  1. Add it to `sections.json`.
  2. Add `src/sections/<key>/index.tsx`, exporting a `Section` (`src/sections/types.ts`).
  3. Import it in `App.tsx`'s `SECTIONS`.
  4. Run `aeth gallery check-public`.

## 7. Troubleshooting

- **A cloud container's disk is a fixed allowance.** The Drive mirror is 17 GB and the AERONET
  cache 1 GB. If space runs out, delete scratch copies before data the pipeline reads.
- **Memory.** Read the minute CSVs in chunks, with `usecols`. The 1.5–4 GB pickles in
  `Aethalometry Data/Kyan Data/Dataset/` and `JacrosMA350 60s Data…/` need several times their
  size in RAM, and no step reads them.
- **`timezonefinder`** is not in the lock. Steps that need it run with
  `uv run --with timezonefinder`, which `rebuild.py` does for you.
- **The gallery shows 0 filters in a fresh clone.** The default SPARTAN-network view needs the
  gitignored `spartan_network/` export. Check pages with `&net=focus`.
