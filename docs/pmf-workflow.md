# FTIR PMF workflow

Commands for source apportionment of the FTIR spectra: score a new laboratory batch, rebuild the private gallery
study, prepare data, refit, and run the search over field blanks. The code is in `src/pmf/`.

| Document | Contents |
|---|---|
| This page | Commands, data rules and limits |
| [Gallery guide](pmf-gallery-guide.md) | How to read and use the PMF charts, and the protocols behind them |
| [Study record, 24 December 2026](pmf-study-2026-12-24.md) | What was found, with corrections and open questions |
| [History](pmf-history.md) | Earlier validation runs, recovery of the code, release gates |

Use the repository environment (`uv sync --python 3.13`), or `python -m pip install -r requirements-pmf.txt` in a
separate Python 3.12 or 3.13 environment. `aeth pmf` and `python -m aethmodular_cli.pmf` take the same commands.
Everything below reads or writes laboratory data. Keep bundles, models and results outside the repository.

## The default is the published solution

Unless someone asks for another model, PMF here means the solution in the Addis Ababa FTIR paper (Anwar et al., draft,
and chapter 2 of [Anwar's 2025 dissertation](https://escholarship.org/uc/item/0nm8n2xr)): five factors from 102 Addis
filters of 2023, AIRSpec baseline, 4000–2500 and 2300–1520 cm⁻¹, uncertainty from 12 field blanks. Keep its factors
and names. Do not refit to improve it.

## A new batch

One command goes from the laboratory bundle to contributions, for one site or all of them.

```bash
# Look first: counts per site, nothing written
uv run aeth pmf batch --bundle "$BUNDLE" --model "$MODEL" --dry-run

# Every site, with the comparison to the last batch and a gallery file
uv run aeth pmf batch --bundle "$BUNDLE" --model "$MODEL" --alternative "$ALTERNATIVE" \
  --previous "$LAST_BATCH" --gallery --output "$PRIVATE/batch-2027-01"

# Two sites
uv run aeth pmf batch --bundle "$BUNDLE" --model "$MODEL" --sites ETAD ETBI --output "$PRIVATE/ethiopia-2027-01"
```

- `BUNDLE` holds `SITE/SITE_{filters,ftir_analysis,scans_base64}.csv`, written by
  `scripts/diagnostics/aqrc_snapshot_to_bundles.py`. Without `--bundle` the command reads
  `AETHMODULAR_SPARTAN_FTIR_BUNDLE`. Files are checked against the bundle's manifest when it has one.
- `MODEL` is a folder written by `published-build`. `ALTERNATIVE` is a second model with the same spectra and other
  blank weights. It is optional, but the gallery file needs it.
- `--previous` takes the output folder of an earlier batch.
- `OUTPUT` must be a new folder. Any folder inside a checkout of this repository is refused.

| Output | Contents |
|---|---|
| `summary.md`, `sites.csv` | Per site: scored, within the residual limit, blank, excluded, held, new since the previous batch, dates, lots, instruments |
| `contributions.csv` | One table for all sites: µg/m³ and shares per factor, largest factor, residual, flags |
| `contributions_alternative.csv` | The same under the second weighting |
| `reasons.csv` | Why filters were excluded or held, with counts |
| `fix_list.csv` | Held filters that a metadata correction would release, and what each one lacks |
| `new_or_changed.csv` | With `--previous`: filters that are new, changed or no longer scored |
| `PMF-batch.pmf` | With `--gallery`: the file to open under **Charts → PMF sources** |
| `prep/SITE/`, `scores/SITE/` | Prepared spectra and scores of each site, usable by the other commands |

**Exit codes.** 0: every requested site was processed. 3: some sites or the gallery file failed and the rest is saved;
the summary names them. 2: nothing was scored, or an argument was wrong.

**Status.** Only the home site (`--home-site`, default ETAD) can be `passed`. Every other site stays `review_required`.
The factor names were assigned at Addis Ababa. Elsewhere a name says which Addis spectrum a filter resembles, not which
source it came from.

**Filters whose lot has too few field blanks.** A refit takes its uncertainty from the blanks of the same lot, so
`prepare` holds a filter without enough of them. Scoring with a fixed library needs no such estimate, because the
library brings its own weights. `batch` therefore scores these filters and marks them in `too_few_lot_blanks`.
`--blanks strict` leaves them out. The prepared data and the gallery file always leave them out.

**Missing date or volume.** Nothing is guessed. Send `fix_list.csv` to whoever keeps the filter records, then run the
batch again on the next export.

**Integrity exclusions** come from the repository's registry
(`research/ftir_hips_chem/scripts/outliers.py`). Add new ones there, not in a script. Filters on the gallery's PM10 list that
the laboratory table calls PM2.5 are scored and marked in `listed_pm10`.

On the export of 3 December 2026 all 28 sites under both weightings, with the gallery file, take 11 to 20 s on a laptop
with four workers.

## Rebuild the time windows and the combined study

`batch --gallery` gives a file that shows fixed profiles and can train in the browser. The saved time windows and the
network heatmap come from `study`, which reads a batch folder:

```bash
uv run aeth pmf study --batch "$PRIVATE/batch-2027-01" --model "$MODEL" --alternative "$ALTERNATIVE" \
  --first 2022-10 --last 2027-03 --reuse "$LAST_STUDY" --output "$PRIVATE/study-2027-01"
```

It fits every distinct training set of the 1, 3, 6 and 12 month calendars, scores them with the gallery's own code,
adds the fitted spectra and checks every score again before it writes `PMF-study.pmf`. It needs Node with TypeScript
stripping and the installed gallery dependencies. The study of 24 December 2026 needs 738 fits, about four minutes on a
laptop with four workers. Fits are saved one by one: run the same command again after an interruption. `--reuse` copies the fits whose training spectra have not
changed. `--replay` and `--site-model` carry along the optional replay of the 2023 search and a saved local model.

The replay is separate because it needs the search archive. Build the [Rust library](../research/ftir_hips_chem/pmf_rust/README.md),
then run:

```bash
uv run python research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/15_gallery_replay.py \
  --search "$SEARCH_INPUT" --audit "$SEARCH_AUDIT" --archive gallery/app/public/data/pmf.json \
  --inventory "$ADDIS_PREP/inventory.csv" --output "$PRIVATE/replay.json"
```

It describes the 2023 filters only, so a new batch does not change it.

## Build the published model

This is needed once. A saved model is reused for every batch.

```bash
uv run aeth pmf prepare --config etad.prepare.json --output "$PRIVATE/ETAD-prepared"
uv run aeth pmf published-build --prepared "$PRIVATE/ETAD-prepared" \
  --contributions "research/ftir_hips_chem/Filter Data/ETAD Factor Contributions .csv" \
  --output "$PRIVATE/published-model-v1"
uv run aeth pmf published-score --prepared "$PRIVATE/NEW-prepared" \
  --model "$PRIVATE/published-model-v1" --output "$PRIVATE/NEW-published"
```

- The factor spectra were never archived. `published-build` recovers them from the archived `GF1` to `GF5` and the
  same filters' spectra. They match the spectra printed in the dissertation (cosine 0.994 to 1.000).
- `fits_published_factors` says whether the relative residual is within the 95th percentile of the published filters.
- Shares are of **organic matter** and come from the `K_F` columns, which reproduces the paper's shares. Normalized
  `GF` values do not.
- One 2023 filter is left out of the recovery because its archived scan is flat.
- The paper does not name its 12 blanks, its FPEAK or its exact channels. The blanks used are an assumption recorded in
  `model.json`. `--blanks` replaces them.
- `published-score` returns `review_required` (exit code 3) for any site other than ETAD.

### When the mass coefficients may be used

`K_F` converts a factor's amplitude to organic matter: `K_F = k × GF / volume`, with one constant `k` per factor.

| Case | Rule |
|---|---|
| The published factors, held fixed and in their archived order | Use the archived constants by index. This is what `published-score` and `batch` do |
| Any refit, by any engine or loss | Never copy constants by index. A refit returns its factors in arbitrary order, scale and rotation. Match the shapes first, then calibrate the new amplitudes against organic matter (`match_and_calibrate` in `src/pmf/published.py`) |
| A factor that matches no published shape, or another site | No calibrated mass. The fixed factors still return µg/m³ at another site, but nothing there has checked the numbers |

## Prepare spectra

```bash
uv run aeth pmf prepare --config examples/pmf/etad.prepare.example.json --output "$PRIVATE/ETAD-prepared"
```

Copy the example configuration, and set `AETHMODULAR_PMF_RAW` to the local input folder instead of committing a path.

### Inputs

Three CSV files, with IDs kept as text (`NA` and `0001` survive):

- Filters: `MediaId, SiteId, ExternalFilterId, ExternalFilterType, ExternalLotId, SamplingStartDate, SampleVolume_m3`.
- Analyses: `Id, MediaId, AnalysisQcCode, SampleScanId, BackgroundScanId, InstrumentId, AnalysisDate`.
- Scans: `Id, DataPointFormat, NumberOfDataPoints, FrequencyOfFirstPoint, FrequencyOfLastPoint, YScalingFactor, XUnits, Type, Data`.

Scans are base64 little-endian float32 intensities on a linear wavenumber grid. Unsupported formats or units are held or
rejected, never guessed. A nonpositive intensity invalidates the scan.

### Rules

- One retained analysis per physical filter, QC code `1` by default. Several retained analyses put the filter on hold.
  Superseded scans stay in `analysis_selection.csv` and are not averaged.
- Absorbance is `-log10(sample/background)`. The background may be interpolated only within its measured range.
- X is baseline-corrected absorbance per m³ of air. U is the sample standard deviation of independent field blanks of
  the same group, per m³. The blank-subtracted variant uses `SD × sqrt(1 + 1/n)`. This is a noise proxy, not a full error budget.
- Blanks are grouped by lot, by lot and instrument, or by an explicit batch. A calendar month is not a batch.
- Every filter gets one status: eligible, blank, excluded or held, with a reason. A problem with one filter does not stop the others.
- Membership of the historical cohort is an explicit list. New IDs default to false. PM10 and blanks are never PM2.5 rows.
- No extrapolation, clipping of negative values, offset or uncertainty floor is added silently.

Outputs: `dataset.npz` with a checksummed JSON sidecar, `inventory.csv`, `analysis_selection.csv`, `blank_pools.json`,
`processed_scans.npz` and `preparation.json`.

### Channel counts

Different runs report 1,771 or 1,591 channels for the same two windows. Both are correct, on different grids.

| Channels | Grid | Used in |
|---:|---|---|
| 1,772 | Archived grid whose top point lies outside the measured range | Old inputs only. Do not use |
| 1,771 | The same grid, about 1.29 cm⁻¹ apart, without that point. It came from a grid file that has not been found since | Addis runs of October and November 2026 |
| 1,591 | The instrument's own points, about 1.43 cm⁻¹ apart, over the range all Addis filters share | The published model, native EPA run and everything since December 2026 |
| 1,591 to 1,600 | The same rule at each other site. Scores use the channels in common with the model | Site preparations |
| 1,590 | Points common to all 28 sites | Network heatmap |
| 398 | Every fourth of the 1,591 | Screening in the blank search |
| 1,656 | The paper's own selection, never recovered | Nothing here reproduces it |

A grid change is a new preparation protocol. Projection refuses columns that do not match.

### Snapshot identity

`dataset.npz` holds X, U, ordered IDs, wavenumbers and text metadata, with no pickled objects. Its identity covers the
numbers, IDs, protocol, metadata and hashes of the source files. Compatibility covers the wavenumbers and protocol
only, so new files can be scored when they were prepared the same way. Runs also record settings, code hashes and package versions.
Existing output folders are never overwritten.

## Refit, for comparison only

```bash
uv run aeth pmf fit --input "$PRIVATE/ETAD-prepared/dataset.npz" --dataset ETAD-v1 \
  --output "$PRIVATE/ETAD-huber-v1" --engine python-independent --loss huber \
  --factors 4 5 6 --seeds 1 10 100 --iterations 3000
```

| Engine | X | Factors | Selection and limits |
|---|---|---|---|
| Independent, `quadratic` or `huber` | Signed | G ≥ 0, H ≥ 0 | Lowest objective among converged starts. Capped starts are kept and reported apart |
| ESAT `ls-nmf` | Nonnegative only | G ≥ 0, H ≥ 0 | Pinned original Python code |
| ESAT `ws-nmf` | Signed | G may be negative | The original update fails, and the failure is kept |
| ESAT `ws-nmf-repaired` | Signed | G may be negative | A local repair, not stock ESAT and not conventional PMF |
| Native EPA PMF 5.0, `quadratic` or `native-robust` | Signed | G ≥ 0, H ≥ 0 | Reported `Q_main` and the native convergence log. Q is recomputed from the factors |

`--resume` reuses results only when input, code, versions and settings match. A CSV pair can be checked with
`validate --x X.csv --u U.csv`, and `--protocol protocol.json` describes its units. ESAT is pinned to commit
`0cc8e8d58b06a4484c8255ee77d7f5d5dc96181c`, and requests for its robust flag are rejected because the flag has no
verified effect on the fit. A Huber fit here is not the EPA robust mode.

### Run the actual EPA ME-2 engine

The driver `research/ftir_hips_chem/scripts/python_pmf/me2.py` is pinned to Git blob
`4dcafa9e9f0a121ddd8cab023931aaa448272e2b`. It differs from the version merged with PR #13 in one point: the native
report may print `****` in fields 8 and 9 when they overflow. The bridge checks the runtime's executable, script and
key by SHA-256 and bundles none of them. On a Windows host, with `EPA_PMF_RUNTIME` set to the extracted official distribution:

```powershell
python -m aethmodular_cli.pmf fit --input prepared.npz --dataset ETAD-v1 --output runs/ETAD-native-v1 `
  --engine epa-pmf5 --loss native-robust --factors 5 --seeds 1 10 100 --native-timeout 900
```

An unsupported host gives a blocked record, never another solver's result. `epa-ingest --input prepared.npz --case
DIR --loss native-robust --dataset NAME --output DIR` checks and imports a run made elsewhere. `epa-export`,
`epa-launch` and `epa-import` cover the manual interface. An export or a launch is not a completed fit.

### Project, compare, bootstrap, report

```bash
uv run aeth pmf project --input new.npz --dataset ETAD-new --reference-run "$RUN" --rank 5 --output "$PRIVATE/projection"
uv run aeth pmf compare --reference "$RUN" --candidate "$OTHER_RUN" --rank 5 --output "$PRIVATE/comparison"
uv run aeth pmf bootstrap --reference "$RUN" --rank 5 --repeats 20 --starts 2 --block-length 6 --output "$PRIVATE/bootstrap"
uv run aeth pmf pipeline --config examples/pmf/pipeline.example.json
uv run aeth pmf report --run "$RUN"
```

Projection keeps the shapes and checks wavenumbers and preparation. It refuses references with negative contributions
or the native robust loss. The bootstrap respects dates, lots and long gaps. Its central 90 % spread is conditional on
rank, preparation and U, and is not EPA's BS, DISP or BS-DISP. Reports check the saved files before reading them.

## Refit every set of 12 field blanks

The 2023 analysis used 12 field blanks. 19 usable ones give 50,388 possible sets. The refit of all of them under three
losses is **finished**; the [study record](pmf-study-2026-12-24.md#the-search-over-field-blanks) has the results. This
section is for repeating it.

Keep `pmf_blank_sets_input.npz`, checkpoints and tables outside the checkout, and use the same input file throughout.

```bash
# NVIDIA A100, Linux. The last number is the final part: 1 for a pilot, 100 for everything
gpu=research/ftir_hips_chem/pmf_cuda
uv run --locked --extra vibes --with nvidia-cuda-nvrtc-cu12==12.6.85 bash "$gpu/run.sh" "$INPUT" "$OUT" 100

# CPU, Rust 1.87 or later
uv sync --locked --python 3.13 --extra vibes
script=research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/14_every_blank_set.py
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --manifest-path research/ftir_hips_chem/pmf_rust/Cargo.toml
uv run --no-sync python "$script" check "$INPUT" --engine rust
uv run --no-sync python -u "$script" run "$INPUT" "$OUT" --engine rust --jobs 4 --parts 100
uv run --no-sync python "$script" status "$INPUT" "$OUT"
uv run --no-sync python "$script" report "$INPUT" "$OUT"
uv run --no-sync python -u "$script" confirm "$INPUT" "$OUT" --engine rust --jobs 4 --all-close
```

The full A100 run took 71 min 51 s. `python "$script" bundle "$INPUT"` makes the input from the prepared spectra
(`AETHMODULAR_PMF_PRIVATE`, after checks 02 and 12). The [Colab notebook](../research/ftir_hips_chem/colab/PMF_Every_Blank_Set_Colab.ipynb)
runs the same script and stores the input in Drive, so use it only where that is permitted. See also the
[GPU guide](../research/ftir_hips_chem/pmf_cuda/README.md) and the [browser explorer](../research/ftir_hips_chem/pmf_rust/README.md).

- **Resume** with the same command. The shuffle is fixed (seed 12): 99 parts of 504 sets and one of 492 per loss.
- **Share the work** with disjoint ranges such as `--first-part 6 --parts 20`. Both ends are included, and part 6 is the file
  `005.npz`. Initialize the folder once first. Never let two writers share a loss and part.
- **Keep `run.json`** with the results. It ties them to the input and settings. For older files without it, verify the
  input by hand and run `status --adopt-legacy` once.
- **Finished** means `status` shows 50,388 shared sets for all three losses and nothing pending. Look at capped starts separately.
- Each set gets seeds 1, 10 and 100, each unrotated and after five small rotations: 453,492 starts and 2,720,952
  scored states. `push` measures the rotation and has no conversion to FPEAK.
- Losses: `standard` is quadratic, `robust_wide` is Huber at four blank standard deviations, `robust` is Huber at four
  standard errors of the 12 blanks.
- A close match has a misfit below 0.15 over filters and factors. `confirm` rechecks the 50 closest pairs,
  `confirm --all-close` every close pair on all 1,591 channels. Neither says how many pairs the screen missed.

| Table | Use |
|---|---|
| `report.md`, `counts.csv` | Coverage, close matches and capped starts, before and after rotation |
| `shares.csv` | 5th, 50th and 95th percentile of organic matter shares from the best **unrotated** start of every set. This is the range the settings allow |
| `blanks_held.csv` | How often each blank is in a match, against 12/19 by chance. Exploratory |
| Full-grid tables | `misfit` against `misfit_every_fourth`, with convergence. Count sets and pairs separately |

Read `shares.csv` before the closest match. Choosing the fit nearest the archive says that the archive can be reached,
not which settings it used.

## Checks

```bash
uv run aeth doctor
uv run python -m pytest -q tests/test_pmf*.py tests/test_gallery_rebuild.py
uv run ruff check src/pmf aethmodular_cli/pmf.py aethmodular_cli/pmf_intake.py aethmodular_cli/cli.py tests/test_pmf*.py
uv run aeth gallery check --profile source
```

`tests/fixtures/pmf_parity.json` is synthetic. `tests/test_pmf_parity.py` and `gallery/app/src/lib/pmfParity.test.mjs`
hold Python and the browser to the same projection and the same training objective.

## What these results can and cannot support

- A converged fit or a small residual does not identify a source. Names need independent tracers.
- Same-lot blank scatter is a provisional uncertainty. Laboratory batches, baseline residuals and large signed
  residuals still need review.
- Factor count, local minima and rotation change the split between similar factors, above all wood and charcoal.
- Organic matter comes from the same spectra, so a good fit to it is not an independent check of a factor's mass.
- Say which engine ran. An export is not a run, and a Python result is not an EPA result.
