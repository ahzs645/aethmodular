# Reproducing the Addis solution and testing transfer over time

The gallery uses two complementary experiments. **Published PMF vs Recreated PMF** asks how closely a new analysis can reproduce archived organic matter contributions. **Network heatmap → Repeated** asks how well spectral shapes trained on earlier dates reconstruct later filters. Both views live under **Charts → PMF sources**. Both need a private study file for the saved analysis. The gallery does all interactive calculations locally.

## Presenting the Addis comparison

1. Open **Published PMF vs Recreated PMF → Walkthrough**. The preparation inventory accounts for blanks, exclusions and filters held for review. Match 101 usable 2023 filters to the 102 archived records by physical ID. A flat scan has a recorded exclusion. The archived rows retain their order for verification against the search inputs.
2. Distinguish the two reconstructions. The recovered library uses the archived spectral amplitudes to estimate five nonnegative shapes from the spectra. The joint search estimates shapes and amplitudes together, aligns the five factors to the recovered shapes by spectral similarity, and fits nonnegative conversion coefficients against archived total organic matter times sampled volume. In both cases the archive informs the result.
3. The search enumerated all 50,388 choices of 12 of 19 field blanks for three losses. The initial 398-channel pass selected 4,382 method and set combinations with contribution misfit below 15%. Each selected combination was checked on 1,591 channels. Of those, 3,376 combinations spanning 3,071 blank sets met the limit. The closest rechecked result is one plausible reconstruction. The archive cannot uniquely identify the blank set, seed, loss or rotation. The coarse screening step can miss full-grid winners.
4. Switch among **Wide Huber**, **Standard** and **Narrow Huber**. Open **What is the Wide Huber joint fit?** to see the selected field blanks, seed, rotation and fit details. At each wavenumber, Wide Huber uses a cutoff of four blank standard deviations. Narrow Huber uses four standard errors of the blank mean, giving a cutoff smaller by a factor of √12. The penalty grows quadratically below the cutoff and linearly above it. Standard stays quadratic throughout. The Rust replay checks the selected initial stopping step, alignment and misfit against the A100 audit. The browser reads those results. It does not rerun the exhaustive search. The misfit is the Frobenius norm of the difference in all 505 paired contributions divided by the archived norm. An all-zero vector cannot count as a dominant-factor match.
5. Use **Crossplots** for linked one-to-one panels. Start with charcoal and wood burning, then examine their sum. A good sum can hide compensating errors. Inspect the other three factors, total modeled organic matter, the distance to the diagonal, signed differences on hover, and the pinned concentrations. R² here is squared Pearson correlation. MAE is in µg/m³. Deming defaults to equal error variances for PMF comparisons because their error ratio is unknown. Shared inputs violate an independent-error interpretation. Use the fits descriptively.
6. **Published vs recreated** compares the published contributions with those from the joint fit. **Published vs recovered** and **Published vs fixed** refit amplitudes only, with either the recovered shapes or the selected joint-fit shapes. **Recovered vs fixed** also works on filters outside the archive. For both libraries solve weighted nonnegative least squares with the same selected errors, then use each library’s own fixed coefficients and the sample volume. Changing projection weights leaves the saved joint fit alone.
7. The separate **HIPS BC vs FTIR EC** plot pairs the gallery’s physical IDs with both measurements and a positive modeled organic matter total. The first panel shows all such matches. The remaining panels split them by the largest contribution under the chosen library. Each panel uses the gallery MAC and corresponding Deming ratio. HIPS BC is absorption divided by MAC. This optical check cannot establish EC accuracy or confirm factor identities. The current groups follow the selected library and available matches, so older slides can have different counts.
8. **All Addis**, **Additional**, **Archive matches** and **Changed dominant** change the projected comparisons. The last group requires positive modeled mass under both libraries and a different leading factor. Ties use the first factor in archive order. The archive fit and the search statistics stay on the 101 matches. A group share divides each factor’s summed concentrations by the summed concentrations of all factors. The common review threshold is the 95th percentile of reference residuals. It concerns spectral reconstruction. The 15% search criterion concerns contribution misfit. Neither gives source ground truth on the additional filters. Summary counts use the private preparation inventory regardless of the Samples drawer. The interactive dots follow the gallery exclusion controls. Pins link by physical filter ID.

## Repeated time windows

Open **Network heatmap → Repeated**. Saved windows load when the dates and training settings match. Pick **First test** and **Through** (inclusive months), the test duration (1, 3, 6 or 12 months), training history (all earlier or 6, 12, 24 or 36 months) and a gap (0, 1 or 3 months). A range can span up to ten years. The last block stops after the selected final month. The dates are sampling start dates. A positive gap helps when acquisition or processing spans a boundary.

**Run time windows** computes custom settings in up to four browser workers. Keep the page open. One start and 600 sweeps are useful for layout checks. Use three starts and 6,000 sweeps for the saved protocol. A pending notice keeps controls distinct from the displayed study. Cancellation leaves the completed results in place. Changing weights, test-period display, error metric or decision rule uses the existing scores. A test-period selection changes the heatmap alone. The regional screen summarizes the entire active calendar.

The count above the heatmap gives the sites that supplied a library in at least one displayed window. **Coverage and colors** lists any missing sites and their maximum number of earlier filters. A site needs at least two earlier filters per factor to train. It may still supply test filters. Sites that lack a local fit cannot contribute a paired gap for that window.

**Save window profiles** downloads the full calendar of the current run as a private `.pmfprofiles` file. Save before replacing the run, reloading the page or unloading the study. The browser keeps one custom calendar in memory. The URL records only the controls. A study can include repeated summaries alone or also include the matching libraries. With bundled libraries the gallery restores them automatically for compatible dates and settings. A single-split network model has its own **Save private libraries** action.

**Open window profiles** restores individual and pooled libraries with the same private study. Each distinct training cohort has one record with the filter IDs, test window starts, spectral shapes and fit diagnostics. The file also records the wavenumbers, calendar settings and site pairs. The browser checks the file digest, input fingerprint, grid, membership and library dimensions before scoring both weightings again. A failed fit remains marked as a failure. The digest detects accidental changes and cannot certify the file’s origin. Keep the file private because it includes derived spectra and sample identifiers.

For a table, export the window and regional scores before unloading. CSV window scores include fractional errors, paired gaps as fractions, counts, seeds, stopping status and the study digest. Multiply errors by 100 for percent and gaps by 100 for percentage points. Regional exports give the thresholds and pass checks by window. A subset of saved windows retains the parent study digest. Keep the date columns with it.

### Compare the fitted shapes

Select a heatmap cell. Its row is the visiting library and its column is the test site. The chart draws the two training libraries with solid and dashed lines. Select a factor and a test start, or select a cell in **Shape similarity by test window** to change both together. **Across sites** compares the same cutoff. Either **over time** option compares a site's selected fit with its fit at the chosen baseline. A diagonal cell opens a single site's history. A missing fit leaves a dash. Check the number of earlier filters and whether training hit the sweep cap.

Factor numbers are arbitrary. To keep the buttons in a stable order the gallery aligns the source library to its earliest available fit. It then pairs the two displayed libraries by maximizing the sum of full-grid cosine similarities over one-to-one assignments. The legend retains the fitted factor numbers. Each trace has its own peak scaling. A near tie, split or merged factor can produce an unstable match. A dark cell denotes similar spectral shape. The main matrix measures held-out reconstruction. Neither measurement can identify an emission source. Matching changes the display only.

### Calendar and scores

Use the [network protocol](pmf-network-transfer.md) for preprocessing, common channels, blank errors, training loss, fit selection and projection. The temporal run recombines the single split before making a new calendar. It never uses the saved single-split shapes. For each test start T, set cutoff C to T minus the selected gap. Train on dates strictly before C, using dates from C minus the history length onwards for a rolling history. Test every source on the same target filters in [T, next boundary). Keep equal dates together. Training IDs can be reused when identical across windows. A test filter can enter a later training period. No site can use future spectra to learn its shapes in the current window.

A local library needs two training filters per factor. A visitor may score a target with too little history for a local fit. In that case there is no paired gap. Missing tests remain empty. The error is the Euclidean norm of the spectral residual divided by that of the observed spectrum. Compare each visiting or pooled error to the local error on that exact filter before taking the median. A positive gap favors the local model. The all-window display takes the median of the window medians, paired medians or P90 values. It gives each available window equal weight. A median of P90s is different from a P90 over all filters.

The frozen common grid, uncertainty vectors and preparation rules use the assembled batch. This is conditional validation of the learned profiles under those choices. It does not prospectively validate the calibration, preprocessing or blank selection. The prediction step sees the test spectrum to fit amplitudes. It cannot forecast future concentrations.

### Screening a regional library

Score every available direction across the network. Separately evaluate a pooled library for each pair within 500 km by great-circle distance using gallery coordinates. This is a limited geographic hypothesis set. It does not exhaust combinations of distant sites or groups of three or more. Refit the pool from both earlier histories with each filter used once. The larger site can dominate. The pool never replaces a site library.

- Each member needs at least 20 training and five test filters in the same window.
- For a pass, both local winning starts and the pooled winner must reach the stopping plateau. Eligible failed or capped fits count against support.
- Under **both** scoring weights, check both locals, each transfer direction and the pool at each member. Require a median error at most 15%, fewer than half zero coefficient vectors, and a median paired excess over local at most two percentage points. Negative excess is allowed. This 15% is an exploratory spectral bound separate from the Addis search.
- Require passes in at least 75% of eligible windows and at least three eligible windows. The gallery lets the reader vary the allowable excess and minimum window count. Limited overlap means the evidence is insufficient.
- The small end-of-record check uses each site's two latest distinct dates separately with all earlier history. It supplements short series. It never changes the decision on pooling.

These are screening choices. Repeating a study on multiple overlapping histories and durations does not provide independent replications. Before adoption, freeze the members, rank, weights and thresholds. Check new dates untouched by selection, site-balanced pooling, stability across seeds and rotations, instrument and blank changes, residual bands and independent chemical tracers. Keep the separately trained libraries available as the baseline.

## Preparing the private study

The standard packer is described in the [profile guide](pmf-profile-library.md). Build the Rust library first. From the repository root run the replay with private inputs and a fresh output path outside the checkout.

```sh
uv run python research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/15_gallery_replay.py \
  --search "$SEARCH_INPUT" --audit "$SEARCH_AUDIT" \
  --archive gallery/app/public/data/pmf.json --inventory "$ADDIS_PREP/inventory.csv" \
  --output "$PRIVATE/replay.json"
```

Add `--replay "$PRIVATE/replay.json"` and optionally one `--temporal` per saved summary to the pack command. Temporal summaries use `aeth-temporal/1` from `finishTemporal` in the gallery. The browser checks the batch fingerprint, summary digest, site order and calendar counts. Digests detect accidental changes. Only load files from trusted sources. A regular prepared network file can run custom windows without saved summaries. Keep spectra, libraries, per-filter downloads and audit files outside Git and public builds.

To add fitted spectra to a summary study, put each exported calendar in a private directory using the name `PMF-3mo.pmfprofiles` with the appropriate month count (1, 3, 6 or 12). Use a fresh output path outside the checkout. From `gallery/app` run the following with a Node version that supports TypeScript stripping.

```sh
node scripts/bundle-pmf-windows.mjs "$PRIVATE_STUDY" "$PRIVATE_WINDOW_DIR" "$NEW_PRIVATE_STUDY"
```

The packer expects one matching file per saved duration. It verifies membership and diagnostics, stores identical fits once at 64-bit precision, then reloads the new bytes and checks every calendar's scores against the original summaries before writing. Keep the original files. A summary-only study still supports opening a matching profiles file or training in the browser.

The four saved schedules for this study were prepared locally with native acceleration for the quadratic fits and the gallery scoring code. The private analysis scripts compare selected fits to JavaScript, reconstruct the training IDs, and check projections and window metrics with SciPy. Browser runs train in JavaScript. The private report records results, coverage and interpretation. Tests are in `gallery/app/src/lib/temporalPmf.test.mjs` and `gallery/app/tests/fixed-pmf.spec.ts`.
