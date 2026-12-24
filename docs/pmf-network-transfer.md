# Comparing site profile libraries on later filters

Under **Charts → PMF sources → Network heatmap**, open a private gallery bundle.
The Dashboard also offers **Network PMF transfer**. The network experiment uses
the whole bundle regardless of the Samples drawer. A drawer selection can hide
the pinned filter on another chart. Broaden its sites and dates to see the pin.

For the **Repeated** calendar, pooled regional comparisons and sensitivity across window lengths, see [temporal validation](pmf-temporal-validation.md#repeated-time-windows).

## A reproducible first pass

1. Start with five factors at every site, quadratic loss, three starts, a 6,000-sweep
   cap and a 20% holdout. These are defaults for a comparable first pass. Choosing
   a scientifically appropriate rank requires separate validation.
2. **Fit all sites** trains a fresh library for each source. The browser uses at
   most four workers. Keep the view open. Canceling preserves the last completed
   run. Changing training controls marks the displayed results as pending until
   the next fit. One start and 600 sweeps provide a quick preview.
3. Read down a column to compare libraries on the same filters. Read across a
   row to see one library applied to many targets. The outlined diagonal is the
   target's own early library. Check counts, dates and warnings before comparing.
   Select a cell or use the two site pickers. **Reverse pair** swaps the roles.
   A cell opens a comparison of the fitted shapes when libraries are available.
   **Compare over time** carries this pair to the repeated calendar. The
   [shape comparison guide](pmf-temporal-validation.md#compare-the-fitted-shapes)
   explains the matching rule and how to read missing windows.
4. **Gap to local** removes much of the variation in target difficulty. Negative
   values favor the visiting library. Inspect the 90th percentile for failures
   hidden by the median. Inspect zero-amplitude fits before interpreting large
   errors. The first displayed example is the filter closest to the cell median
   unless a test filter is already pinned. **Previous test**, **Next test** and
   **Pin in gallery** share the physical filter selection with the gallery.
   Fields in **Fixed profiles** continue to use the calibrated Addis library.
5. Change **Scoring weights** to compare the cached amplitude solves. This choice
   and the limit are shared with Fixed profiles. Set 43,989 is a sensitivity
   case. The original blank set remains uncertain. **Within limit** uses an
   Addis-derived reference, alternative, weighting-specific or custom limit.
   Moving the limit changes flags alone. It cannot establish local source validity.
6. **Export matrix CSV** exports every ordered pair, training and test counts,
   date ranges, diagnostics, scoring settings and model ID. Errors and gaps in
   the file are fractions. Multiply by 100 for percent or percentage points.
   **Save private libraries** includes derived spectra. Treat it as private
   research data. **Open libraries** verifies the model and input digests and
   recalculates held-out predictions. The digest detects changed content and
   does not authenticate the author. Only open trusted files.
7. Keep the input bundle, versioned library, CSV and run notes together outside
   the checkout. To reopen directly, add `--network-model "$PRIVATE_MODEL"` to
   the same `uv run python -m src.pmf.gallery` packing command, using a new
   output filename. Use `?pmf.view=network#tab=pmf&ssites=*` to open the chart.
   Ordinary static builds require a local file selection. A link stores view
   options only and never triggers training.

## Analysis protocol, version 1

The preparation inventory retains exclusions, held observations and blanks.
Use only eligible signed, spline-corrected absorbance spectra, one per physical
filter. Further omit PM10 using the gallery's particle-size registry. The
preparation rules, laboratory QC codes, baseline, blank lot and instrument
history require review. No ranking or error-based filtering is applied to
ambient observations. Zero measured norm stops the run because relative error
is undefined.

Use the common measured channels across the entire batch, requiring at least
98% coverage. No extrapolation or missing-channel zero fill. Sampling start
dates come from the preparation inventory. For each site, sort by date then
physical ID. Hold out the latest floor(n × fraction) filters, at least one,
and move every tie at the boundary to the test side. All earlier observations
train the source. Two observations per factor is a minimum software guard.
The star warns at fewer than 20 training or 10 test filters. These counts are
heuristics, not statistical guarantees.

Fit nonnegative amplitudes and profiles to signed training data by cyclic
coordinate descent with common reference blank errors. New Addis profiles
are estimated under the same rules as all other rows. The archived Addis
shapes and Pretoria comparison model do not enter the optimization. Neither
source labels nor mass conversion coefficients are inherited. Huber training
uses weight 1 up to four standardized residual units and 4/|residual| above
that. Select the lowest training objective across seeds 1, 10 and 100, or
seed 1 alone. Every ten sweeps check for an improvement no larger than
10⁻⁶ × max(1, previous objective). Three consecutive qualifying checks
indicate a plateau. A dagger marks the winning start at its sweep cap.
Degenerate or unsupported fits remain unavailable. Other rows can still
test those targets. A paired gap requires a valid local library.

Freeze each source profile matrix H. For every held-out x, solve nonnegative
least squares for g minimizing the sum of squared (x − gH)/u over channels,
using the same uncertainty vector u for all rows. Both scoring variants use
quadratic projection, including after Huber training. Compute the unweighted
relative error e = ‖x − gH‖₂ / ‖x‖₂. A zero vector of coefficients yields
100% error. Mismatched training and reporting weights can produce errors above
100%. Report the median, 90th percentile, fraction within the limit and
median of 100 × (e_visiting − e_local) on paired filters. The paired median
can differ from subtracting two reported medians. The color scales saturate
at 30% for median, 50% for P90 and ±10 percentage points for gap. Labels,
tooltips and CSV retain the measured values at their respective precisions.

## What a result supports

The test asks whether fixed spectral shapes reconstruct later observations
when amplitudes can be fitted to each entire test spectrum. Dates differ by
site, so a source can include measurements taken after a different target's
test dates. The grid, laboratory preparation, blank errors and optional
review thresholds use shared information. Treat this as retrospective
transfer of shapes. It cannot validate a future forecast, individual source
identities, organic mass accuracy or the uniqueness of a factor rotation.

Review weak spectra against field blanks and acquisition history, then examine
structured residuals and concentrated seasonal sampling. Re-run a different
holdout as a sensitivity check. Overlapping holdouts and shared filters
across rows give dependent comparisons. Avoid interpreting small gaps or
counting all cells as independent trials. For model selection, tune rank
and loss on blocked inner folds of the early data, freeze the procedure,
then evaluate once on new untouched dates. Check factor stability with
resampling, rotation diagnostics, tracers and independent source information.
Retain the preparation manifest, source commit, settings, model digest,
aggregate CSV and any caveats with each run.

## Related tools and studies

- [EPA PMF 5.0](https://www.epa.gov/air-research/epa-positive-matrix-factorization-50-fundamentals-and-user-guide)
  describes source interpretation and uncertainty checks including bootstrap
  and displacement. Different starts alone do not quantify rotational uncertainty.
- [EPA ESAT](https://quanted.github.io/esat/docs/esat.html#esat.estimator.FactorEstimator)
  compares candidate ranks with Monte Carlo cross-validation. The gallery
  holds out entire dates and leaves rank selection to the analyst.
- [Canonaco et al. on SoFi Pro](https://amt.copernicus.org/articles/14/923/2021/amt-14-923-2021.html)
  and [Chen et al. on 22 ACSM/AMS datasets](https://doi.org/10.1016/j.envint.2022.107325)
  motivate checking time dependence and applying consistent diagnostics
  across sites. Their aerosol mass spectrometry protocols need adaptation to FTIR.
- [Pretoria SPARTAN FTIR study](https://doi.org/10.1007/s44408-026-00172-9)
  provides a site-specific precedent. Compare dates, instrument, blank
  definition and validation evidence before transferring an interpretation.
- [pyPMF](https://github.com/weber-s/pyPMF) provides tools for reading and
  evaluating EPA PMF output. This browser implementation uses its own fits.

The split, pair matrix, display thresholds and interpretation warnings are
gallery design choices. None of those references validates this exact run.
