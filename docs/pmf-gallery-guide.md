# PMF charts in the gallery

How to use **Charts → PMF sources**, with or without a private study file, and the protocols behind the network and time-window
views. Commands that make the files are in the [workflow](pmf-workflow.md). Results are in the
[study record](pmf-study-2026-12-24.md).

## Without a file

The Addis views need no file. They rebuild the recovered shapes, the scores of all 245 filters and the three closest
refits from the scans and amounts the gallery already publishes. How that works, and how closely it matches the private
study, is in the [gallery README](../gallery/README.md#without-a-file-the-public-addis-scans). The network heatmap,
the time windows and **Compare site profiles** offer **Load all sites**: the public scans of all 28 sites, prepared the same way in a
few seconds. The libraries are then fitted in the browser. A study file only saves that wait, because it brings them ready made.

## Open a file

Use **Open PMF file** with `PMF-study.pmf` (from `aeth pmf study`) or `PMF-batch.pmf` (from `aeth pmf batch --gallery`).
The [gallery README](../gallery/README.md#pmf-source-apportionment) explains local autoload. Everything is computed in
the browser and nothing is uploaded. A public build never contains a study, and a link stores view settings and possibly
filter pins, never spectra. Reload a tab that still holds an older file, after saving any custom fits.

**Questions** is the first view. Each row gives the current answer and a button to the chart behind it.

| Question | Where | What to look for |
|---|---|---|
| How closely can the published Addis analysis be reproduced? | Published PMF vs Recreated PMF → Walkthrough, then Crossplots | Compare charcoal and wood separately, then their sum. The closest fit was selected against the archive |
| Is the wood and charcoal split settled? | Published PMF vs Recreated PMF → Blank sets | The range over blank sets, and how much narrower the sum is |
| How many factors can we trust? | Published PMF vs Recreated PMF → Factor count, then All sites | How often every factor comes back from half the data. Four hold with both choices of blanks only at Addis and Abu Dhabi. Check your site before reading factors as sources |
| What do the profiles say about a new filter? | Fixed profiles → site and sample → Reconstruction | Residual, zero amplitudes, signal, masked channels, effect of the blank weights |
| What changes on later Addis filters? | Published PMF vs Recreated PMF → Changed filters | Keep the same weights on both sides. Only the archive matches have published values |
| Which site's shapes work at another site? | Network heatmap → Single → Gap to local | Row: library. Column: test filters. A positive gap favours the local library |
| Do shapes change with time? | Network heatmap → Repeated → select a cell | One cutoff across sites, or one site against a baseline date. The diagonal is one site's history |
| Which filters are alike, and what sets a group apart? | Every filter → A map of Addis air | Drag a box around dots. Being inside the outline of the factors does not prove that a shape can be mixed; the mixer below measures it |
| What changes with a factor or tracer? | Every filter → order the spectra or the hourly soot by it | A stripe that changes steadily follows the order. The factors were fitted to these spectra, so potassium, black carbon and hourly soot are the independent checks |
| What is a factor made of in the spectrum? | Read a spectrum → What is a spectrum made of? | Shares are of infrared signal, not mass. The potassium and black carbon parts are what travels with them, not their own absorption |
| Which band tells about a species? | Read a spectrum → What can each part of the spectrum tell you? | A good score can come from something that travels with the species. Use “Beyond mass and lot” |
| Is there gypsum at a site? | Read a spectrum → Where is there gypsum in the air? | A band height, not a mass. It may form on the filter, and moist or organic filters can hide it |
| Where does wood smoke show? | Wood smoke → first chart | Outlined cells look more like fresh wood smoke than any laboratory coal smoke does. A low number does not rule wood smoke out, because ageing removes lignin |
| Do our Addis months match an earlier study? | Wood smoke → second chart | The rank agreement with levoglucosan. Vehicles share the season, so the months alone do not name a source |
| Which smoke do the factors look like? | Wood smoke → third chart → Similarity, then Mixture | Fresh against aged wood smoke. This is a hypothesis about the factor names, not a correction of them |
| Is a pooled library worth a trial? | Repeated → regional comparisons | Eligible windows, both directions, both weightings, then a one-point tolerance |

## Fixed profiles

The library holds the five recovered Addis organic matter profiles. The browser fits amplitudes for every eligible scan
under both blank weightings. Filters match gallery records by physical ID. Outside Addis a profile name is a spectral likeness, not a source.

1. Choose **PMF site** or **All sites in file**, and check dates, exclusions and seasons in **Samples**.
2. Under **How well do the profiles transfer?** choose **Outside reference** to leave out the filters that shaped the
   library, or **Outside Addis** for other sites only. Pooled results count filters, so large sites weigh more.
3. Compare weightings under one common limit. A bar is the share of filters within it and its tick is the other weighting.
4. **Next changed filter** goes to a filter whose flag depends on the weighting. **By band** shows where the error sits.
5. **Save or restore view** keeps settings and a model ID in this browser. Reopen the file itself in a new session.
6. **Site comparison CSV** holds aggregates. **Private contributions CSV** holds filter IDs and values: keep it private.

| Control | Effect |
|---|---|
| Peak, normalized area, per mille per channel, fitted amplitude | Scale of the drawn spectra only. Fitted amplitude uses the selected filter's coefficients |
| Fitted mixture, share or µg/m³ | Display only. Shares are of the five fitted organic matter masses |
| Window, spectral regions, layout, height, zoom, legend | Display only. The gap at 2300–2500 cm⁻¹ was never fitted |
| Blank weights | Selects the other stored fit. Peak-scaled shapes do not change; amplitudes and residuals do |
| Review limit | Changes flags only. Use one common limit to compare weightings. Follow weights links the two |
| Rank, loss, starts, sweeps, holdout, history, gap, dates | Need new fits. Look for the pending notice |

Drag across a PMF spectrum to zoom. Pinch, or hold Ctrl or ⌘ and scroll, to zoom at the pointer. A plain scroll moves the
page. Shift-drag pans, and a double-click resets. While zoomed, the range, − and + and **Reset zoom** sit on the plot. Point
at a profile in the legend or at its bar to pick out both. A profile hidden in the legend leaves its bar faint. The amounts
stay the same.

The residual is the norm of measured minus fitted absorbance divided by the measured norm. A band cell is the median
over filters of that band's share of the squared error. The four bands cover part of the grid, so rows need not sum to
100 %. A flat scan has no defined residual and still counts in the denominator.

## Published against recreated

- **Recovered** shapes come from the archived amplitudes. The **recreated** joint fit estimates shapes and amplitudes
  together and was chosen because it is closest to the archive. **Fixed** keeps the joint fit's shapes and refits the
  amplitudes. The archive informs all three.
- **Wide Huber** is quadratic up to four blank standard deviations and linear beyond. **Narrow Huber** uses four standard
  errors, a limit smaller by √12. **Standard** is quadratic throughout.
- The 15 % search limit is about contributions. The 9.85 % review limit, the 95th percentile of reference residuals, is about spectra.
- R² is squared Pearson correlation and MAE is in µg/m³. The Deming line assumes equal error variances, and both axes
  share inputs, so read it as a description. A good sum can hide opposing errors.
- **HIPS BC vs FTIR EC** is an optical comparison. It does not validate EC or a factor's identity.

## Local profiles at one site

**Fixed profiles → Compare site profiles** trains numbered factors on early filters of one site and tests later ones.
For Pretoria, train through 2023 and test from 2024. Archived Addis reference filters are never used for training.

- **5** factors allows an equal comparison with Addis. **4** is the most that comes back from half the Addis data (see
  **Factor count**), with wood and charcoal as one factor. **7** is the count of the
  [Pretoria study](https://doi.org/10.1007/s44408-026-00172-9). **2** is a lower rank, not seven factors combined into two groups.
- **Upper 85%** drops the weakest training scans by positive absorbance in 1650–1800 and 2800–3000 cm⁻¹. The threshold
  uses training dates only, and dropped scans do not return to the test.
- **13 Pretoria blanks** uses the last 13 field blanks in processing order, which can include blanks later than the split.
- Three starts use seeds 1, 10 and 100. A **plateau** means three checks in a row, ten sweeps apart, with a relative
  change below one part per million. It is a numerical sign only.
- **Score both with** applies one error vector to both libraries over the same channels.
- Numbered factors have no names and no organic mass. **Save private model** holds spectra: keep it outside the repository.

## Network heatmap, single split

Reading: a column compares libraries on the same filters, a row shows one library on many sites, and the outlined
diagonal is each site's own early library. **Gap to local** removes much of the difference in difficulty between sites.
Check the 90th percentile and zero-amplitude fits before trusting a median. A star marks fewer than 20 training or 10
test filters, a dagger a winning start that hit its sweep limit.

**Fit all sites** retrains on up to eight cores, always leaving two free: about two minutes for 28 sites with the settings of the protocol, and ten
seconds for **Quick preview** (one start, 600 sweeps). **Export matrix CSV** gives every pair, with errors as fractions.
**Save private libraries** and **Open libraries** keep and restore the shapes. The digest detects changed content. It does not prove who made the file.

**Protocol**

1. Eligible signed, baseline-corrected spectra, one per physical filter, without PM10. No filter is removed for a large error.
2. Channels common to the whole batch, with at least 98 % coverage. No extrapolation.
3. Sort each site by date. Hold out the latest 20 %, with every tie at the boundary on the test side.
4. Fit five nonnegative factors by cyclic coordinate descent with common Addis blank errors, quadratic loss, three
   starts and at most 6,000 sweeps. Addis is refitted under the same rules. The lowest training objective wins.
5. Freeze each library. Solve weighted nonnegative least squares for every held-out filter, with the same weights for all rows.
6. Report the median, the 90th percentile, the share within the limit, and the median of within-filter differences to the local library.

Defaults make sites comparable. They are not a choice of the right number of factors.

## Repeated time windows

Pick first and last test month, a window of 1, 3, 6 or 12 months, the training history and a gap. Saved windows load when
the settings match. **Run time windows** computes others in the browser: one start and 600 sweeps for a look, three
starts and 6,000 sweeps for the protocol. The full 3-month calendar on the public scans takes 15 to 20 minutes. **Save window profiles** before replacing a run, reloading or unloading. **Open window
profiles** restores it with the same study and scores it again.

**Protocol.** For a test start T and gap, train only on dates before T minus the gap. Every source is tested on the same
filters of the window. A site needs two earlier filters per factor to train. Without a local fit there is no paired gap.
The all-window value is the median of window values, so each window counts equally. No site uses later spectra to learn its shapes.
The grid, blank errors and preparation do come from the whole batch, and the amplitudes are fitted to the test spectrum, so this is
neither a prospective validation nor a forecast.

### Compare the fitted shapes

Select a cell to draw the two libraries, solid and dashed. Factor numbers are arbitrary. The gallery pairs factors
one to one by the largest total cosine similarity. Pairing changes the display only. Each window takes its names from the
one before, so a small change cannot swap two similar factors (see the
[study record](pmf-study-2026-12-24.md#names-that-swap-in-compare-profiles)). A bar before a cell marks a step where the name is
uncertain: a cosine below 0.90, or another pairing within 0.02.
Similar shapes and good reconstruction are different questions, and neither identifies a source.

### Screen for a pooled library

Pairs within 500 km are tried. The pool is refitted from both histories, so the larger site can dominate, and it never
replaces a site library. A window is eligible with 20 training and five test filters at each member. It passes when, under **both**
weightings:

- both local winners and the pool reached a plateau,
- each median error is at most 15 % and fewer than half the fits are zero,
- each direction and the pool are at most two points worse than the local library.

A candidate needs three eligible windows and 75 % passing. The two-point tolerance decides the outcome for some pairs, so
always try one point as well. Windows of different lengths reuse the same filters and are not independent repeats.

## Studies to compare with

| Place | Source | Use |
|---|---|---|
| Addis Ababa, Pretoria | [Anwar, UC Davis dissertation](https://escholarship.org/uc/item/0nm8n2xr), [Pretoria paper](https://doi.org/10.1007/s44408-026-00172-9) | Direct SPARTAN FTIR precedent. The Pretoria record there starts a year earlier than ours |
| Pasadena | [Guzman-Morales et al., 2014](https://doi.org/10.1016/j.atmosenv.2013.08.047) | FTIR, but check sampler, substrate and grid |
| Delhi, Beijing | [Bhandari et al., 2020](https://acp.copernicus.org/articles/20/735/2020/), [Tong et al., 2021](https://acp.copernicus.org/articles/21/9859/2021/) | Seasons and hypotheses only. They use mass spectra |
| Dhaka, network | [Liu et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11020157/), [25-site SPARTAN study](https://gmd.copernicus.org/articles/18/6767/2025/), [Weagle et al., 2018](https://doi.org/10.1021/acs.est.8b01658) | Elements for matched samples and regional patterns |
| Methods | [EPA PMF 5.0](https://www.epa.gov/air-research/epa-positive-matrix-factorization-50-fundamentals-and-user-guide), [EPA ESAT](https://quanted.github.io/esat/docs/esat.html#esat.estimator.FactorEstimator), [Canonaco et al.](https://amt.copernicus.org/articles/14/923/2021/amt-14-923-2021.html), [Chen et al.](https://doi.org/10.1016/j.envint.2022.107325), [pyPMF](https://github.com/weber-s/pyPMF) | Rank choice, bootstrap, displacement and time dependence. None validates this study |

A new model family needs its profile matrix, wavenumbers, baseline and mask, blank errors, mass conversions, training IDs,
reference residuals and source evidence. Do not force seven Pretoria factors into the five Addis names.

## For developers

| Area | Files |
|---|---|
| Charts, session, display controls | [charts/pmf](../gallery/app/src/charts/pmf), [fixedPmfSession.ts](../gallery/app/src/lib/fixedPmfSession.ts), [PmfSpectrumTools.tsx](../gallery/app/src/components/PmfSpectrumTools.tsx) |
| Numbers | [fixedPmf.ts](../gallery/app/src/lib/fixedPmf.ts), [sitePmf.ts](../gallery/app/src/lib/sitePmf.ts), [networkPmf.ts](../gallery/app/src/lib/networkPmf.ts), [temporalPmf.ts](../gallery/app/src/lib/temporalPmf.ts), [addisReplay.ts](../gallery/app/src/lib/addisReplay.ts) |
| Archive and shape matching | [pmfArchive.ts](../gallery/app/src/lib/pmfArchive.ts), [pmfCompare.ts](../gallery/app/src/lib/pmfCompare.ts), [bundle-pmf-windows.mjs](../gallery/app/scripts/bundle-pmf-windows.mjs) |
| Python side | [gallery.py](../src/pmf/gallery.py), [batch.py](../src/pmf/batch.py), [study.py](../src/pmf/study.py), [window_study.mjs](../research/ftir_hips_chem/workflows/pmf_exploratory/window_study.mjs) |

Keep controls in one compact row that wraps, short help in popovers, and the shared legend, heatmap, scatter, tooltip and
modal parts. Do not redraw every plot on hover. Test a dialog with a tooltip open. Check a fresh link and a saved view, because saved
settings can hide a new default. The browser tests with a built preview are:

```bash
npx playwright test tests/fixed-pmf.spec.ts tests/linked-legends.spec.ts tests/aeronet-spectrum.spec.ts \
  tests/pmf-residual-biomass.spec.ts tests/frame-controls.spec.ts tests/chart-centering.spec.ts
```

They do not see private data. After a change to the numbers, also open a private study and compare Addis with Pretoria, one site's
history and a pair with a missing window.
