# PMF study handoff · 24 December 2026

**Keep the individual site libraries.** The strongest candidate for a pooled trial is Johannesburg–Pretoria. A second priority is reviewing the ten Addis filters whose leading factor changes between the two fixed libraries. The results below describe this batch. Spectral agreement alone cannot identify a source, recover unique historical PMF settings or establish accurate mass at a new site.

## Start here

Open the private study in **Charts → PMF sources**. On the analysis machine the launcher is `Open PMF Study.command` inside the private run directory. For a fresh checkout, initialize the submodule, install the gallery dependencies and open `network/temporal/PMF-study.pmf` using **Open PMF file**. The [gallery README](../gallery/README.md#pmf-source-apportionment) explains local autoload. Reload a tab that already has an earlier file in memory. Save any custom fits first.

| Question | Gallery route | What to look for |
| --- | --- | --- |
| How closely can we reproduce the published Addis analysis? | Published PMF vs Recreated PMF → Walkthrough → Crossplots | Start with Published vs recreated. Compare charcoal and wood separately, then together. Pin a point and inspect the concentrations, fit and settings. |
| What changes on later Addis filters? | Recovered vs fixed → All Addis → Additional → Changed dominant | Keep projection weights identical. Only the 101 archive matches have published values. |
| Can I use the profiles on a new filter? | Fixed profiles → select site and sample → Reconstruction | Fit amplitudes against frozen shapes. Check residuals, zero fits, signal, masked channels and blank sensitivity. Use the shared pin to inspect the time series and crossplots. |
| Which library works on a different site? | Network heatmap → Single → Gap to local | Row supplies the visiting library. Column supplies test filters. Positive gaps favor the local fit. Reverse the pair to test the other direction. |
| Do the shapes change? | Network heatmap → Repeated → select a cell | Compare sites at one cutoff or one site against a baseline. Pick a factor and date in the smaller heatmap. The diagonal opens a single site's history. |
| Is pooling worth trying? | Repeated → regional comparisons | Check eligible counts and both directions under both weightings. Try a one-point tolerance and change window length before interpreting a pass. |

## 1. What the A100 and Rust established

The full private Hugging Face A100 run started from fresh results for all 100 parts using the [CUDA implementation](../research/ftir_hips_chem/pmf_cuda) at `e01cb8aa`. It finished in 71 min 51 s. Estimated compute was $2.99 at $2.50/h, excluding storage. The earlier 504-set benchmark was a timing pilot.

The study matched 101 of 102 archived filters. One flat scan was excluded. It enumerated all 50,388 choices of 12 of 19 field blanks under three losses. Each of the 151,164 combinations used seeds 1, 10 and 100, each with an unrotated state and five rotation steps. Screening used 398 channels. Each combination with a contribution misfit below 15% was refitted on 1,591 channels from all three starts. Misfit divides the Frobenius norm of differences in the 101 × 5 contribution matrix by the archived norm.

| Loss | Screen passed | Full grid passed | Closest set | Seed | Rotation step | Misfit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 617 | 439 | 39,913 | 10 | −0.001 | 12.081% |
| Wide Huber | 3,737 | 2,927 | 43,989 | 1 | −0.0005 | 9.857% |
| Narrow Huber | 28 | 10 | 48,637 | 1 | −0.0005 | 13.200% |

**Wide Huber joint** estimates spectral shapes and amplitudes together. Its penalty is quadratic up to four blank standard deviations at each channel and linear beyond. Narrow Huber uses four standard errors, a cutoff smaller by √12. Standard uses a quadratic loss throughout. The archive informed alignment, calibration against total organic matter times volume and selection of the closest fit.

Of 4,382 screened candidates covering 3,993 distinct blank sets, 3,376 combinations from 3,071 sets (6.09% of all sets) met both cutoffs. Only 222 combinations passed both grids without rotation. Screening was exhaustive at reduced resolution. Combinations outside that screen could have passed at full resolution. Of 453,492 screening starts, 1,228 reached the iteration cap. The full-grid count was 24 of 13,146 starts. The closest match converged.

Rust checked 10,035 screening combinations and all 4,382 full-grid candidates. **259,504 of 259,506** scores agreed exactly at stored precision. Two nonwinning values differed by one float32 step, at most 1.49 × 10⁻⁸. All compared decisions and winning states agreed. Both engines shared initialization and mass calibration. This audits numerical consistency. Independent scientific validation remains open.

## 2. What the Addis comparison means

**Recovered** estimates five shapes using archived amplitudes, then solves new amplitudes by weighted nonnegative least squares. This is the default Fixed profiles library. **Recreated** is the selected joint fit on the original matches. **Fixed** in the replay freezes that joint fit's shapes and refits amplitudes on each scan. Use each library's fixed mass conversion and the measured sample volume. Future compatible filters need the amplitude solve only. Revisit the library if preparation, instrument, blanks or residual patterns change.

The joint fit matched the published leading factor on 92/101. Recovered matched 94/101 with a higher 12.67% contribution misfit. For the closest joint fit, R² was 0.990 for charcoal, 0.960 for wood burning and 0.994 for their sum. Opposing errors can cancel. Inspect the equality line, signed deviations and MAE. The PMF Deming fit assumes an error variance ratio of one and is descriptive because inputs overlap. HIPS BC versus FTIR EC is a separate optical comparison. ChemSpec carbon here is FTIR-derived. Neither provides independent thermal-optical validation.

Of 296 Addis records, 37 blanks, eight exclusions and six held for review left 245 eligible filters from December 2022 to March 2026. The following projections share reference weights and a 9.85% spectral review limit, the reference residual 95th percentile. This residual is the norm of measured minus reconstructed absorbance divided by the measured norm. It is a different quantity from the search misfit.

| Addis group | Eligible | Recovered within limit | Frozen Wide Huber within limit |
| --- | ---: | ---: | ---: |
| Archive matches | 101 | 96 | 96 |
| Additional | 144 | 134 | 137 |
| All | 245 | 230 | 233 |

Leading factors agreed on 235/245. The additional 144 lack published contributions. Three extra passes give no independent evidence for a preferred source attribution. Earlier fixed-library checks found 93.1% within limit on additional Addis filters, 83.0% in Bishoftu, 70.0% in Delhi, 43.5% in Beijing and 2.4% in Pasadena. Always record the cohort, weighting, limit and active exclusions.

## 3. What transferred across the network

The **Pretoria pilot** trained five factors on 139 of 164 early scans through 2023, keeping the upper 85% by signal, with 13 local blanks, quadratic loss, three starts and 6,000 sweeps. All starts reached a plateau. On 48 later Pretoria filters the median residual was 3.59% locally versus 9.40% with Addis. On the 144 additional Addis filters it was 4.73% with Addis versus 10.05% with Pretoria. The seven-factor Huber sensitivity hit a cap. Keep this pilot distinct from the common network protocol.

The **28-site study** started with 4,392 physical filters. Subtracting 549 blanks, 228 exclusions and 320 held for review left 3,295 prepared. The gallery omits one PM₁₀ filter, leaving 3,294 eligible PM₂.₅ filters. Signed corrected spectra share 1,590 channels. For a comparable baseline each site, including Addis, learned five numbered factors using common reference blank errors, quadratic loss and three starts of up to 6,000 sweeps. These independent libraries lack the Addis mass calibration and source names.

The single split held out the latest 20% at each site, keeping ties together. It used 2,645 earlier filters and 649 later tests. Of 84 starts, 76 reached a plateau. Bandung and Bujumbura selected capped fits. Six of nine Sherbrooke test projections were zero. Ilorin had only two tests. Review signal, blank and instrument history before interpreting extreme cells.

In 678/756 off-diagonal transfers the visiting fit had higher median paired error. The typical penalty was +4.98 percentage points under either weighting. At 30% holdout the reference penalty was +4.81 points and only 27 sites could train. Ilorin had nine earlier filters. SciPy reproduced 36,344 and 52,596 scores respectively with maximum absolute difference below 2 × 10⁻¹⁴. See the [network protocol and research references](pmf-network-transfer.md).

## 4. Repeated time windows and regional candidates

The saved calendars cover October 2022 through September 2026. Data ended in August 2026, leaving the last quarter incomplete. Each model learns from strictly earlier dates. Each target's local and visiting amplitudes are solved on the same later filters. A paired gap is the median of within-filter error differences. All-window summaries weight each available window equally. Shared preparation and overlapping histories limit independence. The procedure tests reconstruction conditional on seeing a spectrum. It does not forecast concentrations.

Sixteen quarters contained 3,023 distinct test filters, with earlier local fits for 2,714. Only 26 sites had repeated local quarterly tests. Bishoftu had one and Ilorin none. Supplemental last-two-date checks do not enter the regional totals. The saved 1, 3, 6 and 12 month runs had 2,826, 2,714, 2,620 and 2,377 locally testable filters respectively. Independent rescoring agreed to within 2 × 10⁻¹⁴ in the recorded window checks.

Seven pairs within 500 km were screened for pooled trials. In a common window each member needed 20 earlier and five test filters. Both local winners and the pooled winner had to converge. Under both scoring weights the screen required median errors ≤15%, fewer than half zero projections, and paired excess ≤2 percentage points for both directions and the pool at each site. A candidate needs at least three eligible windows and 75% passing. A dash means no eligible overlap.

| Site pair | Monthly | Quarterly | Six months | Annual |
| --- | ---: | ---: | ---: | ---: |
| Johannesburg–Pretoria | 11/13 | 7/8 | 5/6 | 3/4 |
| Haifa–Rehovot | 5/7 | 6/6 | 4/4 | 3/3 |
| Delhi–Jaipur | 6/9 | 3/4 | 1/2 | 1/1 |
| Kaohsiung–Taipei | 5/12 | 5/8 | 3/4 | 2/2 |
| Santiago–Talca | 0/9 | 0/4 | 0/2 | 0/1 |
| Seoul–Ulsan | — | 1/2 | 0/1 | 0/1 |
| Addis Ababa–Bishoftu | 1/2 | 0/1 | — | — |

Only Johannesburg–Pretoria met the screen across all four durations. Haifa–Rehovot narrowly missed monthly. Delhi–Jaipur qualified quarterly only. At a one-point tolerance the quarterly counts for these three pairs became 6/8, 5/6 and 2/4. Sparse overlap in Ethiopia warrants more dates. The [temporal protocol](pmf-temporal-validation.md) covers the controls and sensitivity checks.

## 5. Gallery behavior and lessons for the next developer

Keep the gallery theme and shared components. The aim is a compact row of controls that wraps on narrow screens, vertically centered charts, a centered final row in separate panels and short help in popovers. Long inline explanations and native disclosure triangles obscured the data. When testing a layout issue, check a fresh URL as well as a saved view. Saved settings can override defaults.

| Change | Effect |
| --- | --- |
| Peak, normalized area, per mille per channel, or fitted amplitude | Scales the displayed spectra. The first three are independent of the current mixture. Fitted amplitude shows the selected filter's coefficients. |
| Fitted mixture and its units | Hide the right panel to expand the spectra. Units disappear with it. When visible, choose share or µg/m³. Each tick represents the other weighting. A bar selects a factor. |
| Window, spectral regions, layout, height, zoom and legend | Display only. The gap at 2300–2500 cm⁻¹ has no fitted channels and starts shaded. Drag across a measured interval to zoom. Click a legend item to hide it. The expanded plot has its own height control. |
| Blank weights | Select one of two cached amplitude fits. An unchanged peak-scaled shape is expected. Check the fitted mixture, residual, reconstruction or amplitude view to see the effect. |
| Review limit | Change flags only. Use one common limit for a fair comparison. Follow weights links it to the selected weighting and hides the separate choices. Only Custom shows a numeric field. |
| Training settings | Rank, loss, starts, sweep cap, holdout, history, gap and calendar boundaries can require new fits. Check for pending settings. Explicitly run them when no compatible result is saved. |

On this PM₂.₅ cohort the 9.85% reference and 10.40% alternative cutoffs flagged different numbers of filters **within** limit. Under reference weights the counts were 1,616 and 1,762. Under set 43,989 weights they were 1,732 and 1,846. Holding one cutoff fixed separates projection sensitivity from a moving threshold. These counts can change with filters or study version.

The browser prepares weighted solvers for each distinct measured range, caches both projections and runs fits in workers. In an earlier local Chrome trace of the fixed dashboard, weight and limit changes went from about 297 ms to 46 ms per interaction. The worker itself took 181–241 ms in nine runs of that comparison. These timings exclude retraining and describe the earlier benchmark file. Measure a new session separately. Avoid redrawing all plots on hover. Reuse the shared gallery legend, heatmap, scatter, tooltip, modal and range controls. Test a native dialog with a tooltip visible because a portal attached only to the document body can fall behind the dialog.

A shape comparison uses the maximum total cosine similarity across one-to-one assignments. Button order follows the earliest available source library. The legend preserves the fit's actual indices. A site history can change when training data, seed or rotations change. The matching algorithm aligns the display only. Inspect nearly tied matches and the residuals before assigning meaning to a change.

## 6. Files and reproducibility

The private files below are relative to the run directory. Keep spectra, per-filter values, private reports, checksums with identifiers, models and access details outside version control and public builds. The original A100 run has a private Hugging Face archive. The later local gallery study has its own files. A backup of the GPU job alone cannot restore those later libraries. Do not assume every derivative is on a remote service.

| Private path | Purpose |
| --- | --- |
| `README.md`, `results.html`, `audit/` | Original search, settings, candidate tables, GPU and Rust comparison, differing values and job record |
| `output/pdf/` | Search and gallery, transfer, Pretoria, network, Addis and regional reports, plus the crossplots |
| `network/inventory.csv`, `network/sites.csv`, `network/Matrix-28-audit.csv`, `network/Matrix-30-audit.csv` | Cohort and split reconciliation |
| `network/temporal/PMF-study.pmf` | Active 95,228,224-byte private study with the 28 single-split models, the replay and the four repeated calendars with trained shapes |
| `network/temporal/PMF-summaries.pmf`, `network/temporal/Window profiles/` | Earlier summary bundle and separate reloadable calendar files for recreating the combined bundle |
| `network/temporal/cache/`, `network/temporal/pools/`, `network/temporal/verified.log` | Local fit caches, supplemental date checks and independent validation |

The 1, 3, 6 and 12 month schedules reference 666, 272, 153 and 84 fits respectively. They share many identical training histories. The appendix stores 562 distinct individual fits plus 113 pools, or 3,375 five-factor spectral shapes in total. Each calendar was reloaded and rescored before saving. The supplemental two-date checks have separate local cache entries. They do not supply extra monthly windows. The monthly and quarterly schedules have libraries for 28 sites at some point. Six months has 27 and annual has 26. Ilorin had only eight earlier filters at the final six-month cutoff. Ilorin and Bishoftu lacked training data at the last annual cutoff. A five-factor library needs ten earlier filters.

**Save window profiles** before replacing a custom run, refreshing or unloading. A CSV records results. A private `.pmfprofiles` file preserves the actual training cohorts and shapes. Use **Open window profiles** with the same study to restore it. Single splits use **Save private libraries**. Links preserve settings and may include filter pins. Links never contain the private study itself. Static builds require a local file. Keep the development autoload endpoint on loopback.

### Implementation map

| Area | Start with |
| --- | --- |
| Archive and study construction | [Python packer](../src/pmf/gallery.py), [Rust-backed replay exporter](../research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/15_gallery_replay.py), [study preparation commands](pmf-temporal-validation.md#preparing-the-private-study) |
| Gallery controls and shared pins | [PMF charts](../gallery/app/src/charts/pmf), [session](../gallery/app/src/lib/fixedPmfSession.ts), [display controls](../gallery/app/src/components/PmfSpectrumTools.tsx), [profile guide](pmf-profile-library.md) |
| Numeric work and audits | [fixed solve](../gallery/app/src/lib/fixedPmf.ts), [site training](../gallery/app/src/lib/sitePmf.ts), [network](../gallery/app/src/lib/networkPmf.ts), [time windows](../gallery/app/src/lib/temporalPmf.ts), [Addis replay](../gallery/app/src/lib/addisReplay.ts) |
| Saved window libraries and comparisons | [bundle script](../gallery/app/scripts/bundle-pmf-windows.mjs), [archive validation](../gallery/app/src/lib/pmfArchive.ts), [shape matching](../gallery/app/src/lib/pmfCompare.ts), [comparison view](../gallery/app/src/charts/pmf/ProfilePair.tsx) |

Follow [AGENTS.md](../AGENTS.md) for the environment and conventions. From the repository root, the main checks for this work are below. A full research data check needs the local exports. Never edit generated public data by hand.

```sh
uv run aeth doctor
uv run python -m pytest -q tests/test_pmf*.py tests/test_gallery_rebuild.py
uv run aeth gallery check --profile source
uv run aeth gallery check-public
# With the complete research exports
uv run aeth gallery check
```

In `gallery/app` run `npm run build` and `npm run test:source`. With the built gallery preview on the configured test port, run the browser regression group.

```sh
npx playwright test tests/fixed-pmf.spec.ts tests/linked-legends.spec.ts \
  tests/aeronet-spectrum.spec.ts tests/pmf-residual-biomass.spec.ts \
  tests/frame-controls.spec.ts tests/chart-centering.spec.ts
```

For a real-data smoke test open the private file in the production preview. Compare Addis with Pretoria, choose factor 3 in July 2025, open a diagonal history and check the annual Ilorin–Bishoftu missing case. Confirm that no file leaves the browser. Verify fixed profile zoom, legend, heights, fitted mixture, limits, responsive widths, reloads and pin propagation. The private run uses extra generated gallery fixtures for some unrelated chart tests. A source-only pass alone does not test those assets.

## 7. Next investigation

1. Freeze a Johannesburg–Pretoria candidate before looking at fresh dates. Compare both independent libraries, a size-balanced pool and the current unbalanced pool on identical new filters. Report both directions, paired differences, zero fits, counts and uncertainty by date block.
2. Keep Haifa–Rehovot as a sensitivity case. Check monthly failures and sampling imbalance. Collect more overlap for sparse pairs. Preserve all independent site versions.
3. Examine the ten changed Addis leading factors and the six weak Sherbrooke projections. Check blanks, instrument periods and signed residual bands. Retain the original flags. Review capped solutions with more starts, rank sensitivity and rotational uncertainty.
4. Check independent tracers and local source knowledge before giving names to numbered factors. Review held-out mass calibration separately. Preserve the original archive, preparation version, eligibility rules, weights, settings, diagnostics and study digest with each comparison.
