# PMF profile library and transfer checks

Open **Charts → PMF sources → Advanced dashboard**. The mass-calibrated library contains the five recovered Addis Ababa organic matter profiles. The site comparison can also learn independent, numbered spectral factors. The browser fits new amplitudes for every eligible scan under both blank weightings and caches the results in memory. Changing the weights selects the other fit. A low residual alone cannot identify a local source.

Use **Published PMF vs Recreated PMF** for the [archive comparison, crossplots and replay settings](pmf-temporal-validation.md#presenting-the-addis-comparison).

For independent libraries at every site, use **Network heatmap**. The
[network transfer protocol](pmf-network-transfer.md) explains the split,
model diagnostics, browser controls, research precedents and private exports.

## Inspect spectra

Open **Spectral regions** on a plot or its expanded panel. Both views use the same display settings. Only bands that intersect the visible range appear. Select **Highlight** to shade a band, **Exclude** to hide part of the trace, or **Off** to undo the change. Use **Custom range** for other bounds. **Clear regions** resets selections across windows.

The PMF grid skips 2300–2500 cm⁻¹. The gap stays empty so the chart cannot imply a fitted value there. **Shade the PMF gap** starts on. Turn it off for an unshaded gap, or choose **4000–2500** or **2300–1520** to examine one side. The spectral display settings leave the model, fitted contributions and residual scores unchanged.

Choose a named **Window** with its bounds in cm⁻¹ or drag horizontally over a measured region. **Reset zoom** returns to that window. Select a legend entry to hide or restore the corresponding trace. **Show all traces** clears hidden traces. Drag or type **Height** (150–1,000 px) or choose **Auto height**. The card and expanded plot remember their heights separately. Switch off **Fitted mixture** for full-width profiles. Its display units only appear while the bars are visible. A bar isolates its factor and the tick shows the other weighting.

## Reproduce a comparison

1. Open a private bundle. Use **PMF site** for one site or **All sites in file** for a network comparison. Check the dates, exclusions and seasons in **Samples**. Filters match by physical ID. The gallery reports any discrepancy between scan and gallery dates.
2. Under **How well do the profiles transfer?**, select **Outside reference**. This excludes the filters used to recover the shapes, even within Addis. Choose **Outside Addis** to pool only other sites. The pooled result counts filters, so high-volume sites contribute more.
3. Start with **Reference** weights and the **Reference** residual limit. A bar shows the fraction within the limit. Its tick shows the other fit under the same cutoff. Select a bar to inspect the two curves for that site. Click a point on either curve to apply its cutoff. The active weighting stays fixed.
4. Choose **Next changed filter** to inspect a case where the two weightings disagree on the review flag. Compare measured and reconstructed absorbance and the signed residual. Use **By band** in the map to inspect a filter near the median error share in that band.
5. Use **Save or restore view** to save the selection and model ID in this browser. For a new session reopen the private bundle. **Add bundle** keeps compatible versions available during the session. A warning indicates a version mismatch. Use **Unload all** to clear the session files.
6. **Site comparison CSV** exports aggregate counts for the sites shown in the bars. **Private contributions CSV** includes individual IDs, residuals, masses and shares for the selected curve. Keep this download private. A saved view may include filter IDs. It does not contain spectra.

| Control | Effect |
| --- | --- |
| Peak, normalized area, fitted amplitude, per mille per channel | Display only. Area uses trapezoids over the two measured regions, skipping the CO₂ gap. Amplitude multiplies each profile by its coefficient. |
| Share or µg/m³ | Display only. Shares use the total of five fitted organic matter masses and remain undefined at zero mass. |
| Spectral window, mask, layout and focus | Display only. The residual calculation uses the full fitted grid. |
| Review limit and Follow weights | Review flags only. Use either stored 95th percentile as a common limit, or select Custom to enter a percentage. Follow weights uses the active fit’s own limit and hides the independent selector. Older links with Own limit enable this toggle. |
| Blank weights | Selects the fit using the corresponding blank standard errors. Set 43,989 is a sensitivity case. The original blanks remain unknown. |
| Active bundle | Recomputes contributions locally. The version ID covers names, conversion factors, blank lists, thresholds, grid, profiles and uncertainty arrays. The ID stays constant when only the sample batch changes. |

The relative residual is the Euclidean norm of measured minus fitted absorbance divided by the measured norm. Each band cell shows the median of individual filters' squared errors in that band divided by their full-grid squared errors. Wider bands cover more channels. The four windows cover only part of the grid, so the columns need not sum to 100%. A perfect fit has no error share. A flat scan has an undefined relative residual and stays in the review denominator.

## Fit and compare local profiles in the browser

Choose **Compare site profiles** under **Advanced dashboard**. That chart is also available from the Dashboard. Its training controls operate on the eligible scans in the entire private file. The gallery’s Samples selection controls which test results you see.

1. Choose a training site and final training year. To test Pretoria, select **Pretoria · ZAPR** through **2023**. The available data begin in April 2022. The independent test at that site uses all eligible scans from 2024 onward. Other sites can be used for transfer tests. Training never uses archived Addis reference filters.
2. Choose **5** for a comparison with equal numbers of factors. **7** explores the factor count used in the Pretoria study. **2** explores a lower rank. A two-factor fit differs from combining seven factors into two source groups.
3. **Upper 85%** screens the early training set using the 15th percentile of the sum of positive absorbance in the open intervals 1650–1800 and 2800–3000 cm⁻¹. The threshold uses only training dates. The fit retains signed observations. The alternative uses all eligible training scans. The whole early cohort, including screened scans, stays out of the test.
4. **13 Pretoria blanks** uses per-channel sample standard deviation divided by the square root of 13 after interpolation onto the covered Addis grid. Following the local exploratory check, this pool uses the last 13 field blanks in processed scan order across the available batch. They can include later blank measurements. The time split is on ambient filters and does not simulate prospective blank availability. **Addis** uses reference errors. Other sites currently use Addis errors.
5. Choose quadratic or Huber loss (threshold 4 in uncertainty units), one or three starts and a maximum of 600 or 6,000 sweeps. **Fit site profiles** runs in background workers. **Cancel fit** keeps the last complete result. Three starts use seeds 1, 10 and 100 and run concurrently where supported. The lowest training loss selects the result. The stopping rule requires three consecutive ten-sweep intervals with relative objective change below one part per million. A plateau is a local numerical diagnostic. Check **Training diagnostics** for capped runs.
6. **Score both with** selects one of the two Addis error vectors for both libraries. Every pair uses weighted nonnegative least squares over the same covered channels and the same unweighted residual definition. The original Addis limit is a shared comparison threshold. Test pairs exclude flat scans, archived reference filters, the full early training period and grids with less than 98% common coverage. These counts can differ from the Addis-only transfer chart.
7. **Test all sites** selects all available sites while preserving date, exclusion and season filters. Choose a bar to pin a paired filter. Compare its spectra or residuals, view the local profiles, or open **Compare residuals** to plot matched errors. The paired residual fields remain available in other chart pickers while the fit is loaded. The numbered factors have no calibrated organic mass conversion or source names.
8. **Save private model** downloads numerical profiles, training IDs, errors, parameters and diagnostics. **Open model** verifies the reference, grid and content digest and scores a new compatible batch. A saved gallery view stores settings separately from these arrays. **Comparison CSV** exports aggregate counts and model identifiers. Keep the model file private and outside the repository.

To include the Pretoria error pool, pass `--pretoria` when creating a gallery bundle with `python -m src.pmf.gallery` and include the prepared ZAPR directory. Optionally add `--site-model "$PRIVATE_MODEL"` to carry a previously saved fit. **Use saved fit** then scores it without relearning profiles. The query parameter `localpmf.saved=1` opens that saved comparison directly. No URL starts training. Existing fixed bundles remain compatible.

## Which studies can inform a model?

| Location | Evidence | Use |
| --- | --- | --- |
| Addis Ababa | [Anwar, UC Davis dissertation, chapter 2](https://escholarship.org/uc/item/0nm8n2xr) | Compare the recovered spectra with the archived shapes and test on additional filters. |
| Pretoria | [Anwar et al., 2026](https://doi.org/10.1007/s44408-026-00172-9) and [chapter 1 methods](https://escholarship.org/content/qt0nm8n2xr/qt0nm8n2xr.pdf) | Direct SPARTAN FTIR precedent. The dissertation reports 106 samples for the fit and 13 blanks. Preserve all seven factors before comparing the two broader source groups. |
| Pasadena | [Guzman-Morales et al., 2014](https://doi.org/10.1016/j.atmosenv.2013.08.047) | The CalNex campaign supplies FTIR comparisons in the C–H region. Check sampler, substrate, dates and grid before transfer to JPL. |
| Delhi | [Bhandari et al., 2020](https://acp.copernicus.org/articles/20/735/2020/) | Seasonal comparison from an aerosol chemical speciation monitor. Its mass-to-charge channels cannot be substituted for infrared wavenumbers. |
| Beijing | [Tong et al., 2021](https://acp.copernicus.org/articles/21/9859/2021/) | Compare winter combustion and secondary aerosol hypotheses using independent tracers. The factors use mass spectra. |
| Dhaka | [Liu et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11020157/) | Compare SPARTAN elemental measurements for matched samples. The study examines lead and zinc using elemental composition. |
| Bishoftu | [SPARTAN station record](https://www.spartan-network.org/bishoftu-ethiopia) | A site for transfer checks. The network heatmap tests a numerical fit. Source assignments remain unverified. |

For broader checks, compare elemental dust patterns with the [25-site SPARTAN study](https://gmd.copernicus.org/articles/18/6767/2025/) and regional source patterns with [Weagle et al., 2018](https://doi.org/10.1021/acs.est.8b01658). These studies address different measurements and sampling periods.

## Before adding a new model family

Collect the machine-readable profile matrix, wavenumber grid, baseline and mask definitions, blank uncertainties, factor-to-mass conversions, volume units, training IDs, reference residuals and source interpretation evidence. Confirm reuse terms. Preserve the original files and version the conversion separately. Match the training filters before testing on independent batches and compare residual patterns by instrument, season and lot. Check local tracers and sensitivity to blank choices.

The local fit can compare seven spectral factors. A validated Pretoria source library still needs the original numerical reference and factor-specific mass coefficients. Do not force those seven factors into the five Addis names. The repository's [exploratory Pretoria check](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md) uses a different cohort. The available local record starts in April 2022, while the study began in April 2021.
