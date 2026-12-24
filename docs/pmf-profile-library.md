# PMF profile library and transfer checks

Open **Charts → PMF sources → Advanced dashboard**. The active family is the five recovered Addis Ababa organic matter profiles. The browser fits new amplitudes for every eligible scan under both blank weightings and caches the results in memory. Changing the weights selects the other fit. A low residual alone cannot identify a local source.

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
| Reference, alternative, own or custom limit | Review flags only. Reference and alternative use their respective stored 95th percentiles. Own follows the active weighting. |
| Blank weights | Selects the fit using the corresponding blank standard errors. Set 43,989 is a sensitivity case. The original blanks remain unknown. |
| Active bundle | Recomputes contributions locally. The version ID covers names, conversion factors, blank lists, thresholds, grid, profiles and uncertainty arrays. The ID stays constant when only the sample batch changes. |

The relative residual is the Euclidean norm of measured minus fitted absorbance divided by the measured norm. Each band cell shows the median of individual filters' squared errors in that band divided by their full-grid squared errors. Wider bands cover more channels. The four windows cover only part of the grid, so the columns need not sum to 100%. A perfect fit has no error share. A flat scan has an undefined relative residual and stays in the review denominator.

## Which studies can inform a model?

| Location | Evidence | Use |
| --- | --- | --- |
| Addis Ababa | [Anwar, UC Davis dissertation, chapter 2](https://escholarship.org/uc/item/0nm8n2xr) | Compare the recovered spectra with the archived shapes and test on additional filters. |
| Pretoria | [Anwar et al., 2026](https://doi.org/10.1007/s44408-026-00172-9) and [chapter 1 methods](https://escholarship.org/content/qt0nm8n2xr/qt0nm8n2xr.pdf) | Direct SPARTAN FTIR precedent. The dissertation reports 106 samples for the fit and 13 blanks. Preserve all seven factors before comparing the two broader source groups. |
| Pasadena | [Guzman-Morales et al., 2014](https://doi.org/10.1016/j.atmosenv.2013.08.047) | The CalNex campaign supplies FTIR comparisons in the C–H region. Check sampler, substrate, dates and grid before transfer to JPL. |
| Delhi | [Bhandari et al., 2020](https://acp.copernicus.org/articles/20/735/2020/) | Seasonal comparison from an aerosol chemical speciation monitor. Its mass-to-charge channels cannot be substituted for infrared wavenumbers. |
| Beijing | [Tong et al., 2021](https://acp.copernicus.org/articles/21/9859/2021/) | Compare winter combustion and secondary aerosol hypotheses using independent tracers. The factors use mass spectra. |
| Dhaka | [Liu et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11020157/) | Compare SPARTAN elemental measurements for matched samples. The study examines lead and zinc using elemental composition. |
| Bishoftu | [SPARTAN station record](https://www.spartan-network.org/bishoftu-ethiopia) | A site for transfer checks. A local numerical FTIR solution has yet to be verified. |

For broader checks, compare elemental dust patterns with the [25-site SPARTAN study](https://gmd.copernicus.org/articles/18/6767/2025/) and regional source patterns with [Weagle et al., 2018](https://doi.org/10.1021/acs.est.8b01658). These studies address different measurements and sampling periods.

## Before adding a new model family

Collect the machine-readable profile matrix, wavenumber grid, baseline and mask definitions, blank uncertainties, factor-to-mass conversions, volume units, training IDs, reference residuals and source interpretation evidence. Confirm reuse terms. Preserve the original files and version the conversion separately. Match the training filters before testing on independent batches and compare residual patterns by instrument, season and lot. Check local tracers and sensitivity to blank choices.

The current bundle reader accepts the five-profile Addis family. A seven-factor Pretoria solution needs a separate factor schema, matching mass coefficients and validated scoring. Do not force those seven factors into the five Addis names. The repository's [exploratory Pretoria check](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md) uses a different cohort. The available local record starts in April 2022, while the study began in April 2021.
