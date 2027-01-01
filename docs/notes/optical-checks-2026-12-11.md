# How well does HIPS predict a new filter?

[Explore the 17 figures](https://projects.ahmadjalil.com/aethmodular-gallery/#tab=meeting&meeting=optical-checks-20261211) · [Seasonal carbon analysis](seasonal-carbon-2026-12-11.md)

## A correction helps in Addis, with limited evidence for a particular ceiling

Each filter has measured HIPS depth τ and matched optical black carbon concentration C. We used L = C × sampled volume as the comparison loading in µg. Each year-month of sampling starts took a turn as the test set. For each site and response curve, the other months estimated one multiplicative scale. There was no offset. The shapes were fixed before the prediction step. The comparison uses every filter for each shape.

| Site | Filters | Months | Uncorrected | 1.90 | 2.26 | 2.60 | White α = 10 | Months improved at 2.26 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Addis Ababa | 168 | 21 | 19.5% | 13.0% | 10.8% | 12.0% | 12.0% | 18 |
| Delhi | 24 | 3 | 11.5% | 12.7% | 8.6% | 7.7% | 8.0% | 3 |
| Beijing | 54 | 9 | 30.9% | 28.1% | 29.2% | 29.3% | 29.7% | 7 |
| Pasadena | 47 | 6 | 11.2% | 13.2% | 13.0% | 12.9% | 12.4% | 1 |

**How to read the percentages.** Set x to measured τ, the inverse τ/(1 − τ/τ∞) or the inverse White two-zone response at screen fraction 0.638. Predict L as x × exp(median training log(L/x)). The table reports 100 × [exp(median |log(predicted/observed)|) − 1]. A factor of two in either direction scores 100%. Month wins use mean absolute log error on that month's filters. The gallery also shows transformed means, 90th percentiles and individual signed errors.

The forward fit near 1.90 describes how depth changes with loading. Predicting loading from measured depth penalizes the amplified error of a steep inverse. In Addis the best grid point changes from 2.15 for the median to 2.35 for the mean. White and 2.26 both give a 14.3% gap on the mean-log criterion. These results support sensitivity analysis across plausible curves. The grid reused the test folds and earlier work informed the scenarios, so a fresh campaign would be needed to validate a selected ceiling.

**Coverage limits.** The primary comparisons use matched infrared windows in Addis and Pasadena and legacy daily instrument summaries for Delhi and Beijing. Different windows, possible instrument errors and sampled volume enter the comparison. Aethalometer BC supplies an optical comparator independent of FTIR. Thermal EC would answer a different question. No Addis pair is below τ = 0.45 and no Pasadena pair is above 0.30. In [0.30, 0.35) there are five Beijing pairs and one Delhi pair. Keep any cutoff explicitly tied to an assumed loss tolerance.

## Site chemistry predicts some departures, with clear counterexamples

For each site, take the existing HIPS versus FTIR EC exponent b minus the loading model prediction. More negative differences mean more bending. Join site medians of individual chemical concentrations divided by PM₂.₅ on current screened filters with positive FTIR EC and PM₂.₅. Counts vary by assay. The network exponents are fixed estimates from the earlier analysis. In the larger set, CAHA has 89 eligible current filters versus 95 for the stored exponent.

For the 12 sites where the 95% interval for b is narrower than 0.60, sulfate ion and XRF sulfur have rank correlations of 0.85 and 0.87 with the exponent gap. Adjusting both sets of ranks for site median optical depth gives 0.85 and 0.87. Across all 23 sites the unadjusted figures are 0.80 and 0.77. The two assays are related and do not constitute independent replications.

When each of the 12 sites is omitted in turn, a line fit to sulfate share in the other 11 reduces mean absolute error from 0.130 to 0.078 relative to their mean. It improves 9 sites. **Delhi, Kaohsiung and Beijing get worse.** With Addis omitted, the sulfate line predicts −0.115, close to the observed −0.105. These comparisons weight each site equally. The same network motivated the hypothesis, so omission tests sensitivity within that network.

Across 166 individual Addis filters, correlate depth ranks with chemistry ranks after regressing both on calendar month indicators, loading rank and five weather ranks. Sulfate share gives −0.16 and sulfate concentration gives 0.01. Iron gives 0.37, falling to 0.18 after also accounting for PM₂.₅ and volume. A site exponent and a filter depth are different outcomes. A direct mechanism for sulfate remains open.

## The PMF comparison separates two useful patterns

We matched 88 of the 102 historical 2023 positive matrix factorization (PMF) filters by physical ID and sampling date. All controls and tracers use the same 88. Rank controls include calendar month, ERA5 temperature, humidity, rain, wind speed and mixing height. The final adjustment adds PM₂.₅. The gallery recalculates ranks and refits controls after omitting each month. The omission ranges describe sensitivity to the observed months. PMF shares are shares of organic matter (K_F over the five factors' total, as the PMF paper reports them); the table was recalculated on 23 December 2026 from the normalized GF amplitudes used before, which moved no correlation in it by more than 0.03.

| PMF quantity | Comparator | Month and weather ρ | Range omitting a month |
| --- | --- | ---: | ---: |
| Charcoal share | Aethalometer BC | 0.56 | 0.51–0.61 |
| Charcoal share | Ionic potassium | 0.43 | 0.37–0.53 |
| Charcoal / (wood + charcoal) | Aethalometer BC | 0.48 | 0.43–0.52 |
| Wood + charcoal | FTIR OC / PM₂.₅ | 0.79 | 0.77–0.80 |
| Fossil fuel share | Sulfate ion | 0.81 | 0.76–0.86 |

The charcoal–BC correlation falls from 0.77 pooled to 0.47 with all controls. The fossil fuel–sulfate correlation is 0.84 with all controls. This supports investigating both combustion and secondary aerosol. Chemical tracers and optical BC are not unique to a fuel. Shares compete, wood plus charcoal can be small, FTIR estimates share spectral information with PMF, and many related associations were examined. Keep the factor names provisional.

## A useful next experiment

With a ceiling of 2.2596 and a 20% fractional loss limit, 2 of 71 Kiremt filters pass at 3.6 m³ and 33 at 1.8 m³. To reach at least 80% of those observed windows, the replay gives 1.25 m³ rounded down to hundredths. The same calculation gives 0.77 and 1.71 m³ at ceilings 1.90 and 2.60. Those limits assume identical air and unchanged deposit geometry. Test concurrent filters at multiple volumes in the same air, vary sampling duration or flow only within validated sampler limits, and compare blanks, detection limits, independent EC and filter images. The goal is to distinguish optical loss from composition and sampling effects before selecting a volume.

## Reproduction

Use the gallery's public data snapshot and the standard project environment. The [exporter](../../gallery/data/export_meeting_20261211_checks.py) reads the seasonal cohorts, SPARTAN reference, network exponents and primary aethalometer pairs. The [analysis](../../research/ftir_hips_chem/scripts/optical_checks.py) applies the existing exclusions and checks ID, date and optical-depth agreement. No unpublished PMF fits are needed.

~~~sh
uv run aeth gallery rebuild --only optical-checks
uv run --with pytest python -m pytest -q tests/test_optical_checks.py tests/test_seasonal_carbon.py
uv run aeth gallery check --profile public
cd gallery/app
npm run build
npx playwright test tests/optical-checks.spec.ts tests/hover-equations.spec.ts tests/seasonal-carbon.spec.ts --reporter=list
~~~
