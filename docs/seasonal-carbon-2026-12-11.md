# Seasonal carbon in Addis Ababa

[Open the Dec 11 gallery page](https://projects.ahmadjalil.com/aethmodular-gallery/#tab=meeting&meeting=seasonal-carbon-20261211)

## What changes

The Addis filters collected during Kiremt contained more carbon per cubic metre of air and more carbon per gram of measured PM₂.₅. Both elemental carbon (EC) and organic carbon (OC) contributed. Their ratio changed little between Bega and Kiremt.

| Season | Filters | PM₂.₅ | FTIR EC | FTIR OC | EC share | OC share | Total carbon share | OC / EC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bega, Oct–Jan | 87 | 18.33 | 3.06 | 4.34 | 17.8% | 24.6% | 42.5% | 1.38 |
| Belg, Feb–May | 89 | 19.49 | 3.91 | 5.01 | 21.4% | 27.5% | 48.4% | 1.32 |
| Kiremt, Jun–Sep | 70 | 29.84 | 7.12 | 9.54 | 23.8% | 32.2% | 56.4% | 1.36 |

Concentrations are in µg/m³. Each cell is a median. Compute every share on each filter first, including (EC + OC) / PM₂.₅ for total carbon. Separate medians need not add up. OC counts carbon alone, while organic matter also includes other elements.

The 246 matched filters cover 7 December 2022 through 1 March 2026. The gallery uses its February-in-Belg calendar. The record is uneven. Only six filters represent Kiremt 2025 and none represent Kiremt 2026. All 70 paired Kiremt filters came from lot 251. In that lot alone, the EC and OC shares rise by 23% and 22% relative to Bega. Across all lots the corresponding increases are 34% and 31%. Season, lot and year overlap too much to attribute that difference to the lot.

## Weather

The clearest weather relationship occurs in Belg. The table gives correlations of humidity with the two carbon fractions after removing each calendar month's mean rank separately by year, within each season.

| Season | EC share | OC share |
| --- | ---: | ---: |
| Bega | 0.05 | 0.09 |
| Belg | 0.55 | 0.63 |
| Kiremt | 0.43 | 0.26 |

Moving February into the dry season gives 0.52 and 0.66 for the remaining Belg filters. On 188 filters with complete observations at Bole airport, the within-season-and-year humidity correlations are 0.62 and 0.63 using the station and 0.58 and 0.61 using ERA5. These checks use the same filters for both weather products.

The ERA5 median boundary-layer height falls from 658 m in Bega to 406 m in Kiremt. Multiplying each concentration by its filter's mixing height gives a rough column mass under uniform mixing. The median product rises by about 2% for PM₂.₅, 44% for EC and 41% for OC. A shared dilution factor cancels in the carbon fractions. The results leave room for changes in source mixture, removal and measurement response. The product cannot estimate emissions over complex terrain.

## Historical positive matrix factorization

The 102 filters from 2023 have five factor shares of organic matter (each factor's K_F over the filter's total, as the PMF paper reports them). The median share assigned to the provisional charcoal factor rises from 9.3% in Bega to 23.6% in Belg and 38.6% in Kiremt. The wood-burning median is highest in Belg (28.5%, against 25.2% in Kiremt). These percentages describe the modeled organic matter. They cannot be read as charcoal's contribution to PM₂.₅.

| Adjustment on the same 102 filters | Charcoal vs EC share | Charcoal vs OC share |
| --- | ---: | ---: |
| Pooled | 0.58 | 0.67 |
| Season within October–September cycle | 0.52 | 0.59 |
| Season within cycle and weather | 0.37 | 0.46 |
| Month within year and weather | 0.30 | 0.42 |

With the last adjustment, omitting one whole month at a time gives 0.25–0.36 for EC and 0.36–0.45 for OC. The charcoal relationship survives every omission. The corresponding full-sample correlations with the wood-burning share are 0.01 and 0.15. Shares compete because they sum to one. In addition, both the source model and the carbon estimates use FTIR information. Independent source tracers and matched thermal EC would help distinguish a combustion signal from a shared spectral response.

This section was recalculated on 23 December 2026. The 11 December version used the normalized GF amplitudes, which are not shares of mass. It gave charcoal medians of 4.1%, 13.6% and 23.5%, a largest wood-burning share in Kiremt, and last-row correlations of 0.32 and 0.46 for charcoal and 0.11 and 0.32 for wood burning. The charcoal result holds on both; the wood-burning one does not.

## Reproduce the comparisons

Run from the repository root with the gallery exports available.

```sh
uv sync --frozen --extra vibes
uv run --no-sync aeth gallery rebuild --only seasonal-carbon
uv run --no-sync aeth gallery rebuild --only research-seasonal-carbon
uv run --no-sync pytest -q tests/test_seasonal_carbon.py
```

- The public step reads the SPARTAN reference and map, historical PMF, ETAD sampling windows and weather index, the HIPS response and the Nov 16 VIBES settings export. It reuses the gallery's network exclusions and the IMPROVE response scenarios. HIPS covers 247 filters. One has neither paired carbon nor PM₂.₅. Of the 246 pairs, 232 have direct absorption and 14 use the public HIPS BC conversion. No thermal EC reference is available for these Addis filters.
- The separate Research step needs the saved robust Addis Python PMF export. Its five amplitudes come from one fit. The historical overlap and additional filters contributed to that fit. Comparisons between the two groups test consistency only. The generated comparison stays out of the public release. Find chart 7b under Research diagnostics → Python PMF.
- Base filter IDs must be unique and sampling dates must agree. Weather uses filter-window averages. ERA5 is from the Copernicus Climate Change Service via Open-Meteo. Bole station observations are from Meteostat. See [SPARTAN](https://www.spartan-network.org/) for data use and [IMPROVE data advisories](http://vista.cira.colostate.edu/IMPROVE/Data/QA_QC/Advisory.htm) and Malm et al. (1994) for network context.
- Pooled results use Spearman correlations with average ranks for ties. Adjusted results correlate residuals from fitting both sets of ranks to season-by-cycle or month-by-year indicators. Weather adjustment adds the ranks of precipitation, humidity, wind speed, temperature and boundary-layer height to both fits. Single-month groups contribute zero residual variation. The omission checks recalculate ranks and controls after each omission. Their ranges describe sensitivity and carry no confidence level.
- The HIPS scenarios assume the same air sampled at another volume. In the central scenario 33 of 71 Kiremt filters pass the proposed 20% loss screen at 1.8 m³, compared with 2 of 71 at 3.6 m³. A side-by-side volume experiment would test this prediction. HIPS measures absorption and its absolute conversion to Addis EC remains uncertain.
