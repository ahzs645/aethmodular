# Ways to analyze the FTIR spectra: what we have, what was tested, what it told us

28 December 2026. Tests use the 245 public Addis filters and 37 field blanks. Numbers and code:
[spectral_methods_20261228.ipynb](../research/ftir_hips_chem/spectral_methods_20261228.ipynb) and
[spectral_methods.py](../research/ftir_hips_chem/scripts/spectral_methods.py). Scores are on months the method had not seen.

## Already in the gallery or notebooks

| Method | Question | Where | Main limit |
|---|---|---|---|
| Baselines: AIRSpec, VIBES, blank shapes | What is Teflon and what is sample? | Baseline pages | They differ on the broad background that black carbon also makes |
| PLS calibration, factor sweep, VIP | How much EC or OC is there? | Calibration, Meetings | Addis is unlike the training filters; the result depends on the number of factors |
| Spectral analogs, T² and Q | Which training filters look like Addis? | Research, Satoshi pages | Few IMPROVE filters look like Addis |
| Functional group areas | How much C–H, O–H, COOH, C=O? | Functional groups | Depends on the laboratory calibration |
| Random forest on seasons | Which bands separate the seasons? | Research | Filter lot and season overlap |
| PMF, 4 to 6 and more factors | Which patterns add up to the spectra? | PMF | Four factors repeat, five do not |
| Laboratory smoke match, lignin peak | Is there wood smoke? | Wood smoke | Aging changes the smoke |
| Similarity map, ordered spectra | Which filters are alike? | Every filter | Two directions keep about 90 % of the differences |

## Tested now

| Method | Result | Verdict |
|---|---|---|
| Sum of measured ingredients | Chemistry alone predicts 70 % of the differences between filters; total mass alone predicts none. The shapes that come out are ammonium sulfate, clay dust and organic matter | Added to the gallery |
| The same split of the PMF factors | Fossil Fuel Combustion is about 93 % ammonium sulfate, Sea Salt Mixed about 74 % dust, Polluted Marine about half sulfate. Wood Burning is organic matter plus what follows potassium. Charcoal is a mixture | Added to the gallery |
| One window at a time | Beyond PM2.5 mass and filter lot: dust 0.87, ammonium 0.83, sulfate 0.69, black carbon 0.48, nitrate 0.39, lead 0.27, copper 0 | Added to the gallery |
| Bands left after ordinary dust | Calcium leaves the bands of gypsum; nitrate leaves its own three bands | Added to the gallery for all 28 sites |
| Second derivative | 44 narrow bands stand clear of the blanks and repeat. For prediction it is no better than the raw spectrum | Use it to find bands |
| Raw, VIBES or AIRSpec for prediction inside Addis | About equal for dust, sulfate and ammonium. Raw and VIBES keep more on black carbon (0.89 and 0.92 against 0.87) and zinc. Nitrate needs the range under 1430 cm⁻¹ (0.63 against 0.44) | Do not cut the range for nitrate |
| Look-alike filters from another time | Ammonium differs 0.36 times as much as between random filters, sulfate 0.46, silicon 0.49, potassium 0.87, lead 0.89 | Similar spectra do not promise similar potassium or metals |
| Archetypes | Four parts repeat (0.91), five less so (0.73), six do not (0.23) | Agrees with PMF on four |
| ICA, MCR-ALS | Weakest part at four: 0.42 and 0.67, against 0.94 for the PMF-like split | Not better than PMF |
| k-means groups | Two groups repeat (0.94), but a smooth cloud gives 0.77. More groups: 0.62 to 0.70 against about 0.5 | Mostly a continuum, not types of air |
| Two-dimensional correlation | 93 % of the map is already in the similarity map; the order map depends on how filters are sorted | Skip |

## Gypsum

- **Evidence.** Bands at 3544, 3404, 2112 and 1622 cm⁻¹ rise together at Addis (rank correlation with the first: 0.83, 0.70 for 3404 and 2112).
  The band is strongest at Abu Dhabi, Addis and Bishoftu, and absent at Halifax, Melbourne and Pretoria. It follows calcium at
  Abu Dhabi (0.79), Bishoftu (0.87), Rehovot (0.79) and Haifa (0.83), and less at Addis (0.52). Reference bands:
  [gypsum from slag](https://medcraveonline.com/MSEIJ/an-infrared-and-raman-spectroscopic-study-of-yellow-gypsum-synthesized-from-ld-slag-fines.html).
- **Season.** At Addis it is clear on 94 % of filters from October to May and on 30 % from June to September. The July to September
  medians are not above zero, while calcium stays about the same.
- **Amounts.** In the dry months the band comes with calcium and sulfate in a ratio of 1.8 (0.9 to 3.9); gypsum has 2.4.
- **Against it.** Over the whole year the band does not follow sulfate beyond ammonium (−0.07; 0.29 in the dry months).
- **Open.** Gypsum may form on the filter from acidic sulfate and calcium carbonate. X-ray diffraction on one or two strong
  filters (ETAD-0277, ETAD-0317) would settle that the mineral is there; it would not say where it formed.

An earlier note already named gypsum bands in the Sea Salt Mixed factor
([PMF notes](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md)). This is the first test on single filters.

## Checks that changed an answer

- Manganese seemed readable from the Teflon band (0.64). With the filter lot known, that falls to 0.36: the band showed the lot.
- Reading a narrow band at uneven points let the background slope in and made the blank scatter three times larger.

## Not tested

- Peak fitting of the whole spectrum with many Gaussians, because the published functional group method already does it with
  laboratory standards. Neural networks, because 245 filters are too few. A calibrated gypsum mass, because there is no standard.
