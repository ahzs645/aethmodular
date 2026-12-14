# HIPS paper · Comparing sampler conditions and the Addis mesh hypothesis

The [interactive comparison](https://projects.ahmadjalil.com/aethmodular-gallery/?paper.conditions=Actual+network&paper.screen=SPARTAN#tab=hips-loading&xp=hips-paper) is in the first figure of the paper walkthrough. The figure uses frozen aggregates. Gallery-wide filter picks leave this cohort unchanged.

## Two experiments

The upper plot holds air absorption fixed and varies sampled volume. The network preset compares a hypothetical 6 h sample with a 24 h sample of the same air. The equal preset starts at 1.80 and 7.20 m³ over 3.53 cm². A drop between these volumes is a model prediction. No simultaneous 6 h and 24 h pair is required by the field analysis below.

The lower plot holds the second volume fixed within each simulation, and varies reference concentration. The solid curve follows the selected mode. Both curves use the same multiplier within each network. For the plot only, choose the multiplier that gives mean zero log residual in the lowest third of reference concentrations with default network geometry and a nominal 24 h volume. Leave it fixed as the reader changes assumptions. The two SPARTAN volumes are almost identical at default settings, so the two curves almost coincide.

| Sampler | Flow (L/min) | Area (cm²) | 24 h volume (m³) | Open fraction h | Contrast α |
|---|---:|---:|---:|---:|---:|
| IMPROVE | 22.8 | 3.53 | 32.832 | 0.638 | 10 |
| Standard CSN | 6.7 | 11.86 | 9.648 | 0.283 | 1 |
| SPARTAN at Addis | 5.05 | 3.53 | 7.272 | 0.81 | 10 |

[White et al. (2025)](https://doi.org/10.1080/10962247.2024.2442634), Table 2 and Figures 7 and 13, motivate the US settings. A nearly even CSN deposit motivates the limiting case α = 1. Addis flow is the median volume of 233 filters divided by 24 hours. The assumed open fraction is informed by a [Bujumbura photograph](https://doi.org/10.5194/amt-19-7933-2026-supplement), Fig. S7. No measurement establishes area fraction or contrast at Addis. α = 10 transfers a suggested IMPROVE contrast for a sensitivity test. Airflow sets volume. There is no calibrated function mapping flow to α.

## Field points

- The US panels use the same 2,350 positive collocations in Birmingham, Fresno, Phoenix and Seattle in 2020–2025. Join the public four-site pairs by IMPROVE site and day to lab HIPS and TOR values, omitting ambiguous matches and restricting the HIPS deposit to 3.53 cm². Both panels use same-day IMPROVE thermal EC in µg/m³. Recover CSN absorption from the paired IMPROVE value times the exported CSN/IMPROVE ratio, rounded to three decimals.
- The Addis panel uses the 168 paired positive HIPS optical depths and MA350 infrared equivalent BC loadings from the tape-step correction in `experimental/hips_ceiling_evidence.json`. Match by filter identifier to measured air volume and sampling month. Divide MA350 mass by volume and multiply HIPS depth by 100 A / V. MA350 eBC and TOR EC are distinct reference measurements.
- Each point is the median concentration and median absorption in one of 12 equal-count groups ranked on reference concentration. Whiskers mark the absorption quartiles. Models are fitted on the individual observations. Comparisons with the field medians are descriptive because composition and optical properties need not be fixed.

## What fraction of the Addis bend does mesh reproduce?

Let $m$ be the equivalent BC mass in µg from MA350 concentration times volume for each matched filter. For the slope test, choose $a$ to equate the geometric mean predicted and observed optical depths on the 56 lightest filters ranked by $m$. Define $L=am$. Using mass retains actual volume variation. This differs slightly from the nominal-volume concentration plot.

Fit the slopes $b$ of log optical depth against log mass over all 168 filters. A proportional response has slope 1. The fraction of flattening reproduced is

$$f = \frac{1-b_{\mathrm{mesh}}}{1-b_{\mathrm{observed}}}.$$

At $h=0.81$ and $\alpha=10$, the observed slope is 0.4615 and the mesh slope is 0.7301. The model reproduces **50.1%** of the flattening. A 90% interval from resampling 21 calendar months with replacement 2,000 times, recalibrating inside each draw, is 46.3–52.0%. This conditions on the reference and geometry. Fitting the mesh scale on all observations instead yields 40.8%. At the same open fraction, contrasts of 1, 3 and 100 give about 0%, 20% and 71% with light-filter calibration. The fraction measures slope change. It gives neither variance explained nor a causal contribution. Measurement error in the reference, variation in aerosol composition and systematic offsets can also change the slope.

## Which equation predicts held-out months?

Use $w=1+h(\alpha-1)$, $u_o=\alpha L/w$, $u_s=L/w$ and

$$T_p(u)=\exp[-u/(1+u/p)],\qquad
\tau=-\ln[hT_p(u_o)+(1-h)T_p(u_s)].$$

As $p$ tends to infinity the expression gives White's smooth-zone screen model. Setting α to one gives the uniform or clump-only alternative. For each of 21 months, exclude the entire month, fit a positive scale and, where applicable, positive $p$ by least squares in log depth on the remaining months, then predict the omitted filters. Report pooled root mean squared log error across the 168 predictions. The fitted parameters below use the complete cohort for display.

| Model | α | Fitted p | Held-out log RMSE |
|---|---:|---:|---:|
| Uniform | 1 | ∞ | 0.2491 |
| Mesh | 10 | ∞ | 0.1674 |
| Strong mesh | 100 | ∞ | 0.1356 |
| Clumps | 1 | 1.896 | 0.0951 |
| Mesh and clumps | 10 | 2.503 | 0.0943 |

Each fold can train on months on both sides of the held-out month. A prospective forecast would require a different split. The near tie between the last two rows leaves the physical mechanism unresolved. The simulator uses the paper's illustrative p = 2.2596. The dotted comparison curve uses the full Addis fit with p = 2.503.

### Why the two fitted curves can agree

Write $Z$ for the relative thickness of the mean deposit in each zone. Its two values are $\alpha/w$ and $1/w$ with mean one. Its variance is $v=h(1-h)(\alpha-1)^2/w^2$. Expanding the average transmission to second order about zero loading gives

$$\tau(L)=L-\tfrac12\left[v+\frac{2(1+v)}{p}\right]L^2+O(L^3).$$

The mesh contributes $v$ to the initial curvature and variation within the zones contributes $2(1+v)/p$. At the Addis scenario geometry, $v=0.1814$. The combined fit has curvature 1.1255 and the clump-only fit has curvature 1.0551 in their own dimensionless load coordinates. The two terms can compensate when fitted to optical data. These are local expansions and the observed depth range starts near 0.56. The most useful additional constraint is a transmission map on the same Addis filters that independently measures h and α. A paired-volume experiment with identical air would then test the predicted change while holding composition fixed.

## Reproduction

Run `python scripts/fit-hips-networks.py /path/to/lab-tables` in `gallery/app` with NumPy, pandas, SciPy, the paper's `results_hips.csv` and `results_tor.csv`, and public gallery release `data-b87b4dd3ef67`. The resulting `src/lib/hipsNetworkData.json` holds the plotted summaries and validation results only. Run `node --test src/lib/hipsPaper.test.mjs` to verify numerical anchors and consistency between the equations and the simulation.
