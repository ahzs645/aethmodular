# How firm is the HIPS τ 0.45 cut? (4 December 2026)

Notebook: [`research/improve_hips_offset/hips_cut_sensitivity_20261204.ipynb`](../../research/improve_hips_offset/hips_cut_sensitivity_20261204.ipynb)
(executed, outputs saved). Tables also go to `research/improve_hips_offset/output/hips_cut_sensitivity_20261204/` (git-ignored).

## Findings

**0.45 is not where the bend starts. It is about where HIPS has lost 15 to 20 % against light filters, and that part holds up.**
Nothing here uses the curve τ = L/(1 + L/τ∞). That matters because 0.45 was first *defined* from that curve (20 % under-read at
τ∞ 2.26).

- **The bend starts before 0.45.** IMPROVE absorption per TOR EC µg stays flat up to τ about 0.2. It is down 5 % by **τ 0.26 [0.24, 0.30]**
  and 10 % by **0.31 [0.28, 0.35]** (grouped by the previous sample's TOR loading, 357,928 filters, 210 sites). Every honest
  breakpoint is below 0.45: **0.21 [0.19, 0.23]** on IMPROVE and **0.33 [0.27, 0.39]** on the CSN factor. The CSN/IMPROVE factor
  passes 1.05 at 0.39 [0.34, 0.42] and 1.10 at 0.40 [0.37, 0.45].
- **At 0.45 the loss is 14 to 21 %** relative to light filters: IMPROVE 20 % [17, 24] (previous sample), 21 % [17, 24] (previous and
  next sample), 18 % [15, 20] (TOR that day). The CSN factor gives a 14 % [9, 20] under-read.
- **0.45 sits inside every honest 20 % interval**, though the 20 % crossing is the least well-resolved number. Between τ 0.39 and
  0.57 the IMPROVE curve stays flat at 0.78 to 0.80, so the previous-sample 20 % crossing is 0.45 [0.37, 0.67]. The CSN factor reaches
  1.20 at 0.47 [0.43, 0.56] and 1.25 (a 20 % under-read) at 0.51 [0.45, 0.58].
- **Grouping by HIPS τ itself hides the bend.** It puts the 10 % point at 0.58 and the loss at 0.45 at only 7 %, because it selects
  on HIPS error. A plain plot of the ratio against τ gives this number, and it errs in HIPS's favour.
- **Compared with the model** on the same light-filter footing, τ∞ 2.26 predicts 15 % lost at 0.45 for IMPROVE and 12 % for the CSN
  pairs. The data give 20 % and 14 %. The data are flatter than the hyperbola below τ 0.2 and steeper above it, so τ∞ 1.9 to 2.26
  brackets them at 0.45.
- **Verdict.** The data agree with Ann: the bend is there "certainly by 0.45, and maybe somewhat earlier". 0.45 is a defensible
  cut for "compromised", since about a fifth of the signal is lost relative to light filters (more against zero loading, which no
  model-free method can see). A cut at 0.30 to 0.35 would mark where the loss first reaches 5 to 10 %.

## Method

- **Data.** Every IMPROVE sample with TOR EC and HIPS (`gallery/data/export_hips_ceiling_checks.py::improve_all`, 2005 to 2025).
  The 2,372 CSN/IMPROVE daily pairs at Birmingham, Fresno, Phoenix and Seattle (`gallery/app/public/data/hips_linearise/csn.json`,
  2020 to 2025). SPARTAN filters from `gallery/app/public/data/spartan_reference.json`. τ = Fabs × V / (100 × 3.53).
- **Light reference.** Each curve is divided by its own level on light filters. For IMPROVE that is the groups with median τ 0.07 to
  0.20 (median τ 0.127). For CSN it is the days before the TOR-ordered rolling median of IMPROVE τ reaches 0.25 (median τ 0.205,
  normaliser 0.958). All thresholds are therefore *relative* to light filters.
- **(i) CSN factor** (CSN-implied Fabs ÷ IMPROVE Fabs). Centred rolling medians over 100, 200 and 400 pairs, sorted by IMPROVE TOR
  EC that day (honest, because it shares no error with either HIPS reading) or by IMPROVE τ (for contrast). The crossing is the τ where
  the curve first passes a threshold and stays past it. Bootstrap: 300 resamples of site-months.
- **(ii) IMPROVE absorption per EC.** Filters are grouped on 45 log-spaced edges of the grouping variable (minimum 100 per group). Each
  group's statistic is median τ ÷ median L, the repo's `strata` convention. There are four groupings: HIPS τ (selects on HIPS error),
  TOR that day (shares TOR error), the previous sample's TOR (repo convention, no shared error), and the mean of the previous and next
  samples. Bootstrap: 300 resamples of whole sites.
- **(iii) Hinge fits.** Two straight lines with free slopes. For IMPROVE the fit is ln median τ on ln median L, weighted by group size,
  over τ 0.07 to 1.5. For CSN it is ln factor on ln τ along the w-200 curve, over τ 0.15 to 1.5. The breakpoints barely move when the
  top of the range is cut to τ 0.7 (IMPROVE 0.209 and 0.270 unchanged; CSN 0.33 to 0.34).
- **Model comparison.** The curve under-reads by q at τ = q·τ∞. Relative to a light reference at τ_ref, the q point is at
  τ∞ − (1 − q)(τ∞ − τ_ref).

## Numbers

### Method × threshold (IMPROVE HIPS τ, 90 % interval)

| Method | Honest? | ~5 % | ~10 % | ~20 % | Breakpoint | % lost at 0.45 |
|---|---|---|---|---|---|---|
| CSN factor, TOR order, w 200 (F 1.05 / 1.10 / 1.25) | yes | 0.39 [0.34, 0.42] | 0.40 [0.37, 0.45] | 0.51 [0.45, 0.58] | 0.33 [0.27, 0.39] | 14 [9, 20] |
| CSN factor 1.20, TOR order | yes | | | 0.47 [0.43, 0.56] | | |
| CSN factor, IMPROVE-τ order | no, hides bend | 0.34 [0.31, 0.38] | 0.37 [0.34, 0.48] | 0.52 [0.48, 0.62] | 0.28 [0.25, 0.33] | 12 [6, 18] |
| IMPROVE, previous sample TOR | yes (blurred) | 0.26 [0.24, 0.30] | 0.31 [0.28, 0.35] | 0.45 [0.37, 0.67] | 0.21 [0.19, 0.23] | 20 [17, 24] |
| IMPROVE, previous and next TOR | yes (blurred) | 0.26 [0.23, 0.30] | 0.32 [0.29, 0.34] | 0.44 [0.37, 0.61] | 0.21 [0.18, 0.24] | 21 [17, 24] |
| IMPROVE, TOR that day | partly | 0.30 [0.27, 0.32] | 0.37 [0.34, 0.39] | 0.49 [0.45, 0.52] | 0.27 [0.24, 0.28] | 18 [15, 20] |
| IMPROVE, HIPS τ | no, hides bend | 0.38 [0.34, 0.45] | 0.58 [0.46, 0.68] | 0.82 [0.76, 1.01] | 0.22 [0.19, 0.26] | 7 [5, 9] |

CSN F 1.05, 1.10, 1.20 and 1.25 are under-reads of 4.8, 9.1, 16.7 and 20 %. Rolling windows of 100 and 400 pairs move the CSN crossings
by at most 0.05.

### Splits (IMPROVE previous-sample grouping; CSN TOR order)

| Subset | Filters | 5 % | 10 % | 20 % | % lost at 0.45 |
|---|---|---|---|---|---|
| Rural (204 sites) | 346,747 | 0.25 [0.23, 0.26] | 0.28 [0.27, 0.30] | 0.37 [0.34, 0.59] | 24 [19, 29] |
| Urban (6 sites) | 11,181 | no light filters | | | |
| Jul to Oct | 122,297 | 0.29 [0.25, 0.32] | 0.32 [0.30, 0.37] | 0.46 [0.37, 0.71] | 19 [15, 28] |
| Nov to Jun | 235,631 | 0.25 [0.22, 0.29] | 0.30 [0.27, 0.36] | 0.65 [0.40, 0.83] | 20 [15, 23] |
| 2008 to 2016 | 156,685 | 0.29 [0.25, 0.43] | 0.37 [0.30, 0.71] | 0.72 [0.58, not reached] | 12 [7, 16] |
| 2017 to 2025 | 145,996 | 0.24 [0.21, 0.29] | 0.30 [0.27, 0.35] | 0.38 [0.34, 0.48] | 24 [18, 31] |
| CSN Jul to Oct | 866 | 0.30 [< lightest, 0.47] | 0.34 [0.28, 0.50] | 0.45 [0.39, 0.70] | 20 [5, 26] |
| CSN Nov to Jun | 1,506 | 0.41 [0.35, 0.44] | 0.42 [0.39, 0.52] | 0.57 [0.50, 0.63] | 12 [5, 18] |

### Model (τ at which the curve under-reads by 5 / 10 / 20 %)

| τ∞ | Absolute | Relative to IMPROVE light ref (0.127) | Loss at 0.45, absolute / vs IMPROVE ref / vs CSN ref |
|---|---|---|---|
| 1.9 | 0.095 / 0.19 / 0.38 | 0.216 / 0.304 / 0.482 | 23.7 / 18.2 / 14.5 % |
| 2.26 | 0.113 / 0.226 / 0.452 | 0.234 / 0.340 / 0.554 | 19.9 / 15.1 / 11.9 % |
| 2.6 | 0.130 / 0.260 / 0.520 | 0.251 / 0.374 / 0.622 | 17.3 / 13.1 / 10.2 % |

### SPARTAN: how much air would keep the site's 90th-percentile filter at τ 0.45

V_max = median V × 0.45 / τ_p90, assuming concentrations stay as they are. The table shows the 12 darkest sites plus Beijing
(27 sites have at least 20 usable filters).

| Site | n | Median τ | p90 τ | % > 0.45 | % > 0.67 | Median V m³ | V_max m³ | V_max / V |
|---|---|---|---|---|---|---|---|---|
| **Addis Ababa (ETAD)** | 233 | 0.96 | 1.29 | 100 | 96 | 7.27 | 2.54 | 0.35 |
| Jaipur (INJA) | 71 | 0.57 | 1.17 | 66 | 39 | 3.60 | 1.39 | 0.39 |
| Bujumbura (BIBU) | 53 | 0.67 | 1.04 | 85 | 49 | 7.27 | 3.15 | 0.43 |
| Santiago (CLST) | 167 | 0.41 | 0.90 | 43 | 28 | 7.10 | 3.55 | 0.50 |
| **Dhaka (BDDU)** | 46 | 0.72 | 0.85 | 98 | 72 | 7.20 | 3.82 | 0.53 |
| **Delhi (INDH)** | 145 | 0.50 | 0.78 | 59 | 27 | 3.56 | 2.06 | 0.58 |
| Pretoria (ZAPR) | 206 | 0.40 | 0.75 | 40 | 15 | 7.20 | 4.34 | 0.60 |
| Bandung (IDBD) | 47 | 0.59 | 0.74 | 83 | 23 | 7.20 | 4.40 | 0.61 |
| Johannesburg (ZAJB) | 204 | 0.49 | 0.73 | 55 | 17 | 7.20 | 4.47 | 0.62 |
| Bishoftu (ETBI) | 26 | 0.55 | 0.70 | 73 | 19 | 7.17 | 4.62 | 0.64 |
| Abu Dhabi (AEAZ) | 72 | 0.52 | 0.67 | 60 | 11 | 7.20 | 4.81 | 0.67 |
| Mexico City (MXMC) | 50 | 0.43 | 0.59 | 42 | 0 | 7.34 | 5.59 | 0.76 |
| **Beijing (CHTS)** | 184 | 0.25 | 0.51 | 16 | 2 | 7.06 | 6.22 | 0.88 |

Kanpur (INKA) cannot be placed: none of its 43 public filters has HIPS Fabs. Dhaka has HIPS on only 46 of its 126 filters.

## Caveats

1. **Relative, not absolute.** Every model-free threshold is measured against light filters, which may already read a few per cent
   low. The absolute loss at 0.45 is larger by whatever the light filters lose, and no method here can see that.
2. **Composition and loading are entangled.** The splits differ more than their intervals suggest they should. 2017 to 2025 loses
   24 % at 0.45 and 2008 to 2016 only 12 %. Rural sites alone lose 24 %, more than the pooled network (20 %). Heavy groups are enriched
   in urban and fire-season filters whose absorption per EC differs, so the pooled curve mixes them. The era difference is new and
   unexplained. Deposit area is not filtered in `improve_all`, and that should be checked before reading anything into it.
3. **Urban IMPROVE has no light filters.** Its previous-sample groups start at τ about 0.4, so it cannot be normalised on its own.
   The urban evidence is the CSN factor, which covers four cities and 2020 to 2025 only.
4. **The CSN factor dips** to about 0.95 between τ 0.2 and 0.35 before it rises, which delays its 5 % crossing.
5. **No offset.** The offset sensitivity changes nothing (c = 0.0006 τ). The high absorption per EC on the lightest TOR-that-day groups
   is most likely a grouping artefact, not a HIPS offset.
6. **Hinges assume a corner.** If the true curve bends smoothly, the breakpoint marks the curvature, not a physical threshold. It was
   stable to the fitted range here.
7. **SPARTAN V_max** assumes concentrations are unchanged and that the 90th-percentile filter is the target. At Addis, 0.45 needs
   about a third of today's volume.

## How to rerun

```
export HIPS_IMPROVE_ALL_PARQUET=/path/to/improve_all.parquet   # optional; otherwise rebuilt from the FTIR local database (~2.5 min)
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace \
    research/improve_hips_offset/hips_cut_sensitivity_20261204.ipynb
```

This takes about 2 minutes. `HIPS_CUT_N_BOOT` (default 300) and `HIPS_CUT_N_BOOT_SPLIT` (default 200) set the bootstrap sizes, and
the seeds are fixed. Use `--with nbconvert`. A plain `uv run jupyter nbconvert` falls through to a system nbconvert and runs a
kernel outside the project environment.
