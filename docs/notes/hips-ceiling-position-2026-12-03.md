# One position on the HIPS ceiling τ∞ for SPARTAN (3 December 2026)

The two 30 November notes ended on different recommendations. [hips-ceiling-evidence-2026-11-30.md](hips-ceiling-evidence-2026-11-30.md)
recommends SPARTAN's own estimate, τ∞ 1.9 to 2.2 (Addis MAC for slope 1 between 30 and 20).
[hips-alpha-tau-2026-11-30.md](hips-alpha-tau-2026-11-30.md) says the IMPROVE ceiling without smoke, about 3, "is the better transfer to
Addis" (MAC 10 to 12). This note tests why they differ, settles on one operating value, and records what is still open.

Script: [`research/improve_hips_offset/ceiling_season_test_20261203.py`](../../research/improve_hips_offset/ceiling_season_test_20261203.py)
(committed inputs only: `linearise.json`, `spartan_reference.json`, `weather/filters.json` and the 9am aethalometer pickles; about a
minute; `--minute` repeats part B on the minute windows once `experimental/aeth_loading_k.json` is rebuilt from Drive).

## Position

**Operate at τ∞ 2.26 (the published IMPROVE value, unchanged in the gallery and the linearise rule) and quote 1.9 to 2.6 as its
sensitivity. Do not use τ∞ about 3 for SPARTAN.** At Addis that is MAC for slope 1 of 18 [14, 30] and an intercept of 0.0 [−0.8, +1.2] µg/m³.

- The 30 Nov disagreement is not two data sets disagreeing. At Addis the ceiling, the season difference in absorption per µg of FTIR
  EC and the FTIR intercept are one degree of freedom: the sampled volume never changes and Kiremt's filters are the darkest (median τ
  1.14, against 0.88 in Bega). "τ∞ 3 and Bega absorbs 1.44× more per EC than Kiremt" and "τ∞ 2 and most of the season gap is the
  loading effect" fit the FTIR data about equally (A below).
- The aethalometer separates them, because it does not involve FTIR. Against it, giving each season its own absorption per µg
  moves τ∞ from 1.85 to 1.92 and does not improve the fit (ΔAIC −0.9), and at τ∞ 1.9 HIPS per unit of aethalometer absorption is the
  same in Bega and Kiremt (ratio 1.02). The season effect is therefore not in absorption, and the reading that needs τ∞ 3 is ruled out (B).
- Errors in x bias the aethalometer fit low, bounded on 30 Nov at 2.18, and a pooled zero FTIR intercept lands at 2.26 [2.14, 2.38].
  2.26 sits inside both, so changing the operating value would move the gallery and every 19 Nov to 30 Nov result for a difference
  (MAC 18.3 against 19.5 at 2.2) smaller than the interval. The upper sensitivity edge 2.6 is where the aethalometer's offset model
  and the season-slope FTIR model overlap (both intervals reach it); nothing from SPARTAN's own filters supports 3.
- This is a position we can hold without new data. The level (MAC) stays open until the paired light/dark experiment or the Addis TOR
  filters: they are what narrows 14 to 30, not another fit to existing filters.

## A. FTIR EC: the ceiling at which the intercept is zero

189 Addis filters with FTIR EC (`linearise.json`), FTIR EC on HIPS BC linearised filter by filter, Deming λ 2.96. The intercept does
not depend on the MAC, which makes it the criterion the 19 Nov meeting adopted ("judge on intercept and R²").

| τ∞ | Fit | MAC for slope 1 | Median factor | Bega/Kiremt HIPS per FTIR EC |
|---|---|---|---|---|
| 1.9 | 0.335x + 1.22 | 29.8 | 2.04 | 1.16 |
| 2.0 | 0.399x + 0.82 | 25.1 | 1.94 | 1.23 |
| **2.26** | **0.546x + 0.01** | **18.3** | **1.75** | **1.28** |
| 2.5 | 0.665x − 0.57 | 15.0 | 1.63 | 1.34 |
| 3.0 | 0.870x − 1.46 | 11.5 | 1.48 | 1.44 |
| 3.26 | 0.959x − 1.82 | 10.4 | 1.42 | 1.48 |
| none | 2.31x − 6.17 | 4.3 | 1.00 | 1.63 |

- Zero intercept, pooled: **τ∞ 2.26 [2.14, 2.38]** (400 filter resamples); 2.12 to 2.30 for λ from 1/2.96 to 10.
- Zero intercept with a slope per season (each season its own absorption per EC): **3.0 [2.67, 3.58]**. Single seasons: Bega 2.52,
  Belg 2.66, Kiremt 3.01; lot 248 3.01, lot 251 2.43. This is where the "about 3" comes from on SPARTAN data, and it needs the season
  difference to be real absorption.

## B. Aethalometer: is the season difference in absorption?

Addis Jacros MA350 9am daily pickle, filter windows from SPARTAN's own start and end times, half the window's days required (as in
`export_hips_ceiling_evidence.py`'s Delhi and Beijing path); 196 filters; 400 filter resamples.

| Aethalometer channel | One absorption per µg: τ∞ [90 %] | One per season: τ∞ [90 %] | ΔAIC (season − one) | With an offset in τ |
|---|---|---|---|---|
| IR BCc (fixed k, AethLabs fix) | 1.85 [1.73, 1.97] | 1.92 [1.77, 2.09] | −0.9 | 2.54 (c 0.34) |
| Red BCc (625 nm, HIPS's wavelength; fixed k) | 1.83 [1.70, 1.96] | 1.89 [1.73, 2.07] | −0.7 | 2.68 (c 0.37) |
| IR BC1, no loading correction | 1.75 [1.62, 1.90] | 1.78 [1.62, 1.98] | −0.4 | 3.60 (c 0.45) |
| IR BC1 at the tape-step k, one-minute windows (n 168) | 1.90 [1.80, 2.00] | 1.96 [1.83, 2.11] | +2.0 | 2.27 [1.96, 3.15] (c 0.29) |

Corrected 23 December 2026: the IR row was labelled "live DualSpot K". The daily pickle's `BCc` columns hold the fixed-k values (IR k
0.0118, within 0.14 % of the minutes over 717 days; the instrument's own BCc differs by 9 %). The numbers stand, as fixed-k results.

HIPS per unit of aethalometer loading, linearised at each ceiling, Bega ÷ Kiremt (IR BCc): 1.6 → 0.89, **1.9 → 1.02**, 2.0 → 1.04,
2.26 → 1.13, 2.5 → 1.18, 3.0 → 1.27. The minute-window fit of 30 Nov (tape-step k) gave 1.90 [1.80, 1.99]; the pickle agrees.

- The season terms do not move the ceiling and do not earn their parameters: HIPS and the aethalometer agree across seasons.
  What differs by season is FTIR EC per unit of absorption (higher in Kiremt). That matches the 30 Nov filter checks (filters above
  their curve are dusty, dry-season, low-OC days): absorption without matching EC in Bega, or an FTIR EC season bias. It is a MAC-by-
  season question, not a loading one, and it explains most of the 11 Nov "Bega 1.36× Kiremt after correcting, unexplained".
- The offset model is what keeps the upper edge open: a constant τ of 0.3 to 0.45 that HIPS sees and the aethalometer does not
  (a HIPS blank, or absorption one instrument misses) lifts τ∞ to 2.5 to 3.6. On the minute windows the ceiling without an offset
  beat a line with one by 10 to 13 AIC (30 Nov). The minute rerun with season terms (last row, run on 23 December 2026) gives the same answer:
  τ∞ moves by 0.06, inside the 0.2 set in advance, and Bega ÷ Kiremt is again 1.02 at 1.9. Its offset fit gives 2.27.
- The aethalometer itself is linear against FTIR EC at Addis (Deming log-log 1.10) and Delhi (1.00), so it is a fair reference there.

## C. Beijing is not evidence about the ceiling

Beijing's 0.75 against its aethalometer (WF0010) was the open case. Three checks:

- **The aethalometer bends, not only HIPS.** Against Beijing's aethalometer, FTIR EC rises with log-log exponent 0.79 (BC1: 0.74)
  and HIPS 0.70. At Addis and Delhi FTIR EC is linear against theirs (1.10, 1.00). Two independent filter products bending against
  the same instrument puts most of the 0.75 in the instrument.
- **Not drift, not haze mass.** τ is not related to date (Spearman 0.05; Sep 2023 to Jun 2024, 54 filters); a drift term leaves τ∞ at
  0.77. At fixed aethalometer loading HIPS rises, not falls, with the non-absorbing mass (+0.11 ± 0.04 per log of sulfate + nitrate +
  ammonium), so a heavy scattering deposit is not shading HIPS. The filter windows are SPARTAN's own 24 h windows (368 of 385
  measured, not assumed); the "8 days" in the 30 Nov doc does not hold for these filters.
- **Against FTIR EC Beijing bends like other urban sites, not like a loading curve.** HIPS on FTIR EC, Deming log-log: Beijing 0.73
  (expected 0.89 from the curve at its τ 0.25), Santiago 0.60 (0.82), Mexico City 0.54 (0.80), against Johannesburg 0.92 (0.78) and
  Delhi 0.84 (0.76). IMPROVE shows no bend at τ 0.25. This is how FTIR EC relates to absorption at those sites, as the 30 Nov per-site
  FTIR fits concluded.

Drop Beijing from the ceiling evidence and list it with Santiago, Mexico City, Abu Dhabi and Talca as sites whose HIPS–FTIR
relation is not a loading effect. The HIPS-side checks (blanks, lots) need the HIPS bundle:
[`beijing_hips_lots_20261203.py`](../../research/improve_hips_offset/beijing_hips_lots_20261203.py), run on 23 December 2026 on the 19 October bundle. Neither explains Beijing:

- **Field blanks:** median τ 0.0038 (n 29), against 0.0045 at the other sites (n 498), each from its own lot's calibration line.
- **Filter lots:** on light filters Fabs per FTIR EC is 9.3 for lot 248 (n 13) and 10.7 for lot 251 (n 71), a ratio of 1.16.
  That is under the 1.2 set in advance as worth reporting.

## D. Network volume test: uninformative

The test the 30 Nov doc listed next: at sites whose sampled volume varies within a month (Santiago, Pretoria, Johannesburg,
Jaipur, Abu Dhabi, Delhi, Talca), find the τ∞ at which linearised HIPS (alone, or per sulfur, PM2.5, FTIR EC, K or Fe) no longer
falls with volume within site-months. Only 18 to 25 site-months have any volume spread (151 to 211 filters); every 90 % interval
runs from about 1.2 to beyond 12, and with references the raw volume slope often has the wrong sign (composition changes with the
run). The public network data cannot separate 2.2 from 3. Only a designed contrast can: the paired experiment.

## What this changes

| Item | Before | Now |
|---|---|---|
| Operating τ∞ | 2.26 (published IMPROVE) | 2.26, kept; sensitivity 1.9 to 2.6 |
| τ∞ ≈ 3 (IMPROVE without smoke, White's α 10) | "better transfer" (alpha-tau) | not supported by SPARTAN's filters; IMPROVE context only |
| Addis MAC for slope 1 | 10 to 30 | 18 [14, 30]; the level stays open until the paired experiment or Addis TOR |
| Addis season effect (Bega 1.36× Kiremt) | unexplained | mostly the loading correction plus FTIR EC per absorption by season; not in absorption |
| Beijing τ∞ 0.75 | the open case | the aethalometer and site FTIR relation; not ceiling evidence |
| Delhi run lengths | "a loading effect in SPARTAN's own data" (24 Nov) | consistent with, does not measure (30 Nov correction stands) |

## Limits

- B uses the legacy 9am daily pickles, whose timestamps were audited (10 Sep) as aggregates, not verified windows. The minute
  windows give the same ceiling, with and without season terms (1.90 and 1.96).
- The flat Bega/Kiremt ratio at 1.9 is not independent of the one-a fit. The independent evidence is that season terms neither move
  τ∞ nor improve the fit.
- An absorption offset seen only by HIPS (B, last column) is not excluded. HIPS on Addis field blanks would test it (Colab run sheet).
