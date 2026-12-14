# Two checks on SPARTAN's own filters: the Delhi placebo and filters above 1:1 (30 November 2026)

Follow-up to [hips-status-2026-11-24.md](hips-status-2026-11-24.md), open question 2 (the Delhi placebo), and Ann's remark on
24 Nov that "not every heavy filter is affected". Notebook:
[spartan_filter_checks_20261130.ipynb](../../research/improve_hips_offset/spartan_filter_checks_20261130.ipynb). Exporter:
`gallery/data/export_spartan_filter_checks.py` (writes `experimental/spartan_filter_checks.json`; the notebook imports it and
checks the two agree). Gallery: HIPS loading effect, "Delhi placebo and filters above 1:1" (`#tab=hips-loading&xp=filter-checks`).

Terms. Fabs: HIPS absorption (Mm⁻¹). τ: HIPS optical depth, Fabs × volume ÷ 353. a: absorption per µg of EC, 0.0372 /µg
(IMPROVE). L: EC on the filter, µg (here FTIR EC × sampled volume). τ∞: the ceiling of τ = aL/(1 + aL/τ∞), 2.26. b_V: the
change in log(ratio) per log(sampled volume) from log(num/ref) = b_V·log V + b_C·log ref + month effects, standard errors
clustered by month (the 24 Nov regression, reproduced exactly here).

## C1. The Delhi placebo

FTIR EC ÷ PM2.5 rose with sampled volume at fixed month (b_V +0.24 ± 0.08). Three explanations were open.

| Explanation | Test | Result |
|---|---|---|
| 1. PM2.5 mass offset (blank, weighing) | PM2.5 = PM_true + c/V; Delhi field blanks; every species ÷ PM2.5 | **Rejected.** Zeroing the placebo needs c = 43 µg [31, 58] on every filter. Delhi's 32 field blanks gained a median 6.0 µg (middle half 2.7 to 17.5; network median 4.0), and only one (163.7 µg, an outlier) reaches 43. Removing the median blank moves the placebo to +0.21 ± 0.07. Species ÷ PM2.5 go both ways (EC +0.24, OC +0.19, XRF K +0.17, XRF S +0.42; nitrate −0.71, XRF Cl −1.99), which a common offset cannot do. |
| 2. FTIR EC high on heavy filters | FTIR EC against OC, K, S, Fe by volume; additive EC offset; Delhi aethalometer | **Not supported.** EC ÷ OC +0.05 ± 0.09, EC ÷ K −0.06 ± 0.04 (EC keeps step with the other combustion species). An additive EC offset would have to be −3.7 µg per filter, four times the detection limit on a median filter (0.88 µg). Against the aethalometer FTIR EC is proportional (below). |
| 3. Period and composition | where the run-length contrast comes from; November alone; semi-volatile share | **Supported.** See below. |

**Where the contrast comes from.** FTIR EC and PM2.5 exist for Delhi only from March 2024 (the 24 h filters of 2022 to 2023 were
never published), so every test using them compares 12 h with 6 h filters. With month effects, the only month with both is
November 2025: INDH-0238 and INDH-0240 (12 h, 1 and 3 November) against nine 6 h filters from 8 November, plus one 8.6 h
filter in August 2025. Season + year effects use the same pair, because every winter filter is 6 h. Filter lot changes nothing
(all of November is lot 253; month + lot effects give the same b_V). Without those two filters the standard errors grow to 0.19 to
0.73 (XRF Cl 1.7).

**What changes between them.** Delhi's winter ammonium chloride and nitrate arrive in the second week of November: the
semi-volatile share of PM2.5 ((nitrate + ammonium + XRF chloride) ÷ PM2.5) is half as large on the two 12 h filters (exact
permutation p 0.018, the smallest possible with 2 of 11), chloride ÷ PM2.5 a fifth. Inside November FTIR EC ÷ PM2.5 differs by
8 % (p 0.71), and by 1 % (p 0.96) once the semi-volatile part is taken out of PM2.5. Over the whole record, PM2.5 without
ammonium nitrate and chloride cuts the placebo from +0.24 ± 0.08 to +0.15 ± 0.09, with OC (+0.12 ± 0.05) and K (+0.10 ± 0.09)
alongside; the remainder is about one standard error and is the kind aerosol water at 35 % RH would leave.

**The aethalometer** (9am-to-9am IR BCc; the pickle ends 1 July 2024) overlaps 24 filters, 23 with FTIR EC > 0, all 12 h in
March to May 2024 at 3.42 to 3.56 m³. Deming log-log exponents against it: FTIR EC 1.00 [0.69, 1.59], HIPS Fabs 0.68 [0.61, 0.75]
(the IMPROVE curve expects 0.73 at these τ), PM2.5 0.63 [0.49, 0.80]. It shows FTIR EC is linear over 7.6 to 44 µg of EC on the
filter and that the bend is in HIPS, as at Addis. It cannot test run length (no 6 h filter overlaps), and the FTIR interval is wide
(r 0.72; the aethalometer averages the day, the filter 12 h of it). The 24 Nov notebook counted 27 from Kyan's hourly file; the
9am pickle gives 24 exact day matches (25 within a day).

**Does the HIPS result survive?** In sign, yes. With the placebo's cause removed HIPS still falls with volume:

| Reference | Month effects | Season + year | Without the two 12 h November filters |
|---|---|---|---|
| PM2.5 mass (original) | −0.28 ± 0.05 | −0.23 ± 0.06 | −0.19 ± 0.54 |
| PM2.5 without NH₄NO₃/Cl | −0.34 ± 0.04 | −0.30 ± 0.07 | −0.14 ± 0.51 |
| PM2.5 less the median field blank | −0.30 ± 0.05 | | |
| FTIR EC (original) | −0.44 ± 0.05 | −0.44 ± 0.04 | −0.57 ± 0.34 |
| FTIR OC | −0.42 ± 0.03 | −0.51 ± 0.08 | −0.20 ± 0.39 |
| XRF K | −0.46 ± 0.06 | −0.53 ± 0.10 | −0.44 ± 0.59 |

In precision, no. The ±0.05 is a month-clustered error resting on one month and two filters. Inside November HIPS ÷ FTIR EC is
17 % lower on the 12 h filters (exact p 0.13); the IMPROVE curve expects 9 % from their τ. **Correction to the status doc:** the
Delhi run lengths are consistent with a loading effect but do not measure it; do not quote b_V −0.28 to −0.44 "± 0.05" or the
τ∞ 1.2 to 1.9 derived from it as a result. The stronger SPARTAN evidence that the bend is in HIPS is the aethalometer, at Addis
and now at Delhi (HIPS 0.68 against FTIR EC 1.00 at fixed volume).

## C2. Filters above 1:1

Above = HIPS reads more than the line for that filter's FTIR EC (with FTIR EC on the y axis these sit below the 1:1). Lines: HIPS
BC (Fabs ÷ 10) against FTIR EC as measured; linearised (Fabs ÷ (1 − τ/2.26) ÷ 10); the IMPROVE curve in τ; and the straight line
τ = a_site·L at the site's own absorption per EC (a heavy filter above it shows no loading effect at all). Filters: Addis 189
(linearise.json; all heavy, τ ≥ 0.45), Delhi 108 with FTIR EC > 0 (67 heavy).

Simulation: the IMPROVE curve as truth, at IMPROVE's level or at the site's own level (a_site, fitted with the bend fixed: Addis
0.0554 /µg = 1.49× IMPROVE, Delhi 0.0364 = 0.98×); each filter's absorption per EC multiplied by a log-normal real spread of 27 %
(IMPROVE light filters, ceiling_checks.json), then 4.4 % Fabs and 5.9 % EC reading error (Phoenix collocated pair); 2,000 draws,
seed 20261130. A wider 14.7 % EC error is in the export as a sensitivity.

| Site, heavy filters | Observed | Simulated, site's level: median [90 %] |
|---|---|---|
| Addis, above 1:1 as measured | 99 | 104 [96, 112] |
| Addis, above the IMPROVE curve | 182 | 172 [165, 178] |
| Addis, above the site's straight line | 1 | 1 [0, 3] |
| Delhi, above 1:1 as measured | 16 | 24 [18, 31] |
| Delhi, above 1:1 linearised | 63 | 57 [51, 63] |
| Delhi, above the IMPROVE curve | 24 | 36 [28, 43] |
| Delhi, above the site's straight line | 5 | 6 [3, 10] |

- **"Not every filter is affected" is scatter.** The scatter around each site's own curve is smaller than error plus IMPROVE's
  real spread gives (SD of log τ: Addis 0.147 against 0.160 [0.146, 0.176]; Delhi 0.175 against 0.215 [0.190, 0.240]), so
  SPARTAN's absorption per µg of FTIR EC varies less than IMPROVE's per µg of TOR EC (implied 13 to 16 % against 27 %). Counts
  sit inside or below the simulated range; the one above it (Addis, IMPROVE curve) is the tighter scatter leaving fewer filters
  under a line that lies below the site's level. Heavy filters with no loading effect at all: as many as scatter gives.
- **At IMPROVE's level** Addis sits far above every line (182 above the curve against 94 [82, 106]): Addis absorbs 1.49× more per
  µg of FTIR EC than IMPROVE per µg of TOR EC. That is a level (MAC), not a bend.
- **What the filters above their curve share.** Addis: dry season (Bega 67 % above, Belg 46 %, Kiremt 17 %), dust (Spearman ρ of
  the residual with Si ÷ PM2.5 0.50, Ca ÷ PM2.5 0.60, Fe ÷ PM2.5 0.47), less OC per PM2.5 (−0.51), earlier dates, lot 248 (79 %
  above; lot 248 is December 2022 to March 2023, so lot and season cannot be separated). Nothing tracks τ (ρ −0.05). Delhi: weak
  (dust ratios ρ 0.20 to 0.27, season p 0.58, lot 253 p 0.02, which is the 2025-26 period). OC ÷ EC and K ÷ EC also correlate, but
  they contain FTIR EC and an EC reading error alone would do that.
- **For the per-filter correction:** keep the factor a function of τ alone, as the linearise rule does. A filter above 1:1 is not
  evidence that it needs no correction; its residual is composition (more absorption per µg of EC on dusty dry-season days), which
  is a question for the MAC by season, not for the loading curve.

## Limits

- Field-blank masses and filter lots come from the SPARTAN HIPS network bundle (`spartan_Filters.csv`, 19 Oct 2026 pull); the
  exporter finds it through `--hips-bundle`, `AETHMODULAR_SPARTAN_HIPS_BUNDLE`, or the Drive copy. The `.env` path on this Mac is
  stale (it points at a Downloads folder that no longer exists).
- No FTIR EC prediction exists for Delhi field blanks with the published calibration (blanks are trained at 0), so the FTIR
  offset is tested by size, not measured.
- The real spread (27 %) is IMPROVE's in absorption per TOR EC; SPARTAN's turns out smaller, which makes the simulation
  conservative for the question asked.
- The 24 h Delhi filters (2022 to 2023) have bundle masses but no public chemistry, and several imply PM2.5 of 1 to 2 µg/m³;
  they were not used.
