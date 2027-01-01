# Which data set defines the HIPS ceiling, and is one ceiling enough? (30 November 2026)

Ann's asks after the 24 Nov meeting: *justify which data set defines τ∞* and *should τ∞ be set per site?* (open questions 1
and 3 of [hips-status-2026-11-24.md](hips-status-2026-11-24.md)).

- Gallery: HIPS loading effect, **Which ceiling, and one per site?** (`#tab=hips-loading&xp=ceiling-evidence`, `pages/experimental/CeilingEvidenceStudy.tsx`)
- Data: `gallery/data/export_hips_ceiling_evidence.py` → `gallery/app/public/data/experimental/hips_ceiling_evidence.json` (~120 kB, about 70 s)
- Notebook: [tau_ceiling_evidence_20261130.ipynb](../../research/improve_hips_offset/tau_ceiling_evidence_20261130.ipynb) (runs the exporter; same numbers)

**Terms.** τ = aL/(1 + aL/τ∞). τ is HIPS optical depth (SPARTAN: Fabs × volume ÷ 353); L the reference loading on the filter
(µg): TOR EC at IMPROVE, aethalometer BC × the filter's volume, or FTIR EC × volume; a the absorption per µg of that reference
(0.0372 /µg for IMPROVE TOR EC, free in every fit here, so only the reference's linearity matters); τ∞ the ceiling (smaller is a
stronger loading effect); α White et al.'s (2025) screen contrast. *MAC for slope 1* is 10 ÷ the Deming slope (λ 2.96) of FTIR EC
on HIPS BC linearised with the ceiling.

## Short answers

1. **The IMPROVE November to June ceiling and SPARTAN's own estimates disagree, after their errors are counted.** IMPROVE
   Nov–Jun against TOR is 3.26 [2.55, 4.21]; Addis HIPS against its self-calibrated aethalometer is 1.90 [1.80, 1.99], 4.4
   standard errors away on the 1/τ∞ scale. Errors in x bias the SPARTAN fit low, but putting *all* the scatter beyond HIPS's
   4 % reading error on x only moves it to 2.18 (3.0 SE); an offset term gives 2.15 [1.92, 2.82] (2.3 SE). Delhi's run lengths,
   where the same air goes onto light and dark filters, give 1.92 [1.48, 2.74] against PM2.5 and 1.22 [1.02, 1.50] against FTIR EC.
2. **Recommendation: SPARTAN's own filters define the ceiling**, against an absorption reference that is linear in loading and not
   tuned to FTIR: the Addis aethalometer (tape-step k, no FTIR). Today that is **τ∞ 1.9 to 2.2**, which puts the Addis MAC for
   slope 1 between 30 and 20 (intercept +1.2 to +0.2) and Delhi's between 14.1 and 12.7. IMPROVE all months (2.26) and CSN with a
   network constant (2.29) sit at the top of that range and corroborate it. IMPROVE Nov–Jun (3.26, Addis MAC 10.4) and White's
   α 10 (equivalent 3.3, MAC 13.4) are not consistent with SPARTAN's data.
3. **One ceiling, not one per site.** Against the aethalometers the two sites that can identify a ceiling agree (Addis 1.90
   [1.80, 1.99], Delhi 1.73 [1.43, 2.24]); Pasadena cannot (τ never past 0.2); Beijing (0.75 [0.62, 0.92]) is the open case.
   Against FTIR EC the per-site ceilings do differ by more than their errors (0.62 to 2.51; likelihood ratio 121 on 14 df), but
   the spread is how FTIR EC relates to HIPS absorption at each site, not a loading effect (below). A per-site ceiling would fold
   that into the HIPS correction.

## The evidence

Addis: the 189 filters with FTIR EC of every earlier fit. Delhi: its 109 filters in spartan_reference.json. "Refit" means
recomputed here from the committed group medians or filters; "copied" means the estimate needs every IMPROVE sample and is taken
from its export.

| Basis | Estimate | τ∞ [90 %] | n | Calibrated against | Addis fit (MAC) | Delhi fit (MAC) |
|---|---|---|---|---|---|---|
| IMPROVE | 17 group medians, published (refit) | 2.26 [1.82, 2.70] | 347,936 filters | TOR EC, grouped by the previous sample | 0.55x + 0.01 (18.3) | 0.81x − 0.15 (12.4) |
| IMPROVE | single filters, τ / log τ residuals (copied) | 2.68 [2.20, 3.04] / 1.72 [1.48, 1.98] | 347,936 | TOR EC, each filter's own | (13.5) / (47.5) | (11.3) / (15.5) |
| IMPROVE | 2008–2016 / 2017–2025 (refit) | 2.97 [2.49, 3.90] / 1.73 [1.28, 2.26] | 151,978 / 141,940 | TOR EC | (11.6) / (46.9) | (10.8) / (15.5) |
| IMPROVE | November to June, 2008–2025 (refit) | 3.26 [2.55, 4.21] | 192,585 | TOR EC | 0.96x − 1.82 (10.4) | 0.96x − 0.62 (10.4) |
| IMPROVE | July to October, 2008–2025 (refit) | 1.42 [1.21, 1.64] | 101,333 | TOR EC | 3 filters past it (> 200) | (20.4) |
| IMPROVE | Nov–Jun 2008–16 / 2017–25 | 3.20 [2.52, 4.56] / 3.20 [2.00, 4.68] | 99,544 / 93,041 | TOR EC | (10.6) | (10.5) |
| IMPROVE | White 2025's samples, 2010–2020 (copied) | 2.20 [1.57, 2.66] | 141,850 | TOR EC | 0.51x + 0.18 (19.5) | (12.6) |
| IMPROVE | White 2016's years, 2005–2014 (copied) | 2.42 [2.03, 2.82] | 168,275 | TOR EC | (16.0) | (11.9) |
| IMPROVE | masked-area filters dropped (copied) | 2.23 [1.80, 2.64] | 341,419 | TOR EC | (19.0) | (12.5) |
| IMPROVE | within sites, a per site (copied) | 1.45 [1.10, 1.76] | 1,790 site groups | TOR EC | 3 past (> 200) | (19.8) |
| IMPROVE | single filters, errors in both axes (copied) | 1.63 [1.48, 1.84] | 347,936 | TOR EC (ODR) | (74.8) | (16.5) |
| CSN | our curve, networks differ by a constant 1.10 (refit) | 2.29 [2.09, 2.50] | 2,372 daily pairs | CSN HIPS, same days | 0.56x − 0.06 (17.9) | (12.3) |
| CSN | our curve, no constant (refit) | 2.76 [2.60, 2.90] | 2,372 | CSN HIPS | 0.78x − 1.07 (12.9) | (11.2) |
| CSN | White's screen, α 14.6 [11.9, 19.2] constant free / α 13.3 [11.5, 16.4] none | equivalent 2.82 [2.57, 3.07] / 2.93 [2.71, 3.12] | 2,372 | CSN HIPS | (20.0) / (18.0) | (10.7) / (10.6) |
| CSN | Nov–Jun / Jul–Oct, with a constant (refit) | 2.44 [2.13, 2.62] / 2.04 [1.65, 2.43] | 1,506 / 866 | CSN HIPS | (15.7) / (23.7) | (11.8) / (13.3) |
| CSN | White 2025, α 10 | equivalent 3.33 (no interval) | 1,628 | CSN network means | 0.75x − 0.47 (13.4) | (10.1) |
| SPARTAN | Addis HIPS vs aethalometer IR, tape-step k 0.0115 | 1.90 [1.80, 1.99] | 168 filters | aethalometer loading | 0.33x + 1.24 (30.1) | (14.1) |
| SPARTAN | same, Red channel (625 nm), k 0.0102 | 1.88 [1.78, 1.98] | 168 | aethalometer loading | (30.9) | (14.2) |
| SPARTAN | same, after errors in x (upper bracket) | 2.18 | 168 | simulated | 0.51x + 0.22 (19.8) | (12.7) |
| SPARTAN | same, with a constant offset (+0.30) | 2.15 [1.92, 2.82] | 168 | aethalometer loading | (20.7) | (12.8) |
| SPARTAN | Delhi HIPS vs aethalometer IR BCc | 1.73 [1.43, 2.24] | 24 | aethalometer loading | (46.1) | (15.4) |
| SPARTAN | Beijing HIPS vs aethalometer IR BCc | 0.75 [0.62, 0.92] | 54 | aethalometer loading | 167 past | 13 past |
| SPARTAN | Delhi run lengths, HIPS ÷ PM2.5 / ÷ FTIR EC | 1.92 [1.48, 2.74] / 1.22 [1.02, 1.50] | 109 / 108 | same-month 24, 12, 6 h filters | (28.6) / 34 past | (14.0) / (32.1) |
| SPARTAN | Addis HIPS vs FTIR EC | 1.60 [1.44, 1.74] | 232 | FTIR EC (circular for the MAC) | (99.7) | (17.0) |
| SPARTAN | shared ceiling, FTIR EC, 15 sites / with an offset per site | 1.48 [1.39, 1.58] / 1.73 [1.59, 1.87] | 1,678 | FTIR EC, a per site | (> 200) / (45.9) | (19.0) / (15.4) |

As measured (no ceiling): Addis 2.31x − 6.17 (MAC 4.3), Delhi 1.30x − 1.42 (7.7). The Delhi run-length ceilings are τ∞ =
−median τ ÷ b_V from the 24 Nov regressions (month effects, standard errors clustered by month). White's α is turned into the
ceiling with the same correction at the median Addis τ, 0.97.

**Checks against earlier docs.** Every refitted value reproduces its doc number. Warren's 2010–2020 range, said in the meeting as
about 2.2, is 2.20 [1.57, 2.66]. Delhi as measured is 1.30x − 1.42 here against 1.33x − 1.66 on 20 Nov (and 0.81x − 0.15 against
0.82x − 0.30 at 2.26): same 109 filters, slightly different exclusions in the browser. Addis against FTIR EC is 1.60 on 232
filters against 1.57 on the 24 Nov notebook's 189 (43 filters from Oct 2024 on). The 20 Nov period split (2005–14 / 2015–25:
2.53 / 1.71) and the 24 Nov one (2008–16 / 2017–25: 2.97 / 1.73) are different windows.

## Which way each bias pushes

| Bias | Pushes τ∞ | Size here |
|---|---|---|
| Errors in the reference (x) flatten log τ against log L at the dark end | low | Addis aethalometer 1.90 → at most 2.18 (σ 0.17 in log on x); Addis FTIR 1.60 → 2.00 |
| July to October samples (smoke, TOR charring, brown carbon) | low | Nov–Jun 3.26 against Jul–Oct 1.42 with TOR, but CSN (no TOR) splits only 2.44 against 2.04: most of the gap is TOR's |
| IMPROVE's screen and 4.6× faster face velocity (6.5 against 1.4 L/min/cm²) | not known in advance | Addis bends at least as much: the hardware does not transfer |
| A dark filter is a dirty day (Addis volume CV 1.5 %) | either way | the Red channel at HIPS's wavelength gives 1.88 against IR 1.90 |
| The aethalometer's own loading compensation | either way, small | Addis: none 1.78, tape-step k 1.90, live DualSpot K 1.69 |
| An offset in τ (blank, or absorption the reference misses) | low if ignored | Addis aethalometer +0.30 → 2.15 |

## Why SPARTAN's own data, and what a reviewer would accept

1. The ceiling belongs to the deposit (sampler, face velocity, mesh, HIPS); only SPARTAN filters measure SPARTAN's.
2. The aethalometer's k comes from its own tape advances, with no FTIR or TOR, and a is free, so only its linearity enters. The
   wavelength-matched Red channel agrees.
3. The known bias (errors in x) pushes the estimate low and is bounded by simulation at 2.18, not 3.
4. Delhi's run lengths separate loading from air and land inside or next to the range.
5. The TOR-based 3.26 needs TOR to be right in November to June and wrong (or smoke different) in July to October, which SPARTAN
   cannot test; CSN, which avoids TOR, does not split that way.

What it cannot exclude: an Addis composition change with loading that moves HIPS's absorption relative to the aethalometer's
(not the wavelength), or the aethalometer's own scattering artefact. Addis also has no light filters (τ 0.56 to 1.51), so its a
and τ∞ rest on curvature over a sixfold range of loading. **The measurement that settles it** is the paired light/dark experiment
(status doc): two SPARTAN filters on the same air, one run a quarter of the time of the other at the same flow; 20 pairs give
the Addis MAC to about ±1 to ±2.

## Per site

**Aethalometers.** Addis and Pasadena from the minute records over each filter's own window (tape-step k: 0.0115 IR at Addis,
0.0042 at Pasadena); Delhi and Beijing from the legacy 9am daily pickles, matched by date (half the window's days needed; the
day offset checked: r of BC with Fabs 0.96 and 0.93 at offset 0, under 0.5 at ±1 day), using the instrument's own DualSpot BCc
(live K, Flow1:Flow2 2.3 at Delhi and 1.8 at Beijing, nearer the 3:1 target than Addis's 1.2; effective k 0.0116 and 0.0096). A
k mostly rescales a whole tape-spot cycle, so its error goes into a; Delhi's uncorrected BC1 gives 1.82 against BCc 1.73.

| Site | Filters | τ median / 90th pct / max | τ∞ [90 %] | Bend separable from an offset? |
|---|---|---|---|---|
| Addis (Jacros, MA350-0238) | 168 | 0.96 / 1.30 / 1.51 | 1.90 [1.80, 1.99] | yes (by 10 to 13 AIC) |
| Delhi (MA350-0216) | 24 | 0.61 / 0.87 / 0.96 | 1.73 [1.43, 2.24] | no |
| Beijing (WF0010) | 54 | 0.26 / 0.52 / 0.64 | 0.75 [0.62, 0.92]; with an offset 0.98 [0.68, 2.68] | yes |
| Pasadena (JPL, MA350-0229) | 47 | 0.11 / 0.16 / 0.20 | not informative | no |

Beijing agrees with its own FTIR EC fit (0.69) but implies HIPS reading half the truth by τ 0.4, which nothing else shows; its
filters span 8 days for 24 h of sampling and its aethalometer is a different model. Check its HIPS blanks and lots.

**FTIR EC.** 15 sites with 20 filters, a 90th percentile τ of 0.4 and a closed interval. Each keeps its own a.

| Model (15 sites, 1,678 filters) | ΔAIC, no offset | ΔAIC, offset per site |
|---|---|---|
| a ceiling per site | 0 | 0 |
| one ceiling, fitted | 93 (1.48) | 55 (1.73) |
| one ceiling fixed at 2.26 | 301 | 69 |
| one ceiling fixed at 3.26 | 561 | 107 |
| no ceiling | 1,251 | 226 |

The formal test says per site (likelihood ratio 121 on 14 df; 83 with an offset). It is not a loading ceiling:

- At 7 of 15 sites (Addis, Bujumbura, Dhaka, Bishoftu, Jaipur, Beijing, Rehovot) a straight line with an offset fits as well as
  a ceiling. At Addis, against FTIR EC, a line with an offset of τ 0.56 fits 57 AIC better than the ceiling alone: the curvature
  against FTIR EC is the Addis intercept, which the aethalometer does not show as an offset.
- Abu Dhabi, Mexico City, Beijing and Talca fit ceilings under 1. At Mexico City, Beijing and Talca that means HIPS reads 26 to
  40 % of the truth at their own 90th percentile τ (0.51 to 0.59); Abu Dhabi's ceiling (0.62) sits below its own 90th percentile
  (0.69). No IMPROVE, CSN or aethalometer data show anything like it.
- At most sites the volume hardly varies (under 15 % of the variance of log τ; Addis 0.6 %), so a site's ceiling is only as good
  as its a is constant from clean to dirty days.

`site_ceilings` in the JSON holds every informative per-site estimate (aethalometer first, else FTIR EC, each with its offset fit
and whether the bend is identified) for a per-site *diagnostic* option in the gallery.

## Caveats

- No per-sample IMPROVE table was read; IMPROVE values that need every sample are copied from their exports.
- The Delhi and Beijing aethalometer windows come from legacy daily pickles whose timestamps were audited (10 Sep) as
  aggregates, not verified windows.
- Errors in x are bracketed, not removed: the upper bracket assumes all non-HIPS scatter is on x.
- Next: the paired experiment; Beijing's HIPS; the Delhi run-length test within the other sites whose volume varies (Dhaka,
  Talca, Abu Dhabi: 22 to 28 % volume CV).
