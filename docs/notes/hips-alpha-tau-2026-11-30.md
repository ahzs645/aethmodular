# Warren's α beside our ceiling τ∞, and whether IMPROVE's dark filters are fire smoke (30 November 2026)

Two follow-ups from Ann's 24 Nov meeting ([hips-status-2026-11-24.md](hips-status-2026-11-24.md), open question 5).
Gallery: HIPS loading effect, **"Warren's alpha and our ceiling"** (`#tab=hips-loading&xp=alpha-tau`) (`pages/experimental/AlphaTauStudy.tsx`). Numbers from
`gallery/data/export_hips_alpha_tau.py` (writes `experimental/hips_alpha_tau.json`) and the executed notebook
[hips_alpha_tau_fire_20261130.ipynb](../../research/improve_hips_offset/hips_alpha_tau_fire_20261130.ipynb), which calls the same
code and checks it matches the JSON. Background: [hips-warren-model-2026-11-24.md](hips-warren-model-2026-11-24.md).

## The two equations (for a slide)

Ours: **τ = L / (1 + L / τ∞)**, with **L = a × (TOR EC on the filter, µg)**.

- τ: the optical depth HIPS reports, Fabs × sampled volume / (100 × deposit area).
- a: absorption per µg of EC on light filters, 0.0372 per µg (13.1 m²/g on a 3.53 cm² deposit).
- L: the optical depth the filter would have if HIPS read every µg of EC the same way.
- τ∞: our ceiling, the optical depth the curve approaches and never reaches. Smaller τ∞, stronger loading effect.

White et al. (2025), Eq. 15: **τ = −ln[ h·exp(−α·x / w) + (1 − h)·exp(−x / w) ]**, with **w = 1 + (α − 1)·h**.

- x: the optical depth an evenly spread deposit would have (the same role as L).
- h: the share of the filter over the support screen's holes, 0.638 on IMPROVE's screen.
- α: White's screen contrast, how many times thicker the deposit is over the holes than between them; α = 1 is even.
- w: keeps the mean thickness at 1, so both curves start with slope 1.
- As α grows without limit (fully pixelated) τ cannot pass −ln(1 − h) = 1.016, the pixelation limit.

Both average Beer–Lambert over an uneven deposit. Ours is a randomly clumped deposit with thickness variance 2/τ∞; White's has
two thicknesses, variance h(1 − h)(α − 1)²/w², at most (1 − h)/h = 0.567. The correction factor on a filter is x/τ (or L/τ).

## 1. Which α mimics which τ∞

For each τ∞, the α whose correction factor is closest to the curve's (RMS of the log ratio over a τ grid), over τ 0 to 1.5
and over the Addis range 0.5 to 1.6 (the two give nearly the same α).

| α | Equivalent τ∞ (τ 0 to 1.5) | Misfit | Addis range | Misfit |
|---|---|---|---|---|
| 1 (even deposit) | no ceiling | 0 | no ceiling | 0 |
| 3 (a less patterned deposit) | 9.33 | 0.4 % | 9.21 | 0.5 % |
| 5 | 5.04 | 1.5 % | 4.93 | 1.8 % |
| 10 (White's network value) | 2.96 | 5.0 % | 2.87 | 6.2 % |
| 14.6 (IMPROVE against CSN) | 2.39 | 8.3 % | 2.33 | 9.8 % |
| ∞ (fully pixelated) | 2.01, below τ 1.0 only | 8.7 % | 1.98 | 10.4 % |

| τ∞ | Best α (τ 0 to 1.5) | Misfit |
|---|---|---|
| 1.42 (IMPROVE July to October) | 79 | 27 % |
| 2.26 (published) | 15.4 | 9.2 % |
| 2.96 (all months without smoke-flagged filters, below) | 9.6 | 4.9 % |
| 3.26 (IMPROVE November to June) | 8.4 | 3.9 % |

- The two agree within 5 % only from τ∞ about 3 (α 10 or less), within 10 % from about 2.2. Below τ∞ about 1.5 no α on
  IMPROVE's screen comes within 25 %; below 1.1 the best is the fully pixelated screen, 60 % or more off.
- The early bend (same thickness variance) can match only for τ∞ ≥ 2h/(1 − h) = 3.52.
- Fitted to the data (scale free): IMPROVE November to June 2008–2025 prefers our curve (τ∞ 3.26, 1.9 %; best screen α 9.7,
  2.4 %; ΔAIC 7.6). All months 2008–2025 prefers the fully pixelated screen (2.6 % against 3.2 %, ΔAIC −6.4). The published
  17 groups: curve 2.26 (2.7 %), screen α 47 (3.1 %). CSN pairs: curve 2.29 (7.3 %), screen α 14.6 (8.7 %), not separable.

## 2. What each does at Addis and Delhi

Median Addis filter τ 0.97 (189 filters with FTIR EC), median Delhi filter τ 0.54 (109). Addis: FTIR EC on HIPS BC corrected
filter by filter, Deming λ 2.96, MAC for slope 1 = 10 / slope.

| Correction | × Addis | × Delhi | Addis fit | MAC for slope 1 |
|---|---|---|---|---|
| As measured | 1.00 | 1.00 | 2.31x − 6.17 | 4.3 |
| α 3 (a less patterned deposit) | 1.11 | 1.05 | 1.74x − 4.45 | 5.7 |
| α 10 | 1.41 | 1.16 | 0.75x − 0.47 | 13.4 |
| α 14.6 | 1.52 | 1.18 | 0.50x + 0.82 | 20.0 |
| α ∞ (76 filters have no answer) | 2.34 | 1.25 | 0.19x + 2.07 | 52 |
| τ∞ 3.26 | 1.42 | 1.20 | 0.96x − 1.82 | 10.4 |
| τ∞ 2.96 (without smoke) | 1.49 | 1.22 | 0.85x − 1.40 | 11.7 |
| τ∞ 2.76 (CSN, no constant) | 1.54 | 1.24 | 0.78x − 1.07 | 12.9 |
| τ∞ 2.26 | 1.75 | 1.31 | 0.55x + 0.01 | 18.3 |
| τ∞ 2.07 (all months 2008 on) | 1.87 | 1.35 | 0.44x + 0.56 | 22.6 |
| τ∞ 1.90 (Addis against its aethalometer) | 2.04 | 1.40 | 0.33x + 1.24 | 30.1 |
| τ∞ 1.42 (July to October; 3 filters no answer) | 3.12 | 1.61 | 0.01x + 4.50 | not usable |

α 10 and τ∞ 3.26 give the same factor on the median Addis filter, but the screen corrects the middle of the range less and the
darkest filters more (× 2.0 against × 1.75 at τ 1.4), so it leaves a smaller slope and an intercept nearer 0. The Addis MAC is
not one number: across the candidates that answer every filter it runs from 5.7 to 30, and from 10 to 18 across the ones
quoted at the meeting. All of these are IMPROVE's screen and sampler.

## 3. Are IMPROVE's dark filters fire smoke?

Every IMPROVE filter with TOR EC and HIPS on a 3.53 cm² deposit, 2005–2025.

**The meeting numbers are right** (filters with a previous sample, the set the ceiling is fitted to): rural, meaning not one of
the six urban sites, 7.1 % past τ 0.45 and 0.61 % past 1.016 (330,399 filters); urban 65.5 % and 17.8 % (11,020). With every
filter, not only those with a previous sample: 7.0 % and 0.61 %, 65.6 % and 17.9 %.

**But "rural" includes nine city sites**: New York (NEYO1), Washington DC (WASH1), Baltimore (BALT1), Chicago (CHIC1), Detroit
(DETR1), Houston (HOUS1), Rubidoux (RUBI1), Nogales (NOGA1) and Baengnyeong Island, Korea (BYIS1). They are 1 % of the filters
but 57 % (1,144 of 2,007) of the "rural" ones past 1.016, with OC/EC about 2. At the remaining rural sites 6.2 % are past 0.45
and 0.26 % past 1.016.

**A smoke flag without HIPS.** `improve_smoke_event_qc.ipynb` scores smoke with HIPS fAbs and HIPS reflectance, so it cannot test
HIPS. Its HIPS-free parts are used: organic-rich (TOR OC/EC ≥ 5) and western US (CA, OR, WA, MT, ID, NV, AZ, NM, CO, UT, WY) in
July to October. Smoke-flagged means both. On light filters OC/EC is high anyway, so each share is compared with its base rate.

| Sites | Smoke-flagged: all filters | past τ 0.45 | past τ 1.016 | Western Jul–Oct, past 1.016 |
|---|---|---|---|---|
| Rural as in the meeting | 15 % | 13 % of 23,947 | 19 % of 2,073 | 29 % |
| Rural, without the city sites | 15 % | 15 % of 20,770 | 44 % of 899 | 58 % |
| Other city sites | 1 % | 0 % | 0 % | 7 % |
| Six urban sites | 6 % | 4 % | 2 % | 14 % |

- **The 7 % past 0.45 are mostly not wildfire.** 60 % are November to June, two thirds are outside the western US (eastern rural
  sites such as James River Face, Chassahowitzka, Mingo, Mammoth Cave, Quaker City), and they are smoke-flagged no more often
  than rural filters in general. Rural share past 0.45 by month: 3.9 % in May to 9.2 % in August.
- **The darkest rural filters partly are.** Past 1.016 at the rural sites, 58 % are western July to October and 44 % smoke-flagged.
  The share past 1.016 peaks in August (0.9 %, against 0.1 to 0.2 % most months) and jumps in 2017, 2018 and 2020, large fire
  years. Other rural filters past 1.016 are at Chassahowitzka (Florida), Douglas (a border town) and eastern sites in winter.
- **Urban** dark filters peak in November to January (past 1.016: 30 to 36 %, against 7 to 9 % in summer); 2 to 4 % are smoke-flagged.
- Shares fall over the years as EC falls: rural past 0.45 from 13 % in 2005 to 2 % in 2025.

Ann's reading ("that 7 % are wildfires most likely; the under 1 % past the pixelation limit definitely") should become: the
7 % are mostly ordinary loaded rural filters, many in the East; past the limit about half the truly rural filters are western
fire-season smoke, and in the meeting's "rural" most are city filters.

## 4. Does removing smoke give the same ceiling as removing the months?

The published fit (groups by the previous sample's TOR EC loading, 17 edges, 3.53 cm² deposits, 2008–2025; 90 % intervals from 60
site resamples), refitted on each set:

| Set | Filters | τ∞ [90 %] |
|---|---|---|
| All months (reference) | 293,918 | 2.07 [1.49, 2.51] |
| November to June | 192,585 | 3.26 [2.55, 4.21] |
| July to October | 101,333 | 1.42 [1.21, 1.64] |
| **All months without smoke-flagged filters** | 248,798 | **2.96 [2.31, 4.16]** |
| All months without western July to October | 238,437 | 3.12 [2.37, 3.97] |
| Smoke-flagged filters only | 45,120 | 1.18 [1.03, 1.41] |
| July to October, outside the western US | 45,852 | 2.42 [1.50, 4.50] |
| July to October, western US | 55,481 | 1.32 [1.12, 1.63] |
| Six urban and the city sites only | 11,968 | 2.22 [1.91, 3.12] |
| Rural sites only, all months | 281,950 | 1.21 [1.11, 1.40] |
| Rural sites only, without smoke-flagged filters | 237,527 | 1.69 [1.51, 3.93], darkest group τ 0.30 |

- **Yes.** Without the smoke-flagged filters the all-month ceiling (2.96) is November to June's (3.26), and without all western
  July to October it is 3.12. The fire-season bend is in the western smoke filters; eastern July to October filters (2.42, a wide
  interval) do not need a separate ceiling.
- **It is not just more loading.** If it were, the smoke filters would sit on the others' curve and removing them would leave
  τ∞ at 2.07. At the same TOR EC loading (15 to 35 µg) smoke-flagged filters read 22 to 33 % less HIPS per EC than the rest
  (5 to 8 % less on light filters).
- **Composition sets the pooled ceiling.** The city and urban filters (OC/EC about 2) bend least; dropping them leaves rural
  filters whose darkest groups are smoke (rural-only 1.21). Sets chosen by OC/EC alone (≥ 5 removed: 4.88) also move the
  light-filter absorption per EC, because OC/EC is computed with the same TOR EC, so they are not read as results.
- **Not settled: HIPS or TOR.** A lower HIPS per TOR EC on smoke filters could be HIPS reading smoke deposits low or TOR
  assigning charred organic carbon to EC. IMPROVE against CSN (HIPS against HIPS, four cities) shows a much smaller July to
  October difference (τ∞ 2.04 against 2.44), which points to TOR or to rural smoke the city pairs do not see.

## For SPARTAN

- If the extra IMPROVE bend is smoke chemistry, the November to June or non-smoke ceiling (about 3) is the better transfer to
  Addis, giving × 1.4 to × 1.5 on the median filter and a MAC for slope 1 of 10 to 12; the published 2.26 (× 1.75, MAC 18)
  includes the smoke filters. Addis has its own organic-rich biomass burning seasons, so this is a question, not a rule.
- White's α 10 lands next to τ∞ 3 at Addis's median filter, with a smaller slope and an intercept nearer 0.

## Rebuild

```bash
uv run --no-sync python gallery/data/export_hips_alpha_tau.py --cache <improve_all.parquet>   # about 20 s with the cache
```

The parquet is `export_hips_ceiling_checks.improve_all`'s cache. TOR OC (not in that parquet) is read once from the FTIR local
database's `results_tor.csv` and cached beside it as `<stem>_oc.parquet`; site states come from the cleaned FED cache.
Output 56 kB, aggregates only. The Phoenix drain-disc pairs are not used.
