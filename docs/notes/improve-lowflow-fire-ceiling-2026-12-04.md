# Low-flow and clogged IMPROVE filters and the fire-season HIPS bend (4 December 2026)

Notebook: [improve_lowflow_fire_ceiling_20261204.ipynb](../../research/improve_hips_offset/improve_lowflow_fire_ceiling_20261204.ipynb)
(executed; summary JSON in the git-ignored `research/improve_hips_offset/output/`). Background: the period/season fits in
`gallery/data/export_hips_improve_periods.py` (reused unchanged) and [hips-alpha-tau-2026-11-30.md](hips-alpha-tau-2026-11-30.md).

## Findings

1. **Low-flow and clogged filters do not explain the fire-season bend; at most they explain a small part of it.** July to
   October 2017–25 τ∞ is 1.42 (90 % interval 1.21–1.71, sites resampled). Every exclusion leaves it between 1.33 and 1.65.
   November to June stays near 3 under the same exclusions.
2. **The bend is carried by full-flow filters.** At 45–70 µg of TOR EC, filters with PTFE flow at or above 90 % of nominal read
   τ/L 0.0167 in July–October 2017–25, against 0.0217 in November–June 2017–25 and 0.0231 in July–October 2008–16.
3. **Low-flow filters do read lower** (0.0132 at 45–70 µg, 0.0156 when L uses the PTFE volume). The same holds in every season
   and era, so it is a low-flow effect, not a fire-season one. They are too few to move the group medians: 72 of 410
   filters at 45–70 µg, 63 of 852 at 30–45 µg.
4. **The 20–45 m³ volume filter removes 391 samples (0.11 %).** 127 are July–October 2017–25, mostly PTFE runs cut short (median
   870 min) and darker than average (median τ 0.44 against 0.15). Putting them back makes the fire bend **stronger** (1.16).
5. **The switch-off practice shows in the record, but 2024–25 cannot be fitted on its own.** In July–October, the share of
   filters with PTFE flow below 90 % fell from 0.9–2.1 % (2020–2023) to 0.29 % (2024) and 0.06 % (2025). Short PTFE runs
   (under 23 h) rose to 1.5 % and 2.1 %. The 2024–25 fire seasons have too few dark filters for a ceiling (darkest group
   τ 0.29; τ∞ runs to the bound). In 2017–2023, under the old practice, the bend is already there (τ∞ 1.29, 1.17–1.68).

## The data, and what flags exist

- `results_hips.csv` and `results_tor.csv` have the same 11 columns: MatchedFilterId, MatchedAnalysisId, Site, SamplerModuleId,
  SampleDate, Parameter, Value, AverageFlowRate, ElapsedTime, SampleDepositArea, LotNumber. **There is no status, flag or
  validation column.** HIPS has only fAbs; TOR has EC, EC1, OC, OPTR, OPTT.
- FED flags come from the validated IMPROVE cache (`improve_io.load_improve_clean`, 2005–2018, valid rows only) and from the
  raw yearly exports for 2019–2025 (`research/ftir_hips_chem/output/tables/improve_tor_fractions/raw/`), which keep the
  invalidated rows too. Lab and FED rows are matched on site and date, with the sampler (POC) chosen by matching fAbs, flow and EC.
  FED has no fAbs for June to December 2021 (9,423 lab samples without an fAbs status).
- Relevant provider flags (FED definitions): **CG**, flow below 18 L/min for more than 6 h (valid, V6); **CL**, flow below 15 L/min for
  more than 6 h (missing, M3); **LF / RF**, flow more than 10 % / 20 % off nominal (V6); **TO**, timing outside normal
  bounds; **SD**, short duration; **XX**, damaged filter (M2).
- In the published sample set: fAbs flagged CG 302, CL 58 (FED marks these missing as clogged, but HIPS and TOR values are in
  the lab tables), LF 3,055, TO 1,113, XX 2. In July–October 2017–25, 39 % of filters above τ 2 carry a clog flag.

## Flow

Flow ratio is a sample's AverageFlowRate over the median of the same site, sampler module and year.

| | PTFE (HIPS) | quartz (TOR) |
|---|---|---|
| below 95 % of nominal | 2.09 % | 2.10 % |
| below 90 % | 0.43 % | 0.30 % |
| below 80 % | 0.12 % | 0.05 % |
| below 50 % | 0.02 % | 0.004 % |

Low PTFE flow follows darkness, as clogging should. In July–October 2017–25 the share below 90 % is 0.2 % at τ < 0.3,
9 % at τ 0.75–1, 34 % at τ 1.5–2 and 56 % above τ 2. The PTFE volume falls about 5 % below the quartz volume on the
darkest filters. The quartz module clogs far less. By month, low flow peaks in August and September and again in
December and January.

## Ceiling under each exclusion, 2017–2025

Same grouping (previous sample's TOR EC) and fit as published, 200 resamples of whole sites. With groups of at least 150
(published), dropping a few dozen filters can push the darkest group out of the fit, so the table also gives groups of at
least 75, which keep it.

| Exclusion | Jul–Oct τ∞ (90 % CI), n | min 75 | Nov–Jun τ∞ (90 % CI), n | min 75 |
|---|---|---|---|---|
| Published (20–45 m³ on both) | 1.42 (1.21–1.71), 48,899 | 1.39 (1.19–1.69) | 3.20 (2.03–4.68), 93,041 | 3.20 (1.96–4.48) |
| PTFE flow ≥ 95 % nominal | 1.54 (1.34–2.16), 47,818 | 1.33 (1.11–1.87) | 2.74 (2.25–5.61), 91,267 | 2.85 (2.14–4.92) |
| PTFE flow ≥ 90 % | 1.53 (1.22–1.83), 48,588 | 1.46 (1.20–1.69) | 2.76 (2.09–4.79), 92,774 | 2.99 (2.04–4.48) |
| PTFE flow ≥ 80 % | 1.39 (1.21–1.75), 48,832 | 1.38 (1.19–1.66) | 3.07 (2.00–4.69), 92,982 | 3.07 (1.96–4.28) |
| Both modules ≥ 90 % | 1.53 (1.22–1.83), 48,550 | 1.46 (1.20–1.68) | 2.76 (2.09–4.79), 92,609 | 3.00 (2.04–4.48) |
| Full-duration runs (≥ 23 h) | 1.42 (1.22–1.73), 48,313 | 1.38 (1.18–1.70) | 3.19 (2.07–4.73), 92,111 | 3.19 (1.97–4.52) |
| Volume filter off | 1.16 (1.04–1.43), 49,055 | 1.16 (1.03–1.36) | 2.93 (1.92–4.45), 93,175 | 2.93 (1.77–3.92) |
| FED CG/CL removed | 1.47 (1.24–1.72), 48,757 | 1.35 (1.20–1.68) | 3.21 (2.00–4.66), 92,935 | 3.21 (2.00–4.32) |
| FED flow/timing flags removed | 1.52 (1.21–1.80), 47,462 | 1.35 (1.18–1.66) | 2.87 (2.04–4.91), 91,271 | 3.40 (2.02–4.51) |
| FED-invalid removed | 1.43 (1.21–1.70), 48,871 | 1.42 (1.21–1.66) | 3.15 (1.99–4.75), 93,009 | 3.15 (1.95–4.49) |
| Any FED provider flag removed | 1.53 (1.22–1.83), 47,249 | 1.36 (1.19–1.67) | 2.87 (2.06–4.88), 90,892 | 3.45 (2.01–4.49) |
| L from the PTFE volume | 1.47 (1.26–1.82), 48,899 | 1.44 (1.23–1.74) | 3.44 (2.12–4.90), 93,041 | 3.44 (2.03–4.62) |
| Strict: ≥ 90 % both, full runs, no flow flag, L PTFE | 1.65 (1.27–1.98), 47,224 | 1.52 (1.25–1.75) | 2.92 (2.10–5.09), 90,867 | 3.22 (2.08–4.70) |

The published numbers reproduce exactly (July–October 2017–25 n 48,899, τ∞ 1.42; November–June n 93,041, τ∞ 3.20).

## Caveats

- Nominal flow is the site-module-year median, so a sampler that runs low all year is not caught. The absolute 18 L/min cut
  covers that and gives the same answer.
- Filters FED invalidated before 2019 are not in the validated cache, so pre-2019 flags cover only valid rows. In practice the
  lab tables also hold few FED-invalid samples from 2019–2025 (64 in the published set).
- Clogged filters that were never reported (the old "XX" practice) cannot be tested: they are absent from both the lab
  tables and FED. Their absence would most likely remove dark, low-reading smoke filters, which weakens the bend rather than creating it.
- The 2024–25 fire seasons have too few dark filters for a fit, so the switch-off practice cannot be tested on the ceiling directly.
- The within-group comparison by previous-sample loading is confounded (low-flow filters carry more EC than their group-mates);
  the matched comparison by own loading is the fair one, and it is what finding 2 uses.

## What is left

The fire-season bend is a property of ordinary, full-flow July–October filters since 2017. Low flow, clogging flags, short
runs and the PTFE/quartz volume mismatch are ruled out as its main cause. Smoke composition (TOR charring of smoke OC, brown
carbon) and deposit structure stay open.
