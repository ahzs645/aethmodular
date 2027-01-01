# Decision backlog, sorted by who has to decide (3 December 2026)

[open-items.md](../open-items.md) carries about twenty open decisions, some waiting since 10 Nov. Most do not need Ann or Satoshi:
they are QC calls with one defensible answer, or analysis choices the evidence already settles. This note sorts every item
into three groups, says what we decided and why, and lists the implementation step. Data changes are batched into one rebuild
(the [Colab run sheet](colab-runsheet-2026-12-03.md), step 5), so the gallery, notebooks and saved tables move together.

## A. Decided by us (no one to contact)

| Item | Decision | Why it is ours | Step |
|---|---|---|---|
| HIPS ceiling τ∞ | Operate at 2.26, sensitivity 1.9 to 2.6; drop ≈ 3 for SPARTAN | The aethalometer test separates the readings ([hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md)); no change to the gallery | done |
| ETAD-0139's flat scan (SampleAnalysisId 1626) | Drop it | A failed acquisition (peak-to-peak 0.0019 against a median 0.43, r −0.18 with the good scan); not a second opinion on the filter | run sheet 5 |
| Repeat scans (22 ETAD filters) | One vote per filter: average a filter's scans | 21 of 22 groups agree (r ≥ 0.995); averaging stops 22 filters counting two or three times in every median | run sheet 5 |
| ETAD-0158 (laboratory memo: large hole) | Exclude from `filters.json`, reason "documented large hole (lab memo)" | Documented physical damage is a standard exclusion; Filters → excluded: Include still brings it back | run sheet 5 |
| Flat network scans (11 spanning < 0.05 absorbance, three with QC code 1) | Drop any scan spanning < 0.05 absorbance before network EC is read, whatever its QC code | The rule rests on the spectrum, so it does not wait for the code definitions (still worth asking, group C) | run sheet 5 |
| IMPROVE deposit area | 3.53 cm² | Every HIPS computation since November (linearise, ceiling, α–τ, filter checks) uses 3.53; the 3.5 in six older notebooks gives a 0.86 % offset. Confirm the value in IMPROVE TI 276C (run sheet 6) before regenerating | run sheet 6 |
| Season-specific Addis results: calendar | `belg_feb` primary (Ethiopian Meteorological Institute), `dry_feb` as a named sensitivity, said in Methods | Already the gallery and new-reporting default; the poster and paper only need to say so | Methods sentence |
| VIBES: converged (v2) run as default | Yes for new work; cut a data release; keep 19 Oct beside it | EC unchanged on 3,529 PM2.5 scans, median 5 % on the 97 early stops; the WebAssembly solver matches Python to 1e-9. Telling the VIBES authors about early stops is optional (group C) | run sheet 7 |
| Season calendars: the climate score | Adopt it as the standard check for a new or changed calendar. Publish `local_2026_12` with December in winter at Delhi, Jaipur and Kanpur and standard quarters at Kaohsiung; keep `local_2026_10` for frozen outputs; flag Bujumbura as weak under both | Display calendars are versioned and named in every result, so a new version breaks nothing frozen | later (gallery) |
| HIPS handling across the network (11 Nov, items 1, 2, 4, 5) | Carry τ beside every HIPS value; use HIPS as an FTIR yardstick only on filters losing ≤ 20 %, linearised; show linearised-for-all only as a labelled sensitivity; make `aeth hips screen` the standard step | Ann settled the frame on 24 Nov (SPARTAN reports FTIR EC; corrected HIPS is QC), and these follow from it | gallery work |
| Delhi run-length numbers | Never quote b_V "± 0.05" or τ∞ from it | 30 Nov correction; status docs now say so | done |
| Beijing as ceiling evidence | Drop it; list it with Santiago, Mexico City, Abu Dhabi and Talca as sites where HIPS–FTIR is not a loading effect | Its aethalometer bends against FTIR EC too (3 Dec, C) | done |
| PM2.5 on ETAD-0094 to 0104 | Keep the newer SPARTAN release's value; record which release each side read | A provenance fix | run sheet 5 |
| ftir_36 per-filter di-PLS predictions; envelope export exclusions; later Addis and Bishoftu filter rows | Export them (all three are listed code tasks) | Mechanical | run sheet 8 |

## B. Needs Ann and Satoshi (one agenda)

Each changes a product other people use (SPARTAN network EC) or commits the group to a test before its data arrive. Proposed
answers are given so the meeting decides rather than discusses.

1. **The QC-failed IMPROVE training spectrum (TONT1, filter 2008808).** Proposed: leave it out of new calibrations. It does not
   change IMPROVE scores (RMSE 3.85 against 3.87 µg) but moves SPARTAN PM2.5 EC by a median 17 % (−64 % at PRFJ to +51 % at ILHA).
   Refreezing the k 4 model changes network EC, which is why it is theirs.
2. **Training range and k, as one choice.** Proposed: no change to the frozen model until thermal EC on SPARTAN filters exists;
   meanwhile quote EC with the per-site spread and judge calibrations on intercept and R² against linearised HIPS, not slope.
   The Calibration tab's slope box is replaced by intercept (19 Nov).
3. **The pass rule for the Addis city TOR filters.** Proposed as written in open-items (k 18, anchored baseline, OC/EC < 2.5, TOR
   EC ≥ 15 µg, ≥ 10 filters, median FTIR ÷ TOR with a 90 % bootstrap interval inside 0.8 to 1.25). It has to be agreed before the
   filters arrive. Add: HIPS on the same filters, a few loaded to Addis optical depth (closes the MAC, see below).
4. **What the paper says about the Addis level.** Proposed: the loading effect is the headline; the MAC is reported as 18 [14, 30]
   (τ∞ 2.26, sensitivity 1.9 to 2.6), with the paired experiment and the TOR filters as the measurements that close it.
5. **The paired light/dark experiment and the Addis volume.** Proposed: request the paired run (20 pairs) from SPARTAN; hold the
   request to cut Addis's volume until the pairs are in, since a cut changes the series the pairs are calibrating.

## C. Needs someone outside the group

Drafts for all of these are in [outreach-drafts-2026-12-03.md](outreach-drafts-2026-12-03.md).

| Who | Ask |
|---|---|
| SPARTAN | The paired experiment (two SS5 slots, same days, one run a quarter as long); the QC codes 0, 1, 2, 6 in the 19 Oct bundle; HIPS on Addis field blanks; what `HIPS_Uncertainty` and `HIPS_MDL` represent; the 98 blank-looking sample scans (e.g. ZAJB-0075 to 0080); CODC's identity (no filters yet, so low priority); whether the 4-site filters were in the FTIR training set |
| Warren White | Phoenix drain-disc deposit uniformity and use; what closes the CSN gap if α < 10; whether SPARTAN's holder would pattern at 1.4 L/min/cm²; whether the corrected IMPROVE product is out and its α |
| The FTIR laboratory | ETAD-0037-5: is the spectrum or the reference wrong (2.87 µg/m³ OM reported on a flat scan) |
| VIBES authors | Optional: the 97 early stops under the original solver, and the converged run |

## Not open any more

- The Addis offset headline (Ann, 24 Nov: HIPS is the main problem; paper parallel to White et al. 2025).
- Delhi placebo (semi-volatile PM2.5, 30 Nov) and "not every filter is affected" (scatter, 30 Nov).
- One ceiling or one per site (one; 30 Nov and 3 Dec).
