# FTIR EC falls for filters sampled from August 2025: a change in the measurement (23 December 2026)

From August 2025, SPARTAN's FTIR EC is lower against HIPS and against PM2.5. The database snapshot of 3 December 2026 points to
the measurement rather than the air. Script:
[`ftir_ec_blank_step.py`](../research/ftir_ec_phase3/scripts/ftir_ec_blank_step.py). The spectra and the snapshot are private.

## What was found

1. **The deployed calibrations are reproduced.** Applying each lot's stored calibration to the raw spectra returns the reported EC
   (median ratio 0.997 for lot 251, n 1,754, and 0.998 for lot 253, n 218).
2. **Field blanks step down on one instrument.** On instrument 2 (serial 151), lot 251 field blanks read 2.8 µg of EC per filter
   from January to 24 October 2025 (n 26) and 0.6 µg from 24 November 2025 (n 66): a step of −2.3 µg [−2.5, −1.9].
   That is about 0.3 µg/m³ at 7 m³. Instrument 1 (serial 823) reads 1.6 µg before (n 133) and 1.5 µg after, but only 4 blanks
   were run after.
3. **The high values had built up.** The same instrument's blanks read −0.1 to 0.6 µg in late 2022 and early 2023, then rose to
   2.7 µg by early 2025. The low values since November 2025 are nearer to zero, where a blank should be.
4. **The sampling date hides the analysis date.** Of the 332 filters sampled from August 2025, 331 were measured after the change.
5. **The calibration changed too.** Lot 253 has its own EC calibration, loaded on 14 November 2025. On the lot 253 spectra it gives
   17 % less EC than the lot 251 calibration (median, n 163).

## How much this explains

FTIR EC ÷ HIPS BC (HIPS corrected with τ∞ 2.26), filters measured after the change ÷ before, with effects for each site and
quarter, over the ten sites with both (lots 251 and 253):

| EC used | Ratio | n |
|---|---|---|
| As reported | 0.88 [0.84, 0.93] | 1,185 |
| Less the median blank of its lot, instrument and period | 0.98 [0.94, 1.03] | 1,151 |
| The same, with every filter on the lot 251 calibration | 1.01 [0.95, 1.05] | 1,151 |

So the blank shift is large enough to account for the drop.

## What is not shown

- **It is not proof.** Only 43 filters were sampled before August 2025 and measured after the change, 26 of them at Addis, and
  they do not show a clear drop of their own. With sampling date and measurement date in one model, the reported EC follows the
  sampling date (0.83 [0.76, 0.91]) and not the measurement date (0.99 [0.93, 1.06]). The two dates are almost the same variable
  here, so the model cannot separate them well.
- **The cause is unknown.** The snapshot has no note of a repair. Between the two runs the background signal rose by about 4 % and
  the detector's non-linearity terms changed.
- **No correction is proposed.** Blank subtraction is used here as a test only.

## What would settle it

- Ask the FTIR team what was done to instrument 151 between 24 October and 24 November 2025.
- Measure again about ten filters that were first run on it between January and October 2025.
