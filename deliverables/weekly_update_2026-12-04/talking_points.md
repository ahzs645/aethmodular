# Weekly update, week of 30 Nov – 4 Dec 2026: talking points

**One breath:** HIPS reads low on heavily loaded filters (τ ≳ 0.45); FTIR EC does not. IMPROVE shows the bend on all
348k filters, and CSN–IMPROVE pairs show it with no TOR involved. Every Addis filter is past 0.45. Linearising Addis with
τ∞ 2.26 takes the FTIR-on-HIPS intercept from −6.17 to 0.0 µg/m³. SPARTAN should report FTIR EC and use HIPS past 0.45 for QC only.

## Numbers on the slide (all from committed gallery bundles; `make_figures.py` asserts the Addis fit)

| Quantity | Value | Source |
|---|---|---|
| IMPROVE filters / sites | 347,936 / 210 | `hips_linearise/improve_density.json` |
| Operating ceiling | τ∞ 2.26, sensitivity 1.9–2.6 | `docs/hips-ceiling-position-2026-12-03.md` |
| Cutoffs | τ 0.45 (20 % under-read), 0.68 (30 %) | `docs/hips-loading-protocol.md` |
| CSN–IMPROVE pairs | 2,372 (4 sites, Aug 2020 – Dec 2025) | `hips_linearise/csn.json` |
| Addis fit, reported → linearised | 2.31x − 6.17 → 0.55x + 0.01 (Deming λ 2.96, MAC 10, n 189) | `hips_linearise/linearise.json` |
| Addis MAC for slope 1 | 18.3 [14, 30] | ceiling-position doc |
| Addis filters past 0.45 | 233 / 233 (lowest τ 0.54) | `linearise.json` |
| IMPROVE ceiling by season | 1.42 Jul–Oct, 3.26 Nov–Jun | `docs/hips-alpha-tau-2026-11-30.md` |
| α ↔ τ∞ | α 10 ≈ τ∞ 2.96; τ∞ 2.26 ≈ α 15.4 | alpha-tau doc |

## Asks from this week's meeting with Ann (all open)

- [ ] Paper outline: HIPS is nonlinear → where it starts (0.45, with sensitivity) → theory and correction → relation to White et al. 2025 → what SPARTAN should report. Raw FTIR EC only; baseline-corrected (AIRSpec) EC is out of scope for this paper.
- [ ] References for the τ equation ("adapted from …", saturated-absorption literature).
- [ ] Sensitivity around τ 0.45 (rolling median, distance from 1:1).
- [ ] Correct only filters above 0.45. Fix the reversed "τ below 0.45" label in the gallery.
- [ ] IMPROVE density: widen x past 90 µg so every filter is shown (669 are outside the grid now).
- [ ] Say "SPARTAN" and "IMPROVE", not "us" and "them".

## Don't get caught

- The correction is qualitative. The Addis MAC level stays open (14–30) until the paired light/dark experiment or Addis TOR filters.
- On IMPROVE itself, White's α 10 averages closer to CSN (mean ratio 1.03) than our curve, which over-corrects the few pairs near the ceiling. By fit the two are not separable (7.3 % vs 8.7 % rms).
- Correcting all filters makes light-filter sites worse (Delhi slope 0.14 → 0.38 below 0.45).
- Kanpur (n 12) and Singapore (n 12) are small samples. Beijing's bend is not ceiling evidence (it is the aethalometer and site FTIR relation).

## Calendar

- Next week: AGU. Ann has visitors but will go through the talk with you.
- Week of Dec 14: meeting with Sina (Hossein and possibly Randall invited). Correct the AAAR "FTIR problem" message first, then demo the gallery (not for public use; ask before sharing or publishing).
- Dec 21 – Jan 1: Ann away. You're away the week after Christmas.
- Side task: share the ~150× faster AIRSpec code with Satoshi.
