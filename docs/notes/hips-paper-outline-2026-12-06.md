# HIPS paper outline, revision 3 (6 December 2026)

Supersedes [revision 2](hips-paper-outline-2026-12-05.md). [hips-paper-outline-2026-12-04.md](hips-paper-outline-2026-12-04.md)
still holds the full reference list and the 4 Dec tables. Revision 3 corrects the 5 Dec composition result and adds the sulfate test
(below). Tests behind it:

- **Composition, sulfate and the SPARTAN sites (6 Dec):** [hips_bend_sulfate_addis_20261206.ipynb](../../research/improve_hips_offset/hips_bend_sulfate_addis_20261206.ipynb).

- **Soot on HIPS:** [jeronimo_soot_hips_vs_ec_20261205.ipynb](../../research/improve_hips_offset/jeronimo_soot_hips_vs_ec_20261205.ipynb).
- **IMPROVE by composition:** [improve_bend_by_composition_20261205.ipynb](../../research/improve_hips_offset/improve_bend_by_composition_20261205.ipynb).
- **SPARTAN SOPs and the filter photo:** [spartan_sop_deposit_pattern_20261205.ipynb](../../research/improve_hips_offset/spartan_sop_deposit_pattern_20261205.ipynb).

Working title: *HIPS absorption is not proportional to black carbon on heavily loaded filters: where it starts, why, and what
SPARTAN should report.*

Wording rules from the meetings:
- Say SPARTAN and IMPROVE by name, never "us" and "them".
- Filters past the cut have **compromised Fabs**; never call them lost filters.
- Say "loading effect", not "saturation".
- The asymptote is **τ∞**.
- a (absorption per µg) is not α.

Public-safe: there are no Phoenix drain-disc data here.

## What changed on 6 December

1. **The 5 Dec composition contrast was overstated.**
   - Non-EC mass per EC and OC/EC both have EC in the denominator. A pooled third therefore mixes light, organic-rich filters (which
     read more τ per EC) with heavy, EC-rich ones, and the mixture looks more bent than any part of it.
   - In tenths, the ceilings run from 4.5 [4.0, 6.1] in the most EC-rich tenth to 2.1 to 2.6 elsewhere (tenths whose darkest group
     passes τ 0.35). The 3.4 against 1.3 of revision 2 is withdrawn, and so is "organic-rich deposits bend most".
2. **Non-EC mass per EC cannot explain Addis.**
   - Addis carries 3.9 µg of other mass per µg of EC; only 0.4 % of IMPROVE filters are that EC-rich. Its OC/EC (1.35) is at
     IMPROVE's 1st percentile.
   - On the IMPROVE trend Addis should bend *less* than IMPROVE. It bends more.
3. **Sulfate share is the axis that holds in both networks.** It is divided by PM2.5, not EC, so it has no such artefact.

   | Population | τ∞ [5 to 95 %] |
   |---|---|
   | IMPROVE, lowest-sulfate fifth (sulfate under 15 % of PM2.5) | 1.77 [1.25, 2.35] |
   | IMPROVE, the other four fifths | 3.2 to 7.1, intervals open at the top |
   | IMPROVE, low sulfate, July to October | 1.26 [1.02, 1.38] |
   | IMPROVE, low sulfate, November to June | 3.23 [2.03, 4.41] |
   | Addis (sulfate share 0.15), HIPS against the aethalometer | 1.90 [1.79, 1.99] |
   | Delhi (sulfate share 0.20), HIPS against the aethalometer | 1.73 |

   - Non-EC mass per EC is about the same in every sulfate fifth (23 to 29), so this is not the item 1 artefact.
   - In IMPROVE the low-sulfate bend is entirely the fire season: low sulfate marks wildfire-smoke deposits.
4. **The SPARTAN network shows the same thing.**
   - For each site, the extra bend is its exponent b (log HIPS on log FTIR EC) minus the b the IMPROVE curve predicts from its own
     filters. Across the 12 sites with a well-measured b, the extra bend follows sulfate share: Spearman ρ 0.87 (p 0.0003).
   - It still holds with the three lowest-sulfate sites (Talca, Santiago, Addis) left out: ρ 0.72, p 0.03.
   - Low-sulfate sites bend more than IMPROVE predicts: Talca −0.33, Santiago −0.22, Addis −0.11. Sulfate-rich sites bend less:
     Taipei +0.14, Pretoria +0.10, Johannesburg +0.10.
   - In a weighted fit, sulfate stays significant alongside OC/EC or soil share. With sulfate held fixed, higher OC/EC adds to the
     bend and soil reduces it.
   - Nitrate, K per EC (a biomass marker), EC share and non-EC mass per EC show nothing.
5. **The Addis puzzle is largely answered.** Addis sits where IMPROVE's lowest-sulfate fifth sits and bends as that fifth does. The
   common thread is deposits dominated by primary combustion particles with little sulfate: wildfire smoke at IMPROVE; charcoal,
   traffic and wood smoke at Addis, Santiago and Talca.

## What changed on 5 December

1. **HIPS itself does not saturate.**
   - Data: 12 flame-soot filters (Jeronimo et al. 2020). The PTFE copy was read on HIPS at AQRC; the quartz copy, collected
     side by side, gave TOR EC.
   - Result: τ is a straight line from 0.21 to 2.56. MAC is 11.5 on the lightest filter and 10.5 on the darkest. The ceiling fit
     wants τ∞ ≈ 28, and the bootstrap keeps it above 18.
   - Consequence: the meeting phrasing "a fundamental limit on how much optical depth HIPS can see" is wrong. τ∞ belongs to the
     deposit, not to the instrument.
2. **On IMPROVE the bend depends on what else is on the filter.** Each filter is split by the previous sample's composition, the
   same trick as the published fit.

   | Split (previous sample) | Bottom third τ∞ | Top third τ∞ |
   |---|---|---|
   | Non-EC mass per EC | 3.37 [2.68, 4.13] | 1.28 [1.04, 1.54] |
   | OC/EC | 2.87 | 1.21 |
   | Soil share | 1.44 | 4.29 |
   | Sulfate share | 1.78 | 3.9 to 5.4 |

   Within each loading group, the filters with more non-EC mass read about 25 % more τ per EC at light loadings and 10 to 25 % less
   past τ 0.35. It is strongest from July to October.

   **Corrected 6 Dec:** the first two rows are overstated (EC is in their denominators); see "What changed on 6 December". The
   sulfate row stands and is now the main composition result.
3. **SPARTAN filters carry a grid pattern, but it is too sparse to make the Addis bend.**
   - Fig. S7 of Oxford et al. (2026) shows a square grid: 13.5 cells across the deposit, pitch about 1.5 mm. Thin lines cover about
     15 to 23 % of the deposit.
   - Warren's two-zone model fitted to the 168 Addis HIPS-against-aethalometer points:
     - With f held at those line fractions, α runs to infinity and the fit is ΔAICc 41 to 209 worse than our curve.
     - The data want about half the deposit thin, by a factor of about 12 (close to Warren's α 10).
4. **The SPARTAN SOPs:**
   - UV-Vis runs on every filter.
   - The deposit area is given as 3.1 cm² in the 2019 BC SOP and 3.53 cm² in the 2026 XRF SOP. AQRC's HIPS Fabs uses 3.53.
   - The lab corrects XRF for deposit inhomogeneity and for mass loading, but not HIPS.

---

## 1. Introduction

- **The question.** HIPS (UC Davis AQRC, 633 nm) gives absorption and BC for IMPROVE, CSN and SPARTAN. SPARTAN reports HIPS BC at
  MAC 10 (Ren et al. 2025). At SPARTAN's darkest sites, HIPS and FTIR EC disagree.
- **The earlier reading and its correction.** At AAAR 2026 and the MAIA science team meeting, the disagreement was read as a problem
  with FTIR EC. This paper shows it is HIPS on heavily loaded filters.
- **Prior work.** White et al. (2016, 2025) correct IMPROVE HIPS for screen-pattern pixelation (α), and say the error is worst near
  fires and cities. Filter-loading corrections for aethalometers and PSAPs are a long-standing precedent; Duysens (1956) gives the
  sieve model. HIPS has no absorbing reference standard: the SOP checks only that it repeats, and Bond et al. (1999) calibrated it
  at ambient loadings only.
- **Contributions.**
  1. HIPS is not proportional on heavy filters in three networks.
  2. Where it starts.
  3. It is not the instrument; it depends on the deposit, and most on low-sulfate combustion deposits, in both networks.
  4. A per-filter correction for qualitative use.
  5. What SPARTAN should report and how much air it should sample.

## 2. Data and methods

- **Data.**
  - IMPROVE, 2005 to 2025: 347,936 filters with HIPS and TOR EC.
  - CSN against IMPROVE on matched days (EPA AQS 63102).
  - SPARTAN, all public filters: Addis 233 with Fabs and volume, plus FTIR EC.
  - Addis and Delhi MA350 aethalometers.
  - Jeronimo et al. (2020) soot filters (Mendeley Data, CC BY 4.0).
  - SPARTAN SOPs and the Oxford et al. (2026) filter photo.
- **Quantities.**
  - τ: HIPS optical depth, the primary variable.
  - Fabs: in the supplement.
  - L = a·M: the optical depth a filter would have if every µg of EC were read as on a light filter. a = 0.0372 µg⁻¹ on 3.53 cm²
    (13.1 m²/g).
- **The grouping trick.** Filters are grouped by the *previous* sample's TOR EC at the same site, so neither instrument's
  measurement errors on the filter itself set its group. Never group by HIPS's own τ; that hides the bend.
- **Fits.**
  - The hyperbola τ = L/(1 + L/τ∞), with log residuals.
  - Site-resampled 90 % intervals.
  - Deming regression for the SPARTAN crossplots, λ 2.96 at MAC 10.
- **Correction.** L = τ/(1 − τ/τ∞) per filter. Above the cut, only the excess is corrected (factor ÷ 1.25, no step).

## 3. Results

### 3.1 HIPS bends away from thermal EC on heavy filters

| Claim | Figure (gallery id) | Status |
|---|---|---|
| Every IMPROVE filter bends, not only the group medians | `hl-bend` count grid + medians + fit | done |
| Same in Fabs; the bend sits at a loading, not a concentration | `hc-fabs` (supplement) | done |
| Not TOR: CSN over IMPROVE leaves 1 near τ 0.40 to 0.45 | `wp-csn` | done |
| Not FTIR: Addis HIPS against the MA350 bends (τ∞ 1.90 [1.79, 1.99]); the aethalometers are linear against FTIR EC (log-log 1.10 Addis, 1.00 Delhi) | `sc-addis-aeth`, `fc-aeth` | done |

### 3.2 Where it starts: the τ 0.45 cut

- Model-free onset:
  - Flat to τ about 0.2.
  - 10 % lost by 0.31 to 0.40.
  - Breakpoints 0.21 to 0.33.
  - 14 to 21 % lost at 0.45.
- Present 0.45 as **the point where about a fifth of the signal is lost**, and 0.3 to 0.35 as where the loss becomes measurable.
  Details: [hips-cut-sensitivity-2026-12-04.md](hips-cut-sensitivity-2026-12-04.md).

How many filters it touches:

| Population | Past τ 0.45 |
|---|---|
| Rural IMPROVE | 7 % |
| Urban IMPROVE | 65 % |
| Delhi | 62 % |
| Addis | 100 % |

Site ranking: `hn-strips`.

### 3.3 It is not the instrument (new, 5 Dec)

- **Claim:** HIPS reads pure soot proportionally up to τ 2.56. τ∞ is not a HIPS constant.
- **Figure:** soot HIPS against TOR EC, with the IMPROVE curve overlaid (soot notebook).
- **Caveats:**
  - Only 12 filters, from one burner.
  - The duplicates were collected side by side, not on one filter.
  - Each was loaded in 10 to 100 s at about 5 cm/s.
  - The filter support is not stated; a cellulose pad is likely.

### 3.4 It depends on the deposit (5 Dec; revised 6 Dec)

- **IMPROVE composition: sulfate share.**
  - The lowest-sulfate fifth bends hardest (τ∞ 1.77); the other fifths reach 3 or more.
  - Within the lowest fifth, only July to October bends (1.26); November to June looks like the rest (3.23).
  - Non-EC mass per EC and OC/EC are shown in the supplement in tenths, with the warning that splits on them mix loading with
    composition.
- **SPARTAN network.**
  - Extra bend (b minus the IMPROVE prediction) against site sulfate share, 12 sites, ρ 0.87.
  - Addis and Delhi aethalometer ceilings (1.90, 1.73) placed on the IMPROVE sulfate axis: they sit on the lowest fifth.
  - Figure: two panels, IMPROVE ceilings by sulfate fifth with the Addis and Delhi stars, and the SPARTAN site plot (sulfate notebook).
- **SPARTAN deposit.**
  - The visible grid is real but too sparse to make the Addis bend. The data need about half the deposit thin.
  - Face velocity does not rank the bends: soot about 5 cm/s with no bend, SPARTAN about 24 cm/s with τ∞ about 1.9, IMPROVE about
    108 cm/s with τ∞ about 2.3.
  - Figure: photo inset plus the two-zone fits (SOP notebook).
- **Physical picture.** Duysens' sieve: τ∞ is the mean number of absorbing clumps along a line of sight. The two-zone model is the
  two-level special case. A working hypothesis, not tested here: sulfate-rich particles take up water and spread on the membrane,
  giving a more even layer, while dry primary combustion particles (soot, char, smoke) build clumpy layers, so τ∞ falls. Sulfate is a
  marker in this paper, not a demonstrated cause.
- **Tension to state.** The flame-soot filters carry no sulfate and are linear. Lab soot loaded in seconds at 4.9 cm/s on clean
  filters is not a heavy ambient deposit built over days, so "no sulfate" alone does not make a deposit bend.
- **What this cannot settle.**
  - On IMPROVE smoke filters, HIPS reading low cannot be separated from TOR reading high (charring). CSN July to October (2.04) and
    November to June (2.44) overlap, so part of the IMPROVE fire-season excess may be TOR.
  - The SPARTAN site exponents are against FTIR EC, which is calibrated to TOR, so a composition-dependent FTIR error could mimic the
    site pattern. Errors in FTIR EC also flatten b more at sites with a narrow loading range.
  - The FTIR-free checks are the Addis and Delhi aethalometers. Both bend, at the low-sulfate value. An aethalometer at a
    sulfate-rich dark site (Johannesburg or Pretoria) would be the decisive test: the sulfate reading predicts little or no bend there.

### 3.5 Correcting above the cut (qualitative only)

| Site | As reported | Corrected | Notes |
|---|---|---|---|
| Addis, all 233 | 2.27x − 6.01 | 0.54x − 0.05 | MAC for slope 1 is 18 [14, 30]; the poster's 189 give 2.31x − 6.17 → 0.55x + 0.01 |
| Delhi | below 0.45: 0.90x + 0.14 | past 0.45 only: 0.80x + 0.11 | |

- Excess-only rule across 23 SPARTAN sites: median |b − 1| 0.16 against 0.20 measured; 11 sites move closer to 1, 3 move away.
- Gallery: `hl-against-hips`, `hc-cut`, `hn-check`, `hn-rules`.

## 4. Discussion

- **Relation to White et al. (2025).** Parallel, not contradicting. IMPROVE has screen pixelation plus, on its darkest filters, the
  loading effect. SPARTAN's filters are far darker. Side by side, with the equivalence (α 10 ≈ τ∞ 2.96; 2.26 ≈ α 15.4) as
  mathematics only: `alpha-tau`. Keep τ∞.
  - 5 Dec refinement: SPARTAN filters *do* carry a grid, as Ann noted ("much smaller, much less"). The mechanism is the
    clumping, not the bars.
- **The Addis puzzle (largely answered, 6 Dec).**
  - On non-EC mass per EC, Addis should bend least; it bends at τ∞ about 1.9. On sulfate share it sits with IMPROVE's lowest-sulfate
    fifth (1.77), which bends the same.
  - What remains open: why low-sulfate, EC-rich charcoal and traffic deposits behave like wildfire smoke. The cartridge grid (3.4), the
    9-day intermittent sampling and the aethalometer's loading correction stay as secondary candidates; none is needed to explain the
    level any more.
- **Which τ∞ for SPARTAN.** Since τ∞ is deposit-specific, carrying IMPROVE's 2.26 to SPARTAN needs a reason.
  - SPARTAN's own value (aethalometer, about 1.9) implies an Addis MAC of 20 to 30, which is physically odd.
  - 6 Dec: the sulfate result now *supports* about 1.8 to 1.9 for low-sulfate sites (IMPROVE's matched fifth gives 1.77 without any
    SPARTAN data), and suggests a single network-wide τ∞ is the wrong frame: sulfate-rich sites may need little or no correction.
  - Decision for Ann, reopened: (a) keep 2.26 with 1.9 to 2.6 as the sensitivity (3 Dec position); or (b) a sulfate-dependent τ∞,
    about 1.8 below sulfate share 0.15 and 3 or more above 0.2. Option (b) is better supported but rests on 12 sites and one IMPROVE
    split; it also moves the Addis MAC toward the high end (about 25 to 30), so the MAC oddity becomes a finding to discuss rather
    than a reason to reject.
- **Deposit area.**
  - 3.1 against 3.53 cm² changes Fabs and every MAC from it by 14 %. It does not change τ or the cut.
  - Resolve with SPARTAN before quoting MAC 18 or Fabs thresholds (Addis about 110 Mm⁻¹).
- **Wider use.** Any network using optical filter absorption on heavy or smoky filters (IMPROVE urban and fire-season filters, CSN,
  SPARTAN) should treat values past τ 0.45 as compromised.

## 5. Conclusions and recommendations for SPARTAN

1. Report **FTIR EC** as the EC/BC measurement.
2. Keep HIPS for QC. Flag filters past τ 0.45 as having compromised Fabs. Use the excess-only correction as qualitative guidance.
3. Sample less air at dark sites, holding the 90th-percentile filter at τ 0.45:

   | Site | Maximum volume |
   |---|---|
   | Addis | 2.5 m³ (35 % of today's) |
   | Bujumbura | 3.2 m³ |
   | Dhaka | 3.8 m³ |
   | Delhi | 2.1 m³ (its 6 h runs already meet this) |

4. Ask the lab to treat HIPS like XRF: account for loading and deposit, and state the deposit area.

## Supplement

- Fabs versions of every figure.
- The algebra linking α and τ∞.
- Single-filter fits.
- Cut sensitivity tables.
- Low-flow and clog-flag tests (the fire-season ceiling is not low flow).
- Composition in tenths (non-EC mass per EC, OC/EC), with the mixing warning; sulfate fifths and the season split.
- The SPARTAN site table (exponent, prediction, extra bend, composition) and the robustness checks.
- Two-zone profile fits.
- The SOP table.

## Kept out of this paper (Ann, 3 Dec)

- FTIR baselining (raw spectra are used, as in the EC calibration).
- The aethalometer loading constant.
- VIBES/AIRSpec speed-ups (for Satoshi).
- Fixing IMPROVE's extreme filters, which carry both problems: mention only.
