# HIPS paper outline: HIPS is not linear on heavily loaded filters (draft, 4 December 2026)

Working title: *HIPS absorption is not proportional to black carbon on heavily loaded filters: a loading ceiling, where it
starts, and what SPARTAN should report.*

Asked for by Ann on 3 Dec 2026 ("formalize the outline this week"), in the order she sketched: what we know, where it starts,
the theory, how it relates to White et al. (2025), the correction, and the outcome for SPARTAN. Each section lists its claim,
the evidence already built (gallery chart id, doc, notebook) and what is still missing. Wording rules from the meetings: SPARTAN
and IMPROVE by name (never "us" and "them"); filters past the cut have **compromised Fabs** (never "lost filters"); "loading
effect", not "saturation" in prose to Ann; the asymptote is **τ∞ ("tau infinity")**; a (absorption per µg) is not α.

Public-safe: this outline uses no drain-disc data. The Phoenix drain-disc pairs stay out of the paper until Warren and Ann agree.

---

## 1. What we know: HIPS is not proportional at high optical depth

**Claim.** On IMPROVE, HIPS optical depth τ rises proportionally with thermal EC on the filter on light filters and then bends
over. The bend is in every filter, not only in group medians, and it is there in Fabs as well as in τ.

| Evidence | Where |
|---|---|
| Every IMPROVE filter (347,936, 2005 to 2025) as a count grid, group medians and the fitted curve | gallery `hl-bend` (IMPROVE, Every filter; Range: to 90 µg or to the darkest filter) |
| The curve is not an artefact of grouping: single-filter fits, every residual choice | `hc-fits`; [hips-bend-checks-2026-11-20.md](hips-bend-checks-2026-11-20.md) |
| Same bend in Fabs against EC; it sits at a filter loading (IMPROVE ~24, Addis ~110 Mm⁻¹), not a concentration | `hc-fabs` |
| Independent of TOR: CSN against IMPROVE on matched days (no TOR, no FTIR in the values) | `wp-csn` (now with a count-grid background) |
| Independent of FTIR at SPARTAN: HIPS against the Addis and Delhi aethalometers bends; the aethalometers are linear against FTIR EC (log-log 1.10 Addis, 1.00 Delhi) | `sc-addis-aeth`, `fc-aeth`; [hips-ceiling-evidence-2026-11-30.md](hips-ceiling-evidence-2026-11-30.md) |

**Decision (Ann, 3 Dec): main text or supplement.** Recommend **optical depth in the main text, Fabs in the supplement**: τ is what
the instrument sees, it does not depend on the sampled volume, and the cut is defined in it. `hc-fabs` is itself the argument:
in Fabs the bend lands at a different value for each network.

**Missing.** Nothing for the claim itself. Figure polish only.

## 2. Where it starts: the τ 0.45 cut and how firm it is

**Claim.** HIPS is not linear past about τ 0.45, certainly by 0.45 and possibly a little before.

Say plainly how 0.45 was first chosen: it is where the central ceiling (2.26) predicts a 20 % under-read (1 − 0.45/2.26 ≈ 0.80).
That makes it a model number. The paper therefore needs a model-free check, and has one:

- CSN ÷ IMPROVE Fabs on matched days leaves 1 at about τ 0.40 to 0.45 (`wp-csn`), with no TOR and no FTIR.
- Sensitivity analysis (Ann: "a rolling median ... to say the extent that it is a pretty hard good number"):
  [hips-cut-sensitivity-2026-12-04.md](hips-cut-sensitivity-2026-12-04.md), notebook
  `research/improve_hips_offset/hips_cut_sensitivity_20261204.ipynb`. Result (4 Dec; τ where HIPS has lost a share relative to
  light filters, 90 % site or site-month bootstrap, honest groupings only):

  | Method | 5 % lost | 10 % lost | 20 % lost | Breakpoint | Lost at τ 0.45 |
  |---|---|---|---|---|---|
  | CSN ÷ IMPROVE, days sorted by TOR that day | 0.39 [0.34, 0.42] | 0.40 [0.37, 0.45] | 0.51 [0.45, 0.58] | 0.33 [0.27, 0.39] | 14 % [9, 20] |
  | IMPROVE Fabs per TOR EC, grouped by previous sample | 0.26 [0.24, 0.30] | 0.31 [0.28, 0.35] | 0.45 [0.37, 0.67] | 0.21 [0.19, 0.23] | 20 % [17, 24] |
  | IMPROVE, previous and next sample | 0.26 [0.23, 0.30] | 0.32 [0.29, 0.34] | 0.44 [0.37, 0.61] | 0.21 [0.18, 0.24] | 21 % [17, 24] |

  **Reading.** The bend starts before 0.45: flat to τ about 0.2, 5 % lost by 0.26 to 0.39, 10 % by 0.31 to 0.40, breakpoints
  0.21 to 0.33. At 0.45 HIPS has lost 14 to 21 %, and 0.45 sits inside every honest 20 % interval. So present 0.45 as **the point
  where about a fifth of the signal is lost (the "compromised" cut)**, and 0.3 to 0.35 as where the loss becomes measurable. This
  matches Ann's "certainly by 0.45, maybe somewhat earlier". The model at τ∞ 1.9 to 2.26 brackets the measured loss. Sorting by
  HIPS's own τ hides the bend (7 % at 0.45) and must not be used. Caveats: losses are relative to light filters, which may
  already read a few per cent low; 2008 to 2016 loses 12 % at 0.45 against 24 % for 2017 to 2025 (check deposit area first);
  urban IMPROVE has no light filters of its own, so the urban case rests on the CSN pairs.

How many filters it touches (quote these, not "the 98th to 99th percentile"):

| Population | Past τ 0.45 | Past τ 1.016 (White's screen limit) |
|---|---|---|
| Rural IMPROVE | 7 % | 0.6 % |
| Urban IMPROVE (6 sites, 11,020 filters) | 65 % | 18 % |
| Addis Ababa | 100 % (most past 0.67) | about 40 % |
| Delhi (109 FTIR filters) | 62 % | |

Site ranking by median τ with the 0.45 and 0.67 lines: `hn-strips` (hips-story). Heaviest: Addis Ababa, then Bujumbura, Dhaka,
Kanpur, Ilorin and others; see the sensitivity doc's SPARTAN table for the full list and the volume each site could sample.

## 3. Theory: the τ∞ loading ceiling

τ = L / (1 + L/τ∞), with L = a·M the optical depth the filter would have if every µg of EC were read as on a light filter
(M = thermal EC on the filter, µg; a = 0.0372 µg⁻¹ from light IMPROVE filters, group medians of median τ and median EC). τ∞ is the
darkest τ HIPS can report. Inverse and correction: L = τ / (1 − τ/τ∞), a factor 1/(1 − τ/τ∞) that grows with τ, so the correction
is per filter, not per site.

- Physical reading: Beer-Lambert over an uneven (clumped) deposit. Light leaks through the thin parts, so the average transmission
  falls more slowly than the average loading rises ([hips-warren-model-2026-11-24.md](hips-warren-model-2026-11-24.md): the
  hyperbola is Beer-Lambert over a Poisson-clumped deposit, thickness variance 2/τ∞).
- Units (Ann's question): a is µg⁻¹ (optical depth per µg on the 3.53 cm² deposit), M is µg, so L is a dimensionless optical depth.
- References (Ann: "adapted from" is fine if the concept is the same, or the change is explained). Checked 4 Dec against Crossref
  and the papers; the student should add the saturated-absorption papers actually used for equation 1.
  - **Derivation: Duysens (1956)**, *Biochim. Biophys. Acta* 19, 1–12, doi:10.1016/0006-3002(56)90380-8, the "flattening" (sieve)
    effect. His Eq. 7, a = p(1 − T_p), with p the mean number of absorbing particles a thin beam meets. Let the clump optical depths
    be exponentially distributed with mean L/p: ⟨1 − T⟩ = (L/p)/(1 + L/p), so τ = L/(1 + L/p), our equation with **τ∞ = p, the mean
    number of clumps along a line of sight**. Identical clumps give the exponential form instead; one two-level layer gives White
    et al.'s full-pixelation limit. Suggested sentence: "Adapted from Duysens' (1956, Eq. 7) sieve model: we fix the mean number of
    absorbing clumps per line of sight (τ∞) and let their optical depth, exponentially distributed, grow with loading."
  - **Filter-loading precedents** (same algebra, rate corrections, no hyperbola): Drinovec et al. (2015), *AMT* 8, 1965–1979,
    doi:10.5194/amt-8-1965-2015 (ATN = (1/k)(1 − e^(−kBσ)), after Gundel et al. 1984: an exponential with a ceiling 1/k);
    Virkkula et al. (2007), *JAWMA* 57, 1214–1222, doi:10.3155/1047-3289.57.10.1214 (BC = (1 + k·ATN)·BC0); Weingartner et al.
    (2003), *J. Aerosol Sci.* 34, 1445–1463, doi:10.1016/S0021-8502(03)00359-8 (logarithmic, no ceiling). Our factor 1/(1 − τ/τ∞)
    has Drinovec's algebra with k·ATN ↔ τ/τ∞; k corrects the rate, dτ/dL = (1 − τ/τ∞)², so k ≈ 0.02/τ∞ per ATN unit at small τ.
    Do not compare k values directly with HIPS τ (tape ATN carries the multiple-scattering factor).
  - **PSAP-type corrections** (precedent for loading corrections, not for the form): Bond, Anderson and Campbell (1999), *AS&T* 30,
    582–600, doi:10.1080/027868299304435; Virkkula (2010), *AS&T* 44, 706–712, doi:10.1080/02786826.2010.482110; Kirchstetter
    and Novakov (2007), *Atmos. Environ.* 41, 1874–1888, doi:10.1016/j.atmosenv.2006.10.067.
  - **HIPS**: White et al. (2016), *Aerosol Sci. Technol.* 50, 984–1002, doi:10.1080/02786826.2016.1211615 (not Atmos. Environ.);
    White et al. (2025), *JAWMA* 75, 209–232, doi:10.1080/10962247.2024.2442634, and Response 75, 351–352,
    doi:10.1080/10962247.2025.2473459. Ours generalises their two-zone deposit to a continuum of clump depths.
  - **Earlier high-loading nonlinearity**: Gundel et al. (1984), *Sci. Total Environ.* 36, 197–202,
    doi:10.1016/0048-9697(84)90266-3 (633 nm attenuation departs from linear above about 10 µg cm⁻²; read only through Drinovec 2015
    and White 2025 quotes). SPARTAN: Snider et al. (2015, *AMT* 8, 505–521; 2016, *ACP* 16, 9629–9653) used the smoke-stain
    reflectometer, not HIPS; Ren et al. (2025), *Nat. Commun.* 16, 7010, doi:10.1038/s41467-025-62468-5, used HIPS at MAC 10 with
    Addis among the highest BC, with no loading correction in the main text (supplement not checked).
  - Algebraic analogue only (do not cite as the source): non-paralyzable detector dead time m = n/(1 + nτ_d) (Knoll 2010).
  - No published use of this exact hyperbola for filter optical depth was found, so the paper's contribution includes it.

Values: operate at τ∞ 2.26 (IMPROVE, 17 groups by previous loading) with sensitivity 1.9 to 2.6
([hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md)). Never call 2.26 network-wide truth; the aethalometers
give about 1.9 and IMPROVE November to June about 3.

## 4. Relation to previous work: White et al. (2025)

**Claim.** This runs parallel to White et al. (2025) and does not contradict it. IMPROVE has two problems: screen pixelation
(the screen pattern makes the deposit uneven, α = screen contrast, α 10 published) and, on its darkest filters, the loading effect
SPARTAN has. White et al. corrected pixelation. SPARTAN's deposits show little screen pattern, and its loading effect is far
more severe because its filters are far darker.

| | IMPROVE (White et al. 2025) | SPARTAN (this paper) |
|---|---|---|
| Deposit | patterned by the screen mesh | random clumps |
| Main problem | screen pixelation | loading effect at high τ |
| Ceiling | α → ∞ (fully pixelated) | τ∞ |
| Effect on HIPS | under-reads | under-reads |

- Both curves start with slope 1 and bend; side by side and the conversion (α 10 acts like τ∞ 2.96; 2.26 like α 15.4, a
  small-τ equivalence only): `alpha-tau` page, [hips-alpha-tau-2026-11-30.md](hips-alpha-tau-2026-11-30.md).
- Decision (3 Dec): keep τ∞ for SPARTAN, do not adopt α. Quote the α equivalence as "mathematically interesting, not physical".
- White et al.'s own data ranges, stated correctly: the 2016 paper used 2005 to 2014 (blanks verifiable from 2003); the 2025 paper
  fitted 2010 to 2020 (3.53 cm² deposits, no clogging, 1,000 samples a site), and HIPS was rebuilt from the 2017 sample year
  (+5 to 6 %). Our 2008 to 2016 / 2017 to 2025 split sits at that rebuild; a 5 to 6 % step cannot by itself bend a curve, and the
  era gap is July to October ([warren-papers-2026-11-24.md](warren-papers-2026-11-24.md) section 2, local only;
  `wp-years`, `wp-season-addis`).
- The fire-season ceiling (July to October 2017 to 2025 about 1.4, November to June about 3.1 to 3.2): cause open, but **not
  low-flow or clogged filters** ([improve-lowflow-fire-ceiling-2026-12-04.md](improve-lowflow-fire-ceiling-2026-12-04.md)).
  Removing filters under 95/90/80 % of nominal flow, FED clog flags (CG, CL), every flow and timing flag, or all at once leaves
  July to October at τ∞ 1.33 to 1.65. Full-flow filters carry the bend; low-flow filters read lower still but are too few
  (0.4 % under 90 % flow) to move the medians. Since IMPROVE started shutting samplers off (2024), low-flow filters in July to
  October fell to 0.06 to 0.3 %, but 2024 to 2025 alone has too few dark filters to test the bend. Smoke composition and deposit
  structure remain the candidates.
- One line for the discussion: an earlier search for a HIPS problem was dropped because nothing looked wrong with pixelation.
  Warren was right that the SPARTAN issue has nothing to do with pixelation.
- IMPROVE's extreme filters have both problems and could in principle take both corrections. Mention, do not fix.

## 5. The correction above the cut

**Claim.** Above τ 0.45 HIPS can be made into the best *qualitative* data possible, for QC and guidance; it is not quantitative.

- Addis, all filters, MAC 10, FTIR EC on HIPS BC: as reported 2.31x − 6.17; linearised per filter 0.55x + 0.01 (intercept not
  forced; MAC for slope 1 = 18.3 on the 189-filter closure set, 18.5 on all 233). Quote MAC 18 [14, 30]; never "MAC 18" alone.
  `hl-against-hips`.
- Delhi: light filters need nothing (below 0.45: 0.90x + 0.14). Correcting every Delhi filter gives 0.82x − 0.30; correcting
  only filters past 0.45 gives 0.80x + 0.11 (4 Dec, `hc-cut`).

**Decision for Ann: how "only above the cut" is applied.** Correcting filters past 0.45 by their whole factor and leaving the
rest puts a jump of × 1.25 at the cut. On SPARTAN's exponents b (HIPS ∝ FTIR EC^b, PM2.5 as instrument; 23 sites) that step
does worse than no correction (median |b − 1| 0.22 against 0.20 measured; 9 sites pushed away from 1). Correcting only the
excess past the cut (factor ÷ 1.25, continuous, every filter keeps the cut's 20 % under-read) moves 11 sites closer and 3 away
(median 0.16). Every filter by its own factor: median 0.14, 9 closer, 8 away.

| Rule (τ∞ 2.26) | median \|b − 1\| | closer / away | b > 1.1 |
|---|---|---|---|
| As measured | 0.20 | n/a | 5 of 23 |
| Every filter, own factor | 0.14 | 9 / 8 | 10 |
| Past 0.45, whole factor (step) | 0.22 | 7 / 9 | 10 |
| Past 0.45, excess only (no step) | 0.16 | 11 / 3 | 6 |

Gallery: hips-story `hn-check` and `hn-rules` (Applied to: "Past a cut-off, no step"); the crossplot's Correct → Only past a τ →
Past the cut: whole factor or only the excess. Recommendation: present the excess rule as the SPARTAN correction (it honours
"we don't want to correct good data" without a step), and the per-filter curve as the physics.

Caveat for every number here: the exponent's reference is FTIR EC, so it cannot by itself say which of HIPS or FTIR EC bends; the
aethalometer comparison (section 1) is what says it is HIPS.

## 6. Outcome: what SPARTAN should do

1. Report **FTIR EC** as the EC/BC measurement. FTIR EC is not compromised in the same way.
2. Keep HIPS for QC and guidance; flag filters past τ 0.45 as having compromised Fabs; apply the correction above the cut only
   as qualitative guidance.
3. Sample less air where filters are dark. Per-site maximum volume that keeps the 90th-percentile filter at τ 0.45:
   [hips-cut-sensitivity-2026-12-04.md](hips-cut-sensitivity-2026-12-04.md) section D. At fixed concentrations: Addis Ababa
   2.5 m³ (35 % of today's 7.3), Bujumbura 3.2 (43 %), Dhaka 3.8 (53 %), Delhi 2.1 (58 % of its record median 3.6; since Nov 2025 it samples 6 h, about 1.8 m³, already under it), Bandung 4.4 (61 %),
   Jaipur 1.4 (39 % of 3.6). This sharpens the 11 Nov question of asking SPARTAN for 3.6 or 1.8 m³ at Addis: 3.6 m³ still leaves
   its darker filters past the cut. Kanpur has no public HIPS Fabs, so it cannot be placed.
4. Anywhere optical filter data are used at high loading (IMPROVE urban and smoke filters included), HIPS is not quantitative
   past the cut.

## Kept out of this paper

- Whether baselined FTIR EC is "more true" than raw (Ann, 3 Dec): baselining improved Addis agreement only with *uncorrected*
  HIPS, which is not good data there, and the IMPROVE filters that looked like Addis were wildfire-season samples. Use raw spectra,
  as the EC calibration does. A baselining paper can come later.
- The aethalometer loading constant and its own loading correction (separate paper with FTIR EC and the aethalometers).
- The VIBES/AIRSpec speed-ups (side task, for Satoshi).

## Open questions to state in the paper

- Why some Addis filters stay near linear while others bend (filters above the curve track dust and the dry season, 30 Nov).
- Whether the July to October IMPROVE ceiling is smoke chemistry, deposit texture or sampling (low flow).
- Sites whose HIPS against FTIR EC is curved but not by loading (light filters, median τ about 0.25 at Beijing): Beijing,
  Santiago, Mexico City, Abu Dhabi, Talca. Beijing's 0.75 against its aethalometer is mostly the aethalometer, since FTIR EC bends
  against it too ([hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md) C). Say "no loading problem at
  Beijing", not "no problem".
- The level: MAC for slope 1 at Addis stays 14 to 30 until the paired light/dark filter experiment or Addis TOR filters.

## Figures (draft list)

| # | Figure | Gallery chart | Status |
|---|---|---|---|
| 1 | IMPROVE bend, every filter + medians + curve | `hl-bend` | ready; Range switch added 4 Dec |
| 2 | CSN ÷ IMPROVE against IMPROVE τ, with α 10, τ∞ curves | `wp-csn` | ready; count grid added 4 Dec |
| 3 | Onset sensitivity (rolling medians, breakpoints) | 4 Dec notebook figures | port to the gallery when the outline is agreed |
| 4 | τ∞ and α side by side | `alpha-tau` | ready |
| 5 | SPARTAN sites by median τ, 0.45 and 0.67 lines | `hn-strips` | ready |
| 6 | Addis and Delhi crossplots, measured and corrected above the cut | `hl-against-hips` | ready (new Correct switch) |
| 7 | Exponent b per site under each rule | `hn-check` | ready (new rule) |
| 8 | HIPS against the aethalometer (Addis) | `sc-addis-aeth` | ready |
| S1 | Fabs against EC, IMPROVE and Addis | `hc-fabs` | supplement |
| S2 | Ceiling by period and season | `wp-years`, `wp-season-addis` | supplement |
