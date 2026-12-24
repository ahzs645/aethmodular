# Open cleanup items

This is the current action list. Historical investigations, measurements, and
resolved or rejected proposals are retained in
[`cleanup-history.md`](cleanup-history.md); the plotting census and measurement
details are in [`plot-taxonomy.md`](plot-taxonomy.md).
Research questions (as opposed to code decisions) are in
[`research-questions-2026-10.md`](research-questions-2026-10.md); sampled volumes and the
mass-per-filter view in [`mass-per-filter.md`](mass-per-filter.md).

## Decisions needed

3 Dec 2026: every item below is sorted by who decides it in [decision-backlog-2026-12-03.md](decision-backlog-2026-12-03.md)
(decided by us, for Ann and Satoshi, or for someone outside), with the Drive-dependent steps in
[colab-runsheet-2026-12-03.md](colab-runsheet-2026-12-03.md) and the drafts to send in
[outreach-drafts-2026-12-03.md](outreach-drafts-2026-12-03.md). The items stay listed here until the change is made.

### Decide the training set and k of the IMPROVE EC calibration together (16 Nov 2026)

The 16 Nov settings check settled the VIBES solver, rank and tau (converged, 70, 0.1; no presets in the browser tool) and
found that the calibration, not the baseline setting, is what moves SPARTAN EC. Three things need Ann and Satoshi.

1. **The QC-failed training spectrum.** IMPROVE filter 2008808 (TONT1) fails raw QC and is in the train split of the
   frozen k 4 model. Leaving it out does not change IMPROVE scores (held-out RMSE 3.85 against 3.87 µg) but moves
   SPARTAN PM2.5 EC by a median 17 %, with site medians from −64 % (PRFJ) to +51 % (ILHA). Recommended: leave it out of
   new calibrations. Refreezing the k 4 model changes network EC, so that is their call.
2. **The training range and k, as one choice.** Trimming the heaviest filters steadies the model against single
   spectra and improves accuracy on light IMPROVE filters, but each cut-off gives a different EC (3 to 30 % apart; Addis
   median 8.1 µg with everything in, 5.9 µg below 25 µg). The Addis slope against HIPS rises with k under every
   training set, and the set moves it at every k: trained below 25 µg it is about half and never reaches 1. So "the k
   that matches HIPS" depends on the training set. Not adopted: nothing measured says the lower reading is more
   correct, and the frozen model stays as it is until this is decided. Thermal EC on SPARTAN filters would settle it.
3. **How EC is quoted meanwhile.** With a spread: the per-site table in the note (under 10 % at 12 of 28 sites, above
   20 % at PRFJ, AEAZ and ILHA), on top of the choice of k and training set. A site-to-site comparison of EC from the
   k 4 model is not safe for those three sites.

Also: compare settings at a fixed k, never at the k the selection rule picks (it picks 4, 11, 8 or 3 depending on tau
and on that one spectrum); and the 3 Nov transfer table's low-k Addis slopes are stale, because the harness now leaves
the QC-failed spectrum out (k 5 is 0.61, not 0.41). Account: [vibes-settings-2026-11-16.md](vibes-settings-2026-11-16.md);
gallery Meeting tab, Nov 16.
19 Nov: the same choices were re-read against linearised HIPS (33 calibrations, 1 to 30 components). None reaches a
slope of 1 at MAC 10 (largest 0.72); raw spectra keep the intercept near zero at every k and a baseline does not; at the
urban IMPROVE MAC (16.4) raw-spectra models land on 1.00x + 0.02. So "the k that matches HIPS" is not a criterion once
HIPS is linearised: judge on intercept and R², and read the slope with the MAC. Still to decide: whether the Calibration
tab's grid is rerun against linearised HIPS, and what replaces its slope box. Account:
[calibration-linearised-2026-11-19.md](calibration-linearised-2026-11-19.md); gallery Meeting tab, Nov 19.

### Redo or label the results still on the PMF's GF amplitudes (23 Dec 2026)

The gallery, `etad_factors` and the calibration explorer now take PMF source shares as the paper does: `K_F` over the
filter's `K_F` total, a share of organic matter. Before, they used the normalized `GF` spectral amplitudes, which name
another dominant source on 40 of the 102 filters. Three things still rest on the amplitudes.

1. **The 1617 cm⁻¹ band test.** `ftir_38` correlated band strength with the normalized GF factors (charcoal partial r
   0.00, q 0.98). The page and its finding now say so. Rerunning `neutral_band_and_pmf()` in
   `research/ftir_ec_phase3/scripts/theory_test_suite.py` on the `K_F` shares needs the evaluation spectra (Drive).
2. **The notebooks** that split regressions or thresholds by dominant source on `GF`. They are left as executed; the
   gallery offers their rule as an option next to the default.
3. **`deliverables/`** copies are frozen and keep the old rule.

### Questions that wait for someone else (23 Dec 2026)

| Who | Question | Why it matters |
|---|---|---|
| Naveed Anwar | Which 12 field blanks, which FPEAK, and was robust mode on in the published Addis PMF? | The three settings decide the split between wood and charcoal. Many combinations come close, so refitting cannot tell which was used ([results](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md), [what every set gives](pmf-study-2026-12-24.md#the-closest-fit-does-not-identify-the-settings)) |
| Naveed Anwar | Was the Addis paper resubmitted? | Decides how it is cited |
| FTIR team | What was done to instrument 151 between 24 October and 24 November 2025? Can about ten earlier filters be measured again? | Would settle [the FTIR EC step](ftir-ec-step-2026-12-23.md) |
| Ann, FTIR team | Can 10 to 15 SPARTAN filters get thermal EC? | The only direct test of FTIR EC at Addis |
| SPARTAN | Is the public FTIR EC detection limit divided by the volume twice? It is 0.06 µg/m³; the laboratory file has 0.41 µg/m³, or 3 µg per filter | 0.41 over a 7 m³ sample is 0.06, so it looks like a unit slip. Do not quote the public value until answered |
| Ann | Is 3.53 cm² agreed as the deposit area in the HIPS paper? | Used throughout, cited to the SPARTAN procedures |

### Refitting every set of 12 field blanks for the published PMF (done, 24 Dec 2026)

All 50,388 sets are refitted under all three losses, and every close candidate is checked on all channels. The answer is
that refitting cannot name the settings: wood runs from 5 to 42 % of organic matter and charcoal from 24 to 48 % over the
sets, while their sum stays between 53 and 66 % (5th to 95th percentile, wide Huber, no rotation). See the
[study record](pmf-study-2026-12-24.md). Only the authors can settle it (first row above).

### Decide four season-calendar questions the climate check raised (11 Nov 2026)

Every calendar is now scored against 1991–2020 ERA5 normals (how much of the year's cycle in rain and temperature falls
between its seasons). Structure is sound and Addis's calendar in use is the best split of its climate, so nothing is
broken. Four things need a decision, because frozen results name their calendar and a change means a new version, not an
edit: (1) December at Delhi, Jaipur and Kanpur: the calendars with December in winter fit better than the IMD national
bins in use (Kanpur 0.82 against 0.78, Jaipur 0.76 against 0.72, Delhi 0.81 against 0.76); (2) Kaohsiung: standard
quarters fit better than the shifted quarters in use (0.82 against 0.75), Taipei the reverse; (3) Bujumbura: weak under
both calendars (0.42 and 0.44), and its one-month short dry season is not drier than its rains in ERA5; (4) whether this
score becomes the standard check for any new or changed calendar. Separately for HIPS: the correction is per filter, but
the check should be run within seasons; a rule is proposed that a season failing its check is treated as shape only
without downgrading the site's other seasons (Johannesburg winter and spring, Kaohsiung winter, Beijing summer). At
Addis, HIPS per unit FTIR EC stays 1.36 times higher in Bega than in Kiremt after correcting, which is a season effect in
absorption or in FTIR EC and still unexplained. Account: [hips-seasons-2026-11-11.md](hips-seasons-2026-11-11.md); gallery
Meeting tab, Nov 11, "HIPS and seasons". 3 Dec: it is not in absorption. Against the aethalometer HIPS agrees across seasons
(Bega ÷ Kiremt 1.02 at τ∞ 1.9, 1.13 at 2.26) and season terms do not improve the fit; the gap grows with the ceiling (1.16 at 1.9,
1.28 at 2.26, 1.44 at 3.0) because Kiremt's filters are the darkest. What remains is FTIR EC per unit absorption by season
([hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md), B).

### Decide how HIPS is handled across the network, and ask about the Addis sampled volume (11 Nov 2026)

The 10 Nov HIPS bend, applied to every SPARTAN filter: 12 of 30 sites lose more than a fifth of the absorption on their
median filter (Addis 42 %, Kanpur 35 %, Dhaka 33 %, Delhi 21 %), and the loss follows the filter's optical depth, which is
the air times the sampled volume. Delhi's air is as heavy as Addis's, but its volume was cut from 7 to 3.6 to 1.8 m³ and it
loses half as much; Addis has stayed at 7.2 m³. The correction is known to ±3 % on filters that lose up to a fifth (69 % of
the network, no Addis filter) and to ±13 % beyond three tenths, and only 6 of the 12 sites that can tell match the curve
(Delhi is not one of them: slightly more compressed than predicted once its three volumes are allowed for).
Decisions for Ann and the committee: (1) carry the HIPS optical depth beside every HIPS value in the gallery and the paper;
(2) use HIPS as a yardstick for FTIR EC only on filters that lose a fifth or less, linearised, and treat darker filters as
evidence about shape; (3) whether to ask SPARTAN for 3.6 or 1.8 m³ at Addis (27 % and 15 % expected, against 42 % now), and
at Ilorin and Bandung, which also still sample 7.2 m³; (4) whether linearised HIPS for every filter is shown at all,
and if so only as a stated sensitivity; (5) whether the procedure (`aeth hips screen`, [hips-loading-protocol.md](hips-loading-protocol.md))
becomes the standard step before any use of HIPS, and whether its thresholds of 20 % and 30 % stand. Its own check passes
at 6 of the 12 sites that can be read. Unexplained: Santiago and Talca stay far more compressed after correcting, Addis
(0.84) and Delhi (0.92) somewhat, and Johannesburg and Taipei are over-corrected. Account and limits: [hips-network-2026-11-11.md](hips-network-2026-11-11.md); gallery
Meeting tab, Nov 11.
On (4), 19 Nov: of five ways to apply the correction, only per filter removes the bend without a step; one factor per
site moves the level and leaves each site's exponent unchanged, and a 20 % cut-off on filters puts a × 1.25 step in the
response. "Sites where seen" (8 sites) is the conservative alternative. Account: [hips-linearise-rules-2026-11-19.md](hips-linearise-rules-2026-11-19.md);
gallery Meeting tab, Nov 19, and side panel, Plot, HIPS, Apply to.
20 Nov, for Ann: the bend holds on every IMPROVE filter (single-filter fits give τ∞ 1.7 to 2.9 against the group fit's 2.26), it
survives in Fabs, Delhi's filters below τ 0.45 fit 0.90x + 0.14 with no correction, and Apply to can now linearise only filters
past a τ. Account: [hips-bend-checks-2026-11-20.md](hips-bend-checks-2026-11-20.md); gallery Meeting tab, Nov 24.
Same day, defensibility checks: the bend holds under every method (stronger within sites; the grouping's instrument does not
matter), but the ceiling's size does not: within-site, 2015–2025 and errors-in-variables fits give 1.45–1.7, where Addis
over-corrects. Across the published interval the Addis MAC is 13–35. Decision needed: which ceiling SPARTAN uses (the period
question), and whether to wait for the Addis TOR filters before quoting an Addis level.
24 Nov, after the meeting: Ann accepts that HIPS, not FTIR, is the main problem; SPARTAN should report FTIR EC and use
corrected HIPS only as QC; a paper parallel to White et al. (2025) is planned. Delhi's run lengths (24, 12, 6 h at the same
flow) are consistent with a loading effect but do not measure it (corrected 30 Nov: the contrast rests on two 12 h filters in one
month, and the placebo is semi-volatile PM2.5); White's CSN test, rerun, fits our curve's shape with a 10 % network offset;
the Addis MAC is 10 to 18 depending on the ceiling; a paired light/dark experiment (20 pairs) would settle it. Status, open
questions and corrections to the meeting: [hips-status-2026-11-24.md](hips-status-2026-11-24.md); gallery Experimental,
SPARTAN's own HIPS curve and Aethalometer loading k.
30 Nov, Ann's follow-ups: SPARTAN's own filters give τ∞ 1.9 to 2.2 against the Addis aethalometer, and one ceiling serves the
network (per-site ceilings against FTIR EC are site composition, not loading)
([hips-ceiling-evidence-2026-11-30.md](hips-ceiling-evidence-2026-11-30.md)); IMPROVE's extra fire-season bend is western smoke,
and without it IMPROVE gives about 3 ([hips-alpha-tau-2026-11-30.md](hips-alpha-tau-2026-11-30.md)); the Delhi placebo is
semi-volatile PM2.5 and "not every heavy filter is affected" is scatter ([spartan-filter-checks-2026-11-30.md](spartan-filter-checks-2026-11-30.md)).
3 Dec, one position: operate at τ∞ 2.26 (unchanged) with sensitivity 1.9 to 2.6, not 3. Against the aethalometer, season terms
neither move τ∞ (1.85 → 1.92) nor improve the fit, so the Addis season gap is FTIR EC per absorption, not absorption; the reading that
needs 3 is ruled out. Addis MAC for slope 1: 18 [14, 30]. Beijing's 0.75 is mostly its aethalometer (FTIR EC bends against it too)
and is dropped from ceiling evidence. Decided by us on the evidence; the level waits for the paired experiment or the Addis TOR
filters. [hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md).
4 Dec, after the 3 Dec meeting: Ann asked for a paper outline this week ([hips-paper-outline-2026-12-04.md](hips-paper-outline-2026-12-04.md)).
New decision for her: "correct only above τ 0.45" with each filter's whole factor puts a × 1.25 step at the cut and does worse on
SPARTAN's exponents than no correction (median |b − 1| 0.22 against 0.20); correcting only the excess past the cut (factor ÷ 1.25,
continuous) moves 11 of 23 sites towards 1 and 3 away. Both are in the gallery (crossplot Correct switch; hips-story rule "Past a
cut-off, no step"). The τ∞ hyperbola follows from Duysens' (1956) sieve model with exponentially distributed clump depths.

### Decide what the Addis offset finding changes (10 Nov 2026)

Without using the aethalometer (the Addis MA350 is not a reference): IMPROVE's thermal EC shows HIPS falling behind as
filters darken (ceiling 2.26 [1.82, 2.70] in optical depth, from 347,936 samples), and Addis filters sit on that bend.
The curve predicts most of the Addis disagreement between HIPS and FTIR EC, and linearising HIPS with it moves the
published fit from 2.31x − 6.17 to 0.55x + 0.01. What is left for FTIR is mainly one level factor, bracketed at about
× 1.0 to 1.4 (FTIR reads about a tenth low on urban IMPROVE sites once filters are not chosen by their own TOR), with a smaller season or loading effect and a lot-248 offset still open. Decisions for Ann and the
committee: whether this becomes the paper's headline; whether the 28 Oct season, cohort and MAC results are re-read
against linearised HIPS before the draft; and whether Fabs / 10 stays the Addis yardstick anywhere in the gallery. It
also bears on the TOR rule below: the existing evidence predicts FTIR ÷ TOR of about 0.9 to 1.0 (range 0.7 to 1.15), mostly inside the proposed
band, and the request should include HIPS on the same filters with a few loaded to Addis optical depth.
The ceiling is the main uncertainty: IMPROVE gives 2.53 for 2005–2014 and 1.71 for 2015–2025, which leaves the Addis
intercept slightly negative or clearly positive after linearising. Ask the Davis HIPS operators what changed between
those periods. One network-wide ceiling also over-corrects several SPARTAN sites, so it is evidence about Addis, not a
correction for the network. Account, limits and the ranked open pathways:
[addis-reference-closure-2026-11-10.md](addis-reference-closure-2026-11-10.md); gallery Meeting tab, Nov 10.

### Decide whether the converged VIBES run becomes the default (10 Nov 2026)

The 3 Nov adoption tests recommended solving the VIBES noise level to convergence (Newton) for new work and built
`network_baselines_v2_20261103` next to the frozen 19 Oct run. The gallery's SPARTAN pages and `export_baseline_ftir_ec.py`
still read the 19 Oct run, and no one has signed off the switch. A 10 Nov check adds two things. The rank-70 background
does not absorb narrow aerosol bands at any rank tested, so the 155 flagged fits are an optimiser matter, not a reason
to lower the rank. And the converged solver now also runs in a browser as WebAssembly, matching Python to 1e-9, so the
method no longer depends on one software stack. Decisions for Ann and Satoshi: make v2 the default and cut a data
release; describe it in the methods as the same objective solved to convergence; tell the VIBES authors about the
early stops. Still to rerun on v2 before conclusions that read corrected spectra are promoted: season composition and
fingerprint grouping. See [vibes-newton-adoption-tests-2026-11-03.md](vibes-newton-adoption-tests-2026-11-03.md) and
[vibes-rank-and-wasm-2026-11-10.md](vibes-rank-and-wasm-2026-11-10.md). A 16 Nov check measured the switch on EC: unchanged on
3,529 PM2.5 scans, a median 5 % on the 97 early stops, and rank 40 gives the same EC as rank 70
([vibes-settings-2026-11-16.md](vibes-settings-2026-11-16.md)).

### Check three flat network scans that carry the normal QC code (10 Nov 2026)

Eleven of the 4,452 network scans span under 0.05 in absorbance, against 0.17 for the next smallest. Eight carry QC
code 0 or 2 in the 19 Oct bundle. Three carry code 1, like normal scans: ETAD-0037-5 (analysis 406, the item below),
PRFJ-0073-1 (530; a second scan exists) and KRSE-0136-8 (PM10, 470). The bundle does not define the codes, so first
confirm what 0, 1, 2 and 6 mean, then decide whether flat scans are dropped before any network EC is read. Separately,
98 intact sample scans look like blanks in runs of consecutive cartridge positions (for example ZAJB-0075 to 0080);
ask whether those cartridges were sampled. List: `flat_scans` in
[vibes-rank-check-2026-11-10.json](vibes-rank-check-2026-11-10.json).

### Confirm the pass rule for the Addis city TOR filters

The rule for reading the Addis city TOR filters is proposed, not agreed, and it
should be settled before anyone reads a filter against FTIR. No Addis city
filters have arrived yet. Proposed: freeze the primary baseline (anchored, with
production VIBES and EPO beside it), k 18 and the spectrum map; count only
filters with OC/EC below 2.5 and TOR EC of 15 µg per filter or more; require at
least 10 eligible filters; then read median FTIR ÷ TOR with a 90 % bootstrap
interval. Pass if the interval sits inside 0.8–1.25, fail if it sits entirely
outside, inconclusive if it crosses an edge. The team needs to confirm the
primary baseline, the band, the gates, the filter count and the fail-high
branch. Steps, verdicts and simulation are in the gallery at Experimental →
Continuum and the baseline (`#xc-proposal`), from
`research/ftir_hips_chem/workflows/run_hips_response_20261103.py` stage `tor`.

### Choose the canonical IMPROVE deposit area

Six notebooks use 3.5 cm² and three use 3.53 cm². The current default is 3.5
cm² because that is what produced the published envelope figures, but the
difference creates a systematic 0.86% offset in ETAD-vs-IMPROVE µg/cm²
comparisons. A domain owner must decide whether the canonical
`IMPROVE_DEPOSIT_AREA_CM2` is 3.5 or 3.53 cm², and whether any affected outputs
must be regenerated. This unblocks consistent mass-per-area comparisons. See
[the original constants audit](cleanup-history.md#other-fixes) and the separate
3.5 cm² FED Module A sweep documented in
[the resolved IMPROVE loader work](cleanup-history.md#resolved-2026-07-27).

### Establish the provenance of `EC_ftir` — substantially resolved

**Resolved (2026-08-12): `ChemSpec_EC_PM2.5` is not an independent measurement —
it is `EC_ftir`.** The r² = 0.99992 recorded here for the four-sites data
reproduces at ETAD, where the two columns match at r² = 0.999693 over 175
base-joined filters, with ratio median 1.0000 (IQR 0.999–1.001) and median
absolute difference 0.0030 µg/m³ — exactly the half-width of 2-decimal rounding.
They are the same product, routed through SPARTAN's speciation table, and the
"neither copies nor simple arithmetic restatements" finding above is explained
by that rounding rather than by measurement independence. See
`research/ftir_ec_phase3/ftir_25_intercept_invariant.md`.

**Consequence, which is what this item was really asking for:** the 18
crossplotting files are **calibration diagnostics, not independent validation** —
adopt that conservative reading permanently, not "until then". A second
consequence for phase 3: neither ChemSpec column can serve as an EC reference —
`ChemSpec_BC_PM2.5` is Fabs / 10 rounded (x-circular) and `ChemSpec_EC_PM2.5` is
FTIR-derived (y-circular).

**Still open, and now a smaller question:** whether these filters were in the
calibration training set. The high r² is no longer evidence either way — it is
column identity, not agreement between two analyses — so it neither implicates
nor exonerates the training set. Answering it still requires asking whoever
produced `Four_Sites_FTIR_data.v2.csv`, but the labelling decision no longer
waits on the answer. See
[the full provenance investigation](plot-taxonomy.md#findings).

### Confirm the semantics of the HIPS uncertainties (they exist)

**Corrected (2026-08-12): the premise that HIPS has no uncertainties was wrong.**
`HIPS_Uncertainty` and `HIPS_MDL` are their own **parameter rows**, not columns —
both are populated **190/190 at ETAD** (median **2.9075 Mm⁻¹** and 1.5534). What
made them look absent is that the `Uncertainty` and `MDL` *columns* on
`HIPS_Fabs` rows are empty; the values sit in sibling rows and are missed by any
probe that reads the columns.

So the data-driven Deming lambda is available now: sigma_x = 0.308 µg/m³,
sigma_y ≈ 0.531, giving **lambda\* ≈ 2.96, not 1.0**. Assuming lambda = 1
overstates the AIRSpec errors-in-variables intercept correction by ~55%
(−2.66 against −2.09), so existing lambda = 1 results are not just imprecise but
biased in a known direction.

What remains is a question for SPARTAN, not a data pull: confirm what
`HIPS_Uncertainty` and `HIPS_MDL` represent (repeat-measurement precision,
propagated calibration error, or a reporting floor) before passing them as
`sigma_x`/`sigma_y` to `calculate_regression_stats`, and then re-run the Deming
sweep at lambda\* — including the slope-crosses-1 case that lambda = 1 produces
for the AIRSpec branch at MAC 10. See
[the estimator census and MDL analysis](plot-taxonomy.md#findings) and
`research/ftir_ec_phase3/INTERCEPT_ATTACK_PLAN.md` item 3.

**Update (2026-08-23):** the uncertainties are populated at all four sites
(ETAD 190, CHTS 163, INDH 63, USPA 130) and per-filter weighted York/EIV
fits using them now exist — `research/ftir_ec_phase3/scripts/york_cross_site.py`,
results in `research/ftir_ec_phase3/OFFSET_ADJUDICATION_2026-08-23.md`.
Remaining here: the semantics confirmation from SPARTAN above, and porting
the York estimator into `calculate_regression_stats` / the explorer readout
so the app's Deming rows stop assuming a pooled lambda.

### Confirm CODC's station identity before using its calendar

`spartan_map.json` names CODC "Palmira, Colombia" but places it at 4.6369 N, 74.0808 W,
which is Bogotá. The two cities have different season calendars (the gallery offers both,
Bogotá by default). Someone with access to the SPARTAN Site Details Sheet must confirm the
code, coordinates, sampling dates and any relocation, and then keep only the right calendar.
CODC has no filters in the current export, so nothing is affected yet. See
[site-seasonality-network.md](site-seasonality-network.md#sites-with-two-calendars).

### Decide whether season-specific Addis calibrations move to `belg_feb`

The gallery and new reporting use the Ethiopian Meteorological Institute calendar
(`belg_feb`), while every frozen calibration result is on `dry_feb`. Moving February
changes Figure 9's Belg calibration from slope 0.32 to 0.67, and it removes the within-Belg
organic-signal correlation. Pooled calibrations are unaffected. Decide which calendar the
AAAR poster and paper quote for season-specific results, and say so in Methods. See
[site-seasonality.md](site-seasonality.md#addis-february-sensitivity-28-oct-2026).

### Exclude ETAD-0158 (documented large hole) from the gallery

The Python PMF package (30 Oct 2026, the Research page "Python PMF (Oct 2026)") holds ETAD-0158-6 out of every
fit because a laboratory memo documents a large hole in the filter. The gallery's `filters.json` still counts it,
so it enters every Addis chart, fit and count. Adding it to the export's exclusions would shift Addis numbers
slightly everywhere (with Filters → excluded: Include they come back), so it waits for a decision. The page's QC
chart lists every filter where the package and the gallery disagree.

### Send ETAD-0037 for laboratory review

ETAD-0037-5's sample and background scans are distinct but nearly identical, so its absorbance is almost flat and
negative in the modelled bands, yet the lab reports 2.87 µg/m³ OM. In the Python PMF's held-out OM test it is
predicted at 0.0006 µg/m³ and alone is about 20 % of the pooled squared error. The package keeps it in every score
and so does the gallery (it counts in every FTIR chart). Its native-beam and reference audit is in the package
(`data_review/prepared/etad0037_investigation/audit.json`). Keep it until the lab says whether the spectrum or the
reference is wrong; then exclude it with that reason.

### Drop ETAD-0139's flat scan, and decide how repeat scans count

`ETAD_FTIR_spectra.csv` holds 319 spectra of 296 filters: 22 filters were scanned two or three times under one
ExternalFilterId and MediaId (only SampleAnalysisId differs). Checked 2 Nov 2026: 21 of those groups agree (scans
correlate ≥ 0.995, worst max |Δabsorbance| 0.24 at ETAD-0070). ETAD-0139-3 (MediaId 2355) does not. Its first scan,
SampleAnalysisId 1626, is flat: peak-to-peak 0.0019, against a set median of 0.43 and 0.30 for the next-flattest real
spectrum. It correlates −0.18 with the second scan (1668), which looks like a normal loaded filter (162 µg). Under
CAL-0 the flat scan reads 1.09 µg/m³ and the good one 4.74, against HIPS Fabs/10 of 5.09. The only flatter spectrum in
the file is ETAD-0037-5 (SampleAnalysisId 406, peak-to-peak 0.0001), the item above.

Two decisions, both upstream of the gallery, so the notebooks (07, 09, 10, 12, 15 in
`research/ftir_ec_calibration_2026_06_25`) and the gallery's checks against their saved numbers stay in sync:

1. Drop SampleAnalysisId 1626 from the ETAD spectra. It is a failed acquisition, not a second opinion on the filter.
   The ETAD medians move slightly and the saved tables would need regenerating.
2. Decide how repeat scans weigh. Today every spectrum counts, so these 22 filters count two or three times in every
   ETAD median, mean and share. Averaging a filter's scans, or keeping one, gives one vote per filter. Because the
   repeats agree, this matters little once 1626 is gone.

Until then the gallery draws every spectrum. A filter's scans ring together on hover and pin (links are by filter),
and the tooltip on the three per-spectrum ETAD crossplots names the scan and where the others sit.

### Include restores only the export's exclusions (decided, 30 Oct 2026)

Filters → excluded: Include brings back the filters the data export excludes, not filters excluded by hand: a hand
exclusion is a deliberate choice carried in the link, and Mark shows it without counting it. Revisit only if
readers expect Include to mean "everything".

### Run the merged PMF workflow on the private data before using its results (8 Nov 2026)

PR #18 merged the recovered FTIR PMF workflow (`src/pmf`, `aeth pmf`) into main. The code and its CI are done:
Linux Python 3.12/3.13 and the Windows native check passed. Three gates from its own record are still open. Until
they close, no PMF output counts as a qualified source result:

1. **Native EPA on the private data: closed for ETAD (3 Dec 2026), ETBI still open.** The official EPA PMF 5.0
   runtime (installer hash as CI) ran on the AQRC Windows machine against ETAD prepared from the 19 Oct native
   export: 246 eligible filters of 296, 1,591 channels on the native grid (see
   [channel counts](pmf-workflow.md#channel-counts) for why the November record has 1,771). `native-robust`, k = 5, seeds 1/10/100: all
   three converged in the native log (1,876 / 1,240 / 1,558 steps) and passed, Q_main 4.02608–4.02611 × 10⁶,
   Q_true 1.66279–1.66318 × 10⁷, recomputed from the returned factors within the rounding bound. The Python Huber
   reference on the same input reaches Q_true 1.664 × 10⁷ (capped at 3,000 iterations). The smoke test passed all
   12 public/synthetic cases on that host. The first attempt failed only in parsing: ME-2 prints report fields 8–9
   as `****` when they overflow (about 78,500 scaled residuals above 4, 20 % of the matrix), so the driver now
   records those two fields as overflowed and the pin moved to blob `4dcafa9e…` (see
   [the workflow doc](pmf-workflow.md#run-the-actual-epa-me-2-engine)). Results (private) are in
   `ETAD-native-gate1-20261203-111259.zip` on Drive beside the network exports. That 20 % of large residuals feeds
   gate 3. Compared with the published factors on 23 December 2026: charcoal plus wood agrees, the split between them
   does not (`published_checks/11_epa_native_run.py`).
2. **ESAT on signed data.** Stock ESAT is not qualified for signed (partly negative) inputs. The opt-in repaired
   semi-NMF path allows signed contributions, so it must not be reported as conventional PMF.
3. **Scientific review.** Laboratory uncertainty provenance, baseline residuals, factor count and stability, and
   source-specific mass calibration all need review. This overlaps with
   [the negative-input item below](#fix-the-python-pmfs-negative-inputs-before-naming-sources).

Details are in the [PMF history](pmf-history.md#release-gates).

### Strict gallery deploy gate is on (decided, 8 Nov 2026)

[aethmodular-gallery#1](https://github.com/ahzs645/aethmodular-gallery/pull/1), the deployment half of PR #20, merged
as `1af2ca89`. Every publish now verifies the data archive against its release tag and must pass typecheck,
`test:source` and `test:data:public` before the public build. Each publish also writes `verification-receipt.json`
into the site. A local run of the gate on main `d9451f2e` with `data-82d701248232` passed every step: 380/380 source
tests, 91/91 public-data tests, the build and the path scan. A future publish fails if a public-data test's input
is missing from the release, so check `npm run test:data:public` before publishing. The workflow is still
installed from `gallery/share/pages-deploy.yml`, so edit it there. The closeout data candidate `data-accc09aa8eea`
is still unpublished; see the
[data-release item below](#publish-a-new-data-release-from-a-machine-that-can-upload-release-assets).

## Unfinished migrations

### Migrate stored-output notebooks to the canonical site palette

Red means Beijing in `config.SITES`; Delhi is blue, JPL green, and Addis orange.
Seven stored-output notebooks still carry a rival palette:
`Task_Analysis_Notebook`, `primary_tasks_notebook`, `hips_offset_narrative`,
`improve_hips_offset_narrative`, `anne_spartan_improve_ec_mass_fabs`,
`improve_spartan_may_full_analysis`, and generated
`spartan_ec_2026_06_16/04_new_plots`. Change each source only when it is re-run,
so code does not contradict stored figures. This completes palette consistency
without desynchronizing notebook outputs. See
[the migration record](cleanup-history.md#historical-follow-ups).

### Finish the remaining helper-migration families

The shared helpers exist, but inline copies remain in three families:

- `regression_stats` / `calculate_regression_stats` across
  `ftir_hips_chem`, `improve_hips_offset`, and `spartan`;
- season helpers in absorption and meteorology notebooks; and
- `find_repo_root` variants across the notebook estate.

Migrate generated families through their `_build_*.py` sources and hand-authored
notebooks by editing and re-running one family at a time. Confirm outputs are
unchanged before removing inline definitions. This unblocks one canonical path
for regression, season, and root-discovery behavior. See the
[import replacements and migration recipe](library-usage.md#scripts--what-to-import-instead-of-redefining)
and [historical inventory](cleanup-history.md#current-automated-cleanup-inventory).

### Export ftir_36's per-filter di-PLS predictions, for its bootstrap intervals at any MAC

The gallery's MAC setting (Plot → units) moves RMSE and mean residual against Fabs/MAC as well
as slopes. Each evaluation set's HIPS BC mean and variance are solved in the browser from the
saved fits (`gallery/app/src/lib/macMath.ts`, checked against the explorer's MAC 6 and 17 readouts
in `lib/mac.test.mjs`). The blind-half splits use their RMSEs saved at three MACs. ftir_39's
locked holdouts use each filter's Fabs, rebuilt from the raw HIPS on Drive by
`gallery/data/export_holdout_fabs.py` with `reconstruct_hips_fabs.py`'s line schedule; the export
refuses to write unless residual + Fabs/10 refits ftir_36's six ordinary-PLS lines. The one thing
still at MAC 10 is ftir_36's paired-bootstrap interval on the di-PLS RMSE change: it resamples each
filter's ordinary-PLS and di-PLS errors, and no export carries the di-PLS predictions per filter.
Have `ftir_36_domain_invariant_pls` write them (`locked_target_predictions.csv`: config, target,
variant, ExternalFilterId, prediction) and the gallery can bootstrap at any MAC.

### Join the last per-filter exports to Filters → excluded

Every gallery chart with per-filter data follows the one exclusion setting (docs/gallery-chart-standards.md,
"Excluded filters"). Three exports cannot yet be joined, so their charts keep a fixed-set note:
- The baseline research pages draw IMPROVE `sample_id`s, which no gallery filter row carries; the IMPROVE
  network has no exclusion list in the gallery to follow.
- `BaselineResearchDiagnostics` lists the 253 frozen Addis spectra as saved summaries only.
- `export_improve_envelope`'s exclusion list keeps the PM10 filter ETAD-0248 (which `filters.json` excludes)
  and drops INDH-0172, so its saved Addis windows match neither Hide nor Include
  (`sections/research/common/envelope.test.mjs` documents it). Re-export with `filters.json`'s exclusions,
  or have the export write the list it used.

### Bring the later Addis and the Bishoftu filters into the gallery's filter rows

The Python PMF models 246 ETAD and 53 ETBI PM2.5 filters. 58 of the ETAD filters (into 2026) and every ETBI filter
have no row in the gallery's `filters.json` (190 ETAD rows), so the PMF page draws them but cannot join them to
HIPS, FTIR EC/OC or PM2.5, and they follow Filters → excluded only by hand exclusion. Bishoftu also has no gallery
season calendar; its filters take Addis's on that page. Re-export the filter table with the newer SPARTAN release
(and a Bishoftu calendar in `site-seasonality`) to close this.

### Reconcile the gallery's PM2.5 with the PMF package's on eight 2023 filters

On ETAD-0094 to ETAD-0104 (July–August 2023) the gallery's PM2.5 mass differs from the value the Python PMF package
used, so the page's factor-vs-PM2.5 correlations differ from the package's saved ones by up to ~0.005 (HIPS Fabs
matches exactly). Find which release each side read and keep one.

### Fix the Python PMF's negative inputs before naming sources

About 16 % of the PMF's input cells are negative (baseline-corrected absorbance per m³). A nonnegative model
cannot fit them, which by itself fixes a scaled-RMSE floor of 3.97 for ETAD 246 (observed 6.35) whatever the factor
count. The report's own conclusion: a defensible uncertainty budget and a review of the signed baseline residuals
come before more factors, and before any named-source fraction or mass. The gallery labels the factors
"Factor 1…5" with the closest archived KF factor only as descriptive context.

### Smaller gallery gaps from the exclusion audit (30 Oct 2026)

- Filter-only page: ETAD-0248's Fabs (85.9) lies above the axis range, so under Mark the note counts it but no ×
  is drawn. Clamp out-of-range marks to the edge, or say so in the note.
- The Python PMF page joins gallery measurements only when the Addis filters are in view (`&net=focus` or Addis
  selected); otherwise its measurement chart is empty and its QC chart lists every filter as without a gallery row.
- Research and Machine learning are private sections (`sections/sections.json`): the public site builds neither
  their pages nor their data, so the Python PMF page and the notebook reproductions are local-only until a section
  is set to `"unlisted"` or `true`.

### Publish a new data release from a machine that can upload release assets

`gallery/share/publish_pages.py` attaches the data snapshot to a release of `ahzs645/aethmodular-gallery`, which
needs a GitHub token that can upload assets. A deploy without one reuses the latest data release; the deploy
workflow now unpacks that release over the data committed at the built commit, so committed exports (for example
`improve_site_quantiles.json`, the Aethalometer flow detail) still reach the site. Exports that are git-ignored
reach it only through a new release: run the script from the Mac after the next export. The two files the Experimental page
"VIBES on one spectrum" solves with (`experimental/vibes_background.json` and `.bin`)
are committed for that reason, as an exception to the Experimental ignore rule; drop the exception once a release
carries them, if the repo should not hold them.

**Waiting since 23 December 2026:** the live gallery still shows the old BCc names and the PMF shares from `GF`. Its data release
(`data-b87b4dd3ef67`) holds the old `pmf.json`, and that copy wins over the one committed here. The new pages read a field the old
file lacks, so the code cannot be deployed without new data. From `main`, on a machine that can upload:

```bash
git checkout main && git pull && python3 gallery/share/publish_pages.py
```

The current code was built with that release plus the new `pmf.json`: the data tests pass and the changed pages open without errors.

## Explicitly declined—not open

### Do not merge `src/analysis/quality` and `src/data/qc`

The structural merge was investigated and **declined, not deferred**. Across
5,660 LOC, the packages share only two public-name collisions out of 23 and 77
public names; most functionality differs, neither stack has an active consumer,
and merging would churn unused code for negligible consolidation. The real
quality bugs found during the audit were fixed. Revisit only if active consumers
or a materially different API goal emerge. See
[the measured final verdict](cleanup-history.md#structural-cleanup-2026-07-28).
