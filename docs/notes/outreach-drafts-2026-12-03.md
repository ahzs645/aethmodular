# Outreach drafts (3 December 2026)

Drafts to edit and send. Nothing here has been sent. Numbers come from
[hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md), the three 30 Nov notes and
[hips-status-2026-11-24.md](hips-status-2026-11-24.md). The Phoenix drain-disc pairs stay out of anything sent beyond Ann and Warren.

---

## 1. Ann (cc Satoshi): follow-up to the 24 Nov meeting

**Subject:** HIPS loading effect: answers to your 24 Nov questions, and five decisions for next meeting

Hi Ann,

Hope Thanksgiving was good. Here are the follow-ups from the 24 Nov meeting. Everything is on the gallery's HIPS loading effect
pages.

**Your questions**

1. *Which data set defines the ceiling?* SPARTAN's own filters, measured against the Addis aethalometer (its loading constant
   comes from its own tape advances, with no FTIR). That gives τ∞ 1.9 to 2.2. We will keep working at the published 2.26, which
   falls inside that range and inside the FTIR zero-intercept estimate (2.26 [2.14, 2.38]), and quote 1.9 to 2.6 as the
   sensitivity. On the median Addis filter the correction is about × 1.75, and the Addis MAC for slope 1 is 18 [14, 30].
2. *One ceiling or one per site?* One. The Addis and Delhi aethalometers agree (1.90 and 1.73). Beijing's very low value (0.75)
   turns out to be mostly its aethalometer: FTIR EC also bends against that instrument, but not against the Addis or Delhi ones.
3. *Are IMPROVE's dark filters smoke?* Partly. The 7 % of rural filters past τ 0.45 are mostly ordinary loaded filters, many
   in the East. Past the pixelation limit, about half of the truly rural filters are western fire-season smoke, and most of
   the meeting's "rural" dark filters are actually nine city sites. Without smoke, the IMPROVE ceiling is about 3.
4. *Why not use IMPROVE's 3?* At Addis, "τ∞ 3" only works if the dry season really absorbs 1.4× more per µg of EC than the
   rains. The aethalometer says it doesn't: once linearised, HIPS and the aethalometer agree across seasons. So the season gap
   is between FTIR EC and absorption, not in the HIPS correction. This also explains most of the 11 Nov "Bega 1.36× Kiremt,
   unexplained" result.

**Corrections to what I said on 24 Nov**

- The Delhi run lengths are *consistent with* a loading effect but do not measure it. The contrast rests on two 12 h filters
  in one November, and the FTIR-per-PM2.5 "placebo" is semi-volatile PM2.5 (ammonium chloride and nitrate) arriving in the second
  week of November. Please don't quote the ± 0.05.
- "Not every heavy filter is affected" is scatter. The filters above their curve are dusty, dry-season days, which is a MAC
  question, not a loading one.
- The 30 Nov "8 days per Beijing filter" was wrong: those filters have SPARTAN's own 24 h windows.

**Five things to decide together** (proposed answers in brackets)

1. The QC-failed IMPROVE training spectrum (TONT1): leave it out of new calibrations? [Yes. It moves network EC by a median
   17 %, so it's your call.]
2. Training range and k: [no change to the frozen model until thermal EC on SPARTAN filters exists; judge on intercept and R²]
3. The pass rule for the Addis city TOR filters, before they arrive. [As proposed, plus HIPS on the same filters, a few loaded
   to Addis optical depth.]
4. How the paper states the Addis level. [The loading effect is the headline; MAC 18 [14, 30], closed by the paired experiment
   and the TOR filters.]
5. The paired light/dark experiment: may I ask SPARTAN for 20 pairs, and hold the Addis volume cut until they're in?

Questions I'd like to send Warren are below. Happy to adjust before I send them.

Best,
Ahmad

---

## 2. Warren White (after Ann agrees)

**Subject:** SPARTAN HIPS and your patterned-deposit model: a few questions

Dear Warren,

Thank you again for the White et al. (2025) work. We have been applying it to SPARTAN filters. A few questions:

1. **Phoenix drain-disc pairs.** Are those deposits uniform, and may we use those filters (analysed only locally until you
   and Ann agree)?
2. **The CSN gap.** Rerunning your IMPROVE-versus-CSN test, our saturating curve fits the shape (τ∞ 2.29 [2.09, 2.50]) if
   IMPROVE reads about 10 % above CSN, while α 10 fits the network means with no offset. If α is smaller than 10, what closes
   the gap?
3. **SPARTAN's holder.** SPARTAN samples at about 1.4 L/min/cm², against IMPROVE's 6.5. Would you expect its deposit to pattern?
   Its own aethalometer comparison at Addis bends at least as much as IMPROVE (τ∞ about 1.9).
4. **The corrected IMPROVE product.** Is it released, and which α does it use?

Best regards,
Ahmad

---

## 3. SPARTAN

**Subject:** Addis Ababa (ETAD): a paired-filter request and a few data questions

Hello,

We are studying how HIPS absorption depends on filter loading at heavily loaded SPARTAN sites, Addis Ababa first.

**Request: a paired light/dark run.** Could the Addis SS5 run two slots on the same days, one sampling a quarter of the time of
the other at the same flow (vary run time, not flow, with the short run spread through the same days, as Delhi's 6 h runs
already are)? Twenty pairs would pin down HIPS's loading response at Addis to about ± 1 to ± 2 in MAC. It needs no extra analysis
beyond the usual HIPS, FTIR and mass.

**Questions on the 19 Oct 2026 HIPS network bundle**

1. What do the QC codes 0, 1, 2 and 6 mean? Three nearly flat scans carry code 1, like normal scans: ETAD-0037-5 (analysis 406),
   PRFJ-0073-1 (530) and KRSE-0136-8 (PM10, 470).
2. 98 intact sample scans look like blanks, in runs of consecutive cartridge positions (for example ZAJB-0075 to 0080). Were
   those cartridges sampled?
3. What do `HIPS_Uncertainty` and `HIPS_MDL` represent: repeat precision, propagated calibration error, or a reporting floor?
4. Is HIPS measured on Addis field blanks, and could we have those values?
5. Were any CHTS, INDH, USPA or ETAD filters in the FTIR EC calibration training set?
6. (Low priority) CODC is listed as Palmira but its coordinates are Bogotá. Which is right?

Thank you,
Ahmad

---

## 4. FTIR laboratory (ETAD-0037-5)

ETAD-0037-5's sample and background scans are distinct but nearly identical, so its absorbance is almost flat, yet 2.87 µg/m³ OM
is reported. Is the spectrum or the reference wrong? Until we hear back, we keep it in every score and gallery chart. The
native-beam and reference audit is in the Python PMF package (`data_review/prepared/etad0037_investigation/audit.json`).
