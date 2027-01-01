# HIPS paper: what to look into next, and is it on track (5 December 2026)

Companion to [hips-paper-outline-2026-12-05.md](hips-paper-outline-2026-12-05.md).

## Is the paper on track?

**Yes. The core claims are stronger than on 3 December, and none of the main results depends on the open questions.**

**The four main claims, and the evidence behind each:**

| Claim | Evidence | Status |
|---|---|---|
| HIPS is not proportional on heavy filters | IMPROVE, CSN, and the Addis and Delhi aethalometers | Settled |
| It is not FTIR | The aethalometers, which are linear against FTIR EC | Settled |
| It starts near τ 0.3 to 0.45 | Model-free onset tests, with the CSN pairs as a check | Settled |
| SPARTAN should report FTIR EC | Follows from the claims above | Settled |

The 5 Dec soot result adds one more: **it is not the HIPS instrument**. That shuts the obvious reviewer question ("is HIPS
just saturating?") with an independent, public dataset.

**What changed is the explanation.**
- The τ∞ ceiling is a property of the deposit, not of HIPS.
- On IMPROVE it varies with composition, from about 1.3 to 3.4.
- That turns the paper's theory section from "a saturation limit" into "how the deposit is laid down". That is a better story,
  and it matches Warren's view.
- It also raises two questions the paper must answer or bound, below. Neither blocks the outline, the talk for the SPARTAN
  aethalometer collaborator, or the first draft.

**Risks, in order:**
1. **Deposit area (3.1 or 3.53 cm²).**
   - Affects every Fabs-based number and MAC by 14 %, but not τ or the cut.
   - Settled on 23 December 2026: 3.53, from SPARTAN's XRF procedure (revision 2.3, 5 December 2025, section 5.2).
2. **Which τ∞ to use at SPARTAN.**
   - The deposit-specific reading makes the IMPROVE value (2.26) need a justification.
   - SPARTAN's own value (about 1.9) implies an odd Addis MAC.
   - This is a framing decision for Ann. It does not block anything, because the paper can carry the range 1.9 to 2.6.
3. **Scope creep in the mechanism.** Composition, grid, clumping, TOR on smoke filters: each could become its own study. Keep
   them as discussion with bounded tests, not new workstreams.

**Timeline against Ann's plan:**
- Outline this week: done (revision 2).
- Talk rehearsal with Ann next week.
- Meeting with the SPARTAN aethalometer collaborator the week of 14 December.
- Ann away 21 December to 1 January.
- A first full draft of sections 1 to 3 in January is realistic. The results exist; it is writing, figure polish and references.
  On Ann's two-papers-by-end-of-2027 view this is paper one.

## What to look into next

### Before the talk (week of 7 Dec, with Ann)

1. **Rehearse the data story** with the new deck (`deliverables/hips_spartan_story_2026-12-14/`), in this order:
   - HIPS bends;
   - not TOR, not FTIR;
   - not the instrument;
   - depends on the deposit;
   - what SPARTAN should do;
   - then the gallery, with the not-for-public caveat.
2. **Decide with Ann:**
   - τ∞ 2.26 with the 1.9 to 2.6 range, or the aethalometer value for SPARTAN;
   - τ in the main text, Fabs in the supplement;
   - whether to send the SPARTAN questions now or at the meeting.
3. **Correct the meeting wording** in anything shared: not "a fundamental optical-depth limit", but "a loading effect set by the
   deposit".

### Questions for SPARTAN (Randall and Chris, as Ann named them on 3 Dec; through Ann)

1. Is the PM2.5 deposit 3.1 or 3.53 cm²? (Settled: 3.53, from the XRF SOP, revision 2.3 of 5 December 2025.
   The 2019 BC SOP has the older 3.1.)
2. What supports the filter in the SS5 cartridge (the grid in Oxford et al. Fig. S7)?
3. May we have the routine UV-Vis readings for the Addis filters (an independent optical check at a second wavelength)?
4. May we have the full-resolution template photos of the Addis filters? These would let us measure each deposit's pattern
   against its τ. They are taken on the same template as Jeronimo et al. (2020).

### Analyses (bounded, in priority order)

**6 Dec update:** items 1 and 2 are done in
[hips_bend_sulfate_addis_20261206.ipynb](../../research/improve_hips_offset/hips_bend_sulfate_addis_20261206.ipynb); results in
[outline revision 3](hips-paper-outline-2026-12-06.md). In short:
- Non-EC mass per EC cannot explain Addis, and the 5 Dec thirds overstated that contrast.
- Sulfate share explains it: IMPROVE's lowest-sulfate fifth gives τ∞ 1.77 (Addis 1.90), and across 12 SPARTAN sites the extra bend
  follows sulfate share (ρ 0.87).
- New next tests:
  - an FTIR-free check at a sulfate-rich dark site (an aethalometer at Johannesburg or Pretoria, or UV-Vis there);
  - the TOR-charring bound on IMPROVE fire-season filters (item 3, now more important);
  - the τ∞ decision for Ann, reopened (a single value, or one that depends on sulfate).
- The deck's composition slide (8) still shows the overstated thirds and must change before the talk.

1. **Addis composition at matched loading.**
   - Where does Addis sit on the IMPROVE composition axis (non-EC mass per EC, sulfate and dust share)?
   - Does its bend match IMPROVE filters of the same composition and loading?
   - This frames "the Addis puzzle" with numbers. Data are on hand.
2. **SPARTAN sites by composition.**
   - Repeat the composition split across the SPARTAN network (FTIR EC or the aethalometers as reference) to see whether
     organic-rich SPARTAN sites bend more.
   - Data are on hand; uses the excess-only rule's exponents.
3. **TOR against HIPS on smoke filters.**
   - Bound how much of the IMPROVE fire-season bend could be TOR charring.
   - Use OPTR and the EC split fractions on July to October filters, and the CSN seasonal pairs.
   - One notebook, no new data.
4. **Photos, if SPARTAN shares them.** Measure line fraction and clumping per filter, and test τ∞ against pattern.
5. **UV-Vis, if shared.** Repeat the Addis bend test at the UV-Vis wavelength. If UV-Vis bends at the same τ, the cause is the
   deposit; if not, it points to the 633 nm HIPS geometry.

### Writing

- Start section 2 (data and methods) and section 3.1 now; they will not change.
- Collect the saturated-absorption references actually used for equation 1. Duysens (1956) and Drinovec et al. (2015) are in
  outline revision 1.
- Keep a running "wording rules" box at the top of the draft (see the outline).

### Housekeeping

- Commit the 4 and 5 Dec docs and notebooks. They are public-safe: no drain-disc data, and the third-party data and figure stay
  in git-ignored `output/`.
- Push and publish the gallery fixes from 3 and 4 Dec before sharing the gallery.
