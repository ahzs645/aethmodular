"""Weekly update slide, week of 30 Nov - 4 Dec 2026: the HIPS loading effect.

Same one-slide layout as the previous weekly update (Week of Nov 2-6, AAAR recap):
kicker, claim title, figure cards on the left, takeaways / implication / progress / writing on the right.
Run make_figures.py first, then: python deliverables/weekly_update_2026-12-04/build_slide.py  (needs python-pptx)
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "weekly_update_2026-12-04.pptx"

FONT = "Inter"
BG, INK, MUTED, BLUE = "F5F4F0", "22252A", "55585E", "2C6E9E"
BOX, LINE = "E4ECF5", "E2DFD8"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid()
s.background.fill.fore_color.rgb = rgb(BG)


def text(x, y, w, h, runs, size=12, color=INK, bold=False, anchor=MSO_ANCHOR.TOP, spacing=None):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {bold, color}) pieces."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if spacing:
            p.space_after = Pt(spacing)
        pieces = [(para, {})] if isinstance(para, str) else para
        for t, o in pieces:
            r = p.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def rect(x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if radius is not None:
        sh.adjustments[0] = radius
    return sh


# ---------------------------------------------------------------- header
text(0.55, 0.42, 9, 0.3, "WEEKLY UPDATE · WEEK OF NOV 30 – DEC 4, 2026", size=13, color=BLUE, bold=True)
text(0.55, 0.72, 12.3, 0.65, "HIPS Reads Low on Heavily Loaded Filters, Not FTIR", size=30, bold=True)

# ---------------------------------------------------------------- left: four figure cards
text(0.55, 1.55, 8, 0.3, "What the data show", size=15, bold=True)
CARD_W, CARD_H, GAP = 3.95, 2.62, 0.16
X0, Y0 = 0.55, 1.98
cards = [
    ("f1_improve_bend.png", "IMPROVE, all 348k filters: HIPS bends away from linear"),
    ("f2_csn_check.png", "CSN cross-check: IMPROVE under-reads past τ ≈ 0.45"),
    ("f3_spartan_sites.png", "SPARTAN: every Addis filter is past τ 0.45"),
    ("f4_addis_linearised.png", "Addis linearised: intercept −6.17 → 0.0 µg/m³"),
]
for k, (img, cap) in enumerate(cards):
    cx = X0 + (k % 2) * (CARD_W + GAP)
    cy = Y0 + (k // 2) * (CARD_H + GAP)
    rect(cx, cy, CARD_W, CARD_H, "FFFFFF", LINE, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    pic_w = CARD_W - 0.24
    pic = s.shapes.add_picture(str(FIG / img), Inches(cx + 0.12), Inches(cy + 0.1), width=Inches(pic_w))
    max_h = CARD_H - 0.62
    if pic.height > Inches(max_h):  # keep the caption room
        ratio = Inches(max_h) / pic.height
        pic.height = Inches(max_h)
        pic.width = int(pic.width * ratio)
        pic.left = int(Inches(cx) + (Inches(CARD_W) - pic.width) / 2)
    text(cx + 0.16, cy + CARD_H - 0.5, CARD_W - 0.3, 0.44, cap, size=11.5, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- right column
RX, RW = 8.95, 3.95
text(RX, 1.55, RW, 0.3, "Key takeaways", size=15, bold=True)
text(RX, 1.9, RW, 1.9, [
    "1.  HIPS has a ceiling: on dark filters (τ ≳ 0.45) it under-reads. FTIR EC does not; the AAAR “FTIR problem” was HIPS.",
    "2.  CSN–IMPROVE matched pairs show the same under-read with no TOR involved.",
    "3.  Consistent with White et al. (2025): their α fixes screen pixelation, IMPROVE’s extra problem. SPARTAN’s is loading alone, at a far larger scale.",
], size=11, spacing=4)

rect(RX, 3.82, RW, 1.02, BOX, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
rect(RX, 3.82, 0.06, 1.02, BLUE)
text(RX + 0.22, 3.9, RW - 0.35, 0.9, [
    [("Implication", {"bold": True, "color": BLUE, "size": 12})],
    "SPARTAN should report FTIR EC. HIPS past τ 0.45 is compromised: QC and qualitative use only, linearised with τ∞ 2.26 (1.9–2.6).",
], size=11, spacing=2)

text(RX, 5.0, RW, 0.3, "Research progress", size=15, bold=True)
text(RX, 5.34, RW, 0.95, [
    "•  All 233 Addis filters in the gallery (was 189)",
    "•  Fire season: IMPROVE τ∞ 1.4 Jul–Oct, 3.3 Nov–Jun",
    "•  White’s α mapped to our τ∞ (α 10 ≈ 2.96)",
    "•  Reran White’s CSN comparison on 2,372 pairs",
], size=11, spacing=1)

text(RX, 6.36, RW, 0.3, "Writing", size=15, bold=True)
text(RX, 6.7, RW, 0.5,
     "Paper outline this week: nonlinearity, the 0.45 cutoff, correction, relation to White et al., what SPARTAN reports.",
     size=11, color=MUTED)

# ---------------------------------------------------------------- speaker notes
s.notes_slide.notes_text_frame.text = """SAY:
This week's one-liner: HIPS reads low on heavily loaded filters, and that, not FTIR, is the Addis problem. Top left is every IMPROVE filter, 348 thousand of them, as a density in the background so nobody has to take the medians on faith; the group medians follow the straight line on light filters and bend away from it above an optical depth of about 0.45. Top right is a check with no TOR in it: CSN and IMPROVE sample the same days, and past about 0.45 IMPROVE reads progressively lower than CSN. Bottom left is what that means for SPARTAN: the sites ranked by how many filters are past 0.45. Every Addis filter is; Dhaka, Kanpur, Ilorin, Bujumbura and Bandung are close behind; Beijing barely. Bottom right: linearising the Addis HIPS values with the ceiling takes the FTIR-versus-HIPS intercept from minus 6.2 to zero, without forcing it. So the recommendation is that SPARTAN report FTIR EC and use HIPS past 0.45 only for QC and qualitative guidance.

NOTES:
- Wording agreed with Ann: filters past the cutoff are "compromised", not "lost".
- Cutoffs: tau 0.45 = 20 % expected under-read, tau 0.68 = 30 % (docs/hips-loading-protocol.md). 0.45 is corroborated by the CSN/IMPROVE jump; a sensitivity analysis around it (rolling median, distance from 1:1) is still to do.
- Ceiling: operate at tau_inf 2.26 (published IMPROVE value), sensitivity 1.9 to 2.6 (docs/hips-ceiling-position-2026-12-03.md). Do not use ~3 for SPARTAN; nothing from SPARTAN's own filters supports it.
- Addis numbers: 189 filters with FTIR EC (233 with HIPS), Deming lambda 2.96, MAC 10. Reported 2.31x - 6.17; linearised 0.55x + 0.01; MAC for slope 1 = 18.3 (range 14 to 30). The level (MAC) stays open until the paired light/dark experiment or Addis TOR filters. Qualitative, not quantitative.
- Equations: ours tau = L / (1 + L/tau_inf), L = a x (EC on filter, ug), a = 0.0372 per ug. White et al. 2025 Eq. 15 uses screen contrast alpha; alpha 10 behaves like tau_inf 2.96, tau_inf 2.26 like alpha 15.4. Mathematically linked, physically different problems (pixelation vs loading), so SPARTAN uses tau_inf, not alpha.
- CSN panel: on IMPROVE itself White's alpha 10 gives the better average (mean ratio 1.03), because the ceiling curve over-corrects the few pairs near the ceiling; by fit the two are not separable (7.3 % vs 8.7 % rms). 2,372 pairs, 4 sites, Aug 2020 to Dec 2025.
- Season: IMPROVE's ceiling is lower Jul-Oct (1.42) than Nov-Jun (3.26), plausibly wildfire smoke. Ann: IMPROVE drops filters once flow falls ~20 % (XX flag), but older heavy smoke filters still pass; that is selection, not a correction.
- Applying the correction to every filter makes light-filter sites worse (Delhi slope 0.14 -> 0.38 on filters below 0.45). Next run corrects only filters above 0.45; the gallery label "tau below 0.45" is reversed and needs fixing.
- IMPROVE density x-axis stops at 90 ug (669 of 347,936 filters lie outside the grid); Ann wants all data shown, so widen it in the next version.
- Baseline-corrected (AIRSpec) EC is out of scope for this paper: raw FTIR EC only.
- Use "SPARTAN" and "IMPROVE", not "us" and "them".
- Next: paper outline (Ann's ask); references for the tau equation (adapted from saturated-absorption literature); Sina meeting week of Dec 14 to correct the AAAR message; gallery access for Sina, marked not for public use; share the ~150x faster AIRSpec code with Satoshi.
"""
prs.save(OUT)
print("wrote", OUT)
