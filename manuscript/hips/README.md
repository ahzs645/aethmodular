# HIPS paper

The working paper on HIPS and heavily loaded filters. The text is Markdown, the figures are drawn from the data the
gallery publishes, and one command builds the Word file and a paper file that Researcher can import.

| Edit | To change |
|---|---|
| `sections/*.md` | The text |
| `paper.json` | Title, section order, captions, equations |
| `figures.mjs` | The figures, and the numbers the text quotes |
| `kits.mjs` | Where the two kits are found |
| `tables/*.md`, `data/*.json` | Tables and small data sets copied from executed notebooks |
| `references.csl.json` | References |

In the text, `[@Key]` cites, `[#fig-improve]` refers to a figure, `[[asset:fig-improve]]` places it, `$\tau$` is mathematics
and `{{tau_inf}}` is a number from `figures.mjs`. An unknown key or value stops the build.

## The prose is a scaffold

The section text was drafted with an AI tool from the author's own draft and outline. Atmospheric Measurement Techniques does not
accept text or interpretation written by generative AI, and it is the target journal
([its policy](https://www.atmospheric-measurement-techniques.net/policies/ai_policy.html), read 23 December 2026). Rewrite the
sections and the captions in your own words before submitting. That includes the newest text, written on 23 December 2026: all of
"Which ceiling applies to SPARTAN" in `04-discussion.md`, "Estimates of the ceiling" in `91-supplement-checks.md`, every figure
caption, and the notes in the ceiling table, which are in `figures.mjs`.

## Build

It needs Node 22, `pandoc`, and built copies of two kits:

    # GraphKit: main at f29bd5a or later. Document Kit: apply the patch. Then npm install && npm run build in each
    export GRAPH_KIT=/path/to/graph-kit DOCUMENT_KIT=/path/to/document-kit
    npm install
    npm run build

- `output/hips-paper.docx`: numbered lines, Word equations, figures as vectors, linked cross-references.
- `output/hips-paper.zip`: import it in Researcher. Each figure carries its data as well as its picture, except
  the correction and ceiling figures, which are two charts in one picture each.
- `output/figures/`: each figure as `fig01.png` and so on at 600 dpi, as SVG, and as its GraphKit JSON.

`npm run values` prints every number the text can quote. It needs `GRAPH_KIT` too, which does the straight-line fits.

## Figures

They follow [AMT's rules](https://www.atmospheric-measurement-techniques.net/submission.html) (read 23 December 2026): at
least 80 mm wide and 300 dpi, one file for each figure, panels marked (a) and (b), symbols explained in a legend and not in
the caption, exponents in units, one typeface, and colours that colour-blind readers can tell apart.

- Most are 83 mm wide, the one-column width in the Copernicus LaTeX template. Its two-column example is 120 mm, and its text
  is 177 mm wide. The correction and ceiling figures are 165 mm, the widest that fits this
  Word file at full size.
- Type is 8 pt and no line is under 0.5 pt at that width. AMT gives no type size.
- Two axes that hold the same quantity get one pair of limits, a square panel and a 1:1 line. Others get neither.
- AMT prefers vector PDF or EPS with the fonts embedded. The build writes neither, so convert the SVG or submit the PNG.

## Patches

These are changes to the author's other repositories, kept here until they are applied there.

| Patch | Made on | Adds |
|---|---|---|
| `document-kit-manuscripts.patch` | fb6a575 | Equation block, line numbers, links to captions. The build needs it |
| `researcher-graph-kit-figures.patch` | a1856c53 | Redraws a figure from its GraphKit data. Also needs `@ahzs645/graph-kit` added to `twenty-front` |

## Numbers that are typed, not computed

The build cannot recompute these because their inputs are not in the repository. Check them again if the analysis changes:

- `tables/tab-onset.md`, `tab-rules.md` and `tab-volume.md`: from the author's draft and
  [the cut sensitivity note](../../docs/hips-cut-sensitivity-2026-12-04.md).
- `data/improve_sulfate_fifths.json`: from the 6 December sulfate notebook.
- `data/ceiling_typed.json`: the aethalometer intervals, offset fit and error bound, from
  [the ceiling evidence note](../../docs/hips-ceiling-evidence-2026-11-30.md), and the CSN ceiling sorted by the previous filter.
  The gallery export behind the note is not in git.
- In the text: shares of IMPROVE and Delhi filters past the cut, the aethalometer intervals and log-log slopes, the soot
  fit, the low-flow results and the CSN fit sorted by the previous filter.

## Decisions still open

- The ceiling: 2.26 for every site, with 1.9 to 2.6 as the sensitivity range, is the author's working choice. It awaits Ann's
  sign-off. The case for it follows [the position note](../../docs/hips-ceiling-position-2026-12-03.md).
- Authors, affiliations and acknowledgements.
- How strongly to state the sulfate result. The text calls sulfate a marker, not a cause.

## Decided

- The target journal is Atmospheric Measurement Techniques.
- The deposit area is 3.53 cm². Ann should confirm it before submission, because the 2019 BC SOP says 3.1. That would move Fabs
  and MAC by about 14 %, but not $\tau$ or the cut.
