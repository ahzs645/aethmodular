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
| `optional/` | Material that is out of the paper but can be switched back on |

In the text, `[@Key]` cites, `[#fig-improve]` refers to a figure, `[[asset:fig-improve]]` places it, `$\tau$` is mathematics
and `{{tau_inf}}` is a number from `figures.mjs`. An unknown key or value stops the build.

## Optional material

The paper covers HIPS, SPARTAN and IMPROVE, with CSN and flame soot as evidence about HIPS. Two results are out of it and wait
for Ann to say whether they come back:

| Folder | Holds |
|---|---|
| `optional/sulfate/` | The ceiling and the site exponents against sulfate share: one figure, one table, the results section, and the remarks on it in the abstract, introduction, methods, discussion and limitations |
| `optional/aethalometer/` | HIPS against the aethalometers in Addis Ababa and Delhi: one figure, three rows of the ceiling figure and table, the methods paragraph, the results, and the remarks on it elsewhere |

To switch one on, name it in `"optional": []` in `paper.json`, or for one build:

    HIPS_OPTIONAL=sulfate npm run build
    HIPS_OPTIONAL=aethalometer,sulfate npm run build

That brings back the figures, tables, numbers and prose, and renumbers everything. Each folder keeps its passages in `text.md`,
its captions in `assets.json` and its figure code in `figures.mjs`. In the sections, `[[option:sulfate/abstract]]` marks where a
passage goes, and `[[option:sulfate/abstract]]words[[/option]]` marks words that it replaces. Keep these marks when rewriting a
section. The build stops if one that is needed has gone. With both on, the text is the paper as it stood on 23 December 2026,
apart from three sentences in the discussion and the place of Figure 2.

What the paper leaves out without the aethalometers, for Ann to weigh:

- They give Addis Ababa a lower ceiling than the 2.26 used: 1.90 [1.80, 1.99], and at most 2.18 once errors in the aethalometer
  are allowed for. With an offset it is 2.15 [1.92, 2.82]. Delhi gives 1.73 [1.43, 2.24].
- They are the only check of HIPS at a SPARTAN site that does not use FTIR EC. The limitations now say that there is none.
- The earlier sensitivity range, 1.9 to 2.6, was set with them ([the position note](../../docs/notes/hips-ceiling-position-2026-12-03.md)).
  The paper now uses the 90 % interval of the IMPROVE fit, 1.82 to 2.70, which needs neither them nor FTIR EC.
- They were also the reason to reject the ceiling of 3.00 that Addis Ababa gives with a slope for each season. The paper now only
  says that the ceiling, the season and the intercept cannot be told apart there.
- The two-zone deposit model that needs about half the deposit to be thin was fitted to them, so that sentence is parked too.

## The prose is a scaffold

The section text was drafted with an AI tool from the author's own draft and outline. Atmospheric Measurement Techniques does not
accept text or interpretation written by generative AI, and it is the target journal
([its policy](https://www.atmospheric-measurement-techniques.net/policies/ai_policy.html), read 23 December 2026). Rewrite the
sections and the captions in your own words before submitting. That includes the newest text, written on 23 December 2026: all of
"Which ceiling applies to SPARTAN" in `04-discussion.md`, "Estimates of the ceiling" in `91-supplement-checks.md`, every figure
caption, the notes in the ceiling table, which are in `figures.mjs`, and the sentences between `[[option:…]]` and `[[/option]]`.
The passages in `optional/*/text.md` are scaffold too.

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
  [the cut sensitivity note](../../docs/notes/hips-cut-sensitivity-2026-12-04.md).
- `data/ceiling_typed.json`: the CSN ceiling sorted by the previous filter.
- In the text: shares of IMPROVE and Delhi filters past the cut, the soot fit, the low-flow results and the CSN fit sorted by
  the previous filter.
- `optional/sulfate/improve_fifths.json`: from the 6 December sulfate notebook.
- `optional/aethalometer/ceiling_typed.json`: the intervals, offset fit and error bound, from
  [the ceiling evidence note](../../docs/notes/hips-ceiling-evidence-2026-11-30.md). The gallery export behind the note is not in git.
- In the optional text: the ceilings by sulfate fifth, the aethalometer intervals and log-log slopes, and the correlation within
  Addis Ababa.

## Decisions still open

- The ceiling: 2.26 for every site, with the 90 % interval of the IMPROVE fit, 1.82 to 2.70, as the
  sensitivity range, is the author's working choice. It awaits Ann's
  sign-off. The case for it follows [the position note](../../docs/notes/hips-ceiling-position-2026-12-03.md).
- Authors, affiliations and acknowledgements.
- Whether the sulfate result, the aethalometer result or both come back (see Optional material). Both wait for Ann. The parked
  text calls sulfate a marker, not a cause. Before it comes back: a check on 23 December 2026 found that the relation between
  sites (ρ 0.87) falls to 0.52 (p 0.08) once month averages are removed, and that it leans on the two Chilean sites. The check
  has no committed script, so repeat it before quoting it.

## Decided

- The target journal is Atmospheric Measurement Techniques.
- The deposit area is 3.53 cm². The source is SPARTAN's XRF procedure, revision 2.3 of 5 December 2025, section 5.2 (cited as `SpartanXrf2025`). Anwar's 2025 dissertation uses the same value (section 2.2.2.2). The older 3.1 cm² is in the 2019 reflectometer procedure (`SpartanEbc2019`).
  Ann should still confirm it for HIPS before submission, because the 2019 BC SOP says 3.1. That would move Fabs
  and MAC by about 14 %, but not $\tau$ or the cut.
