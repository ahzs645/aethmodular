# HIPS paper

The working paper on HIPS and heavily loaded filters. The text is Markdown, the figures are drawn from the data the
gallery publishes, and one command builds the Word file and a paper file that Researcher can import.

| Edit | To change |
|---|---|
| `sections/*.md` | The text |
| `paper.json` | Title, section order, captions, equations |
| `figures.mjs` | The figures, and the numbers the text quotes |
| `tables/*.md`, `data/*.json` | Tables and small data sets copied from executed notebooks |
| `references.csl.json` | References |

In the text, `[@Key]` cites, `[#fig-improve]` refers to a figure, `[[asset:fig-improve]]` places it, `$\tau$` is mathematics
and `{{tau_inf}}` is a number from `figures.mjs`. An unknown key or value stops the build.

## The prose is a scaffold

The section text was drafted with an AI tool from the author's own draft and outline. Atmospheric Measurement Techniques does not
accept text or interpretation written by generative AI, and other journals ask for it to be declared. Rewrite the
sections in your own words before submitting, and check the target journal's policy
([AMT's](https://www.atmospheric-measurement-techniques.net/policies/ai_policy.html), read 23 December 2026).

## Build

It needs Node 22, `pandoc`, and built copies of two kits:

    # GraphKit and Document Kit: apply the patch, then npm install && npm run build
    export GRAPH_KIT=/path/to/graph-kit DOCUMENT_KIT=/path/to/document-kit
    npm install
    npm run build

- `output/hips-paper.docx`: numbered lines, Word equations, figures as vectors, linked cross-references.
- `output/hips-paper.zip`: import it in Researcher. Each figure carries its data as well as its picture.
- `output/figures/`: each figure as SVG and as its GraphKit JSON.

`npm run values` prints every number the text can quote.

## Patches

These are changes to the author's other repositories, kept here until they are applied there.

| Patch | Made on | Adds |
|---|---|---|
| `document-kit-manuscripts.patch` | fb6a575 | Equation block, line numbers, links to captions. The build needs it |
| `graph-kit-legend-marks.patch` | f139ebb | Legend shows dots and bands as drawn; no gap where a title is empty |
| `researcher-graph-kit-figures.patch` | a1856c53 | Redraws a figure from its GraphKit data. Also needs `@ahzs645/graph-kit` added to `twenty-front` |

## Numbers that are typed, not computed

The build cannot recompute these because their inputs are not in the repository. Check them again if the analysis changes:

- `tables/tab-onset.md`, `tab-rules.md` and `tab-volume.md`: from the author's draft and
  [the cut sensitivity note](../../docs/hips-cut-sensitivity-2026-12-04.md).
- `data/improve_sulfate_fifths.json`: from the 6 December sulfate notebook.
- In the text: shares of IMPROVE and Delhi filters past the cut, the aethalometer intervals and log-log slopes, the soot
  fit, the low-flow results and the CSN fit sorted by the previous filter.

## Decisions still open

- Which ceiling to use for SPARTAN: 2.26 with a range of 1.9 to 2.6 (used here), or one that depends on sulfate.
- The deposit area, 3.1 or 3.53 cm² (3.53 is used here).
- Authors, affiliations, target journal and acknowledgements.
- How strongly to state the sulfate result. The text calls sulfate a marker, not a cause.
