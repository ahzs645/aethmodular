# What we took from billboard.js

A review of [billboard.js](https://github.com/naver/billboard.js) 4.2.1 (its site, README, v4 changelog,
performance notes and canvas source) against graph-kit and the gallery. The question was what is worth
bringing in. The answer is one thing, its second renderer; the rest we have, or do not need.

## Taken: two renderers for one set of dots

billboard.js 4 draws a chart as SVG, or with one option as a single canvas. Three parts of that design
transfer. No code was copied, and the library is not a dependency.

| billboard.js | Here |
|---|---|
| `render.mode` switches the renderer; the geometry is shared | graph-kit `DotCloud` holds the dots, `DotLayer` draws them as circles or on a canvas, by count (2,000) |
| The canvas reads its colours from hidden SVG probes, so CSS themes still apply | `DotLayer` does the same per dot style, so `lib/themeCss`, the dark dot opacities and a chart's own theme need no canvas version |
| Hits come from a spatial index, not from elements | Already so: `HitLayer` |

billboard.js exports a canvas chart as the canvas's pixels. Our figures go into papers, so that was the reason
canvas had been ruled out here. `lib/export` instead asks the layer for its dots as circles
(`dotLayerSvg`): the saved file is a vector, in light colours, as before.

### Measured

Scatter matrix, 12 fields, four focus sites (113,410 dots), production build, headless Chromium with software
rendering at 1440 × 1000, median of three:

| | Circles | Canvas |
|---|---:|---:|
| Link to first paint | 11.6 s | 4.6 s |
| Style and layout | 5.9 s | 0.4 s |
| Elements in the chart | 116,478 | 2,937 |
| A legend click | 3.2 s | 1.3 s |
| A hover, to the second frame after it | 84 ms | 50 ms |

Most of what remains is script: React, the regressions of 132 panels, and about 0.4 s of drawing. Stamping
pre-drawn dots instead of drawing each was tried and left out: at most 1.8 times as fast on that last part,
with visibly shifted edges.

On screen, the scatter matrix and the analog lab match the circles within 12 of 255 levels at every pixel, in
both themes. The saved SVG of the Addis matrix has the same 24,948 circles and matches within 9; the file is 14 %
larger, since each circle now carries its own rim. The analog lab also stopped drawing its 5,000 dots again on
every hover (18 → 10 ms a move).

Not measured: the full SPARTAN network (its rows are not in the repository), a machine with a GPU, and Safari
or Firefox.

## Already here

| billboard.js 4 | Ours |
|---|---|
| Sankey, heat map, box plot (new in 4.2), treemap, radar | `MethodSankey`, `HeatMatrix`, `DistributionPanel`, `CompositionTreemap`, `RadarPlot` |
| Subchart and zoom | graph-kit `interactive/Navigator`, `DateBrush`, `SpectrumZoom` |
| Live resizing | `useDimensions` |
| Text-overlap plugin | graph-kit `labels` `placeLabels` |
| Sparkline and table-view plugins | graph-kit `Sparkline`, `DataTable` |
| Themes | paint pairs and `lib/themeCss`, graph-kit `chart-style` |

## Left out

- **The library itself.** Its charts do not know our pins, exclusions, fits or record links, and those are most
  of what a gallery chart does.
- **Bullet charts.** A value against a target range is a guardrail here, and `RefBand` draws those.
- **The Stanford plugin** (density with counted regions). `DensityHexbin` and `RegionBrush` cover it.
- **A data worker** (`boost`). It would help only if the 132 regressions moved off the page's thread. That is the next
  thing to try if 4.6 s is still too slow.
- **A renderer control for the reader.** The two look the same, so the count decides.
