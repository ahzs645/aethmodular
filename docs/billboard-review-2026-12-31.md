# What we took from billboard.js

A review of [billboard.js](https://github.com/naver/billboard.js) 4.2.1 (its site, README, v4 changelog,
performance notes and canvas source) against graph-kit and the gallery. The question was what is worth
bringing in. The answer is its second renderer, and on a second look three smaller features; the rest we have, or
do not need.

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

## Taken on a second look

The first version of this page said `DensityHexbin` and `RegionBrush` already covered billboard's Stanford plugin. They
did not: the hexbin had no region tool. Going through the list again, three things were missing and have a use here.

| billboard.js 4 | Here |
|---|---|
| Stanford plugin: a density plot with counted regions | `DensityHexbin`: drag a box or a lasso and the filters inside are counted on their values, printed in the shape ("378 of 531 (71 %)", also in the saved figure), listed, and highlighted on every chart |
| Funnel | `FilterAttrition` ("Where the filters went", Correlation tab): from every filter at the picked sites to those in the crossplot's fit, one bar per condition that removed some. Bars from one zero, not a taper, whose width cannot be read. A click lists what a condition removed |
| `legend.item.interaction.dblclick` | `Legend` `onSolo` (`lib/legendSolo`): a double-click shows one series alone, again shows all. `useLegend` passes it, so nearly every chart whose legend hides series has it (the treemap, with two sets of keys, does not) |

At the four focus sites with the default pair, the attrition chart reads 942 filters, 12 excluded in the export, 394
without HIPS BC, 536 in the fit.

## A third look: motion, and what our charts hid

Three reviews went through billboard's chart types, its data handling and its animation code, and compared each with
our charts. The useful part was less the missing chart types than faults in charts we already have.

### Fixed

| Chart | What was wrong |
|---|---|
| AERONET climatology, single scattering albedo | The legend ran the opposite way to the cells |
| Radar | A species with too few filters was drawn as zero, pulling the outline to the centre. It is now a gap, named under the chart |
| Monthly climatology | The line and the IQR band ran across months without filters. Both now break, and a month with fewer than 4 filters has a small marker |
| Ridgeline | The text said every ridge had the same peak height; they share one density scale. Groups under 8 filters vanished without a word |
| Time series | With series by group, the legend still listed the sites |
| Crossplot on log axes, sites ranked | Filters at or below zero, and sites with too few values, were dropped without a count |
| Hexbin, coverage heat map | One filter was nearly the colour of none |
| Bar plot, treemap, slope–intercept map, hexbin | Marks were keyed by position, so after a change one site's bar slid into another's |

### Taken

| billboard.js 4 | Here |
|---|---|
| Axis and shapes share one transition | `useAxisMotion` (graph-kit): a tick starts from where the last scale had its value, over the same time and easing as the marks. Before, dots slid over an axis that had already jumped |
| Joins matched by value | `useRowMotion` (graph-kit): the same rows in a new order slide to their new rank |
| `flow()`, timed `load()` | Play on the connected scatter (`lib/playback`) |
| Error bars | IQR crosses on the connected scatter; the mean as a diamond on the box plots |
| Transitions off in some states | `prefers-reduced-motion`, more than 1,000 dots, and hover readouts: everything jumps |

### The fit with and without your exclusions

Done on 1 January 2027. Under Filters → excluded: Mark, the crossplot dots in the fit with the filters excluded by
hand put back, and prints both slopes ("slope 1.384 → 1.285 without 1 filter"). It gives no second R², which would
invite excluding filters until it looks better.

Only hand exclusions are compared. The export's are settled, with recorded reasons, and one contaminated filter
(INDH-0172, about 60 µg/m³ EC) would decide the result: with them put back Delhi's Deming slope goes from 1.38 to 2.51,
and back to 1.38 without that one filter. Include already shows that fit.

### The other ideas

- **A slope per time window: no.** Tried on half-years (FTIR EC against HIPS BC, 95 % from resampled months). Addis
  gives 2.45, 2.37 and 2.08 in its three fullest, with overlapping intervals; no site drifts clearly.
- **A held reference fit: not now.** Separate fits per site and per season cover most comparisons.
- **Reported uncertainty on a hovered filter: waiting.** What the HIPS uncertainties mean is still an open item.

### Not taken

- **Growing bars, fades on load, legend fades.** Decoration.
- **Animating the scatter matrix.** About half a second a frame at 113,000 dots.
- **Stretching a chart while the window resizes.** It distorts the text.

## Left out

- **The library itself.** Its charts do not know our pins, exclusions, fits or record links, and those are most
  of what a gallery chart does.
- **Bullet charts.** `RangeRows` is one already (bands, a target tick and the measured points), and `RefBand` draws a
  guardrail on a plot.
- **Candlestick.** Its four numbers are a day's open, close, high and low. A month of filters has a distribution, and
  the box plots show that.
- **Gauge, pie and polar.** One value or a few shares on an angle; `StatTile`, the treemap and the stacked bars say the
  same with lengths.
- **Linked tooltips, dashed lines across gaps.** A hover already lights the same filter on every chart, and the
  rolling median breaks at gaps over 45 days on purpose.
- **A data worker** (`boost`). It would help only if the 132 regressions moved off the page's thread. That is the next
  thing to try if 4.6 s is still too slow.
- **A renderer control for the reader.** The two look the same, so the count decides.
