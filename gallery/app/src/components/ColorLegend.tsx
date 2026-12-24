import { useRef, useState } from 'react'
import { estimatorText, useEstimator } from '@/lib/regressionPrefs'
import * as d3 from 'd3'
import { INK, FONT } from '@/lib/theme'
import { adaptive, tickLabels } from '@/lib/format'
import { labelGutter } from '@/lib/fitLabel'
import { SchemePopover, type SchemeChoice } from '@/components/ColourSchemePicker'

/**
 * Continuous colour-ramp legend — react-graph-gallery's "color legend" for a
 * continuous scale (heatmap / choropleth / hexbin pages). One component so
 * every chart that colours by a number draws the same ramp with real tick
 * values, instead of a gradient div with the two end labels typed by hand.
 *
 * Accepts any d3 scale that maps a number to a colour (sequential, linear
 * with a colour range, or quantize); the ramp is sampled from the scale
 * itself, so the legend cannot disagree with the marks.
 *
 * Given the chart's `scheme` (lib/colourSchemes useColourScheme), the ramp is the colour control:
 * clicking it opens the list of palettes and the Reverse switch, so the chart needs no separate
 * Colours button. (A span, not a <button>: the export draws the ramp and leaves buttons out.)
 */
export function ColorLegend({
  scale,
  label,
  width = 180,
  format,
  note,
  ticks = 4,
  scheme,
}: {
  scale: { domain(): number[]; (v: number): string }
  label?: string
  width?: number
  format?: (v: number) => string
  /** trailing caption, e.g. "white = 0" */
  note?: string
  ticks?: number
  /** the chart's colour scheme: makes the ramp open the palette list */
  scheme?: SchemeChoice
}) {
  const method = useEstimator()
  const ramp = useRef<HTMLSpanElement>(null)
  const [open, setOpen] = useState(false)
  const dom = scale.domain()
  const lo = dom[0]
  const hi = dom[dom.length - 1]
  const n = 40
  const stops = d3.range(n + 1).map((i) => scale(lo + ((hi - lo) * i) / n))
  const x = d3.scaleLinear().domain([lo, hi]).range([0, width])
  const tickVals = x.ticks(ticks).filter((t) => t >= lo && t <= hi)
  // enough decimals to tell the ticks apart (a trace metal in µg/m³ ramps 0.001 to 0.004)
  const fmtV = format ?? tickLabels(tickVals)
  const h = 10
  const svgH = h + 20
  // room for the end tick labels, which are centred on the ramp's edges
  const PAD = 18
  const horizontal = (
    <svg className="ramp-h" width={width + 2 * PAD} height={svgH} viewBox={`0 0 ${width + 2 * PAD} ${svgH}`} fontFamily={FONT.family} style={{ maxWidth: '100%', height: 'auto' }}>
      <g transform={`translate(${PAD},0)`}>
        {stops.map((c, i) => (
          <rect key={i} x={(i * width) / (n + 1)} y={0} width={width / (n + 1) + 0.5} height={h} fill={c} />
        ))}
        <rect x={0} y={0} width={width} height={h} fill="none" stroke={INK.border} />
        {tickVals.map((t) => (
          <g key={t} transform={`translate(${x(t)},${h})`}>
            <line y2={3} stroke={INK.axis} />
            <text y={13} textAnchor="middle" fontSize={10} fill={INK.muted}>{fmtV(t)}</text>
          </g>
        ))}
      </g>
    </svg>
  )
  // the same ramp standing up, high values at the top and the ticks down its right side: what shows when the
  // legend sits beside the plot (lib/singleView, styles.css [data-legend-beside]); everywhere else, and in
  // every export, the ramp lies under the plot
  const y = d3.scaleLinear().domain([lo, hi]).range([width, 0])
  const VPAD = 7
  const tickW = labelGutter(tickVals.map((t) => fmtV(t)), { size: 10, min: 6 })
  const vW = h + 7 + tickW + 2
  const vertical = (
    <svg className="ramp-v" width={vW} height={width + 2 * VPAD} viewBox={`0 0 ${vW} ${width + 2 * VPAD}`} fontFamily={FONT.family}>
      <g transform={`translate(0,${VPAD})`}>
        {stops.map((c, i) => (
          <rect key={i} x={0} y={width - ((i + 1) * width) / (n + 1)} width={h} height={width / (n + 1) + 0.5} fill={c} />
        ))}
        <rect x={0} y={0} width={h} height={width} fill="none" stroke={INK.border} />
        {tickVals.map((t) => (
          <g key={t} transform={`translate(${h},${y(t)})`}>
            <line x2={3} stroke={INK.axis} />
            <text x={6} dy="0.32em" fontSize={10} fill={INK.muted}>{fmtV(t)}</text>
          </g>
        ))}
      </g>
    </svg>
  )
  const svg = <>{horizontal}{vertical}</>
  return (
    <span className="legend-item" data-tv="hide" style={{ gap: 8 }}>
      {label && <span>{label ? estimatorText(label, method) : label}</span>}
      {scheme ? <span ref={ramp} className={`legend-ramp${open ? ' open' : ''}`} role="button" tabIndex={0} aria-haspopup="dialog" aria-expanded={open}
        title={`Colours: ${scheme.value}${scheme.reverse ? ', reversed' : ''}. Click for other palettes`}
        onClick={(e) => { e.stopPropagation(); setOpen(!open) }} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setOpen(!open) } }}>{svg}</span> : svg}
      {open && scheme && ramp.current && <SchemePopover anchor={ramp.current} {...scheme} onClose={() => setOpen(false)} />}
      {note && <span className="legend-note">{note}</span>}
    </span>
  )
}

/**
 * Bubble-size legend — three reference circles for a sqrt radius scale, the
 * way react-graph-gallery's bubble-plot / bubble-map pages draw it. Laid out
 * side by side with the value under each, so the labels never overprint.
 */
export function SizeLegend({
  scale,
  label,
  format,
}: {
  scale: d3.ScalePower<number, number>
  label?: string
  format?: (v: number) => string
}) {
  const method = useEstimator()
  const [, hi] = scale.domain() as [number, number]
  if (!Number.isFinite(hi) || hi <= 0) return null
  const fmtV = format ?? adaptive
  const vals = [hi / 16, hi / 4, hi].filter((v) => v > 0)
  const rMax = scale(hi)
  const gap = 10
  let cx = 0
  const items = vals.map((v) => {
    const r = scale(v)
    cx += r
    const item = { v, r, cx }
    cx += r + gap + 12
    return item
  })
  const w = cx + 4
  const h = rMax * 2 + 18
  return (
    <span className="legend-item" data-tv="hide" style={{ gap: 8 }}>
      {label && <span>{label ? estimatorText(label, method) : label}</span>}
      <svg width={w} height={h} style={{ overflow: 'visible' }} fontFamily={FONT.family}>
        {items.map((it) => (
          <g key={it.v}>
            <circle cx={it.cx} cy={rMax + 1} r={it.r} fill="none" stroke={INK.axis} strokeWidth={1} />
            <text x={it.cx} y={rMax * 2 + 14} textAnchor="middle" fontSize={10} fill={INK.muted}>{fmtV(it.v)}</text>
          </g>
        ))}
      </svg>
    </span>
  )
}
