import { fitUncertainty } from '@/lib/fitUncertainty'
import { robustDomain } from '@/lib/axes'
import { RegressionLines, RegressionGroupLines } from '@/components/RegressionOverlay'
import { PairFits, useRegressions } from '@/lib/regressionPrefs'
import { fitGroupingOption, useChartOptions } from '@/lib/chartOptions'
import { groupedRegressions, type FitGrouping } from '@/lib/siteRegression'
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { FieldMultiSelect, useFieldChoice, type FieldPreset } from '@/components/FieldMultiSelect'
import { FIELD_PRESETS } from '@/lib/fieldPresets'
import { ColorLegend } from '@/components/ColorLegend'
import { Legend, useLegend } from '@/components/Legend'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { FocusLayer, PinRing, focusStyle, useHighlightActions } from '@/lib/highlight'
import { HitLayer } from '@/components/HitLayer'
import { DotLayer } from '@ahzs645/graph-kit/react/DotLayer'
import { DotCloud } from '@ahzs645/graph-kit/dots'
import { siteOf, useFilterEdits } from '@/lib/filterEdits'
import { RESTATES, isBookkeeping, sameProduct } from '@/fieldLineage'
import { corrMatrix, fmt, regression } from '@/lib/stats'
import { INK, FONT, prettyUnit } from '@/lib/theme'
import { HeatCell } from '@/components/HeatCell'
import { useCorrelationColours } from '@/lib/colourSchemes'
import type { FilterRow, MetaFile } from '@/lib/types'
import { useFitHeight, useFrameHeight } from '@/lib/chartFit'
import { wrapCategory } from '@/components/CategoryAxis'
import { Crossplot, type CrossPoint } from '@/components/Crossplot'
import { MENU_ACTION } from '@/lib/filterEdits'
import { XIcon } from '@/components/Icons'
import { createPortal } from 'react-dom'
import { Dialog, NESTED_POPOVERS } from '@/components/Dialog'
import { chemText } from '@/lib/format'
import { clipText, labelGutter } from '@/lib/fitLabel'
import { ExcludedNote } from '@/lib/markedRows'
import { seasonColor, siteColor } from '@/lib/siteColours'
import { listParam, listToParam, useSearchParam } from '@/lib/url'
import { useRegionBrush } from '@/components/RegionBrush'
import { clampTo, itemsInRegion, pixelsFromRegion, regionFromPixels, type PixelShape, type Region } from '@/lib/brushRegion'

const ENCODINGS = ['Colour', 'Circle size', 'Scatter matrix'] as const
// the scatter matrix's selection tool in its off-diagonal cells (a drag across a histogram always selects a range)
const TOOLS = ['Box', 'Lasso'] as const
const MIN_N = 20
// the scatter matrix draws up to twelve fields (the 'Top 12' preset in full); past that the button says how many are drawn
const SPLOM_MAX = 12


/**
 * Correlogram — the chemistry correlation matrix, 14 figures in the estate.
 * AGENTS.md asks for R² when ranking relationship strength and signed r only
 * where direction matters; here direction is the whole point, so cells carry
 * signed r and the tooltip adds R².
 *
 * Restatements (the HIPS unit conversion and public FTIR carbon duplicates)
 * are dropped because their near-perfect correlations are not new findings.
 *
 * `Scatter matrix` is react-graph-gallery's own correlogram: the pairwise
 * scatterplots of a handful of species with their histograms on the diagonal.
 * The r-matrix says *how much* two species co-vary; the scatter matrix shows
 * *how* — a single Beijing dust day can carry a correlation on its own, and
 * only the cloud shows it.
 */
export function Correlogram({ rows, meta }: { rows: FilterRow[]; meta: MetaFile }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const tip = useTooltip(wrapRef)
  // pins, the brush and the handlers only: a hover anywhere in the gallery does not re-render the chart
  const hl = useHighlightActions()
  const lg = useLegend()
  const colours = useCorrelationColours('correlogram')

  const siteCodes = useMemo(
    () => ['All', ...meta.sites.filter((s) => rows.some((r) => r.code === s.code)).map((s) => s.code)],
    [meta.sites, rows]
  )
  const { methods, grouping: chosenGrouping, setGrouping } = useRegressions()
  // the options and when each applies (lib/chartOptions): species and fit grouping belong to the
  // scatter matrix; with one site in the matrix (a site picked, or one in view) a fit per site is the pooled fit
  const o = useChartOptions('correlogram', [
    { key: 'site', label: 'Site', style: 'select', default: 'ETAD', choices: siteCodes.map((c) => ({ value: c, label: c === 'All' ? 'All sites' : meta.sites.find((s) => s.code === c)?.name ?? c })) },
    { key: 'encoding', label: 'Encoding', choices: ENCODINGS, default: 'Colour' },
    // which fields: a preset or the reader's own (components/FieldMultiSelect); the scatter matrix draws the first SPLOM_MAX
    { key: 'fields', node: () => <FieldMultiSelect meta={meta} {...fieldChoice.props} max={encoding === 'Scatter matrix' ? SPLOM_MAX : undefined} /> },
    fitGroupingOption({ bind: [chosenGrouping, setGrouping as (v: never) => void],
      when: (c) => c.encoding === 'Scatter matrix' && (c.estimators as number) > 0,
      offerSite: (c) => c.site === 'All' && (c.nSites as number) > 1 }),
    { key: 'select', label: 'Select', choices: TOOLS, default: 'Box', when: (c) => c.encoding === 'Scatter matrix',
      title: 'Drag in any cell to select the filters in a box or a lasso (a drawn box can be dragged); drag across a histogram on the diagonal for a range of that one species. Every chart on the page dims to the selection; click empty space to clear it' },
    // the count and Keep / Exclude / Reset, after the hook: it reads the rows worked out below
    { key: 'subset', when: (c) => c.encoding === 'Scatter matrix', node: () => subsetControls },
  ], { estimators: methods.length, nSites: siteCodes.length - 1 })
  const effectiveSite = o.values.site as string
  const encoding = o.values.encoding as (typeof ENCODINGS)[number]
  const matrixGrouping = o.values.grouping as FitGrouping
  const tool = o.values.select === 'Lasso' ? 'lasso' : 'box'
  const sub = useMemo(() => (effectiveSite === 'All' ? rows : rows.filter((r) => r.code === effectiveSite)), [rows, effectiveSite])

  // the fields that can be shown here: measured (no restatements, uncertainties, MDLs) with ≥ MIN_N filters
  const { avail, nOf } = useMemo(() => {
    const nOf: Record<string, number> = {}
    for (const f of meta.fields) if (!(f in RESTATES) && !isBookkeeping(f)) nOf[f] = sub.filter((r) => typeof r[f] === 'number').length
    return { avail: Object.keys(nOf).filter((f) => nOf[f] >= MIN_N), nOf }
  }, [sub, meta.fields])
  const presets = useMemo<FieldPreset[]>(() => [
    { key: 'top', label: 'Top 12 by coverage', note: 'the twelve fields with the most filters here', fields: (av) => [...av].sort((a, b) => (nOf[b] ?? 0) - (nOf[a] ?? 0)).slice(0, 12) },
    ...FIELD_PRESETS,
  ], [nOf])
  // which fields: a preset or the reader's own, kept in the URL as corrp / corrf
  const fieldChoice = useFieldChoice('corr', avail, presets, 'top')
  const chosen = fieldChoice.chosen

  // Computed from the live subset rather than a precomputed file, so the
  // season/site/date filters above actually move these numbers.
  const block = useMemo(() => {
    const fields = chosen
    const matrix = corrMatrix(sub, fields, sameProduct)
    const n: Record<string, number> = {}
    for (const f of fields) n[f] = sub.filter((r) => typeof r[f] === 'number').length
    const name = effectiveSite === 'All' ? 'All sites' : meta.sites.find((s) => s.code === effectiveSite)?.name ?? effectiveSite
    return { code: effectiveSite, name, fields, matrix, n }
  }, [sub, effectiveSite, chosen, meta.sites])

  // the scatter matrix draws the first SPLOM_MAX of the chosen fields. The same array until the choice
  // changes: the matrix's scales key on it, and new scales redraw every panel's dots (a tooltip re-renders this chart)
  const splomFields = useMemo(() => chosen.slice(0, SPLOM_MAX), [chosen])
  // stable inputs for the matrix's memoised panels: the rows only change with the data or the legend
  const hiddenKey = meta.sites.filter((x) => !lg.show(x.name)).map((x) => x.name).join('|')
  const splomRows = useMemo(() => sub.filter((r) => lg.show(r.site)), [sub, hiddenKey]) // eslint-disable-line react-hooks/exhaustive-deps
  // the legends' entries, worked out once per set of rows (a sites × rows scan on every render was the matrix's slowest part)
  const siteItems = useMemo(() => { const there = new Set(sub.map((r) => r.site)); return meta.sites.filter((s) => there.has(s.name)).map((s) => ({ label: s.name, color: s.color })) }, [sub, meta.sites])
  const seasonItems = useMemo(() => { const there = new Set(splomRows.map((r) => r.season)); return meta.seasons.filter((se) => there.has(se.name)).map((se) => ({ label: se.name, color: se.color, shape: 'line' as const, parent: 'Fit per season' })) }, [splomRows, meta.seasons])
  const dimKey = `${hiddenKey}#${lg.hover ?? ''}`

  // Keep / Exclude narrow this matrix only (PairPlot's filters): the steps stack, kept here as the filters kept (each
  // Keep intersects) and the filters excluded (each Exclude adds), which is the same whatever order they were taken in.
  // In the link, like the chart's other options. The page-wide keep and exclude stay where they were: the brush bar
  // and the right-click menu act on the same selection for every chart.
  const [keepParam, setKeepParam] = useSearchParam<string>('correlogram.keep', '')
  const [dropParam, setDropParam] = useSearchParam<string>('correlogram.drop', '')
  const keptHere = useMemo(() => listParam(keepParam), [keepParam])
  const droppedHere = useMemo(() => listParam(dropParam) ?? new Set<string>(), [dropParam])
  const matrixRows = useMemo(() => (!keptHere && droppedHere.size === 0 ? splomRows
    : splomRows.filter((r) => (!keptHere || keptHere.has(r.id)) && !droppedHere.has(r.id))), [splomRows, keptHere, droppedHere])
  // the selection among the matrix's filters (the brush may have come from another chart)
  const picked = useMemo(() => (hl.selected ? matrixRows.filter((r) => hl.selected!.has(r.id)).map((r) => r.id) : []), [hl.selected, matrixRows])
  const narrowed = keptHere !== null || droppedHere.size > 0
  const keepPicked = () => { setKeepParam(listToParam(new Set(picked)) ?? ''); hl.setSelected(null) }
  const excludePicked = () => { setDropParam(listToParam(new Set([...droppedHere, ...picked])) ?? ''); hl.setSelected(null) }
  const resetSteps = () => { setKeepParam(''); setDropParam('') }
  const scopeNote = 'Keep and Exclude narrow this scatter matrix only, and stack (kept in the link); Reset brings every filter back. To keep or exclude the selection on every chart, use the brush bar at the foot of the page or the right-click menu.'
  const subsetControls = (
    <span className="control matrix-subset" title={scopeNote}>
      <span><strong>{matrixRows.length}</strong> of {splomRows.length} filters{picked.length > 0 && <> · <strong>{picked.length}</strong> selected</>}</span>
      <button type="button" className="btn" disabled={picked.length === 0} onClick={keepPicked} title="Narrow the matrix to the selected filters (this chart only)">Keep</button>
      <button type="button" className="btn" disabled={picked.length === 0} onClick={excludePicked} title="Take the selected filters out of the matrix (this chart only)">Exclude</button>
      <button type="button" className="btn quiet" disabled={!hl.selected} onClick={() => hl.setSelected(null)} title="Clear the selection (a click on empty space in the matrix does too)">Clear</button>
      <button type="button" className="btn quiet" disabled={!narrowed} onClick={resetSteps} title="Undo every Keep and Exclude: the matrix draws all its filters again">Reset</button>
      <span className="hint">{narrowed ? 'narrowed in this chart only' : 'Keep / Exclude act on this chart only'}</span>
    </span>
  )
  // a matrix cell opened as a crossplot (right-click a cell: lib/filterEdits MENU_ACTION, detail "x|y")
  const [pair, setPair] = useState<[string, string] | null>(null)
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const open = (e: Event) => { const [x, y] = String((e as CustomEvent).detail).split('|'); if (x && y) setPair([x, y]) }
    el.addEventListener(MENU_ACTION, open)
    return () => el.removeEventListener(MENU_ACTION, open)
  }, [])

  // the gutters are measured from the names: rows in a left column (never more than ~40% of a phone's
  // width, longer names cut with an ellipsis), columns rotated -52° above the matrix
  const nameRoom = labelGutter(block.fields, { size: 10.5, pad: 12, min: 60, max: 240 })
  const leftPad = Math.min(nameRoom, Math.max(100, Math.round(width * 0.4)))
  const topPad = Math.max(48, Math.round(Math.min(nameRoom, 200) * Math.sin((52 * Math.PI) / 180)) + 12)
  const rowName = (f: string) => clipText(chemText(f), leftPad - 12, { size: 10.5 })
  const colName = (f: string) => clipText(chemText(f), Math.min(nameRoom, 200) - 12, { size: 10.5 })
  // the names lean right, so the last column's reaches past the matrix
  const rightPad = Math.max(30, Math.round(Math.min(nameRoom, 200) * Math.cos((52 * Math.PI) / 180)))
  const [fit, onFit] = useFrameHeight()
  // a readable size on the page; fitted (a tile, the single-chart view) as large as the room allows
  const size = fit === null ? Math.min(Math.max(320, width - leftPad - rightPad - 10), 660)
    : Math.max(120, Math.min(width - leftPad - rightPad - 10, fit - topPad - 20))
  const cell = size / Math.max(1, block.fields.length)

  const color = useMemo(
    () => d3.scaleLinear<string>().domain([-1, -0.66, -0.33, 0, 0.33, 0.66, 1]).range(colours.stops).clamp(true),
    [colours.stops.join()] // eslint-disable-line react-hooks/exhaustive-deps
  )

  return (
    <ChartFrame
      id="correlogram" onFit={onFit}
      title="Correlogram — how the chemistry co-varies"
      subtitle="Pearson r between species at one site; the colour scale below runs from negative to positive r (click the scale for other colours). The in-house and ChemSpec EC feeds both report FTIR EC, so the duplicate ChemSpec carbon fields are omitted. 'Scatter matrix' shows the clouds behind a few cells, with each species' histogram on the diagonal."
      provenance="stands in for 14 correlogram + heatmap figures · react-graph-gallery.com/correlogram"
      controls={o.controls()}
    >
      <div ref={wrapRef} className="chart-wrap centered" style={{ overflowX: 'auto' }}>
        {block.fields.length < 2 ? (
          <p className="frame-empty">{avail.length < 2 ? `Fewer than two fields with ≥${MIN_N} filters in this subset.` : 'Choose at least two fields in Fields.'}</p>
        ) : encoding === 'Scatter matrix' ? (
          splomFields.length < 2 ? (
            <Empty>Choose at least two fields in Fields.</Empty>
          ) : (
            <ScatterMatrix grouping={matrixGrouping} meta={meta} rows={matrixRows} fields={splomFields} tool={tool} width={fit === null ? Math.min(width, Math.max(760, 160 + 100 * splomFields.length)) : width} tip={tip} hl={hl} units={meta.field_units} dim={lg.dim} dimKey={dimKey} />
          )
        ) : (
          <svg width={size + leftPad + rightPad} height={size + topPad + 20} className="animated">
            <g transform={`translate(${leftPad},${topPad})`}>
              {block.fields.map((fa, i) =>
                block.fields.map((fb, j) => {
                  const r = block.matrix[i][j]
                  if (r === null) return null
                  const cx = j * cell
                  const cy = i * cell
                  const rad = (cell / 2 - 1.5) * Math.sqrt(Math.abs(r))
                  return (
                    <HeatCell key={`${i}-${j}`} x={cx} y={cy} width={cell} height={cell} fill={encoding === 'Colour' ? color(r) : INK.panel} stroke={INK.panel}
                      label={cell > 26 && encoding === 'Colour' ? fmt(r, 2) : null} fontSize={Math.min(10, cell / 3.4)}
                      onEnter={(e) => tip.show(e, [fa, `vs ${fb}`, `r = ${fmt(r, 3)} · R² = ${fmt(r * r, 3)}`, `n = ${Math.min(block.n[fa] ?? 0, block.n[fb] ?? 0)}`])}
                      onLeave={tip.hide}>
                      {encoding === 'Circle size' && <circle cx={cx + cell / 2} cy={cy + cell / 2} r={Math.max(1, rad)} fill={color(r)} />}
                    </HeatCell>
                  )
                })
              )}
              {block.fields.map((f, i) => (
                <text key={`r${i}`} x={-8} y={i * cell + cell / 2} dy="0.32em" textAnchor="end" fontSize={10.5} fill={INK.text} fontFamily={FONT.family}>
                  {rowName(f)}<title>{f}</title>
                </text>
              ))}
              {block.fields.map((f, j) => (
                <text key={`c${j}`} transform={`translate(${j * cell + cell / 2},-8) rotate(-52)`} fontSize={10.5} fill={INK.text} fontFamily={FONT.family}>
                  {colName(f)}<title>{f}</title>
                </text>
              ))}
            </g>
          </svg>
        )}
        {encoding === 'Scatter matrix' && pair && <PairFocus pair={pair} rows={matrixRows} meta={meta} site={block.name} onClose={() => setPair(null)} />}
        <div className="legend">
          {encoding === 'Scatter matrix' ? (
            <>
              <Legend items={siteItems} {...lg.props} note="diagonal: histogram of the species · off-diagonal: the pair, selected regression fits, r · drag in a cell to select (box or lasso), across a histogram for a range" />
              {/* a fit per season: the lines' colours, one entry per season drawn */}
              {matrixGrouping === 'season' && methods.length > 0 && <Legend items={seasonItems} />}
            </>
          ) : (
            <ColorLegend scale={color} scheme={colours.scheme} label="Pearson r" width={180} ticks={5} format={(v) => (v > 0 ? `+${v}` : String(v))} note="Repeated fields omitted: HIPS BC is Fabs ÷ MAC; ChemSpec EC/OC repeat the FTIR products" />
          )}
        </div>
        <ExcludedNote />
        {tip.node}
      </div>
    </ChartFrame>
  )
}

/**
 * A field name in at most `max` lines of `room` px (wrapCategory's 6 px a character, at the matrix's 10.5 px
 * text): word breaks first, then an ellipsis for what still does not fit, so no name runs into its neighbour.
 */
export function wrapName(name: string, room: number, max = 3): string[] {
  const chars = Math.max(2, Math.floor(room / 6))
  const lines = wrapCategory(name, room)
  const out = lines.slice(0, max)
  if (lines.length > max) out[max - 1] = `${out[max - 1]}…`
  return out.map((l) => (l.length > chars ? `${l.slice(0, chars - 1)}…` : l))
}
const LINE = 13
// Keep r in a separate row under each scatter cell. All layers use the same vertical stride.
const CORRELATION_HEIGHT = 17
const matrixRowStep = (side: number, gap: number) => side + CORRELATION_HEIGHT + gap

/**
 * One cell of the scatter matrix, large: the shared Crossplot with the gallery's selected fits, their statistics
 * and the gallery's fit grouping (its control here is the matrix's: the same setting), each axis on its own range.
 * Hover links the filter as everywhere; a click opens its record in the sample drawer, over this dialog.
 */
function PairFocus({ pair: [fx, fy], rows, meta, site, onClose }: {
  pair: [string, string]; rows: FilterRow[]; meta: MetaFile; site: string; onClose: () => void
}) {
  const hl = useHighlightActions()
  const points = useMemo<CrossPoint[]>(() => rows
    .filter((r) => typeof r[fx] === 'number' && typeof r[fy] === 'number' && Number.isFinite(r[fx] as number) && Number.isFinite(r[fy] as number))
    .map((r) => ({ x: r[fx] as number, y: r[fy] as number, color: r.color as string, id: r.id,
      site: r.site, season: r.season ? String(r.season) : undefined, seasonColor: meta.seasons.find((se) => se.name === r.season)?.color,
      open: () => hl.openSample(r.id),
      tip: [r.id, `${r.site} · ${r.date}`, `${chemText(fx)}: ${fmt(r[fx] as number)}`, `${chemText(fy)}: ${fmt(r[fy] as number)}`] })), [rows, fx, fy, meta.seasons]) // eslint-disable-line react-hooks/exhaustive-deps
  const unit = (f: string) => meta.field_units?.[f] ? ` (${prettyUnit(meta.field_units[f])})` : ''
  // a record opened from a point opens its drawer over this dialog: not modal, and the drawer's own Esc closes it first
  return (
    <Dialog onClose={onClose} backdropClassName="export-backdrop pair-backdrop" className="export-dialog pair-focus" label={`${chemText(fy)} vs ${chemText(fx)}`}
      modal={false} escapeGuard={`.drawer, ${NESTED_POPOVERS}`}>
        <header>
          <div><strong>{chemText(fy)} vs {chemText(fx)}</strong><span className="export-title">{site} · {points.length} filters</span></div>
          <button type="button" className="btn quiet x-btn" onClick={onClose} aria-label="Close" title="Close (Esc)"><XIcon /></button>
        </header>
        {/* the title is the dialog's; the fit grouping control is Crossplot's own, on the gallery-wide setting */}
        <Crossplot points={points} title="" xLabel={`${fx}${unit(fx)}`} yLabel={`${fy}${unit(fy)}`}
          maxSide={Math.max(320, Math.min(640, window.innerHeight - 300))} sameScale={false} />
    </Dialog>
  )
}

/** a value's place in a panel, clamped to it: the axes run 1–99 %, so a spike sits on the edge */
const inPanel = (v: number, cellS: number) => Math.max(0, Math.min(cellS, v))

/** every off-diagonal panel's dots, in the matrix's pixels. They follow neither the hover nor the selection */
function matrixDots(rows: FilterRow[], fields: string[], scales: d3.ScaleLinear<number, number>[], cellS: number, pad: number, left: number, dim: (site: string) => number): DotCloud {
  const cloud = new DotCloud()
  const { r, opacity, dot, stroke, strokeWidth } = focusStyle('', null, { r: 2, level: 'dense' })
  const style = rows.map((row) => {
    const k = dim(row.site)
    return cloud.style({ r, fill: row.color as string, fillOpacity: opacity * k, stroke, strokeWidth, level: k === 1 ? dot : undefined })
  })
  // each filter's place on each field's axis, once: the row a panel reads up is the column another reads across
  const at = fields.map((f, i) => rows.map((row) => { const v = num(row, f); return v === null ? null : inPanel(scales[i](v), cellS) }))
  fields.forEach((_, i) => fields.forEach((_, j) => {
    if (i === j) return
    const ox = left + j * (cellS + pad), oy = i * matrixRowStep(cellS, pad)
    for (let k = 0; k < rows.length; k++) {
      const x = at[j][k], y = at[i][k]
      if (x !== null && y !== null) cloud.add(ox + x, oy + cellS - y, style[k])
    }
  }))
  return cloud
}

/** a field's value on a row, or null */
const num = (r: FilterRow, f: string): number | null => { const v = r[f]; return typeof v === 'number' && Number.isFinite(v) ? v : null }

/** the matrix's brushed selection: a box or a lasso in the cell of fy against fx, or a range of fx on its histogram (fy null) */
interface Brushed { fx: string; fy: string | null; region: Region }
type SelectTool = 'box' | 'lasso'
type OnRegion = (fx: string, fy: string | null, shape: PixelShape | null) => void

/**
 * Pairwise scatter matrix for a few species, histograms on the diagonal, with marimo/wigglystuff PairPlot's selection:
 * a box or a lasso dragged in any cell, or a range dragged across a histogram, picks the filters inside it, exactly on
 * their values (lib/brushRegion), and becomes the page's brush (lib/highlight `selected`): every chart on the page dims
 * to it. Here the selection is drawn in its own <svg> between the dots and the hover: the rest of each cell under a
 * veil (and the dots greyed), the selected filters again in their site colours, and on the diagonal the selected share
 * of each bar, stacked by site. A selection made on another chart shows the same way.
 */
function ScatterMatrix({ rows, fields, width, tip, hl, units, dim, dimKey, meta, grouping, tool }: {
  meta: MetaFile
  rows: FilterRow[]
  fields: string[]
  width: number
  tip: ReturnType<typeof useTooltip>
  hl: ReturnType<typeof useHighlightActions>
  units: Record<string, string>
  dim: (site: string) => number
  /** changes when the legend's dimming does (dim itself is a new function every render) */
  dimKey: string
  /** the grouping drawn (one site in view: per site is the pooled fit) */
  grouping: FitGrouping
  /** the selection tool in the off-diagonal cells */
  tool: SelectTool
}) {
  const n = fields.length
  const pad = 6
  // the row labels sit in the left gutter, as wide as the longest name up to ROW_ROOM; longer names wrap
  const ROW_ROOM = 132
  const rowRoom = labelGutter(fields.map((f) => chemText(f)), { size: 10.5, min: 48, max: ROW_ROOM })
  const labelW = rowRoom + 12
  // as wide as the panel allows, and no taller than a fitted height (a Dashboard tile, the single-chart view);
  // the column labels under the matrix take up to three lines
  const fit = useFitHeight()
  const byWidth = Math.floor((width - labelW - 20 - pad * (n - 1)) / n)
  const cellS = Math.max(70, fit === null ? byWidth : Math.min(byWidth, Math.floor((fit - (10 + 3 * LINE) - n * CORRELATION_HEIGHT - pad * (n - 1)) / n)))
  const colLines = fields.map((f) => wrapName(chemText(f), cellS - 4))
  const rowLines = fields.map((f) => wrapName(chemText(f), rowRoom))
  const bottomH = 10 + Math.max(1, ...colLines.map((l) => l.length)) * LINE
  const scales = useMemo(
    () =>
      fields.map((f) => {
        const vals = rows.map((r) => r[f]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v)).sort(d3.ascending)
        // 1–99 % so a single spike does not push the cloud into a corner
        const [lo, hi] = robustDomain(vals, 0.01, 0.99, { include: [0] }).domain
        return d3.scaleLinear().domain([lo, hi === lo ? lo + 1 : hi]).range([0, cellS]).nice()
      }),
    [rows, fields, cellS]
  )
  // each diagonal panel's values and histogram, once per data and scale (not on every re-render: a pin, a brush);
  // the title (up to two lines) and its unit line sit over the bars, which start `top` px down
  const diag = useMemo(() => fields.map((f, i) => {
    const vals = rows.map((r) => r[f]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    const bins = d3.bin().domain(scales[i].domain() as [number, number]).thresholds(18)(vals)
    const title = wrapName(chemText(f), cellS - 8, 2)
    return { n: vals.length, bins, ymax: d3.max(bins, (b) => b.length) ?? 1, title, top: title.length * 11 + 16 }
  }), [rows, fields, scales, cellS])
  const W = labelW + n * cellS + (n - 1) * pad + 10
  const H = n * matrixRowStep(cellS, pad) - pad + bottomH
  const unitOf = (f: string) => prettyUnit(units[f])
  // four layers: the panels in an <svg>, every dot in one DotLayer over it, the selection in an <svg> over that, and
  // everything a hover changes (the dimming, each panel's focused dot, the pointer layers, the brush) in a last <svg>
  // with the fits and r, the last two on compositing layers of their own (will-change). So a hover repaints no dots and
  // a selection only the selected ones. The dots are a canvas past DENSE_DOTS: twelve fields at the four focus sites
  // are 113k of them, which as circles took seconds to lay out. The export composes the layers, the canvas as circles;
  // the hover's marks and the brush outline are data-export="skip".
  const [overlay, setOverlay] = useState<SVGGElement | null>(null)

  // the brushed shape, in data units; the selection itself is the page's (hl.selected)
  const [brushed, setBrushed] = useState<Brushed | null>(null)
  const selected = hl.selected
  // the selection this matrix set last: when another chart brushes (or the brush is cleared), the shape goes
  const mine = useRef<Set<string> | null>(null)
  useEffect(() => { if (selected !== mine.current) { mine.current = null; setBrushed(null) } }, [selected])
  // the brush's callbacks stay the same function, so a selection does not redraw every cell's dots
  const latest = useRef({ rows, fields, scales, cellS, setSelected: hl.setSelected })
  latest.current = { rows, fields, scales, cellS, setSelected: hl.setSelected }
  const select = useCallback<OnRegion>((fx, fy, shape) => {
    const { rows, fields, scales, cellS, setSelected } = latest.current
    const j = fields.indexOf(fx), i = fy === null ? j : fields.indexOf(fy)
    if (j < 0 || i < 0) return
    const sx = scales[j], sy = scales[i]
    const region = shape && regionFromPixels(shape, (px) => sx.invert(px), (py) => sy.invert(cellS - py))
    if (!region) { mine.current = null; setBrushed(null); setSelected(null); return }
    // exactly on the values, each clamped to its axis as its dot is drawn (the axes run 1–99 %, a spike sits on the edge)
    const dx = sx.domain(), dy = sy.domain()
    const hits = itemsInRegion(rows, region, (r) => { const v = num(r, fx); return v === null ? null : clampTo(v, dx) },
      fy === null ? undefined : (r) => { const v = num(r, fy); return v === null ? null : clampTo(v, dy) })
    const ids = hits.length ? new Set(hits.map((r) => r.id)) : null
    mine.current = ids
    setBrushed({ fx, fy, region })
    setSelected(ids)
  }, [])
  // a click on empty space in any cell clears the selection (also one made on another chart)
  const clear = useCallback(() => { mine.current = null; setBrushed(null); latest.current.setSelected(null) }, [])
  // the brushed shape back in its cell's pixels, after a redraw (a narrower panel, new scales)
  const shape = useMemo(() => {
    if (!brushed) return null
    const j = fields.indexOf(brushed.fx), i = brushed.fy === null ? j : fields.indexOf(brushed.fy)
    if (j < 0 || i < 0) return null
    const sx = scales[j], sy = scales[i]
    return { i, j, px: pixelsFromRegion(brushed.region, sx, (v) => cellS - sy(v)) }
  }, [brushed, fields, scales, cellS])
  const shapeAt = (i: number, j: number) => (shape && shape.i === i && shape.j === j ? shape.px : null)
  const dots = useMemo(() => matrixDots(rows, fields, scales, cellS, pad, labelW, dim), [rows, fields, scales, cellS, labelW, dimKey]) // eslint-disable-line react-hooks/exhaustive-deps
  // the right-click menu's undo offers this chart's sites (lib/filterEdits panelSites)
  const dotSites = useMemo(() => [...new Set(rows.map((r) => siteOf(r.id)))].join(' '), [rows])
  // with a selection the dots are greyed (one style on their layers, nothing inside them changes)
  const greyed = selected ? { filter: 'grayscale(1)' } : undefined

  return (
    <div style={{ position: 'relative', width: W, height: H, marginLeft: 'auto', marginRight: 'auto' }}>
    <svg width={W} height={H} className="animated" style={greyed}>
      <g transform={`translate(${labelW},0)`}>
        {fields.map((fy, i) =>
          fields.map((fx, j) => {
            const ox = j * (cellS + pad)
            const oy = i * matrixRowStep(cellS, pad)
            const sx = scales[j]
            const sy = scales[i]
            if (i === j) {
              const { bins, ymax, n: count, title, top } = diag[i]
              return (
                <g key={`${i}-${j}`} transform={`translate(${ox},${oy})`}>
                  <rect width={cellS} height={cellS} fill={INK.zebra} stroke={INK.grid} />
                  {bins.map((b, k) => (
                    <rect key={k} x={sx(b.x0 ?? 0)} y={cellS - (b.length / ymax) * (cellS - top)} width={Math.max(0, sx(b.x1 ?? 0) - sx(b.x0 ?? 0) - 0.5)} height={(b.length / ymax) * (cellS - top)} fill={INK.muted} fillOpacity={0.5} />
                  ))}
                  <text textAnchor="middle" fontSize={10.5} fontWeight={600} fill={INK.text} fontFamily={FONT.family}>
                    {title.map((l, k) => <tspan key={k} x={cellS / 2} y={11 + k * 11}>{l}</tspan>)}<title>{fx}</title>
                  </text>
                  <text x={cellS / 2} y={title.length * 11 + 11} textAnchor="middle" fontSize={9} fill={INK.muted} fontFamily={FONT.family}>{unitOf(fx)} · n = {count}</text>
                </g>
              )
            }
            return <g key={`${i}-${j}`} transform={`translate(${ox},${oy})`}>
              <SplomCell rows={rows} fx={fx} fy={fy} sx={sx} sy={sy} cellS={cellS} ox={ox} oy={oy} overlay={overlay} grouping={grouping} meta={meta}
                dimKey={dimKey} dim={dim} tip={tip} setHover={hl.setHover} open={hl.openSample} tool={tool} region={shapeAt(i, j)} onRegion={select} onClear={clear} />
            </g>
          })
        )}
        {/* every name wrapped to its room (wrapName): the rows to the gutter, the columns to their cell */}
        {fields.map((f, i) => (
          <text key={`l${i}`} textAnchor="end" fontSize={10.5} fill={INK.text} fontFamily={FONT.family}>
            {rowLines[i].map((l, k) => <tspan key={k} x={-8} y={i * matrixRowStep(cellS, pad) + cellS / 2 + (k - (rowLines[i].length - 1) / 2) * LINE} dy="0.32em">{l}</tspan>)}<title>{f}</title>
          </text>
        ))}
        {fields.map((f, j) => (
          <text key={`b${j}`} textAnchor="middle" fontSize={10.5} fill={INK.text} fontFamily={FONT.family}>
            {colLines[j].map((l, k) => <tspan key={k} x={j * (cellS + pad) + cellS / 2} y={H - bottomH + 16 + k * LINE}>{l}</tspan>)}<title>{f}</title>
          </text>
        ))}
      </g>
    </svg>
    <DotLayer cloud={dots} width={W} height={H} style={greyed} data-fid-sites={dotSites} />
    <svg width={W} height={H} className="splom-selection" style={{ position: 'absolute', left: 0, top: 0, pointerEvents: 'none', willChange: 'transform' }}>
      <g transform={`translate(${labelW},0)`}>
        <SelectionLayer rows={rows} fields={fields} scales={scales} cellS={cellS} pad={pad} diag={diag} selected={selected} meta={meta} dim={dim} dimKey={dimKey} />
      </g>
    </svg>
    <svg width={W} height={H} style={{ position: 'absolute', left: 0, top: 0, pointerEvents: 'none', willChange: 'transform' }}>
      {/* a drag across a histogram selects a range of its species; a click on it clears */}
      <g transform={`translate(${labelW},0)`} pointerEvents="visiblePainted">
        {fields.map((f, i) => <DiagBrush key={f} f={f} cellS={cellS} ox={i * (cellS + pad)} oy={i * matrixRowStep(cellS, pad)} shape={shapeAt(i, i)} onRegion={select} onClear={clear} />)}
      </g>
      <g ref={setOverlay} transform={`translate(${labelW},0)`} pointerEvents="visiblePainted" />
    </svg>
    </div>
  )
}

/** the pointer layer over one histogram on the diagonal: a drag selects a range of its species (a drawn range moves) */
function DiagBrush({ f, cellS, ox, oy, shape, onRegion, onClear }: {
  f: string; cellS: number; ox: number; oy: number; shape: PixelShape | null; onRegion: OnRegion; onClear: () => void
}) {
  const brush = useRegionBrush({ tool: 'range', width: cellS, height: cellS, shape, onEnd: (s) => onRegion(f, null, s) })
  return <g transform={`translate(${ox},${oy})`} className="splom-diag-brush">
    {brush.layer}
    <rect width={cellS} height={cellS} fill="transparent" style={{ cursor: 'ew-resize' }} onPointerDown={brush.onPointerDown} onClick={onClear} />
  </g>
}

/**
 * The selection over the matrix: in each cell a veil over the (greyed) dots and the selected filters again, in their
 * own colours; on the diagonal the selected share of each histogram bar, stacked by site (PairPlot's histograms).
 * Redrawn only when the selection, the rows or the scales change: never on a hover.
 */
const SelectionLayer = memo(function SelectionLayer({ rows, fields, scales, cellS, pad, diag, selected, meta, dim }: {
  rows: FilterRow[]; fields: string[]; scales: d3.ScaleLinear<number, number>[]; cellS: number; pad: number
  diag: { bins: d3.Bin<number, number>[]; ymax: number; top: number }[]
  selected: Set<string> | null; meta: MetaFile; dim: (site: string) => number
  /** changes when the legend's dimming does */
  dimKey: string
}) {
  const picked = useMemo(() => (selected ? rows.filter((r) => selected.has(r.id)) : []), [rows, selected])
  if (!selected) return null
  const siteRank = new Map(meta.sites.map((s, k) => [s.name, k]))
  const at = (v: number) => Math.max(0, Math.min(cellS, v))
  return <>{fields.map((fy, i) => fields.map((fx, j) => {
    const ox = j * (cellS + pad), oy = i * matrixRowStep(cellS, pad)
    const sx = scales[j], sy = scales[i]
    if (i === j) {
      const { bins, ymax, top } = diag[i]
      if (!bins.length) return null
      const x0s = bins.map((b) => b.x0 ?? 0)
      const lo = x0s[0], hi = bins[bins.length - 1].x1 ?? lo
      // per bar, the selected filters by site and colour
      const counts = bins.map(() => new Map<string, { site: string; color: string; n: number }>())
      for (const r of picked) {
        const v = num(r, fx)
        if (v === null || v < lo || v > hi) continue
        const k = Math.min(bins.length - 1, Math.max(0, d3.bisectRight(x0s, v) - 1))
        const key = `${r.site}|${r.color}`
        const c = counts[k].get(key)
        if (c) c.n++
        else counts[k].set(key, { site: r.site, color: (r.color as string | undefined) ?? siteColor(meta, r.site), n: 1 })
      }
      const h = (c: number) => (c / ymax) * (cellS - top)
      return <g key={`${i}-${j}`} transform={`translate(${ox},${oy})`}>
        {bins.flatMap((b, k) => {
          let y = cellS
          const w = Math.max(0, sx(b.x1 ?? 0) - sx(b.x0 ?? 0) - 0.5)
          return [...counts[k].entries()].sort(([, a], [, z]) => (siteRank.get(a.site) ?? 99) - (siteRank.get(z.site) ?? 99))
            .map(([key, c]) => { y -= h(c.n); return <rect key={`${k}-${key}`} x={sx(b.x0 ?? 0)} y={y} width={w} height={h(c.n)} fill={c.color} fillOpacity={0.85 * dim(c.site)} /> })
        })}
      </g>
    }
    return <g key={`${i}-${j}`} transform={`translate(${ox},${oy})`}>
      <rect width={cellS} height={cellS} fill={INK.panel} fillOpacity={0.72} />
      <g stroke={INK.fit} strokeWidth={0.8}>
        {picked.map((r) => {
          const x = num(r, fx), y = num(r, fy)
          if (x === null || y === null) return null
          const f = focusStyle(r.id, null, { r: 2, level: 'dense' }, selected)
          return <circle key={r.id} cx={at(sx(x))} cy={at(cellS - sy(y))} r={f.r} fill={r.color as string} fillOpacity={f.opacity * dim(r.site)} />
        })}
      </g>
    </g>
  }))}</>
}, (a, b) => a.rows === b.rows && a.fields === b.fields && a.scales === b.scales && a.cellS === b.cellS && a.pad === b.pad
  && a.diag === b.diag && a.selected === b.selected && a.meta === b.meta && a.dimKey === b.dimKey)

/**
 * One off-diagonal panel of the scatter matrix. Its dots are drawn with every other panel's (matrixDots) and do not
 * follow the hover or the selection: a hover in this card (this panel, another, another chart) dims them under a veil
 * and draws the focused filter again on top (lib/highlight FocusLayer), and one hit layer finds the dot under the
 * pointer (components/HitLayer). Those, a veil that does the dimming, the fits and the brush are portalled into the
 * matrix's overlay <svg>, so a hover never touches the layer that holds the dots; the selection is drawn by
 * SelectionLayer in the <svg> between them. Hovering a dot lights the same filter up in every panel and chart; clicking
 * pins it and opens its record; dragging draws a box or a lasso (components/RegionBrush on the same pointer layer).
 * The fits are cached per panel.
 */
const SplomCell = memo(function SplomCell({ rows, fx, fy, sx, sy, cellS, ox, oy, overlay, grouping, meta, dim, tip, setHover, open, tool, region, onRegion, onClear }: {
  rows: FilterRow[]; fx: string; fy: string
  sx: d3.ScaleLinear<number, number>; sy: d3.ScaleLinear<number, number>; cellS: number
  /** the panel's place in the matrix, and the overlay <svg>'s group its hover marks and pointer layer go into */
  ox: number; oy: number; overlay: SVGGElement | null
  grouping: FitGrouping; meta: MetaFile
  dimKey: string; dim: (site: string) => number
  tip: ReturnType<typeof useTooltip>; setHover: (id: string | null) => void; open: (id: string) => void
  /** the selection tool; this cell's brushed shape (null when the brush is in another cell, or there is none) */
  tool: SelectTool; region: PixelShape | null
  /** a finished drag (the matrix selects on the values), and a click on empty plot (clears the selection) */
  onRegion: OnRegion; onClear: () => void
}) {
  const edits = useFilterEdits()
  const brush = useRegionBrush({ tool, width: cellS, height: cellS, shape: region, onEnd: (s) => onRegion(fx, fy, s) })
  const pts = useMemo(() => rows
    .map((r) => ({ row: r, x: r[fx], y: r[fy] }))
    .filter((p): p is { row: FilterRow; x: number; y: number } => typeof p.x === 'number' && typeof p.y === 'number' && Number.isFinite(p.x) && Number.isFinite(p.y)), [rows, fx, fy])
  // Deming (λ=1) rather than y-on-x least squares: both species are measured with error
  const { st, fitGroups } = useMemo(() => ({
    st: regression(pts.map((p) => p.x), pts.map((p) => p.y), fitUncertainty(pts.map(p => p.row), fx, fy, meta)),
    fitGroups: grouping === 'pooled' ? [] : groupedRegressions(pts, grouping, { x: p => p.x, y: p => p.y, site: p => p.row.site, season: p => p.row.season, seasonColor: p => seasonColor(meta, p.row.season),
      color: p => siteColor(meta, p.row.site),
      options: members => fitUncertainty(members.map(p => p.row), fx, fy, meta) }),
  }), [pts, grouping, fx, fy, meta])
  // each dot's place in the panel, clamped to it (the axes run 1–99 %, so a spike sits on the edge)
  const xy = useMemo(() => pts.map((p) => [inPanel(sx(p.x), cellS), cellS - inPanel(sy(p.y), cellS)] as const), [pts, sx, sy, cellS])
  const keys = useMemo(() => new Set(pts.map((p) => p.row.id)), [pts])
  // the overlay: a veil that dims the dots while a filter is focused, the fits and r over it, the brushed shape, then
  // the focused dot and the pointer layer. The veil is the panel at 65 %, the same as the dots at 35 %, without
  // touching the dots
  const veilRef = useRef<SVGGElement>(null)
  return <g className="splom-cell">
    <rect width={cellS} height={cellS} fill={INK.panel} stroke={INK.grid} />
    {overlay && createPortal(<g transform={`translate(${ox},${oy})`} data-menu-action={`Open ${chemText(fy)} vs ${chemText(fx)} as a crossplot`} data-menu-detail={`${fx}|${fy}`}>
    <g ref={veilRef} className="splom-veil" data-export="skip" pointerEvents="none"><rect width={cellS} height={cellS} fill={INK.panel} fillOpacity={0.65} /></g>
    <PairFits xUnit={meta.field_units?.[fx]} yUnit={meta.field_units?.[fy]}>
      {grouping !== 'pooled' ? <RegressionGroupLines groups={fitGroups} x={sx} y={v => cellS - sy(v)} width={cellS} height={cellS} />
        : <RegressionLines stats={st} x={sx} y={v => cellS - sy(v)} domain={sx.domain() as number[]} width={cellS} height={cellS} />}
    </PairFits>
    {st && <text className="splom-summary" x={cellS / 2} y={cellS + 12} textAnchor="middle" fontSize={10} fill={INK.text} fontFamily={FONT.mono} pointerEvents="none">r={fmt(st.r, 2)}</text>}
    {brush.layer}
    <g data-export="skip">
    <FocusLayer keys={keys} items={pts} idOf={(p) => p.row.id} groupRef={veilRef} focusClass="on" render={(p, pinned) => {
      const f = focusStyle(p.row.id, p.row.id, { r: 2, level: 'dense' })
      const cx = Math.max(0, Math.min(cellS, sx(p.x))), cy = Math.max(0, Math.min(cellS, cellS - sy(p.y)))
      return <>
        <circle cx={cx} cy={cy} r={f.r} fill={p.row.color as string} fillOpacity={f.opacity * dim(p.row.site)} stroke={f.stroke} strokeWidth={f.strokeWidth} pointerEvents="none" />
        {pinned && <PinRing cx={cx} cy={cy} r={f.r} />}
      </>
    }} />
    <HitLayer items={pts} xy={xy} width={cellS} height={cellS} hit={10}
      onHover={(e, p) => { setHover(p.row.id); tip.show(e, [p.row.id, `${p.row.site} · ${p.row.date}`, `${chemText(fx)}: ${fmt(p.x)}`, `${chemText(fy)}: ${fmt(p.y)}`, 'click to pin it on every chart · drag to select']) }}
      onLeave={() => { setHover(null); tip.hide() }}
      onPick={(p) => open(p.row.id)}
      onMenu={(e, p) => edits.openMenu(e, { ids: [p.row.id], title: p.row.id })}
      onPointerDown={(e) => { tip.hide(); brush.onPointerDown(e) }} onEmpty={onClear} />
    </g>
    </g>, overlay)}
  </g>
}, (a, b) => a.rows === b.rows && a.fx === b.fx && a.fy === b.fy && a.sx === b.sx && a.sy === b.sy && a.cellS === b.cellS
  && a.ox === b.ox && a.oy === b.oy && a.overlay === b.overlay
  && a.grouping === b.grouping && a.meta === b.meta && a.dimKey === b.dimKey
  && a.tool === b.tool && a.region === b.region && a.onRegion === b.onRegion && a.onClear === b.onClear)
