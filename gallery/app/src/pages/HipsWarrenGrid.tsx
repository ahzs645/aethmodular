import { useCallback, useMemo } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty, Note } from '@/components/ChartFrame'
import { Segmented, Toggle } from '@/components/Controls'
import { HeatMatrix, type MatrixItem, type MatrixLayout } from '@/components/HeatMatrix'
import { useColourScheme } from '@/lib/colourSchemes'
import { fmt } from '@/lib/format'
import { curveVariance, IMPROVE_HOLES, patternVariance, WHITE_ALPHA } from '@/lib/hipsPattern'
import {
  axisPosition, bendAlpha, bendCeiling, bendGap, bestAlpha, bestCeiling, fabsGap, GAP_METRICS, gapTable, GRID_ALPHAS, GRID_CEILINGS, MAX_PAST, nearestCell,
  screenFactors, usable, type Best, type GapMetric,
} from '@/lib/hipsModelGrid'
import { CENTRAL_CEILING } from '@/lib/hipsLinearise'
import { SitePicker } from '@/lib/siteFocus'
import { INK } from '@/lib/theme'
import { useSearchParam } from '@/lib/url'
import type { Ceil, Linearise } from '@/pages/HipsLinearisePage'
import { Readouts } from '@/pages/hipsLineariseParts'
import { C, siteOption, type Drain, type Models, type SiteSet } from '@/pages/HipsWarrenParts'

/**
 * The α × τ∞ picker on "Warren White's model and ours": a grid of White's screen amplitude α (rows, on IMPROVE's screen)
 * against our ceiling τ∞ (columns), each cell coloured by how far apart the two corrections are (lib/hipsModelGrid),
 * worked out in the browser for the page's site. Hover reads a cell; a click puts that α (as the page's own screen,
 * `wp.model=custom`, `wp.a`, `wp.h`) and that τ∞ (the page's own ceiling, `hl.ceil=custom`, `hl.ceilv`) on every chart;
 * a row's label picks its α with the best-matching τ∞, a column's its τ∞ with the best-matching α. The line is that best
 * τ∞ for each α; the ring is what the page draws now. Keyboard: Tab onto the grid, arrows, Enter.
 */
const FABS_TOP = 0.5
const ALPHA_ITEMS: MatrixItem[] = GRID_ALPHAS.map((a) => ({ key: String(a), label: String(a), title: `α ${a}`, weight: a === WHITE_ALPHA ? 650 : undefined }))
const CEIL_ITEMS: MatrixItem[] = GRID_CEILINGS.map((c) => ({ key: c.toFixed(1), label: c.toFixed(1), short: Number.isInteger(c) ? String(c) : '', title: `τ∞ ${c.toFixed(1)}` }))
const pctOf = (v: number, d = 1) => `${fmt(100 * v, d)} %`

/** the α the page draws now, on IMPROVE's screen or the reader's own; null for a correction with no screen */
function pageAlpha(models: Models, drain: Drain | null): { alpha: number; h: number } | null {
  if (models.key === 'custom') return { alpha: models.alpha, h: models.h }
  if (models.key === 'alpha10') return { alpha: WHITE_ALPHA, h: IMPROVE_HOLES }
  if (models.key === 'drain' && drain) return { alpha: drain.alpha.value, h: IMPROVE_HOLES }
  return null
}

export function ModelGrid({ models, ceil, site, drain }: { data: Linearise; models: Models; ceil: Ceil; site: SiteSet; drain: Drain | null }) {
  const [metric, setMetric] = useSearchParam<GapMetric>('wp.grid', 'fabs', GAP_METRICS)
  // The grid is ~900 px tall: it opens on request, while the readouts and the note (the finding) always show.
  const [shown, setShown] = useSearchParam<'0' | '1'>('wp.grid.open', '0', ['0', '1'])
  const open = shown === '1'
  const seq = useColourScheme('wp-grid', 'sequential')
  const div = useColourScheme('wp-grid-bend', 'diverging')
  const taus = useMemo(() => site.filters.map((f) => f.tau), [site.filters])
  const table = useMemo(() => gapTable(taus), [taus])
  // the best-matching ceiling for each α: the line through the grid
  const ridge = useMemo<(Best | null)[]>(() => (metric === 'fabs'
    ? table.white.map((w) => bestCeiling(taus, w))
    : GRID_ALPHAS.map((a) => { const c = bendCeiling(a); return c >= GRID_CEILINGS[0] && c <= GRID_CEILINGS[GRID_CEILINGS.length - 1] ? { value: c, gap: 0, edge: false } : null })), [metric, table, taus])

  const color = useMemo(() => (metric === 'fabs'
    ? d3.scaleSequential(d3.interpolateRgbBasis(seq.stops)).domain([0, FABS_TOP]).clamp(true)
    : d3.scaleSequential(d3.interpolateRgbBasis(div.stops)).domain([-1, 1]).clamp(true)), [metric, seq.stops, div.stops])
  const cell = useCallback((i: number, j: number) => {
    if (metric === 'bend') return bendGap(GRID_ALPHAS[i], GRID_CEILINGS[j])
    const g = table.cells[i][j]
    return usable(g) ? g.rms : null
  }, [metric, table])

  // what the page draws now
  const now = pageAlpha(models, drain)
  const tau = ceil.ceiling
  const here = now ? nearestCell(now.alpha, tau) : null
  const nowGap = useMemo(() => (now ? fabsGap(taus, screenFactors(taus, now.alpha, now.h), tau) : null), [taus, now?.alpha, now?.h, tau]) // eslint-disable-line react-hooks/exhaustive-deps
  const bestForTau = useMemo(() => (metric === 'fabs' ? bestAlpha(taus, tau) : (() => { const a = bendAlpha(tau); return a == null ? null : { value: a, gap: 0, edge: false } })()), [metric, taus, tau])
  const bestForAlpha = useMemo(() => {
    if (!now) return null
    if (metric === 'bend') { const c = bendCeiling(now.alpha, now.h); return Number.isFinite(c) ? { value: c, gap: 0, edge: false } : null }
    return bestCeiling(taus, screenFactors(taus, now.alpha, now.h))
  }, [metric, taus, now?.alpha, now?.h]) // eslint-disable-line react-hooks/exhaustive-deps

  const tenBest = useMemo(() => bestCeiling(taus, table.white[GRID_ALPHAS.indexOf(WHITE_ALPHA)]), [taus, table])
  const centralBest = useMemo(() => bestAlpha(taus, CENTRAL_CEILING), [taus])

  /** put a screen on IMPROVE's holes and a ceiling on the page */
  const pick = (alpha: number, ceiling: number) => { models.setScreen(IMPROVE_HOLES, alpha); ceil.applyCustom(ceiling) }
  const onCell = (i: number, j: number) => pick(GRID_ALPHAS[i], GRID_CEILINGS[j])
  const onRow = (i: number) => { const r = ridge[i]; pick(GRID_ALPHAS[i], r ? +r.value.toFixed(2) : tau) }
  const onCol = (j: number) => {
    const c = GRID_CEILINGS[j]
    const b = metric === 'fabs' ? bestAlpha(taus, c) : (() => { const a = bendAlpha(c); return a == null ? null : { value: a } })()
    pick(b ? +b.value.toFixed(2) : now?.alpha ?? WHITE_ALPHA, c)
  }

  const tip = (i: number, j: number) => {
    const a = GRID_ALPHAS[i], c = GRID_CEILINGS[j], g = table.cells[i][j]
    const lines = [`White α ${a} · our τ∞ ${c.toFixed(1)}`]
    if (usable(g)) lines.push(`Corrected values differ by ${pctOf(g.rms)} (RMS over ${g.n} filters)`, `Median filter: ours × ${fmt(g.ratio, 2)} White's`)
    else lines.push(`${g.past} of ${g.n + g.past} filters are at or past τ∞ ${c.toFixed(1)}: our curve has no answer for them`)
    lines.push(`Early bend: variance ${fmt(patternVariance(a), 2)} (White) against ${fmt(curveVariance(c), 2)} (ours)`)
    const r = ridge[i]
    if (r) lines.push(`Best match at α ${a}: τ∞ ${fmt(r.value, 2)}${r.edge ? ' or beyond' : ''}`)
    lines.push('Click to draw the page with this α and τ∞')
    return lines
  }

  const ceilPos = (v: number) => axisPosition(GRID_CEILINGS, v)
  const alphaPos = (v: number) => axisPosition(GRID_ALPHAS, v, true)
  const overlay = (L: MatrixLayout) => {
    const cx = (pos: number) => L.left + (pos + 0.5) * L.cellW, cy = (pos: number) => L.top + (pos + 0.5) * L.cellH
    const pts = ridge.map((r, i) => (r ? { x: cx(ceilPos(r.value)!.pos), y: cy(i), edge: r.edge } : null))
    const segs: { x: number; y: number }[][] = []
    let run: { x: number; y: number }[] = []
    pts.forEach((p) => { if (p && !p.edge) run.push(p); else { if (run.length) segs.push(run); run = [] } })
    if (run.length) segs.push(run)
    const path = (s: { x: number; y: number }[]) => s.map((p, k) => `${k ? 'L' : 'M'}${p.x},${p.y}`).join('')
    const ca = now ? alphaPos(now.alpha) : null, ct = ceilPos(tau)
    return <g pointerEvents="none">
      {segs.map((s, k) => <g key={k}>
        <path d={path(s)} fill="none" stroke={INK.panel} strokeWidth={5} strokeLinejoin="round" opacity={0.85} />
        <path d={path(s)} fill="none" stroke={INK.text} strokeWidth={2} strokeLinejoin="round" />
      </g>)}
      {pts.map((p, i) => p && <circle key={i} cx={p.x} cy={p.y} r={p.edge ? 3.2 : 2.6} fill={p.edge ? INK.panel : INK.text} stroke={p.edge ? INK.text : INK.panel} strokeWidth={p.edge ? 1.4 : 1} />)}
      {ca && ct && <g transform={`translate(${cx(ct.pos)},${cy(ca.pos)})`}>
        <circle r={9} fill="none" stroke={INK.panel} strokeWidth={5} opacity={0.9} />
        <circle r={9} fill="none" stroke={C.custom} strokeWidth={2.5} strokeDasharray={ca.inside && ct.inside ? undefined : '3 2'} />
        <circle r={2} fill={C.custom} />
      </g>}
    </g>
  }

  const metricLabel = metric === 'fabs' ? 'Gap between the corrected values (RMS, %)' : 'Early-bend gap: variance, White − ours'
  const empty = metric === 'fabs' && table.cells.every((row) => row.every((g) => !usable(g)))
  return (
    <ChartFrame id="wp-grid" title={`Which α matches which τ∞ — on ${site.name}'s filters, Warren's α ${WHITE_ALPHA} corrects most like our curve at τ∞ ${fmt(tenBest?.value, 2)}${open ? '; click a cell to draw the page with that pair' : ''}`}
      subtitle={metric === 'fabs'
        ? `Rows: White's screen amplitude α on IMPROVE's screen (holes ${IMPROVE_HOLES}). Columns: our ceiling τ∞. Colour: how far apart the two corrections put ${site.name}'s ${taus.length} filters, as the root mean square over the filters of ln(our factor ÷ White's factor), in %; white is the same correction. Empty cells: more than ${fmt(100 * MAX_PAST, 0)} % of the filters are at or past τ∞, where our curve has no answer. The line is the τ∞ that matches each α best (hollow dots: at the edge of the grid or beyond); the ring is what the page draws now. Click a cell to draw the page with that α and τ∞; a row's α or a column's τ∞ picks the best match along it.`
        : `Rows: White's α on IMPROVE's screen (holes ${IMPROVE_HOLES}). Columns: our ceiling τ∞. Colour: White's thickness variance minus ours (2/τ∞): the early bend, reported τ ≈ true − variance × true² ÷ 2, so zero (white) is where both start to bend alike, whatever the site. Blue: ours bends earlier. The line is τ∞ = 2 ÷ White's variance; no pattern on IMPROVE's screen bends as early as τ∞ under ${fmt((2 * IMPROVE_HOLES) / (1 - IMPROVE_HOLES), 2)}. Click a cell to draw the page with that α and τ∞.`}
      provenance={<>Computed in the browser from <code>lib/hipsPattern.ts</code> (White et al. 2025, Eq. 15) and <code>lib/hipsLinearise.ts</code> (τ = x / (1 + x/τ∞)), on the page site's filters; <code>lib/hipsModelGrid.ts</code>.</>}
      controls={<>
        <SitePicker as="select" {...site.pick.picker} optionLabel={siteOption(site.sites)} title="The gallery's page site (psite)" />
        <Segmented label="Colour" value={metric} options={GAP_METRICS} onChange={setMetric}
          optionLabel={(k) => (k === 'fabs' ? 'Corrected values' : 'Early bend')}
          title="Corrected values: how differently the two models correct this site's filters. Early bend: the difference in thickness variance, the same for every site." />
        <Toggle label="Show the grid" checked={open} onChange={(v) => setShown(v ? '1' : '0')} title="Show the α × τ∞ grid (tall); click a cell in it to draw the page with that pair" />
      </>}>
      {empty || taus.length < 5 ? <Empty>Too few filters with HIPS at this site.</Empty> : <>
        {open && <HeatMatrix rows={ALPHA_ITEMS} columns={CEIL_ITEMS} cell={cell} color={color} cellLabels="never" cellHeight={17} cellWidth={[16, 34]} gap={0.5}
          colLabels="fit" colLabelSize={10.5} rowLabelSize={10.5} rowHeader="White's α" colHeader="Our ceiling τ∞" hover="cross"
          tip={tip} onCell={onCell} onRow={onRow} onCol={onCol} keyboard focusCell={here} center
          ariaLabel={`White's α (${GRID_ALPHAS.length} rows) against our τ∞ (${GRID_CEILINGS.length} columns)`}
          legend={{ scheme: metric === 'fabs' ? seq.scheme : div.scheme, label: metricLabel, format: metric === 'fabs' ? (v) => `${fmt(100 * v, 0)}${v >= FABS_TOP ? '+' : ''}` : (v) => fmt(v, 1), width: 240 }}
          legendItems={[{ label: 'Best τ∞ for each α', color: INK.text, kind: 'line' }, { label: 'The page now', color: C.custom, kind: 'hollow' }]}>
          {overlay}
        </HeatMatrix>}
        <Readouts items={[
          { label: 'The page now', value: now ? `α ${fmt(now.alpha, 1)}, τ∞ ${fmt(tau, 2)}` : `τ∞ ${fmt(tau, 2)}`, color: C.custom,
            sub: now ? `${metric === 'fabs' ? `${pctOf(nowGap?.rms ?? NaN)} apart` : `variance gap ${fmt(bendGap(now.alpha, tau, now.h), 2)}`}${now.h !== IMPROVE_HOLES ? `, holes ${fmt(now.h, 2)}` : ''}` : 'no screen chosen: pick one here or in Page options' },
          { label: now ? `Best τ∞ for α ${fmt(now.alpha, 1)}` : 'Best τ∞', value: bestForAlpha ? `${fmt(bestForAlpha.value, 2)}${bestForAlpha.edge ? '+' : ''}` : '—',
            sub: bestForAlpha && metric === 'fabs' ? `${pctOf(bestForAlpha.gap)} apart` : metric === 'bend' ? '2 ÷ White’s variance' : '' },
          { label: `Best α for τ∞ ${fmt(tau, 2)}`, value: bestForTau ? `${fmt(bestForTau.value, 1)}${bestForTau.edge ? '+' : ''}` : 'none',
            sub: bestForTau && metric === 'fabs' ? `${pctOf(bestForTau.gap)} apart` : metric === 'bend' && !bestForTau ? 'no screen bends this early' : '' },
        ]} />
        <Note explain>Along the line the two models correct these filters nearly alike: a weaker screen pattern goes with a higher ceiling. On {site.name}'s filters
          Warren's published α {WHITE_ALPHA} matches τ∞ {fmt(tenBest?.value, 2)} best ({pctOf(tenBest?.gap ?? NaN)} apart), and the IMPROVE ceiling {fmt(CENTRAL_CEILING, 2)} matches
          α {fmt(centralBest?.value, 1)}. The early bend is a stricter test, the same at every site: below τ∞ {fmt((2 * IMPROVE_HOLES) / (1 - IMPROVE_HOLES), 2)} no amplitude
          on IMPROVE's screen starts to bend as early as our curve, which is the page's point that ours is the more extreme early on.</Note>
      </>}
    </ChartFrame>
  )
}
