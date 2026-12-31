import { useMemo, useRef, useState } from 'react'
import { useChartOptions } from '@/lib/chartOptions'
import { IdentityLine } from '@/components/RefLines'
import * as d3 from 'd3'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { Legend, useLegend } from '@/components/Legend'
import { AxisSwap, useAxisSwap, XAxis, YAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { fmt } from '@/lib/stats'
import { INK, MARGIN, FONT } from '@/lib/theme'
import { dotFill } from '@/lib/highlight'
import { PREPROCESSING, label } from '@/lib/labels'
import type { AnalogLab as AnalogLabData } from '@/lib/types'
import { cohortColor } from './common'
import { DotLayer } from '@ahzs645/graph-kit/react/DotLayer'
import { DotCloud } from '@ahzs645/graph-kit/dots'
import { AxisChoices } from '@/components/AxisChoices'
import { ChartAside } from '@/lib/singleView'
import { FixedSetNote } from '@/lib/markedRows'
import { useFrameHeight } from '@/lib/chartFit'

/**
 * The analog lab: does the committed spectral-analog ranking agree with
 * simpler similarity metrics? Left, a 2-D PCA of normalised spectra with the
 * pool subsample, the committed top-N highlighted and every Addis filter
 * starred — the picture of "is Addis inside the pool at all". Right, the
 * committed rank against an alternative metric's rank, with Spearman ρ; a
 * tight diagonal means the metrics would pick the same cohort.
 */
export function AnalogLab({ bySpace, cutoff }: { bySpace: Record<string, AnalogLabData>; cutoff: number }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const tip = useTooltip(wrapRef)
  const lg = useLegend()
  const pcaSwap = useAxisSwap('analog.pca')
  const rankSwap = useAxisSwap('analog.rank')
  const TOP = `committed top ${cutoff}`, REST = 'rest of pool', ADDIS = 'Addis filters (★)'
  const cls = (rank: number) => (rank < cutoff ? TOP : REST)

  const spaces = Object.keys(bySpace)
  const ranked = (sp: unknown) => { const l = bySpace[sp as string]; return l ? l.metrics.filter((x) => x !== 'committed' && l.ranks[x]) : [] }
  const allMetrics = [...new Set(spaces.flatMap(ranked))]
  // the options and when each applies (lib/chartOptions): each preprocessing ranked its own metrics
  const o = useChartOptions('analog-lab', [
    { key: 'space', label: 'Preprocessing', default: spaces[0] ?? 'raw', choices: spaces.map((sp) => ({ value: sp, label: label(PREPROCESSING, sp) })) },
    // the alternative metric is what the rank plot's y axis shows: picked from its title
    { key: 'metric', axis: 'y', label: 'Alternative metric', style: 'select', default: 'mahalanobis_pca',
      choices: allMetrics.map((x) => ({ value: x, label: spaces.map((sp) => bySpace[sp].labels?.[x]).find(Boolean) ?? x, when: (c: Record<string, unknown>) => ranked(c.space).includes(x) })) },
    { key: 'rho', when: (c) => !!bySpace[c.space as string] && ranked(c.space).length > 0, node: (c) => {
      const l = bySpace[c.space as string], mm = c.metric as string
      return <span className="control">ρ = {fmt(l.agreement[mm] ?? null, 3)} · {l.labels[mm] ?? mm}</span>
    } },
  ])
  const space = o.values.space as string
  const lab = bySpace[space]
  const m = ranked(space).includes(o.values.metric as string) ? o.values.metric as string : ''

  const cols = width > 760 ? 2 : 1
  const panelW = Math.floor((width - (cols - 1) * 12) / cols)
  // in a tile or the one-chart view the squares fit the height (side by side, or one above the other)
  const [fit, onFit] = useFrameHeight()
  const fitSide = fit === null ? null : (cols === 2 ? fit : fit / 2) - MARGIN.top - MARGIN.bottom
  const S = Math.max(220, Math.min(fitSide ?? 440, panelW - MARGIN.left - MARGIN.right))

  const pca = useMemo(() => {
    if (!lab) return null
    const all = [...lab.pool_xy, ...lab.addis_xy]
    // a handful of extreme spectra (PC2 ≈ −2 against a bulk at ±0.1) used to
    // squash the whole pool into one pixel row; the axes follow the 0.5–99.5 %
    // bulk and the extremes are pinned hollow at the edge, counted below
    const q = (i: 0 | 1, p: number) => d3.quantile(all.map((d) => d[i]).sort(d3.ascending), p) ?? 0
    const xi = pcaSwap.swapped ? 1 : 0, yi = pcaSwap.swapped ? 0 : 1
    const x = d3.scaleLinear().domain([q(xi, 0.005), q(xi, 0.995)]).range([0, S]).nice()
    const y = d3.scaleLinear().domain([q(yi, 0.005), q(yi, 0.995)]).range([S, 0]).nice()
    // closest-point detection over the 2,500-point subsample: one Delaunay
    // and one hit rect instead of 2,500 mouse handlers (react-graph-gallery's
    // scatterplot-with-voronoi pattern)
    const cx = (p: [number, number]) => Math.max(0, Math.min(S, x(p[xi])))
    const cy = (p: [number, number]) => Math.max(0, Math.min(S, y(p[yi])))
    const outside = (p: [number, number]) => x(p[xi]) < 0 || x(p[xi]) > S || y(p[yi]) < 0 || y(p[yi]) > S
    const nOutside = all.filter(outside).length
    const delaunay = d3.Delaunay.from(lab.pool_xy, cx, cy)
    return { x, y, cx, cy, outside, nOutside, delaunay }
  }, [lab, S, pcaSwap.swapped])
  const [hoverI, setHoverI] = useState<number | null>(null)
  const hot = hoverI === null ? null : lab?.pool_xy[hoverI]
  const onPcaMove = (e: React.MouseEvent<SVGRectElement>) => {
    if (!lab || !pca) return
    const [mx, my] = d3.pointer(e)
    const i = pca.delaunay.find(mx, my)
    const p = lab.pool_xy[i]
    if (!p || !lg.show(cls(lab.sample_idx[i])) || Math.hypot(pca.cx(p) - mx, pca.cy(p) - my) > 14) { setHoverI(null); tip.hide(); return }
    setHoverI(i)
    const rank = lab.sample_idx[i]
    tip.show(e, [`pool filter, committed rank ${rank + 1}`, rank < cutoff ? `inside the top ${cutoff}` : 'rest of pool', `PC1 ${fmt(p[0], 2)} · PC2 ${fmt(p[1], 2)}`])
  }

  const rankPts = useMemo(() => {
    if (!lab || !m) return []
    const c = lab.ranks.committed
    const a = lab.ranks[m]
    return c.map((cr, i) => ({ c: cr, a: a[i] }))
  }, [lab, m])
  const rx = d3.scaleLinear().domain([0, lab?.n ?? 1]).range([0, S]).nice()
  const ry = d3.scaleLinear().domain([0, lab?.n ?? 1]).range([S, 0]).nice()

  // both plots' dots, drawn once: a hover adds its own dot over them rather than drawing thousands again.
  // The key stands for the legend (its show and dim are new functions every render)
  const legendKey = [TOP, REST].map((c) => (lg.show(c) ? lg.dim(c) : 'off')).join('|')
  const poolDots = useMemo(() => {
    const cloud = new DotCloud()
    if (!lab || !pca) return cloud
    lab.pool_xy.forEach((p, i) => {
      const rank = lab.sample_idx[i], inCohort = rank < cutoff, c = cls(rank)
      if (!lg.show(c)) return
      const { fillOpacity, 'data-dot': level } = dotFill(inCohort ? 'sparse' : 'dimmed', lg.dim(c))
      const pinned = pca.outside(p)
      cloud.add(MARGIN.left + pca.cx(p), MARGIN.top + pca.cy(p), cloud.style({
        r: inCohort ? 3 : 2, fill: pinned ? INK.panel : inCohort ? cohortColor('analogs') : INK.muted, fillOpacity, level,
        ...(pinned ? { stroke: INK.muted, strokeWidth: 1, strokeOpacity: lg.dim(c) } : {}),
      }))
    })
    return cloud
  }, [lab, pca, cutoff, legendKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const rankDots = useMemo(() => {
    const cloud = new DotCloud()
    for (const p of rankPts) {
      const c = cls(p.c)
      if (!lg.show(c)) continue
      const { fillOpacity, 'data-dot': level } = dotFill(p.c < cutoff ? 'sparse' : 'dimmed', lg.dim(c))
      cloud.add(MARGIN.left + rx(rankSwap.swapped ? p.a : p.c), MARGIN.top + ry(rankSwap.swapped ? p.c : p.a),
        cloud.style({ r: 1.6, fill: p.c < cutoff ? cohortColor('analogs') : INK.muted, fillOpacity, level }))
    }
    return cloud
  }, [rankPts, S, rankSwap.swapped, cutoff, legendKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const W = S + MARGIN.left + MARGIN.right, H = S + MARGIN.top + MARGIN.bottom

  return (
    <ChartFrame
      id="analog-lab" onFit={onFit}
      title="Analog lab — does the committed spectral-analog ranking survive other metrics?"
      subtitle={`Left: PCA of normalised spectra, pool subsample with the committed top-${cutoff} analogs in colour and every Addis filter as a star. Right: committed rank against the chosen metric's rank; Spearman ρ says how far the two selections would agree.`}
      provenance="calibration_explorer /api/analog_lab · Analogs tab"
      controls={o.controls()}
    >
      <div ref={wrapRef} className="chart-wrap">
        {!lab || !pca ? (
          <Empty>No analog-lab export for this preprocessing.</Empty>
        ) : (
          <div className="facet-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            <div>
              <p className="facet-title">PCA of normalised spectra (PC1 {Math.round(lab.explained[0] * 100)} %, PC2 {Math.round(lab.explained[1] * 100)} %)</p>
              <div style={{ position: 'relative', width: W, height: H }}>
              <svg width={W} height={H}>
                <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
                  <YAxis scale={pca.y} x={0} label={pcaSwap.swapped ? 'PC1' : 'PC2'} gridWidth={S} tickCount={5} />
                  <XAxis scale={pca.x} y={S} label={pcaSwap.swapped ? 'PC2' : 'PC1'} tickCount={5} />
                  <AxisSwap x={-42} y={S + 29} onSwap={pcaSwap.swap} />
                </g>
              </svg>
              <DotLayer cloud={poolDots} width={W} height={H} />
              <svg width={W} height={H} style={{ position: 'absolute', left: 0, top: 0, pointerEvents: 'none' }}>
                <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
                  {lg.show(ADDIS) && lab.addis_xy.map((p, i) => (
                    <text key={`a${i}`} x={pca.cx(p)} y={pca.cy(p)} dy="0.35em" textAnchor="middle" fontSize={11} fill={INK.text} fillOpacity={lg.dim(ADDIS)} fontFamily={FONT.family}>★</text>
                  ))}
                  {hot && <circle cx={pca.cx(hot)} cy={pca.cy(hot)} r={5} fill={pca.outside(hot) ? INK.panel : lab.sample_idx[hoverI!] < cutoff ? cohortColor('analogs') : INK.muted} stroke={INK.text} strokeWidth={1.5} />}
                  <rect x={0} y={0} width={S} height={S} fill="transparent" pointerEvents="all" onMouseMove={onPcaMove} onMouseLeave={() => { setHoverI(null); tip.hide() }} />
                </g>
              </svg>
              </div>
            </div>
            <div>
              <p className="facet-title">committed rank vs {lab.labels[m] ?? m}</p>
              <AxisChoices {...o.axisChoices()}>
              <div style={{ position: 'relative', width: W, height: H }}>
              <svg width={W} height={H}>
                <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
                  <YAxis scale={ry} x={0} label={rankSwap.swapped ? 'committed rank' : `rank by ${o.axisLabel('metric') || 'the alternative metric'}`} gridWidth={S} tickCount={5} pick={rankSwap.swapped ? undefined : 'y'} />
                  <XAxis scale={rx} y={S} label={rankSwap.swapped ? `rank by ${o.axisLabel('metric') || 'the alternative metric'}` : 'committed rank'} tickCount={5} pick={rankSwap.swapped ? 'y' : undefined} />
                  <AxisSwap x={-42} y={S + 29} onSwap={rankSwap.swap} />
                  <IdentityLine x1={rx(0)} y1={ry(0)} x2={rx(lab.n)} y2={ry(lab.n)} />
                  <rect x={0} y={ry(cutoff)} width={rx(cutoff)} height={S - ry(cutoff)} fill={cohortColor('analogs')} fillOpacity={0.08} />
                </g>
              </svg>
              <DotLayer cloud={rankDots} width={W} height={H} />
              </div>
              </AxisChoices>
            </div>
          </div>
        )}
        <Legend items={[{ label: TOP, color: cohortColor('analogs') }, { label: REST, color: INK.muted }, { label: ADDIS, color: INK.text }]} {...lg.props} note={lab ? `pool subsample ${lab.pool_xy.length} of ${lab.n.toLocaleString()} · ranks every ${lab.rank_stride}th` : undefined} />
        {pca && pca.nOutside > 0 && <ChartAside><p className="chart-note">{pca.nOutside} extreme spectra fall outside the 0.5–99.5 % PCA range and are pinned hollow at the edge of the axes.</p></ChartAside>}
        {lab && (
          <table className="placement" style={{ maxWidth: 560 }}>
            <thead><tr><th>metric</th><th>Spearman ρ with committed</th></tr></thead>
            <tbody>
              {Object.entries(lab.agreement).map(([k, v]) => (
                <tr key={k} className="link" onClick={() => o.set('metric', k)}><td className="f">{lab.labels[k] ?? k}</td><td className="v">{fmt(v, 3)}</td></tr>
              ))}
            </tbody>
          </table>
        )}
        {tip.node}
      </div>
      <FixedSetNote what="the explorer's saved pool sample and every Addis filter it scored" />
    </ChartFrame>
  )
}
