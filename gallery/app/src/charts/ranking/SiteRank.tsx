import { useMemo, useRef } from 'react'
import * as d3 from 'd3'
import { ChartFrame, Empty, Note } from '@/components/ChartFrame'
import { XAxis } from '@/components/Axes'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { useChartOptions } from '@/lib/chartOptions'
import { useFrameHeight } from '@/lib/chartFit'
import { fmt } from '@/lib/format'
import { boxStats } from '@/lib/stats'
import { labelGutter } from '@/lib/fitLabel'
import { INK, FONT, withUnit } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'
import { ExcludedNote } from '@/lib/markedRows'
import { useRowMotion } from '@ahzs645/graph-kit/react/motion'

const MIN_N = 3

/**
 * One row per site, ranked: the median as a dot, the interquartile range as a bar, the count
 * at the end. Where a box plot per site turns to noise past a dozen sites, this stays legible
 * at 38: every row reads left to right, the order is the answer, and a click opens the site
 * (the Dashboard's One site scope). Sites with fewer than three values are left out.
 */
export function SiteRank({ rows, meta, field, onOpenSite }: { rows: FilterRow[]; meta: MetaFile; field: string; onOpenSite?: (code: string) => void }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const tip = useTooltip(wrapRef)
  const [fit, onFit] = useFrameHeight()
  const o = useChartOptions('siterank', [
    { key: 'order', label: 'Order', choices: ['Highest first', 'Lowest first', 'Name'], default: 'Highest first' },
    { key: 'scale', label: 'Scale', choices: ['Linear', 'Log'], default: 'Linear' },
  ])

  const { sites, few } = useMemo(() => {
    const out = [...d3.group(rows, (r) => r.site)].map(([site, rs]) => {
      const v = rs.map((r) => r[field]).filter((x): x is number => typeof x === 'number' && Number.isFinite(x)).sort(d3.ascending)
      const box = boxStats(v, { minN: 1 })
      return { site, code: rs[0].code, color: rs[0].color, n: v.length, q1: box?.q1 ?? 0, med: box?.median ?? 0, q3: box?.q3 ?? 0 }
    })
    return { sites: out.filter((s) => s.n >= MIN_N), few: out.filter((s) => s.n > 0 && s.n < MIN_N).map((s) => `${s.site} (${s.n})`) }
  }, [rows, field])
  const order = o.values.order as string
  const sorted = [...sites].sort(order === 'Name' ? (a, b) => a.site.localeCompare(b.site)
    : order === 'Lowest first' ? (a, b) => a.med - b.med : (a, b) => b.med - a.med)

  const log = o.values.scale === 'Log' && sorted.every((s) => s.q1 > 0)
  // the names as drawn at the largest row font (12 px)
  const labelW = labelGutter(sorted.map((s) => s.site), { size: 12, pad: 12, min: 49, max: 180 })
  const margin = { top: 6, right: 54, bottom: 42, left: labelW }
  const innerW = Math.max(120, width - margin.left - margin.right)
  const rowH = fit === null ? 20 : Math.max(11, Math.min(24, (fit - margin.top - margin.bottom) / Math.max(1, sorted.length)))
  const innerH = rowH * sorted.length
  const hi = d3.max(sorted, (s) => s.q3) ?? 1
  const lo = d3.min(sorted, (s) => s.q1) ?? 0
  const x = log ? d3.scaleLog().domain([Math.max(1e-3, lo * 0.9), hi * 1.1]).range([0, innerW]).nice()
    : d3.scaleLinear().domain([Math.min(0, lo), hi]).range([0, innerW]).nice()
  // a new order or a new field: each site slides to its new rank
  const rowRef = useRowMotion(sorted.map((s, i) => ({ key: s.site, at: i * rowH })), rowH)
  const font = Math.min(12, Math.max(9, rowH * 0.62))

  return (
    <ChartFrame id="siterank" onFit={onFit} title={`Sites ranked — median and interquartile range of ${field} per site`} controls={o.controls()}>
      <div ref={wrapRef} className="chart-wrap">
        {sorted.length === 0 ? <Empty>No site has {MIN_N} or more values of {field} in this subset.</Empty> : (
          <svg width={width} height={innerH + margin.top + margin.bottom}>
            <g transform={`translate(${margin.left},${margin.top})`} fontFamily={FONT.family}>
              <XAxis scale={x as d3.ScaleLinear<number, number>} y={innerH} label={withUnit(field, meta.field_units)} tickCount={Math.max(2, Math.floor(innerW / 80))} format={(v: number) => fmt(v, v >= 10 ? 0 : 1)} gridHeight={innerH} />
              {/* the stripes belong to the places, not to the sites that slide over them */}
              {sorted.map((s, i) => (i % 2 ? <rect key={`z${s.site}`} x={-margin.left} y={i * rowH} width={width} height={rowH} fill={INK.zebra} /> : null))}
              {sorted.map((s, i) => {
                const y = i * rowH + rowH / 2
                return (
                  <g key={s.site} ref={rowRef(s.site)} data-rank-row={s.site} style={onOpenSite ? { cursor: 'pointer' } : undefined} onClick={onOpenSite ? () => onOpenSite(s.code) : undefined}
                    {...tip.bind([`${s.site} (${s.code})`, `median ${fmt(s.med, 3)} · IQR ${fmt(s.q1, 2)}–${fmt(s.q3, 2)}`, `n = ${s.n}${onOpenSite ? ' · click to open the site' : ''}`])}>
                    <rect x={-margin.left} y={i * rowH} width={width} height={rowH} fill="transparent" />
                    <text x={-8} y={y} dy="0.35em" textAnchor="end" fontSize={font} fill={INK.text}>{s.site}</text>
                    <line x1={x(Math.max(x.domain()[0], s.q1))} x2={x(s.q3)} y1={y} y2={y} stroke={s.color} strokeWidth={Math.max(2, rowH * 0.3)} strokeOpacity={0.4} strokeLinecap="round" />
                    <circle cx={x(Math.max(x.domain()[0], s.med))} cy={y} r={Math.max(2.5, Math.min(5, rowH * 0.28))} fill={s.color} />
                    <text x={innerW + 6} y={y} dy="0.35em" fontSize={Math.min(10.5, font)} fill={INK.muted} fontFamily={FONT.mono}>{s.n}</text>
                  </g>
                )
              })}
            </g>
          </svg>
        )}
        {tip.node}
      </div>
      {sorted.length > 0 && few.length > 0 && <Note>Not ranked, fewer than {MIN_N} values: {few.join(', ')}.</Note>}
      <ExcludedNote fields={[field]} />
    </ChartFrame>
  )
}
