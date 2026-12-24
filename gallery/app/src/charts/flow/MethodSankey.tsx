import { useMemo, useRef, useState } from 'react'
import { sankey, sankeyLinkHorizontal, sankeyLeft } from 'd3-sankey'
import { ChartFrame, Empty } from '@/components/ChartFrame'
import { useChartOptions } from '@/lib/chartOptions'
import { useDimensions } from '@/hooks/useGalleryData'
import { useTooltip } from '@/hooks/useTooltip'
import { INK, FONT } from '@/lib/theme'
import type { FilterRow, MetaFile } from '@/lib/types'
import { useFrameHeight } from '@/lib/chartFit'
import { ChartAside } from '@/lib/singleView'
import { seasonColor } from '@/lib/siteColours'
import { labelGutter } from '@/lib/fitLabel'
import { pct } from '@/lib/format'

const STAGE3 = ['HIPS coverage', 'Season'] as const
const FEED_BOTH = 'FTIR EC: both exports'
const FEED_INHOUSE = 'FTIR EC: in-house only'
const FEED_CHEMSPEC = 'FTIR EC: ChemSpec only'
const FEED_NONE = 'no FTIR EC'
const HIPS_YES = 'HIPS Fabs'
const HIPS_NO = 'no HIPS Fabs'

const LABEL_SIZE = 11.5
/** a node's name on one line, or on a narrow chart broken at its site ("Addis Ababa" over "Belg") without the months */
const nodeLines = (label: string, narrow: boolean): string[] =>
  (narrow ? label.replace(/ \([^)]*\)$/, '').split(' · ') : [label])

type N = { id: string; label: string; color: string; stage: number }
type L = { source: string; target: string; value: number }

/**
 * Sankey — how filters reach a reported EC.
 *
 * The estate has zero flow figures in 827, and the census's flow/README
 * describes exactly this chart: filters → analytical method → …, making
 * visible which FTIR EC export contains a filter. The in-house and public
 * ChemSpec EC columns are the same analytical product, not two methods.
 * The third stage is a choice: HIPS coverage or season.
 *
 * "Only filters with both FTIR EC and HIPS" (default on, Ann 23 Sep 2026)
 * restricts the flow to the filters that can enter an FTIR-vs-HIPS
 * comparison. The count line under the controls states every total the
 * reader might add up (subset, with FTIR EC, with HIPS, with both, shown),
 * each defined, so the node numbers can be reconciled.
 */
export function MethodSankey({ rows, meta }: { rows: FilterRow[]; meta: MetaFile }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const { width } = useDimensions(wrapRef)
  const tip = useTooltip(wrapRef)
  const [hoverNode, setHoverNode] = useState<string | null>(null)
  // the options and when each applies (lib/chartOptions): with only FTIR+HIPS filters every one
  // has HIPS, so a HIPS-coverage stage would be one node; the third stage is then the season
  const o = useChartOptions('sankey', [
    { key: 'bothOnly', label: 'Only filters with both FTIR EC and HIPS', toggle: true, default: true, title: 'Drop filters missing an FTIR EC value (in both exports) or missing HIPS Fabs' },
    { key: 'stage3', label: 'Third stage', choices: STAGE3, default: 'HIPS coverage', hidden: 'Season', when: (c) => !c.bothOnly },
  ])
  const bothOnly = o.values.bothOnly as boolean
  const stage3 = o.values.stage3 as (typeof STAGE3)[number]
  const [height, onFit] = useFrameHeight(460)

  const has = (r: FilterRow, f: string) => typeof r[f] === 'number' && Number.isFinite(r[f] as number)
  const hasFtir = (r: FilterRow) => has(r, 'EC (FTIR)') || has(r, 'EC (ChemSpec FTIR)')
  const hasHips = (r: FilterRow) => has(r, 'HIPS Fabs')

  // every count the chart shows, each with one definition, so the totals reconcile
  const counts = useMemo(() => {
    let ftir = 0, hips = 0, both = 0
    for (const r of rows) {
      const f = hasFtir(r), h = hasHips(r)
      if (f) ftir++
      if (h) hips++
      if (f && h) both++
    }
    return { subset: rows.length, ftir, hips, both, noFtir: rows.length - ftir }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows])
  const shownRows = useMemo(
    () => (bothOnly ? rows.filter((r) => hasFtir(r) && hasHips(r)) : rows),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rows, bothOnly]
  )

  const graph = useMemo(() => {
    const carbon = (r: FilterRow) => {
      const f = has(r, 'EC (FTIR)')
      const t = has(r, 'EC (ChemSpec FTIR)')
      return f && t ? FEED_BOTH : f ? FEED_INHOUSE : t ? FEED_CHEMSPEC : FEED_NONE
    }
    const third = (r: FilterRow) => (stage3 === 'HIPS coverage' ? (hasHips(r) ? HIPS_YES : HIPS_NO) : r.season)

    const carbonOrder = [FEED_BOTH, FEED_INHOUSE, FEED_CHEMSPEC, FEED_NONE]
    const carbonColor: Record<string, string> = { [FEED_BOTH]: INK.accent, [FEED_INHOUSE]: '#6baed6', [FEED_CHEMSPEC]: '#9e9ac8', [FEED_NONE]: INK.neutral }
    const thirdOrder = stage3 === 'HIPS coverage' ? [HIPS_YES, HIPS_NO] : meta.seasons.map((s) => s.name)
    const thirdColor = (k: string) =>
      stage3 === 'HIPS coverage' ? (k === HIPS_YES ? INK.deming : INK.neutral) : seasonColor(meta, k)

    const nodes: N[] = [
      ...meta.sites.filter((s) => shownRows.some((r) => r.site === s.name)).map((s) => ({ id: `s:${s.name}`, label: s.name, color: s.color, stage: 0 })),
      ...carbonOrder.map((c) => ({ id: `c:${c}`, label: c, color: carbonColor[c], stage: 1 })),
      ...thirdOrder.map((t) => ({ id: `t:${t}`, label: t, color: thirdColor(t), stage: 2 })),
    ]
    const count = new Map<string, number>()
    for (const r of shownRows) {
      const c = carbon(r)
      const t = third(r)
      const k1 = `s:${r.site}|c:${c}`
      const k2 = `c:${c}|t:${t}`
      count.set(k1, (count.get(k1) ?? 0) + 1)
      count.set(k2, (count.get(k2) ?? 0) + 1)
    }
    const links: L[] = [...count.entries()].map(([k, value]) => {
      const [source, target] = k.split('|')
      return { source, target, value }
    })
    const used = new Set(links.flatMap((l) => [l.source, l.target]))
    return { nodes: nodes.filter((n) => used.has(n.id)), links }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownRows, meta, stage3])

  const layout = useMemo(() => {
    if (!graph.links.length) return null
    // the outer columns' names sit outside the bars, so their margins are measured (lib/fitLabel). A phone has no room
    // for "Addis Ababa · Belg (Feb-May, short rains)" on one line: there it is the site over the season's name
    const svgW = Math.max(300, width)
    const narrow = svgW < 520
    const gutter = (stage: number) => labelGutter(graph.nodes.filter((n) => n.stage === stage)
      .flatMap((n) => nodeLines(n.label, narrow).map((t) => `${t} ${shownRows.length}`)), { size: LABEL_SIZE, pad: 12, max: svgW * 0.36 })
    const margin = { top: narrow ? 20 : 10, right: gutter(2), bottom: 10, left: gutter(0) }
    const gen = sankey<N, L>()
      .nodeId((d) => d.id)
      .nodeWidth(14)
      .nodePadding(narrow ? 20 : 14)
      .nodeAlign(sankeyLeft)
      .nodeSort((a, b) => a.stage - b.stage) // keep stage order; within a stage, d3 sorts by size
      .extent([[margin.left, margin.top], [svgW - margin.right, height - margin.bottom]])
    return { ...gen({ nodes: graph.nodes.map((n) => ({ ...n })), links: graph.links.map((l) => ({ ...l })) }), margin, svgW, narrow }
  }, [graph, width, height, shownRows.length])

  const total = shownRows.length
  const touches = (l: any) => hoverNode === null || l.source.id === hoverNode || l.target.id === hoverNode

  return (
    <ChartFrame
      id="sankey" onFit={onFit}
      title="Sankey — which filters reach which measurement"
      subtitle="Each filter flows from its site through availability in the in-house FTIR EC export, the public ChemSpec FTIR EC export, both, or neither, then to HIPS coverage or season. Every number is a count of filters. By default only filters with both an FTIR EC value (either export) and HIPS Fabs are shown, the set that can enter an FTIR-vs-HIPS comparison; untick the box to see the whole subset. The two EC feeds report the same FTIR product; none of these SPARTAN filters has an independent TOR EC result. Hover a node to isolate its flows."
      provenance="zero flow figures in the estate; described in gallery/app/src/charts/flow/README.md · react-graph-gallery.com/sankey-diagram"
      readout={`${total} filters shown`}
      controls={o.controls()}
    >
      <div ref={wrapRef} className="chart-wrap">
        <ChartAside><p className="chart-note" style={{ marginTop: 0 }}>
          Filters in the current subset: <strong>{counts.subset}</strong> · with an FTIR EC value (in-house or ChemSpec export): <strong>{counts.ftir}</strong>
          {' '}(without: {counts.noFtir}) · with HIPS Fabs: <strong>{counts.hips}</strong> · with both FTIR EC and HIPS Fabs: <strong>{counts.both}</strong>
          {' '}· drawn below: <strong>{total}</strong>{bothOnly ? ' (the both set)' : ' (the whole subset)'}. Node and link numbers are filter counts within what is drawn.
        </p></ChartAside>
        {!layout ? (
          <Empty>{bothOnly ? 'No filter in this subset has both FTIR EC and HIPS Fabs.' : 'No filters in this subset.'}</Empty>
        ) : (
          <svg width={layout.svgW} height={height}>
            <g fill="none">
              {layout.links.map((l: any, i) => (
                <path
                  key={i}
                  d={sankeyLinkHorizontal()(l) ?? ''}
                  stroke={(l.source as N).color}
                  strokeOpacity={touches(l) ? 0.42 : 0.06}
                  strokeWidth={Math.max(1, l.width)}
                  style={{ transition: 'stroke-opacity 0.2s' }}
                  {...tip.bind([
                    `${(l.source as N).label} → ${(l.target as N).label}`,
                    `${l.value} filters`,
                    `${pct(l.value / (l.source as any).value)} of ${(l.source as N).label}`,
                    `${pct(l.value / total, 1)} of the ${total} filters drawn`,
                  ])}
                />
              ))}
            </g>
            {layout.nodes.map((n: any) => (
              <g
                key={n.id}
                onMouseEnter={(e) => { setHoverNode(n.id); tip.show(e, [n.label, `${n.value} filters`, `${pct(n.value / total, 1)} of the ${total} filters drawn`]) }}
                onMouseLeave={() => { setHoverNode(null); tip.hide() }}
                style={{ cursor: 'default' }}
              >
                <rect x={n.x0} y={n.y0} width={n.x1 - n.x0} height={Math.max(1, n.y1 - n.y0)} fill={n.color} rx={2} />
                {/* the middle column's names sit left of the bar, or above it on a phone, where they would meet the first column's */}
                <text
                  x={n.stage === 2 ? n.x1 + 6 : n.stage === 1 && layout.narrow ? n.x1 : n.x0 - 6}
                  y={n.stage === 1 && layout.narrow ? n.y0 - 6 : (n.y0 + n.y1) / 2}
                  dy={n.stage === 1 && layout.narrow ? undefined : `${0.35 - (nodeLines(n.label, layout.narrow).length - 1) * 0.55}em`}
                  textAnchor={n.stage === 2 ? 'start' : 'end'}
                  fontSize={LABEL_SIZE}
                  fill={INK.text}
                  fontFamily={FONT.family}
                >
                  {nodeLines(n.label, layout.narrow).map((line, i, all) => (
                    <tspan key={i} {...(i ? { x: n.stage === 2 ? n.x1 + 6 : n.x0 - 6, dy: '1.1em' } : {})}>
                      {line}{i === all.length - 1 && <tspan fill={INK.muted} fontFamily={FONT.mono} fontSize={10}> {n.value}</tspan>}
                    </tspan>
                  ))}
                </text>
              </g>
            ))}
          </svg>
        )}
        {tip.node}
      </div>
    </ChartFrame>
  )
}
