import { readXYChart, type XYChart, type XYSeries } from '@ahzs645/graph-kit/report'
import type { FigureSpec } from '../components/Figure'
import { num, type Row, type Value } from './table.ts'

/** A separate, editable copy of selected measurements. Keep the original interactive figure intact. */
export function canEditFigure(spec: FigureSpec) {
  return ['bars', 'scatter', 'crossplot'].includes(spec.kind) ||
    (spec.kind === 'sweep' && !spec.aggregate && (!spec.xScale || spec.xScale === 'linear') &&
      (!spec.yScale || spec.yScale === 'linear') && !spec.lo && !spec.hi)
}

export function reportFigure(spec: FigureSpec, rows: Row[], colour: (key: Value) => string): XYChart {
  if (!canEditFigure(spec)) throw Error('This figure needs the scientific renderer.')
  const title = spec.title.slice(0, 200)
  const source = (spec.table || spec.id || title).slice(0, 200)
  const options = { title, width: 960, height: 490, grid: true, legend: 'bottom' as const }
  if (spec.kind === 'bars') {
    const factor = spec.format === 'pct' || spec.format === 'pct1' ? 100 : 1
    const values = rows.flatMap(row => {
      const v = num(row[spec.value])
      return v === null ? [] : [{ name: String(row[spec.label] ?? '—'), value: v * factor }]
    })
    if (spec.sort && spec.sort !== 'none') values.sort((a,b) => (spec.sort === 'desc' ? -1 : 1) * (a.value - b.value))
    return readXYChart({kind:'xy', version:1, source, options:{
      ...options, view:'bar', horizontal:true, legend:'none', yLabel:spec.xLabel ?? spec.value,
      categories:values.map(v => v.name), dataLabels:true,
      yFormat: factor === 100 || spec.format === 'percent' ? 'percent' : 'number',
      annotations:spec.reference === undefined ? undefined : [{axis:'y',value:spec.reference * factor,label:'Reference'}],
    }, series:[{name:spec.xLabel ?? spec.value,points:values.map((v,i) => [i,v.value])}]})
  }
  if (spec.kind !== 'scatter' && spec.kind !== 'crossplot' && spec.kind !== 'sweep') throw Error('Unsupported chart.')
  const group = spec.kind === 'sweep' ? spec.series : spec.color
  const groups = new Map<string,XYSeries>()
  for (const row of rows) {
    const x = num(row[spec.x]), y = num(row[spec.y])
    if (x === null || y === null) continue
    const key = group ? row[group] : spec.yLabel
    const facet = spec.facet ? String(row[spec.facet] ?? '—') + ' · ' : ''
    const name = facet + String(key ?? '—')
    const color = group ? colour(key) : undefined
    const series = groups.get(name) ?? { name, color: color && /^#[0-9a-f]{6}$/i.test(color) ? color : undefined, points: [] as [number,number][] }
    series.points.push([x,y])
    groups.set(name,series)
  }
  const series = [...groups.values()]
  if (spec.kind === 'sweep') for (const s of series) s.points.sort((a,b) => a[0]-b[0])
  return readXYChart({kind:'xy',version:1,source,series,options:{...options,
    xLabel:spec.xLabel,yLabel:spec.yLabel,view:spec.kind === 'sweep' ? 'line' : 'scatter',
    annotations:spec.kind === 'sweep' && spec.reference !== undefined ? [{axis:'y',value:spec.reference,label:'Reference'}] : undefined,
    description:'Selected measurements. Fit statistics and marked exclusions are omitted. Panel groups are listed as series.',
  }})
}
