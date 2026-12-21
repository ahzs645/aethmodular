// Browser entry for check-report-figures.mjs. Exercise every offered choice, including dependent variants.
import { SPEC_MEETINGS } from '@/meetings'
import { where, rowsOf, uniq } from '@/lib/table'
import { resolveOptions } from '@/lib/optionRules'
import { canEditFigure, reportFigure } from '@/lib/reportFigure'
import { openFigure } from '@ahzs645/graph-kit/editor'
import { analysisCsv, chartCsv, renderChartSvg } from '@ahzs645/graph-kit/report'
import { rasterizeSvg } from '@ahzs645/graph-kit/report-browser'

export const ids = SPEC_MEETINGS.flatMap(m => [m.id, m.allFilters?.id].filter(Boolean))

function* selections(defs, inputs = []) {
  const { items, values } = resolveOptions(defs, inputs)
  if (inputs.length === defs.length) {
    yield values
    return
  }
  const item = items[inputs.length]
  const choices = item.kind === 'choice' ? item.offered.map(c => c.value) : [item.value]
  for (const value of choices) yield* selections(defs, [...inputs, value])
}

// Compare multisets so grouping and sorting cannot conceal dropped or duplicated readings.
async function verify(spec, rows, colors) {
  const chart = reportFigure(spec, rows, key => spec.colors?.[key] ?? colors?.[key] ?? '#187649')
  let count
  if (chart.kind === 'xy') {
    const scale = ['pct', 'pct1'].includes(spec.format) ? 100 : 1
    const expected = rows.flatMap(row => {
      if (spec.kind === 'bars') return Number.isFinite(row[spec.value]) ? [String(row[spec.value] * scale)] : []
      const pair = [row[spec.x], row[spec.y]]
      return pair.every(Number.isFinite) ? [pair.join(',')] : []
    }).sort()
    const actual = chart.series.flatMap(s => s.points.map(([x, y]) => spec.kind === 'bars' ? String(y) : [x, y].join(','))).sort()
    if (JSON.stringify(expected) !== JSON.stringify(actual)) throw Error('Measurements changed')
    count = actual.length
  } else if (chart.kind === 'matrix') {
    const cells = chart.cells.flat().filter(Number.isFinite)
    const expected = rows.map(row => row[spec.value]).filter(Number.isFinite)
    if (JSON.stringify(cells.sort()) !== JSON.stringify(expected.sort())) throw Error('Heatmap cells changed')
    count = cells.length
  } else {
    // Aggregates, density steps and ECDFs have a different cardinality from raw rows.
    const points = chart.panels.flatMap(panel => panel.series.flatMap(s => s.points))
    count = points.filter(p => Number.isFinite(p.y)).length
    if (!count || points.some(p => !Number.isFinite(p.x))) throw Error('Missing or invalid observations')
    if (spec.kind === 'ecdf' && !points.some(p => Math.abs(p.y - 1) < 1e-8)) throw Error('Incomplete ECDF')
  }
  const saved = JSON.stringify({ renderer: 'graph-kit', source: chart })
  const reopened = openFigure(saved)
  if (JSON.stringify(reopened) !== JSON.stringify(chart)) throw Error('Chart JSON changed on import')
  if (!(reopened.kind === 'xy' ? chartCsv(reopened) : analysisCsv(reopened)).trim()) throw Error('Empty CSV')
  const svg = renderChartSvg(reopened)
  const doc = new DOMParser().parseFromString(svg, 'image/svg+xml')
  if (doc.querySelector('parsererror') || /(?:NaN|Infinity)/.test(svg)) throw Error('Invalid SVG')
  const png = await rasterizeSvg(svg)
  if (png[0] !== 137 || png.length < 1024) throw Error('Invalid PNG')
  return count
}

export async function check({ id, bundle }) {
  const meeting = SPEC_MEETINGS.find(m => m.id === id || m.allFilters?.id === id)
  const stats = { figures: 0, configurations: 0, points: 0 }
  for (const spec of meeting.sections.flatMap(s => s.figures ?? [])) {
    const { choose = [], variants = [] } = spec
    const all = where(rowsOf(spec.data ?? bundle.tables[spec.table]), spec.where)
    const defs = [
      ...choose.map(c => {
        const choices = uniq(all, c.column).map(String)
        return { key: c.column, choices, default: c.default ?? choices[0] ?? '' }
      }),
      ...variants.map(v => ({ ...v, default: v.default ?? v.choices[0]?.value ?? '' })),
    ]
    const before = stats.configurations
    for (const values of selections(defs)) {
      const current = variants.reduce((s, v) => ({ ...s, ...v.choices.find(c => c.value === values[v.key])?.patch }), spec)
      if (!canEditFigure(current)) continue
      const rows = all.filter(r => choose.every(c => String(r[c.column]) === values[c.column]))
      if (!rows.length) continue
      try {
        stats.points += await verify(current, rows, bundle.colors)
        stats.configurations++
      } catch (error) {
        throw Error([id, spec.id ?? spec.title, JSON.stringify(values), error.message].join(' · '))
      }
    }
    if (stats.configurations > before) stats.figures++
  }
  return stats
}
