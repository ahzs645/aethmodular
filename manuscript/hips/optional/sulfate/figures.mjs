/** The extra bend at each SPARTAN site against its sulfate share, and the IMPROVE ceilings by fifths of sulfate share. */
import { readFileSync } from 'node:fs'

const fifths = JSON.parse(readFileSync(new URL('improve_fifths.json', import.meta.url), 'utf8'))

function spearman(xs, ys) {
  const ranks = (v) => v.map((a) => v.filter((b) => b < a).length + (v.filter((b) => b === a).length + 1) / 2)
  const [p, q] = [ranks(xs), ranks(ys)]
  const m = (xs.length + 1) / 2
  const cov = p.reduce((s, a, i) => s + (a - m) * (q[i] - m), 0)
  return cov / Math.sqrt(p.reduce((s, a) => s + (a - m) ** 2, 0) * q.reduce((s, a) => s + (a - m) ** 2, 0))
}

export function add({ data, C, byX, figures, included, print, tables, values }) {
  const s = data('meetings/optical-checks-20261211.json').tables.site_points
  const rows = s.site.flatMap((site, i) => (s.measure[i] === 'Sulfur' && s.group[i] === '< 0.60'
    ? [{ site: site.split(',')[0], x: 4.125 * s.share[i], y: s.gap[i] }] : []))
  const low = ['Talca', 'Santiago', 'Addis Ababa']
  const rho = (r) => spearman(r.map((p) => p.x), r.map((p) => p.y)).toFixed(2)
  const looks = [{ color: C.dark, marker: 'square' }, { color: '#e69f00', marker: 'triangle' }, { color: C.ink, marker: 'diamond' }]
  figures['fig-sulfate'] = {
    kind: 'xy', version: 1,
    series: [
      ...low.map((site, i) => ({ name: site, ...looks[i], points: rows.filter((r) => r.site === site).map(({ x, y }) => [x, y]) })),
      { name: `${rows.length - low.length} other sites`, color: C.data, marker: 'circle', points: byX(rows.filter((r) => !low.includes(r.site))).map(({ x, y }) => [x, y]) },
    ],
    options: {
      view: 'scatter', width: 900, height: 700, legend: 'bottom', title: '', xLabel: 'Median ammonium sulfate share of PM_{2.5} (%)', yLabel: 'Measured minus predicted exponent *{b}',
      xMin: 0, xMax: 50, xStep: 10, yMin: -0.4, yMax: 0.2, yStep: 0.1,
    },
    publication: print({ aspect: { mode: 'panel', ratio: 1.2 }, legend: 'inside-bottom-right', markerSizePt: 4.5, referenceLines: [{ slope: 0, label: 'As predicted', color: C.line }] }),
  }
  Object.assign(values, { sulfate_sites: rows.length, sulfate_rho: rho(rows), sulfate_rho_without: rho(rows.filter((r) => !low.includes(r.site))) })
  // Two of the rows are ceilings against the aethalometers, which stay out unless that material is in.
  const groups = fifths.rows.filter(([group]) => included.includes('aethalometer') || !group.includes('aethalometer'))
  tables['tab-sulfate'] = ['| Group | Ammonium sulfate share of PM2.5 | Ceiling $\\tau_\\infty$ | 5 to 95 % |', '|---|---|---|---|', ...groups.map((r) => `| ${r.join(' | ')} |`)].join('\n')
}
