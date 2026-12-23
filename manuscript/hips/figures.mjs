/**
 * The paper's figures as GraphKit specs, and the numbers its text quotes, both computed from the data the gallery
 * publishes. Nothing here is typed in from a plot: change the data, run the build, and the figures and the {{values}}
 * in the sections change together.
 */
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import { kit } from './kits.mjs'

const { seriesFit } = await kit('GRAPH_KIT', 'dist/report.js')
if (!seriesFit) throw new Error('This GraphKit cannot fit lines. Use f29bd5a or later.')

const HERE = fileURLToPath(new URL('.', import.meta.url))
const GALLERY = join(HERE, '../../gallery/app')
const read = (path) => JSON.parse(readFileSync(path, 'utf8'))
const AREA = 3.53 // cm2
const CUT = 0.45
const LAMBDA = 2.96 // variance of the FTIR EC error over variance of the HIPS BC error at MAC 10, as GraphKit defines it
// Told apart by colour-blind readers, and by lightness, marker or line where they meet in one figure.
const C = { data: '#0072b2', curve: '#d55e00', line: '#444444', dark: '#8c2f39', light: '#9cc5d6', cut: '#777777', ink: '#000000' }
// 83 mm and 120 mm are the one- and two-column widths in the Copernicus LaTeX template. Its text is 177 mm wide.
const COLUMN = 83

const hyperbola = (x, a, ceiling) => (a * x) / (1 + (a * x) / ceiling)
const median = (values) => quantile(values, 0.5)
function quantile(values, p) {
  const v = [...values].sort((a, b) => a - b)
  const at = (v.length - 1) * p
  const low = Math.floor(at)
  return v[low] + (at - low) * ((v[low + 1] ?? v[low]) - v[low])
}
const grid = (from, to, n) => Array.from({ length: n + 1 }, (_, i) => from + ((to - from) * i) / n)
const byX = (points) => [...points].sort((p, q) => p.x - q.x)
const curve = (f, from, to, top, n = 80) => grid(from, to, n).map((x) => ({ x, y: f(x) })).filter((p) => p.y <= top)

/** A line from zero to the edge of the plot. */
const ray = (slope, right, top) => [{ x: 0, y: 0 }, { x: Math.min(right, top / slope), y: Math.min(slope * right, top) }]

/** Least squares on log optical depth for tau = aL / (1 + aL/ceiling): a golden search in the ceiling, a solved inside. */
function fitHyperbola(points) {
  const golden = (f, lo, hi) => {
    const g = (Math.sqrt(5) - 1) / 2
    let c = hi - g * (hi - lo), d = lo + g * (hi - lo)
    for (let i = 0; i < 80; i += 1) {
      if (f(c) < f(d)) hi = d
      else lo = c
      c = hi - g * (hi - lo)
      d = lo + g * (hi - lo)
    }
    return (lo + hi) / 2
  }
  const loss = (a, t) => points.reduce((sum, p) => sum + (Math.log(hyperbola(p.x, a, t)) - Math.log(p.y)) ** 2, 0)
  const bestA = (t) => Math.exp(golden((q) => loss(Math.exp(q), t), Math.log(1e-3), Math.log(2)))
  const ceiling = Math.exp(golden((q) => loss(bestA(Math.exp(q)), Math.exp(q)), Math.log(0.4), Math.log(60)))
  return { a: bestA(ceiling), ceiling }
}

function spearman(xs, ys) {
  const ranks = (v) => v.map((a) => v.filter((b) => b < a).length + (v.filter((b) => b === a).length + 1) / 2)
  const [p, q] = [ranks(xs), ranks(ys)]
  const m = (xs.length + 1) / 2
  const cov = p.reduce((s, a, i) => s + (a - m) * (q[i] - m), 0)
  return cov / Math.sqrt(p.reduce((s, a) => s + (a - m) ** 2, 0) * q.reduce((s, a) => s + (a - m) ** 2, 0))
}

const equation = ({ slope, intercept }) =>
  `${slope.toFixed(2)}x ${intercept < 0 ? '−' : '+'} ${Math.abs(intercept).toFixed(2)}`
const count = (n) => n.toLocaleString('en-US')
const tau = 'HIPS optical depth *{τ}'
const print = (more = {}) => ({ preset: 'journal', widthMm: COLUMN, ...more })
const ticks = (from, to, step) => grid(from, to, Math.round((to - from) / step)).map((value) => ({ value, label: value.toFixed(step < 1 ? 1 : 0) }))
const panels = (xLabel, list, { publication, ...extra } = {}) => ({ kind: 'panels', version: 1, options: { title: '' }, xLabel, panels: list, ...extra, publication: print(publication) })
const cutGuide = { value: CUT, label: `Cut at *{τ} = ${CUT}`, color: C.cut, dashed: false }

export function build() {
  const data = (name) => read(join(GALLERY, 'public/data', name))
  const linearise = data('hips_linearise/linearise.json')
  const density = data('hips_linearise/improve_density.json')
  const csn = data('hips_linearise/csn.json')
  const checks = data('meetings/optical-checks-20261211.json').tables
  const sites = read(join(GALLERY, 'src/lib/hipsSites.json')).sites
  const soot = read(join(HERE, 'data/jeronimo_soot.json')).filters.map(([x, y]) => ({ x, y }))
  const improve = linearise.improve_ceilings.find((c) => c.population === 'all sites')
  const T = improve.tau_inf
  const a = improve.unsaturated_fabs_over_ec / (AREA * 100)
  const figures = {}
  const values = {}

  // ---------------------------------------------------------------- 1. IMPROVE against thermal EC
  {
    const top = 50
    const { x: gx, y: gy, cells } = density.loading
    const columns = new Map()
    for (const [i, j, n] of cells) {
      if (!columns.has(i)) columns.set(i, [])
      columns.get(i).push([j, n])
    }
    const share = (column, p) => {
      const total = column.reduce((s, [, n]) => s + n, 0)
      let seen = 0
      for (const [j, n] of column.sort((q, r) => q[0] - r[0])) {
        if (seen + n >= p * total) return gy.lower + (j + (p * total - seen) / n) * gy.step
        seen += n
      }
    }
    const band = [...columns].sort((p, q) => p[0] - q[0])
      .map(([i, column]) => ({ x: gx.lower + (i + 0.5) * gx.step, column, n: column.reduce((s, [, n]) => s + n, 0) }))
      .filter((c) => c.n >= 50 && c.x <= top)
      .map((c) => ({ x: c.x, y: share(c.column, 0.5), range: [share(c.column, 0.05), share(c.column, 0.95)] }))
    const strata = linearise.strata.filter((s) => s.population === 'all sites')
    figures['fig-improve'] = panels('Thermal (TOR) EC on the filter (µg)', [{
      label: '', yLabel: tau, unit: '', domain: [0, 2], references: [cutGuide],
      series: [
        { name: 'Filters', band: 'middle 90 %', bandOnly: true, color: C.data, points: band },
        { name: 'Proportional, as on light filters', color: C.line, dashed: true, points: ray(a, top, 2) },
        { name: `Fitted curve, ceiling ${T.toFixed(2)}`, color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, a, T), 0, top, 2) },
        { name: `Medians of ${strata.length} loading groups`, color: C.ink, marksOnly: true, points: byX(strata.map((s) => ({ x: s.loading_ug, y: s.tau }))) },
      ],
    }], { domain: [0, top], ticks: ticks(0, top, 10), publication: { aspect: { mode: 'panel', ratio: 1.2 } } })
    Object.assign(values, {
      improve_n: count(improve.samples), improve_sites: improve.sites, improve_groups: strata.length,
      tau_inf: T.toFixed(2), tau_inf_ci: `${improve.tau_inf_lo.toFixed(2)}, ${improve.tau_inf_hi.toFixed(2)}`,
      mac0: improve.unsaturated_fabs_over_ec.toFixed(1), a: a.toFixed(4),
      mac_dark: strata.at(-1).fabs_over_ec.toFixed(1), lost_at_cut: Math.round((100 * CUT) / T),
    })
  }

  // ---------------------------------------------------------------- 2. CSN against IMPROVE, no thermal EC
  {
    const all = csn.sets.find((s) => s.key === 'all')
    const [constant, ceiling] = all.fits.curve.p
    const points = byX(all.groups.map((g) => ({ x: g.x, y: g.tau, range: [g.x / g.hi, g.x / g.lo] })))
    const top = 3
    figures['fig-csn'] = panels('Optical depth expected from CSN on the same day', [{
      label: '', yLabel: `IMPROVE ${tau}`, unit: '', domain: [0, top], references: [cutGuide],
      series: [
        { name: `Fitted curve, ceiling ${ceiling.toFixed(2)}`, color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, constant, ceiling), 0, top, top) },
        { name: 'Groups of paired days', band: '90 % interval', color: C.data, marksOnly: true, points },
      ],
    }], { domain: [0, top], ticks: ticks(0, top, 0.5), publication: { aspect: { mode: 'equal' }, referenceLines: [{ slope: 1, label: '1:1', color: C.line }] } })
    Object.assign(values, {
      csn_pairs: count(all.pairs), csn_tau_inf: ceiling.toFixed(2),
      csn_tau_inf_ci: `${all.fits.curve.lo[1].toFixed(2)}, ${all.fits.curve.hi[1].toFixed(2)}`,
    })
  }

  // ---------------------------------------------------------------- 3. SPARTAN HIPS against the aethalometers
  {
    const e = checks.errors
    const city = (name) => byX(e.id.flatMap((_, i) => (e.city[i] === name && e.model[i] === '1.90' ? [{ x: e.observed[i], y: e.tau[i] }] : [])))
    const right = Math.ceil(Math.max(...city('Addis').map((p) => p.x), ...city('Delhi').map((p) => p.x)) / 20) * 20
    const panel = (name, place) => {
      const points = city(name)
      const fit = fitHyperbola(points)
      const key = name.toLowerCase()
      values[`${key}_aeth_n`] = points.length
      values[`${key}_aeth_tau_inf`] = fit.ceiling.toFixed(2)
      return {
        label: `${place}, *{n} = ${points.length}, ceiling ${fit.ceiling.toFixed(2)}`, yLabel: tau, unit: '', domain: [0, 2], references: [cutGuide],
        series: [
          { name: 'Filters', color: C.data, marksOnly: true, points },
          { name: 'Fitted curve', color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, fit.a, fit.ceiling), 0, Math.max(...points.map((p) => p.x)), 2) },
          { name: 'Its slope at zero loading', color: C.line, dashed: true, points: ray(fit.a, right, 2) },
        ],
      }
    }
    figures['fig-aethalometer'] = panels('Aethalometer BC (880 nm) on the filter (µg)', [panel('Addis', 'Addis Ababa'), panel('Delhi', 'Delhi')], {
      domain: [0, right], ticks: ticks(0, right, 20), publication: { aspect: { mode: 'panel', ratio: 1.5 }, panelLabel: '(a)', legend: 'top', markerSizePt: 2.6 },
    })
  }

  // ---------------------------------------------------------------- 4. Flame soot is a straight line
  {
    const line = seriesFit({ points: soot.map((p) => [p.x, p.y]), fit: { method: 'origin' } })
    const perArea = a * AREA
    const right = 25
    figures['fig-soot'] = panels('Thermal (TOR) EC (µg cm^{-2})', [{
      label: '', yLabel: tau, unit: '', domain: [0, 3],
      series: [
        { name: `${soot.length} flame-soot filters`, color: C.ink, marksOnly: true, points: soot },
        { name: 'Line through zero', color: C.line, dashed: true, points: ray(line.slope, right, 3) },
        { name: 'IMPROVE curve', color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, perArea, T), 0, right, 3) },
      ],
    }], { domain: [0, right], ticks: ticks(0, right, 5), publication: { aspect: { mode: 'panel', ratio: 1.2 } } })
    Object.assign(values, { soot_slope: line.slope.toFixed(3), soot_rmse: line.rmse.toFixed(3), deposit_area: AREA })
    Object.assign(values, {
      soot_n: soot.length, soot_min: soot[0].y.toFixed(2), soot_max: soot.at(-1).y.toFixed(2),
      soot_mac_light: ((100 * soot[0].y) / soot[0].x).toFixed(1), soot_mac_dark: ((100 * soot.at(-1).y) / soot.at(-1).x).toFixed(1),
    })
  }

  // ---------------------------------------------------------------- 5. The extra bend against sulfate share
  {
    const s = checks.site_points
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
        view: 'scatter', width: 900, height: 700, legend: 'bottom', title: '', xLabel: 'Median sulfate share of PM_{2.5} (%)', yLabel: 'Measured minus predicted exponent *{b}',
        xMin: 0, xMax: 50, xStep: 10, yMin: -0.4, yMax: 0.2, yStep: 0.1,
      },
      publication: print({ aspect: { mode: 'panel', ratio: 1.2 }, legend: 'inside-bottom-right', markerSizePt: 4.5, referenceLines: [{ slope: 0, label: 'As predicted', color: C.line }] }),
    }
    Object.assign(values, { sulfate_sites: rows.length, sulfate_rho: rho(rows), sulfate_rho_without: rho(rows.filter((r) => !low.includes(r.site))) })
  }

  // ---------------------------------------------------------------- 6. SPARTAN sites by darkness
  {
    const ranked = [...sites].sort((p, q) => q.median_tau - p.median_tau)
    const past = ranked.filter((s) => s.median_tau > CUT)
    // The lightest site is first, so that the label of the cut stands beside the short bars and not on the long ones.
    const rows = [...ranked].reverse()
    const bars = (name, color, keep) => ({ name, color, points: rows.flatMap((s, i) => (keep(s) ? [[i, s.median_tau]] : [])) })
    figures['fig-sites'] = {
      kind: 'xy', version: 1,
      series: [bars('Median at or below the cut', C.light, (s) => s.median_tau <= CUT), bars('Median past the cut', C.dark, (s) => s.median_tau > CUT)],
      options: {
        view: 'bar', horizontal: true, stacked: true, width: 900, height: 1200, legend: 'bottom', title: '', yLabel: `Median ${tau}`,
        yMin: 0, yMax: 1, yStep: 0.2, categories: rows.map((s) => `${s.site.split(',')[0]} (${s.filters})`),
        annotations: [{ axis: 'y', value: CUT, label: `Cut at *{τ} = ${CUT}` }],
      },
      publication: print({ heightMm: 135, legend: 'top' }),
    }
    const under = past.map((s) => s.median_tau / T)
    Object.assign(values, {
      spartan_sites: ranked.length, sites_past: past.length, darkest: ranked.slice(0, 5).map((s) => s.site.split(',')[0]).join(', ').replace(/, ([^,]*)$/, ' and $1'),
      addis_tau: ranked[0].median_tau.toFixed(2), addis_under: Math.round(100 * under[0]),
    })
  }

  // ---------------------------------------------------------------- 7. Addis before and after
  {
    const filters = linearise.filters.map((f) => ({ ...f, ec: f.ftir ?? f.ftir_all }))
    const before = byX(filters.map((f) => ({ x: f.hips_bc, y: f.ec })))
    const after = byX(filters.map((f) => ({ x: f.hips_bc / (1 - f.tau / T), y: f.ec })))
    // One pair of limits for both panels, so that they can be compared.
    const top = Math.ceil(Math.max(...[...before, ...after].flatMap((p) => [p.x, p.y])) / 5) * 5
    const crossPlot = (state, points, panelLabel) => {
      const series = { name: `${points.length} filters`, color: C.data, marker: 'circle', open: true, points: points.map((p) => [p.x, p.y]), fit: { method: 'deming', lambda: LAMBDA, show: ['method', 'equation', 'r2', 'rmse', 'n'] } }
      return {
        fit: seriesFit(series),
        spec: {
          kind: 'xy', version: 1, series: [series],
          options: { view: 'scatter', width: 900, height: 900, legend: 'none', title: '', xLabel: `HIPS BC, ${state} (µg m^{-3})`, yLabel: 'FTIR EC (µg m^{-3})', xMin: 0, xMax: top, xStep: 5, yMin: 0, yMax: top, yStep: 5 },
          publication: print({ widthMm: 81, aspect: { mode: 'equal' }, panelLabel, markerSizePt: 3, referenceLines: [{ slope: 1, label: '1:1', color: C.line }] }),
        },
      }
    }
    const [p, q] = [crossPlot('as reported', before, '(a)'), crossPlot('corrected', after, '(b)')]
    // Only a scatter chart carries its fit, so the panels are two charts, which build.mjs puts side by side in one file.
    figures['fig-correction'] = { parts: [p.spec, q.spec], gapMm: 3 }
    Object.assign(values, {
      addis_n: filters.length, addis_before: equation(p.fit), addis_after: equation(q.fit), addis_mac: (10 / q.fit.slope).toFixed(1),
      addis_past: Math.round((100 * filters.filter((f) => f.tau > CUT).length) / filters.length),
      addis_tau_min: Math.min(...filters.map((f) => f.tau)).toFixed(2), addis_tau_max: Math.max(...filters.map((f) => f.tau)).toFixed(2),
    })
  }
  return { figures, values }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(build().values)
