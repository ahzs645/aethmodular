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
const { regression } = await kit('GRAPH_KIT', 'dist/stats.js')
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
  // The error is the root mean square of ln tau, with a solved again at the ceiling asked for.
  return { a: bestA(ceiling), ceiling, error: (t) => Math.sqrt(loss(bestA(t), t) / points.length) }
}

/** A repeatable random number from 0 to 1 (mulberry32), so that a build gives the same intervals every time. */
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Where a function that falls through zero does so, or null outside the range. */
function crossing(f, lo, hi) {
  if (!(f(lo) > 0 && f(hi) < 0)) return null
  for (let i = 0; i < 24; i += 1) {
    const at = (lo + hi) / 2
    if (f(at) > 0) lo = at
    else hi = at
  }
  return (lo + hi) / 2
}

/** The ceiling at which FTIR EC on corrected HIPS BC passes through zero, with a 90 % interval from 2000 resamples of filters. */
function zeroIntercept(filters, intercept) {
  const next = random(20261223)
  const from = Math.max(1.6, 1.01 * Math.max(...filters.map((f) => f.tau)))
  const solve = (some) => crossing((t) => intercept(some, t), from, 12)
  const draws = Array.from({ length: 2000 }, () => solve(filters.map(() => filters[Math.floor(next() * filters.length)]))).filter((v) => v !== null)
  return { at: solve(filters), lo: quantile(draws, 0.05), hi: quantile(draws, 0.95) }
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
        view: 'scatter', width: 900, height: 700, legend: 'bottom', title: '', xLabel: 'Median ammonium sulfate share of PM_{2.5} (%)', yLabel: 'Measured minus predicted exponent *{b}',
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

  // ---------------------------------------------------------------- 8. The ceiling, and every other estimate of it
  const tables = {}
  {
    const periods = data('hips_linearise/improve_periods.json').pooled
    const c = data('hips_linearise/ceiling_checks.json')
    const sweep = data('hips_linearise/improve_groupings.json').sweep
    const typed = read(join(HERE, 'data/ceiling_typed.json'))
    const strata = linearise.strata.filter((s) => s.population === 'all sites').map((s) => ({ x: s.loading_ug, y: s.tau }))
    const fit = fitHyperbola(strata)
    if (Math.abs(fit.ceiling - T) > 0.005) throw new Error(`The fit error is lowest at ${fit.ceiling.toFixed(3)}, not at the published ceiling ${T}`)

    // Addis Ababa: FTIR EC on HIPS BC corrected at a ceiling. The filters are those with the published FTIR EC.
    const addis = linearise.filters.filter((f) => f.ftir !== null)
    const corrected = (f, t) => f.hips_bc / (1 - f.tau / t)
    const pooled = (some, t) => {
      const r = regression(some.map((f) => corrected(f, t)), some.map((f) => f.ftir), { errorsInVariables: true, lambda: LAMBDA })
      return { slope: r.demingSlope, intercept: r.demingIntercept }
    }
    const zero = zeroIntercept(addis, (some, t) => pooled(some, t).intercept)
    // Least squares with one intercept and a slope for each season. Only the sign of the intercept is needed here.
    const seasons = [...new Set(addis.map((f) => f.season))]
    const zeroSeasons = zeroIntercept(addis, (some, t) => seasons.reduce((total, season) => {
      const part = some.filter((f) => f.season === season).map((f) => ({ x: corrected(f, t), y: f.ftir }))
      const sum = (f) => part.reduce((s, p) => s + f(p), 0)
      return part.length ? total + sum((p) => p.y) - (sum((p) => p.x * p.y) * sum((p) => p.x)) / sum((p) => p.x * p.x) : total
    }, 0))

    const of = (r) => [r.tau_inf, r.tau_inf_lo, r.tau_inf_hi]
    const era = (name) => of(linearise.improve_ceilings.find((r) => r.population === name))
    const instrument = (key) => of(c.instruments.find((r) => r.key === key))
    const season = (key) => { const r = periods.find((q) => q.season === key); return [r.tau_inf, 1 / r.bend_hi, 1 / r.bend_lo] }
    const rows = (basis) => sweep.filter((r) => r.basis === basis)
    const own = of(rows('own').find((r) => r.rule === 'count' && r.groups === 17))
    const edges = rows('previous').map((r) => r.tau_inf)
    const { curve: free, curve1: tied } = csn.sets.find((s) => s.key === 'all').fits
    const eiv = of(c.eiv.find((r) => r.key === 'measured_real'))
    const shape = (key) => c.shapes.find((r) => r.key === key)
    if (rows('tau').some((r) => r.tau_inf < 98)) throw new Error('A grouping by HIPS itself now gives a ceiling. The text says that none does.')
    const published = [T, improve.tau_inf_lo, improve.tau_inf_hi]
    // [network, name in the figure (null: table only), name in the table, estimate, what to know about it]
    const estimates = [
      ['IMPROVE', 'Previous sample', 'Groups by the previous sample’s EC, used here', published, 'No error shared with either reading'],
      ['IMPROVE', 'Sample two back', 'Groups by the sample two back', instrument('two_back'), ''],
      ['IMPROVE', 'Sample three back', 'Groups by the sample three back', instrument('three_back'), ''],
      ['IMPROVE', 'Next sample', 'Groups by the next sample', instrument('next'), ''],
      ['IMPROVE', null, `Groups by the previous sample, ${edges.length} choices of edges`, [median(edges)], `Median. The range is ${Math.min(...edges).toFixed(2)} to ${Math.max(...edges).toFixed(2)}`],
      ['IMPROVE', '2005 to 2014', '2005 to 2014', era('2005–2014'), ''],
      ['IMPROVE', '2015 to 2025', '2015 to 2025', era('2015–2025'), ''],
      ['IMPROVE', 'November to June', 'November to June, 2008 to 2025', season('rest'), ''],
      ['IMPROVE', 'July to October', 'July to October, 2008 to 2025', season('fire'), 'The wildfire season'],
      ['IMPROVE', 'Within sites', 'Within sites, each with its own absorption per µg of EC', of(c.within_site), ''],
      ['IMPROVE', 'Errors in both axes', 'Single filters, errors in both axes', eiv, 'Depends on the errors assumed'],
      ['IMPROVE', 'Own EC', '17 equal groups by the filter’s own EC', own, 'Biased low: error in TOR helps to choose the group'],
      ['IMPROVE', null, 'Groups by the filter’s own HIPS $\\tau$', null, 'No ceiling: error in HIPS helps to choose the group and hides the bend'],
      ['IMPROVE', null, 'Another curve: exponential approach', [shape('exponential').ceiling], 'Fits the medians as well. Below the darkest Addis Ababa filters'],
      ['CSN', 'Constant between networks', 'Constant between the networks fitted', [free.p[1], free.lo[1], free.hi[1]], 'Days sorted by TOR EC'],
      ['CSN', 'No constant', 'No constant', [tied.p[0], tied.lo[0], tied.hi[0]], 'Days sorted by TOR EC'],
      ['CSN', 'By the previous filter', 'Constant fitted, days sorted by the previous filter’s EC', typed.csn_previous_filter, ''],
      ['SPARTAN', 'Addis Ababa, aethalometer', 'Addis Ababa, against the aethalometer', typed.addis_aeth, `At most ${typed.addis_aeth_errors_in_x_at_most} with errors in the aethalometer`],
      ['SPARTAN', 'Same, with an offset', 'Addis Ababa, against the aethalometer with an offset', typed.addis_aeth_offset, ''],
      ['SPARTAN', 'Delhi, aethalometer', 'Delhi, against the aethalometer', typed.delhi_aeth, `${values.delhi_aeth_n} filters`],
      ['SPARTAN', 'Addis Ababa, zero intercept', 'Addis Ababa, FTIR EC intercept of zero', [zero.at, zero.lo, zero.hi], `${addis.length} filters. Depends on FTIR EC`],
      ['SPARTAN', 'Same, a slope per season', 'The same, with a slope for each season', [zeroSeasons.at, zeroSeasons.lo, zeroSeasons.hi], 'Ceiling, season and intercept cannot be told apart in Addis Ababa'],
    ]
    for (const [key, name] of [['addis', 'addis_aeth'], ['delhi', 'delhi_aeth']])
      if (values[`${key}_aeth_tau_inf`] !== typed[name][0].toFixed(2)) throw new Error(`data/ceiling_typed.json: ${name} is not the ceiling fitted for the aethalometer figure`)
    const text = ([v, lo, hi]) => [v.toFixed(2), lo === undefined ? '–' : `${lo.toFixed(2)} to ${hi.toFixed(2)}`]
    tables['tab-ceiling'] = ['| Network | Estimate | $\\tau_\\infty$ | 90 % interval | Note |', '|---|---|---|---|---|',
      ...estimates.map(([network, , name, v, note]) => `| ${[network, name, ...(v ? text(v) : ['none', '–']), note || '–'].join(' | ')} |`)].join('\n')

    const sensitivity = [1.9, 2.6]
    const heightMm = 100
    const x = [1, 5]
    const most = 0.16
    const shown = estimates.filter((r) => r[1])
    const at = (r) => shown.length - shown.indexOf(r)
    const looks = { IMPROVE: { color: C.data, marker: 'circle' }, CSN: { color: C.curve, marker: 'square' }, SPARTAN: { color: C.ink, marker: 'diamond' } }
    const set = (name, look, some) => ({ name, ...look, points: some.map(([y, [v]]) => [v, y]), xErrors: some.map(([, [v, lo, hi]]) => [v - lo, hi - v]) })
    figures['fig-ceiling'] = {
      gapMm: 3,
      parts: [
        panels('Ceiling *{τ}_{∞}', [{
          label: '', yLabel: 'Fit error, RMS of ln *{τ}', unit: '', domain: [0, most],
          series: [
            { name: 'Ceiling', band: '90 % interval', bandOnly: true, color: C.data, points: published.slice(1).map((v) => ({ x: v, y: 0, range: [0, most] })) },
            { name: 'Fit error', color: C.curve, lineOnly: true, points: grid(...x, 160).map((t) => ({ x: t, y: fit.error(t) })).filter((p) => p.y <= most) },
            { name: `Lowest, at ${T.toFixed(2)}`, color: C.ink, marksOnly: true, points: [{ x: fit.ceiling, y: fit.error(fit.ceiling) }] },
          ],
        }], { domain: x, ticks: ticks(...x, 1), publication: { widthMm: 62, heightMm: 72, panelLabel: '(a)', legend: 'top' } }),
        {
          kind: 'xy', version: 1,
          series: [
            set('Used here', { color: C.cut, marker: 'triangle' }, [[shown.length + 1, [T, ...sensitivity]]]),
            ...Object.entries(looks).map(([network, look]) => set(network, look, shown.filter((r) => r[0] === network).map((r) => [at(r), r[3]]))),
          ],
          options: {
            view: 'scatter', width: 900, height: 900, legend: 'bottom', title: '', xLabel: 'Ceiling *{τ}_{∞}', xMin: x[0], xMax: x[1], xStep: 1, yMin: 0.2, yMax: shown.length + 3.1,
            yTicks: [...shown.map((r) => ({ value: at(r), label: r[1] })).reverse(), { value: shown.length + 1, label: `Used here, ${sensitivity.map((v) => v.toFixed(1)).join(' to ')}` }],
            annotations: [{ axis: 'x', value: T, label: T.toFixed(2) }],
          },
          publication: print({ widthMm: 100, heightMm, panelLabel: '(b)', legend: 'top' }),
        },
      ],
      // GraphKit cannot shade a range of X in a scatter chart, so build.mjs lays it under the plot.
      shade: [null, { from: sensitivity[0], to: sensitivity[1], axis: x, color: '#e3e3e3' }],
    }
    const shift = (t) => { const r = pooled(addis, t); return equation(r) }
    const range = (v) => `${v[1].toFixed(2)}, ${v[2].toFixed(2)}`
    const f2 = (v) => v.toFixed(2)
    Object.assign(values, {
      ceiling_neighbours: ['two_back', 'three_back', 'next'].map((k) => instrument(k)[0]).sort((p, q) => p - q).filter((_, i) => i !== 1).map(f2).join(' to '),
      ceiling_edges_n: edges.length, ceiling_edges: `${f2(Math.min(...edges))} to ${f2(Math.max(...edges))}`, ceiling_edges_median: f2(median(edges)),
      csn_tied: f2(tied.p[0]), csn_tied_ci: `${f2(tied.lo[0])}, ${f2(tied.hi[0])}`,
      aeth_offset: f2(typed.addis_aeth_offset[0]), aeth_offset_ci: range(typed.addis_aeth_offset), aeth_at_most: f2(typed.addis_aeth_errors_in_x_at_most), addis_aeth_ci: range(typed.addis_aeth),
      zero_n: addis.length, zero_ceiling: f2(zero.at), zero_ceiling_ci: `${f2(zero.lo)}, ${f2(zero.hi)}`, zero_low: shift(sensitivity[0]), zero_high: shift(sensitivity[1]),
      zero_season: f2(zeroSeasons.at), zero_season_ci: `${f2(zeroSeasons.lo)}, ${f2(zeroSeasons.hi)}`,
      ceiling_own: f2(own[0]), ceiling_own_median: f2(median(rows('own').map((r) => r.tau_inf))), ceiling_within: f2(c.within_site.tau_inf), ceiling_eiv: f2(eiv[0]),
      ceiling_early: f2(era('2005–2014')[0]), ceiling_late: f2(era('2015–2025')[0]), ceiling_cool: f2(season('rest')[0]), ceiling_fire: f2(season('fire')[0]),
      ceiling_exponential: f2(shape('exponential').ceiling), darkest_group: f2(c.support.darkest_group_tau), addis_beyond: Math.round(100 * c.support.addis_beyond_darkest_group),
      lost_at_cut_low: Math.round((100 * CUT) / sensitivity[1]), lost_at_cut_high: Math.round((100 * CUT) / sensitivity[0]),
    })
  }
  return { figures, values, tables }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(build().values)
