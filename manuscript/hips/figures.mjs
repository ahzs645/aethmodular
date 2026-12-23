/**
 * The paper's figures as GraphKit specs, and the numbers its text quotes, both computed from the data the gallery
 * publishes. Nothing here is typed in from a plot: change the data, run the build, and the figures and the {{values}}
 * in the sections change together.
 */
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'

const HERE = fileURLToPath(new URL('.', import.meta.url))
const GALLERY = join(HERE, '../../gallery/app')
const read = (path) => JSON.parse(readFileSync(path, 'utf8'))
const AREA = 3.53 // cm2
const CUT = 0.45
const LAMBDA = 2.96 // Deming error-variance ratio, FTIR EC on HIPS BC at MAC 10
const C = { data: '#1f6f8b', curve: '#b5446e', line: '#6b7280', second: '#d08c2c', cut: '#b45309', dark: '#8c2f39' }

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

function deming(points, lambda) {
  const mean = (k) => points.reduce((s, p) => s + p[k], 0) / points.length
  const mx = mean('x'), my = mean('y')
  let xx = 0, yy = 0, xy = 0
  for (const p of points) {
    xx += (p.x - mx) ** 2
    yy += (p.y - my) ** 2
    xy += (p.x - mx) * (p.y - my)
  }
  const d = yy - lambda * xx
  const slope = (d + Math.sqrt(d * d + 4 * lambda * xy * xy)) / (2 * xy)
  return { slope, intercept: my - slope * mx }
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
const panels = (xLabel, list, extra = {}) => ({ kind: 'panels', version: 1, options: { title: '' }, xLabel, panels: list, ...extra })
const cutGuide = { value: CUT, label: 'τ 0.45', color: C.cut }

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
    const top = 48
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
      label: 'HIPS optical depth τ', unit: 'IMPROVE', domain: [0, 1.8], references: [cutGuide],
      series: [
        { name: 'Filters', band: 'middle 90 %', bandOnly: true, color: C.data, points: band },
        { name: 'Proportional, as on light filters', color: C.line, dashed: true, points: [{ x: 0, y: 0 }, { x: top, y: a * top }].filter((p) => p.y <= 1.8) },
        { name: `Fitted curve, ceiling ${T.toFixed(2)}`, color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, a, T), 0, top, 1.8) },
        { name: `Medians of ${strata.length} loading groups`, color: '#193940', marksOnly: true, points: byX(strata.map((s) => ({ x: s.loading_ug, y: s.tau }))) },
      ],
    }], { domain: [0, top], zeroBaseline: true })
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
    const top = 2.8
    figures['fig-csn'] = panels('Optical depth expected from CSN on the same day', [{
      label: 'HIPS optical depth τ', unit: 'IMPROVE', domain: [0, 1.8], references: [cutGuide],
      series: [
        { name: 'One to one', color: C.line, dashed: true, points: [{ x: 0, y: 0 }, { x: 1.8, y: 1.8 }] },
        { name: `Fitted curve, ceiling ${ceiling.toFixed(2)}`, color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, constant, ceiling), 0, top, 1.8) },
        { name: 'Groups of paired days', band: '90 % interval', color: C.data, marksOnly: true, points },
      ],
    }], { domain: [0, top] })
    Object.assign(values, {
      csn_pairs: count(all.pairs), csn_tau_inf: ceiling.toFixed(2),
      csn_tau_inf_ci: `${all.fits.curve.lo[1].toFixed(2)}, ${all.fits.curve.hi[1].toFixed(2)}`,
    })
  }

  // ---------------------------------------------------------------- 3. SPARTAN HIPS against the aethalometers
  {
    const e = checks.errors
    const city = (name) => byX(e.id.flatMap((_, i) => (e.city[i] === name && e.model[i] === '1.90' ? [{ x: e.observed[i], y: e.tau[i] }] : [])))
    const panel = (name, color) => {
      const points = city(name)
      const fit = fitHyperbola(points)
      const key = name.toLowerCase()
      values[`${key}_aeth_n`] = points.length
      values[`${key}_aeth_tau_inf`] = fit.ceiling.toFixed(2)
      return {
        label: name, unit: 'HIPS optical depth τ', domain: [0, 1.8], references: [cutGuide],
        series: [
          { name: `${points.length} filters`, color, marksOnly: true, points },
          { name: `Fitted curve, ceiling ${fit.ceiling.toFixed(2)}`, color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, fit.a, fit.ceiling), 0, Math.max(...points.map((p) => p.x)), 1.8) },
          { name: 'Its slope on light filters', color: C.line, dashed: true, points: curve((x) => fit.a * x, 0, 130, 1.8) },
        ],
      }
    }
    const list = [panel('Addis', C.data), panel('Delhi', C.second)]
    list[0].label = 'Addis Ababa'
    const most = Math.max(...city('Addis').map((p) => p.x), ...city('Delhi').map((p) => p.x))
    const right = Math.ceil(most / 10) * 10
    for (const p of list) for (const s of p.series) s.points = s.points.filter((q) => q.x <= right)
    figures['fig-aethalometer'] = panels('Aethalometer BC (880 nm) on the filter (µg)', list, { domain: [0, right] })
  }

  // ---------------------------------------------------------------- 4. Flame soot is a straight line
  {
    const slope = soot.reduce((s, p) => s + p.x * p.y, 0) / soot.reduce((s, p) => s + p.x * p.x, 0)
    const perArea = a * AREA
    figures['fig-soot'] = panels('Thermal (TOR) EC (µg/cm²)', [{
      label: 'HIPS optical depth τ', unit: 'laboratory flame soot', domain: [0, 3],
      series: [
        { name: 'Straight line through zero', color: C.line, dashed: true, points: [{ x: 0, y: 0 }, { x: 26, y: slope * 26 }] },
        { name: 'IMPROVE curve', color: C.curve, lineOnly: true, points: curve((x) => hyperbola(x, perArea, T), 0, 26, 3) },
        { name: `${soot.length} soot filters`, color: '#193940', marksOnly: true, points: soot },
      ],
    }], { domain: [0, 26] })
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
    const colours = [C.dark, C.second, C.curve]
    figures['fig-sulfate'] = panels('Sulfate, share of PM2.5 (%), median of the site’s filters', [{
      label: 'Exponent, measured less predicted', unit: 'SPARTAN sites', domain: [-0.4, 0.2],
      series: [
        ...low.map((site, i) => ({ name: site, color: colours[i], marksOnly: true, points: rows.filter((r) => r.site === site).map(({ x, y }) => ({ x, y })) })),
        { name: `${rows.length - low.length} other sites`, color: C.data, marksOnly: true, points: byX(rows.filter((r) => !low.includes(r.site)).map(({ x, y, site }) => ({ x, y, note: site }))) },
      ],
    }], { domain: [5, 50] })
    Object.assign(values, { sulfate_sites: rows.length, sulfate_rho: rho(rows), sulfate_rho_without: rho(rows.filter((r) => !low.includes(r.site))) })
  }

  // ---------------------------------------------------------------- 6. SPARTAN sites by darkness
  {
    const ranked = [...sites].sort((p, q) => q.median_tau - p.median_tau)
    const past = ranked.filter((s) => s.median_tau > CUT)
    figures['fig-sites'] = {
      kind: 'xy', version: 1,
      series: [{ name: 'Median τ', color: C.data, points: ranked.map((s, i) => [i, s.median_tau]), colors: ranked.map((s) => (s.median_tau > CUT ? C.dark : C.data)) }],
      options: {
        view: 'bar', horizontal: true, width: 900, height: 760, legend: 'none', title: '', yLabel: 'Median HIPS optical depth τ',
        yMin: 0, yMax: 1, yStep: 0.2, tickLabelSize: 14, axisTitleSize: 16, categories: ranked.map((s) => `${s.site.split(',')[0]} (${s.filters})`),
        annotations: [{ axis: 'y', value: CUT, label: 'τ 0.45' }],
      },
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
    const right = Math.ceil(Math.max(...after.map((p) => p.x)) / 5) * 5
    const top = Math.ceil(Math.max(...before.map((p) => p.y)) / 5) * 5
    const panel = (label, points) => {
      const fit = deming(points, LAMBDA)
      const from = Math.max(0, -fit.intercept / fit.slope)
      return {
        fit,
        spec: {
          label, unit: 'FTIR EC (µg/m³)', domain: [0, top],
          series: [
            { name: 'One to one', color: C.line, dashed: true, points: [{ x: 0, y: 0 }, { x: Math.min(right, top), y: Math.min(right, top) }] },
            { name: `Fit: ${equation(fit)}`, color: C.curve, lineOnly: true, points: curve((x) => fit.slope * x + fit.intercept, from, right, top) },
            { name: `${points.length} filters`, color: C.data, marksOnly: true, points },
          ],
        },
      }
    }
    const [p, q] = [panel('As reported', before), panel('Corrected filter by filter', after)]
    figures['fig-correction'] = panels('HIPS BC (µg/m³, MAC 10 m²/g)', [p.spec, q.spec], { domain: [0, right] })
    Object.assign(values, {
      addis_n: filters.length, addis_before: equation(p.fit), addis_after: equation(q.fit), addis_mac: (10 / q.fit.slope).toFixed(1),
      addis_past: Math.round((100 * filters.filter((f) => f.tau > CUT).length) / filters.length),
      addis_tau_min: Math.min(...filters.map((f) => f.tau)).toFixed(2), addis_tau_max: Math.max(...filters.map((f) => f.tau)).toFixed(2),
    })
  }
  return { figures, values }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(build().values)
