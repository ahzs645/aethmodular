/** SPARTAN HIPS against the aethalometers in Addis Ababa and Delhi, and the ceilings they give. */
import { readFileSync } from 'node:fs'

const typed = JSON.parse(readFileSync(new URL('ceiling_typed.json', import.meta.url), 'utf8'))

export function add({ data, C, byX, curve, cutGuide, figures, fitHyperbola, hyperbola, panels, ray, tau, ticks, values }) {
  const e = data('meetings/optical-checks-20261211.json').tables.errors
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
  for (const [key, name] of [['addis', 'addis_aeth'], ['delhi', 'delhi_aeth']])
    if (values[`${key}_aeth_tau_inf`] !== typed[name][0].toFixed(2)) throw new Error(`ceiling_typed.json: ${name} is not the ceiling fitted for the aethalometer figure`)
  const range = (v) => `${v[1].toFixed(2)}, ${v[2].toFixed(2)}`
  Object.assign(values, {
    aeth_offset: typed.addis_aeth_offset[0].toFixed(2), aeth_offset_ci: range(typed.addis_aeth_offset), aeth_at_most: typed.addis_aeth_errors_in_x_at_most.toFixed(2), addis_aeth_ci: range(typed.addis_aeth),
  })
  // Rows for the ceiling figure and table, in the form figures.mjs gives.
  return {
    estimates: [
      ['SPARTAN', 'Addis Ababa, aethalometer', 'Addis Ababa, against the aethalometer', typed.addis_aeth, `At most ${typed.addis_aeth_errors_in_x_at_most} with errors in the aethalometer`],
      ['SPARTAN', 'Same, with an offset', 'Addis Ababa, against the aethalometer with an offset', typed.addis_aeth_offset, ''],
      ['SPARTAN', 'Delhi, aethalometer', 'Delhi, against the aethalometer', typed.delhi_aeth, `${values.delhi_aeth_n} filters`],
    ],
  }
}
