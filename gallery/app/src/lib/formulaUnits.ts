import { formulaDag, orderAndRoute, PRODUCER_COLORS, type Formula, type FormulaDag, type FormulaSpec, type Dimensions } from './formulaDag.ts'
import { splitFormulas } from './formulaViews.ts'

const T = String.raw
const concentration = T`\frac{\mu\mathrm{g}}{\mathrm{m}^3}`
const units: Record<string, string> = {
  '1': T`\mathsf{1}`, 'm³': T`\mathrm{m}^3`, 'cm²': T`\mathrm{cm}^2`, 'Mm⁻¹': T`\mathrm{Mm}^{-1}`,
  'm²/g': T`\frac{\mathrm{m}^2}{\mathrm{g}}`, 'µg': T`\mu\mathrm{g}`, 'µg⁻¹': T`\mu\mathrm{g}^{-1}`,
  'µg/m³': concentration, '(µg/m³)²': T`\left(${concentration}\right)^2`,
  'ATN': T`\mathrm{ATN}`, 'ATN⁻¹': T`\mathrm{ATN}^{-1}`, 'h': T`\mathrm{h}`, 'L/min': T`\frac{\mathrm{L}}{\mathrm{min}}`,
}

// Keep fractions legible below a symbol, including inside a denominator or exponent.
export function quotientUnit(unit: string) {
  return unit.includes('/') ? units[unit]?.replace(/\\frac\b/g, T`\tfrac`) : undefined
}

// Express length in metres and mass in micrograms before cancelling. Carry only the
// resulting unit into later cards. Prefix factors change the value, not the dimension.
const conversions: Record<string, [number, string, string]> = {
  'Mm⁻¹': [-6, T`\mathrm{m}^{-1}`, 'One inverse megametre is 10⁻⁶ inverse metres.'],
  'cm²': [-4, T`\mathrm{m}^2`, 'A centimetre is 10⁻² metres. Squaring the length gives 10⁻⁴ m² per cm².'],
  'm²/g': [-6, T`\frac{\mathrm{m}^2}{\mu\mathrm{g}}`, 'A gram contains a million micrograms. Multiply by 10⁻⁶ to get area per microgram.'],
}

export function dim(label: string, inputs: string, via?: string): Dimensions {
  return { label, inputs, via }
}

// Use the widget's output anchor so the stem starts at the unit *after* the arrow.
// An equality would wrongly suggest, for example, that −ln(1) evaluates to 1.
function result(name: string, unit: string) {
  return T`\htmlData{fdag-out=${name}}{${unit}}`
}

/** A read-only projection of the connected equations, with the original producer
 * colours. A missing unit rule leaves the existing worked view available. */
export function unitGraph(dag: FormulaDag) {
  const { graph } = splitFormulas(dag)
  const specs: Record<string, FormulaSpec> = {}
  const taken = new Set(graph.formulas.map(f => f.color.light))
  const extraColors = PRODUCER_COLORS.filter(color => !taken.has(color.light))
  const sources = new Set(graph.formulas.map(f => f.name))
  const used = new Set(graph.formulas.flatMap(f => dag.steps[f.name].args))
  for (const [name, label] of Object.entries(dag.unitInputs)) {
    if (!used.has(name)) continue
    const u = dag.units[name]
    if (!units[u]) return null
    const conversion = conversions[u]
    const symbol = conversion?.[1] ?? units[u]
    const prefix = conversion ? T`${units[u]}\xrightarrow{\times 10^{${conversion[0]}}}` : ''
    specs[name] = { label, symbol, color: extraColors.shift(), tex: prefix + result(name, symbol),
      flow: conversion?.[2] ?? `The input is already in ${u}. No conversion is needed.` }
    sources.add(name)
  }
  for (const { name, color } of graph.formulas) {
    const { dimensions, args } = dag.steps[name]
    const symbol = units[dag.units[name]]
    if (!dimensions || !symbol) return null
    const refs = new Set<string>()
    const expr = dimensions.inputs.replace(/@(\w+)/g, (_, key) => {
      refs.add(key)
      return sources.has(key) ? T`\use{${key}}` : units[dag.units[key]]
    })
    // Never silently drop a branch or draw a connection absent from the calculation.
    if (args.some(k => !refs.has(k) || !units[dag.units[k]]) || [...refs].some(k => !args.includes(k))) return null
    const arrow = dimensions.via ? T`\xrightarrow{${dimensions.via}}` : T`\to`
    specs[name] = { label: dimensions.label, color, symbol, tex: T`${expr} ${arrow} ${result(name, symbol)}` }
  }
  return formulaDag(specs)
}

// Keep a wide branch from pushing its siblings off the phone screen. Subdivide
// existing rows, then route the same edges through the extra rows.
export function unitLayout(units: Pick<FormulaDag, 'state' | 'edges'>, columns: number) {
  const { state, edges } = units
  const names = state.formulas.map(f => f.name)
  const rows = state.layers.map(layer => layer.filter(id => names.includes(id)))
  if (rows.every(row => row.length <= columns)) return state
  const positions: Record<string, number> = {}
  let start = 0
  for (const row of rows) {
    row.forEach((id, i) => { positions[id] = start + Math.floor(i / columns) })
    start += Math.ceil(row.length / columns)
  }
  return { ...state, ...orderAndRoute(names, positions, edges, 4, 4) }
}

/** Annotate the final symbol (or live value during a drag). Braces keep powers
 * on the quantity instead of turning them into operator limits. */
export function unitAnnotator(dag: FormulaDag) {
  return (body: string, name: string) => {
    const unit = dag.units[name]
    if (!body || !units[unit]) return body
    const ratio = quotientUnit(unit)
    const label = ratio ? T`\left[${ratio}\right]` : T`\rule{0pt}{1.05em}[${units[unit]}]`
    return T`{\underset{\htmlData{fdag-unit=${name}}{\scriptstyle\,${label}\,}}{${body}}}`
  }
}

export function withInlineUnits(mark: ReturnType<typeof unitAnnotator>, formulas: Formula[]) {
  return formulas.map(f => ({
    ...f,
    lhs: mark(f.lhs, f.name),
    tex: f.tex.replace(/\\(?:use|tangle)\{([^}]+)\}/g, (token, key) => mark(token, key)),
  }))
}
