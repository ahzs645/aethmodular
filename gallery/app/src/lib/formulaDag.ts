/**
 * A graph of formulas wired by where each output is used, laid out for the vendored FormulaDAG widget
 * (vendor/wigglystuff/formula-dag.js, drawn by components/FormulaGraph). A port of wigglystuff 0.6.3's Python side
 * (formula_dag.py, tangle_latex.py, _dag_layout.py; MIT): the same checks, colours, rows and crossing-minimised
 * order, so a graph lays out here exactly as it does in a notebook (formulaDag.test.mjs holds a fixture from Python).
 *
 *   formulas: { tau: String.raw`\tau = \frac{x}{1 + x/\tangle{tinf}}`, k: String.raw`k = \frac{1}{1 - \use{tau}/\tangle{tinf}}` }
 *
 * `\use{name}` shows another formula's output symbol and draws an arrow from it; `\tangle{name}` is a number you can
 * drag (configured in `parameters`, shared by every formula); `\note{name}{tex}` hangs a plain-language note on part
 * of a formula. A formula's `fn` computes its value live from the parameters and formulas named in `args`.
 */

export interface Shade { light: string; dark: string }
export type Color = string | Shade

export interface Dimensions {
  label: string
  /** TeX for the input dimensions. @name reads the unit of an argument. */
  inputs: string
  /** Operation above the arrow to the output unit, e.g. a logarithm. */
  via?: string
}

export interface FormulaSpec {
  dimensions?: Dimensions
  /** Output unit and dimensional arithmetic, separate from mathematical TeX. */
  unit?: string
  flow?: string
  limit?: string
  tex: string
  /** what \use{name} renders as; default the left-hand side of the first top-level = */
  symbol?: string
  /** caption under the card; default the name */
  label?: string
  /** the formula's live value, from the parameters and formulas named in `args` */
  fn?: (v: Record<string, number>) => number
  args?: string[]
  digits?: number
  /** push the formula down to at least this row (0 is the top) */
  row?: number
  color?: Color
}

export interface ParameterSpec {
  /** Give a physical input its own unit conversion card before combining it. */
  unitLabel?: string
  unit?: string
  value: number
  min_value?: number
  max_value?: number
  step?: number
  digits?: number
  display?: 'number' | 'symbol'
  symbol?: string
  label?: string
  pixels_per_step?: number
  color?: Color
}

export type NoteSpec = string | { text: string; side?: 'auto' | 'top' | 'bottom'; color?: Color }

export interface Parameter { value: number; min_value: number; max_value: number; step: number; digits: number; display: 'number' | 'symbol'
  symbol: string; label: string; pixels_per_step: number; color: Shade; order: number }
export interface Note { text: string; side: 'auto' | 'top' | 'bottom'; color: Shade; param: string | null; formula: string | null }
export interface Formula { name: string; lhs: string; tex: string; out_note: string | null; inputs: string[]; label: string; symbol: string
  digits: number; has_fn: boolean; color: Shade }

/** the traits the widget reads, as a FormulaDAG would sync them */
export interface FormulaDagState {
  formulas: Formula[]
  layers: string[][]
  routes: string[][]
  parameters: Record<string, Parameter>
  notes: Record<string, Note>
  values: Record<string, number>
  committed_values: Record<string, number>
  outputs: Record<string, number | null>
  committed_outputs: Record<string, number | null>
  output_errors: Record<string, string>
  legend: boolean
  theme: 'auto' | 'light' | 'dark'
  selected: string
  hovered: string
  error: string
  dragging: boolean
  interactive: boolean
}

export interface FormulaDag {
  /** Outside widget state so the vendored layout and its fixture stay portable. */
  units: Record<string, string>
  unitInputs: Record<string, string>
  steps: Record<string, { args: string[]; flow: string; dimensions?: Dimensions; limit?: string }>
  state: FormulaDagState
  edges: [string, string][]
  /** every fn's value at these parameter values; a fn that throws or returns a non-finite number gives null */
  compute(values: Record<string, number>): { outputs: Record<string, number | null>; errors: Record<string, string> }
}

export const DEFAULT_COLORS: Shade[] = [
  { light: '#246bce', dark: '#75a7ff' }, { light: '#b45b1b', dark: '#ffad66' }, { light: '#147a68', dark: '#5ed5bd' },
  { light: '#a23b78', dark: '#f08bc2' }, { light: '#6f5cbd', dark: '#b9a8ff' },
]
/** in a graph, colour means "this came from formula X": producers take these in name order */
export const PRODUCER_COLORS: Shade[] = [...DEFAULT_COLORS,
  { light: '#8a6d00', dark: '#e3c35a' }, { light: '#2f7d32', dark: '#86d38a' }, { light: '#b3262e', dark: '#ff8a8f' }]
export const PARAM_COLOR: Shade = { light: '#25221d', dark: '#f2eee8' }
export const NOTE_COLOR: Shade = { light: '#6b6459', dark: '#b8b0a4' }
/** the \red … \purple macros' shades (lib/katex, styles.css), for a formula's `color` */
export const MATH_COLORS = {
  red: { light: '#a32b20', dark: '#e3796f' }, orange: { light: '#a04f1b', dark: '#df7f42' }, green: { light: '#2b6a4e', dark: '#44a87b' },
  blue: { light: '#1f4acd', dark: '#7793ea' }, purple: { light: '#5932ce', dark: '#9f88e3' },
} satisfies Record<string, Shade>

const USE_RE = /\\use\{([^}]*)\}/g
const TANGLE_RE = /\\tangle\{([A-Za-z][A-Za-z0-9_-]*)\}/g
const NOTE_RE = /\\note\{([A-Za-z][A-Za-z0-9_-]*)\}/g
const NAME_RE = /^[A-Za-z][A-Za-z0-9_]*$/
const PARAM_NAME_RE = /^[A-Za-z][A-Za-z0-9_-]*$/
/** waypoint ids start with "!" so they never equal a formula name */
export const WAYPOINT = '!wdag_wp'

const all = (re: RegExp, s: string) => [...s.matchAll(re)].map((m) => m[1])
const uniqSorted = (xs: Iterable<string>) => [...new Set(xs)].sort()

/** split `tex` at its first = outside any {…} group into [lhs, rest]; null when there is none or the lhs is blank */
export function splitLhs(tex: string): [string, string] | null {
  let depth = 0
  for (let i = 0; i < tex.length; i++) {
    const ch = tex[i], prev = i > 0 ? tex[i - 1] : ''
    if (ch === '{' && prev !== '\\') depth++
    else if (ch === '}' && prev !== '\\') depth--
    else if (ch === '=' && depth === 0) {
      const lhs = tex.slice(0, i).trim()
      return lhs ? [lhs, tex.slice(i + 1)] : null
    }
  }
  return null
}

/** the index of the } closing the group that opens at `open` (or the last index scanned) */
function groupEnd(tex: string, open: number): number {
  let depth = 0, i = open
  for (; i < tex.length; i++) {
    if (tex[i] === '{' && tex[i - 1] !== '\\') depth++
    else if (tex[i] === '}' && tex[i - 1] !== '\\') { depth--; if (depth === 0) break }
  }
  return Math.min(i, tex.length - 1)
}

/** unwrap every \note{name}{body} to its body */
export function stripNotes(tex: string): string {
  for (;;) {
    const m = new RegExp(NOTE_RE.source).exec(tex)
    if (!m) return tex
    const end = m.index + m[0].length
    if (tex[end] !== '{') return tex
    const i = groupEnd(tex, end)
    tex = tex.slice(0, m.index) + tex.slice(end + 1, i) + tex.slice(i + 1)
  }
}

/** `name` when `tex` is exactly one \note{name}{…}, else null */
export function wholeNote(tex: string): string | null {
  tex = tex.trim()
  const m = new RegExp('^' + NOTE_RE.source).exec(tex)
  if (!m || tex[m[0].length] !== '{') return null
  return stripNotes(tex) === tex.slice(m[0].length + 1, -1) ? m[1] : null
}

/** one cycle (first name repeated at the end), or null */
export function findCycle(names: string[], edges: [string, string][]): string[] | null {
  const children: Record<string, string[]> = Object.fromEntries(names.map((n) => [n, []]))
  for (const [s, d] of edges) children[s].push(d)
  const state: Record<string, 1 | 2> = {}
  const stack: string[] = []
  const visit = (n: string): string[] | null => {
    state[n] = 1
    stack.push(n)
    for (const c of children[n]) {
      if (state[c] === 1) return [...stack.slice(stack.indexOf(c)), c]
      if (!(c in state)) { const found = visit(c); if (found) return found }
    }
    stack.pop()
    state[n] = 2
    return null
  }
  for (const n of names) if (!(n in state)) { const found = visit(n); if (found) return found }
  return null
}

/** each formula's row: one below the deepest formula it uses, and at least its own `row` */
export function formulaRows(names: string[], edges: [string, string][], minRows: Record<string, number>): Record<string, number> {
  const parents: Record<string, string[]> = Object.fromEntries(names.map((n) => [n, []]))
  for (const [s, d] of edges) parents[d].push(s)
  const rows: Record<string, number> = {}
  const rowOf = (n: string): number => {
    if (!(n in rows)) rows[n] = Math.max(minRows[n] ?? 0, 1 + Math.max(-1, ...parents[n].map(rowOf)))
    return rows[n]
  }
  names.forEach(rowOf)
  return rows
}

/** permutations in itertools order (lexicographic by position), so ties break as in Python */
function* permutations<T>(items: T[]): Generator<T[]> {
  const n = items.length
  const idx = items.map((_, i) => i)
  yield idx.map((i) => items[i])
  for (;;) {
    let i = n - 2
    while (i >= 0 && idx[i] > idx[i + 1]) i--
    if (i < 0) return
    let j = n - 1
    while (idx[j] < idx[i]) j--
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
    for (let a = i + 1, b = n - 1; a < b; a++, b--) [idx[a], idx[b]] = [idx[b], idx[a]]
    yield idx.map((k) => items[k])
  }
}

/**
 * Order each layer to cut crossings, and split every edge spanning more than one layer with waypoints (lanes kept
 * empty for its arrow). Returns the layers (index = row) and one route [u, …waypoints, v] per edge.
 */
export function orderAndRoute(order: string[], columns: Record<string, number>, edges: [string, string][], sweeps = 8, bruteCap = 6) {
  const maxCol = Math.max(0, ...Object.values(columns))
  const layers: string[][] = Array.from({ length: maxCol + 1 }, () => [])
  for (const n of order) layers[columns[n]].push(n)
  const segChildren = new Map<string, string[]>()
  const push = (k: string, v: string) => { const l = segChildren.get(k); if (l) l.push(v); else segChildren.set(k, [v]) }
  const routes: string[][] = []
  let dummies = 0
  for (const [u, v] of edges) {
    let prev = u
    const chain = [u]
    for (let c = columns[u] + 1; c < columns[v]; c++) {
      const d = `${WAYPOINT}${dummies++}`
      layers[c].push(d)
      push(prev, d)
      prev = d
      chain.push(d)
    }
    push(prev, v)
    chain.push(v)
    routes.push(chain)
  }
  const crossings = (upper: string[], lower: string[]) => {
    const posL = new Map(lower.map((n, i) => [n, i]))
    const seg: [number, number][] = []
    upper.forEach((n, i) => { for (const c of segChildren.get(n) ?? []) { const j = posL.get(c); if (j != null) seg.push([i, j]) } })
    let count = 0
    for (let a = 0; a < seg.length; a++) for (let b = a + 1; b < seg.length; b++) if ((seg[a][0] - seg[b][0]) * (seg[a][1] - seg[b][1]) < 0) count++
    return count
  }
  const best = (layer: string[], score: (p: string[]) => number) => {
    let top: string[] = layer, low = Infinity
    for (const p of permutations(layer)) { const s = score(p); if (s < low) { low = s; top = p } }
    return top
  }
  for (let s = 0; s < sweeps; s++) {
    for (let c = 1; c <= maxCol; c++) if (layers[c].length <= bruteCap) layers[c] = best(layers[c], (p) => crossings(layers[c - 1], p))
    for (let c = maxCol - 1; c >= 0; c--) if (layers[c].length <= bruteCap) layers[c] = best(layers[c], (p) => crossings(p, layers[c + 1]))
  }
  return { layers, routes }
}

function shade(value: Color | undefined, fallback: Shade, what: string): Shade {
  if (value == null) return { ...fallback }
  if (typeof value === 'string' && value.trim()) return { light: value, dark: value }
  if (typeof value === 'object' && value.light && value.dark) return { light: value.light, dark: value.dark }
  throw new Error(`${what} color must be a CSS color string or a light/dark pair.`)
}

const finite = (v: unknown, what: string) => {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`${what} must be a finite number.`)
  return v
}

function normalizeParameters(raw: Record<string, ParameterSpec>): Record<string, Parameter> {
  const out: Record<string, Parameter> = {}
  Object.entries(raw).forEach(([name, p], order) => {
    if (!PARAM_NAME_RE.test(name)) throw new Error(`parameter ${name} must start with a letter and hold only letters, numbers, _ or -.`)
    const value = finite(p.value, `parameter ${name} value`)
    const min_value = finite(p.min_value ?? -100, `parameter ${name} min_value`), max_value = finite(p.max_value ?? 100, `parameter ${name} max_value`)
    const step = finite(p.step ?? 1, `parameter ${name} step`)
    if (min_value >= max_value) throw new Error(`parameter ${name} min_value must be less than max_value.`)
    if (step <= 0) throw new Error(`parameter ${name} step must be positive.`)
    if (value < min_value || value > max_value) throw new Error(`parameter ${name} value must be between min_value and max_value.`)
    out[name] = { value, min_value, max_value, step, digits: p.digits ?? 1, display: p.display ?? 'number', symbol: p.symbol ?? name,
      label: p.label ?? `parameter ${name}`, pixels_per_step: p.pixels_per_step ?? 7, color: shade(p.color, PARAM_COLOR, `parameter ${name}`), order }
  })
  return out
}

function normalizeNotes(raw: Record<string, NoteSpec>, allTex: string, params: Record<string, Parameter>, specs: { name: string; tex: string }[]) {
  const out: Record<string, Note> = {}
  for (const [name, r] of Object.entries(raw)) {
    const n = typeof r === 'string' ? { text: r } : r
    if (!n.text?.trim()) throw new Error(`note ${name} text must be a non-empty string.`)
    const esc = name.replace(/[.*+?^${}()|[\]\\-]/g, '\\$&')
    const wrapped = new RegExp(String.raw`\\note\{${esc}\}\{\s*\\tangle\{([A-Za-z][A-Za-z0-9_-]*)\}\s*\}`).exec(allTex)
    const param = wrapped && wrapped[1] in params ? wrapped[1] : null
    const color = n.color != null ? shade(n.color, NOTE_COLOR, `note ${name}`) : param != null ? { ...params[param].color } : { ...NOTE_COLOR }
    const homes = specs.filter((s) => all(NOTE_RE, s.tex).includes(name)).map((s) => s.name)
    if (homes.length > 1) throw new Error(`note ${name} is marked in more than one formula: ${homes.join(', ')}`)
    out[name] = { text: n.text, side: n.side ?? 'auto', color, param, formula: homes[0] ?? null }
  }
  return out
}

export function formulaDag(formulas: Record<string, string | FormulaSpec>, parameters: Record<string, ParameterSpec> = {},
  notes: Record<string, NoteSpec> = {}, options: { legend?: boolean; theme?: 'auto' | 'light' | 'dark' } = {}): FormulaDag {
  const specs = Object.entries(formulas).map(([name, raw]) => {
    if (!NAME_RE.test(name)) throw new Error(`formula name ${name} must start with a letter and hold only letters, numbers or _.`)
    const f: FormulaSpec = typeof raw === 'string' ? { tex: raw } : raw
    if (!f.tex?.trim()) throw new Error(`formula ${name} needs non-empty tex.`)
    const split = splitLhs(f.tex)
    if (f.fn && !f.args) throw new Error(`formula ${name} fn needs its args.`)
    return { name, tex: f.tex, symbol: f.symbol ?? (split ? stripNotes(split[0]) : String.raw`\mathrm{${name}}`), label: f.label ?? name,
      fn: f.fn ?? null, args: f.args ?? [], digits: f.digits ?? 3, row: f.row ?? 0, color: f.color == null ? null : shade(f.color, PARAM_COLOR, `formula ${name}`) }
  })
  if (!specs.length) throw new Error('formulas must not be empty.')
  const names = specs.map((s) => s.name)
  const edges: [string, string][] = []
  for (const s of specs) for (const used of all(USE_RE, s.tex)) {
    if (used === s.name) throw new Error(`formula ${used} cannot \\use itself.`)
    if (!names.includes(used)) throw new Error(`formula ${s.name} uses unknown formula ${used}.`)
    if (!edges.some(([a, b]) => a === used && b === s.name)) edges.push([used, s.name])
  }
  const cycle = findCycle(names, edges)
  if (cycle) throw new Error(`formulas must not form a cycle: ${cycle.join(' -> ')}`)

  const allTex = specs.map((s) => s.tex).join('\n')
  const params = normalizeParameters(parameters)
  const markers = new Set(all(TANGLE_RE, allTex))
  const missing = uniqSorted([...markers].filter((m) => !(m in params))), unused = uniqSorted(Object.keys(params).filter((p) => !markers.has(p)))
  if (missing.length) throw new Error(`missing configuration for parameter marker(s): ${missing.join(', ')}`)
  if (unused.length) throw new Error(`parameter configuration not referenced by any formula: ${unused.join(', ')}`)
  const normNotes = normalizeNotes(notes, allTex, params, specs)
  const noteMarkers = new Set(all(NOTE_RE, allTex))
  const missingNotes = uniqSorted([...noteMarkers].filter((m) => !(m in normNotes))), unusedNotes = uniqSorted(Object.keys(normNotes).filter((n) => !noteMarkers.has(n)))
  if (missingNotes.length) throw new Error(`missing note for marker(s): ${missingNotes.join(', ')}`)
  if (unusedNotes.length) throw new Error(`note(s) not referenced by any formula: ${unusedNotes.join(', ')}`)

  // fn arguments: parameters or formulas, no cycles; a formula's inputs are the parameters it reads, followed through formulas
  const fns = new Map(specs.filter((s) => s.fn).map((s) => [s.name, s]))
  for (const s of fns.values()) for (const a of s.args) {
    const known = Number(a in params) + Number(names.includes(a))
    if (known === 2) throw new Error(`formula ${s.name} fn argument ${a} is both a parameter and a formula name; rename one.`)
    if (known === 0) throw new Error(`formula ${s.name} fn argument ${a} is not a parameter or formula name.`)
  }
  const fnCycle = findCycle([...names].sort(), [...fns.values()].flatMap((s) => s.args.filter((a) => names.includes(a)).map((a) => [a, s.name] as [string, string])))
  if (fnCycle) throw new Error(`formula fns must not form a cycle: ${fnCycle.join(' -> ')}`)
  const inputsOf = new Map<string, Set<string>>()
  const collect = (name: string): Set<string> => {
    let found = inputsOf.get(name)
    if (!found) {
      found = new Set()
      inputsOf.set(name, found)
      for (const a of fns.get(name)!.args) {
        if (a in params) found.add(a)
        else if (fns.has(a)) collect(a).forEach((x) => found!.add(x))
      }
    }
    return found
  }
  fns.forEach((_, n) => collect(n))

  const compute = (values: Record<string, number>) => {
    const outputs: Record<string, number | null> = {}, errors: Record<string, string> = {}
    const valueOf = (name: string): number | null => {
      if (!(name in outputs)) {
        const s = fns.get(name)!
        const args: Record<string, number> = {}
        for (const a of s.args) {
          const v = a in values ? values[a] : fns.has(a) ? valueOf(a) : null
          if (v == null) { outputs[name] = null; return null }
          args[a] = v
        }
        try {
          const r = Number(s.fn!(args))
          outputs[name] = Number.isFinite(r) ? r : null
        } catch (e) {
          errors[name] = e instanceof Error ? `${e.name}: ${e.message}` : String(e)
          outputs[name] = null
        }
      }
      return outputs[name]
    }
    fns.forEach((_, n) => valueOf(n))
    return { outputs, errors }
  }

  const values = Object.fromEntries(Object.entries(params).map(([n, p]) => [n, p.value]))
  const { outputs, errors } = compute(values)
  const producers = names.filter((n) => edges.some(([s]) => s === n))
  const colors = Object.fromEntries(producers.map((n, i) => [n, { ...PRODUCER_COLORS[i % PRODUCER_COLORS.length] }]))
  const normalized: Formula[] = specs.map((s) => {
    const split = splitLhs(s.tex)
    const [lhs, body] = split ?? ['', s.tex]
    return { name: s.name, lhs, tex: body, out_note: lhs ? wholeNote(lhs) : null, inputs: [...(inputsOf.get(s.name) ?? [])].sort(), label: s.label,
      symbol: s.symbol, digits: s.digits, has_fn: s.fn != null, color: s.color ?? colors[s.name] ?? { ...PARAM_COLOR } }
  })
  const rows = formulaRows(names, edges, Object.fromEntries(specs.map((s) => [s.name, s.row])))
  const { layers, routes } = orderAndRoute(names, rows, edges)
  return {
    edges,
    unitInputs: Object.fromEntries(Object.entries(parameters).flatMap(([name, p]) => p.unitLabel ? [[name, p.unitLabel]] : [])),
    units: Object.fromEntries([...Object.entries(parameters).map(([name, p]) => [name, p.unit ?? '']),
      ...specs.map(({ name }) => [name, (formulas[name] as FormulaSpec).unit ?? ''])]),
    steps: Object.fromEntries(specs.map(({ name, args }) => {
      const f = formulas[name] as FormulaSpec
      return [name, { args, dimensions: f.dimensions, flow: f.flow ?? '', limit: f.limit }]
    })),
    compute,
    state: { formulas: normalized, layers: layers.filter((l) => l.length), routes, parameters: params, notes: normNotes, values, committed_values: { ...values },
      outputs, committed_outputs: { ...outputs }, output_errors: errors, legend: options.legend ?? true, theme: options.theme ?? 'auto',
      selected: '', hovered: '', error: '', dragging: false, interactive: true },
  }
}
