import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Segmented } from './Controls'
import { FormulaSteps } from './FormulaSteps'
import { splitFormulas } from '@/lib/formulaViews'
import { Tex } from '@/components/Tex'
import { useTheme } from '@/lib/colorTheme'
import { formulaBands, type BandRanges, type OutputBand } from '@/lib/formulaBands'
import type { FormulaDag } from '@/lib/formulaDag'
import { createWidgetModel, type WidgetModel } from '@/lib/widgetModel'

/**
 * A graph of formulas (lib/formulaDag lays it out): each formula a card, an arrow from the formula that makes a
 * quantity to every place it is used, numbers you can drag or type (\tangle) and every value downstream following.
 * Hover a formula to light up what it depends on and what depends on it. Drawn by the vendored wigglystuff
 * FormulaDAG front-end (vendor/wigglystuff, MIT), which loads with KaTeX on first use; this component is its kernel:
 * it holds the model and recomputes each formula's value when a number changes, as the Python widget does.
 *
 * `values` pushes numbers in from the page (e.g. the page's ceiling); `onCommit` hears a number the reader set here,
 * once the drag or edit ends, so the page can follow it. A one-formula graph is a single draggable formula.
 *
 * `bands` gives every value its range: each formula that reads a ranged parameter (e.g. `{ tinf: [1.82, 2.70] }`, the
 * ceiling's 90 % interval) is evaluated across that range at the other numbers as they stand (lib/formulaBands), and
 * listed under the graph with its value and [low, high]; `bandsLabel` says what the range is.
 */

type Values = Record<string, number>
type Outputs = Record<string, number | null>

const loadWidget = () => Promise.all([import('@/vendor/wigglystuff/formula-dag.js'), import('@/vendor/wigglystuff/formula-dag.css')]).then(([m]) => m.default)

export function FormulaGraph({ dag, values, onCommit, onValues, legend = true, label, bands, bandsLabel, bandsSummary, reference, overview, unitSummary }: {
  unitSummary?: (values: Values) => ReactNode
  overview?: { label: string; render: (values: Values, edit: (patch: Values) => void) => ReactNode }
  reference?: ReactNode
  dag: FormulaDag
  values?: Values
  onCommit?: (values: Values, outputs: Outputs) => void
  /** every change, live during a drag */
  onValues?: (values: Values, outputs: Outputs) => void
  legend?: boolean
  /** read by screen readers: what the graph shows */
  label?: string
  /** a range for some parameters: every value that depends on them is shown with its range under the graph */
  bands?: BandRanges
  bandsLabel?: ReactNode
  /** the formulas named on the folded ranges' one-line summary (default: all of them); the rest are in the table */
  bandsSummary?: readonly string[]
}) {
  const { graph, standalone } = useMemo(() => splitFormulas(dag), [dag])
  const [chosen, choose] = useState('Connected')
  const options = ['Connected', ...(overview ? [overview.label] : []), 'Separate equations', 'Unit flow', ...(standalone.length ? ['Standalone'] : []), ...(reference ? ['Derivation'] : [])]
  const view = options.includes(chosen) ? chosen : 'Connected'
  const host = useRef<HTMLDivElement>(null)
  const model = useRef<WidgetModel | null>(null)
  const theme = useTheme()
  const [error, setError] = useState('')
  const handlers = useRef({ onCommit, onValues })
  handlers.current = { onCommit, onValues }
  // the numbers as they stand, for the ranges: at most once a frame while a number is dragged
  const [now, setNow] = useState<Values>(dag.state.values)
  const frame = useRef(0)
  const banded = !!bands && Object.keys(bands).length > 0

  useEffect(() => {
    const el = host.current
    if (!el) return
    // Show the symbols in the equations and the numbers in the input chips. Editing a symbol reveals its value.
    const parameters = legend ? Object.fromEntries(Object.entries(graph.parameters).map(([key, p]) => [key, { ...p, display: 'symbol' }])) : graph.parameters
    const m = createWidgetModel({ ...graph, parameters, legend, theme })
    model.current = m
    const recompute = () => {
      const v = m.get('values') as Values
      const { outputs, errors } = dag.compute(v)
      // outside a drag the committed values follow (an edit, the reset button, or the page)
      if (!m.get('dragging')) m.set('committed_values', { ...v })
      m.set('output_errors', errors)
      m.set('outputs', outputs)
      handlers.current.onValues?.(v, outputs)
      if (!frame.current) frame.current = requestAnimationFrame(() => { frame.current = 0; setNow(m.get('values') as Values) })
    }
    const committed = () => {
      const v = m.get('committed_values') as Values
      const { outputs } = dag.compute(v)
      m.set('committed_outputs', outputs)
      handlers.current.onCommit?.(v, outputs)
    }
    m.on('change:values', recompute)
    m.on('change:committed_values', committed)
    m.on('change:error', () => setError(m.get('error') || ''))
    let cleanup: void | (() => void)
    let live = true
    loadWidget().then((w) => (live ? w.render({ model: m, el }) : undefined)).then((c) => { if (live) cleanup = c; else c?.() },
      (e) => { if (live) setError(`The equation graph could not load: ${String(e)}`) })
    setNow(m.get('values') as Values)
    return () => {
      live = false
      cancelAnimationFrame(frame.current)
      frame.current = 0
      cleanup?.()
      m.off()
      el.replaceChildren()
      model.current = null
    }
    // theme and legend follow below without a rebuild
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dag])

  useEffect(() => { model.current?.set('theme', theme) }, [theme])
  useEffect(() => { model.current?.set('legend', legend) }, [legend])

  // numbers from the page: only those that differ, so a page following onCommit does not echo back
  useEffect(() => {
    const m = model.current
    if (!m || !values) return
    const now = m.get('values') as Values
    const next = { ...now }
    let changed = false
    for (const [k, v] of Object.entries(values)) if (k in now && Number.isFinite(v) && now[k] !== v) { next[k] = v; changed = true }
    if (changed && !m.get('dragging')) m.set('values', next)
  }, [values, dag])

  // a fresh `{ tinf: [lo, hi] }` each render is the same range: key the work on its numbers
  const rangeKey = banded ? JSON.stringify(bands) : ''
  const ranged = useMemo(() => (banded ? formulaBands(dag, now, bands!) : {}), [dag, now, rangeKey]) // eslint-disable-line react-hooks/exhaustive-deps

  const edit = (patch: Values) => {
    const m = model.current
    if (m) m.set('values', { ...m.get('values'), ...patch })
  }

  return <div className="formula-graph" role="group" aria-label={label}>
    <div className="eq-options"><Segmented label="View" value={view} options={options} onChange={choose} /></div>
    {view === 'Connected' && <p className="eq-hint">Drag an underlined symbol or edit a value below to recalculate. Hover an equation to trace its connections.{standalone.length > 0 && ` Standalone shows the ${standalone.length} formulas without arrows.`}</p>}
    {view === 'Standalone' && <p className="eq-hint">These formulas use the same inputs but do not feed another equation or read its result.</p>}
    <div ref={host} className="formula-graph-host" hidden={view !== 'Connected'} />
    {view === 'Unit flow' && unitSummary?.(now)}
    {overview && view === overview.label ? overview.render(now, edit) : view === 'Derivation' ? reference : view !== 'Connected' && <FormulaSteps dag={dag} now={now}
      formulas={view === 'Standalone' ? standalone : dag.state.formulas} units={view === 'Unit flow'}
      edit={edit} />}
    {error && <p className="formula-graph-error">{error}</p>}
    {banded && !error && view !== 'Derivation' && <FormulaBands dag={dag} bands={ranged} theme={theme} label={bandsLabel} summary={bandsSummary} />}
  </div>
}

const bandNumber = (v: number | null, digits: number) => (v == null ? '—' : v.toFixed(digits))

/**
 * Each ranged value as a row: its symbol (in its producer's colour, as on the graph), what it is, the value, its range
 * and a small strip with the value's place in the range. A range with samples past the end of a formula (no value,
 * e.g. τ at or past τ∞) is open on that side and says how much of the range has no value. Folded by default: the
 * summary line gives each value and its range, and the table (with what each is and the strips) opens under it.
 */
function FormulaBands({ dag, bands, theme, label, summary }: {
  dag: FormulaDag; bands: Record<string, OutputBand>; theme: 'light' | 'dark'; label?: ReactNode; summary?: readonly string[]
}) {
  const rows = dag.state.formulas.filter((f) => f.name in bands)
  if (!rows.length) return null
  const lead = summary ? rows.filter((f) => summary.includes(f.name)) : rows
  const more = rows.length - lead.length
  const rangeText = (b: OutputBand, digits: number) => (b.lo == null || b.hi == null ? 'no value' : `${bandNumber(b.lo, digits)} – ${bandNumber(b.hi, digits)}`)
  return <details className="formula-bands">
    <summary className="formula-bands-summary"><span className="formula-bands-summary-head">Ranges</span>
      {lead.map((f) => <span key={f.name} className="formula-bands-summary-item">
        <span style={{ color: f.color[theme] }}><Tex>{f.symbol}</Tex></span> {bandNumber(bands[f.name].value, f.digits)} <span className="formula-bands-summary-range">({rangeText(bands[f.name], f.digits)})</span>
      </span>)}
      {more > 0 && <span className="formula-bands-summary-range">and {more} more</span>}
    </summary>
    {label && <p className="formula-bands-caption">{label}</p>}
    <table className="formula-bands-table">
      <thead><tr><th scope="col">Symbol</th><th scope="col">What it is</th><th scope="col" className="num">Now</th><th scope="col" className="num">Range</th><th scope="col" aria-label="Place in the range" /></tr></thead>
      <tbody>{rows.map((f) => {
        const b = bands[f.name], color = f.color[theme]
        const open = b.missing > 0
        const span = b.lo != null && b.hi != null && b.hi > b.lo ? b.hi - b.lo : null
        const at = span != null && b.value != null ? (b.value - b.lo!) / span : null
        const range = rangeText(b, f.digits)
        return <tr key={f.name} title={open ? `${b.missing} of ${b.samples} points in the range have no value (past the end of the formula)` : undefined}>
          <th scope="row" style={{ color }}><Tex>{f.symbol}</Tex></th>
          <td className="formula-bands-label">{f.label}</td>
          <td className="num" style={{ color }}>{bandNumber(b.value, f.digits)}</td>
          <td className="num">{range}{open && b.lo != null && <span className="formula-bands-open"> · none for {Math.round((100 * b.missing) / b.samples)} %</span>}</td>
          <td className="formula-bands-strip" aria-hidden="true">
            {span != null && <span className="formula-bands-track" style={{ ['--band-c' as string]: color }}>
              {at != null && <span className={at < -1e-9 || at > 1 + 1e-9 ? 'formula-bands-dot is-outside' : 'formula-bands-dot'} style={{ left: `${100 * Math.min(1, Math.max(0, at))}%` }} />}
            </span>}
          </td>
        </tr>
      })}</tbody>
    </table>
  </details>
}
