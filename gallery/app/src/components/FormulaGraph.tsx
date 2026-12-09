import { useEffect, useRef, useState } from 'react'
import { useTheme } from '@/lib/colorTheme'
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
 */

type Values = Record<string, number>
type Outputs = Record<string, number | null>

const loadWidget = () => Promise.all([import('@/vendor/wigglystuff/formula-dag.js'), import('@/vendor/wigglystuff/formula-dag.css')]).then(([m]) => m.default)

export function FormulaGraph({ dag, values, onCommit, onValues, legend = true, label }: {
  dag: FormulaDag
  values?: Values
  onCommit?: (values: Values, outputs: Outputs) => void
  /** every change, live during a drag */
  onValues?: (values: Values, outputs: Outputs) => void
  legend?: boolean
  /** read by screen readers: what the graph shows */
  label?: string
}) {
  const host = useRef<HTMLDivElement>(null)
  const model = useRef<WidgetModel | null>(null)
  const theme = useTheme()
  const [error, setError] = useState('')
  const handlers = useRef({ onCommit, onValues })
  handlers.current = { onCommit, onValues }

  useEffect(() => {
    const el = host.current
    if (!el) return
    const m = createWidgetModel({ ...dag.state, legend, theme })
    model.current = m
    const recompute = () => {
      const v = m.get('values') as Values
      const { outputs, errors } = dag.compute(v)
      // outside a drag the committed values follow (an edit, the reset button, or the page)
      if (!m.get('dragging')) m.set('committed_values', { ...v })
      m.set('output_errors', errors)
      m.set('outputs', outputs)
      handlers.current.onValues?.(v, outputs)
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
    return () => {
      live = false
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

  return <div className="formula-graph" role="group" aria-label={label}>
    <div ref={host} className="formula-graph-host" />
    {error && <p className="formula-graph-error">{error}</p>}
  </div>
}
