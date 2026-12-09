import { type ReactNode } from 'react'
import { Toggle } from '@/components/Controls'
import { StepButton } from '@/components/StepButton'
import { Tex } from '@/components/Tex'

/**
 * A derivation the reader steps through (the idea of wigglystuff's FormulaAnimation, without the animation): a list of
 * displayed equations (KaTeX, components/Tex), each with a short title, one line in words on why it follows from the
 * one before, and optionally the same step with one case's numbers in. The steps so far are shown and the current one
 * is highlighted; the steps still to come show only their titles (what is coming), until "Show all".
 *
 * Previous / next buttons (components/StepButton), a click on a step, or the keyboard while the derivation has focus:
 * ← ↑ back, → ↓ forward, Home and End to the first and last step. The page holds `step` (0-based) and `all`, e.g. in
 * the URL (lib/url useSearchParam), so a link opens at the same step.
 */
export interface DerivationStep {
  /** a few words: "Clear the fraction" */
  title: string
  /** the equation, TeX (write it with String.raw) */
  tex: string
  /** one line in plain language: why this follows */
  why: ReactNode
  /** the same step with one case's numbers in, TeX; shown after `numbersLabel` */
  numbers?: string
}

export function Derivation({ steps, step, onStep, all, onAll, label, numbersLabel }: {
  steps: DerivationStep[]
  step: number
  onStep: (i: number) => void
  all: boolean
  onAll: (v: boolean) => void
  /** read by screen readers: what is derived */
  label: string
  /** before each step's numbers: "ETAD-0019 at τ∞ 2.26:" */
  numbersLabel?: ReactNode
}) {
  const n = steps.length
  const i = Math.min(n - 1, Math.max(0, step))
  const go = (j: number) => onStep(Math.min(n - 1, Math.max(0, j)))
  const current = steps[i]
  return <div className="derivation" role="group" aria-label={label} tabIndex={0}
    onKeyDown={(e) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return
      const to = { ArrowLeft: i - 1, ArrowUp: i - 1, ArrowRight: i + 1, ArrowDown: i + 1, Home: 0, End: n - 1 }[e.key]
      if (to == null || (e.target as HTMLElement).closest('input, select, textarea')) return
      e.preventDefault()
      go(to)
    }}>
    <div className="derivation-bar">
      <StepButton dir="prev" label="Previous step" disabled={i === 0} onClick={() => go(i - 1)} />
      <span className="derivation-count" aria-live="polite">Step {i + 1} of {n}: <strong>{current.title}</strong></span>
      <StepButton dir="next" label="Next step" disabled={i === n - 1} onClick={() => go(i + 1)} />
      <Toggle label="Show all steps" checked={all} onChange={onAll} title="Show every step at once; the current one stays highlighted" />
    </div>
    <ol className="derivation-steps">
      {steps.map((s, j) => {
        const state = j === i ? 'is-current' : j < i ? 'is-done' : all ? 'is-ahead is-shown' : 'is-ahead'
        return <li key={j} className={`derivation-step ${state}`} aria-current={j === i ? 'step' : undefined} onClick={() => go(j)}>
          <button type="button" className="derivation-n" aria-label={`Go to step ${j + 1}, ${s.title}`} tabIndex={-1}
            onClick={(e) => { e.stopPropagation(); go(j) }}>{j + 1}</button>
          <div className="derivation-body">
            <div className="derivation-title">{s.title}</div>
            <div className="derivation-detail" aria-hidden={state === 'is-ahead' ? true : undefined}>
              <div className="derivation-math"><Tex display>{s.tex}</Tex></div>
              <p className="derivation-why">{s.why}</p>
              {s.numbers && <p className="derivation-numbers">{numbersLabel}{numbersLabel && ' '}<Tex>{`\\displaystyle ${s.numbers}`}</Tex></p>}
            </div>
          </div>
        </li>
      })}
    </ol>
  </div>
}
