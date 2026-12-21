import { useMemo } from 'react'
import { ChartFrame, Note } from '@/components/ChartFrame'
import { Derivation, type DerivationStep } from '@/components/Derivation'
import { fmt } from '@/lib/format'
import { derivationNumbers } from '@/lib/hipsLineariseSteps'
import { useSearchParam } from '@/lib/url'
import type { Ceil, Linearise } from '@/pages/HipsLinearisePage'

const T = String.raw

/** the steps from the IMPROVE curve to the factor, BC and the noise; with the numbers when `d` is given */
export function lineariseSteps(d: ReturnType<typeof derivationNumbers> & { a: number }): DerivationStep[] {
  const t = fmt(d.tau, 3), c = fmt(d.ceiling, 2), r = fmt(d.rest, 3)
  const past = d.past ? T`\tau \ge \tau_\infty:\ \text{no finite value at this ceiling}` : null
  return [
    { title: 'The curve', tex: T`\tau = \frac{aL}{1 + aL/\tau_\infty}`,
      why: 'HIPS reports τ; a proportional reading would be aL, with L the EC on the filter. The IMPROVE fit bends it over to level off at the ceiling τ∞.',
      numbers: T`a = ${fmt(d.a, 4)}\ \mu\text{g}^{-1},\quad \tau_\infty = ${c},\quad \tau = ${t}` },
    { title: 'Clear the fraction', tex: T`\tau\left(1 + \frac{aL}{\tau_\infty}\right) = aL`,
      why: 'Multiply both sides by the denominator.',
      numbers: T`${t}\left(1 + \frac{aL}{${c}}\right) = aL` },
    { title: 'Gather the terms in aL', tex: T`\tau = aL - \frac{\tau}{\tau_\infty}\,aL = aL\left(1 - \frac{\tau}{\tau_\infty}\right)`,
      why: 'Expand, and move both terms in aL to one side: aL is the one unknown.',
      numbers: T`1 - \frac{\tau}{\tau_\infty} = 1 - \frac{${t}}{${c}} = ${r}\quad(\text{HIPS under-reads } ${fmt(100 * d.share, 1)}\,\%)` },
    { title: 'Solve for aL: the linearised τ', tex: T`aL = \frac{\tau}{1 - \tau/\tau_\infty} \equiv \tau_{\mathrm{lin}}`,
      why: 'Divide by (1 − τ/τ∞). This is the optical depth a proportional HIPS would have read; it exists only below the ceiling, τ < τ∞.',
      numbers: past ?? T`\tau_{\mathrm{lin}} = \frac{${t}}{${r}} = ${fmt(d.tauLin, 3)},\qquad L = \frac{\tau_{\mathrm{lin}}}{a} = ${fmt(d.loading, 1)}\ \mu\text{g}` },
    { title: 'The factor', tex: T`k = \frac{\tau_{\mathrm{lin}}}{\tau} = \frac{1}{1 - \tau/\tau_\infty}`,
      why: 'Divide by τ: how many times the measured value to take. It depends on τ/τ∞ alone.',
      numbers: past ?? T`k = \frac{1}{${r}} = ${fmt(d.k, 3)}` },
    { title: 'BC takes the same factor', tex: T`\mathrm{BC} = \frac{100\,A\,\tau}{V\,\mathrm{MAC}}\;\Rightarrow\;\mathrm{BC}_{\mathrm{lin}} = \frac{100\,A\,\tau_{\mathrm{lin}}}{V\,\mathrm{MAC}} = k\cdot\mathrm{BC}`,
      why: 'BC is τ times constants (deposit area A, sampled volume V, MAC), so they cancel in the ratio and BC is linearised by the same k.',
      numbers: past ?? T`\mathrm{BC}_{\mathrm{lin}} = ${fmt(d.k, 3)} \times ${fmt(d.bc, 2)} = ${fmt(d.bcLin, 2)}\ \mu\text{g}/\text{m}^3` },
    { title: 'What it does to noise', tex: T`\frac{d\tau_{\mathrm{lin}}}{d\tau} = \frac{(1 - \tau/\tau_\infty) + \tau/\tau_\infty}{(1 - \tau/\tau_\infty)^2} = \frac{1}{(1 - \tau/\tau_\infty)^2} = k^2`,
      why: 'Differentiate the inverse (quotient rule): an error in τ grows by k² in τ_lin, a relative error by k.',
      numbers: past ?? T`k^2 = ${fmt(d.gain, 2)}:\quad \pm 0.02 \text{ in } \tau \;\to\; \pm ${fmt(0.02 * d.gain, 3)} \text{ in } \tau_{\mathrm{lin}}` },
  ]
}

const STEP_KEYS = ['1', '2', '3', '4', '5', '6', '7'] as const

/**
 * The algebra behind the page's correction, one step at a time (components/Derivation): the IMPROVE curve, its
 * inversion, the factor, BC, and the noise, each with the numbers of the worked example's filter (`hl.filter`) at the
 * page's ceiling. URL: `hl.der` (the step, 1 to 7) and `hl.der.all`.
 */
/**
 * Whether the step-through is shown (Linearise page): folded by default, opened from the Equations dialog on the bend
 * chart (CurveEquation), and kept in the URL so a link opens it.
 */
export function useDerivationOpen(): [boolean, (open: boolean) => void] {
  const [text, setText] = useSearchParam<'0' | '1'>('hl.der.open', '0', ['0', '1'])
  return [text === '1', (open) => {
    setText(open ? '1' : '0')
    // the frame mounts on this render; bring it into view once it is there
    if (open) setTimeout(() => document.getElementById('hl-derivation')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60)
  }]
}

export function LineariseDerivation({ data, ceil }: { data: Linearise; ceil: Ceil }) {
  const [id] = useSearchParam<string>('hl.filter', 'ETAD-0019')
  const [stepText, setStep] = useSearchParam<(typeof STEP_KEYS)[number]>('hl.der', '1', STEP_KEYS)
  const [allText, setAll] = useSearchParam<'0' | '1'>('hl.der.all', '0', ['0', '1'])
  const f = data.filters.find((r) => r.id === id) ?? data.filters[0]
  const c = ceil.ceiling
  const steps = useMemo(() => lineariseSteps({ ...derivationNumbers({ tau: f.tau, ceiling: c, bc: f.hips_bc, a: data.a_per_ug }), a: data.a_per_ug }),
    [f.tau, f.hips_bc, c, data.a_per_ug])
  return (
    <ChartFrame id="hl-derivation" exportable={false} provenance={<>The algebra of <code>lib/hipsLinearise.ts</code> (<code>linearise</code>, <code>correction</code>, <code>noiseGain</code>); each step checked against the one before in <code>lib/hipsLineariseSteps.test.mjs</code>.</>}
      title="From the curve to the factor, one step at a time — inverting the IMPROVE curve"
      subtitle={`Step through the algebra with the buttons, a click on a step, or the arrow keys. Each step has the numbers of ${f.id}, the filter of the worked example, at the page's ceiling τ∞ ${fmt(c, 2)}.`}>
      <Derivation steps={steps} step={Number(stepText) - 1} onStep={(i) => setStep(String(i + 1) as (typeof STEP_KEYS)[number])}
        all={allText === '1'} onAll={(v) => setAll(v ? '1' : '0')} label="Derivation of the HIPS correction factor"
        numbersLabel={<span className="derivation-case">{f.id} at τ∞ {fmt(c, 2)}:</span>} />
      <Note explain>The factor and the noise gain grow without bound as τ nears τ∞; at τ ≥ τ∞ the curve has no inverse and the steps say so.</Note>
    </ChartFrame>
  )
}
