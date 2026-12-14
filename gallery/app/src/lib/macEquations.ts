/**
 * Why the MAC moves the Deming slope, as a graph (components/FormulaGraph). HIPS BC is Fabs ÷ MAC, so a MAC rescales
 * the x axis of FTIR EC on HIPS BC and every sum built on it. The Deming slope also depends on the error ratio λ, and
 * whether λ moves with MAC² (the closure workflow's convention: pls_transfer.deming_regression, ftir_31, and
 * lib/hipsLinearise macForSlopeOne) or stays put decides whether "the MAC for slope 1" is a property of the data or
 * of the MAC you started from. The graph shows both side by side, from the actual filters' sums.
 * macEquations.test.mjs checks the slope against lib/stats deming().
 */
import { dim } from './formulaUnits.ts'
import { formulaDag, MATH_COLORS, type FormulaDag } from './formulaDag.ts'

const T = String.raw

/** Deming's slope from centred sums, λ = Var(y error) / Var(x error) (lib/stats demingSlopeOf) */
export const demingSlope = (sxx: number, syy: number, sxy: number, lambda: number): number => {
  const d = syy - lambda * sxx
  return (d + Math.sqrt(d * d + 4 * lambda * sxy * sxy)) / (2 * sxy)
}

/** centred sums of Fabs (x, Mm⁻¹) and the reference y over the finite pairs */
export function centredSums(fabs: readonly number[], y: readonly number[]): { n: number; sff: number; syy: number; sfy: number } {
  const xs: number[] = [], ys: number[] = []
  fabs.forEach((x, i) => { if (Number.isFinite(x) && Number.isFinite(y[i])) { xs.push(x); ys.push(y[i]) } })
  const n = xs.length, mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n
  let sff = 0, syy = 0, sfy = 0
  for (let i = 0; i < n; i++) { const dx = xs[i] - mx, dy = ys[i] - my; sff += dx * dx; syy += dy * dy; sfy += dx * dy }
  return { n, sff, syy, sfy }
}

export interface MacStart {
  sums: { sff: number; syy: number; sfy: number }
  /** the MAC the error ratio was set at, and that ratio */
  mac0: number
  lambda0: number
}

export function macGraph(s: MacStart): FormulaDag {
  const { sff, syy, sfy } = s.sums
  const n = (v: number) => String(Number(v.toPrecision(8)))
  return formulaDag({
    sxx: { dimensions: dim('BC variance', T`\left(\frac{\mathrm{Mm}^{-1}}{@mac}\right)^2`),
      unit: '(µg/m³)²', flow: 'Squared absorption ÷ MAC² gives squared concentration.', tex: T`s_{xx} = \frac{${n(sff)}}{\tangle{mac}^2}`, label: 'spread of HIPS BC: Σ(Fabs − mean)² ÷ MAC²', digits: 2, args: ['mac'], fn: (v) => sff / v.mac ** 2 },
    sxy: { dimensions: dim('BC and EC covariance', T`\frac{\mathrm{Mm}^{-1}}{@mac}\times\frac{\mu\mathrm{g}}{\mathrm{m}^3}`),
      unit: '(µg/m³)²', flow: 'Absorption × concentration ÷ MAC gives squared concentration.', tex: T`s_{xy} = \frac{${n(sfy)}}{\tangle{mac}}`, label: 'co-spread with FTIR EC: Σ(Fabs − mean)(EC − mean) ÷ MAC', digits: 2, args: ['mac'], fn: (v) => sfy / v.mac },
    lam: { dimensions: dim('Error ratio', T`@lam0 \times \left(\frac{@mac}{@mac}\right)^2`),
      unit: '1', flow: 'The two MACs cancel, leaving the ratio of error variances.', tex: T`\lambda = \tangle{lam0}\left(\frac{\tangle{mac}}{${n(s.mac0)}}\right)^{2}`, label: 'λ moving with MAC² (the workflow’s convention)', digits: 3,
      args: ['lam0', 'mac'], fn: (v) => v.lam0 * (v.mac / s.mac0) ** 2 },
    beta: { dimensions: dim('Refitted slope', T`\frac{@lam \times @sxx}{@sxy}`),
      unit: '1', flow: 'The numerator and denominator both have units of concentration squared.', tex: T`\beta = \frac{d + \sqrt{d^2 + 4\,\use{lam}\,\use{sxy}^2}}{2\,\use{sxy}},\; d = ${n(syy)} - \use{lam}\,\use{sxx}`,
      label: 'Deming slope, λ moving with MAC²', color: MATH_COLORS.orange, args: ['sxx', 'sxy', 'lam'], fn: (v) => demingSlope(v.sxx, syy, v.sxy, v.lam) },
    betafix: { dimensions: dim('Fixed-ratio slope', T`\frac{@lam0 \times @sxx}{@sxy}`),
      unit: '1', flow: 'Using a fixed error ratio still gives a unitless slope.', tex: T`\beta_{\lambda} = \frac{d + \sqrt{d^2 + 4\cdot\tangle{lam0}\,\use{sxy}^2}}{2\,\use{sxy}},\; d = ${n(syy)} - \tangle{lam0}\cdot\use{sxx}`,
      label: 'Deming slope, λ held at λ₀', color: MATH_COLORS.purple, args: ['sxx', 'sxy', 'lam0'], fn: (v) => demingSlope(v.sxx, syy, v.sxy, v.lam0) },
    mac1: { dimensions: dim('MAC at unit slope', T`\frac{@mac}{@beta}`),
      unit: 'm²/g', flow: 'MAC divided by a unitless slope retains m²/g.', tex: T`\mathrm{MAC}_1 = \frac{\tangle{mac}}{\use{beta}}`, label: 'MAC for slope 1 (the same at any starting MAC)', args: ['mac', 'beta'], fn: (v) => v.mac / v.beta },
    mac1fix: { dimensions: dim('Rescaled MAC', T`\frac{@mac}{@betafix}`),
      unit: 'm²/g', flow: 'MAC divided by a unitless slope retains m²/g. At fixed λ the new slope may differ from 1.', tex: T`\mathrm{MAC}_{\mathrm{step}} = \frac{\tangle{mac}}{\use{betafix}}`, label: 'One rescaling at fixed λ. Refit to check the new slope.', args: ['mac', 'betafix'], fn: (v) => v.mac / v.betafix },
  }, {
    mac: { unit: 'm²/g', value: s.mac0, min_value: 4, max_value: 20, step: 0.1, digits: 1, symbol: T`\mathrm{MAC}`, label: 'MAC, m²/g (HIPS BC = Fabs ÷ MAC)' },
    lam0: { unit: '1', value: Math.round(s.lambda0 * 100) / 100, min_value: 0.1, max_value: 20, step: 0.01, digits: 2, symbol: T`\lambda_0`, label: `error ratio λ at MAC ${n(s.mac0)}` },
  })
}
