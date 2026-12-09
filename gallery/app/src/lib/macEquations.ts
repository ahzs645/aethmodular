/**
 * Why the MAC moves the Deming slope, as a graph (components/FormulaGraph). HIPS BC is Fabs ÷ MAC, so a MAC rescales
 * the x axis of FTIR EC on HIPS BC and every sum built on it. The Deming slope also depends on the error ratio λ, and
 * whether λ moves with MAC² (the closure workflow's convention: pls_transfer.deming_regression, ftir_31, and
 * lib/hipsLinearise macForSlopeOne) or stays put decides whether "the MAC for slope 1" is a property of the data or
 * of the MAC you started from. The graph shows both side by side, from the actual filters' sums.
 * macEquations.test.mjs checks the slope against lib/stats deming().
 */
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
  const n = (v: number, d = 1) => v.toFixed(d)
  return formulaDag({
    sxx: { tex: T`s_{xx} = \frac{${n(sff, 0)}}{\tangle{mac}^2}`, label: 'spread of HIPS BC: Σ(Fabs − mean)² ÷ MAC²', digits: 2, args: ['mac'], fn: (v) => sff / v.mac ** 2 },
    sxy: { tex: T`s_{xy} = \frac{${n(sfy, 0)}}{\tangle{mac}}`, label: 'co-spread with FTIR EC: Σ(Fabs − mean)(EC − mean) ÷ MAC', digits: 2, args: ['mac'], fn: (v) => sfy / v.mac },
    lam: { tex: T`\lambda = \tangle{lam0}\left(\frac{\tangle{mac}}{${n(s.mac0, 0)}}\right)^{2}`, label: 'λ moving with MAC² (the workflow’s convention)', digits: 3,
      args: ['lam0', 'mac'], fn: (v) => v.lam0 * (v.mac / s.mac0) ** 2 },
    beta: { tex: T`\beta = \frac{d + \sqrt{d^2 + 4\,\use{lam}\,\use{sxy}^2}}{2\,\use{sxy}},\; d = ${n(syy, 0)} - \use{lam}\,\use{sxx}`,
      label: 'Deming slope, λ moving with MAC²', color: MATH_COLORS.orange, args: ['sxx', 'sxy', 'lam'], fn: (v) => demingSlope(v.sxx, syy, v.sxy, v.lam) },
    betafix: { tex: T`\beta_{\lambda} = \frac{d + \sqrt{d^2 + 4\cdot\tangle{lam0}\,\use{sxy}^2}}{2\,\use{sxy}},\; d = ${n(syy, 0)} - \tangle{lam0}\cdot\use{sxx}`,
      label: 'Deming slope, λ held at λ₀', color: MATH_COLORS.purple, args: ['sxx', 'sxy', 'lam0'], fn: (v) => demingSlope(v.sxx, syy, v.sxy, v.lam0) },
    mac1: { tex: T`\mathrm{MAC}_1 = \frac{\tangle{mac}}{\use{beta}}`, label: 'MAC for slope 1 (the same at any starting MAC)', args: ['mac', 'beta'], fn: (v) => v.mac / v.beta },
    mac1fix: { tex: T`\mathrm{MAC}_{1,\lambda} = \frac{\tangle{mac}}{\use{betafix}}`, label: 'MAC for slope 1 with λ held (moves with the MAC)', args: ['mac', 'betafix'], fn: (v) => v.mac / v.betafix },
  }, {
    mac: { value: s.mac0, min_value: 4, max_value: 20, step: 0.1, digits: 1, symbol: T`\mathrm{MAC}`, label: 'MAC, m²/g (HIPS BC = Fabs ÷ MAC)' },
    lam0: { value: Math.round(s.lambda0 * 100) / 100, min_value: 0.1, max_value: 20, step: 0.01, digits: 2, symbol: T`\lambda_0`, label: `error ratio λ at MAC ${n(s.mac0, 0)}` },
  })
}
