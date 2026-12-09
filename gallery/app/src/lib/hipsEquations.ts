/**
 * The HIPS equations as graphs (components/FormulaGraph): every formula the gallery uses to read HIPS on a loaded
 * filter, wired by where each quantity is used, with values from the gallery's own model code (lib/hipsLinearise,
 * lib/hipsPattern), so the graph is also a check that the equations written on the pages are the ones the code runs.
 *
 * readingGraph: one filter, from Fabs to BC, read back through our ceiling τ∞ and through White et al.'s (2025)
 * screen α, side by side. curveGraph: the forward curve, from TOR EC on the filter to what HIPS reports, under both
 * deposit models, and the ceiling whose early bend matches White's. hipsEquations.test.mjs holds the reference values.
 */
import { formulaDag, MATH_COLORS, type FormulaDag } from './formulaDag.ts'
import { correction, DEPOSIT_AREA_CM2, underRead } from './hipsLinearise.ts'
import { IMPROVE_HOLES, patternVariance, pixelationLimit, twoZone, twoZoneInverse, WHITE_ALPHA } from './hipsPattern.ts'

const T = String.raw
const r2 = (v: number) => Math.round(v * 100) / 100

const omega = (alpha: number, h: number) => 1 + (alpha - 1) * h

export interface ReadingStart {
  /** the filter's HIPS BC (µg/m³) at `mac`, and its sampled volume (m³) */
  hips_bc: number
  volume_m3: number
  mac: number
  ceiling: number
  area?: number
  alpha?: number
}

export function readingGraph(s: ReadingStart): FormulaDag {
  return formulaDag({
    tau: { tex: T`\tau = \frac{\tangle{fabs}\cdot\tangle{vol}}{100\cdot\tangle{area}}`, label: 'HIPS optical depth of the filter',
      args: ['fabs', 'vol', 'area'], fn: (v) => (v.fabs * v.vol) / (100 * v.area) },
    bc: { tex: T`\mathrm{BC} = \frac{\tangle{fabs}}{\tangle{mac}}`, label: 'HIPS BC, µg/m³', args: ['fabs', 'mac'], fn: (v) => v.fabs / v.mac },
    u: { tex: T`u = \frac{\use{tau}}{\tangle{tinf}}`, label: 'share HIPS under-reads (use ≤ 0.20, caution ≤ 0.30)',
      args: ['tau', 'tinf'], fn: (v) => underRead(v.tau, v.tinf) },
    k: { tex: T`k = \frac{1}{1 - \use{tau}/\tangle{tinf}}`, label: 'our factor (ceiling τ∞)', color: MATH_COLORS.orange,
      args: ['tau', 'tinf'], fn: (v) => correction(v.tau, v.tinf) },
    tlin: { tex: T`\tau_{\mathrm{lin}} = \frac{\use{tau}}{1 - \use{tau}/\tangle{tinf}} = \use{k}\,\use{tau}`, label: 'linearised optical depth',
      args: ['tau', 'k'], fn: (v) => v.k * v.tau },
    bclin: { tex: T`\mathrm{BC}_{\mathrm{lin}} = \use{k}\cdot\use{bc}`, label: 'BC, linearised at τ∞', args: ['k', 'bc'], fn: (v) => v.k * v.bc },
    w: { tex: T`\omega = 1 + (\tangle{alpha} - 1)\,\tangle{h}`, label: 'White: keeps the mean thickness at 1', args: ['alpha', 'h'], fn: (v) => omega(v.alpha, v.h) },
    xw: { tex: T`x = \text{root of}\;\; \use{tau} = -\ln\!\left[h\,e^{-\alpha x/\use{w}} + (1-h)\,e^{-x/\use{w}}\right]`, symbol: 'x',
      label: 'White Eq. 15, solved for the even-deposit depth', args: ['tau', 'alpha', 'h'], fn: (v) => twoZoneInverse(v.tau, v.alpha, v.h) },
    kw: { tex: T`k_W = \frac{\use{xw}}{\use{tau}}`, label: 'White’s factor (screen α)', color: MATH_COLORS.purple, args: ['xw', 'tau'], fn: (v) => v.xw / v.tau },
    bcw: { tex: T`\mathrm{BC}_W = \use{kw}\cdot\use{bc}`, label: 'BC, corrected on White’s screen', args: ['kw', 'bc'], fn: (v) => v.kw * v.bc },
  }, {
    fabs: { value: Math.round(s.hips_bc * s.mac * 10) / 10, min_value: 0, max_value: 200, step: 0.5, digits: 1, symbol: T`F_{\mathrm{abs}}`, label: 'HIPS Fabs, Mm⁻¹' },
    vol: { value: r2(s.volume_m3), min_value: 1, max_value: 40, step: 0.1, digits: 2, symbol: 'V', label: 'sampled volume, m³' },
    area: { value: s.area ?? DEPOSIT_AREA_CM2, min_value: 2, max_value: 4, step: 0.01, digits: 2, symbol: 'A', label: 'deposit area, cm²' },
    mac: { value: s.mac, min_value: 4, max_value: 20, step: 0.1, digits: 1, symbol: T`\mathrm{MAC}`, label: 'MAC, m²/g' },
    tinf: { value: r2(s.ceiling), min_value: 1, max_value: 4, step: 0.01, digits: 2, symbol: T`\tau_\infty`, label: 'our ceiling' },
    alpha: { value: s.alpha ?? WHITE_ALPHA, min_value: 1, max_value: 60, step: 0.5, digits: 1, symbol: T`\alpha`, label: 'White’s screen contrast' },
    h: { value: IMPROVE_HOLES, min_value: 0.3, max_value: 0.9, step: 0.001, digits: 3, symbol: 'h', label: 'screen hole share (IMPROVE 0.638)' },
  })
}

export interface CurveStart {
  /** absorption per µg of EC on light filters (µg⁻¹) and the deposit area it was read on (cm²) */
  a_per_ug: number
  area: number
  ceiling: number
  mec?: number
  alpha?: number
}

export function curveGraph(s: CurveStart): FormulaDag {
  return formulaDag({
    a: { tex: T`a = \frac{\tangle{sigma}}{100\cdot\tangle{area}}`, label: 'absorption per µg EC on light filters, µg⁻¹', digits: 4,
      args: ['sigma', 'area'], fn: (v) => v.sigma / (100 * v.area) },
    x: { tex: T`x = \use{a}\,\tangle{mec}`, label: 'optical depth if every µg read alike', args: ['a', 'mec'], fn: (v) => v.a * v.mec },
    tau: { tex: T`\tau = \use{x} \,/\, (1 + \use{x}/\tangle{tinf})`, label: 'what HIPS reports (our curve)', color: MATH_COLORS.orange,
      args: ['x', 'tinf'], fn: (v) => v.x / (1 + v.x / v.tinf) },
    tauw: { tex: T`\tau_W = -\ln\!\left[h\,e^{-\alpha \use{x}/\omega} + (1-h)\,e^{-\use{x}/\omega}\right]`, label: 'what HIPS reports (White’s screen)',
      color: MATH_COLORS.purple, args: ['x', 'alpha', 'h'], fn: (v) => twoZone(v.x, v.alpha, v.h) },
    vc: { tex: T`\sigma^2_c = \frac{2}{\tangle{tinf}}`, label: 'early bend of our curve (thickness variance)', args: ['tinf'], fn: (v) => 2 / v.tinf },
    vw: { tex: T`\sigma^2_W = \frac{\tangle{h}(1-h)(\tangle{alpha}-1)^2}{\omega^2}`, label: 'early bend of White’s screen',
      args: ['alpha', 'h'], fn: (v) => patternVariance(v.alpha, v.h) },
    teq: { tex: T`\tau_\infty^{\,\mathrm{eq}} = \frac{2}{\use{vw}}`, label: 'the ceiling with White’s early bend', args: ['vw'], fn: (v) => 2 / v.vw },
    pix: { tex: T`\tau_{\mathrm{pix}} = -\ln(1 - \tangle{h})`, label: 'White as α → ∞: HIPS cannot pass this', args: ['h'], fn: (v) => pixelationLimit(v.h) },
  }, {
    sigma: { value: Math.round(s.a_per_ug * 100 * s.area * 10) / 10, min_value: 8, max_value: 18, step: 0.1, digits: 1, symbol: T`\sigma_{\mathrm{abs}}`, label: 'Fabs ÷ EC on light filters, m²/g' },
    area: { value: s.area, min_value: 2, max_value: 4, step: 0.01, digits: 2, symbol: 'A', label: 'deposit area, cm²' },
    mec: { value: s.mec ?? 40, min_value: 0, max_value: 150, step: 1, digits: 0, symbol: T`L`, label: 'TOR EC on the filter, µg' },
    tinf: { value: r2(s.ceiling), min_value: 1, max_value: 6, step: 0.01, digits: 2, symbol: T`\tau_\infty`, label: 'our ceiling' },
    alpha: { value: s.alpha ?? WHITE_ALPHA, min_value: 1, max_value: 60, step: 0.5, digits: 1, symbol: T`\alpha`, display: 'symbol', label: 'White’s screen contrast' },
    h: { value: IMPROVE_HOLES, min_value: 0.3, max_value: 0.9, step: 0.001, digits: 3, symbol: 'h', display: 'symbol', label: 'screen hole share' },
  })
}
