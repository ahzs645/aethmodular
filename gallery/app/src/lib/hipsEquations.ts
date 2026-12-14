/**
 * The HIPS equations as graphs (components/FormulaGraph): every formula the gallery uses to read HIPS on a loaded
 * filter, wired by where each quantity is used, with values from the gallery's own model code (lib/hipsLinearise,
 * lib/hipsPattern), so the graph is also a check that the equations written on the pages are the ones the code runs.
 *
 * readingGraph: one filter, from Fabs to BC, read back through our ceiling τ∞ and through White et al.'s (2025)
 * screen α, side by side. curveGraph: the forward curve, from TOR EC on the filter to what HIPS reports, under both
 * deposit models, and the ceiling whose early bend matches White's. hipsEquations.test.mjs holds the reference values.
 */
import { dim } from './formulaUnits.ts'
import { formulaDag, MATH_COLORS, type FormulaDag } from './formulaDag.ts'
import { correction, DEPOSIT_AREA_CM2, underRead } from './hipsLinearise.ts'
import { curveVariance, IMPROVE_HOLES, omega, patternVariance, pixelationLimit, twoZone, twoZoneInverse, WHITE_ALPHA } from './hipsPattern.ts'

const T = String.raw
export const hipsResponse = (x: number, ceiling: number) => x / (1 + x / ceiling)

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
    tau: { dimensions: dim('Optical depth', T`\frac{@fabs \times @vol}{@area}`),
      unit: '1', flow: 'Mm⁻¹ × m³ ÷ cm² gives 10⁻² after conversion. Divide the numerical product by 100.', tex: T`\tau = \frac{\tangle{fabs}\cdot\tangle{vol}}{100\cdot\tangle{area}}`, label: 'HIPS optical depth of the filter',
      args: ['fabs', 'vol', 'area'], fn: (v) => (v.fabs * v.vol) / (100 * v.area) },
    bc: { dimensions: dim('Mass concentration', T`\frac{@fabs}{@mac}`),
      unit: 'µg/m³', flow: 'Mm⁻¹ ÷ (m²/g) gives µg/m³ because 10⁻⁶ g = 1 µg.', tex: T`\mathrm{BC} = \frac{\tangle{fabs}}{\tangle{mac}}`, label: 'HIPS BC, µg/m³', args: ['fabs', 'mac'], fn: (v) => v.fabs / v.mac },
    u: { dimensions: dim('Depth ÷ ceiling', T`\frac{@tau}{@tinf}`),
      unit: '1', flow: 'Depth ÷ ceiling gives a fraction capped at 1.', tex: T`u = \min\!\left(1,\frac{\use{tau}}{\tangle{tinf}}\right)`, label: 'share HIPS under-reads (use ≤ 0.20, caution ≤ 0.30)',
      args: ['tau', 'tinf'], fn: (v) => underRead(v.tau, v.tinf) },
    k: { dimensions: dim('Ceiling correction', T`\frac{@tau}{@tinf}`, T`\mathrm{correct}`),
      unit: '1', flow: 'Depth ÷ ceiling is unitless, so the reciprocal is a multiplier.', limit: 'Requires τ < τ∞.', tex: T`k = \frac{1}{1 - \frac{\use{tau}}{\tangle{tinf}}}`, label: 'Ceiling correction, defined for τ < τ∞', color: MATH_COLORS.orange,
      args: ['tau', 'tinf'], fn: (v) => correction(v.tau, v.tinf) },
    tlin: { dimensions: dim('Corrected depth', T`@k \times @tau`),
      unit: '1', flow: 'A multiplier times a depth remains unitless.', limit: 'Requires τ < τ∞.', tex: T`\tau_{\mathrm{lin}} = \frac{\use{tau}}{1 - \frac{\use{tau}}{\tangle{tinf}}} = \use{k}\,\use{tau}`, label: 'linearised optical depth',
      args: ['tau', 'k'], fn: (v) => v.k * v.tau },
    bclin: { dimensions: dim('Corrected BC', T`@k \times @bc`),
      unit: 'µg/m³', flow: 'Multiplier × µg/m³ gives µg/m³.', limit: 'Requires τ < τ∞.', tex: T`\mathrm{BC}_{\mathrm{lin}} = \use{k}\cdot\use{bc}`, label: 'BC, linearised at τ∞', args: ['k', 'bc'], fn: (v) => v.k * v.bc },
    w: { dimensions: dim('Mean thickness', T`@h \times @alpha`),
      unit: '1', flow: 'Contrast and area fraction are ratios.', tex: T`\omega = 1 + (\tangle{alpha} - 1)\,\tangle{h}`, label: 'White: keeps the mean thickness at 1', args: ['alpha', 'h'], fn: (v) => omega(v.alpha, v.h) },
    xw: { dimensions: dim('Invert the mesh model', T`@tau,\,@h,\,@alpha,\,@w`, T`\mathrm{solve}`),
      unit: '1', flow: 'Solving the transmission equation returns a unitless optical depth.', tex: T`x = \begin{gathered}\text{solution of}\quad e^{-\use{tau}}\\={}\tangle{h}\,e^{-\tfrac{\tangle{alpha} x}{\use{w}}} + (1-\tangle{h})\,e^{-\tfrac{x}{\use{w}}}\end{gathered}`, symbol: 'x',
      label: 'White Eq. 15, solved for the even-deposit depth', args: ['tau', 'alpha', 'h', 'w'], fn: (v) => twoZoneInverse(v.tau, v.alpha, v.h) },
    kw: { dimensions: dim('Mesh correction', T`\frac{@xw}{@tau}`),
      unit: '1', flow: 'The ratio of two depths is a multiplier. Its limit at zero is 1.', tex: T`k_W = \begin{cases}\frac{\use{xw}}{\use{tau}} & \tau>0 \\ 1 & \tau=0\end{cases}`, label: 'White’s factor (1 at zero depth)', color: MATH_COLORS.purple, args: ['xw', 'tau'], fn: (v) => v.tau === 0 ? 1 : v.xw / v.tau },
    bcw: { dimensions: dim('Mesh-corrected BC', T`@kw \times @bc`),
      unit: 'µg/m³', flow: 'Multiplier × µg/m³ gives µg/m³.', tex: T`\mathrm{BC}_W = \use{kw}\cdot\use{bc}`, label: 'BC, corrected on White’s screen', args: ['kw', 'bc'], fn: (v) => v.kw * v.bc },
  }, {
    fabs: { unitLabel: 'Absorption', unit: 'Mm⁻¹', value: s.hips_bc * s.mac, min_value: 0, max_value: 200, step: 0.5, digits: 4, symbol: T`F_{\mathrm{abs}}`, label: 'HIPS Fabs, Mm⁻¹' },
    vol: { unitLabel: 'Air volume', unit: 'm³', value: s.volume_m3, min_value: 1, max_value: 40, step: 0.1, digits: 4, symbol: 'V', label: 'sampled volume, m³' },
    area: { unitLabel: 'Deposit area', unit: 'cm²', value: s.area ?? DEPOSIT_AREA_CM2, min_value: 2, max_value: 4, step: 0.01, digits: 2, symbol: 'A', label: 'deposit area, cm²' },
    mac: { unitLabel: 'MAC', unit: 'm²/g', value: s.mac, min_value: 4, max_value: 20, step: 0.1, digits: 1, symbol: T`\mathrm{MAC}`, label: 'MAC, m²/g' },
    tinf: { unit: '1', value: s.ceiling, min_value: 1, max_value: 4, step: 0.01, digits: 4, symbol: T`\tau_\infty`, label: 'our ceiling' },
    alpha: { unit: '1', value: s.alpha ?? WHITE_ALPHA, min_value: 1, max_value: Math.max(300, s.alpha ?? 0), step: 0.5, digits: 2, symbol: T`\alpha`, label: 'White’s screen contrast' },
    h: { unit: '1', value: IMPROVE_HOLES, min_value: 0.3, max_value: 0.9, step: 0.001, digits: 3, symbol: 'h', label: 'screen hole share (IMPROVE 0.638)' },
  })
}

export interface CurveStart {
  /** absorption per µg of EC on light filters (µg⁻¹) and the deposit area it was read on (cm²) */
  a_per_ug: number
  area: number
  ceiling: number
  maxCeiling?: number
  mec?: number
  alpha?: number
}

export function curveGraph(s: CurveStart): FormulaDag {
  return formulaDag({
    a: { dimensions: dim('Absorption per mass', T`\frac{@sigma}{@area}`),
      unit: 'µg⁻¹', flow: '1 m²/g = 0.01 cm²/µg. Divide by the deposit area in cm².', tex: T`a = \frac{\tangle{sigma}}{100\cdot\tangle{area}}`, label: 'Initial slope of optical depth vs EC mass, µg⁻¹', digits: 4,
      args: ['sigma', 'area'], fn: (v) => v.sigma / (100 * v.area) },
    x: { dimensions: dim('Depth from EC mass', T`@a \times @mec`),
      unit: '1', flow: 'µg⁻¹ × µg cancels to 1.', tex: T`x = \use{a}\cdot\tangle{mec}`, label: 'Linear optical depth from EC mass and the initial slope', args: ['a', 'mec'], fn: (v) => v.a * v.mec },
    tau: { dimensions: dim('Ceiling model', T`\frac{@x}{@tinf}`, T`\mathrm{bend}`),
      unit: '1', flow: 'Depth divided by a unitless denominator remains unitless.', tex: T`\tau = \frac{\use{x}}{1 + \frac{\use{x}}{\tangle{tinf}}}`, label: 'what HIPS reports (our curve)', color: MATH_COLORS.orange,
      args: ['x', 'tinf'], fn: (v) => hipsResponse(v.x, v.tinf) },
    w: { dimensions: dim('Mean thickness', T`@h \times @alpha`),
      unit: '1', flow: 'Contrast and area fraction are ratios.', tex: T`\omega = 1 + (\tangle{alpha}-1)\,\tangle{h}`, label: 'Mean thickness normalisation',
      args: ['alpha', 'h'], fn: (v) => omega(v.alpha, v.h) },
    tauw: { dimensions: dim('Mesh depth', T`\frac{@alpha \times @x}{@w},\; @h`, T`\exp,\,-\ln`),
      unit: '1', flow: 'Exponents and the transmission entering the logarithm are unitless.', tex: T`\tau_W = -\ln\!\left[\tangle{h}\,e^{-\tfrac{\tangle{alpha}\use{x}}{\use{w}}} + (1-\tangle{h})\,e^{-\tfrac{\use{x}}{\use{w}}}\right]`, label: 'what HIPS reports (White’s screen)',
      color: MATH_COLORS.purple, args: ['x', 'alpha', 'h', 'w'], fn: (v) => twoZone(v.x, v.alpha, v.h) },
    vc: { unit: '1', flow: '2 divided by a unitless ceiling is a variance of relative thickness.', tex: T`\sigma^2_c = \frac{2}{\tangle{tinf}}`, label: 'early bend of our curve (thickness variance)', args: ['tinf'], fn: (v) => curveVariance(v.tinf) },
    vw: { dimensions: dim('Thickness variance', T`\frac{@h \times @alpha^2}{@w^2}`),
      unit: '1', flow: 'Both contrast and hole fraction are ratios. Thickness variance is unitless.', tex: T`\sigma^2_W = \frac{\tangle{h}(1-\tangle{h})(\tangle{alpha}-1)^2}{\use{w}^2}`, label: 'early bend of White’s screen',
      args: ['alpha', 'h', 'w'], fn: (v) => patternVariance(v.alpha, v.h) },
    teq: { dimensions: dim('Equivalent ceiling', T`@vw`, T`\mathrm{reciprocal}`),
      unit: '1', flow: '2 divided by the variance gives the equivalent ceiling.', limit: 'At α = 1 the screen is uniform. No finite equivalent ceiling exists.', tex: T`\tau_\infty^{\,\mathrm{eq}} = \frac{2}{\use{vw}}`, label: 'the ceiling with White’s early bend', args: ['vw'], fn: (v) => 2 / v.vw },
    pix: { unit: '1', flow: 'The logarithm takes a dimensionless area fraction.', tex: T`\tau_{\mathrm{pix}} = -\ln(1 - \tangle{h})`, label: 'White as α → ∞: HIPS cannot pass this', args: ['h'], fn: (v) => pixelationLimit(v.h) },
  }, {
    sigma: { unitLabel: 'Absorption per EC mass', unit: 'm²/g', value: s.a_per_ug * 100 * s.area, min_value: 8, max_value: 18, step: 0.1, digits: 4, symbol: T`\sigma_{\mathrm{abs}}`, label: 'Fabs ÷ EC on light filters, m²/g' },
    area: { unitLabel: 'Deposit area', unit: 'cm²', value: s.area, min_value: 2, max_value: 4, step: 0.01, digits: 2, symbol: 'A', label: 'deposit area, cm²' },
    mec: { unitLabel: 'EC mass', unit: 'µg', value: s.mec ?? 40, min_value: 0, max_value: 150, step: 1, digits: 0, symbol: T`L`, label: 'TOR EC on the filter, µg' },
    tinf: { unit: '1', value: s.ceiling, min_value: 1, max_value: s.maxCeiling ?? 12, step: 0.01, digits: 4, symbol: T`\tau_\infty`, label: 'our ceiling' },
    alpha: { unit: '1', value: s.alpha ?? WHITE_ALPHA, min_value: 1, max_value: Math.max(300, s.alpha ?? 0), step: 0.5, digits: 2, symbol: T`\alpha`, display: 'symbol', label: 'White’s screen contrast' },
    h: { unit: '1', value: IMPROVE_HOLES, min_value: 0.3, max_value: 0.9, step: 0.001, digits: 3, symbol: 'h', display: 'symbol', label: 'screen hole share' },
  })
}

/** Loading is measured by the aethalometer. The site fit and the published ceiling have separate slopes. */
export function siteFitGraph(s: { load: number; slope: number; ceiling: number; publishedSlope: number; published: number }): FormulaDag {
  const slope = { unit: 'µg⁻¹', min_value: 0.00001, max_value: Math.max(0.2, s.slope, s.publishedSlope), step: 0.00001, digits: 6 }
  const depth = { unit: '1', min_value: 0.01, max_value: Math.max(12, s.ceiling, s.published), step: 0.01, digits: 4 }
  return formulaDag({
    straight: { dimensions: dim('Site slope × mass', T`@a \times @load`),
      tex: T`x = \tangle{a}\cdot\tangle{load}`, label: 'No bend at the fitted slope', unit: '1', flow: 'µg⁻¹ × µg cancels to 1.',
      args: ['a', 'load'], fn: v => v.a * v.load },
    fit: { dimensions: dim('Fitted depth', T`\frac{@straight}{@ceiling}`, T`\mathrm{bend}`),
      tex: T`\tau_{\rm fit} = \frac{\use{straight}}{1+\frac{\use{straight}}{\tangle{ceiling}}}`, label: 'Predicted depth at the fitted ceiling',
      unit: '1', flow: 'Depth divided by a unitless denominator remains unitless.', args: ['straight', 'ceiling'], fn: v => hipsResponse(v.straight, v.ceiling) },
    reference: { dimensions: dim('Refitted slope × mass', T`@aref \times @load`),
      tex: T`x_{\rm ref} = \tangle{aref}\cdot\tangle{load}`, label: 'No bend at the refitted slope', unit: '1', flow: 'The same loading multiplies the reference slope in µg⁻¹.',
      args: ['aref', 'load'], fn: v => v.aref * v.load },
    published: { dimensions: dim('Reference depth', T`\frac{@reference}{@tref}`, T`\mathrm{bend}`),
      tex: T`\tau_{\rm ref} = \frac{\use{reference}}{1+\frac{\use{reference}}{\tangle{tref}}}`, label: 'Predicted depth at the published ceiling',
      unit: '1', flow: 'Depth and ceiling are both unitless.', args: ['reference', 'tref'], fn: v => hipsResponse(v.reference, v.tref) },
  }, {
    load: { unitLabel: 'BC mass', unit: 'µg', value: s.load, min_value: 0, max_value: Math.max(300, s.load), step: 0.01, digits: 4, symbol: 'L', label: 'Aethalometer BC × volume, µg' },
    a: { ...slope, value: s.slope, symbol: 'a', label: 'Site slope, µg⁻¹' },
    ceiling: { ...depth, value: s.ceiling, symbol: T`\tau_\infty`, label: 'Fitted ceiling' },
    aref: { ...slope, value: s.publishedSlope, symbol: T`a_{\rm ref}`, label: 'Refitted slope, µg⁻¹' },
    tref: { ...depth, value: s.published, symbol: T`\tau_{\infty,\rm ref}`, label: 'Published ceiling' },
  })
}
