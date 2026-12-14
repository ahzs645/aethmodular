/**
 * The aethalometer's loading correction as a graph (components/FormulaGraph): from what each spot measures (its
 * transmission and its uncorrected BC) to the instrument's live dual-spot k and to one k held for the whole record
 * (Kyan's fix), the same 1/(1 − k·ATN) form as the HIPS factor 1/(1 − τ/τ∞). Values start on an illustrative minute in
 * which both spots see the same air (BC 6 µg/m³, k 0.005, spot 2 taking a quarter of the flow), so the live k
 * is close to 0.005; aethEquations.test.mjs checks the algebra.
 */
import { dim } from './formulaUnits.ts'
import { formulaDag, MATH_COLORS, type FormulaDag } from './formulaDag.ts'

const T = String.raw

/** ATN = 100·ln(I₀/I) from a spot's transmission T = I/I₀ */
export const attenuation = (transmission: number): number => -100 * Math.log(transmission)
/** the k at which both spots give the same corrected BC: BC₁/(1 − k·ATN₁) = BC₂/(1 − k·ATN₂) */
export const dualSpotK = (bc1: number, atn1: number, bc2: number, atn2: number): number => (bc2 - bc1) / (bc2 * atn1 - bc1 * atn2)
/** BC corrected for loading; no answer once k·ATN reaches 1 */
export const loadingCorrected = (bc: number, k: number, atn: number): number => (k * atn < 1 ? bc / (1 - k * atn) : NaN)

export interface LoadingStart { k?: number }

export function loadingGraph(s: LoadingStart = {}): FormulaDag {
  return formulaDag({
    atn1: { dimensions: dim('Spot 1 attenuation', T`@t1`, T`-100\ln`),
      unit: 'ATN', flow: 'The logarithm takes a transmission ratio. Multiply by 100 for the ATN scale.', tex: T`\mathrm{ATN}_1 = -100\,\ln \tangle{t1}`, label: 'spot 1 attenuation (full flow)', args: ['t1'], fn: (v) => attenuation(v.t1) },
    atn2: { dimensions: dim('Spot 2 attenuation', T`@t2`, T`-100\ln`),
      unit: 'ATN', flow: 'The second transmission uses the same ATN scale.', tex: T`\mathrm{ATN}_2 = -100\,\ln \tangle{t2}`, label: 'spot 2 attenuation (a quarter of the flow)', args: ['t2'], fn: (v) => attenuation(v.t2) },
    kds: { dimensions: dim('Dual-spot coefficient', T`\frac{@bc2 - @bc1}{(@bc2)\,@atn1 - (@bc1)\,@atn2}`),
      unit: 'ATN⁻¹', flow: 'Concentration ÷ (concentration × ATN) gives inverse ATN.', limit: 'The two spots cannot identify k when the denominator is zero.', tex: T`k_{\mathrm{DS}} = \frac{\tangle{bc2} - \tangle{bc1}}{\tangle{bc2}\,\use{atn1} - \tangle{bc1}\,\use{atn2}}`,
      label: 'the instrument’s k, solved every minute', color: MATH_COLORS.orange, digits: 4,
      args: ['bc1', 'atn1', 'bc2', 'atn2'], fn: (v) => dualSpotK(v.bc1, v.atn1, v.bc2, v.atn2) },
    bcds: { dimensions: dim('Dual-spot BC', T`(@bc1) \div (@kds \times @atn1)`),
      unit: 'µg/m³', flow: 'k × ATN is unitless, so BC retains µg/m³.', limit: 'Requires finite k and k × ATN₁ < 1.', tex: T`\mathrm{BC}_{\mathrm{DS}} = \tangle{bc1} \,/\, (1 - \use{kds}\,\use{atn1})`, label: 'BC with the live k (noisy when the spots load alike)',
      args: ['bc1', 'kds', 'atn1'], fn: (v) => loadingCorrected(v.bc1, v.kds, v.atn1) },
    f: { dimensions: dim('Fixed correction', T`@k \times @atn1`),
      unit: '1', flow: 'ATN⁻¹ × ATN cancels. The reciprocal is a multiplier.', limit: 'Requires k × ATN₁ < 1.', tex: T`f = \frac{1}{1 - \tangle{k}\,\use{atn1}}`, label: 'one k for the whole record: the factor', color: MATH_COLORS.purple,
      args: ['k', 'atn1'], fn: (v) => loadingCorrected(1, v.k, v.atn1) },
    bck: { dimensions: dim('Fixed-coefficient BC', T`@f \times @bc1`),
      unit: 'µg/m³', flow: 'Multiplier × µg/m³ gives µg/m³.', limit: 'Requires k × ATN₁ < 1.', tex: T`\mathrm{BC}_c = \use{f}\cdot\tangle{bc1}`, label: 'BC with one k (Kyan’s fix)', args: ['f', 'bc1'], fn: (v) => v.f * v.bc1 },
  }, {
    t1: { unit: '1', value: 0.67, min_value: 0.2, max_value: 1, step: 0.001, digits: 3, symbol: T`T_1`, label: 'spot 1 transmission I/I₀' },
    t2: { unit: '1', value: 0.875, min_value: 0.2, max_value: 1, step: 0.001, digits: 3, symbol: T`T_2`, label: 'spot 2 transmission I/I₀' },
    bc1: { unit: 'µg/m³', value: 4.8, min_value: 0, max_value: 50, step: 0.05, digits: 2, symbol: T`\mathrm{BC}_1`, label: 'spot 1 BC, uncorrected, µg/m³' },
    bc2: { unit: 'µg/m³', value: 5.6, min_value: 0, max_value: 50, step: 0.05, digits: 2, symbol: T`\mathrm{BC}_2`, label: 'spot 2 BC, uncorrected, µg/m³' },
    k: { unit: 'ATN⁻¹', value: s.k ?? 0.005, min_value: 0, max_value: 0.02, step: 0.0001, digits: 4, pixels_per_step: 3, symbol: 'k', label: 'one k for the record' },
  })
}
