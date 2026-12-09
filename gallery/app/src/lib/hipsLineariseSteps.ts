/**
 * The numbers behind two views of the linearisation on the Meeting page "Linearising HIPS at Addis"
 * (pages/HipsDerivation.tsx, pages/hipsCeilingPuck.tsx), from the page's own functions (lib/hipsLinearise), so the
 * derivation's live numbers and the factor chart's handle are the formulas the gallery runs. hipsLineariseSteps.test.mjs
 * checks each step of the algebra against the one before it.
 *
 *   τ = aL / (1 + aL/τ∞)  →  aL = τ / (1 − τ/τ∞) = τ_lin  →  k = τ_lin/τ = 1/(1 − τ/τ∞)  →  BC_lin = k·BC
 *   dτ_lin/dτ = 1/(1 − τ/τ∞)² = k²
 */
import { CEILING_RANGE, correction, linearise, noiseGain } from './hipsLinearise.ts'

export interface DerivationNumbers {
  tau: number
  ceiling: number
  /** τ/τ∞, the share HIPS under-reads */
  share: number
  /** 1 − τ/τ∞ */
  rest: number
  /** τ_lin = aL, and L itself (µg) at IMPROVE's light-filter a */
  tauLin: number
  loading: number
  /** the factor k = τ_lin/τ */
  k: number
  bc: number
  bcLin: number
  /** dτ_lin/dτ */
  gain: number
  /** τ at or past τ∞: no finite answer from the curve */
  past: boolean
}

/** one filter through the derivation: its optical depth, reported BC (µg/m³) and IMPROVE's a (µg⁻¹), at a ceiling */
export function derivationNumbers({ tau, ceiling, bc, a }: { tau: number; ceiling: number; bc: number; a: number }): DerivationNumbers {
  const tauLin = linearise(tau, ceiling), k = correction(tau, ceiling)
  return { tau, ceiling, share: tau / ceiling, rest: 1 - tau / ceiling, tauLin, loading: tauLin / a, k, bc, bcLin: k * bc,
    gain: noiseGain(tau, ceiling), past: !(tau < ceiling) }
}

/**
 * The ceiling whose factor curve k = 1/(1 − τ/τ∞) passes through (τ, k): τ∞ = τ·k/(k − 1), held to the page's range
 * (CEILING_RANGE). At or under k = 1 (the flat curve of an infinite ceiling) it is the highest ceiling offered.
 */
export function ceilingThrough(tau: number, k: number): number {
  const t = k > 1 ? (tau * k) / (k - 1) : Infinity
  return Math.min(CEILING_RANGE[1], Math.max(CEILING_RANGE[0], t))
}
