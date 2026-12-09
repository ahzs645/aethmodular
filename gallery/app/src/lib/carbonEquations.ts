/**
 * The two thermal EC conventions as a graph (components/FormulaGraph): IMPROVE's thermal fractions are split into OC
 * and EC at the moment the filter's optics return to their starting value, read by reflectance (TOR) or by
 * transmittance (TOT). The pyrolysed carbon OP counted on the OC side differs, so EC_TOR − EC_TOT = OP_TOT − OP_TOR = Δ.
 * ftir_48 composes EC_TOT as EC_TOR − Δ̂, whose error is MSE(EC_TOR model) + MSE(Δ model) − 2 cov (ml/targets.json,
 * composed_error_decomposition). Values start on the Lowest-OC/EC cohort's medians (delta_amounts).
 */
import { formulaDag, MATH_COLORS, type FormulaDag } from './formulaDag.ts'

const T = String.raw

export interface CarbonStart {
  /** medians, µg per filter */
  ec_tor: number
  op_tor: number
  op_tot: number
  /** the composed route's error terms (µg²) */
  mse_tor: number
  mse_delta: number
  minus_2cov: number
}

export function carbonGraph(s: CarbonStart): FormulaDag {
  const r3 = (v: number) => Math.round(v * 1000) / 1000
  return formulaDag({
    ector: { tex: T`\mathrm{EC}_{\mathrm{TOR}} = \tangle{ecraw} - \tangle{optor}`, label: 'EC split by reflectance (the calibration target)', args: ['ecraw', 'optor'], fn: (v) => v.ecraw - v.optor },
    ectot: { tex: T`\mathrm{EC}_{\mathrm{TOT}} = \tangle{ecraw} - \tangle{optot}`, label: 'EC split by transmittance', args: ['ecraw', 'optot'], fn: (v) => v.ecraw - v.optot },
    delta: { tex: T`\Delta = \tangle{optot} - \tangle{optor} = \use{ector} - \use{ectot}`, label: 'the pyrolysis correction between them', color: MATH_COLORS.orange,
      args: ['optot', 'optor'], fn: (v) => v.optot - v.optor },
    ratio: { tex: T`r = \frac{\use{ectot}}{\use{ector}}`, label: 'EC_TOT ÷ EC_TOR (IMPROVE mirror median 0.54)', args: ['ectot', 'ector'], fn: (v) => v.ectot / v.ector },
    composed: { tex: T`\mathrm{MSE}_{\mathrm{TOR}-\hat\Delta} = \tangle{msetor} + \tangle{msed} - 2\cdot\tangle{cov}`, label: 'error of EC_TOT built as EC_TOR minus the Δ model', color: MATH_COLORS.purple,
      args: ['msetor', 'msed', 'cov'], fn: (v) => v.msetor + v.msed - 2 * v.cov },
  }, {
    ecraw: { value: r3(s.ec_tor + s.op_tor), min_value: 0, max_value: 30, step: 0.01, digits: 2, symbol: T`\mathrm{EC}_{1+2+3}`, label: 'carbon in the EC fractions, µg' },
    optor: { value: s.op_tor, min_value: 0, max_value: 15, step: 0.01, digits: 2, symbol: T`\mathrm{OP}_{\mathrm{TOR}}`, label: 'pyrolysed carbon, reflectance, µg' },
    optot: { value: s.op_tot, min_value: 0, max_value: 15, step: 0.01, digits: 2, symbol: T`\mathrm{OP}_{\mathrm{TOT}}`, label: 'pyrolysed carbon, transmittance, µg' },
    msetor: { value: s.mse_tor, min_value: 0, max_value: 100, step: 0.1, digits: 2, symbol: T`\mathrm{MSE}_{\mathrm{TOR}}`, label: 'EC_TOR model error, µg²' },
    msed: { value: s.mse_delta, min_value: 0, max_value: 100, step: 0.1, digits: 2, symbol: T`\mathrm{MSE}_{\Delta}`, label: 'Δ model error, µg²' },
    cov: { value: r3(-s.minus_2cov / 2), min_value: -20, max_value: 50, step: 0.05, digits: 3, symbol: T`\mathrm{cov}`, label: 'covariance of the two errors, µg²' },
  })
}
