import type { FigureSpec } from '@/components/Figure'

// The meetings present these comparisons with different captions and table names.
// Keep the measurement, axes and reference values together across presentations.
export const seasonalCalibration = {
  row: 'season', series: 'calibration', labelWidth: 90,
  panels: [
    { value: 'slope', label: 'Slope', reference: 1 },
    { value: 'intercept', label: 'Intercept (µg/m³)', reference: 0 },
    { value: 'R2', label: 'R²' },
  ],
}

export const compositionHistogram = {
  value: 'ftir_ocec', series: 'population', bins: 40, medians: true,
  xLabel: 'FTIR OC ÷ FTIR EC (both from IMPROVE-trained calibrations)',
}

export const selectionBiasSweep = {
  x: 'ocec', y: 'ftir_over_tor', series: 'chosen_by', reference: 1,
  xLabel: 'OC/EC used to choose the filters (bin median)', yLabel: 'Median FTIR EC ÷ TOR EC',
  noteAlways: true,
  note: 'Each ratio contains the error of the EC it is built from, so a low-OC/EC bin collects filters where that EC happened to read high.',
}

export const heldOutLevel = {
  row: 'filters', series: 'grouping', labelWidth: 330,
  panels: [{ value: 'ftir_over_tor', label: 'FTIR EC ÷ TOR EC', reference: 1, lo: 'lo', hi: 'hi' }],
}

export const loadingColumns: NonNullable<Extract<FigureSpec, { kind: 'table' }>['columns']> = [
  { key: 'measure', label: 'Measure' },
  { key: 'IMPROVE median', format: 'f2' },
  { key: 'IMPROVE p95', format: 'f2' },
  { key: 'IMPROVE p99', format: 'f2' },
  { key: 'Addis median', format: 'f2' },
  { key: 'Addis median, IMPROVE percentile', label: 'Addis median: IMPROVE percentile', format: 'percent' },
  { key: '% of Addis above IMPROVE p99', label: 'Addis above IMPROVE p99', format: 'percent' },
]
