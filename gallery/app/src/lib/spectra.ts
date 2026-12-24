import type { SpectrumSeries } from '@/components/SpectrumPlot'
export * from '@ahzs645/graph-kit/spectra'

/** a NaN between channels more than `step` cm⁻¹ apart, so a line breaks across the unmodelled window */
export function withGap(wn: readonly number[], ys: readonly (readonly number[])[], step = 10): { wn: number[]; ys: number[][] } {
  const w: number[] = [], out: number[][] = ys.map(() => [])
  wn.forEach((v, i) => {
    if (i > 0 && Math.abs(v - wn[i - 1]) > step) { w.push((v + wn[i - 1]) / 2); out.forEach((o) => o.push(NaN)) }
    w.push(v); ys.forEach((y, k) => out[k].push(y[i]))
  })
  return { wn: w, ys: out }
}

export function spectrumLines(wn: number[], rows: { label: string; color: string; y: number[]; dash?: string }[]): SpectrumSeries[] {
  const g = withGap(wn, rows.map(r => r.y))
  return rows.map((r, i) => ({ ...r, id: r.label, group: r.label, role: 'line', width: 1.6, wn: g.wn, y: g.ys[i] }))
}
