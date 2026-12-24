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
