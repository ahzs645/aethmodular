/**
 * AIRSpec / APRLssb segmented smoothing-spline baseline, solved in the browser.
 *
 * A line-for-line port of src/pmf/vendor/airspec_baseline.py (itself a port of FitSplineKDT.R), the code
 * behind the gallery's stored AIRSpec baselines (research/ftir_hips_chem/workflows/network_baselines_20261019.py,
 * DF1 = 6, DF2 = 4). Each segment is a cubic smoothing spline in the natural-spline value representation
 * (Green & Silverman): minimise sum w_i (y_i - f_i)^2 + lambda * integral f''^2, with lambda chosen by Brent's
 * method so the smoother's trace equals df. The normal matrix is pentadiagonal and the trace comes from a
 * banded Takahashi selected inverse, so nothing dense is formed. Points with zero weight (the analyte band)
 * are left out of the data term and read off the fitted natural spline. Float64 throughout; no DOM, so it
 * runs in Node and in a worker. lib/airspec/airspec.test.mjs checks it against the Python port.
 */

export const SEG1: [number, number] = [4000, 1820]
export const SEG2: [number, number] = [2000, 1425]

/** R MakeMask: strictly between the two ends, whichever order they come in. */
export function makeMask(x: ArrayLike<number>, interval: [number, number]): Uint8Array {
  const lo = Math.min(interval[0], interval[1]), hi = Math.max(interval[0], interval[1])
  const m = new Uint8Array(x.length)
  for (let i = 0; i < x.length; i++) m[i] = x[i] > lo && x[i] < hi ? 1 : 0
  return m
}

/** scipy.optimize.brentq (scipy/optimize/Zeros/brentq.c), same steps and stopping rule. */
export function brentq(f: (x: number) => number, xa: number, xb: number, xtol = 2e-12, rtol = 8.881784197001252e-16, maxiter = 100): number {
  let xpre = xa, xcur = xb, xblk = 0, fblk = 0, spre = 0, scur = 0
  let fpre = f(xpre), fcur = f(xcur)
  if (fpre * fcur > 0) throw new Error('f(a) and f(b) must have different signs')
  if (fpre === 0) return xpre
  if (fcur === 0) return xcur
  for (let i = 0; i < maxiter; i++) {
    if (fpre !== 0 && fcur !== 0 && Math.sign(fpre) !== Math.sign(fcur)) {
      xblk = xpre; fblk = fpre; spre = scur = xcur - xpre
    }
    if (Math.abs(fblk) < Math.abs(fcur)) {
      xpre = xcur; xcur = xblk; xblk = xpre
      fpre = fcur; fcur = fblk; fblk = fpre
    }
    const delta = (xtol + rtol * Math.abs(xcur)) / 2
    const sbis = (xblk - xcur) / 2
    if (fcur === 0 || Math.abs(sbis) < delta) return xcur
    if (Math.abs(spre) > delta && Math.abs(fcur) < Math.abs(fpre)) {
      let stry: number
      if (xpre === xblk) stry = -fcur * (xcur - xpre) / (fcur - fpre)
      else {
        const dpre = (fpre - fcur) / (xpre - xcur), dblk = (fblk - fcur) / (xblk - xcur)
        stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
      }
      if (2 * Math.abs(stry) < Math.min(Math.abs(spre), 3 * Math.abs(sbis) - delta)) { spre = scur; scur = stry }
      else { spre = sbis; scur = sbis }
    } else { spre = sbis; scur = sbis }
    xpre = xcur; fpre = fcur
    xcur += Math.abs(scur) > delta ? scur : (sbis > 0 ? delta : -delta)
    fcur = f(xcur)
  }
  return xcur
}

/** Lower band Cholesky of a symmetric pentadiagonal matrix: L[i+d][i] = c[d][i]. */
function choleskyBanded(a0: Float64Array, a1: Float64Array, a2: Float64Array): [Float64Array, Float64Array, Float64Array] {
  const n = a0.length
  const c0 = new Float64Array(n), c1 = new Float64Array(n), c2 = new Float64Array(n)
  for (let j = 0; j < n; j++) {
    let d = a0[j]
    if (j >= 1) d -= c1[j - 1] * c1[j - 1]
    if (j >= 2) d -= c2[j - 2] * c2[j - 2]
    if (!(d > 0)) throw new Error('the spline system is not positive definite')
    const l = Math.sqrt(d)
    c0[j] = l
    if (j + 1 < n) {
      let v = a1[j]
      if (j >= 1) v -= c2[j - 1] * c1[j - 1]
      c1[j] = v / l
    }
    if (j + 2 < n) c2[j] = a2[j] / l
  }
  return [c0, c1, c2]
}

/** Solve (L L') x = b for the banded factor. */
function choleskySolve(c: [Float64Array, Float64Array, Float64Array], b: Float64Array): Float64Array {
  const [c0, c1, c2] = c, n = c0.length
  const z = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let v = b[i]
    if (i >= 1) v -= c1[i - 1] * z[i - 1]
    if (i >= 2) v -= c2[i - 2] * z[i - 2]
    z[i] = v / c0[i]
  }
  for (let i = n - 1; i >= 0; i--) {
    let v = z[i]
    if (i + 1 < n) v -= c1[i] * z[i + 1]
    if (i + 2 < n) v -= c2[i] * z[i + 2]
    z[i] = v / c0[i]
  }
  return z
}

/** Takahashi: diagonal and first off-diagonal of the inverse, from the banded Cholesky factor. */
function selectedInverse(c: [Float64Array, Float64Array, Float64Array]): [Float64Array, Float64Array] {
  const n = c[0].length
  const cb = (d: number, i: number) => c[d][i]
  // z[d][i] = Z[i][i+d]
  const z = [new Float64Array(n), new Float64Array(n), new Float64Array(n)]
  for (let i = n - 1; i >= 0; i--) {
    const lii = cb(0, i), maxJ = Math.min(n - 1, i + 2)
    for (let jj = maxJ; jj > i; jj--) {
      let total = 0
      for (let k = i + 1; k < Math.min(n, i + 3); k++) {
        const lki = cb(k - i, i)
        total += lki * (k <= jj ? z[jj - k][k] : z[k - jj][jj])
      }
      z[jj - i][i] = -total / lii
    }
    let total = 0
    for (let k = i + 1; k < Math.min(n, i + 3); k++) total += cb(k - i, i) * z[k - i][i]
    z[0][i] = 1 / (lii * lii) - total / lii
  }
  return [z[0], z[1].subarray(0, n - 1)]
}

interface SplineSystem {
  n: number; h: Float64Array; w: Float64Array; lam: number
  chol: [Float64Array, Float64Array, Float64Array]
}

function buildSystem(x: Float64Array, w: Float64Array, df: number): SplineSystem {
  const n = x.length
  if (n < 3) throw new Error('at least three positive-weight unique x values required')
  if (!(df > 2 && df <= n)) throw new Error(`df must be in (2, ${n}], got ${df}`)
  const h = new Float64Array(n - 1)
  for (let i = 0; i < n - 1; i++) {
    h[i] = x[i + 1] - x[i]
    if (!(h[i] > 0)) throw new Error('x must be strictly increasing')
  }
  const m = n - 2
  const r0 = new Float64Array(m), r1 = new Float64Array(Math.max(0, m - 1))
  for (let j = 0; j < m; j++) r0[j] = (h[j] + h[j + 1]) / 3
  for (let j = 0; j < m - 1; j++) r1[j] = h[j + 1] / 6
  // G = Q' W^-1 Q; Q column j holds 1/h_j, -(1/h_j + 1/h_{j+1}), 1/h_{j+1} at rows j, j+1, j+2
  const qa = (j: number) => 1 / h[j], qb = (j: number) => -(1 / h[j] + 1 / h[j + 1]), qc = (j: number) => 1 / h[j + 1]
  const g0 = new Float64Array(m), g1 = new Float64Array(Math.max(0, m - 1)), g2 = new Float64Array(Math.max(0, m - 2))
  for (let j = 0; j < m; j++) g0[j] = qa(j) ** 2 / w[j] + qb(j) ** 2 / w[j + 1] + qc(j) ** 2 / w[j + 2]
  for (let j = 0; j < m - 1; j++) g1[j] = qb(j) * qa(j + 1) / w[j + 1] + qc(j) * qb(j + 1) / w[j + 2]
  for (let j = 0; j < m - 2; j++) g2[j] = qc(j) * qa(j + 2) / w[j + 2]
  const a0 = new Float64Array(m), a1 = new Float64Array(m), a2 = new Float64Array(m)
  const factor = (lam: number) => {
    for (let j = 0; j < m; j++) {
      a0[j] = r0[j] + lam * g0[j]
      a1[j] = j < m - 1 ? r1[j] + lam * g1[j] : 0
      a2[j] = j < m - 2 ? lam * g2[j] : 0
    }
    return choleskyBanded(a0, a1, a2)
  }
  const effectiveDf = (logLam: number) => {
    const [inv0, inv1] = selectedInverse(factor(Math.exp(logLam)))
    let s0 = 0, s1 = 0
    for (let j = 0; j < m; j++) s0 += inv0[j] * r0[j]
    for (let j = 0; j < m - 1; j++) s1 += inv1[j] * r1[j]
    return 2 + s0 + 2 * s1
  }
  let lo = -40, hi = 40
  while (effectiveDf(lo) < df) lo -= 20
  while (effectiveDf(hi) > df) hi += 20
  const logLam = brentq(v => effectiveDf(v) - df, lo, hi, 2e-12, 2e-14)
  const lam = Math.exp(logLam)
  return { n, h, w, lam, chol: factor(lam) }
}

function fitValues(s: SplineSystem, y: Float64Array): Float64Array {
  const { n, h, w, lam } = s, m = n - 2
  const rhs = new Float64Array(m)
  for (let j = 0; j < m; j++) rhs[j] = y[j] / h[j] - (1 / h[j] + 1 / h[j + 1]) * y[j + 1] + y[j + 2] / h[j + 1]
  const gamma = choleskySolve(s.chol, rhs)
  const f = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let qg = 0
    if (i < m) qg += gamma[i] / h[i]
    if (i >= 1 && i - 1 < m) qg -= (1 / h[i - 1] + 1 / h[i]) * gamma[i - 1]
    if (i >= 2) qg += gamma[i - 2] / h[i - 1]
    f[i] = y[i] - lam * qg / w[i]
  }
  return f
}

/** Natural cubic spline through (x, y), x increasing, evaluated at t (extrapolating with the end pieces). */
export function naturalSpline(x: Float64Array, y: Float64Array, t: ArrayLike<number>): Float64Array {
  const n = x.length
  const M = new Float64Array(n)   // second derivatives; zero at both ends
  if (n > 2) {
    const sub = new Float64Array(n), diag = new Float64Array(n), rhs = new Float64Array(n)
    for (let i = 1; i < n - 1; i++) {
      const h0 = x[i] - x[i - 1], h1 = x[i + 1] - x[i]
      sub[i] = h0 / 6; diag[i] = (h0 + h1) / 3
      rhs[i] = (y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0
    }
    // Thomas algorithm on rows 1..n-2 (super-diagonal of row i is h_i / 6 = sub[i + 1])
    const cp = new Float64Array(n), dp = new Float64Array(n)
    for (let i = 1; i < n - 1; i++) {
      const sup = (x[i + 1] - x[i]) / 6
      const den = diag[i] - (i > 1 ? sub[i] * cp[i - 1] : 0)
      cp[i] = sup / den
      dp[i] = (rhs[i] - (i > 1 ? sub[i] * dp[i - 1] : 0)) / den
    }
    for (let i = n - 2; i >= 1; i--) M[i] = dp[i] - (i < n - 2 ? cp[i] * M[i + 1] : 0)
  }
  const out = new Float64Array(t.length)
  let k = 0
  for (let q = 0; q < t.length; q++) {
    const v = t[q]
    // interval index: the last k with x[k] <= v, clipped to [0, n - 2]
    if (v < x[k]) k = 0
    while (k < n - 2 && v >= x[k + 1]) k++
    const hk = x[k + 1] - x[k], a = (x[k + 1] - v) / hk, b = (v - x[k]) / hk
    out[q] = a * y[k] + b * y[k + 1] + ((a * a * a - a) * M[k] + (b * b * b - b) * M[k + 1]) * hk * hk / 6
  }
  return out
}

// spectra on one grid share their systems: lambda depends on x, the weights and df, never on y
const cache = new Map<string, SplineSystem>()
const CACHE_LIMIT = 512

function keyOf(x: Float64Array, w: Float64Array, df: number): string {
  // FNV-1a over the bytes of x and w
  let h = 0x811c9dc5
  for (const arr of [x, w]) {
    const b = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength)
    for (let i = 0; i < b.length; i++) { h ^= b[i]; h = Math.imul(h, 0x01000193) }
  }
  return `${df}|${x.length}|${h >>> 0}|${x[0]}|${x[x.length - 1]}`
}

function systemFor(x: Float64Array, w: Float64Array, df: number): SplineSystem {
  const key = keyOf(x, w, df)
  let s = cache.get(key)
  if (!s) {
    s = buildSystem(x, w, df)
    if (cache.size >= CACHE_LIMIT) cache.delete(cache.keys().next().value as string)
    cache.set(key, s)
  }
  return s
}

/**
 * R smooth.spline(x, y, w, df, all.knots = TRUE) fitted values at every x, in input order (zero-weight points
 * from the natural spline). x is rescaled to [0, 1] as R does.
 */
export function smoothSplineDf(x: ArrayLike<number>, y: ArrayLike<number>, w: ArrayLike<number>, df: number): Float64Array {
  const n = x.length
  if (y.length !== n || w.length !== n) throw new Error('x, y and w must have equal length')
  const keep: number[] = []
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) throw new Error('x and y must be finite')
    if (!Number.isFinite(w[i]) || w[i] < 0) throw new Error('weights must be finite and nonnegative')
    if (w[i] > 0) keep.push(i)
  }
  if (keep.length < 3) throw new Error('at least three points must have positive weight')
  keep.sort((a, b) => x[a] - x[b] || a - b)
  // group exact duplicates (weighted mean), as R does within its tolerance
  const xs: number[] = [], ys: number[] = [], ws: number[] = []
  for (const i of keep) {
    const last = xs.length - 1
    if (last >= 0 && x[i] === xs[last]) {
      const sw = ws[last] + w[i]
      ys[last] = (ys[last] * ws[last] + y[i] * w[i]) / sw
      ws[last] = sw
    } else { xs.push(x[i]); ys.push(y[i]); ws.push(w[i]) }
  }
  const xmin = xs[0], range = xs[xs.length - 1] - xmin
  const xp = Float64Array.from(xs, v => (v - xmin) / range)
  const fitted = fitValues(systemFor(xp, Float64Array.from(ws), df), Float64Array.from(ys))
  // evaluate in increasing order, then put back in input order
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b] || a - b)
  const at = naturalSpline(xp, fitted, order.map(i => (x[i] - xmin) / range))
  const out = new Float64Array(n)
  order.forEach((i, q) => { out[i] = at[q] })
  return out
}

/** Zero-based R FindMinPos: the first minimum inside the strict interval. */
export function findMinPos(x: ArrayLike<number>, y: ArrayLike<number>, interval: [number, number] = [1600, 1520]): number {
  const mask = makeMask(x, interval)
  let best = -1
  for (let i = 0; i < x.length; i++) if (mask[i] && (best < 0 || y[i] < y[best])) best = i
  if (best < 0) throw new Error('interval contains no x values')
  return best
}

function fitSpline(x: ArrayLike<number>, y: ArrayLike<number>, df: number, interval: [number, number]): Float64Array {
  const mask = makeMask(x, interval)
  return smoothSplineDf(x, y, Float64Array.from(mask, v => (v ? 0 : 1)), df)
}

/** R FindBound: step the upper analyte bound down while the analyte just below it sums negative. */
export function findBound(x: ArrayLike<number>, y: ArrayLike<number>, df: number, fixed = 2220, initBound = 3710, dx = -10): number {
  let bound = initBound
  for (;;) {
    const baseline = fitSpline(x, y, df, [fixed, bound])
    const trailing = makeMask(x, [bound, bound + dx])
    let value = 0
    for (let i = 0; i < x.length; i++) if (trailing[i]) { const a = y[i] - baseline[i]; if (!Number.isNaN(a)) value += a }
    if (!(value < 0)) return bound
    bound += dx
  }
}

export interface SegmentFit { bounds: [number, number]; param: number; baseline: Float64Array }

export function fitSplineSegm1(x: ArrayLike<number>, y: ArrayLike<number>, df: number, fixed = 2220, initBound = 3710, dx = -10): SegmentFit {
  const bound = findBound(x, y, df, fixed, initBound, dx)
  return { bounds: [fixed, bound], param: df, baseline: fitSpline(x, y, df, [fixed, bound]) }
}

/** R FitSplineSegm2ext; x descending. */
export function fitSplineSegm2ext(x: ArrayLike<number>, y: ArrayLike<number>, df: number, fixed = 1820,
  interval: [number, number] = [1600, 1520], nExt = 20): SegmentFit {
  if (fixed < Math.max(...interval) || x[1] - x[0] > 0) throw new Error('check FitSplineSegm2ext definition')
  const imin = findMinPos(x, y, interval)
  const bound = x[imin]
  const stop = Math.min(x.length, imin + nExt + 1)
  const head = (a: ArrayLike<number>) => Array.prototype.slice.call(a, 0, stop) as number[]
  const fit = fitSpline(head(x), head(y), df, [fixed, bound])
  const baseline = new Float64Array(x.length)
  baseline.set(fit)
  for (let i = stop; i < x.length; i++) baseline[i] = y[i]
  return { bounds: [fixed, bound], param: df, baseline }
}

export interface AirspecResult {
  /** the baseline on the full grid, NaN outside the strict 1425–4000 cm⁻¹ union */
  baseline: Float64Array
  /** where it is defined: [start, end) on the grid */
  start: number; end: number
  /** the analyte bounds each segment settled on */
  bounds1: [number, number]; bounds2: [number, number]
}

/**
 * The full segmented AIRSpec baseline of one spectrum (Python _baseline_one): segment 1 (4000–1820, df1) and
 * segment 2 (2000–1425, df2) averaged where they overlap. Wavenumbers strictly descending.
 */
export function airspecBaseline(wnDesc: ArrayLike<number>, y: ArrayLike<number>, df1 = 6, df2 = 4): AirspecResult {
  const n = wnDesc.length
  if (y.length !== n) throw new Error('the spectrum and its grid differ in length')
  for (let i = 1; i < n; i++) if (!(wnDesc[i] < wnDesc[i - 1])) throw new Error('wavenumbers must be strictly descending')
  for (let i = 0; i < n; i++) if (!Number.isFinite(y[i])) throw new Error('the spectrum has non-finite values')
  const m1 = makeMask(wnDesc, SEG1), m2 = makeMask(wnDesc, SEG2)
  const pick = (m: Uint8Array) => { const idx: number[] = []; m.forEach((v, i) => { if (v) idx.push(i) }); return idx }
  const i1 = pick(m1), i2 = pick(m2)
  const s1 = fitSplineSegm1(i1.map(i => wnDesc[i]), i1.map(i => y[i]), df1)
  const s2 = fitSplineSegm2ext(i2.map(i => wnDesc[i]), i2.map(i => y[i]), df2)
  const acc = new Float64Array(n), count = new Uint8Array(n)
  i1.forEach((i, k) => { acc[i] += s1.baseline[k]; count[i]++ })
  i2.forEach((i, k) => { acc[i] += s2.baseline[k]; count[i]++ })
  const baseline = new Float64Array(n).fill(NaN)
  let start = -1, end = -1
  for (let i = 0; i < n; i++) if (count[i]) { baseline[i] = acc[i] / count[i]; if (start < 0) start = i; end = i + 1 }
  return { baseline, start, end, bounds1: s1.bounds, bounds2: s2.bounds }
}
