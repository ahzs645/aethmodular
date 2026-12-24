/** The random starts of src/pmf/solver.py: numpy's default_rng(seed).uniform(0.2, 1.8, …), draw for draw. */
const M64 = (1n << 64n) - 1n, M128 = (1n << 128n) - 1n
const MULTIPLIER = (2549297995355413924n << 64n) | 4865540595714422341n

/** numpy's SeedSequence for one small non-negative integer, as four 64-bit words. */
function seedWords(seed: number): bigint[] {
  let hash = 0x43b0d7e5
  const mixIn = (value: number) => {
    value = (value ^ hash) >>> 0
    hash = Math.imul(hash, 0x931e8875) >>> 0
    value = Math.imul(value, hash) >>> 0
    return (value ^ (value >>> 16)) >>> 0
  }
  const pool = [seed, 0, 0, 0].map(mixIn)
  for (let from = 0; from < 4; from++) for (let to = 0; to < 4; to++) if (from !== to) {
    const other = mixIn(pool[from])
    const value = (Math.imul(0xca01f9dd, pool[to]) - Math.imul(0x4973f715, other)) >>> 0
    pool[to] = (value ^ (value >>> 16)) >>> 0
  }
  hash = 0x8b51f9dd
  const words = Array.from({ length: 8 }, (_, i) => {
    let value = (pool[i % 4] ^ hash) >>> 0
    hash = Math.imul(hash, 0x58f38ded) >>> 0
    value = Math.imul(value, hash) >>> 0
    return BigInt((value ^ (value >>> 16)) >>> 0)
  })
  return [0, 2, 4, 6].map(i => words[i] | (words[i + 1] << 32n))
}

/** PCG64 (XSL-RR 128/64), returning numpy's doubles in [0, 1). */
export function randomDoubles(seed: number) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error('Use a small whole number as the seed.')
  const [a, b, c, d] = seedWords(seed)
  const inc = ((((c << 64n) | d) << 1n) | 1n) & M128
  let state = inc
  const step = () => { state = (state * MULTIPLIER + inc) & M128 }
  state = (state + ((a << 64n) | b)) & M128
  step()
  return () => {
    step()
    const x = ((state >> 64n) ^ state) & M64, turn = state >> 122n
    const bits = ((x >> turn) | (x << ((64n - turn) & 63n))) & M64
    return Number(bits >> 11n) / 9007199254740992
  }
}

/** The profiles (5 rows of m) and amplitudes (n rows of 5) a fit starts from. x holds n rows of m, se one error per column. */
export function startingFactors(x: Float64Array, se: Float64Array, seed: number) {
  const m = se.length, n = x.length / m
  const next = randomDoubles(seed), uniform = () => 0.2 + 1.6 * next()
  const shape = Float64Array.from({ length: 5 * m }, uniform), g = Float64Array.from({ length: 5 * n }, uniform)
  const mean = Float64Array.from(se, (u, j) => {
    let sum = 0
    for (let i = 0; i < n; i++) sum += Math.max(0, x[i * m + j])
    return sum / n / u
  })
  const floor = Math.max(mean.reduce((a, b) => a + b, 0) / m, Number.EPSILON) * 0.01
  const h = new Float64Array(5 * m)
  for (let j = 0; j < m; j++) for (let k = 0; k < 5; k++) h[j * 5 + k] = shape[k * m + j] * Math.max(mean[j], floor) / 5 * se[j]
  return { g, h }
}
