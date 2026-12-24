/**
 * The five-factor PMF search solver (research/ftir_hips_chem/pmf_rust/src/lib.rs) as WebAssembly.
 * pmf5.wasm is a build product: `python research/ftir_hips_chem/pmf_rust/build_web.py --gallery` rebuilds it and
 * records its source in pmf5.build.json. Each call uses its own instance, so its memory goes with it.
 */
import { startingFactors } from './start.ts'

/** The Huber limit of each loss, in standard errors; 0 is the ordinary squared loss. */
export const limits = { robust_wide: 4 * Math.sqrt(12), standard: 0, robust: 4 } as const
export type Loss = keyof typeof limits
/** The unrotated fit and the five pushes the solver returns after it. */
export const pushes = [0, -0.0005, -0.001, -0.002, -0.003, -0.005] as const
export interface FitTask { x: Float64Array; se: Float64Array; loss: Loss; seed: number; push: number }
/** g: one row of five amplitudes per filter. h: five spectra. */
export interface FitResult { g: number[][]; h: number[][]; steps: number; converged: boolean }

interface Api {
  memory: WebAssembly.Memory
  buffer: (n: number) => number
  pmf_fit: (n: number, m: number, x: number, u: number, g: number, h: number, limit: number, info: number) => number
}

export async function fitFive(wasm: BufferSource, { x, se, loss, seed, push }: FitTask): Promise<FitResult> {
  const m = se.length, n = x.length / m, turn = pushes.indexOf(push as typeof pushes[number])
  if (!Number.isInteger(n) || n < 5 || m < 5 || turn < 0) throw Error('Invalid PMF task')
  const { instance } = await WebAssembly.instantiate(wasm, {}) as unknown as WebAssembly.WebAssemblyInstantiatedSource
  const api = instance.exports as unknown as Api
  const at = { g: api.buffer(30 * n), h: api.buffer(30 * m), info: api.buffer(8), x: api.buffer(n * m), u: api.buffer(m) }
  // a view is stale once memory grows, so each is made when it is used
  const view = (from: number, length: number) => new Float64Array(api.memory.buffer, from, length)
  const start = startingFactors(x, se, seed)
  view(at.x, n * m).set(x)
  view(at.u, m).set(se)
  view(at.g, 5 * n).set(start.g)
  view(at.h, 5 * m).set(start.h)
  if (api.pmf_fit(n, m, at.x, at.u, at.g, at.h, limits[loss], at.info)) throw Error('The PMF solver rejected these spectra.')
  const [steps, ok] = view(at.info, 8)
  const g = view(at.g + 40 * n * turn, 5 * n), h = view(at.h + 40 * m * turn, 5 * m)
  return {
    g: Array.from({ length: n }, (_, i) => Array.from(g.subarray(5 * i, 5 * i + 5))),
    h: Array.from({ length: 5 }, (_, k) => Array.from({ length: m }, (_, j) => h[5 * j + k])),
    steps, converged: !!ok,
  }
}
