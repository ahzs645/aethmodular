/**
 * Baselines solved in this browser for a native analysis the stored network runs do not cover
 * (research/ftir_hips_chem/workflows/network_baselines_20261019.py and its supplements): AIRSpec with the
 * TypeScript port (lib/airspec, DF1 = 6, DF2 = 4) and VIBES with the WebAssembly solver (lib/vibes) on the
 * network background at its full rank and tau 0.1. Same methods and settings as the stored runs; the VIBES
 * solver here is the converged one (docs/notes/vibes-rank-and-wasm-2026-11-10.md), so it can differ slightly from
 * an early-stopped stored fit.
 */
import { airspecBaseline } from './airspec/airspec.ts'
import type { Trace } from './spartan.ts'

export const BROWSER_AIRSPEC = { df1: 6, df2: 4 }
export const BROWSER_VIBES_TAU = 0.1

/** AIRSpec on a raw trace: the corrected spectrum and its baseline over 1425–4000 cm⁻¹, or why it cannot run. */
export function solveAirspec(raw: Trace): { airspec: Trace; airspecBaseline: Trace } | { error: string } {
  const n = raw.wn.length
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(raw.y[i])) return { error: 'the spectrum has gaps (nonpositive single-beam pairs), which the spline cannot fit' }
  }
  try {
    const r = airspecBaseline(raw.wn, raw.y, BROWSER_AIRSPEC.df1, BROWSER_AIRSPEC.df2)
    const wn = raw.wn.slice(r.start, r.end), base = r.baseline.slice(r.start, r.end)
    return { airspecBaseline: { wn, y: base }, airspec: { wn, y: base.map((v, i) => raw.y[r.start + i] - v) } }
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) }
  }
}

/** VIBES on a raw trace with the network background: the corrected spectrum on the background's grid. */
export async function solveVibes(raw: Trace): Promise<{ vibes: Trace; rank: number; status: string }> {
  // loaded on demand: the background is about 1.5 MB and the solver a worker
  const [{ loadVibesBackground, fitVibes }, { resampleToGrid, gridWavenumbers }] = await Promise.all([
    import('./vibes/client.ts'), import('./vibes/resample.ts')])
  const bg = await loadVibesBackground()
  const { values } = resampleToGrid(raw.wn, raw.y, bg.meta.grid)
  const fit = await fitVibes(values, bg.meta.rank, BROWSER_VIBES_TAU)
  if (!fit.certified) throw new Error(`the solver did not reach a certified baseline (${fit.status})`)
  return { vibes: { wn: gridWavenumbers(bg.meta.grid), y: values.map((v, i) => v - fit.baseline[i]) }, rank: bg.meta.rank, status: fit.status }
}
