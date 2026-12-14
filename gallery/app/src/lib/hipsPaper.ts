import { bisectRight } from 'd3'
import { CENTRAL_CEILING as P, correction, DEFAULT_PAST_TAU as CUT, DEPOSIT_AREA_CM2, linearise, opticalDepth, saturate } from './hipsLinearise.ts'
import { IMPROVE_HOLES, composite, twoZone } from './hipsPattern.ts'
import networkData from './hipsNetworkData.json' with { type: 'json' }
import soot from './flameSoot.json' with { type: 'json' }
import data from './hipsPaperData.json' with { type: 'json' }

export { networkData, data, P, CUT, soot }
export type Order = keyof typeof data.loss
export const area = DEPOSIT_AREA_CM2
export const orders: Record<Order, string> = {
  prev: 'Previous TOR', csn: 'CSN pairs', neigh: 'Adjacent TOR', M: 'Same-day TOR', tau: 'HIPS itself',
}

// The equal-conditions view holds exposed area constant. IMPROVE spacing is inferred from a
// 0.33 mm dot and a triangular lattice. SPARTAN is the approximate count
// across BIBU-0017-1 (Oxford et al. Fig. S7), not an Addis specification.
export const diameter = 20 * Math.sqrt(area / Math.PI)
export const screens = {
  IMPROVE: { open: IMPROVE_HOLES * 100, pitch: .33 / Math.sqrt(2 * Math.sqrt(3) * IMPROVE_HOLES / Math.PI) },
  CSN: { open: 28.3, pitch: .2 },
  SPARTAN: { open: 81, pitch: diameter / 13.6 },
}
export type Screen = keyof typeof screens
export type Mesh = { alpha: number; h: number; clumps?: boolean }
export type Deposit = 'Uniform' | 'Clumped' | Mesh
export const depositTypes = ['Warren mesh', 'Mesh + clumps', 'Clumped', 'Uniform'] as const
export type DepositKind = typeof depositTypes[number]
export function depositFor(kind: DepositKind, alpha: number, h: number): Deposit {
  return kind === 'Uniform' || kind === 'Clumped' ? kind : {alpha,h,clumps:kind === 'Mesh + clumps'}
}
export const meshDepth = (L: number, m: Mesh) =>
  m.clumps ? composite(L,m.alpha,P,m.h) : twoZone(L,m.alpha,m.h)
export const fieldWidth = (detail:boolean, exposed = area) => 20 * Math.sqrt(exposed / Math.PI) / (detail ? 5 : 1)

export function sampling(screen: Screen, actual: boolean, equalVolume = 7.2) {
  const { area: exposed, flow, alpha } = networkData[screen]
  const volume = flow * 60 * 24 / 1000
  return actual
    ? { exposed, first:volume/4, volume, flow, alpha }
    : { exposed:area, first:1.8, volume:equalVolume, flow:null, alpha:10 }
}

/** Ideal absorption per unit air stays fixed. Only the volume of the sample changes. */
export function sampleAir(ideal: number, volume: number, deposit: Deposit = 'Clumped', exposed = area) {
  const L = opticalDepth(ideal, volume, exposed)
  const tau = deposit === 'Uniform' ? L : deposit === 'Clumped' ? saturate(L, P) : meshDepth(L, deposit)
  return { L, tau, reported: tau * 100 * exposed / volume, transmission: Math.exp(-tau) }
}

// The calibration x axis is EC per area on the paired quartz filter, not total mass.
// Use the same initial slope for both scenarios, as in Fig. 3B of the draft.
export function flameResponse(ec: number, mesh?: Mesh) {
  const L = soot.fit.a * ec
  return {
    L, fitted: saturate(L, soot.fit.p),
    compare: mesh ? meshDepth(L, mesh) : saturate(L, P),
  }
}

export const modelDepth = (fit: typeof data.fits[number], mass: number) => {
  const x = fit.a * mass
  if (fit.id === 'gamma') return fit.shape * Math.log1p(x / fit.shape)
  return fit.id === 'hyper' ? saturate(x, fit.shape) : x
}

// Match the paper's interpolation exactly. CSN interpolates the ratio before taking its reciprocal.
const curves = Object.fromEntries(Object.entries(data.loss).map(([k, s]) => [k, [...s.points].sort((a,b) => a.x - b.x)]))
export function lossAt(order: Order, tau: number): number | null {
  const a = curves[order]
  if (tau < a[0].x || tau > a[a.length - 1].x) return null
  const i = bisectRight(a.map(d => d.x), tau)
  const left = a[i-1], right = a[i]
  if (!right || tau === left.x) return left.y
  const f = (tau - left.x) / (right.x - left.x)
  const y = (v: number) => order === 'csn' ? 1 / (1 - v / 100) : v
  const interpolated = y(left.y) * (1 - f) + y(right.y) * f
  return order === 'csn' ? 100 * (1 - 1 / interpolated) : interpolated
}

export function factors(tau: number) {
  const full = correction(tau, P)
  return { full, step: tau > CUT ? full : 1, excess: tau > CUT ? full / correction(CUT, P) : 1 }
}

export function projection(s: typeof data.trial[number]['scenarios'][number], volume: number) {
  const i = Math.round(volume * 20) - 10
  if (i < 0 || i >= s.counts.length || Math.abs((i+10)/20 - volume) > 1e-8) throw RangeError('Volume must be on the trial grid')
  return { above: s.counts[i], depth: saturate(volume * s.q90, s.ceiling), target: linearise(CUT, s.ceiling) / s.q90 }
}
