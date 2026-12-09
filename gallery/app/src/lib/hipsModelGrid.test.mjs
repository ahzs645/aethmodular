// The α × τ∞ picker's arithmetic (lib/hipsModelGrid.ts) on made-up optical depths: the gap is zero where the two
// corrections agree, the best ceiling minimises it, the early bend matches where the variances do, and the markers
// land between the right cells.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import * as G from './hipsModelGrid.ts'
import { correction } from './hipsLinearise.ts'
import { IMPROVE_HOLES, curveVariance, patternVariance, twoZoneFactor } from './hipsPattern.ts'

const near = (a, b, d, m) => assert.ok(Math.abs(a - b) <= d, `${m ?? ''}: ${a} vs ${b}`)
// a spread of optical depths like a dark site's: 0.5 to 1.5
const taus = Array.from({ length: 41 }, (_, i) => 0.5 + i / 40)

test('the grid: α from 60 down to 1 with White’s 10 on it, τ∞ from 1 to 6 by 0.2', () => {
  assert.equal(G.GRID_ALPHAS[0], 60)
  assert.equal(G.GRID_ALPHAS[G.GRID_ALPHAS.length - 1], 1)
  assert.ok(G.GRID_ALPHAS.includes(10))
  for (let i = 1; i < G.GRID_ALPHAS.length; i++) assert.ok(G.GRID_ALPHAS[i] < G.GRID_ALPHAS[i - 1], 'descending')
  assert.deepEqual([G.GRID_CEILINGS[0], G.GRID_CEILINGS[1], G.GRID_CEILINGS[G.GRID_CEILINGS.length - 1], G.GRID_CEILINGS.length], [1, 1.2, 6, 26])
})

test('the corrected-value gap is the RMS of ln(ours ÷ White’s) over the filters our curve can read', () => {
  const white = G.screenFactors(taus, 10)
  for (let i = 0; i < taus.length; i += 10) near(white[i], twoZoneFactor(taus[i], 10, IMPROVE_HOLES), 1e-12, 'factors')
  const g = G.fabsGap(taus, white, 3)
  const logs = taus.map((t, i) => Math.log(correction(t, 3) / white[i]))
  near(g.rms, Math.sqrt(logs.reduce((a, b) => a + b * b, 0) / logs.length), 1e-12, 'rms')
  assert.equal(g.n, taus.length); assert.equal(g.past, 0)
  // a ceiling under the darkest filters: those have no answer, and past 5 % the cell is empty
  const low = G.fabsGap(taus, white, 1.2)
  assert.equal(low.past, taus.filter((t) => t >= 1.2).length)
  assert.equal(G.usable(low), false)
  assert.equal(G.usable(G.fabsGap(taus, white, 1.49)), true, 'one filter of 41 past τ∞ is under 5 %')
  // the same correction on both sides is no gap at all
  const same = G.fabsGap(taus, taus.map((t) => correction(t, 2.5)), 2.5)
  near(same.rms, 0, 1e-12); near(same.ratio, 1, 1e-12)
})

test('the best ceiling for an α minimises the gap, and is never worse than any grid cell in its row', () => {
  const { white, cells } = G.gapTable(taus)
  const k = G.GRID_ALPHAS.indexOf(10)
  const best = G.bestCeiling(taus, white[k])
  assert.ok(best && !best.edge)
  for (const g of cells[k]) if (G.usable(g)) assert.ok(best.gap <= g.rms + 1e-12, `${best.gap} ≤ ${g.rms}`)
  for (const d of [-0.05, 0.05]) assert.ok(best.gap <= G.fabsGap(taus, white[k], best.value + d).rms + 1e-12, 'a local minimum')
  // with no pattern White's factor is 1, and ours is nearest it at the highest ceiling: the edge of the grid
  const flat = G.bestCeiling(taus, white[G.GRID_ALPHAS.indexOf(1)])
  assert.ok(flat.edge); near(flat.value, 6, 1e-6)
  // a stronger pattern goes with a lower ceiling
  assert.ok(G.bestCeiling(taus, white[G.GRID_ALPHAS.indexOf(30)]).value < best.value)
})

test('the best α for a ceiling is the inverse of the best ceiling for an α', () => {
  const a = G.bestAlpha(taus, 3)
  assert.ok(a && !a.edge)
  const back = G.bestCeiling(taus, G.screenFactors(taus, a.value))
  near(back.value, 3, 0.15, 'round trip')
})

test('the early bend: the gap is the difference of variances, matched at τ∞ = 2 ÷ White’s variance', () => {
  near(G.bendGap(10, 2.26), patternVariance(10) - curveVariance(2.26), 1e-12)
  near(G.bendGap(10, G.bendCeiling(10)), 0, 1e-12)
  assert.equal(G.bendCeiling(1), Infinity)
  const a = G.bendAlpha(5)
  near(patternVariance(a), curveVariance(5), 1e-9, 'α that bends like τ∞ 5')
  // IMPROVE's screen cannot bend as early as a ceiling under 2h/(1 − h) = 3.52
  const lowest = (2 * IMPROVE_HOLES) / (1 - IMPROVE_HOLES)
  assert.equal(G.bendAlpha(lowest - 0.01), null)
  assert.ok(G.bendAlpha(lowest + 0.01) > 100)
})

test('markers land between cells: linear for τ∞, logarithmic for α, either way round, clamped outside', () => {
  const c = G.axisPosition(G.GRID_CEILINGS, 2.26)
  near(c.pos, (2.26 - 1) / 0.2, 1e-9, 'τ∞ 2.26'); assert.equal(c.inside, true)
  near(G.axisPosition(G.GRID_ALPHAS, 10, true).pos, G.GRID_ALPHAS.indexOf(10), 1e-12)
  const between = G.axisPosition(G.GRID_ALPHAS, Math.sqrt(10 * 12), true)
  near(between.pos, G.GRID_ALPHAS.indexOf(12) + 0.5, 1e-9, 'geometric middle of 12 and 10')
  assert.deepEqual(G.axisPosition(G.GRID_ALPHAS, 1e9, true), { pos: 0, inside: false })
  assert.deepEqual(G.axisPosition(G.GRID_ALPHAS, 0.5, true), { pos: G.GRID_ALPHAS.length - 1, inside: false })
  assert.deepEqual(G.axisPosition(G.GRID_CEILINGS, 9), { pos: G.GRID_CEILINGS.length - 1, inside: false })
  assert.equal(G.axisPosition(G.GRID_CEILINGS, NaN), null)
  assert.deepEqual(G.nearestCell(10, 2.26), [G.GRID_ALPHAS.indexOf(10), 6])
  assert.deepEqual(G.nearestCell(11.5, 3.05), [G.GRID_ALPHAS.indexOf(12), 10])
})
