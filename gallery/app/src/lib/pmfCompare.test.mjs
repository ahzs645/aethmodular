import assert from 'node:assert/strict'
import { test } from 'node:test'
import { alignShapes, chainRule, chainShapes, compareShapes, snapshots } from './pmfCompare.ts'

test('matching maximizes the total cosine, preserves the original numbering and uses each factor once', () => {
  const a = [[1, 0], [0, 1]], b = [[0, 4], [3, 0]]
  assert.deepEqual(alignShapes(a, b), [{ index: 1, cosine: 1 }, { index: 0, cosine: 1 }])
  const rank7 = Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (_, j) => Number(i === j)))
  assert.deepEqual(alignShapes(rank7, rank7.slice().reverse()).map(m => m.index), [6, 5, 4, 3, 2, 1, 0])
  const tricky = alignShapes([[1, 1], [1, 0]], [[1, 0], [0, 1]])
  assert.deepEqual(tricky.map(m => m.index), [1, 0])
})

test('tracking uses only the selected dates, retains missing fits and follows a factor through a swap', () => {
  const left = { profiles: [[0, 1], [1, 0]] }, right = { profiles: [[1, 0], [0, 1]] }
  const periods = ['a', 'b', 'c'].map(first => ({ first, train: [12, 16] }))
  const frames = snapshots({ sites: ['A', 'B'], periods }, { fits: [
    { source: 'A', tests: ['a', 'b'], library: left }, { source: 'A', tests: ['c'], library: right },
    { source: 'B', tests: ['b', 'c'], library: right }, { source: 'A_B', tests: ['a'], library: right },
  ] }, 0, 1)
  const comparison = compareShapes(frames, 'both', 0)
  assert.equal(comparison[0].factors[0].cosine, null)
  assert.equal(comparison[1].factors[0].right, 1)
  assert.equal(comparison[2].factors[0].left, 1)
  const history = compareShapes(frames, 'left', 0)
  assert.equal(history[2].factors[0].right, 1)
  assert.equal(history[2].factors[0].cosine, 1)
  const missing = compareShapes(frames.map(s => ({ ...s, left: undefined })), 'left', 0)
  assert.ok(missing.every(s => !s.factors.length))
})

// Two factors drift slowly apart from the first library until each looks more like the other's start.
const turn = d => [Math.cos(d * Math.PI / 180), Math.sin(d * Math.PI / 180), 0]
const lib = (...angles) => ({ profiles: angles.map(turn) })
const frames = (left, right = []) => left.map((l, i) => ({ date: 'w' + i, cutoff: '', counts: [20, 20], left: l, right: right[i] }))

test('labels are carried from window to window, so a slow drift never swaps two factors', () => {
  // the third channel keeps the two apart on the way round
  const drift = [[[1, 0, 0], [.5, 1, 0]], [[1, 0, .5], [.6, .9, 0]], [[.8, .3, .9], [.8, .7, 0]], [[.4, .6, .9], [.9, .5, 0]], [[.2, 1, .5], [1, .3, 0]]]
    .map(profiles => ({ profiles }))
  // against the first library the last one matches the other way round
  assert.deepEqual(alignShapes(drift[0].profiles, drift[4].profiles).map(m => m.index), [1, 0])
  const steps = chainShapes(drift)
  assert.ok(steps.every(w => w[0].index === 0 && w[1].index === 1))
  const partner = lib(0, 90)
  const rows = compareShapes(frames(drift, drift.map(() => partner)), 'both', 0)
  assert.ok(rows.every(r => r.factors[0].left === 0))
  // over time, the baseline cosine belongs to the tracked factor and the direct match is still reported
  const last = compareShapes(frames(drift), 'left', 0)[4].factors[0]
  assert.equal(last.right, 0)
  assert.ok(Math.abs(last.cosine - .2 / Math.sqrt(1.29)) < 1e-12)
  assert.equal(last.closest, 1)
})

test('refits stored in another order keep their labels and cosine', () => {
  const a = lib(0, 60), swapped = lib(61, 1), other = lib(5, 90)
  const rows = compareShapes(frames([a, swapped, a], [other, other, other]), 'both', 0)
  assert.deepEqual(rows.map(r => r.factors[0].left), [0, 1, 0])
  assert.ok(rows.every(r => r.factors[0].right === 0 && r.factors[0].cosine > .99 && !r.factors[0].broken))
  const back = compareShapes(frames([a, swapped, a]), 'left', 2)
  assert.deepEqual(back.map(r => r.factors[1].left), [1, 1, 1])
  assert.equal(back[2].factors[1].cosine, 1)
})

test('a weak or ambiguous step breaks the chain and an unchanged or missing library does not', () => {
  const a = lib(0, 80)
  const [first, same, none, weak] = chainShapes([a, a, undefined, lib(40, 85)])
  assert.ok(first.every(l => l.step === null) && same.every(l => l.step === null))
  assert.equal(none, null)
  assert.equal(weak[0].step.from, 1)
  assert.ok(weak[0].step.weak && weak[0].step.cosine < chainRule.cosine)
  assert.ok(!weak[1].step.weak && !weak[1].step.ambiguous)
  // two nearly identical shapes could trade names at almost no cost
  const [, close] = chainShapes([lib(0, 3), lib(1, 4)])
  assert.ok(close.every(l => l.step.ambiguous && !l.step.weak))
  assert.ok(compareShapes(frames([a, lib(40, 85)]), 'left', 0)[1].factors[0].broken)
})
