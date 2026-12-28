import assert from 'node:assert/strict'
import test from 'node:test'
import { resample, scoreSmokes } from './smokeShapes.ts'

test('resampling reads a descending spectrum at ascending channels', () => {
  assert.deepEqual([...resample([30, 20, 10], [3, 2, 1], [10, 15, 20, 28, 30])].map(v => +v.toFixed(6)), [1, 1.5, 2, 2.8, 3])
})

test('a smoke made of two factors is recovered as their mixture', () => {
  const a = Float64Array.of(1, 0, 0, 0), b = Float64Array.of(0, 0, 0, 1), c = Float64Array.of(0, 1, 1, 0)
  const [s] = scoreSmokes({ grid: [40, 30, 20, 10], smokes: [{ label: 'x', runs: [{ name: 'Run 1', y: [250, 0, 0, 750] }] }] }, Float64Array.of(10, 20, 30, 40), [a, b, c])
  assert.deepEqual(s.mix.map(v => Math.round(v)), [75, 25, 0])
  assert.equal(s.cosine[2], 0)
})
