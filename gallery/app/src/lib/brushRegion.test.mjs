import assert from 'node:assert/strict'
import { test } from 'node:test'
import { scaleLinear } from 'd3'
import { clampTo, insideShape, itemsInRegion, moveShape, pixelsFromRegion, regionContains, regionFromPixels, regionTest, shapePath } from './brushRegion.ts'

test('a box and a range include their edges; a range ignores y', () => {
  const box = { kind: 'box', x: [0, 2], y: [1, 3] }
  assert.equal(regionContains(box, 0, 1), true)
  assert.equal(regionContains(box, 2, 3), true)
  assert.equal(regionContains(box, 2.0001, 2), false)
  assert.equal(regionContains(box, 1, Number.NaN), false)
  const range = { kind: 'range', x: [5, 6] }
  assert.equal(regionContains(range, 5), true)
  assert.equal(regionContains(range, 6, 1e9), true)
  assert.equal(regionContains(range, 4.99), false)
})

test('a lasso is tested on the values, a concave outline and its edges included', () => {
  // an L-shaped outline: the notch (1.5, 1.5) is outside although it is inside the bounding box
  const L = { kind: 'lasso', points: [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]] }
  assert.equal(regionContains(L, 0.5, 0.5), true)
  assert.equal(regionContains(L, 1.5, 0.5), true)
  assert.equal(regionContains(L, 0.5, 1.5), true)
  assert.equal(regionContains(L, 1.5, 1.5), false)
  assert.equal(regionContains(L, 1, 1.5), true, 'on an edge')
  assert.equal(regionContains(L, 2, 0), true, 'a vertex')
  const test = regionTest(L)
  assert.equal(test(1.5, 1.5), false)
  assert.equal(test(3, 0.5), false, 'outside the bounding box')
  assert.equal(regionContains({ kind: 'lasso', points: [[0, 0], [1, 1]] }, 0.5, 0.5), false, 'two vertices enclose nothing')
})

test('pixel shapes become data regions through the inverse scales, and back', () => {
  const sx = scaleLinear().domain([0, 10]).range([0, 100])
  const sy = scaleLinear().domain([0, 50]).range([0, 100])
  const H = 100
  const invY = (py) => sy.invert(H - py)
  // drawn from the lower right to the upper left: the ranges are sorted
  const box = regionFromPixels({ kind: 'box', x0: 60, y0: 80, x1: 20, y1: 40 }, sx.invert, invY)
  assert.deepEqual(box, { kind: 'box', x: [2, 6], y: [10, 30] })
  assert.deepEqual(pixelsFromRegion(box, sx, (v) => H - sy(v)), { kind: 'box', x0: 20, x1: 60, y0: 80, y1: 40 })
  // a panel edge inverts to the domain's own end, so a clamped value on that edge is inside
  const edge = regionFromPixels({ kind: 'box', x0: 0, y0: 0, x1: 30, y1: 100 }, sx.invert, invY)
  assert.equal(regionContains(edge, clampTo(-7, sx.domain()), clampTo(99, sy.domain())), true)
  const lasso = regionFromPixels({ kind: 'lasso', points: [[0, 100], [100, 100], [0, 0]] }, sx.invert, invY)
  assert.deepEqual(lasso.points, [[0, 0], [10, 0], [0, 50]])
  assert.equal(regionFromPixels({ kind: 'lasso', points: [[0, 0], [1, 1]] }, sx.invert, invY), null)
})

test('items in a region: missing values are never selected', () => {
  const rows = [{ id: 'a', x: 1, y: 1 }, { id: 'b', x: 5, y: null }, { id: 'c', x: 9, y: 9 }, { id: 'd', x: null, y: 1 }]
  const val = (k) => (r) => (typeof r[k] === 'number' ? r[k] : null)
  assert.deepEqual(itemsInRegion(rows, { kind: 'box', x: [0, 10], y: [0, 10] }, val('x'), val('y')).map((r) => r.id), ['a', 'c'])
  assert.deepEqual(itemsInRegion(rows, { kind: 'range', x: [0, 6] }, val('x')).map((r) => r.id), ['a', 'b'])
})

test('a box moves inside its panel; a lasso does not move', () => {
  const box = { kind: 'box', x0: 10, y0: 10, x1: 30, y1: 40 }
  assert.equal(insideShape(box, 20, 20), true)
  assert.equal(insideShape(box, 31, 20), false)
  assert.deepEqual(moveShape(box, 100, -100, 100, 100), { kind: 'box', x0: 80, x1: 100, y0: 0, y1: 30 })
  assert.deepEqual(moveShape({ kind: 'range', x0: 40, x1: 20 }, -50, 0, 100, 100), { kind: 'range', x0: 0, x1: 20 })
  const lasso = { kind: 'lasso', points: [[0, 0], [1, 0], [1, 1]] }
  assert.equal(insideShape(lasso, 0.9, 0.1), false)
  assert.equal(moveShape(lasso, 5, 5, 100, 100), lasso)
  assert.equal(shapePath({ kind: 'range', x0: 5, x1: 2 }, 50), 'M2,0H5V50H2Z')
})
