import assert from 'node:assert/strict'
import { test } from 'node:test'
import { measureIn, pairVerdict, weakSignal } from './pmfTransfer.ts'

const cell = (error, gap, zero = 0) => ({ error, gap, zero })
const way = (over = {}) => ({ from: 'A', to: 'B', trained: 40, tested: 20,
  visiting: [cell(.08, .01), cell(.09, .015)], local: [cell(.07, 0), cell(.075, 0)], ...over })
const back = { ...way(), from: 'B', to: 'A' }

test('both directions within the gap under both weightings make a candidate', () => {
  assert.equal(pairVerdict([way(), back], .02).label, 'Candidate')
})

test('one weighting in one direction is enough to keep local, and the reason names it', () => {
  const v = pairVerdict([way({ visiting: [cell(.08, .01), cell(.12, .048)] }), back], .02)
  assert.equal(v.label, 'Keep local')
  assert.equal(v.why, 'A profiles at B add 4.8 pp of error.')
})

test('zero fits never count as good transfer', () => {
  const v = pairVerdict([way({ visiting: [cell(.01, 0, 10), cell(.01, 0, 10)], local: [cell(.01, 0, 10), cell(.01, 0, 10)] }), back], .02)
  assert.equal(v.label, 'Keep local')
  assert.match(v.why, /at B fitted zero/)
})

test('small samples and missing fits are named before anything else', () => {
  assert.equal(pairVerdict([way({ tested: 4 }), back], .02).label, 'Limited overlap')
  assert.match(pairVerdict([way({ visiting: null }), back], .02).why, /no usable fit/)
})

test('half of the local tests at zero marks a weak column', () => {
  assert.equal(weakSignal({ zero: 5 }, 10), true)
  assert.equal(weakSignal({ zero: 4 }, 10), false)
  assert.equal(weakSignal(null, 10), false)
  assert.equal(weakSignal({ zero: 0 }, 0), false)
})

test('a measure the other mode lacks falls back', () => {
  assert.equal(measureIn(true, 'Within limit'), 'Median error')
  assert.equal(measureIn(false, 'Test windows'), 'Median error')
  assert.equal(measureIn(true, 'Gap to local'), 'Gap to local')
})
