import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { findCycle, formulaDag, splitLhs, stripNotes, wholeNote } from './formulaDag.ts'

// written by wigglystuff 0.6.3's own FormulaDAG (Python), so the port lays a graph out exactly as a notebook does
const fixture = JSON.parse(readFileSync(new URL('./formulaDag.fixture.json', import.meta.url), 'utf8'))

for (const [key, { input, expected, edges }] of Object.entries(fixture)) {
  test(`${key}: same state as the Python widget`, () => {
    const dag = formulaDag(input.formulas, input.parameters ?? {}, input.notes ?? {})
    assert.deepEqual(dag.edges, edges)
    for (const trait of Object.keys(expected)) assert.deepEqual(dag.state[trait], expected[trait], trait)
  })
}

test('the first top-level = splits a formula; braces and escaped braces are skipped', () => {
  assert.deepEqual(splitLhs(String.raw`\sum_{i=1} x = y`), [String.raw`\sum_{i=1} x`, ' y'])
  assert.equal(splitLhs(String.raw`\{a=b\}`)?.[0], String.raw`\{a`)
  assert.equal(splitLhs('= y'), null)
  assert.equal(splitLhs('x + y'), null)
})

test('notes unwrap to their body; a whole-formula note is found', () => {
  assert.equal(stripNotes(String.raw`\note{a}{x_{1}} + \note{b}{y}`), 'x_{1} + y')
  assert.equal(wholeNote(String.raw`\note{why}{d_1}`), 'why')
  assert.equal(wholeNote(String.raw`\note{why}{d_1} + 1`), null)
})

test('cycles and bad references are refused', () => {
  assert.deepEqual(findCycle(['a', 'b', 'c'], [['a', 'b'], ['b', 'c'], ['c', 'b']]), ['b', 'c', 'b'])
  assert.throws(() => formulaDag({ a: String.raw`a = \use{b}`, b: String.raw`b = \use{a}` }), /cycle/)
  assert.throws(() => formulaDag({ a: String.raw`a = \use{zz}` }), /unknown formula zz/)
  assert.throws(() => formulaDag({ a: String.raw`a = \tangle{p}` }), /missing configuration for parameter marker\(s\): p/)
  assert.throws(() => formulaDag({ a: 'a = 1' }, { p: { value: 1 } }), /not referenced/)
  assert.throws(() => formulaDag({ a: 'a = 1', b: String.raw`b = \tangle{p}` }, { p: { value: 1 } }, { n: 'x' }), /not referenced/)
})

test('fn values follow formulas in order; a throw or a non-finite value gives null', () => {
  const dag = formulaDag({
    a: { tex: String.raw`a = 2\tangle{p}`, args: ['p'], fn: (v) => 2 * v.p },
    b: { tex: String.raw`b = \use{a} + 1`, args: ['a'], fn: (v) => v.a + 1 },
    c: { tex: String.raw`c = 1/\use{b}`, args: ['b', 'p'], fn: (v) => { if (v.p > 5) throw new RangeError('too big'); return 1 / (v.b - 3) } },
  }, { p: { value: 1, min_value: 0, max_value: 10 } })
  assert.deepEqual(dag.state.outputs, { a: 2, b: 3, c: null })
  assert.deepEqual(dag.state.formulas.map((f) => f.inputs), [['p'], ['p'], ['p']])
  const later = dag.compute({ p: 6 })
  assert.deepEqual(later.outputs, { a: 12, b: 13, c: null })
  assert.equal(later.errors.c, 'RangeError: too big')
})
