import assert from 'node:assert/strict'
import test from 'node:test'
import { splitHeading } from './heading.ts'

test('a section title splits into its topic and its finding', () => {
  assert.deepEqual(splitHeading('3. Season: winter at Santiago'), { topic: '3. Season', finding: 'Winter at Santiago' })
  assert.deepEqual(splitHeading("2. Air or volume? Delhi's air is as heavy"), { topic: '2. Air or volume?', finding: "Delhi's air is as heavy" })
  assert.deepEqual(splitHeading('2. The model: k 4 is kept'), { topic: '2. The model', finding: 'k 4 is kept' })
})

test('a title with nothing after its topic stays whole', () => {
  for (const t of ['4. MAC by season', '1. Can IMPROVE predict itself?']) assert.deepEqual(splitHeading(t), { topic: t, finding: null })
})
