import test from 'node:test'
import assert from 'node:assert/strict'
import { dailyIr, matchPairs } from './dateMatches.ts'

const days = [
  { start: '2024-02-28T07:00', bc: { IR: 0 } },
  { start: '2024-02-29T07:00', bc: { IR: null } },
  { start: '2024-03-01T07:00', bc: { IR: 2 } },
  { start: '2024-03-02T07:00', bc: { IR: 1 } },
]
test('date candidates use local calendar labels, keep zeros and omit missing bins', () => {
  assert.deepEqual(dailyIr(days)('2024-02-29').map(d => [d.offset, d.value]), [[-1, 0], [1, 2]])
  assert.deepEqual(dailyIr(days)(''), [])
})

test('multiple IR dates count once per paired physical filter, with missing evidence kept distinct', () => {
  const pair = { id: 'a', code: 'ETAD', 'HIPS Fabs': 0, 'EC (FTIR)': 0, date: '2024-02-29' }
  const matches = matchPairs([pair, { ...pair, id: 'b', date: '2024-03-01' },
    { ...pair, id: 'c', date: '2024-05-01' }, { ...pair, id: 'd', code: 'OTHER' },
    { ...pair, id: 'e', 'EC (FTIR)': null }, { ...pair, id: 'f', 'HIPS Fabs': null }], { ETAD: days })
  assert.deepEqual(matches.map(p => p.status), ['Nearby only', 'Same day', 'No match', 'Unknown'])
})
