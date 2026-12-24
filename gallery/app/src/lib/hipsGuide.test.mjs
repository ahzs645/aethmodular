import assert from 'node:assert/strict'
import { test } from 'node:test'
import { flagCounts, trialCut, trialReading, trialRule } from './hipsGuide.ts'
import { CENTRAL_CEILING as c, correction } from './hipsLinearise.ts'

test('the flag includes its boundary and counts sites once, independently of the ceiling', () => {
  const rows = [{ code: 'A', tau: .45 }, { code: 'A', tau: .51 }, { code: 'B', tau: .44 }]
  const result = flagCounts(rows, .45)
  assert.deepEqual([...result.bySite], [['A', 2]])
  assert.equal(result.total, 2)
  assert.equal(flagCounts(rows, .30).bySite.size, 2)
  for (const bad of ['', 'NaN', 'Infinity', '-2', '2']) assert.equal(trialCut(bad), .45)
  assert.equal(trialCut('0.35'), .35)
})

test('the worked example and the fits use the same three rules, with a separate flag', () => {
  assert.equal(trialReading(.45, c, 'step', .45).factor, correction(.45, c))
  assert.equal(trialReading(.45, c, 'excess', .45).factor, 1)
  assert.ok(Math.abs(trialReading(.450000001, c, 'excess', .45).factor - 1) < 1e-8)
  assert.equal(trialReading(.44, c, 'excess', .45).adjusted, .44)
  assert.equal(trialReading(.44, c, 'all', .45).flagged, false)
  assert.ok(trialReading(.44, c, 'all', .45).factor > 1)
  assert.equal(trialRule('all', .45).from, null)
  for (const rule of ['step', 'all', 'excess']) {
    assert.ok(Number.isNaN(trialReading(c, c, rule, .45).adjusted))
  }
})
