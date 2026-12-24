import assert from 'node:assert/strict'
import { test } from 'node:test'
import { mapPmfLink } from './pmfLinks.ts'

const map = s => Object.fromEntries(new URLSearchParams(mapPmfLink(s) ?? 'unchanged=1'))

test('a current link is left alone', () => {
  for (const s of ['', '?pmf.view=network&networkpmf.source=ETAD', '?replay.group=Additional', '?pmf.view=network&fixed.window=C-H'])
    assert.equal(mapPmfLink(s), null)
})

test('the advanced dashboard opens the merged view', () => {
  assert.deepEqual(map('?pmf.view=advanced&fixed.curve=ZAPR'), { 'pmf.view': 'fixed', 'fixed.curve': 'ZAPR' })
})

test('a repeated link keeps its own pair and measure, defaults included', () => {
  assert.deepEqual(map('?networkpmf.validation=Repeated&networkpmf.source=ETAD'), { 'networkpmf.source': 'ZAJB',
    'networkpmf.mode': 'Repeated', 'networkpmf.target': 'ZAPR', 'networkpmf.metric': 'Gap to local' })
  assert.deepEqual(map('?networkpmf.validation=Repeated&temporal.source=ETBI&temporal.target=ETAD&temporal.metric=P90+error'),
    { 'networkpmf.mode': 'Repeated', 'networkpmf.source': 'ETBI', 'networkpmf.target': 'ETAD', 'networkpmf.metric': '90th percentile' })
})

test('a single link keeps its pair and forgets the hidden repeated one', () => {
  assert.deepEqual(map('?networkpmf.source=ZAPR&temporal.source=ETBI'), { 'networkpmf.source': 'ZAPR' })
})

test('an open profile dialog keeps the window it was drawn with', () => {
  assert.deepEqual(map('?pair.open=single&fixed.window=C%E2%80%93H'),
    { 'fixed.window': 'C–H', 'pair.compare': 'yes', 'networkpmf.window': 'C–H' })
})

test('changed dominant becomes a switch, and a tile prefix is kept', () => {
  assert.deepEqual(map('?replay.group=Changed+dominant'), { 'replay.changed': 'on' })
  assert.deepEqual(map('?t3.replay.group=Changed+dominant&t3.networkpmf.validation=Single'), { 't3.replay.changed': 'on' })
})
