import test from 'node:test'
import assert from 'node:assert/strict'
import { agreement } from './stats.ts'
import { experimentDate, experimentGroups, sharesPage } from './experimentIndex.ts'
import { EXPERIMENTS } from './experiments.ts'
import { closeoutReview } from './closeoutReview.ts'

test('seasonal comparison separates an additive offset from strength of association', () => {
  const points = [1, 2, 3].map(x => ({ x, y: x + 5 }))
  assert.deepEqual(agreement([...points, { x: NaN, y: 0 }]), { n: 3, rms: 5, r2: 1 })
  assert.deepEqual(agreement([]), { n: 0, rms: null, r2: null })
  assert.deepEqual(agreement([{ x: 1, y: 1 }]), { n: 1, rms: 0, r2: null })
  assert.equal(agreement(points.map(p => ({ ...p, y: 0 }))).r2, null)
})

test('the closeout and the six-figure export use the same figures, in order, with the same controls', () => {
  const study = EXPERIMENTS.find(s => s.key === 'closeout')
  const review = closeoutReview('2026-11-07', 'verified', true)
  assert.deepEqual(study.steps.map(s => [s.id, s.query]), review.items.map(i => [i.chart, i.view.q]))
})

test('each guide step has a unique chart destination within its guide', () => {
  assert.equal(new Set(EXPERIMENTS.map(s => s.key)).size, EXPERIMENTS.length)
  for (const study of EXPERIMENTS) {
    assert.ok(study.steps.length > 1)
    assert.equal(new Set(study.steps.map(s => s.id)).size, study.steps.length, study.key)
    for (const step of study.steps) assert.ok(step.id && step.tab && step.label)
  }
})

test('the topic and date indexes cover the same guides with unique chronological report keys', () => {
  const topics = experimentGroups(EXPERIMENTS, 'topic', '').flatMap(g => g.items)
  const dates = experimentGroups(EXPERIMENTS, 'date', '')
  const reports = dates.flatMap(g => g.items)
  assert.equal(topics.length, EXPERIMENTS.length)
  assert.deepEqual(new Set(reports.map(r => r.key)), new Set(topics.map(r => r.key)))
  assert.equal(new Set(reports.map(r => r.value)).size, reports.length)
  assert.equal(dates.at(-1).label, 'No report date')
  assert.equal(dates.find(g => g.label === 'Dec 11, 2026').items.length, 2)
  const iso = reports.map(r => r.date ?? '')
  assert.deepEqual(iso, [...iso].sort().reverse())
  for (const study of EXPERIMENTS) {
    const days = (study.updates ?? []).map(u => u.date)
    assert.deepEqual(days, [...days].sort(), study.key)
    for (const day of days) assert.equal(new Date(day).toISOString().slice(0, 10), day)
  }
})

test('report searches respect the day, source date and question without creating a new experiment', () => {
  const record = { id: 'context', title: 'Study context', sourceDate: '2026-11-09', charts: [] }
  assert.equal(experimentDate(record.sourceDate), 'Nov 9, 2026')
  const matches = experimentGroups(EXPERIMENTS, 'date', 'Nov 9', record)
  assert.equal(matches.length, 1)
  assert.deepEqual(matches[0].items.map(r => r.key), ['closeout', 'context'])
  assert.equal(matches[0].items[1].guide, undefined)
  assert.equal(experimentGroups(EXPERIMENTS, 'date', 'HIPS 2026-11-24')[0].items[0].value, 'bend@2026-11-24')
  assert.equal(experimentGroups(EXPERIMENTS, 'topic', 'Testing the assumed ceiling')[0].items[0].key, 'bend')
})

test('history matches require the exact page and tab, including the meeting key', () => {
  const match = (tab, page) => sharesPage(EXPERIMENTS.find(s => s.key === 'transfer'), { charts: [{ tab, page }] })
  assert.equal(match('meeting', 'followup'), true)
  assert.equal(match('meeting', 'hips-checks'), false)
  assert.equal(match('other', 'followup'), false)
  assert.equal(match('meeting', null), false)
})
