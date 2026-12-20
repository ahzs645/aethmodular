import assert from 'node:assert/strict'
import { test } from 'node:test'
import fs from 'node:fs'
import { buildIndex } from '../../scripts/build-chart-index.mjs'
import { QUESTIONS, RESEARCH_CHECKS } from './researchQuestions.ts'

test('the ⌘K chart index matches the source (run npm run index:charts after adding a chart)', () => {
  const saved = JSON.parse(fs.readFileSync(new URL('../chartIndex.json', import.meta.url), 'utf8'))
  assert.deepEqual(saved, JSON.parse(JSON.stringify(buildIndex())))
  // every chart has a title and a place
  for (const c of saved.charts) assert.ok(c.title && c.tab, JSON.stringify(c))
  assert.ok(saved.charts.length > 140)
  for (const id of ['vibes-validation-recovery', 'vibes-validation-errors',
    'vibes-validation-traces', 'vibes-validation-blanks', 'vibes-validation-runtime', 'vibes-validation-reference']) {
    assert.ok(saved.charts.some((c) => c.id === id && c.tab === 'baseline'), `Shared figure ${id} must be searchable on Baselines`)
  }
  for (const suffix of ['benchmarks', 'timeline', 'seasons', 'diurnal', 'events', 'readiness']) {
    const id = `aeth-addis-study-${suffix}`
    assert.ok(saved.charts.some(c => c.id === id && c.tab === 'aethalometer' && c.page === 'addis-study'),
      `Study figure ${id} must open its section page`)
  }
})

test('chart search follows all public instrument pages and availability views', () => {
  const { charts } = JSON.parse(fs.readFileSync(new URL('../chartIndex.json', import.meta.url), 'utf8'))
  for (const [tab, file, registry] of [
    ['aethalometer', '../sections/instruments/pages.ts', 'AETH_PAGES'],
    ['availability', '../pages/DataAvailabilityPage.tsx', 'AVAILABILITY_VIEWS'],
  ]) {
    const source = fs.readFileSync(new URL(file, import.meta.url), 'utf8').split('export const ' + registry)[1].split('\n]')[0]
    const pages = [...source.matchAll(/key: '([^']+)', label:/g)].map(m => m[1])
    assert.deepEqual(new Set(charts.filter(c => c.tab === tab).map(c => c.page)), new Set(pages))
  }
  assert.ok(charts.filter(c => c.tab === 'availability').length >= 11)
  assert.equal(charts.find(c => c.id === 'aq-min-missing')?.page, 'quality')
  assert.equal(charts.find(c => c.id === 'aeth-overview-peaks')?.page, 'overview')
  assert.ok(!charts.some(c => c.file.startsWith('components/dashboard/') && c.tab === 'aethalometer'))
})

test('identical search destinations collapse and the optical and spectral pilots stay distinct', () => {
  const { charts } = JSON.parse(fs.readFileSync(new URL('../chartIndex.json', import.meta.url), 'utf8'))
  const keys = charts.map(c => JSON.stringify([c.tab, c.meeting, c.id, c.title]))
  assert.equal(new Set(keys).size, keys.length)
  assert.ok(!charts.some(c => c.component === 'PageChoices'))
  assert.equal(charts.find(c => c.id === 'baseline-spectral-sites').title, 'Every corrected spectrum: two local bands')
  assert.equal(charts.find(c => c.id === 'baseline-optical-sites').title, 'Every filter with HIPS and frozen FTIR EC')
})

test('each concept cites a unique meeting figure that can be opened from chart search', () => {
  const { charts } = buildIndex()
  assert.equal(new Set(RESEARCH_CHECKS.map(c => c.figure)).size, RESEARCH_CHECKS.length)
  for (const check of RESEARCH_CHECKS) {
    assert.equal(charts.filter(c => c.tab === 'meeting' && c.id === check.figure).length, 1, check.figure)
    assert.ok(check.questions.length && check.questions.every(id => QUESTIONS.some(q => q.id === id)), check.label)
  }
  for (const q of QUESTIONS) assert.ok(RESEARCH_CHECKS.some(c => c.questions.includes(q.id)), q.id)
})

test('type search covers the walkthrough, meeting graph and switchable chart encodings',()=>{
  const { charts } = JSON.parse(fs.readFileSync(new URL('../chartIndex.json',import.meta.url),'utf8'))
  assert.ok(charts.every(c=>c.types.length && new Set(c.types).size === c.types.length))
  const air = charts.find(c=>c.id==='hp-air')
  assert.equal(air.page,'hips-paper')
  assert.equal(air.tab,'hips-loading')
  assert.ok(air.types.includes('Filter simulation'))
  const graph=charts.find(c=>c.id==='wp-equations')
  assert.equal(graph.meeting,'hips-warren')
  assert.ok(graph.types.includes('Connected equations'))
  assert.ok(charts.some(c=>['Violin plot','Beeswarm','Box plot'].every(t=>c.types.includes(t))))
})
