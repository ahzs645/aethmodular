import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fixture } from '../../tests/fixedPmfFixture.mjs'
import { identifyRun, projectPack } from './fixedPmf.ts'
import { defaults, evaluate, fingerprint, openNetwork, planNetwork, saveNetwork, summarize } from './networkPmf.ts'

const options = { ...defaults, rank: '2', budget: '600' }
const makeRun = () => identifyRun(projectPack(fixture({ training: true, dated: true })))
const evaluateRows = plan => plan.splits.map(source => evaluate({ source, options },
  { errors: plan.errors, tests: plan.splits.map(s => s.test) }))

test('hold out whole dates per physical site after particle-size flags, even for archived filters', async () => {
  const run = await makeRun()
  run.byId.get('ZAPR-0011').date = run.byId.get('ZAPR-0012').date
  run.byId.get('ZAPR-0013').ref = true
  const plan = planNetwork(run, options, { 'TEST-0001': 'PM10' })
  assert.deepEqual(plan.omitted, ['TEST-0001'])
  const [{ train, test }] = plan.splits
  assert.equal(train.length, 11)
  assert.equal(test.length, 4)
  assert.ok(train.every(s => s.date < test[0].date))
  assert.ok(test.some(s => s.id === 'ZAPR-0013'))
  const results = evaluateRows(plan)
  const c = summarize(results, 0, 0, 0, 0)
  assert.equal(c.delta, 0)
  assert.equal(c.passed, 0)
  assert.equal(summarize(results, 0, 0, 0, 1).passed, 4)
})

test('no held-out values influence training, all rows score identical columns, insufficient sources stay empty', async () => {
  const run = await makeRun()
  const first = planNetwork(run, options, {})
  const before = evaluateRows(first)
  assert.match(before[0].library.error, /training filters/)
  assert.deepEqual(before[1].scores.map(s => s.map(x => x.length)), [[1, 3], [1, 3]])
  assert.equal(summarize(before, 0, 1, 0, .1), null)
  assert.equal(summarize(before, 1, 0, 0, .1).delta, null)
  run.byId.get('ZAPR-0014').x.fill(-1)
  const after = evaluateRows(planNetwork(run, options, {}))
  assert.deepEqual(before[1].library, after[1].library)
  assert.equal(after[1].scores[0][1][2], 1)
  assert.equal(summarize(after, 1, 1, 0, .1).zero, 1)
  assert.notDeepEqual(before[1].scores, after[1].scores)
})

test('saved network must match input, wavelengths, exclusions and diagnostics, and always recomputes predictions', async () => {
  const run = await makeRun()
  const plan = planNetwork(run, options, {})
  const results = evaluateRows(plan)
  const model = await saveNetwork(plan, options, await fingerprint(run, plan), results)
  const reordered = Object.fromEntries(Object.entries(options).reverse())
  assert.equal((await saveNetwork(plan, reordered, model.input, results)).digest, model.digest)
  const text = JSON.stringify(model)
  const opened = await openNetwork(run, {}, text)
  assert.deepEqual(opened.model, model)
  assert.deepEqual(evaluate({ source: plan.splits[1], options, saved: model.libraries[1] },
    { errors: plan.errors, tests: plan.splits.map(s => s.test) }), results[1])
  model.libraries[1].profiles[0][0] *= 2
  model.libraries[1].trials[0].steps++
  await assert.rejects(openNetwork(run, {}, JSON.stringify(model)), /intact/)
  await assert.rejects(openNetwork(run, { 'ZAPR-0004': 'PM10' }, text), /intact/)
  run.byId.get('ZAPR-0003').x[0]++
  await assert.rejects(openNetwork(run, {}, text), /intact/)
  assert.throws(() => planNetwork(run, { ...options, holdout: '99' }, {}), /Invalid/)
})
