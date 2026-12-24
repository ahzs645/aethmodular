import { test } from 'node:test'
import assert from 'node:assert/strict'
import { identifyRun, projectPack } from './fixedPmf.ts'
import { sliceWindows, unpackWindows } from './pmfArchive.ts'
import { digest, evaluate, fingerprint, planNetwork } from './networkPmf.ts'
import { asOptions, assessPair, finishTemporal, preset, readTemporal, schedule, summarizePeriods,
  encodeProfiles, openProfiles, temporalDefaults, testBlocks, windowProfiles } from './temporalPmf.ts'
import { fixture } from '../../tests/fixedPmfFixture.mjs'
import { addisProjections, changedDominant, compareMass, readReplay } from './addisReplay.ts'

const o = { ...temporalDefaults, rank: '2', starts: '1', budget: '600', first: '2023-07', last: '2024-03' }
const pairs = [{ a: 0, b: 1, km: 112 }]
async function study() {
  const run = await identifyRun(projectPack(fixture({ training: true, dated: true })))
  run.byId.delete('TEST-0001')
  for (const [k, [id, row]] of [...run.byId].entries()) {
    row.date = new Date(Date.UTC(2023, k, 1)).toISOString().slice(0, 10)
    run.byId.set(id.replace('ZAPR', 'ETAD'), { ...row, id: row.id.replace('ZAPR', 'ETAD') })
  }
  const plan = planNetwork(run, asOptions(o), {})
  const calendar = schedule(plan, o, pairs)
  const results = calendar.tasks.map(task => evaluate({ source: task.source, options: asOptions(o) },
    { tests: testBlocks(task, calendar), errors: plan.errors }))
  const input = await fingerprint(run, plan)
  const data = await finishTemporal(plan, o, input, calendar, results)
  return { plan, calendar, data, input, grid: run.grid, results }
}

test('rolling origins keep all earlier training strictly before the same calendar test at both sites', async () => {
  const { plan, calendar, data } = await study()
  assert.equal(calendar.tasks.length, 9)
  const tested = new Set()
  for (const f of calendar.folds) for (const split of f.splits) {
    assert.ok(split.train.every(s => s.date < f.cut))
    assert.equal(split.test.length, 3)
    for (const s of split.test) {
      assert.ok(s.date >= f.first && s.date < f.end && !tested.has(s.id))
      tested.add(s.id)
    }
  }
  assert.equal(data.failures, 0)
  const c = summarizePeriods(data.periods, 0, 1, 0)
  assert.equal(c.n, 9)
  assert.equal(c.gap, 0)
  assert.ok(data.periods.every(p => p.rows[2].cells.every(cell => cell.length === 2)))
  const shifted = schedule(plan, { ...o, history: '6', gap: '1', last: '2024-01' }, pairs)
  const last = shifted.folds[2]
  assert.equal(last.from, '2023-06')
  assert.equal(last.cut, '2023-12')
  assert.equal(last.splits[0].train.length, 6)
  assert.equal(last.splits[0].test.length, 1)
  assert.throws(() => schedule(plan, { ...o, last: '2022-01' }, pairs))
})

test('saved windows cannot be reused after changing the training cohort, cutoff or duration', async () => {
  const { plan, input, data } = await study()
  const saved = await readTemporal(JSON.stringify(data), plan, input)
  const sub = preset(saved, { ...o, first: '2023-10', last: '2023-12' })
  assert.equal(sub.periods.length, 1)
  for (const changes of [{ gap: '1' }, { history: '6' }, { first: '2023-08' }, { last: '2024-02' }, { months: '6' }]) {
    assert.equal(preset(saved, { ...o, ...changes }), null)
  }
  await assert.rejects(readTemporal(JSON.stringify(data), plan, 'other'))
  data.periods[0].train[0]++
  await assert.rejects(readTemporal(JSON.stringify(data), plan, input))
})

test('private window profiles preserve each fit and reject damaged files or mismatched studies', async () => {
  const { plan, grid, input, calendar, results, data } = await study()
  const profiles = windowProfiles(plan, grid, input, o, calendar, results.map(r => r.library))
  const file = await encodeProfiles(profiles)
  const open = f => openProfiles(f, plan, grid, input, pairs)
  const saved = await open(file)
  assert.deepEqual(saved, profiles)
  const rescored = calendar.tasks.map((task, i) => evaluate({
    source: task.source, options: asOptions(o), saved: saved.fits[i].library,
  }, { tests: testBlocks(task, calendar), errors: plan.errors }))
  assert.deepEqual((await finishTemporal(plan, o, input, calendar, rescored)).periods, data.periods)
  await assert.rejects(open(file.slice(0, -1)), /intact/)
  await assert.rejects(openProfiles(file, plan, grid, 'other', pairs), /intact/)
  await assert.rejects(openProfiles(file, plan, grid, input, []), /intact/)
  for (const change of [
    p => { p.fits[0].training.pop() },
    p => { p.fits[0].tests[0] = '2024-11' },
    p => { p.fits[0].library.profiles[0][0] = -1 },
    p => { p.grid[0] += 1 },
  ]) {
    const changed = structuredClone(profiles)
    change(changed)
    await assert.rejects(open(await encodeProfiles(changed)), /intact/)
  }
})

test('regional support checks both directions, both weights and pooling, keeping failures in the denominator', async () => {
  const { data } = await study()
  assert.equal(assessPair(data, 0, .02, 3).label, 'Limited overlap')
  for (const f of data.periods) {
    f.train = [21, 24]; f.test = [7, 5]
    for (const r of f.rows) {
      r.plateau = true
      for (const c of r.cells) c.forEach(v => Object.assign(v, { error: .06, gap: .01, zero: 0 }))
    }
  }
  assert.equal(assessPair(data, 0, .02, 3).label, 'Candidate')
  data.periods[0].rows[2].cells[1][1].gap = .04
  data.periods[1].rows[0].cells[1][0].gap = .03
  data.periods[2].rows[1].plateau = false
  const r = assessPair(data, 0, .02, 3)
  assert.equal(r.label, 'Keep local')
  assert.equal(r.support, 0)
  assert.equal(r.windows, 3)
  assert.equal(assessPair(data, 0, .05, 3).support, 2)
})

test('contribution misfit is relative to original mass and a zero vector has no dominant source', () => {
  const r = compareMass([[3, 4], [0, 5]], [[3, 4], [0, 0]])
  assert.equal(changedDominant([3, 4], [0, 0]), false)
  assert.equal(changedDominant([3, 4], [5, 4]), true)
  assert.equal(changedDominant([3, 4], [2, 4]), false)
  assert.equal(r.same, 1)
  assert.equal(r.misfit, Math.sqrt(.5))
})

test('Addis replay keeps joint fits on their physical IDs and estimates only fixed masses on additional filters', () => {
  const n = 1591
  const ids = Array.from({ length: 101 }, (_, i) => 'ETAD-' + String(7000 + i))
  const profiles = Array.from({ length: 5 }, (_, j) => Array.from({ length: n }, (_, i) => Number(i === j)))
  const archived = ids.map((_, i) => [i + 1, 2, 3, 4, 5])
  const fits = ['robust_wide', 'standard', 'robust'].map(method => ({
    method, profiles, joint: archived, misfit: 0, k: [2, 2, 2, 2, 2], blanks: ids.slice(0, 12).map(s => s + '-7'),
  }))
  const run = {
    grid: new Float64Array(n), errors: [new Float64Array(n).fill(1)],
    byId: new Map([...ids, 'ETAD-8000', 'ZAPR-8001'].reverse().map(id => [id, {
      x: new Float64Array(profiles[0]), start: 0, n, date: '2023-02-07', volume: 2, ref: ids.includes(id),
      fits: [{ mass: [1, 0, 0, 0, 0], residual: 0 }],
    }])),
    replay: JSON.stringify({ schema: 'aeth-addis-replay/1', ids, archived, fits, volume: ids.map(() => 2) }),
  }
  const replay = readReplay(run)
  const rows = addisProjections(run, replay, fits[0], 0)
  assert.equal(rows.length, 102)
  assert.equal(rows[75].joint[0], 76)
  assert.equal(rows[101].archived, null)
  assert.equal(rows[101].joint, null)
  assert.deepEqual(rows[101].projected, [1, 0, 0, 0, 0])
  run.byId.get(ids[0]).volume = 3
  assert.throws(() => readReplay(run))
})

test('bundled spectra survive calendar subsetting and reject changes to bytes or training IDs', async () => {
  const { plan, grid, input, calendar, results, data } = await study()
  const shapes = calendar.tasks.map(({ source }, i) => ({
    source: source.site, training: source.train.map(s => s.id), rank: 2,
    best: results[i].library.best, trials: results[i].library.trials,
  }))
  const bytes = new Uint8Array(Float64Array.from(results.flatMap(r => r.library.profiles.flat())).buffer)
  const archive = async () => {
    const index = JSON.stringify({ input, shapes, calendars: [{ digest: data.digest, ids: shapes.map((_, i) => i) }] })
    return { index, bytes, digest: await digest([index, bytes]) }
  }
  const saved = await archive()
  const open = file => unpackWindows(file, plan, grid, input, [data])
  const pack = (await open(saved)).get(data.digest)
  assert.deepEqual(pack, windowProfiles(plan, grid, input, o, calendar, results.map(r => r.library)))
  const sub = preset(data, { ...o, first: '2023-10', last: '2023-12' })
  const subset = sliceWindows(pack, sub, plan, grid)
  assert.equal(subset.fits.length, 3)
  assert.ok(subset.fits.every(f => f.tests.join() === '2023-10'))
  shapes[0].training.reverse()
  await assert.rejects(open(await archive()), /do not match/)
  bytes[0] ^= 1
  await assert.rejects(open(saved), /do not match/)
})
