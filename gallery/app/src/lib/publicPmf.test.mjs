/**
 * The Addis PMF rebuilt from public scans gives the results of the private study.
 * The numbers are the study's own: steps, misfits and set counts from its three selected fits.
 */
import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import zlib from 'node:zlib'
import { addisProjections, readReplay } from './addisReplay.ts'
import { assembleReplay, buildPublicRun, recipes, refitTasks } from './publicPmf.ts'
import { decodeTrace } from './spartan.ts'
import { fitFive } from './pmf5/solver.ts'
import { randomDoubles } from './pmf5/start.ts'
import { publicScans } from './publicScans.ts'

const data = path => new URL('../../public/data/' + path, import.meta.url)
const read = path => { const b = fs.readFileSync(data(path)); return path.endsWith('.gz') ? zlib.gunzipSync(b) : b }
const json = path => JSON.parse(read(path))
const buffer = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)

test('starts are numpy\'s, draw for draw', () => {
  // numpy.random.default_rng(seed).random(3)
  const expected = { 1: [0.5118216247002567, 0.9504636963259353, 0.14415961271963373], 10: [0.9560017096289753, 0.20768181007914688, 0.8284448852745308] }
  for (const [seed, values] of Object.entries(expected)) {
    const next = randomDoubles(Number(seed))
    assert.deepEqual(values.map(() => next()), values)
  }
})

test('public scans and the published amounts reproduce the study', { timeout: 240_000 }, async () => {
  const site = json('spartan_network/index.json').sites.find(s => s.code === 'ETAD')
  const published = json('pmf.json').rows
  const wanted = publicScans(json(site.native), json(site.filters).rows)
  const run = buildPublicRun(wanted.map(({ file, trace, ...s }) => ({ ...s, y: decodeTrace(buffer(read(file)), trace) })), published)
  assert.equal(run.grid.length, 1591)
  assert.deepEqual(run.inventory, { eligible: 245, excluded: 8, blank: 37, held: 6 })
  assert.equal([...run.byId.values()].filter(s => s.ref).length, 101)
  assert.deepEqual(run.weights.map(w => +(100 * w.limit).toFixed(2)), [9.85, 10.4])

  const wasm = fs.readFileSync(new URL('./pmf5/pmf5.wasm', import.meta.url))
  const fits = await Promise.all(refitTasks(run, published).map(task => fitFive(wasm, task)))
  assert.ok(fits.every(f => f.converged))
  assert.deepEqual(fits.map(f => f.steps), [1380, 830, 1670])
  const replay = readReplay({ ...run, replay: JSON.stringify(assembleReplay(run, published, fits)) })
  assert.deepEqual(replay.fits.map(f => +(100 * f.misfit).toFixed(2)), [9.86, 12.08, 13.2])
  assert.deepEqual(replay.fits.map(f => f.index), recipes.map(r => r.index))
  const rows = addisProjections(run, replay, replay.fits[0], 0)
  assert.equal(rows.length, 245)
  if (process.env.PMF_OUT) fs.writeFileSync(process.env.PMF_OUT, JSON.stringify({ replay, rows }))
})
