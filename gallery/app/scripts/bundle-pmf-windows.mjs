/** Run from gallery/app. Read and write private paths outside the checkout. Never overwrite the input study. */
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
import { identifyRun, projectPack, maxPackBytes } from '../src/lib/fixedPmf.ts'
import { defaults, digest, evaluate, fingerprint, planNetwork } from '../src/lib/networkPmf.ts'
import { schedule, asOptions, finishTemporal, openProfiles, readTemporal, testBlocks } from '../src/lib/temporalPmf.ts'
import { unpackWindows } from '../src/lib/pmfArchive.ts'

const [study, folder, output] = process.argv.slice(2)
if (!output || resolve(output).startsWith(resolve('../..') + '/')) throw Error('Use private paths for study.pmf, profiles folder and new.pmf')
const source = await readFile(study)
const run = await identifyRun(projectPack(Uint8Array.from(source).buffer))
const plan = planNetwork(run, defaults, JSON.parse(await readFile('public/data/non_pm25_filters.json', 'utf8')).ids)
const input = await fingerprint(run, plan)
const batches = await Promise.all(run.temporal.map(t => readTemporal(t, plan, input)))
const shapes = [], parts = [], calendars = [], seen = new Map()
for (const t of batches) {
  const file = await readFile(resolve(folder, 'PMF-' + t.options.months + 'mo.pmfprofiles'))
  const pack = await openProfiles(new Blob([file]), plan, run.grid, input, t.pairs)
  assert.deepEqual(pack.options, t.options)
  const ids = pack.fits.map(({ source, training, library }) => {
    assert.ok(!('error' in library))
    const { profiles, trials, best } = library
    const data = Buffer.from(Float64Array.from(profiles.flat()).buffer)
    const k = JSON.stringify([source, training, trials, best])
    if (seen.has(k)) {
      const id = seen.get(k)
      assert.ok(parts[id].equals(data))
      return id
    }
    seen.set(k, shapes.length)
    parts.push(data)
    return shapes.push({ source, training, trials, best, rank: profiles.length }) - 1
  })
  calendars.push({ digest: t.digest, ids })
}
const index = JSON.stringify({ input, shapes, calendars })
const oldLength = source.readUInt32LE()
const header = JSON.parse(source.subarray(4, 4 + oldLength))
header.windowArchive = { index, digest: await digest([index, ...parts]) }
const raw = Buffer.from(JSON.stringify(header))
const prefix = Buffer.alloc(Math.ceil((4 + raw.length) / 8) * 8)
prefix.writeUInt32LE(raw.length)
raw.copy(prefix, 4)
const body = source.subarray(Math.ceil((4 + oldLength) / 8) * 8, run.archive?.bytes.byteOffset ?? source.length)
const data = Buffer.concat([prefix, body, ...parts])
assert.ok(data.length <= maxPackBytes)
const check = await identifyRun(projectPack(Uint8Array.from(data).buffer))
assert.equal(check.version, run.version)
const packs = await unpackWindows(check.archive, plan, check.grid, input, batches)
for (const t of batches) {
  const cal = schedule(plan, t.options, t.pairs)
  const pack = packs.get(t.digest)
  const results = cal.tasks.map((task, i) => evaluate({ source: task.source, saved: pack.fits[i].library, options: asOptions(t.options) },
    { errors: plan.errors, tests: testBlocks(task, cal) }))
  const scores = await finishTemporal(plan, t.options, input, cal, results)
  assert.deepEqual(scores.periods, t.periods)
  console.log(t.options.months, 'months,', results.length, 'fits, verified all scores')
}
await writeFile(output, data, { flag: 'wx', mode: 0o600 })
console.log(shapes.length, 'distinct libraries,', data.length, 'bytes')
