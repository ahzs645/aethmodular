import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { bestMix, match, stackDots, unit } from './smokeStory.ts'

const read = name => JSON.parse(readFileSync(new URL(name, import.meta.url)))
const story = read('./smokeStory.json')

test('the bonfire filter is the highest for lignin and potassium but not for black carbon', () => {
  const { night } = story
  for (const s of [night.lignin, night.potassium]) assert.equal(s.value, Math.max(...s.all))
  assert(night.evening.rank > 50)
  assert.equal(night.published.Charcoal, 73)
  assert(!JSON.stringify(story).includes('ETAD-'))
})

test('the best mixture is exact for a shape made of its parts, and no mixture beats it', () => {
  const parts = [[1, 0, 0, 1], [0, 1, 0, 1]].map(unit), made = unit(parts[0].map((v, i) => 2 * v + parts[1][i])), other = unit([1, 1, 1, 1])
  assert(match(made, parts, bestMix(made, parts)) > 99.999)
  const best = match(other, parts, bestMix(other, parts))
  assert(best < 99 && best >= match(other, parts, [0.6, 0.4]) && match(other, parts, [0, 0]) === 0)
})

test('Wood Burning is low in wind from the east and high from the south and west; Charcoal hardly moves', () => {
  const wind = name => story.rose.wood[story.rose.sectors.indexOf(name)]
  assert(wind('E').hi < 1 && wind('S').lo > 1 && wind('W').lo > 1)
  assert(story.rose.charcoal.every(v => Math.abs(v.mid - 1) < 0.1))
})

test('dots stack only where they would touch', () => assert.deepEqual(stackDots([0, 1, 5], 2).map(d => d.row), [0, 1, 0]))
