import assert from 'node:assert/strict'
import fs from 'node:fs'
import { test } from 'node:test'
import { INK_LIGHT, INK_DARK } from '@ahzs645/graph-kit/theme'
import { PMF_SOURCE_COLOURS } from './palettes.ts'
import { patterns } from './fixedPmf.ts'

const PMF = new URL('../../public/data/pmf.json', import.meta.url)
const luminance = hex => {
  const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4)
  return .2126 * r + .7152 * g + .0722 * b
}
const contrast = (a, b) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + .05) / (y + .05) }

test('every named PMF factor has its own colour, legible on the light and the dark panel', () => {
  assert.deepEqual(Object.keys(PMF_SOURCE_COLOURS).sort(), [...patterns].sort())
  assert.equal(new Set(Object.values(PMF_SOURCE_COLOURS)).size, patterns.length)
  for (const [name, colour] of Object.entries(PMF_SOURCE_COLOURS)) for (const ink of [INK_LIGHT, INK_DARK]) {
    assert.ok(contrast(colour, ink.panel) >= 2.4, name + ' on ' + ink.panel + ' is ' + contrast(colour, ink.panel).toFixed(2))
  }
})

test('the PMF export and the gallery name one colour per factor', { skip: !fs.existsSync(PMF) }, () => {
  for (const { label, color } of JSON.parse(fs.readFileSync(PMF, 'utf8')).sources) assert.equal(color, PMF_SOURCE_COLOURS[label], label)
})

test('no PMF view keeps a colour map of its own', () => {
  const dir = new URL('../charts/pmf/', import.meta.url)
  for (const f of fs.readdirSync(dir)) assert.ok(!/PAPER_COLORS|PMF_PAPER_COLOURS|pmf_sources\?/.test(fs.readFileSync(new URL(f, dir), 'utf8')), f)
})
