import assert from 'node:assert/strict'
import { test } from 'node:test'
import { pageTitle } from './pageTitle.ts'

test('the browser title names the page first and the gallery last', () => {
  assert.equal(pageTitle(['HIPS on dark filters', '16 Nov 2026']), 'HIPS on dark filters · 16 Nov 2026 · Air Gallery')
  assert.equal(pageTitle(['Census', undefined, 'census']), 'Census · Air Gallery')
  assert.equal(pageTitle([]), 'Air Gallery')
})
