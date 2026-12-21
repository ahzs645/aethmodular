/** Run with node scripts/check-report-figures.mjs after restoring the meeting bundles.
 * Check the same browser code as the editor. No server, generated files or network needed. */
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'
import { build } from 'vite'

const root = fileURLToPath(new URL('../', import.meta.url))
const result = await build({
  root, configFile: false, publicDir: false, logLevel: 'error',
  resolve: { alias: { '@': join(root, 'src') } },
  define: { 'process.env.NODE_ENV': '"production"' },
  build: {
    write: false, minify: false,
    lib: { entry: join(root, 'scripts/fixtures/report-figures.js'), formats: ['iife'], name: 'reports' },
  },
})
const { output } = Array.isArray(result) ? result[0] : result
const executablePath = process.env.CHROMIUM_PATH
const browser = await chromium.launch(process.platform === 'darwin' && !executablePath
  ? { channel: 'chrome', chromiumSandbox: true } : { executablePath })
try {
  const page = await browser.newPage({ offline: true })
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  await page.addScriptTag({ content: output.find(chunk => chunk.isEntry).code })
  const ids = await page.evaluate(() => window.reports.ids)
  let total = 0, figures = 0, points = 0
  for (const id of ids) {
    const bundle = JSON.parse(await readFile(join(root, 'public/data/meetings', id + '.json'), 'utf8'))
    const stats = await page.evaluate(input => window.reports.check(input), { id, bundle })
    console.log(id, stats)
    total += stats.configurations
    figures += stats.figures
    points += stats.points
  }
  assert.deepEqual(errors, [])
  assert.ok(total > 0, 'Expected editable meeting figures')
  console.log(`Checked ${total} configurations of ${figures} figures and ${points} plotted values.`)
} finally {
  await browser.close()
}
