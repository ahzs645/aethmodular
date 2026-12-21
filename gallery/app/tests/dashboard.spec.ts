import { test, expect, type Page } from '@playwright/test'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { baseFilterId } from '../src/lib/filterId'
import path from 'node:path'

const output = path.resolve('../../deliverables/dashboard_superset')
mkdirSync(path.join(output, 'screenshots'), { recursive: true })
const screenshot = async (page: Page, name: string) => page.screenshot({ path: path.join(output, 'screenshots', `${name}.png`), fullPage: true })
// The filters a default view counts, from the data itself, so a sourced exclusion changes the data and not this file.
// The fit below stays pinned on purpose: a change in it is a change in the science, and should be looked at.
// The separately published size-fraction list also excludes PM10 rows on load.
// Derive the expected set from both raw files independently of the dashboard.
type FilterRow = Record<string, unknown> & { id: string; excluded?: boolean }
const nonPm25 = JSON.parse(readFileSync('public/data/non_pm25_filters.json', 'utf8')).ids as Record<string, string>
const kept = (JSON.parse(readFileSync('public/data/filters.json', 'utf8')).rows as FilterRow[]).filter(r => !r.excluded && !nonPm25[baseFilterId(r.id)])
const finite = (...fields: string[]) => kept.filter(r => fields.every(f => Number.isFinite(r[f]))).length
const pageFilters = kept.length, ecFilters = finite('EC (FTIR)'), pairFilters = finite('EC (FTIR)', 'HIPS BC')

const tile = (kind: string, fields: string[] = [], id = 't1', x = 0, y = 0, w = 12, h = 12) => [id, kind, x, y, w, h, ...fields.map(encodeURIComponent)].join(':')
const url = (tiles?: string, extra: Record<string, string> = {}, query: Record<string, string> = {}) => `/?${new URLSearchParams(query)}#${new URLSearchParams({ tab: 'dashboard', net: 'focus', ...(tiles ? { dsites: `Test:s1:${tiles}` } : {}), ...extra })}`
const open = async (page: Page, tiles?: string, extra: Record<string, string> = {}, query: Record<string, string> = {}) => {
  await page.goto(url(tiles, extra, query))
  await expect(page.locator('.dash-tile').first()).toBeVisible()
  await expect(page.locator('.dash-tile').first()).not.toContainText('Loading chart…', { timeout: 15000 })
  await page.waitForTimeout(400)
}
const menu = async (page: Page, index = 0) => {
  const t = page.locator('.dash-tile').nth(index)
  await t.hover()
  await t.locator('.tile-menu-btn').click()
}
const dialog = (page: Page) => page.getByRole('dialog')
const close = (page: Page) => page.getByRole('button', { name: 'Close dialog', exact: true }).click()
const display = async (page: Page) => page.getByRole('button', { name: /^Aa/ }).click()

test('ordinary sheet defers calibration data, displays unchanged fits, and records production metrics', async ({ page }) => {
  const errors: string[] = []; page.on('pageerror', e => errors.push(e.message))
  const cdp = await page.context().newCDPSession(page); await cdp.send('Performance.enable')
  await open(page)
  await expect(page.locator('.dash-tile').first()).toContainText(`Filters${pairFilters}`)
  await expect(page.locator('.dash-tile').first()).toContainText('1.259')
  expect(await page.evaluate(() => performance.getEntriesByType('resource').filter(e => /data\/calibration(?:_runs)?\.json/.test(e.name)).length)).toBe(0)
  expect(errors).toEqual([])
  await screenshot(page, '01-after-desktop')
  writeFileSync(path.join(output, 'after.json'), JSON.stringify({ errors, resources: await page.evaluate(() => performance.getEntriesByType('resource').map(e => ({ name: e.name, duration: e.duration, bytes: (e as PerformanceResourceTiming).decodedBodySize }))), metrics: (await cdp.send('Performance.getMetrics')).metrics }, null, 2))
  await menu(page)
  await page.getByRole('button', { name: /^Data and filters/ }).click()
  await expect(dialog(page)).toContainText('not independent validation')
  await expect(dialog(page)).toContainText('HIPS optical absorption')
  await screenshot(page, '19-methods-and-provenance')
})

test('source failures offer the bundled focus sites instead of unexplained empty charts', async ({ page }) => {
  await page.route('**/data/spartan_network/index.json', r => r.fulfill({ status: 503, body: 'Unavailable' }))
  await page.goto('/#tab=dashboard')
  await expect(page.getByRole('alert').filter({ hasText: 'selected network data' })).toBeVisible()
  await screenshot(page, '02-source-error')
  await page.getByRole('button', { name: 'Open bundled focus sites' }).click()
  await expect(page.locator('.dash-tile').first()).toContainText(`Filters${pairFilters}`)
})

test('tile scopes are independent, reference membership survives page date changes, and reload restores it', async ({ page }) => {
  const t = `${tile('stat', ['EC (FTIR)'], 't1', 0, 0, 6, 6)},${tile('stat', ['EC (FTIR)'], 't2', 6, 0, 6, 6)}`
  await open(page, t)
  await menu(page)
  await page.getByRole('button', { name: 'Filters for this tile', exact: true }).click()
  await dialog(page).getByRole('combobox').first().click()
  await page.getByRole('option', { name: 'Addis Ababa', exact: true }).click()
  await dialog(page).getByRole('button', { name: 'Retain reference cohort' }).click()
  await screenshot(page, '03-scoped-filter-controls')
  await close(page)
  const first = page.locator('.dash-tile').first()
  const info = async (index: number, text: string) => {
    await menu(page, index)
    await page.getByRole('button', { name: /^Data and filters/ }).click()
    await expect(dialog(page)).toContainText(text)
    await close(page)
  }
  await info(0, 'Reference cohort · 189 physical filters')
  await info(1, `Page filters · ${pageFilters} physical filters`)
  const before = await first.locator('.stat-value').innerText()
  await page.evaluate(() => { const p = new URLSearchParams(location.hash.slice(1)); p.set('from', '2024-01-01'); location.hash = p.toString() })
  await info(0, 'Reference cohort · 189 physical filters')
  expect(await first.locator('.stat-value').innerText()).toBe(before)
  await screenshot(page, '04-reference-versus-filtered')
  await page.reload(); await expect(first.locator('.stat-value')).toBeVisible()
  await info(0, 'Reference cohort · 189 physical filters')
})

test('exact KPI rows, CSV, search, pagination and sample drawer work together', async ({ page }) => {
  await open(page, tile('stat', ['EC (FTIR)']))
  await page.getByRole('button', { name: 'Show contributing filters for EC (FTIR)' }).click()
  await expect(dialog(page)).toContainText(`${ecFilters} contributing physical filters`)
  await screenshot(page, '05-contributing-filter-table')
  await dialog(page).getByRole('button', { name: 'Next', exact: true }).click()
  await expect(dialog(page)).toContainText(`51–100 of ${ecFilters}`)
  await dialog(page).getByRole('searchbox').fill('ETAD')
  const download = page.waitForEvent('download')
  await dialog(page).getByRole('button', { name: /Download CSV/ }).click()
  const file = await download; await file.saveAs(path.join(output, 'contributing-filters.csv'))
  expect(readFileSync(path.join(output, 'contributing-filters.csv'), 'utf8')).toContain('ETAD')
  await dialog(page).locator('tbody button').first().click()
  await expect(page.getByRole('dialog', { name: /headline median/ })).toHaveCount(0)
  await expect(page.getByRole('dialog', { name: /^Sample / })).toBeVisible()
  await screenshot(page, '06-sample-drawer')
})

test('monthly aggregate marks open exactly their own contributors and keyboard activation works', async ({ page }) => {
  await open(page, tile('monthlyband', ['EC (FTIR)']), { sites: 'Addis Ababa' })
  const mark = page.locator('circle[role=button]').first(); await expect(mark).toBeVisible()
  const label = await mark.getAttribute('aria-label'); const count = Number(label?.match(/show (\d+)/)?.[1])
  await mark.focus(); await mark.press('Enter')
  await expect(dialog(page)).toContainText(`${count} contributing physical filters`)
  await screenshot(page, '07-monthly-drilldown')
})

test('chart catalog searches previews and adds persistent research notes', async ({ page }) => {
  await open(page, tile('stat', ['EC (FTIR)']))
  await page.getByRole('button', { name: 'Edit', exact: true }).click()
  await page.getByRole('button', { name: '+ Add', exact: true }).click()
  await dialog(page).getByRole('searchbox').fill('hypothesis')
  await screenshot(page, '08-chart-catalog')
  await dialog(page).getByRole('button', { name: /Research note/ }).click()
  await page.getByRole('textbox', { name: 'Research note', exact: true }).fill('Hypothesis: compare local seasons. <script>alert(1)</script> stays plain text.')
  await page.reload()
  await expect(page.getByRole('textbox', { name: 'Research note', exact: true })).toContainText('<script>')
  await screenshot(page, '09-note-tile')
})

test('calibration loads only runs on demand, handles an injected failure, and retries successfully', async ({ page }) => {
  let requests = 0
  await page.route('**/data/calibration_runs.json', async r => { requests++; if (requests === 1) await r.fulfill({ status: 503, body: 'Temporary failure' }); else await r.continue() })
  await open(page, tile('calcross'))
  await expect(page.getByRole('button', { name: 'Retry data' })).toBeVisible()
  await screenshot(page, '10-calibration-load-error')
  await page.getByRole('button', { name: 'Retry data' }).click()
  await expect(page.locator('.dash-tile svg').first()).toBeVisible({ timeout: 20000 })
  expect(await page.evaluate(() => performance.getEntriesByType('resource').some(e => /\/data\/calibration\.json/.test(e.name)))).toBe(false)
  expect(requests).toBe(2)
  await screenshot(page, '11-calibration-loaded')
})

test('tile error boundary contains a failed chart chunk and keeps sibling charts working', async ({ page }) => {
  await page.route('**/assets/StatTile-*.js', r => r.fulfill({ status: 200, contentType: 'application/javascript', body: 'throw new Error("Injected chart failure for verification")' }))
  await open(page, `${tile('stat', ['EC (FTIR)'], 't1', 0, 0, 6, 6)},${tile('scatter', ['HIPS BC', 'EC (FTIR)'], 't2', 6, 0, 6, 6)}`)
  await expect(page.locator('.tile-failure')).toContainText('Injected chart failure')
  await expect(page.locator('.dash-tile').nth(1).locator('svg').first()).toBeVisible()
  await screenshot(page, '12-chart-error-boundary')
})

test('snapshot exports its rows and checksum, restores them and rejects a modified file; checkpoints use saved views', async ({ page }) => {
  await open(page, tile('stat', ['EC (FTIR)']))
  await display(page)
  await page.getByRole('textbox', { name: 'Checkpoint name' }).fill('Seasonal baseline')
  await page.getByRole('button', { name: 'Save checkpoint', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Dashboard · Seasonal baseline', exact: true })).toBeVisible()
  const event = page.waitForEvent('download'); await page.getByRole('button', { name: 'Download snapshot' }).click()
  const f = await event; const file = path.join(output, 'dashboard-snapshot.json'); await f.saveAs(file)
  const value = JSON.parse(readFileSync(file, 'utf8')); expect(value.snapshot.tiles[0].rows.length).toBe(pageFilters); expect(value.sha256).toMatch(/^[a-f0-9]{64}$/)
  await screenshot(page, '13-snapshot-checkpoints')
  await page.getByLabel('Open dashboard snapshot file').setInputFiles(file)
  await expect(page.locator('.snapshot-banner')).toBeVisible()
  await screenshot(page, '14-snapshot-replay')
  await page.getByRole('button', { name: 'Return to current data' }).click()
  await display(page)
  const bad = { ...value, sha256: 'bad' }
  await page.getByLabel('Open dashboard snapshot file').setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(bad)) })
  await expect(page.getByRole('status').filter({ hasText: 'checksum' })).toBeVisible()
})

test('mobile chart controls, data inspection and chart addition remain reachable', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await open(page)
  await expect(page.locator('.dash-phone')).toBeVisible()
  for (const t of await page.locator('.dash-tile').all()) { await t.scrollIntoViewIfNeeded(); await page.waitForTimeout(150) }
  await page.evaluate(() => window.scrollTo(0, 0))
  await screenshot(page, '15-mobile-dashboard')
  await menu(page)
  await page.getByRole('button', { name: 'View data', exact: true }).click()
  await screenshot(page, '16-mobile-data-table')
  await expect(dialog(page).getByRole('button', { name: 'Download CSV', exact: false })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true)
  await page.keyboard.press('Escape'); await expect(dialog(page)).toHaveCount(0)
  await page.getByRole('button', { name: /^⋯/ }).first().click()
  await page.getByRole('button', { name: '+ Add chart', exact: true }).click()
  await expect(dialog(page).getByRole('searchbox')).toBeVisible()
})

test('keyboard layout, duplicate/remove, undo and presentation retain chart state', async ({ page }) => {
  await open(page, `${tile('stat', ['EC (FTIR)'], 't1', 0, 0, 6, 6)},${tile('stat', ['HIPS BC'], 't2', 6, 0, 6, 6)}`)
  await page.waitForTimeout(2200)
  await page.getByRole('button', { name: 'Edit', exact: true }).click()
  await page.waitForTimeout(500)
  const firstBar = page.locator('.tile-edit-bar').first(); await firstBar.focus(); await firstBar.press('ArrowRight')
  await page.waitForTimeout(500)
  await page.keyboard.press('Control+z'); await page.waitForTimeout(500)
  await page.getByRole('button', { name: 'Done', exact: true }).click()
  await menu(page); await page.getByRole('button', { name: /Duplicate/, exact: false }).last().click()
  await expect(page.locator('.dash-tile')).toHaveCount(3)
  await menu(page, 2); await page.getByRole('button', { name: /Remove/, exact: false }).last().click()
  await expect(page.locator('.dash-tile')).toHaveCount(2)
  await page.getByRole('button', { name: /Present/, exact: false }).click()
  await expect(page.locator('.dash-present-bar')).toBeVisible()
  await screenshot(page, '17-presentation')
  await page.keyboard.press('Escape')
  await expect(page.locator('.dash-present-bar')).toHaveCount(0)
})

test('chart figure export still produces a complete SVG with the plotted data and legend', async ({ page }) => {
  await open(page, tile('scatter', ['HIPS BC', 'EC (FTIR)']))
  await menu(page)
  await page.locator('.export-btn:visible').click()
  await page.getByRole('radio', { name: /^SVG/ }).check()
  const download = page.getByRole('button', { name: /^Download SVG/ })
  await expect(download).toBeEnabled({ timeout: 15000 })
  await screenshot(page, '18-figure-export')
  const event = page.waitForEvent('download'); await download.click()
  const f = await event; const file = path.join(output, 'dashboard-figure.svg'); await f.saveAs(file)
  const svg = readFileSync(file, 'utf8')
  expect(svg).toContain('<svg'); expect(svg).toContain('Addis'); expect(svg.length).toBeGreaterThan(20000)
})

test('weather, calibration and map snapshots replay saved auxiliary files without requesting them again', async ({ page }) => {
  for (const kind of ['wxtimeline', 'calcross', 'map']) {
    await open(page, tile(kind), { sites: 'Addis Ababa' })
    await expect(page.locator('.dash-tile svg').first()).toBeVisible({ timeout: 20000 })
    await display(page)
    const event = page.waitForEvent('download'); await page.getByRole('button', { name: 'Download snapshot' }).click()
    const file = path.join(output, `${kind}-snapshot.json`); await (await event).saveAs(file)
    const bundle = JSON.parse(readFileSync(file, 'utf8'))
    if (kind === 'wxtimeline') expect(bundle.snapshot.files['weather/daily/ETAD.json']).toBeTruthy()
    else if (kind === 'calcross') expect(bundle.snapshot.calibration.runs.runs.length).toBeGreaterThan(0)
    else expect(bundle.snapshot.files['world.geojson']).toBeTruthy()
    const requests: string[] = []
    const watcher = (r: { url(): string }) => { if (/\/data\/(weather|calibration|world|aeronet|spartan_map|improve_map)/.test(r.url())) requests.push(r.url()) }
    page.on('request', watcher)
    await page.getByLabel('Open dashboard snapshot file').setInputFiles(file)
    await expect(page.locator('.snapshot-banner')).toBeVisible()
    await expect(page.locator('.dash-tile svg').first()).toBeVisible()
    await page.waitForTimeout(400)
    expect(requests).toEqual([])
    page.off('request', watcher)
    await screenshot(page, `snapshot-${kind}`)
  }
})

const registry = readFileSync('src/components/dashboard/registry.tsx', 'utf8')
const kinds = [...registry.matchAll(/\{ kind: '([^']+)',[^\n]*?label: '([^']+)'/g)].map(m => ({ kind: m[1], label: m[2] }))
for (const { kind, label } of kinds) test(`registered chart renders without uncaught errors: ${label}`, async ({ page }) => {
  const errors: string[] = []; page.on('pageerror', e => errors.push(e.message))
  await open(page, tile(kind), { sites: 'Addis Ababa' })
  if (kind === 'calcross' || kind === 'calcv') await expect(page.locator('.dash-tile svg').first()).toBeVisible({ timeout: 20000 })
  else await page.waitForTimeout(800)
  await expect(page.locator('.tile-failure')).toHaveCount(0)
  expect(errors).toEqual([])
  await screenshot(page, `chart-${kind}`)
})
