import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { regression } from '@ahzs645/graph-kit/stats'

/** The crossplot's fit with and without the filters excluded by hand (Filters → excluded: Mark). */
type Row = { id: string; site: string; excluded: boolean; 'HIPS BC'?: number | null; 'EC (FTIR)'?: number | null }
let rows: Row[]
const json = async (name: string) => JSON.parse(await readFile(`public/data/${name}.json`, 'utf8'))
// the app also leaves out the PM10 filters the export still counts (lib/nonPm25)
test.beforeAll(async () => { const pm10 = (await json('non_pm25_filters')).ids; rows = (await json('filters')).rows.filter((r: Row) => !pm10[r.id]) })
/** the Deming slope worked out here from the data file, not read from the chart */
function slope(site: string | null, without: string[] = []) {
  const used = rows.filter((r) => !r.excluded && (!site || r.site === site) && !without.includes(r.id) && typeof r['HIPS BC'] === 'number' && typeof r['EC (FTIR)'] === 'number')
  return regression(used.map((r) => r['HIPS BC']!), used.map((r) => r['EC (FTIR)']!), { errorsInVariables: true, lambda: 1 })!.demingSlope!.toFixed(3)
}
const open = async (page: Page, hash: string, query = '') => {
  await page.goto('about:blank') // a change of hash alone would not reload the page
  await page.goto(`/?view=single&chart=scatter${query}#tab=correlation&net=focus${hash}`)
  await expect(page.locator('#scatter .scatter-dots circle').first()).toBeAttached({ timeout: 30000 })
  await page.waitForTimeout(800)
}
/** the printed changes, each put back on one line: a narrow box wraps them in two */
const changes = (page: Page) => page.evaluate(() => [...document.querySelectorAll('.regression-summary text')].flatMap((t) => {
  const line = t.textContent!.replace(/\u00a0/g, ' ')
  return !line.includes('→') ? [] : [line.includes('without') ? line : `${line} ${t.nextElementSibling!.textContent!.replace(/\u00a0/g, ' ')}`]
}))
const dotted = (page: Page) => page.locator('#scatter [data-fit-before]')

test('a hand exclusion dots in the fit with the filter put back, and prints both slopes', async ({ page }) => {
  await open(page, '&excl=mark&drop=INDH-0086')
  await page.locator('button:visible, label:visible, [role=radio]:visible').filter({ hasText: /^Per site$/ }).first().click()
  await expect(dotted(page)).toHaveCount(1)
  expect(slope('Delhi')).not.toBe(slope('Delhi', ['INDH-0086']))
  expect(await changes(page)).toEqual([`slope ${slope('Delhi')} → ${slope('Delhi', ['INDH-0086'])} without 1 filter`])
  await expect(page.locator('.chart-note').filter({ hasText: 'Dotted line' })).toBeVisible()
})

test('the fit itself is the same with the comparison as without it', async ({ page }) => {
  const own = async () => (await page.locator('.regression-summary text').allTextContents()).filter((t) => /^n = |y = /.test(t))
  await open(page, '&drop=INDH-0086,ETAD-0221')
  const hidden = await own()
  expect(hidden.length).toBeGreaterThan(1)
  await expect(dotted(page)).toHaveCount(0) // Hide: nothing excluded is drawn
  await open(page, '&excl=mark&drop=INDH-0086,ETAD-0221')
  await expect(dotted(page)).toHaveCount(1)
  expect(await changes(page)).toEqual([`slope ${slope(null)} → ${slope(null, ['INDH-0086', 'ETAD-0221'])} without 2 filters`])
  expect(await own()).toEqual(hidden)
})

test('the export’s exclusions are never compared, even when excluded by hand as well', async ({ page }) => {
  for (const drop of ['', '&drop=INDH-0172']) {
    await open(page, `&excl=mark${drop}`)
    await expect(dotted(page)).toHaveCount(0)
    expect(await changes(page)).toEqual([])
  }
})

test('with a fit per site, only the site that lost filters gets a second line', async ({ page }) => {
  await open(page, '&excl=mark&drop=INDH-0086', '&fitgroup=site')
  await expect(page.locator('#scatter [data-regression]')).toHaveCount(4)
  await expect(dotted(page)).toHaveCount(1)
  await expect(page.locator('#scatter [data-fit-site="Delhi"] [data-fit-before]')).toHaveCount(1)
  expect(await changes(page)).toHaveLength(1)
})

test('a saved figure keeps the dotted line', async ({ page }) => {
  await open(page, '&excl=mark&drop=INDH-0086')
  await page.locator('button.export-btn:visible').first().click()
  await page.getByRole('radio', { name: /SVG/ }).check()
  await expect(page.locator('.export-preview img')).toBeVisible({ timeout: 20000 })
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('.export-download').first().click()])
  expect(await readFile(await download.path(), 'utf8')).toContain('data-fit-before')
})
