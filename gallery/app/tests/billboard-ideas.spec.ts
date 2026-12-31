import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'

/** The counted region on the hexbin, the filters lost at each condition, and the legend's double-click. */
const open = async (page: Page, chart: string, more = '') => {
  await page.goto(`/?view=single&chart=${chart}${more}#tab=correlation&net=focus`)
  await expect(page.locator(`#${chart} svg`).first()).toBeVisible({ timeout: 30000 })
}
async function drag(page: Page, from: [number, number], to: [number, number]) {
  // the single-chart view settles its height after the first draw
  const plot = page.locator('#hexbin .hexbin-plot > rect')
  let b = (await plot.boundingBox())!
  await expect.poll(async () => { const was = b.height; b = (await plot.boundingBox())!; return b.height === was }, { intervals: [300] }).toBe(true)
  await page.mouse.move(b.x + from[0] * b.width, b.y + from[1] * b.height)
  await page.mouse.down()
  await page.mouse.move(b.x + (from[0] + to[0]) / 2 * b.width, b.y + (from[1] + to[1]) / 2 * b.height)
  await page.mouse.move(b.x + to[0] * b.width, b.y + to[1] * b.height)
  await page.mouse.up()
}
const plotted = (page: Page) => page.locator('#hexbin [data-fids]').evaluateAll((els) => els.reduce((n, e) => n + e.getAttribute('data-fids')!.split(',').length, 0))

test('a region dragged on the hexbin counts its filters, and the count is in the saved figure', async ({ page }) => {
  await open(page, 'hexbin')
  const count = page.locator('#hexbin .region-count text')
  await expect(count).toHaveCount(0)
  const all = await plotted(page)
  expect(all).toBeGreaterThan(100)
  // the whole plot is every plotted filter; a part of it is fewer, and says so in the controls too
  await drag(page, [0.001, 0.001], [0.999, 0.999])
  await expect(count).toHaveText(new RegExp(`^${all} of ${all} \\(100\\s?%\\)$`))
  await page.locator('#hexbin').getByRole('button', { name: 'Clear' }).click()
  await expect(count).toHaveCount(0)
  await drag(page, [0.02, 0.6], [0.4, 0.98])
  await expect(count).toBeVisible()
  const n = Number((await count.textContent())!.split(' ')[0])
  expect(n).toBeGreaterThan(0)
  expect(n).toBeLessThan(all)
  await expect(page.locator('#hexbin .control strong')).toHaveText(String(n))
  // the hexes holding them are outlined, the others faded
  expect(await page.locator('#hexbin [data-fids][data-off]').count()).toBeGreaterThan(0)
  expect(await page.locator('#hexbin .hex-selected').count() + await page.locator('#hexbin [data-off]').count()).toBe(await page.locator('#hexbin [data-fids]').count())
  await page.locator('button.export-btn:visible').first().click()
  await page.getByRole('radio', { name: /SVG/ }).check()
  await expect(page.locator('.export-preview img')).toBeVisible({ timeout: 20000 })
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('.export-download').first().click()])
  expect(await readFile(await download.path(), 'utf8')).toContain(`${n} of ${all}`)
})

test('a click on a hex still lists it, and does not start a region', async ({ page }) => {
  await open(page, 'hexbin')
  await page.locator('#hexbin [data-fids]').first().click()
  await expect(page.locator('.drawer-id')).toContainText(/filters?/)
  await expect(page.locator('#hexbin .region-count')).toHaveCount(0)
})

test('the filters lost at each condition add up to the fit of the crossplot', async ({ page }) => {
  await open(page, 'attrition')
  const note = page.locator('#attrition .chart-note, .chart-note').filter({ hasText: 'are in the fit' })
  const [end, start] = (await note.textContent())!.match(/\d+/g)!.map(Number)
  const texts = await page.locator('#attrition svg text').allTextContents()
  const lost = texts.flatMap((t) => { const m = t.match(/^\d+\s+−(\d+)$/); return m ? [Number(m[1])] : [] })
  expect(lost.length).toBeGreaterThan(0)
  expect(start - lost.reduce((a, b) => a + b, 0)).toBe(end)
  // the same filters the hexbin's fit has
  await open(page, 'hexbin')
  await expect(page.locator('body')).toContainText(`n = ${end}`)
})

test('a condition set in the link is a step of its own, and its bar lists what it removed', async ({ page }) => {
  await open(page, 'attrition', '')
  const id = await page.evaluate(async () => (await (await fetch('data/filters.json')).json()).rows.find((r: { excluded?: boolean }) => !r.excluded).id as string).catch(() => 'ETAD-0052')
  await page.goto(`/?view=single&chart=attrition#tab=correlation&net=focus&drop=${id}`)
  await page.reload()
  const row = page.locator('#attrition svg text', { hasText: 'not excluded by hand' })
  await expect(row).toBeVisible({ timeout: 30000 })
  await row.click()
  await expect(page.locator('.drawer-id')).toContainText('1 filter')
})

test('a double-click on a legend item shows only it, and again shows every one', async ({ page }) => {
  await open(page, 'scatter')
  const items = page.locator('#scatter .legend-item.clickable')
  const n = await items.count()
  expect(n).toBeGreaterThan(2)
  await items.nth(1).dblclick()
  await expect(page.locator('#scatter .legend-item.clickable.off')).toHaveCount(n - 1)
  await expect(items.nth(1)).not.toHaveClass(/\boff\b/)
  await items.nth(1).dblclick()
  await expect(page.locator('#scatter .legend-item.clickable.off')).toHaveCount(0)
  // one click still hides one
  await items.nth(0).click()
  await expect(page.locator('#scatter .legend-item.clickable.off')).toHaveCount(1)
})
