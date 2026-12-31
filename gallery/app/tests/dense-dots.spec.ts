import { expect, test, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'

/**
 * Dense dots are drawn on a canvas (@ahzs645/graph-kit react/DotLayer). What a canvas could lose is checked here:
 * the theme, which is CSS on SVG marks; the saved figure, which must stay a vector; and the hover and the menu.
 */
const MATRIX = '/?correlogram.encoding=Scatter+matrix&correlogram.site=ETAD&view=single&chart=correlogram#tab=correlation&net=focus'
const canvas = (page: Page) => page.locator('#correlogram canvas[data-graphkit="dots"]')
async function open(page: Page) {
  await page.goto(MATRIX)
  await expect(page.locator('#correlogram .splom-cell').first()).toBeVisible({ timeout: 30000 })
  await expect(canvas(page)).toHaveCount(1)
}
/** the strongest alpha-weighted colour on the canvas, and how much of it is painted */
const painted = (page: Page) => canvas(page).evaluate((el: HTMLCanvasElement) => {
  const { data } = el.getContext('2d')!.getImageData(0, 0, el.width, el.height)
  const sum = [0, 0, 0]
  let n = 0
  for (let i = 0; i < data.length; i += 4) if (data[i + 3] > 0) { n++; for (const k of [0, 1, 2]) sum[k] += data[i + k] }
  return { n, mean: sum.map((v) => v / Math.max(1, n)) }
})

test('the scatter matrix draws its dots on one canvas, not as an element each', async ({ page }) => {
  await open(page)
  expect(await page.locator('#correlogram svg circle').count()).toBeLessThan(50)
  expect((await painted(page)).n).toBeGreaterThan(5000)
})

test('the canvas follows the page theme and a chart theme of its own', async ({ page }) => {
  await open(page)
  const light = await painted(page)
  await page.evaluate(() => { document.documentElement.dataset.theme = 'dark' })
  // the white rims become the dark panel's colour, so the same dots are darker
  await expect.poll(async () => (await painted(page)).mean[2]).toBeLessThan(light.mean[2] - 30)
  const dark = await painted(page)
  // as components/ChartFrame sets a chart's own theme: the attribute, and the inks lib/chartDisplayStyles reads
  await page.locator('#correlogram').evaluate((el) => {
    const panel = el.closest<HTMLElement>('.panel')!
    panel.style.setProperty('--chart-panel', '#ffffff')
    panel.dataset.chartTheme = 'light'
  })
  await expect.poll(async () => (await painted(page)).mean[2]).toBeGreaterThan(dark.mean[2] + 30)
})

test('a saved SVG holds every dot as a circle in the light colours, from a dark page too', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('aeth-gallery:theme', 'dark'))
  await open(page)
  await page.locator('button.export-btn:visible').first().click()
  await page.getByRole('radio', { name: /SVG/ }).check()
  await expect(page.locator('.export-preview img')).toBeVisible({ timeout: 20000 })
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('.export-download').first().click()])
  const svg = await readFile(await download.path(), 'utf8')
  const circles = svg.match(/<circle [^>]*>/g) ?? []
  expect(circles.length).toBeGreaterThan(20000)
  expect(circles[0]).toContain('stroke="#ffffff"')
  expect(circles[0]).toContain('fill-opacity="0.45"')
  expect(svg).not.toContain('<image')
})

test('a dot on the canvas still answers a hover and a right-click', async ({ page }) => {
  await open(page)
  const cell = page.locator('#correlogram [data-menu-action] rect[fill=transparent]').first()
  const box = (await cell.boundingBox())!
  // a dense part of the first panel: the pointer layer picks the nearest dot
  await page.mouse.move(box.x + box.width * 0.35, box.y + box.height * 0.6)
  await expect(page.locator('.tooltip')).toContainText('ETAD-')
  await page.mouse.click(box.x + box.width * 0.35, box.y + box.height * 0.6, { button: 'right' })
  await expect(page.locator('.ctx-menu')).toContainText(/ETAD-\d+/)
})

test('the menu offers to put back a filter excluded by hand from the sites on the canvas', async ({ page }) => {
  await page.goto(MATRIX.replace('#', '#drop=ETAD-0144&'))
  await expect(canvas(page)).toHaveCount(1, { timeout: 30000 })
  // a histogram on the diagonal carries no filter ids, so the sites come from the dot layer
  await page.locator('#correlogram .splom-diag-brush > rect').first().click({ button: 'right' })
  await expect(page.locator('.ctx-menu')).toContainText(/Put back .*excluded by hand/)
})
