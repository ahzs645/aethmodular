import { expect, test, type Page } from '@playwright/test'

/** Motion that means something: ranks, axis ticks and the months of a path slide; nothing does under reduced motion. */
const open = async (page: Page, tab: string, chart: string, more = '') => {
  await page.goto(`/?view=single&chart=${chart}${more}#tab=${tab}&net=focus`)
  await expect(page.locator(`#${chart} svg`).first()).toBeVisible({ timeout: 30000 })
  await page.waitForTimeout(1200) // the single-chart view settles its height first
}
/** the running animations under a selector, as the elements see them */
const moving = (page: Page, selector: string) => page.locator(selector).evaluateAll((els) => els.filter((e) => e.getAnimations().length > 0).length)

/** the most rows of a selector seen sliding at once from the click until they settle */
async function peak(page: Page, selector: string, act: () => Promise<void>) {
  await page.evaluate((s) => {
    const w = window as unknown as { peak: number }
    w.peak = 0
    const look = () => { w.peak = Math.max(w.peak, [...document.querySelectorAll(s)].filter((e) => e.getAnimations().length > 0).length); requestAnimationFrame(look) }
    look()
  }, selector)
  await act()
  await page.waitForTimeout(700)
  return page.evaluate(() => (window as unknown as { peak: number }).peak)
}
/** the site with the lowest values alone: both axes rescale */
const soloJpl = (page: Page) => page.locator('#scatter .legend-item.clickable').filter({ hasText: 'JPL' }).first().dblclick()
const rows = (page: Page) => page.locator('#siterank [data-rank-row]').evaluateAll((els) => els.map((e) => ({ site: e.getAttribute('data-rank-row')!, y: e.getBoundingClientRect().y })))

test('a new order slides each site to its rank, and it stands there afterwards', async ({ page }) => {
  await open(page, 'ranking', 'siterank')
  const before = await rows(page)
  expect(before.length).toBeGreaterThan(2)
  const seen = await peak(page, '#siterank [data-rank-row]', () => page.locator('#siterank').getByText('Lowest first').click())
  expect(seen).toBeGreaterThan(1)
  const after = await rows(page)
  expect(after.map((r) => r.site)).toEqual(before.map((r) => r.site).reverse())
  after.forEach((r, i) => expect(Math.abs(r.y - before[i].y)).toBeLessThan(1))
  expect(await moving(page, '#siterank [data-rank-row]')).toBe(0)
})

test('nothing slides for a reader who asked for less motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await open(page, 'ranking', 'siterank')
  expect(await peak(page, '#siterank [data-rank-row]', () => page.locator('#siterank').getByText('Lowest first').click())).toBe(0)
  await open(page, 'correlation', 'scatter')
  expect(await peak(page, '#scatter svg *', () => soloJpl(page))).toBe(0)
})

test('the axis ticks of the crossplot slide with its points', async ({ page }) => {
  await open(page, 'correlation', 'scatter')
  expect(await peak(page, '#scatter .regression-plot g[transform]', () => soloJpl(page))).toBeGreaterThan(2)
})

test('Play draws every path to the same month, stops at the last, and leaves the link alone', async ({ page }) => {
  await open(page, 'correlation', 'connected')
  const chart = page.locator('#connected'), now = chart.locator('.connected-now'), url = page.url()
  await expect(now).toHaveCount(0)
  await chart.getByRole('button', { name: 'Play', exact: true }).click()
  await expect(now).toHaveText('Jan (years pooled)')
  await expect(now).toHaveText('Feb (years pooled)', { timeout: 3000 })
  await chart.getByRole('button', { name: 'Pause' }).click()
  const held = await now.textContent()
  await page.waitForTimeout(1300)
  await expect(now).toHaveText(held!)
  expect(await chart.locator('.connected-walk').count()).toBeGreaterThan(1)
  expect(page.url()).toBe(url)
  await chart.getByRole('button', { name: 'Next step' }).click()
  await expect(now).not.toHaveText(held!)
  await chart.getByRole('button', { name: 'Whole paths' }).click()
  await expect(now).toHaveCount(0)
  await expect(chart.locator('.connected-walk')).toHaveCount(0)
})

test('the IQR option draws a cross at every step', async ({ page }) => {
  await open(page, 'correlation', 'connected', '&connected.spread=1')
  expect(await page.locator('#connected .connected-iqr').count()).toBe(await page.locator('#connected .connected-hit').count())
})

test('a species with too few filters is a gap in the radar outline, named below, never a zero', async ({ page }) => {
  await open(page, 'ranking', 'radar', '&radar.group=Weather+(sampling+window)')
  const outlines = await page.locator('#radar .radar-outline').evaluateAll((els) => els.map((e) => e.getAttribute('d')!))
  const pieces = outlines.map((d) => d.split('M').length - 1)
  expect(pieces.some((n) => n > 1)).toBe(true) // the station's own readings exist at one site only
  expect(pieces.some((n) => n === 1)).toBe(true)
  // every corner is a measured median with its own dot (the ERA5 rain median really is zero)
  const dots = await page.locator('#radar circle[data-export-site]').evaluateAll((els) => els.map((e) => [Number(e.getAttribute('cx')), Number(e.getAttribute('cy'))]))
  for (const d of outlines) for (const at of d.split(/[MLZ]/).filter(Boolean)) {
    const [x, y] = at.split(',').map(Number)
    expect(dots.some(([cx, cy]) => Math.hypot(cx - x, cy - y) < 0.01)).toBe(true)
  }
  await expect(page.locator('.chart-note').filter({ hasText: 'fewer than 5 filters' })).toContainText('Beijing, Delhi, JPL (Temperature (station)')
})
