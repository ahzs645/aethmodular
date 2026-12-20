import { expect, test } from '@playwright/test'

test.use({ reducedMotion: 'reduce' })
const meeting = '/#tab=meeting&meeting=optical-checks-20261211'

test('directory and drawer group dates, and keep each meeting link distinct', async ({ page }) => {
  await page.goto(process.env.VITE_PUBLIC_BUILD === '1' ? '/#tab=investigations' : '/?investigations.view=areas#tab=investigations')
  const meetings = page.locator('[data-area="meeting"]')
  const days = meetings.getByRole('heading')
  await expect(days.first()).toBeVisible()
  const dates = await days.allTextContents()
  expect(new Set(dates).size).toBe(dates.length)
  const topics = meetings.getByRole('list', { name: 'Dec 11, 2026' })
  await expect(topics.getByRole('button')).toHaveText(['Testing HIPS', 'Seasonal carbon'])
  await page.getByRole('searchbox', { name: 'Find an area, topic or date' }).fill('Dec 11 HIPS')
  await expect(topics.getByRole('button')).toHaveCount(1)
  await topics.getByRole('button').click()
  await expect(page).toHaveURL(/meeting=optical-checks-20261211/)
  const nav = page.getByRole('navigation', { name: 'Investigation pages' })
  await expect(nav).toContainText('Testing HIPS')
  await expect(nav.getByRole('button', { name: 'No previous page' })).toBeDisabled()
  await nav.getByRole('button', { name: /Next page: .*Seasonal carbon/ }).click()
  await expect(page).toHaveURL(/meeting=seasonal-carbon-20261211/)
  await nav.getByRole('button', { name: 'Browse pages' }).click()
  const drawer = page.getByRole('dialog', { name: 'Browse Meetings' })
  await expect(drawer.locator('[aria-current=page]')).toHaveText('Seasonal carbon')
  await drawer.getByRole('searchbox').fill('Nov 10 linearising')
  await drawer.getByRole('button', { name: 'Linearising HIPS' }).click()
  await expect(drawer).toHaveCount(0)
  await expect(page).toHaveURL(/meeting=hips-linearise/)
  await expect(nav).toContainText('Linearising HIPS')
  await page.getByRole('tab', { name: 'Samples' }).click()
  const panel = page.locator('.subset-panel')
  await expect(panel).toContainText('Meeting figures')
  await expect(panel).toContainText('filter set')
  await page.getByRole('tab', { name: /^Page/ }).click()
  await expect(panel.locator('.page-sidebar-section').first()).toBeVisible()
  await expect(panel).not.toContainText('Meeting figures')
  await page.reload()
  await expect(nav).toContainText('Linearising HIPS')
})

test('the area menu and page steps are independent of chart steps and of each other', async ({ page }) => {
  await page.goto('/?view=single#tab=hips-loading')
  const nav = page.getByRole('navigation', { name: 'Investigation pages' })
  await nav.getByRole('button', { name: 'Next page: HIPS paper' }).click()
  await expect(page).toHaveURL(/xp=hips-paper/)
  await expect(nav).toContainText('HIPS paper')
  await page.locator('.navmenu').getByRole('button', { name: 'Investigations' }).click()
  await expect(page.getByRole('menuitem', { name: 'Meetings', exact: true })).toBeVisible()
  await page.getByRole('menuitem', { name: 'Data availability' }).click()
  await expect(nav).toContainText('Network coverage')
  await nav.getByRole('button', { name: 'Next page: Study overlap' }).click()
  await expect(nav).toContainText('Study overlap')
  await expect.poll(() => new URL(page.url()).searchParams.get('availability.view')).toBe('Study overlap')
  await page.reload()
  await expect(nav).toContainText('Study overlap')
})

test('reading guidance stays available by keyboard on a phone with Explain off', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 760 })
  await page.goto(meeting)
  const chart = page.locator('#oc-scores')
  const read = chart.getByRole('button', { name: 'How to read' })
  await expect(read).toBeVisible()
  await expect(chart.getByText(/the median gap fell in Addis and rose in Pasadena. Smaller gaps are better/)).toBeVisible()
  await expect(chart.getByText(/Absolute log errors/)).toBeHidden()
  await read.press('Enter')
  const note = page.getByRole('dialog', { name: 'How to read this chart' })
  await expect(note).toContainText('Absolute log errors')
  await page.keyboard.press('Escape')
  await expect(read).toBeFocused()
  await page.getByRole('button', { name: 'Browse pages' }).click()
  await expect(page.getByRole('dialog').getByRole('searchbox')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBe(0)
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button', { name: 'Browse pages' })).toBeFocused()
})

test('narrow heatmaps keep every value, row and header in the card', async ({ page }) => {
  await page.goto(meeting)
  const matrix = page.locator('#oc-scores .figure-matrix')
  const values = matrix.locator('svg[aria-label] text').filter({ hasText: /%/ })
  await expect(values).toHaveCount(20)
  const original = (await values.allTextContents()).sort()
  for (const width of [375, 320, 1280]) {
    await page.setViewportSize({ width, height: 820 })
    await expect(matrix.locator('.chart-wrap')).toHaveCount(width === 320 ? 2 : 1)
    await expect.poll(() => page.locator('.figure-matrix .chart-wrap').evaluateAll(els =>
      els.filter(el => el.scrollWidth > el.clientWidth + 1).length)).toBe(0)
    expect((await values.allTextContents()).sort()).toEqual(original)
    await expect(matrix.getByText('White α 10', { exact: true })).toBeVisible()
  }
  await page.locator('#oc-scores .export-btn').click()
  await expect(page.locator('#oc-scores .reading-full[data-export="text"]')).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.locator('#oc-scores .reading-brief')).toBeVisible()
})

test('search opens instrument and availability charts on their own pages in single view', async ({ page }) => {
  await page.goto('/?view=single#tab=meeting&meeting=optical-checks-20261211')
  await expect(page.locator('#oc-scores')).toBeVisible()
  for (const [id, title] of [['availability-study-audit', 'Study overlap'], ['diurnal-column-cycle', 'Diurnal']]) {
    await page.keyboard.press('Control+k')
    const search = page.getByRole('dialog', { name: 'Search the gallery' })
    await search.getByRole('combobox').fill(id)
    await expect(search.getByRole('option').first()).toContainText(title)
    await search.getByRole('combobox').press('Enter')
    await expect(page.locator('.area-current')).toHaveText(title)
    await expect(page.locator(`[data-single-active][data-chart-key="${id}"]`)).toBeVisible()
  }
})

test('site labels stay visible while panning across years on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await page.goto('/#tab=availability')
  const wrap = page.locator('#availability-product-months .chart-wrap')
  const name = wrap.locator('.matrix-pinned text').first()
  await expect(name).toBeVisible()
  const offset = () => name.evaluate(el => Math.round(el.getBoundingClientRect().left))
  const start = await offset()
  await wrap.evaluate(el => { el.scrollLeft = el.scrollWidth })
  await expect.poll(() => wrap.evaluate(el => el.scrollLeft)).toBeGreaterThan(100)
  await expect.poll(() => wrap.locator('.matrix-pinned').evaluate(el => getComputedStyle(el).transform)).not.toMatch(/^(none|matrix\(1, 0, 0, 1, 0, 0\))$/)
  await expect.poll(offset).toBe(start)
})

test('every correlation plot has one keyboard guide with reading instructions at phone width', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 790 })
  await page.goto('/#tab=correlation')
  const charts = page.locator('[data-chart-key]')
  await expect(page.locator('#coverage')).toBeVisible()
  for (const chart of await charts.all()) {
    const guide = chart.getByRole('button', { name: 'How to read', exact: true })
    await expect(guide).toHaveCount(1)
    await guide.press('Enter')
    const dialog = page.getByRole('dialog', { name: 'How to read this chart' })
    const body = dialog.locator('.eq-dialog-body')
    await expect(dialog).toBeVisible()
    expect(await body.evaluate(el => (el.textContent?.length ?? 0) - (el.firstChild?.textContent?.length ?? 0))).toBeGreaterThan(35)
    expect(await body.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1)
    await page.keyboard.press('Escape')
    await expect(guide).toBeFocused()
  }
})

test('panning preserves the scale or row labels in dense comparisons', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  for (const [tab, keys] of [
    ['partOfWhole', ['composition', 'fgroups']],
    ['calibration', ['spec-curve', 'cross-site']],
    ['aethalometer', ['aeth-overview-sites']],
    ['aeronet', ['aeronet-sites']],
  ] as const) {
    await page.goto('/#tab=' + tab)
    for (const key of keys) {
      const chart = page.locator('#' + key)
      await expect(chart.locator('.pan-hint')).toBeVisible()
      const scroller = chart.locator('[data-more]').filter({ has: page.locator('.pinned-labels') }).first()
      await expect(scroller).toHaveAttribute('tabindex', '0')
      const label = scroller.locator('.pinned-labels text').first()
      await expect(label).toBeVisible()
      const left = () => label.evaluate(e => Math.round(e.getBoundingClientRect().left))
      const start = await left()
      await scroller.evaluate(e => { e.scrollLeft = e.scrollWidth })
      await expect.poll(() => scroller.evaluate(e => e.scrollLeft)).toBeGreaterThan(30)
      await expect.poll(left).toBe(start)
      expect(await chart.evaluate(e => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
    }
  }
})

test('the three loading criteria resize individually inside the card', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 790 })
  await page.goto('/#tab=aethalometer&aep=loading-k')
  const chart = page.locator('#xk-criteria')
  const plots = chart.locator('.frame-chart svg')
  await expect(plots).toHaveCount(3)
  await expect.poll(() => chart.evaluate(e => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  expect(await plots.evaluateAll(els => els.every(el => el.clientWidth <= el.parentElement!.clientWidth))).toBe(true)
})
